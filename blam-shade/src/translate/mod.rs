//! Halo CE's and Halo 2's shaders as GLSL, from the kits' own source: Halo
//! 2's generated pixel shaders ([`translate_halo2`]), Halo CE's (MCC) effects
//! ([`translate_halo1`]), and the vertex stages of both ([`vertex_stages`]).
//!
//! A pixel shader is preprocessed by [`hlsl::pre`](crate::hlsl::pre) like any
//! other HLSL, laid out one statement to a line, and rewritten statement by
//! statement. What both translators share lives here: that layout, the
//! rewriting, the GLSL helpers spelling HLSL behaviour, the constant
//! registers, and what stands in front of a finished stage.
//! [`link_dx9`](crate::link_dx9) joins the stages.

pub mod blob_vertex_halo2;
mod decorator_vertex_shaders_halo2;
pub mod translate_halo1;
pub mod translate_halo2;
mod vertex_registers;
pub mod vertex_stages;
#[cfg(test)]
mod vertex_stages_tests;

use std::collections::HashMap;
use std::fmt::Write as _;

use blam_tags::bitmap::SamplerKind;

use crate::hlsl::emit::{LAST_WHOLE_POWER, SHADED_DEPTH, WHOLE_POWERS};
use crate::hlsl::parse::{Expression, Scalar, Type, Variable, parse};
use crate::hlsl::pre::{Include, Preprocessor, Token, TokenKind, tokenize};
use crate::interface::{SamplerBinding as WgpuSampler, TEXTURE_GROUP, TextureBinding, TextureKind, WgpuInterface, sampler_binding, texture_binding};
use crate::link_dx9::{VARYINGS, word_count};
use translate_halo2::ConstantBinding;

/// A texture a pixel stage samples: `register(sN)`, and what it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SamplerBinding {
    pub slot: u32,
    #[serde(with = "KeptSamplerKind")]
    pub kind: SamplerKind,
}

/// [`SamplerKind`] as a kept translation has it.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "SamplerKind")]
enum KeptSamplerKind {
    Texture2D,
    Cube,
    Volume,
}

/// A translated pixel stage, for [`link_dx9`](crate::link_dx9::link_dx9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dx9Pixel {
    /// GLSL without a `#version`: its registers are the loose array `c`, its
    /// inputs have no places. The linker gives them theirs.
    pub text: String,
    /// The textures and samplers the text declares. Everything else the linker
    /// adds.
    pub interface: WgpuInterface,
    /// What the source says fills its registers.
    pub registers: Box<[ConstantBinding]>,
    /// The textures by the game's slot; `interface` has slot `N` as `sN`.
    pub samplers: Box<[SamplerBinding]>,
}

/// The constant registers a pixel stage can have: `ps_2_0` has as many.
const REGISTER_COUNT: u32 = 32;

/// The `DX11_` sampling helpers of the kits' files. A texture here is two
/// values, a texture and a sampler, which a function cannot take as one
/// argument, so they are macros.
const SAMPLING_MACROS: &str = "\
#define DX11_tex2D(s, at) texture(s, to2(at))
#define DX11_tex2Dproj(s, at) texture(s, (at).xy / (at).w)
#define DX11_texCUBE(s, at) texture(s, to3(at))
";

/// Names of the kits' files that GLSL keeps for itself, or that stand for
/// something here: `c` is the registers.
const RENAMED: [(&str, &str); 3] = [("main", "pixel_main"), ("input", "ps_input"), ("c", "ps_c")];

/// `code`, a stage's functions with its `main`, as a whole pixel stage: in
/// front of it the registers and inputs it reads, those of `textures` it
/// samples, and the helpers.
fn pixel_stage(textures: &[SamplerBinding], registers: Vec<ConstantBinding>, code: &str) -> Dx9Pixel {
    let mut text = String::with_capacity(code.len() + 8192);
    if word_count(code, "c") > 0 {
        let _ = writeln!(text, "uniform vec4 c[{REGISTER_COUNT}];");
    }
    for (name, _) in VARYINGS {
        if word_count(code, name) > 0 {
            let ty = if name == "v_fog" { "float" } else { "vec4" };
            let _ = writeln!(text, "in {ty} {name};");
        }
    }
    text.push_str("layout(location = 0) out vec4 out_color;\n");
    let mut interface = WgpuInterface::default();
    let mut samplers = Vec::new();
    for texture in textures.iter().filter(|texture| word_count(code, &format!("s{}", texture.slot)) > 0) {
        let (kind, separate, combined) = match texture.kind {
            SamplerKind::Texture2D => (TextureKind::D2, "texture2D", "sampler2D"),
            SamplerKind::Cube => (TextureKind::Cube, "textureCube", "samplerCube"),
            SamplerKind::Volume => (TextureKind::D3, "texture3D", "sampler3D"),
        };
        let index = interface.textures.len() as u32;
        let (binding, sampler) = (texture_binding(index), sampler_binding(index));
        let name = format!("s{}", texture.slot);
        let _ = write!(
            text,
            "layout(set = {TEXTURE_GROUP}, binding = {binding}) uniform {separate} {name}_t;\n\
             layout(set = {TEXTURE_GROUP}, binding = {sampler}) uniform sampler {name}_smp;\n\
             #define {name} {combined}({name}_t, {name}_smp)\n"
        );
        interface.textures.push(TextureBinding { name, kind, binding, sampler_slot: index });
        interface.samplers.push(WgpuSampler { slot: index, binding: sampler });
        samplers.push(*texture);
    }
    text.push_str(SAMPLING_MACROS);
    text.push_str(HELPERS);
    text.push_str(&promoting_helpers());
    text.push_str(&whole_power_helpers(code));
    text.push_str(code);
    Dx9Pixel { text, interface, registers: registers.into(), samplers: samplers.into() }
}

/// What a stage's `main` ends with that writes no depth of its own: see
/// [`SHADED_DEPTH`].
fn shaded_depth() -> String {
    format!("#ifdef {SHADED_DEPTH}\n    gl_FragDepth = gl_FragCoord.z;\n#endif\n")
}

/// `source` with its directives followed and its macros expanded, one
/// statement to a line ([`statement_lines`]).
fn preprocessed(source: &str, defines: &[(&str, &str)], include: &mut Include<'_>) -> Result<Vec<String>, String> {
    let tokens = Preprocessor::new(defines, include).run(&refusing(source))?;
    Ok(statement_lines(&tokens))
}

/// `source` with each directive the preprocessor would pass over in silence
/// made an `#error`, which counts where the code is live. Halo 2's `#const`
/// names what fills a register and changes no code.
fn refusing(source: &str) -> String {
    const FOLLOWED: [&str; 11] = ["define", "undef", "if", "ifdef", "ifndef", "elif", "else", "endif", "include", "error", "const"];
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let directive = line.trim_start().strip_prefix('#').map(str::trim_start);
        match directive {
            Some(directive) if !FOLLOWED.contains(&&directive[..word_end(directive.as_bytes(), 0)]) => {
                let _ = write!(out, "#error Unsupported directive: #{}", directive.trim_end());
            }
            Some(_) | None => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

/// Tokens as lines: a statement, a brace, or a function's head each. What
/// stands in brackets stays together, and a `;` of its own is left out.
fn statement_lines(tokens: &[Token]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    let mut depth = 0usize;
    let mut last: Option<&Token> = None;
    // Whether the token before is a sign of the one that comes.
    let mut signed = false;
    // An empty argument leaves an empty token to keep its neighbors apart.
    for token in tokens.iter().filter(|token| token.kind != TokenKind::Text || !token.text.is_empty()) {
        if depth == 0 && (token.is("{") || token.is("}")) {
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
            }
            lines.push(token.text.to_string());
            last = None;
            signed = false;
            continue;
        }
        if last.is_some_and(|last| !signed && spaced(last, token)) {
            line.push(' ');
        }
        line.push_str(&token.text);
        let operand_before = last.is_some_and(|last| {
            last.kind == TokenKind::Number || is_name(last) || last.is(")") || last.is("]")
        });
        signed = !operand_before && ["-", "+", "!", "~"].iter().any(|sign| token.is(sign));
        last = Some(token);
        if token.is("(") || token.is("[") {
            depth += 1;
        } else if token.is(")") || token.is("]") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && token.is(";") {
            if line != ";" {
                lines.push(std::mem::take(&mut line));
            }
            line.clear();
            last = None;
            signed = false;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Whether a token names something, rather than being a word of the language
/// that an expression follows.
fn is_name(token: &Token) -> bool {
    token.kind == TokenKind::Identifier && !["return", "if", "for", "while"].iter().any(|word| token.is(word))
}

/// Whether a space stands between two tokens. A call's and an index's bracket
/// follow their name at once, and a member its value.
fn spaced(before: &Token, after: &Token) -> bool {
    let one_of = |token: &Token, marks: &[&str]| marks.iter().any(|mark| token.is(mark));
    if one_of(before, &["(", "[", "."]) || one_of(after, &[")", "]", ",", ";", "."]) {
        return false;
    }
    !(one_of(after, &["(", "["]) && (is_name(before) || one_of(before, &[")", "]"])))
}

/// A leading `if (...)`, `else if (...)`, `else`, `for (...)` or `while
/// (...)`, and what follows it.
fn statement_head(statement: &str) -> Option<(&str, &str)> {
    let rest = statement.strip_prefix("else").map_or(statement, str::trim_start);
    for keyword in ["if", "for", "while"] {
        if let Some(after) = rest.strip_prefix(keyword) {
            let after = after.trim_start();
            if after.starts_with('(') {
                let open = statement.len() - after.len();
                let close = closing(statement.as_bytes(), open)?;
                return Some((&statement[..=close], &statement[close + 1..]));
            }
        }
    }
    statement.strip_prefix("else").filter(|after| after.is_empty() || after.starts_with(' ')).map(|after| ("else", after))
}

/// The end of the bracket opening at `open`, which must be an opening
/// bracket: from anywhere else the first closer would take the depth below
/// zero.
fn closing(bytes: &[u8], open: usize) -> Option<usize> {
    if !matches!(bytes.get(open), Some(b'(' | b'[')) {
        return None;
    }
    let mut depth = 0usize;
    for (at, byte) in bytes.iter().enumerate().skip(open) {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(at);
                }
            }
            _ => {}
        }
    }
    None
}

/// Copy the character starting at byte `at` of `text` to `out` and return
/// the byte after it. Whole characters, so a non-ASCII byte in kit source is
/// neither sliced through nor turned into a different character.
fn copy_char(out: &mut String, text: &str, at: usize) -> usize {
    let len = text[at..].chars().next().map_or(1, char::len_utf8);
    out.push_str(&text[at..at + len]);
    at + len
}

/// `code` with the names of [`RENAMED`] as they are here.
fn renamed(code: &str) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_' {
            let end = word_end(bytes, at);
            let word = &code[at..end];
            let name = RENAMED.iter().find(|(from, _)| *from == word);
            out.push_str(name.map_or(word, |(_, to)| to));
            at = end;
        } else {
            at = copy_char(&mut out, code, at);
        }
    }
    out
}

/// A name a source file gives a constant register, or a run of them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RegisterConstant {
    /// As [`renamed`] leaves it.
    name: String,
    base: u32,
    array: bool,
    boolean: bool,
    /// Where the declaration starts, and how many components it reads.
    first: usize,
    width: usize,
    /// What it reads as in this pass, where the pass knows.
    value: Option<String>,
}

/// `code` with every constant read from its register, `c[N]`: a narrower one
/// by its components, a `bool` by whether it is 0.
fn rewrite_registers(code: &str, constants: &[RegisterConstant]) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut at = 0;
    while at < bytes.len() {
        if !(bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
            at = copy_char(&mut out, code, at);
            continue;
        }
        let end = word_end(bytes, at);
        let word = &code[at..end];
        let member = at > 0 && bytes[at - 1] == b'.';
        at = end;
        let Some(constant) = constants.iter().find(|constant| !member && constant.name == word) else {
            out.push_str(word);
            continue;
        };
        if let Some(value) = &constant.value {
            out.push_str(value);
            continue;
        }
        let base = constant.base;
        let row = if constant.array {
            let Some(close) = closing(bytes, end) else {
                out.push_str(word);
                continue;
            };
            at = close + 1;
            let index = rewrite_registers(&code[end + 1..close], constants);
            let known = whole_number(&index).and_then(|index| index.checked_add(i64::from(base)));
            match known.and_then(|row| u32::try_from(row).ok()) {
                Some(row) => row.to_string(),
                None => format!("int({base} + ({index}))"),
            }
        } else {
            base.to_string()
        };
        // The components read after it, if any: `flags[0].y`.
        let explicit = bytes.get(at) == Some(&b'.');
        let swizzle = if explicit {
            let after = word_end(bytes, at + 1);
            let components = &code[at + 1..after];
            at = after;
            components
        } else {
            &"xyzw"[..constant.width]
        };
        let mut components = String::new();
        if explicit || swizzle != "xyzw" || constant.first != 0 {
            components.push('.');
            for component in swizzle.bytes() {
                let index = b"xyzw".iter().position(|&letter| letter == component)
                    .or_else(|| b"rgba".iter().position(|&letter| letter == component));
                let mapped = index.and_then(|index| b"xyzw".get(constant.first + index)).copied().unwrap_or(component);
                components.push(char::from(if constant.first == 0 { component } else { mapped }));
            }
        }
        let _ = if constant.boolean && swizzle.len() == 1 {
            write!(out, "(c[{row}]{components} != 0.0)")
        } else if constant.boolean {
            write!(out, "notEqual(c[{row}]{components}, vec{}(0.0))", swizzle.len())
        } else {
            write!(out, "c[{row}]{components}")
        };
    }
    out
}

/// The value of an index that is plain arithmetic: `6*(2)-3 + 1`.
fn whole_number(text: &str) -> Option<i64> {
    fn next(text: &[u8], at: &mut usize) -> Option<u8> {
        while text.get(*at) == Some(&b' ') {
            *at += 1;
        }
        text.get(*at).copied()
    }
    fn sum(text: &[u8], at: &mut usize) -> Option<i64> {
        let mut value = product(text, at)?;
        while let Some(sign @ (b'+' | b'-')) = next(text, at) {
            *at += 1;
            let term = product(text, at)?;
            value = if sign == b'+' { value.checked_add(term)? } else { value.checked_sub(term)? };
        }
        Some(value)
    }
    fn product(text: &[u8], at: &mut usize) -> Option<i64> {
        let mut value = factor(text, at)?;
        while next(text, at) == Some(b'*') {
            *at += 1;
            value = value.checked_mul(factor(text, at)?)?;
        }
        Some(value)
    }
    fn factor(text: &[u8], at: &mut usize) -> Option<i64> {
        match next(text, at)? {
            b'(' => {
                *at += 1;
                let value = sum(text, at)?;
                let closed = next(text, at) == Some(b')');
                *at += 1;
                closed.then_some(value)
            }
            b'-' => {
                *at += 1;
                factor(text, at)?.checked_neg()
            }
            b'0'..=b'9' => {
                let start = *at;
                *at = word_end(text, start);
                std::str::from_utf8(&text[start..*at]).ok()?.parse().ok()
            }
            _ => None,
        }
    }
    let mut at = 0;
    let value = sum(text.as_bytes(), &mut at)?;
    next(text.as_bytes(), &mut at).is_none().then_some(value)
}

/// A preprocessed global declaration. Both classic dialects keep the register
/// assignment even when they lower the shader body to the DX9 register bank.
fn global_declaration(text: &str) -> Result<Vec<Variable>, String> {
    let globals = parse(&tokenize(text))?.globals;
    if globals.is_empty() {
        return Err(format!("Unsupported declaration: {text}"));
    }
    Ok(globals)
}

impl RegisterConstant {
    fn of(variable: &Variable, implicit: Option<u32>) -> Result<(Self, u32), String> {
        let unsupported = || format!("Unsupported register declaration: {}", variable.name);
        let (scalar, width) = match variable.ty {
            Type::Scalar(scalar) => (scalar, 1),
            Type::Vector(scalar, width) => (scalar, width),
            _ => return Err(unsupported()),
        };
        let (base, first) = match variable.register {
            Some(register) if register.class == 'c' => (register.index, usize::from(register.component)),
            Some(_) => return Err(unsupported()),
            None => (implicit.ok_or_else(unsupported)?, 0),
        };
        let rows = match variable.dimensions.as_slice() {
            [] => None,
            [Some(Expression::Number(count))] => Some(count.parse::<u32>().map_err(|_| unsupported())?),
            _ => return Err(unsupported()),
        };
        let end = base.saturating_add(rows.unwrap_or(1));
        if end > REGISTER_COUNT || rows == Some(0) || first + width > 4 || (rows.is_some() && first != 0) {
            return Err(format!("{} does not fit in the {REGISTER_COUNT} pixel registers", variable.name));
        }
        Ok((Self {
            name: renamed(&variable.name),
            base,
            array: rows.is_some(),
            boolean: scalar == Scalar::Bool,
            first,
            width,
            value: None,
        }, end))
    }
}

/// How many components a declaration's type has: `float`, `half3`, `bool4`.
fn component_count(ty: &str) -> Option<usize> {
    let count = ["float", "half", "bool", "int"].iter().find_map(|base| ty.strip_prefix(base))?;
    match count {
        "" => Some(1),
        "2" => Some(2),
        "3" => Some(3),
        "4" => Some(4),
        _ => None,
    }
}

/// HLSL behaviour GLSL has no direct spelling for. `hlsl_any` keeps `any` of
/// a scalar, which the generated alpha tests subtract from. The `toN`
/// overloads are HLSL's implicit splat and truncation on assignment.
const HELPERS: &str = "\
float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec2 saturate(vec2 x) { return clamp(x, 0.0, 1.0); }
vec3 saturate(vec3 x) { return clamp(x, 0.0, 1.0); }
vec4 saturate(vec4 x) { return clamp(x, 0.0, 1.0); }
float hlsl_any(float x) { return x != 0.0 ? 1.0 : 0.0; }
void clip(float x) { if (x < 0.0) discard; }
void clip(vec2 x) { if (any(lessThan(x, vec2(0.0)))) discard; }
void clip(vec3 x) { if (any(lessThan(x, vec3(0.0)))) discard; }
void clip(vec4 x) { if (any(lessThan(x, vec4(0.0)))) discard; }
float to1(float x) { return x; }
float to1(vec2 x) { return x.x; }
float to1(vec3 x) { return x.x; }
float to1(vec4 x) { return x.x; }
vec2 to2(float x) { return vec2(x); }
vec2 to2(vec2 x) { return x; }
vec2 to2(vec3 x) { return x.xy; }
vec2 to2(vec4 x) { return x.xy; }
vec3 to3(float x) { return vec3(x); }
vec3 to3(vec3 x) { return x; }
vec3 to3(vec4 x) { return x.xyz; }
vec4 to4(float x) { return vec4(x); }
vec4 to4(vec4 x) { return x; }
float hlsl_dot(float a, float b) { return a * b; }
float hlsl_lerp(float a, float b, float t) { return mix(a, b, t); }
float hlsl_max(float a, float b) { return max(a, b); }
float hlsl_pow(float a, float b) { return pow(a, b); }
float hlsl_fmod(float a, float b) { return a - b * trunc(a / b); }
vec2 hlsl_fmod(vec2 a, vec2 b) { return a - b * trunc(a / b); }
vec3 hlsl_fmod(vec3 a, vec3 b) { return a - b * trunc(a / b); }
vec4 hlsl_fmod(vec4 a, vec4 b) { return a - b * trunc(a / b); }
// HLSL builds a matrix row by row and GLSL column by column, so the same
// list is each one's transpose, and HLSL's `mul(a, b)` is GLSL's `b * a`.
vec2 hlsl_mul(vec2 a, mat2 b) { return b * a; }
vec2 hlsl_mul(mat2 a, vec2 b) { return b * a; }
mat2 hlsl_mul(mat2 a, mat2 b) { return b * a; }
vec3 hlsl_mul(vec3 a, mat3 b) { return b * a; }
vec3 hlsl_mul(mat3 a, vec3 b) { return b * a; }
mat3 hlsl_mul(mat3 a, mat3 b) { return b * a; }
vec4 hlsl_mul(vec4 a, mat4 b) { return b * a; }
vec4 hlsl_mul(mat4 a, vec4 b) { return b * a; }
mat4 hlsl_mul(mat4 a, mat4 b) { return b * a; }
";

/// `dot`, `lerp` and `max` promote scalar arguments in HLSL, in any position.
fn promoting_helpers() -> String {
    let mut out = String::new();
    for ty in ["vec2", "vec3", "vec4"] {
        let _ = write!(out, "float hlsl_dot({ty} a, {ty} b) {{ return dot(a, b); }}\n\
             float hlsl_dot({ty} a, float b) {{ return dot(a, {ty}(b)); }}\n\
             float hlsl_dot(float a, {ty} b) {{ return dot({ty}(a), b); }}\n\
             {ty} hlsl_max({ty} a, {ty} b) {{ return max(a, b); }}\n\
             {ty} hlsl_max({ty} a, float b) {{ return max(a, {ty}(b)); }}\n\
             {ty} hlsl_max(float a, {ty} b) {{ return max({ty}(a), b); }}\n\
             {ty} hlsl_pow({ty} a, float b) {{ return pow(a, {ty}(b)); }}\n\
             {ty} hlsl_pow({ty} a, {ty} b) {{ return pow(a, b); }}\n");
        for (a, b, t) in [
            (ty, ty, ty),
            (ty, ty, "float"),
            (ty, "float", ty),
            (ty, "float", "float"),
            ("float", ty, ty),
            ("float", ty, "float"),
            ("float", "float", ty),
        ] {
            let _ = writeln!(out, "{ty} hlsl_lerp({a} a, {b} b, {t} t) {{ return mix({ty}(a), {ty}(b), {ty}(t)); }}");
        }
    }
    out
}

/// The exponent of the `pow` whose arguments `call` starts with, where the
/// kits' compiler makes a product of it ([`WHOLE_POWERS`]).
fn whole_power(call: &str) -> Option<usize> {
    let arguments = call.trim_start();
    let close = closing(arguments.as_bytes(), 0)?;
    let (_, power) = arguments[..close].rsplit_once(',')?;
    let power: f64 = power.trim().trim_end_matches(['f', 'F']).parse().ok()?;
    (2..=LAST_WHOLE_POWER).find(|&whole| power == whole as f64)
}

/// The products that `code` calls for. The exponent stays an argument, which
/// its number has settled.
fn whole_power_helpers(code: &str) -> String {
    let mut out = String::new();
    for (power, product) in (2..).zip(WHOLE_POWERS) {
        let name = format!("hlsl_pow{power}");
        if word_count(code, &name) > 0 {
            for ty in ["float", "vec2", "vec3", "vec4"] {
                let _ = writeln!(out, "{ty} {name}({ty} x, float power) {{ {ty} y = x * x; return {product}; }}");
            }
        }
    }
    out
}

/// Generated files can end in a `/* */` copy of their combiner source, which
/// reads as code to anything working line by line.
fn strip_block_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        rest = rest[start + 2..].split_once("*/").map_or("", |(_, after)| after);
    }
    out.push_str(rest);
    out
}

/// Rewrite one statement token by token. Integer literals become floats so
/// the result does not lean on implicit conversions, except a loop's counter.
fn translate_statement(code: &str) -> String {
    let bytes = code.as_bytes();
    let integers = code.starts_with("for");
    let mut out = String::with_capacity(code.len());
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        if byte.is_ascii_alphabetic() || byte == b'_' {
            let end = word_end(bytes, at);
            let word = &code[at..end];
            let after_dot = at > 0 && bytes[at - 1] == b'.';
            if !after_dot
                && word.ends_with("tex")
                && code[end..].starts_with(".Sample(")
            {
                let sampler = word.trim_end_matches("tex");
                let arguments = end + ".Sample(".len();
                let comma = code[arguments..].find(',').map_or(arguments, |at| arguments + at + 1);
                out.push_str("texture(");
                out.push_str(sampler);
                out.push(',');
                at = comma;
                continue;
            }
            match word {
                _ if after_dot => out.push_str(word),
                "float4" | "half4" => out.push_str("vec4"),
                "float3" | "half3" => out.push_str("vec3"),
                "float2" | "half2" => out.push_str("vec2"),
                "half" => out.push_str("float"),
                "frac" => out.push_str("fract"),
                "float2x2" | "half2x2" => out.push_str("mat2"),
                "float3x3" | "half3x3" => out.push_str("mat3"),
                "float4x4" | "half4x4" => out.push_str("mat4"),
                "mul" => out.push_str("hlsl_mul"),
                // HLSL's names for GLSL's own: `atan2(y, x)` takes its
                // arguments in GLSL's order.
                "atan2" => out.push_str("atan"),
                "rsqrt" => out.push_str("inversesqrt"),
                "ddx" => out.push_str("dFdx"),
                "ddy" => out.push_str("dFdy"),
                "fmod" => out.push_str("hlsl_fmod"),
                "lerp" => out.push_str("hlsl_lerp"),
                "dot" => out.push_str("hlsl_dot"),
                "max" => out.push_str("hlsl_max"),
                "pow" => match whole_power(&code[end..]) {
                    Some(power) => { let _ = write!(out, "hlsl_pow{power}"); }
                    None => out.push_str("hlsl_pow"),
                },
                "any" => out.push_str("hlsl_any"),
                _ => out.push_str(word),
            }
            at = end;
        } else if byte.is_ascii_digit() || (byte == b'.' && bytes.get(at + 1).is_some_and(u8::is_ascii_digit)) {
            let mut end = at;
            // A `.` before a letter is a swizzle: `tc[0].xy`.
            while end < bytes.len()
                && (bytes[end].is_ascii_digit()
                    || (bytes[end] == b'.'
                        && !bytes.get(end + 1).is_some_and(|next| b"rgbaxyzw".contains(next))))
            {
                end += 1;
            }
            // An exponent belongs to the number: `1e-3`, not `1` and `e`.
            let mut exponent = false;
            if matches!(bytes.get(end), Some(b'e' | b'E')) {
                let digits = end + 1 + usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
                if bytes.get(digits).is_some_and(u8::is_ascii_digit) {
                    end = digits;
                    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                        end += 1;
                    }
                    exponent = true;
                }
            }
            let number = &code[at..end];
            let index = out.ends_with('[');
            out.push_str(number);
            if !number.contains('.') && !exponent && !integers && !index {
                out.push_str(".0");
            }
            if bytes.get(end) == Some(&b'f') {
                end += 1;
            }
            at = end;
        } else {
            out.push(byte as char);
            at += 1;
        }
    }
    out
}

/// The component count of a GLSL type name.
fn type_width(word: &str) -> Option<usize> {
    match word {
        "float" => Some(1),
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

/// Split at each `=` that assigns, outside any parentheses.
fn split_assignments(statement: &str) -> Vec<&str> {
    let bytes = statement.as_bytes();
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0usize, 0);
    for (at, &byte) in bytes.iter().enumerate() {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b'=' if depth == 0
                && !matches!(bytes.get(at + 1), Some(b'='))
                && !matches!(bytes[..at].last(), Some(b'=' | b'<' | b'>' | b'!')) =>
            {
                parts.push(&statement[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&statement[start..]);
    parts
}

/// The width of an assignment target: its swizzle, or its declared type.
fn target_width(target: &str, widths: &HashMap<String, usize>) -> Option<usize> {
    // A compound assignment (`x *= v`) converts `v` to the target's width
    // too: HLSL truncates `float3 *= float4`, which GLSL and WGSL refuse.
    let target = target.trim().trim_end_matches(['*', '/', '+', '-']).trim_end();
    match target.split_once('.') {
        Some((_, swizzle)) if swizzle.bytes().all(|byte| b"rgbaxyzw".contains(&byte)) => {
            Some(swizzle.len())
        }
        Some(_) => None,
        None => widths.get(target).copied(),
    }
}

/// Record declarations, and give each assignment HLSL's implicit conversion.
fn convert_assignments(statement: &str, widths: &mut HashMap<String, usize>) -> String {
    let Some(code) = statement.trim_end().strip_suffix(';') else {
        return statement.to_owned();
    };
    let mut parts = split_assignments(code);
    let first = parts[0].trim();
    let mut declaration = None;
    if let Some((word, names)) = first.split_once(char::is_whitespace)
        && let Some(width) = type_width(word)
    {
        for name in names.split(',') {
            widths.insert(name.trim().to_owned(), width);
        }
        declaration = Some((word, names.trim(), width));
    }
    if parts.len() == 1 {
        return statement.to_owned();
    }
    let value = parts.pop().unwrap_or("").trim();
    let mut converted = value.to_owned();
    for target in parts.iter().rev() {
        let width = match declaration {
            Some((_, name, width)) if std::ptr::eq(*target, parts[0]) && !name.contains(',') => Some(width),
            _ => target_width(target, widths),
        };
        converted = match width {
            Some(width) => format!("{}= to{width}({converted})", target.trim()),
            None => format!("{}= {converted}", target.trim()),
        };
    }
    format!("{converted};")
}

/// The end of the identifier (letters, digits, `_`) starting at `start`.
fn word_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
        end += 1;
    }
    end
}

/// A GLSL float literal. GLSL spells no NaN or infinity, so a value read
/// from a tag that isn't finite becomes the nearest literal that is: an
/// infinite reference is the largest float, and NaN, which no comparison
/// passes, is zero.
fn float_literal(value: f32) -> String {
    let value = if value.is_nan() { 0.0 } else { value.clamp(f32::MIN, f32::MAX) };
    format!("{value:?}")
}

#[cfg(test)]
mod compound_assignment_tests {
    use super::*;

    /// `x *= v` narrows `v` to the target's width, as HLSL truncates
    /// `float3 *= float4` (CE's `env_lm_no_illumination.psh`).
    #[test]
    fn a_compound_assignment_converts_to_the_targets_width() {
        let mut widths = HashMap::from([("final_color".to_owned(), 3usize)]);
        assert_eq!(convert_assignments("final_color *= c0;", &mut widths), "final_color *= to3(c0);");
        assert_eq!(convert_assignments("final_color.rg += v;", &mut widths), "final_color.rg += to2(v);");
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;
    use crate::hlsl::pre::tokenize;

    #[test]
    fn a_statement_has_a_line_of_its_own() {
        let source = "float4 main(\n    float4 a : COLOR0,\n    float4 b[2]\n)\n    : COLOR\n{\n    a.rgb/=b[1].w;;\n    \
            for (int i = 0; i < 2; i++) { a= -b[i]*(1-a.x) + !c ? .5 : return_value; }\n    if (a.x>0.5f)\n        return a;\n};\n";
        assert_eq!(
            statement_lines(&tokenize(source)),
            [
                "float4 main(float4 a : COLOR0, float4 b[2]) : COLOR",
                "{",
                "a.rgb /= b[1].w;",
                "for (int i = 0; i < 2; i ++)",
                "{",
                "a = -b[i] * (1 - a.x) + !c ? .5 : return_value;",
                "}",
                "if (a.x > 0.5f) return a;",
                "}",
            ]
        );
        assert_eq!(statement_lines(&tokenize("return (a) - 1;")), ["return (a) - 1;"]);
    }

    #[test]
    fn the_head_of_a_statement_comes_off() {
        assert_eq!(statement_head("if(a == (b)) v = 1;"), Some(("if(a == (b))", " v = 1;")));
        assert_eq!(statement_head("else if (x)"), Some(("else if (x)", "")));
        assert_eq!(statement_head("else x = 1;"), Some(("else", " x = 1;")));
        assert_eq!(statement_head("for (int i = 0; i < 3; i ++) x += i;"), Some(("for (int i = 0; i < 3; i ++)", " x += i;")));
        assert_eq!(statement_head("elsewhere = 1;"), None);
        assert_eq!(statement_head("iffy(1);"), None);
    }

    fn constant(name: &str, base: u32, array: bool, boolean: bool, width: usize) -> RegisterConstant {
        RegisterConstant { name: name.to_owned(), base, array, boolean, first: 0, width, value: None }
    }

    #[test]
    fn a_constant_is_read_from_its_register() {
        let known = RegisterConstant { value: Some("0.5".to_owned()), ..constant("alpha_ref", 1, false, false, 1) };
        let constants = [
            constant("table", 1, true, false, 4),
            constant("flags", 19, true, true, 4),
            constant("fog", 16, false, false, 2),
            known,
        ];
        let read = |code: &str| rewrite_registers(code, &constants);
        assert_eq!(read("table[6 * (p) - 3 + 0].x"), "c[int(1 + (6 * (p) - 3 + 0))].x");
        assert_eq!(read("table[6 * (2) - 3 + 1].x"), "c[11].x");
        assert_eq!(read("flags[1].y ? a : fog.x"), "(c[20].y != 0.0) ? a : c[16].x");
        assert_eq!(read("v.fog + fog - alpha_ref"), "v.fog + c[16].xy - 0.5");
        // Shapes nobody should write, which must not bring anything down.
        assert_eq!(read("table[flags[0]]"), "c[int(1 + (notEqual(c[19], vec4(0.0))))]");
        assert_eq!(read("foo(table)"), "foo(table)");
        assert_eq!(read("a = \u{e9}; // \u{fc}"), "a = \u{e9}; // \u{fc}");
        assert_eq!(renamed("main(c, x.y) + cc"), "pixel_main(ps_c, x.y) + cc");
        assert_eq!(closing(b"(a)", 1), None, "not an opening bracket");
        assert_eq!(closing(b")(", 0), None);
        assert_eq!(whole_number("2 +"), None);
        assert_eq!(whole_number("-(3) * 2"), Some(-6));
    }

    /// What a kept translation has to read back.
    #[test]
    fn a_kept_sampler_keeps_its_kind() {
        for kind in [SamplerKind::Texture2D, SamplerKind::Cube, SamplerKind::Volume] {
            let binding = SamplerBinding { slot: 3, kind };
            let kept = serde_json::to_string(&binding).unwrap();
            assert_eq!(serde_json::from_str::<SamplerBinding>(&kept).unwrap(), binding);
        }
    }
}
