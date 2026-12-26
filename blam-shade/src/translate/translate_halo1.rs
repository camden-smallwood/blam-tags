//! Halo CE pixel shaders as GLSL.
//!
//! MCC's kit ships the game's shaders as HLSL under `shaders\fx`, beside the
//! `tags` folder. They are read from the user's kit and translated when
//! needed, so no shader source lives in this repo. Where Halo 2's files are
//! one generated `main`, these hold ordinary functions a technique calls with
//! compile-time arguments, so the caller names that call and the defines.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use blam_tags::bitmap::SamplerKind;

use super::translate_halo2::ConstantBinding;
use super::vertex_stages::{fault, read};
use super::{
    Dx9Pixel, RegisterConstant, SamplerBinding, closing, component_count, convert_assignments, copy_char, float_literal, global_declaration,
    pixel_stage, preprocessed, refusing, renamed, rewrite_registers, shaded_depth, statement_head, translate_statement, word_end,
};
use crate::hlsl::parse::{TextureKind, Type};
use crate::hlsl::pre::Lines;
use crate::link_dx9::{VARYINGS, word_count};
use crate::shader_library::{ShaderFault, ShaderFaultKind, ShaderFile, ShaderSources};

/// Where the kit has them.
const FOLDER: &str = "shaders\\fx\\";
/// Samplers the game sets a `MipLODBias` on: the file, the texture's slot, and
/// the register's component the draw leaves the bias in. wgpu's samplers have
/// none, so the sample takes it.
const SAMPLER_BIASES: [(&str, u32, &str); 1] = [("transparent_water_reflection.psh", 0, "c1.y")];
/// `Texture0`, or any other name ending in its register.
const MAX_TEXTURES: u32 = 8;
/// HLSL's `dot` of a `float4` and a `float3` drops the fourth component, in
/// either order.
const DOT_TRUNCATING: &str = "float hlsl_dot(vec4 a, vec3 b) { return dot(a.xyz, b); }\n\
                              float hlsl_dot(vec3 a, vec4 b) { return dot(a, b.xyz); }\n";
/// The constant a file's own alpha test compares with. The pass knows it when
/// it is translated.
const ALPHA_REFERENCE: &str = "c_alpha_ref";
/// The one of `decal_shader.psh`, c1: the game sets it by the decal's layer and
/// the view's fog, so it stays a register, and the test in the text.
const DRAWN_ALPHA_REFERENCE: &str = "alpha_ref";
/// The function that compares with it (`_alpha_test.h`). Its neighbors
/// `AlphaTest_Greater00` and `AlphaTest_Greater7F` belong to their shaders.
const REFERENCE_TEST: &str = "AlphaTest_GreaterREF";

/// The pass `entry` of the effect `file`, whose text is `text`.
///
/// `file` is a path under the kit, or a name in `shaders\fx`; what it includes
/// is beside it. `entry` is a function of it, `main` or `main_T0_P1`, or a call
/// of one with the arguments a technique gives it, the input as `i`:
/// `ShaderModel(i, 1, 2, 0, true, false)`. What a technique defines stands
/// before it, one to a line, as `#define USE_CUBE 1`.
///
/// `alpha_reference` is the alpha a pixel needs to be drawn: what the file's
/// own test compares with, or a test after `entry` where it has none. `None`
/// and 0 let every pixel through, so the text has no `clip` for it and the GPU
/// can test depth early (HALO1-6).
pub fn translate_halo1(
    file: &str,
    text: &str,
    entry: &str,
    alpha_reference: Option<f32>,
    sources: &dyn ShaderSources,
) -> Result<Dx9Pixel, ShaderFault> {
    let path = if file.contains(['\\', '/']) { file.to_owned() } else { format!("{FOLDER}{file}") };
    let folder = &path[..path.rfind(['\\', '/']).map_or(0, |at| at + 1)];
    let entry = Entry::of(entry);
    let source = with_lists_written_out(text, &entry.defines);

    // A file counts once, however many files include it.
    let mut seen = HashSet::from([path.to_ascii_lowercase()]);
    // The first include that cannot be read: the preprocessor only knows that
    // there was none.
    let mut missing = None;
    let lines = preprocessed(&source, &entry.defines, &mut |name: &str, from: &str| {
        let folder = from.rfind(['\\', '/']).map_or(folder, |at| &from[..at + 1]);
        let included = format!("{folder}{}", name.replace('/', "\\"));
        if !seen.insert(included.to_ascii_lowercase()) {
            return Some((Arc::from(included), Arc::new(Lines::of(""))));
        }
        match read(&ShaderFile::Kit(included.clone()), sources) {
            Ok(text) => Some((Arc::from(included), Arc::new(Lines::of(&refusing(&text))))),
            Err(why) => {
                if missing.is_none() {
                    missing = Some(why);
                }
                None
            }
        }
    });
    let whole = ShaderFile::Kit(path.clone());
    let lines = match (lines, missing) {
        (Ok(lines), _) => lines,
        (Err(_), Some(missing)) => return Err(missing),
        (Err(why), None) => return Err(fault(&whole, why)),
    };
    let reference = alpha_reference.filter(|reference| *reference > 0.0);
    let name = path[folder.len()..].to_ascii_lowercase();
    let bias = SAMPLER_BIASES.iter().find(|(file, ..)| *file == name).map(|&(_, slot, place)| (slot, place));
    match translated(&lines, &entry, reference, bias) {
        Ok(Some(pixel)) => Ok(pixel),
        Ok(None) => Err(ShaderFault { what: format!("{path}: {}", entry.function), why: ShaderFaultKind::NoSuchEntry }),
        Err(why) => Err(fault(&whole, why)),
    }
}

/// What a pass asks a file for.
struct Entry<'a> {
    defines: Vec<(&'a str, &'a str)>,
    function: &'a str,
    /// The arguments of a call, as they are written; `None`: only the input,
    /// and what the function writes to.
    arguments: Option<&'a str>,
}

impl<'a> Entry<'a> {
    fn of(text: &'a str) -> Self {
        let mut defines = Vec::new();
        let mut call = "";
        for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
            match line.strip_prefix("#define ") {
                Some(define) => {
                    let define = define.trim();
                    defines.push(define.split_once(char::is_whitespace).map_or((define, "1"), |(name, value)| (name, value.trim())));
                }
                None => call = line,
            }
        }
        let (function, arguments) = match call.split_once('(') {
            Some((function, rest)) => (function.trim_end(), Some(rest.trim_end().trim_end_matches(')'))),
            None => (call, None),
        };
        Self { defines, function, arguments }
    }
}

/// `source` with each define that is a list of arguments written out where it
/// is one macro's only argument: `STAGE(S0_CONFIGURATION)`
/// (`transparent_generic_shader.psh`). The compiler the kit was written for
/// expands an argument before it counts them.
fn with_lists_written_out(source: &str, defines: &[(&str, &str)]) -> String {
    defines
        .iter()
        .filter(|(_, value)| value.contains(','))
        .fold(source.to_owned(), |source, (name, value)| source.replace(&format!("({name})"), &format!("({value})")))
}

/// `finalAlpha.xxxx`: a scalar's swizzle is newer than these shaders' GLSL.
/// Whole names only, so the scalar `base` leaves `rebase.xxxx` alone.
fn splat_scalars(code: &str, widths: &HashMap<String, usize>) -> String {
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
        let scalar = !member && widths.get(word) == Some(&1);
        let swizzle = code[end..].strip_prefix(".xxxx").filter(|after| {
            !after.bytes().next().is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        });
        if scalar && swizzle.is_some() {
            let _ = write!(out, "vec4({word})");
            at = end + ".xxxx".len();
        } else {
            out.push_str(word);
            at = end;
        }
    }
    out
}

/// Calls whose result keeps their arguments' width, component by component:
/// a cut to three wide passes through them to their arguments.
const COMPONENT_WISE: [&str; 8] = ["saturate", "abs", "frac", "lerp", "min", "max", "clamp", "pow"];

/// A `float4` a cut to three wide can reach.
struct Float4 {
    /// Where it ends in the value.
    end: usize,
    /// The brackets and [`COMPONENT_WISE`] calls around it.
    depth: usize,
    /// A local or a parameter, rather than a register or a member of the
    /// input. Only those of known width decide a cut: beside an unknown call,
    /// `texture(...) * c[0]`, a register stays four wide.
    named: bool,
}

/// The `float4`s of `value` a cut to three wide can reach: outside every
/// other call (whose parameter decides), each a local, a register read whole
/// (`c[0]`) or a member of the input (`i.D0`, which is `vec4` here); and
/// whether the value reads something three wide where the cut reaches (a
/// three-letter swizzle or a `float3` local).
fn reachable_float4s(value: &str, widths: &HashMap<String, usize>) -> (Vec<Float4>, bool) {
    let bytes = value.as_bytes();
    let mut words = Vec::new();
    let mut three = false;
    // Per open bracket, whether the cut passes through it; and, for the word
    // just read, whether a `(` after it opens a call that passes it.
    let mut open: Vec<bool> = Vec::new();
    let mut call: Option<bool> = None;
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        if byte.is_ascii_alphabetic() || byte == b'_' {
            let end = word_end(bytes, at);
            let word = &value[at..end];
            let member = at > 0 && bytes[at - 1] == b'.';
            let reached = open.iter().all(|&through| through);
            // A register read whole: a narrower constant is read with its
            // components.
            if !member
                && word == "c"
                && bytes.get(end) == Some(&b'[')
                && let Some(close) = closing(bytes, end)
            {
                if reached && bytes.get(close + 1) != Some(&b'.') {
                    words.push(Float4 { end: close + 1, depth: open.len(), named: false });
                }
                call = None;
                at = close + 1;
                continue;
            }
            let swizzle = word.len() <= 4 && word.bytes().all(|b| b"rgbaxyzw".contains(&b));
            if reached && member && swizzle {
                three |= word.len() == 3;
            } else if reached && !matches!(bytes.get(end), Some(b'.' | b'(' | b'[')) {
                if member {
                    words.push(Float4 { end, depth: open.len(), named: false });
                } else {
                    three |= widths.get(word) == Some(&3);
                    if widths.get(word) == Some(&4) {
                        words.push(Float4 { end, depth: open.len(), named: true });
                    }
                }
            }
            call = Some(!member && COMPONENT_WISE.contains(&word));
            at = end;
            continue;
        }
        if byte.is_ascii_digit() {
            // The whole literal, fraction and suffix too: the `f` of `1.f`
            // (`transparent_glass_tint.psh`) is no member.
            at = word_end(bytes, at);
            if bytes.get(at) == Some(&b'.') {
                at = word_end(bytes, at + 1);
            }
            call = None;
            continue;
        }
        match byte {
            b'(' => open.push(call.unwrap_or(true)),
            b')' => {
                open.pop();
            }
            _ => {}
        }
        if !byte.is_ascii_whitespace() {
            call = None;
        }
        at += 1;
    }
    (words, three)
}

/// Whether an assignment's target is three wide: `x.rgb`, a `float3` it
/// declares (`half3 additive`), or a known `float3`.
fn three_wide_target(target: &str, widths: &HashMap<String, usize>) -> bool {
    let target = target.trim();
    if let Some((_, swizzle)) = target.rsplit_once('.') {
        return swizzle.len() == 3 && swizzle.bytes().all(|byte| b"rgbaxyzw".contains(&byte));
    }
    match target.split_once(' ') {
        Some((ty, name)) => component_count(ty) == Some(3) && !name.trim().contains(' '),
        None => widths.get(target) == Some(&3),
    }
}

/// In `x.rgb = ...`, or any other three wide target, HLSL cuts a `float4`
/// down to fit the `float3`s beside it. One is cut, at the top level or
/// inside brackets and [`COMPONENT_WISE`] calls, when the value reads
/// something three wide there (`saturate((t1.rgb) * (t2))`,
/// `env_diffuse_lights.psh`), or when a `float4` stands at the top level: one
/// cut there makes everything it meets three wide, `lerp(c0, 1, r0.a) * t0`
/// (`sun_glow_draw.psh`). Otherwise the brackets stay four wide and the
/// assignment's `to3` cuts the result (`saturate(t0 * c0)`). Inside any other
/// call the parameter decides, so those are left alone.
fn truncate_to_rgb(code: &str, widths: &HashMap<String, usize>) -> String {
    let Some((target, value)) = code.split_once('=') else {
        return code.to_owned();
    };
    if !three_wide_target(target, widths) || value.starts_with('=') {
        return code.to_owned();
    }
    let (words, three) = reachable_float4s(value, widths);
    let cut = three || words.iter().any(|word| word.named && word.depth == 0);
    let mut out = String::with_capacity(value.len() + 4 * words.len());
    let mut last = 0;
    for Float4 { end, .. } in words {
        if cut {
            out.push_str(&value[last..end]);
            out.push_str(".rgb");
            last = end;
        }
    }
    out.push_str(&value[last..]);
    format!("{target}={out}")
}

/// Whether a statement of `body` declares a local named `name`, as
/// `float3 a, b, name;` does. It hides a constant of that name.
fn declares(body: &[String], name: &str) -> bool {
    body.iter().any(|statement| {
        let declared = statement.split_once(' ').filter(|(ty, _)| component_count(ty).is_some());
        declared.is_some_and(|(_, names)| split_list(names).into_iter().any(|item| &item[..word_end(item.as_bytes(), 0)] == name))
    })
}

/// The items of a list, each without the spaces around it. What a bracket of
/// theirs holds does not divide them.
fn split_list(text: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let (mut depth, mut start) = (0usize, 0);
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                items.push(text[start..at].trim());
                start = at + 1;
            }
            _ => {}
        }
    }
    items.push(text[start..].trim());
    items.retain(|item| !item.is_empty());
    items
}

/// A signature without its parameters' semantics (`out float4 oColor :
/// SV_TARGET` → `out float4 oColor`); its return semantic is already cut.
fn strip_parameter_semantics(signature: &str) -> String {
    let (Some(open), Some(close)) = (signature.find('('), signature.rfind(')')) else {
        return signature.to_owned();
    };
    if close < open {
        return signature.to_owned();
    }
    let parameters: Vec<&str> = signature[open + 1..close]
        .split(',')
        .map(|parameter| parameter.split(':').next().unwrap_or("").trim())
        .collect();
    format!("{}({}){}", &signature[..open], parameters.join(", "), &signature[close + 1..])
}

/// What an input of a semantic reads. A `FOG0` is a single number, and no
/// file of the kit asks for it.
fn semantic_value(semantic: &str) -> Option<&'static str> {
    let mut semantic = semantic.to_ascii_uppercase();
    if semantic == "SV_POSITION" {
        return Some("gl_FragCoord");
    }
    if !semantic.ends_with(|last: char| last.is_ascii_digit()) {
        semantic.push('0');
    }
    VARYINGS.iter().find(|(name, known)| *known == semantic && *name != "v_fog").map(|(name, _)| *name)
}

/// One statement of a function body, without any `if` before it. `returns`
/// is the width the function returns, which HLSL converts a `return`'s value
/// to (`return 0;` of a `half4` function, `sun_glow_draw.psh`).
fn translate_body_line(
    code: &str,
    constants: &[RegisterConstant],
    widths: &mut HashMap<String, usize>,
    returns: Option<usize>,
) -> String {
    let mut code = rewrite_registers(code, constants);
    // A texture can be read through another's sampler state.
    for slot in 0..MAX_TEXTURES {
        for method in ["Sample", "SampleBias"] {
            let call = format!("Texture{slot}.{method}(");
            while let Some(start) = code.find(&call) {
                let arguments = start + call.len();
                let comma = code[arguments..].find(',').map_or(arguments, |at| arguments + at);
                code.replace_range(start..comma, &format!("texture(s{slot}"));
            }
        }
    }
    let code = truncate_to_rgb(&splat_scalars(&code, widths), widths);
    let code = translate_statement(&code);
    let returned = code.strip_prefix("return ").and_then(|value| value.trim_end().strip_suffix(';'));
    match (returned, returns) {
        (Some(value), Some(width)) => format!("return to{width}({value});"),
        _ => convert_assignments(&code, widths),
    }
}

/// Where the clause body starting at `parts[at]` ends (exclusive): a brace
/// group through its matching `}`, otherwise the one statement.
fn clause_end(parts: &[String], at: usize) -> usize {
    if parts.get(at).map(String::as_str) != Some("{") {
        return (at + 1).min(parts.len());
    }
    let mut depth = 0usize;
    for (index, part) in parts.iter().enumerate().skip(at) {
        match part.as_str() {
            "{" => depth += 1,
            "}" => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return index + 1;
                }
            }
            _ => {}
        }
    }
    parts.len()
}

/// `1 == 2`: what a macro's selection comes to once its numbers are in.
fn literal_condition(condition: &str) -> Option<bool> {
    let (left, right) = condition.split_once("==")?;
    let number = |text: &str| text.trim().parse::<i32>().ok();
    Some(number(left)? == number(right)?)
}

/// The literal value of an `if (...)` head, when its condition is one.
fn literal_if(head: &str) -> Option<bool> {
    let condition = head.strip_prefix("if")?.trim().strip_prefix('(')?.strip_suffix(')')?;
    literal_condition(condition)
}

/// A body's statements as GLSL, without what a literal condition rules out. A
/// clause whose literal condition is false loses its body, braced or not, and
/// a following `else` takes over; one whose condition is true keeps its body
/// and drops every `else` after it, so no dangling `else` reaches the GLSL.
fn translate_parts(
    mut parts: Vec<String>,
    constants: &[RegisterConstant],
    widths: &mut HashMap<String, usize>,
    returns: Option<usize>,
    out: &mut String,
) {
    let mut at = 0;
    while at < parts.len() {
        let statement = parts[at].clone();
        let Some((head, rest)) = statement_head(&statement) else {
            out.push_str(&translate_body_line(&statement, constants, widths, returns));
            out.push('\n');
            at += 1;
            continue;
        };
        let rest = rest.trim();
        if let Some(value) = literal_if(head) {
            let mut next = if rest.is_empty() { clause_end(&parts, at + 1) } else { at + 1 };
            if value {
                emit_clause(&parts[at + 1..next], rest, constants, widths, returns, out);
            }
            let mut rerun = None;
            while let Some(following) = parts.get(next) {
                let Some((else_head, else_rest)) = statement_head(following) else {
                    break;
                };
                if !else_head.starts_with("else") {
                    break;
                }
                let else_rest = else_rest.trim();
                let end = if else_rest.is_empty() { clause_end(&parts, next + 1) } else { next + 1 };
                if value {
                    // Already taken: every later clause is dead.
                    next = end;
                    continue;
                }
                if else_head == "else" {
                    emit_clause(&parts[next + 1..end], else_rest, constants, widths, returns, out);
                    next = end;
                } else {
                    // `else if (...)` after a false clause is a plain `if`.
                    rerun = Some(following.trim_start_matches("else").trim_start().to_owned());
                }
                break;
            }
            if let Some(as_if) = rerun {
                parts[next] = as_if;
            }
            at = next;
            continue;
        }
        let condition = rewrite_registers(head, constants);
        out.push_str(&translate_statement(&condition));
        out.push(' ');
        if !rest.is_empty() {
            out.push_str(&translate_body_line(rest, constants, widths, returns));
        }
        out.push('\n');
        at += 1;
    }
}

/// A kept clause's body: the statement on its own line (`inline`), or the
/// parts after its head, a brace group or one statement.
fn emit_clause(
    parts: &[String],
    inline: &str,
    constants: &[RegisterConstant],
    widths: &mut HashMap<String, usize>,
    returns: Option<usize>,
    out: &mut String,
) {
    if inline.is_empty() {
        translate_parts(parts.to_vec(), constants, widths, returns, out);
    } else {
        out.push_str(&translate_body_line(inline, constants, widths, returns));
        out.push('\n');
    }
}

/// A `Texture2D`, `TextureCube` or `Texture3D` declaration.
struct DeclaredTexture {
    name: String,
    slot: u32,
    kind: SamplerKind,
    used: bool,
}

impl DeclaredTexture {
    /// `Texture2D Texture0 : register(t0);`. `None`: it declares something
    /// else.
    fn of(declaration: &str) -> Option<Result<Self, String>> {
        let ty = declaration.split_once(' ')?.0;
        matches!(ty, "Texture2D" | "TextureCube" | "Texture3D").then(|| {
            let globals = global_declaration(declaration)?;
            let [texture] = globals.as_slice() else { return Err(format!("Unreadable texture: {declaration}")) };
            let kind = match texture.ty {
                Type::Texture(TextureKind::Flat) => SamplerKind::Texture2D,
                Type::Texture(TextureKind::Cube) => SamplerKind::Cube,
                Type::Texture(TextureKind::Volume) => SamplerKind::Volume,
                _ => return Err(format!("Unreadable texture: {declaration}")),
            };
            let slot = texture.register.filter(|register| register.class == 't' && register.index < MAX_TEXTURES)
                .ok_or_else(|| format!("Unreadable texture register: {declaration}"))?.index;
            Ok(Self { name: texture.name.to_string(), slot, kind, used: false })
        })
    }
}

/// The constants a file declares, and what fills their registers.
#[derive(Default)]
struct Constants {
    known: Vec<RegisterConstant>,
    filled: Vec<ConstantBinding>,
    /// The register of the next one that names none.
    next: u32,
}

impl Constants {
    /// `half4 c_tint;` of a `cbuffer`, which has a register to itself, or
    /// `float4 stages[8] : register(c0);`.
    fn declare(&mut self, declaration: &str, reference: Option<f32>) -> Result<(), String> {
        for variable in global_declaration(declaration)? {
            let (mut constant, end) = RegisterConstant::of(&variable, Some(self.next))?;
            self.next = self.next.max(end);
            let name = variable.name.as_ref();
            constant.value = (name == ALPHA_REFERENCE).then(|| float_literal(reference.unwrap_or(0.0)));
            if constant.value.is_none() {
                let components = &"rgba"[constant.first..constant.first + constant.width];
                self.filled.extend((constant.base..end).map(|register| ConstantBinding {
                    register,
                    components: components.to_owned(),
                    source: if constant.array { format!("{name}[{}]", register - constant.base) } else { name.to_owned() },
                }));
            }
            self.known.push(constant);
        }
        Ok(())
    }

    /// Those a function sees: a parameter or a local of the same name hides one.
    fn seen_by(&self, head: &str, body: &[String]) -> Vec<RegisterConstant> {
        let seen = |constant: &&RegisterConstant| word_count(head, &constant.name) == 0 && !declares(body, &constant.name);
        self.known.iter().filter(seen).cloned().collect()
    }
}

/// The width a function returns, where it is a `float` or `half` vector or
/// scalar, and those of its parameters that are, by name.
fn signature_widths(head: &str) -> (Option<usize>, HashMap<String, usize>) {
    let numeric = |ty: &str| (ty.starts_with("float") || ty.starts_with("half")).then(|| component_count(ty)).flatten();
    let (Some(open), Some(close)) = (head.find('('), head.rfind(')')) else {
        return (None, HashMap::new());
    };
    let returns = head[..open].split_whitespace().next().and_then(numeric);
    let mut widths = HashMap::new();
    for parameter in split_list(&head[open + 1..close.max(open + 1)]) {
        let words: Vec<&str> = parameter
            .split_whitespace()
            .skip_while(|word| matches!(*word, "in" | "out" | "inout" | "uniform" | "const"))
            .collect();
        if let [ty, name] = words.as_slice()
            && let Some(width) = numeric(ty)
            && name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            widths.insert((*name).to_owned(), width);
        }
    }
    (returns, widths)
}

/// The member an input struct the file leaves empty is given.
const EMPTY_INPUT: &str = "unread";

/// The struct a file's entries take: its name, and each member with what it
/// reads.
struct Input {
    name: String,
    members: Vec<(String, &'static str)>,
}

impl Input {
    /// A value of it, for `code`. A member it never names is not read, so that
    /// the vertex stage need not write it.
    fn value(&self, code: &str) -> String {
        let named = |member: &str| {
            code.match_indices(&format!(".{member}"))
                .any(|(at, text)| word_end(code.as_bytes(), at + 1) == at + text.len())
        };
        let values: Vec<&str> = self.members.iter().map(|(member, value)| if named(member) { *value } else { "vec4(0.0)" }).collect();
        format!("{}({})", self.name, values.join(", "))
    }
}

/// `body` with each declared texture's `Sample` or `SampleBias` call named by
/// `Texture{slot}` (the form the statement translation turns into
/// `texture(s{slot}`), marking the textures it samples.
fn name_texture_samples(body: &str, textures: &mut [DeclaredTexture]) -> String {
    let calls = |text: &str, call: &str| -> Vec<usize> {
        text.match_indices(call)
            .map(|(at, _)| at)
            .filter(|&at| at == 0 || !(text.as_bytes()[at - 1].is_ascii_alphanumeric() || text.as_bytes()[at - 1] == b'_'))
            .collect()
    };
    let mut out = body.to_owned();
    for texture in textures.iter_mut() {
        for method in ["Sample", "SampleBias"] {
            let call = format!("{}.{method}(", texture.name);
            texture.used |= !calls(body, &call).is_empty();
            let plain = format!("Texture{}.{method}(", texture.slot);
            if call == plain {
                continue;
            }
            for at in calls(&out, &call).into_iter().rev() {
                out.replace_range(at..at + call.len(), &plain);
            }
        }
    }
    out
}

/// `body` with `bias` as the last argument of each `Sample` of the texture in
/// `slot`.
fn with_bias(body: &str, slot: u32, bias: &str) -> String {
    let call = format!("Texture{slot}.Sample(");
    let mut out = body.to_owned();
    let starts: Vec<usize> = body.match_indices(&call).map(|(at, _)| at).collect();
    for start in starts.into_iter().rev() {
        if let Some(close) = closing(out.as_bytes(), start + call.len() - 1) {
            out.insert_str(close, &format!(", {bias}"));
        }
    }
    out
}

/// The preprocessed statements of a file as a pixel stage that runs `entry`;
/// `None`: it has no such function. `reference` is the alpha a pixel needs,
/// where the pass tests one. `bias`: a texture's slot, and what its samples
/// take as their bias.
fn translated(lines: &[String], entry: &Entry<'_>, reference: Option<f32>, bias: Option<(u32, &str)>) -> Result<Option<Dx9Pixel>, String> {
    let wanted = renamed(entry.function);
    let mut constants = Constants::default();
    let mut textures: Vec<DeclaredTexture> = Vec::new();
    let mut input = None;
    let mut code = DOT_TRUNCATING.to_owned();
    // The entry's head, as the file has it.
    let mut found = None;
    let tests_alpha = reference.is_some() || lines.iter().any(|line| word_count(line, DRAWN_ALPHA_REFERENCE) > 0);
    let mut lines = lines.iter().map(String::as_str);
    while let Some(line) = lines.next() {
        if line.starts_with("SamplerState ") {
            continue;
        }
        if let Some(texture) = DeclaredTexture::of(line) {
            textures.push(texture?);
            continue;
        }
        if let Some(rest) = line.strip_prefix("static const int ") {
            let _ = writeln!(code, "const int {}", renamed(rest));
            continue;
        }
        if line.starts_with("cbuffer ") {
            for member in lines.by_ref().take_while(|member| *member != "}").filter(|member| *member != "{") {
                constants.declare(member, reference)?;
            }
            continue;
        }
        if let Some(name) = line.strip_prefix("struct ") {
            let mut members = Vec::new();
            for field in lines.by_ref().take_while(|field| *field != "}").filter(|field| *field != "{") {
                let (declaration, semantic) = field.trim_end_matches(';').split_once(':').ok_or_else(|| format!("No semantic: {field}"))?;
                let member = declaration.split_whitespace().last().unwrap_or("").to_owned();
                members.push((member, semantic_value(semantic.trim()).ok_or_else(|| format!("Unknown semantic: {field}"))?));
            }
            // GLSL has no empty struct, and `screen_flash.psh`'s entries take
            // one: a member nothing reads stands in.
            if members.is_empty() {
                members.push((EMPTY_INPUT.to_owned(), "vec4(0.0)"));
            }
            let _ = writeln!(code, "struct {name} {{");
            for (member, _) in &members {
                let _ = writeln!(code, "    vec4 {member};");
            }
            code.push_str("};\n");
            input = Some(Input { name: name.to_owned(), members });
            continue;
        }
        if line.ends_with(';') {
            constants.declare(line, reference)?;
            continue;
        }

        // A function: its head, less the semantic of what it returns, and its
        // body.
        let close = line.rfind(')').ok_or_else(|| format!("Unsupported declaration: {line}"))?;
        let head = strip_parameter_semantics(&renamed(&line[..=close]));
        if lines.next() != Some("{") {
            return Err(format!("Unsupported declaration: {line}"));
        }
        let mut body = Vec::new();
        let mut depth = 1usize;
        for statement in lines.by_ref() {
            match statement {
                "{" => depth += 1,
                "}" => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            body.push(renamed(statement));
        }
        if depth > 0 {
            return Err(format!("Unfinished function: {line}"));
        }
        let function = head.split('(').next().unwrap_or("").split_whitespace().last().unwrap_or("");
        if function != wanted && (function == "pixel_main" || function.starts_with("main_")) {
            continue;
        }
        if function == REFERENCE_TEST && !tests_alpha {
            body.retain(|statement| !statement.starts_with("clip("));
        }
        // Calls pass their numbers as floats, and anything compares to one.
        let glsl_head = head.replace("uniform const int ", "float ").replace("const int ", "float ").replace("uniform ", "");
        let _ = writeln!(code, "{} {{", translate_statement(&glsl_head));
        for statement in &mut body {
            *statement = name_texture_samples(statement, &mut textures);
            if let Some((slot, place)) = bias {
                *statement = with_bias(statement, slot, place);
            }
        }
        let seen = constants.seen_by(&head, &body);
        let (returns, mut widths) = signature_widths(&head);
        translate_parts(body, &seen, &mut widths, returns, &mut code);
        code.push_str("}\n");
        if function == wanted {
            found = Some(translate_statement(&glsl_head));
        }
    }
    let Some(head) = found else {
        return Ok(None);
    };

    // A register can hold one of two textures, which the entries share out:
    // `env_spec_light_*.psh` have a cube and a volume at `t1`.
    let mut bound: Vec<&DeclaredTexture> = Vec::new();
    for texture in textures.iter().filter(|texture| texture.used) {
        if let Some(kept) = bound.iter().find(|kept| kept.slot == texture.slot) {
            return Err(format!("t{} holds {} and {}, and the code samples both", texture.slot, kept.name, texture.name));
        }
        bound.push(texture);
    }
    let samplers: Vec<SamplerBinding> = bound.iter().map(|texture| SamplerBinding { slot: texture.slot, kind: texture.kind }).collect();

    let main = main_calling(&head, entry, input.as_ref(), &code, reference)?;
    code.push_str(&main);
    Ok(Some(pixel_stage(&samplers, constants.filled, &code)))
}

/// The stage's `main`: it calls the function of `head`, and tests alpha where
/// `code` leaves that to the pass.
fn main_calling(head: &str, entry: &Entry<'_>, input: Option<&Input>, code: &str, reference: Option<f32>) -> Result<String, String> {
    let (declared, parameters) = head.strip_suffix(')').and_then(|head| head.split_once('(')).ok_or_else(|| format!("Unreadable function: {head}"))?;
    let mut given = split_list(entry.arguments.unwrap_or("")).into_iter();
    let mut locals = String::new();
    let mut after = String::new();
    let mut arguments = Vec::new();
    let mut color = None;
    for parameter in split_list(parameters) {
        if let Some((ty, name)) = parameter.strip_prefix("out ").and_then(|written| written.split_once(' ')) {
            let _ = writeln!(locals, "    {ty} {name} = {ty}(0.0);");
            match ty {
                "vec4" if color.is_none() => color = Some(name),
                // `out float oDepth : SV_DEPTH` (`eff_*_z.psh`).
                "float" => {
                    let _ = writeln!(after, "    gl_FragDepth = {name};");
                }
                _ => {}
            }
            arguments.push(name.to_owned());
        } else if let Some(argument) = given.next() {
            arguments.push(translate_statement(argument));
        } else if input.is_some_and(|input| parameter.split(' ').next() == Some(&*input.name)) {
            arguments.push("i".to_owned());
        } else {
            return Err(format!("{} is called without its {parameter}", entry.function));
        }
    }
    let mut main = String::from("void main() {\n");
    if let Some(input) = input.filter(|_| arguments.iter().any(|argument| argument == "i")) {
        let _ = writeln!(main, "    {} i = {};", input.name, input.value(code));
    }
    main.push_str(&locals);
    let call = format!("{}({})", declared.split(' ').next_back().unwrap_or(declared), arguments.join(", "));
    let _ = match (declared.split(' ').next(), color) {
        (Some("vec4"), _) => writeln!(main, "    out_color = {call};"),
        (Some("void"), Some(color)) => writeln!(main, "    {call};\n    out_color = {color};"),
        _ => return Err(format!("{} gives no color", entry.function)),
    };
    let after = if after.is_empty() { shaded_depth() } else { after };
    // Once where it is written, a second time where it is called.
    if let Some(reference) = reference.filter(|_| word_count(code, REFERENCE_TEST) < 2) {
        let _ = writeln!(main, "    clip(out_color.a - {});", float_literal(reference));
    }
    main.push_str(&after);
    main.push_str("}\n");
    Ok(main)
}

#[cfg(test)]
mod tests {
    use super::super::vertex_stages_tests::{KitFiles, linked};
    use super::*;
    use crate::shader_library::{SourceError, SourceText};

    const FIXTURE: &str = "#include \"inner.h\"\r\n\
        SamplerState TexSampler0 : register(s0);\n\
        Texture2D Texture0 : register(t0);\n\
        TextureCube Texture3 : register(t3);\n\
        struct PS_INPUT {\n   float4 Pos : SV_POSITION;\n   float4 D0 : COLOR0;\n   \
        float4 T0 : TEXCOORD0;\n};\n\
        cbuffer _cb0 {\n   half4 c_tint;\n   half2 c_scale;\n   float c_alpha_ref;\n   half3 c_last;\n}\n\
        static const int mode_add = 1; // a comment\n\
        half4 Shade(\n\tPS_INPUT i,\n\tuniform const int nMode)\n{\n\
        half3 scale;\n\
        if(nMode==mode_add)\n{\nscale = 0.5;\n}\n\
        half4 base = Texture0.Sample(TexSampler0, i.T0.xy * c_scale);\n\
        return half4(lerp(1, base.rgb, scale.x) * c_last, inner(base.a));\n}\n";

    const TESTED: &str = "half4 AlphaTest_GreaterREF(half4 col, float ref)\n{\n   clip(col.a - ref);\n   return col;\n}\n\
        half4 AlphaTest_Greater00(half4 col)\n{\n   clip(col.a - 0.001);\n   return col;\n}\n";

    /// The files beside the one that is translated.
    struct Files(&'static [(&'static str, &'static str)]);

    impl ShaderSources for Files {
        fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
            let ShaderFile::Kit(path) = file else { return Err(SourceError::Missing) };
            let name = path.strip_prefix(FOLDER).ok_or(SourceError::Missing)?;
            let found = self.0.iter().find(|(known, _)| *known == name);
            found.map(|(_, text)| Arc::new(SourceText::of(text))).ok_or(SourceError::Missing)
        }
    }

    const FILES: Files = Files(&[
        ("inner.h", "half inner(half value)\n{\nreturn value * 2;\n}\n"),
        ("_alpha_test.h", TESTED),
        ("helper.h", "float helped() { return 1; }\n"),
        ("strange.h", "#pragma once\n"),
    ]);

    fn translate(text: &str, entry: &str, reference: Option<f32>) -> Result<Dx9Pixel, ShaderFault> {
        translate_halo1("a.psh", text, entry, reference, &FILES)
    }

    fn body(source: &str) -> String {
        let lines = preprocessed(source, &[], &mut |_: &str, _: &str| None).unwrap();
        let mut glsl = String::new();
        translate_parts(lines, &[], &mut HashMap::new(), None, &mut glsl);
        glsl
    }

    /// The game sets a bias on the water's ripples and on nothing else.
    #[test]
    fn the_waters_ripples_take_their_samplers_bias() {
        const WATER: &str = "SamplerState TexS0 : register(s0);\nTexture2D Texture0 : register(t0);\n\
            SamplerState TexS3 : register(s3);\nTextureCube Texture3 : register(t3);\n\
            struct PS_INPUT {\n   float4 T0 : TEXCOORD0;\n};\ncbuffer _cb0 {\n   float4 c0;\n   float4 c1;\n}\n\
            half4 main(PS_INPUT i) : SV_TARGET\n{\n\
            half3 t0 = lerp(-128.0/127, 1.0, Texture0.Sample(TexS0, i.T0.xy).rgb);\n\
            return Texture3.Sample(TexS3, t0.xyz) * c0;\n}\n";
        let text = |file: &str| translate_halo1(file, WATER, "main", None, &FILES).unwrap().text;
        let (water, other) = (text("transparent_water_reflection.psh"), text("a.psh"));
        assert!(water.contains("texture(s0, i.T0.xy, c[1].y)"), "{water}");
        assert!(water.contains("texture(s3, t0.xyz)"), "{water}");
        assert!(other.contains("texture(s0, i.T0.xy)"), "{other}");
    }

    /// A square of what may be below zero (`transparent_glass_reflection_flat`).
    #[test]
    fn a_small_whole_power_is_a_product() {
        let text = body("float a = pow(dot(N, E), 2) + pow(b, 2.5) + pow(b, 16) + pow(b, c);\n");
        assert_eq!((text.matches("hlsl_pow2(").count(), text.matches("hlsl_pow(").count()), (1, 3), "{text}");
        let pixel = translate("struct PS_INPUT {\n   float4 T0 : TEXCOORD0;\n};\nhalf4 main(PS_INPUT i) : SV_TARGET\n{\nreturn pow(i.T0, 4);\n}\n", "main", None).unwrap();
        assert!(pixel.text.contains("vec4 hlsl_pow4(vec4 x, float power) { vec4 y = x * x; return y * y; }"), "{}", pixel.text);
        assert!(!pixel.text.contains("hlsl_pow3("), "{}", pixel.text);
    }

    #[test]
    fn a_function_is_called_with_its_arguments_and_its_constants_have_rows() {
        let pixel = translate(FIXTURE, "Shade(i, 1)", None).unwrap();
        let text = &pixel.text;
        let registers: Vec<_> = pixel.registers.iter().map(|row| (row.register, row.components.as_str(), row.source.as_str())).collect();
        assert_eq!(registers, [(0, "rgba", "c_tint"), (1, "rg", "c_scale"), (3, "rgb", "c_last")], "the pass knows row 2 now");
        assert_eq!(*pixel.samplers, [SamplerBinding { slot: 0, kind: SamplerKind::Texture2D }], "nothing samples the cube");
        assert!(text.contains("const int mode_add = 1;"), "{text}");
        assert!(text.contains("scale= to3(0.5);"), "{text}");
        assert!(text.contains("texture(s0, i.T0.xy * c[1].xy)"), "{text}");
        assert!(text.contains("* c[3].xyz"), "{text}");
        assert!(text.contains("PS_INPUT i = PS_INPUT(vec4(0.0), vec4(0.0), v_tc0);"), "only what is read is an input: {text}");
        assert!(text.contains("float inner(float value) {") && text.contains("float nMode"), "{text}");
        assert!(text.contains("out_color = Shade(i, 1.0);") && !text.contains("clip(out_color"), "{text}");
        linked(&pixel).unwrap();
    }

    #[test]
    fn what_a_file_lacks_is_told() {
        let why = |text: &str, entry: &str| translate(text, entry, None).unwrap_err().why;
        assert_eq!(why(FIXTURE, "main"), ShaderFaultKind::NoSuchEntry);
        assert!(matches!(why(FIXTURE, "Shade"), ShaderFaultKind::Translate(_)), "a call without its number");
        let gone = ShaderFile::Kit("shaders\\fx\\gone.h".to_owned());
        assert_eq!(why("#include \"gone.h\"\n", "main"), ShaderFaultKind::MissingFile(gone));
        // Ruled out it is never read, and read twice it counts once.
        let source = "#ifdef NOPE\n#include \"gone.h\"\n#endif\n#include \"helper.h\"\n#include \"helper.h\"\n\
            float4 main() { return helped(); }\n";
        assert_eq!(why(source, "other"), ShaderFaultKind::NoSuchEntry);
        let text = translate(source, "main", None).unwrap().text;
        assert_eq!(text.matches("float helped() {").count(), 1, "{text}");
        for strange in ["#pragma once\n", "#include \"strange.h\"\n"] {
            assert!(matches!(why(strange, "main"), ShaderFaultKind::Translate(_)), "a directive nobody follows");
        }
        let far = "float4 far : register(c40);\nfloat4 main() { return far; }\n";
        assert!(matches!(why(far, "main"), ShaderFaultKind::Translate(_)));
    }

    /// `eff_common.h`: the color and the depth leave through parameters.
    #[test]
    fn a_void_main_writes_its_color_and_depth_through_parameters() {
        let source = "SamplerState TexS0 : register(s0);\nTexture2D Texture0 : register(t0);\n\
            struct PS_INPUT {\n   float4 Pos : SV_POSITION;\n   float4 D0 : COLOR0;\n   float4 T0 : TEXCOORD0;\n};\n\
            void main(\n\tPS_INPUT i,\n\tout float4 oColor : SV_TARGET\n#ifdef ZSPRITE\n\t,out float oDepth : SV_DEPTH\n#endif\n\t)\n{\n\
            half4 t0 = Texture0.Sample(TexS0, i.T0.xy);\nhalf4 r0;\nr0.a = t0.a;\nr0.rgb = t0.rgb * i.D0.rgb;\n\
            r0.a *= i.D0.a;\noColor = r0;\n#ifdef ZSPRITE\noDepth = t0.g;\n#endif\n};\n";
        let flat = translate(source, "main", None).unwrap();
        let text = &flat.text;
        assert!(text.contains("void pixel_main(PS_INPUT i, out vec4 oColor) {"), "{text}");
        assert!(text.contains("    pixel_main(i, oColor);\n    out_color = oColor;\n#ifdef"), "{text}");
        assert!(text.contains("r0.a *= to1(i.D0.a);"), "{text}");
        linked(&flat).unwrap();
        let deep = translate(source, "#define ZSPRITE 1\nmain", None).unwrap();
        assert!(deep.text.contains("pixel_main(i, oColor, oDepth);") && deep.text.contains("gl_FragDepth = oDepth;"), "{}", deep.text);
        assert!(!deep.text.contains("gl_FragCoord.z"), "its own depth stands: {}", deep.text);
        linked(&deep).unwrap();
        assert_eq!(strip_parameter_semantics("float f(float a, float b)"), "float f(float a, float b)");
    }

    /// The test is in the text only where the pass has one, and once: in the
    /// file's own function where it calls that, and after the entry otherwise.
    #[test]
    fn alpha_is_tested_once_or_not_at_all() {
        let source = |last: &str| {
            format!("#include \"_alpha_test.h\"\ncbuffer _cb0 {{\n   float c_alpha_ref;\n   half4 c_color;\n}}\nhalf4 main() : SV_TARGET\n{{\n   return {last};\n}}\n")
        };
        let own = source("AlphaTest_GreaterREF( c_color, c_alpha_ref )");
        let tested = translate(&own, "main", Some(0.5)).unwrap();
        assert!(tested.text.contains("return to4(AlphaTest_GreaterREF(c[1], 0.5));"), "{}", tested.text);
        assert!(tested.text.contains("clip(col.a - ref);") && !tested.text.contains("clip(out_color"), "{}", tested.text);
        linked(&tested).unwrap();
        for none in [None, Some(0.0)] {
            let open = translate(&own, "main", none).unwrap();
            assert!(!open.text.contains("clip(col.a - ref);") && !open.text.contains("clip(out_color"), "{}", open.text);
            linked(&open).unwrap();
        }
        let left = translate(&source("c_color"), "main", Some(0.5)).unwrap();
        assert!(left.text.contains("    clip(out_color.a - 0.5);\n#ifdef"), "{}", left.text);
        // A shader's own fixed test is no business of the pass.
        let fixed = translate(&source("AlphaTest_Greater00(c_color)"), "main", None).unwrap();
        assert!(fixed.text.contains("clip(col.a - 0.001);"), "{}", fixed.text);
        // `decal_shader.psh`: the draw gives the reference.
        let drawn = "#include \"_alpha_test.h\"\nfloat4 branch_control : register(c0);\nfloat alpha_ref : register(c1);\n\
            half4 main() : COLOR0\n{\n   return AlphaTest_GreaterREF(branch_control, alpha_ref);\n}\n";
        let drawn = translate(drawn, "main", None).unwrap();
        assert!(drawn.text.contains("AlphaTest_GreaterREF(c[0], c[1].x)") && drawn.text.contains("clip(col.a - ref);"), "{}", drawn.text);
        linked(&drawn).unwrap();
    }

    /// `transparent_water_*.psh` call a constant `c1` and a local `c0`, and
    /// `transparent_generic_shader.psh` calls locals `c`, `c0` and `c1`.
    #[test]
    fn a_local_hides_the_constant_it_is_named_as() {
        let pixel = translate(
            "cbuffer _cb0 {\n   float4 c0 : packoffset(c0);\n   float4 c1 : packoffset(c1);\n}\n\
            half4 main() : SV_TARGET\n{\nfloat3 a, c;\nhalf4 c0 = half4(0.5,0.25,0.125,0.0);\nc = c0.rgb;\na = c * c1.a;\nreturn half4(a, 1);\n}\n",
            "main",
            None,
        )
        .unwrap();
        let text = &pixel.text;
        assert!(text.contains("vec4 c0= to4(vec4(0.5, 0.25, 0.125, 0.0));"), "{text}");
        assert!(text.contains("ps_c= to3(c0.rgb);") && text.contains("a= to3(ps_c * c[1].a);"), "{text}");
        linked(&pixel).unwrap();
    }

    /// `shaders\\psh\\fog.psh`, `fog_akill.psh` and `fog_screen.psh`: a scalar
    /// for the whole color, and weights with a component too many.
    #[test]
    fn the_fog_screens_conversions_are_written_out() {
        let fog = translate(
            "SamplerState S0 : register(s0);\nTexture2D S0Tex : register(t0);\n\
             SamplerState S1 : register(s1);\nTexture2D S1Tex : register(t1);\n\
             struct PS_INPUT {\nfloat4 T0 : TEXCOORD0;\nfloat4 T1 : TEXCOORD1;\n};\n\
             float4 fog_c : register(c0);\n\
             half4 main(PS_INPUT input) : SV_TARGET\n{\n\
             half4 tex1 = S1Tex.Sample(S1, input.T1.xy);\n\
             clip(tex1.a - 0.001);\n\
             half4 tex = S0Tex.Sample(S0, input.T0.xy);\n\
             half result = 1 - lerp(fog_c.x, 1, tex.b);\n\
             return lerp(1 - input.T0.x, result, fog_c.y);\n}\n",
            "main",
            None,
        )
        .unwrap();
        assert!(fog.text.contains("return to4(hlsl_lerp("), "{}", fog.text);
        assert!(fog.text.contains("clip(tex1.a - 0.001);"), "{}", fog.text);
        assert_eq!(fog.samplers.iter().map(|binding| binding.slot).collect::<Vec<_>>(), [0, 1]);
        linked(&fog).unwrap();

        let screen = translate(
            "SamplerState TexS0 : register(s0);\nTexture2D Texture0 : register(t0);\n\
             struct PS_INPUT {\nfloat4 T0 : TEXCOORD0;\n};\n\
             float4 constant_color0[2] : register(c0);\n\
             half4 main(PS_INPUT input) : SV_TARGET\n{\n\
             half3 T0 = Texture0.Sample(TexS0, input.T0.xy);\n\
             T0 = dot(T0, constant_color0[0]);\n\
             return half4(T0, 1);\n}\n",
            "main",
            None,
        )
        .unwrap();
        assert!(screen.text.contains("hlsl_dot(T0, c[0])"), "{}", screen.text);
        linked(&screen).unwrap();
    }

    /// A technique's defines: a stage of `transparent_generic_shader.psh` is
    /// one define that stands for many arguments.
    #[test]
    fn an_entrys_defines_reach_the_file() {
        let source = "#define ONE 1\n\
            #define PICK(v, n) if(n == 1) v = 2; if(n == 2) v = 3;\n\
            #define STAGE(v, n) { PICK(v, n) }\n\
            half4 main() : COLOR0\n{\nhalf4 x = 0;\n#ifdef SETUP\nSTAGE(SETUP)\n#endif\n#if CUBE != 1\nx = 7;\n#endif\nreturn x;\n}\n";
        let text = translate(source, "#define SETUP x, ONE\n#define CUBE 1\nmain", None).unwrap().text;
        assert!(text.contains("x= to4(2.0);") && !text.contains("3.0") && !text.contains("7.0"), "{text}");
        let text = translate(source, "main", None).unwrap().text;
        assert!(!text.contains("x= to4(2.0);") && text.contains("x= to4(7.0);"), "{text}");
        let entry = Entry::of("#define A 1, 2\n#define B\nShaderModel(i, 1, true)");
        assert_eq!((entry.defines, entry.function, entry.arguments), (vec![("A", "1, 2"), ("B", "1")], "ShaderModel", Some("i, 1, true")));
    }

    #[test]
    fn a_false_literal_condition_drops_its_braced_block_and_hands_over_to_else() {
        let glsl = body("float3 x; if(1 == 2) { x = 3; } x = 4;");
        assert!(!glsl.contains("3.0") && glsl.contains("4.0"), "{glsl}");
        let glsl = body("float3 x; if(1 == 1) x = 2; else x = 3;");
        assert!(glsl.contains("2.0") && !glsl.contains("3.0") && !glsl.contains("else"), "{glsl}");
        let glsl = body("float3 x; if(1 == 2) { x = 2; } else { x = 3; }");
        assert!(!glsl.contains("2.0") && glsl.contains("3.0") && !glsl.contains("else"), "{glsl}");
        let glsl = body("float3 x; if(1 == 2) x = 2; else if(1 == 1) x = 3; else x = 5;");
        assert!(glsl.contains("3.0") && !glsl.contains("2.0") && !glsl.contains("5.0"), "{glsl}");
    }

    #[test]
    fn a_float4_beside_a_float3_is_cut_down() {
        let widths = HashMap::from([("t2".to_owned(), 4), ("mask".to_owned(), 1)]);
        assert_eq!(truncate_to_rgb("r0.rgb = r1 * t2 * mask;", &widths), "r0.rgb = r1 * t2.rgb * mask;");
        assert_eq!(truncate_to_rgb("r0.rgb = t2.aaa;", &widths), "r0.rgb = t2.aaa;");
        assert_eq!(truncate_to_rgb("r0 = t2;", &widths), "r0 = t2;");
        assert_eq!(truncate_to_rgb("r0.rgb = mix(t2, 1);", &widths), "r0.rgb = mix(t2, 1);");
        let widths = HashMap::from([("t1".to_owned(), 4), ("t2".to_owned(), 4), ("m".to_owned(), 3)]);
        // Through brackets and saturate, beside a three-wide read.
        assert_eq!(truncate_to_rgb("r0.rgb = saturate((t1.rgb) * (t2));", &widths), "r0.rgb = saturate((t1.rgb) * (t2.rgb));");
        assert_eq!(truncate_to_rgb("r0.rgb = lerp(t2, m, 0.5);", &widths), "r0.rgb = lerp(t2.rgb, m, 0.5);");
        // Must disagree: nothing three wide inside, the bracket stays four wide.
        assert_eq!(truncate_to_rgb("r0.rgb = saturate(t2 * c[0]);", &widths), "r0.rgb = saturate(t2 * c[0]);");
        // An opaque call is not entered, whatever is beside it.
        assert_eq!(truncate_to_rgb("r0.rgb = saturate(dot(t2, t1) * t1.rgb);", &widths), "r0.rgb = saturate(dot(t2, t1) * t1.rgb);");
        // A cut at the top level reaches into brackets and lerp too
        // (`sun_glow_draw.psh`), and into pow (`screen_effect.psh`).
        assert_eq!(truncate_to_rgb("r0.rgb = lerp(t2, 1, r0.a) * t1;", &widths), "r0.rgb = lerp(t2.rgb, 1, r0.a) * t1.rgb;");
        assert_eq!(
            truncate_to_rgb("r0.rgb = (1 - t2) * pow(t1, 4) + t2 * t1;", &widths),
            "r0.rgb = (1 - t2.rgb) * pow(t1.rgb, 4) + t2.rgb * t1.rgb;"
        );
        // A register read whole is four wide, and a three wide target is any
        // `float3`: one it declares or one it knows (`screen_effect.psh`,
        // `env_reflection_mirror_bumped.psh`).
        assert_eq!(truncate_to_rgb("half3 a = m + m * c[0] * m;", &widths), "half3 a = m + m * c[0].rgb * m;");
        assert_eq!(truncate_to_rgb("m = lerp(m, t2, m);", &widths), "m = lerp(m, t2.rgb, m);");
        assert_eq!(truncate_to_rgb("m = t2 * c[1].a;", &widths), "m = t2.rgb * c[1].a;");
        assert_eq!(truncate_to_rgb("half4 a = m * t2;", &widths), "half4 a = m * t2;", "a four wide target is not cut");
        // A register or an input beside a call of unknown width does not
        // decide a cut; once one is made, they are cut too.
        assert_eq!(truncate_to_rgb("r0.rgb = texture(s0, v) * c[0];", &widths), "r0.rgb = texture(s0, v) * c[0];");
        assert_eq!(truncate_to_rgb("r0.rgb = i.D0 * c[0];", &widths), "r0.rgb = i.D0 * c[0];");
        assert_eq!(truncate_to_rgb("r0.rgb = t1 * i.D0 * c[0];", &widths), "r0.rgb = t1.rgb * i.D0.rgb * c[0].rgb;");
        // A literal's suffix is no member (`transparent_glass_tint.psh`).
        assert_eq!(
            truncate_to_rgb("final_out.rgb = d0.a * m.rgb + (1.f - d0.a);", &widths),
            "final_out.rgb = d0.a * m.rgb + (1.f - d0.a);"
        );
        assert_eq!(truncate_to_rgb("r0.rgb = 0.5f * t1 + 2.0e1 * t2;", &widths), "r0.rgb = 0.5f * t1.rgb + 2.0e1 * t2.rgb;");
    }

    /// HLSL converts what a function returns to its type, and its parameters
    /// have their widths (`sun_glow_draw.psh`, `screen_effect.psh`); an input
    /// struct with no members still links (`screen_flash.psh`).
    #[test]
    fn returns_parameters_and_an_empty_input_take_hlsl_widths() {
        let source = "struct PS_INPUT {\n};\n\
            cbuffer _cb0 {\n   half4 c_tint;\n}\n\
            half4 Tint(half3 R0, uniform bool bTint)\n{\n\
            half4 r;\nr.a = 1;\nhalf3 tinted = R0 * c_tint;\nif (bTint) { r.rgb = tinted; }\nreturn r;\n}\n\
            half4 main_T0_P0(PS_INPUT i) : SV_TARGET\n{\n   return 0;\n};\n\
            half4 main_T0_P1(PS_INPUT i) : SV_TARGET\n{\n   half r0 = c_tint.a;\n   return Tint(c_tint.rgb, true) * r0;\n};\n";
        let zero = translate(source, "main_T0_P0", None).unwrap();
        assert!(zero.text.contains("return to4(0.0);") && zero.text.contains("vec4 unread;"), "{}", zero.text);
        assert!(zero.text.contains("vec3 tinted= to3(R0 * c[0].rgb);"), "{}", zero.text);
        linked(&zero).unwrap();
        let tinted = translate(source, "main_T0_P1", None).unwrap();
        assert!(tinted.text.contains("PS_INPUT i = PS_INPUT(vec4(0.0));"), "{}", tinted.text);
        linked(&tinted).unwrap();
        assert_eq!(signature_widths("half4 f(half a, out float4 b, uniform bool c, float3x3 m)"), (Some(4), HashMap::from([("a".to_owned(), 1), ("b".to_owned(), 4)])));
        assert_eq!(signature_widths("void f()").0, None);
    }

    #[test]
    fn a_scalar_splats_only_by_its_whole_name() {
        let widths = HashMap::from([("base".to_owned(), 1)]);
        assert_eq!(splat_scalars("base.xxxx + rebase.xxxx", &widths), "vec4(base) + rebase.xxxx");
        assert_eq!(splat_scalars("s.base.xxxx", &widths), "s.base.xxxx");
        assert_eq!(splat_scalars("base.xxxxy", &widths), "base.xxxxy");
    }

    /// `env_spec_light_*.psh`'s shape: a cube and a volume both at `t1`, a spot
    /// entry sampling the one and a point entry the other. The control: an
    /// entry that samples both has no register for one of them.
    #[test]
    fn an_entry_binds_the_texture_its_code_samples() {
        const SHARED: &str = "SamplerState TexS0 : register(s0);\nTexture2D Texture0 : register(t0);\nSamplerState TexS1 : register(s1);\n\
            TextureCube Texture1_CUBE : register(t1);\nTexture3D Texture1_3D : register(t1);\n\
            struct PS_INPUT {\n   float4 Pos : SV_POSITION;\n   float4 T0 : TEXCOORD0;\n   float4 T1 : TEXCOORD1;\n};\n\
            half4 scale(half4 v)\n{\nreturn v * 2;\n}\n\
            half4 main_T0_P0(PS_INPUT i) : SV_TARGET\n{\nhalf3 t1 = Texture1_CUBE.Sample(TexS1, i.T1.xyz).rgb;\nreturn scale(half4(t1, 1));\n};\n\
            half4 main_T0_P1(PS_INPUT i) : SV_TARGET\n{\nhalf3 t0 = Texture0.Sample(TexS0, i.T0.xy).rgb;\n\
            half3 t1 = Texture1_3D.Sample(TexS1, i.T1.xyz).rgb;\nreturn scale(half4(t0 * t1, 1));\n};\n\
            half4 main_T0_P2(PS_INPUT i) : SV_TARGET\n{\nreturn Texture1_3D.Sample(TexS1, i.T1.xyz) + Texture1_CUBE.Sample(TexS1, i.T1.xyz);\n};\n";
        let point = translate(SHARED, "main_T0_P1", None).unwrap();
        assert!(!point.text.contains("main_T0_P0") && point.text.contains("vec4 scale(vec4 v)"), "{}", point.text);
        assert!(point.text.contains("texture(s1, i.T1.xyz)") && !point.text.contains("Texture1_3D"), "{}", point.text);
        let of = |slot, kind| SamplerBinding { slot, kind };
        assert_eq!(*point.samplers, [of(0, SamplerKind::Texture2D), of(1, SamplerKind::Volume)]);
        linked(&point).unwrap();
        let spot = translate(SHARED, "main_T0_P0", None).unwrap();
        assert_eq!(*spot.samplers, [of(1, SamplerKind::Cube)]);
        linked(&spot).unwrap();
        assert!(matches!(translate(SHARED, "main_T0_P2", None).unwrap_err().why, ShaderFaultKind::Translate(_)));
        assert_eq!(name_texture_samples("x = BTexture1.Sample(s, t);", &mut []), "x = BTexture1.Sample(s, t);");
    }

    /// With `BLAM_TEST_HCEEK`, every entry of every pixel shader in the kit's
    /// `shaders\fx` links with a vertex stage and passes naga, with an alpha
    /// test and without.
    #[test]
    fn every_kit_pixel_shader_validates() {
        let Some(root) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else {
            return;
        };
        let kit = KitFiles::beside(&root);
        let mut files: Vec<String> = std::fs::read_dir(root.join("../shaders/fx"))
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".psh"))
            .collect();
        files.sort();
        let (mut validated, mut failures) = (0usize, Vec::new());
        for file in &files {
            let text = read(&ShaderFile::Kit(format!("{FOLDER}{file}")), &kit).unwrap();
            let mut entries: Vec<String> = text
                .match_indices(" main")
                .map(|(at, _)| text[at + 1..word_end(text.as_bytes(), at + 1)].to_owned())
                .collect();
            // Its `main` is in what it includes.
            if entries.is_empty() {
                entries.push("main".to_owned());
            }
            if file == "chicago_shader.psh" {
                entries.push("#define USE_CUBE 1\nmain".to_owned());
            }
            for entry in entries {
                for reference in [None, Some(0.5)] {
                    let done = translate_halo1(file, &text, &entry, reference, &kit).map_err(|fault| format!("{:?}", fault.why));
                    match done.and_then(|pixel| linked(&pixel)) {
                        Ok(()) => validated += 1,
                        Err(why) => failures.push(format!("{file} {entry}: {}", why.lines().take(3).collect::<Vec<_>>().join(" "))),
                    }
                }
            }
        }
        eprintln!("{validated} stages of {} files validated", files.len());
        assert!(validated > 0, "no shaders beside {}", root.display());
        assert!(failures.is_empty(), "{} failed:\n{}", failures.len(), failures.join("\n"));
    }
}
