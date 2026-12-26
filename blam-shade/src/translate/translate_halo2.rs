//! Halo 2 pixel shaders as GLSL.
//!
//! The kit ships each pass's pixel shader as generated HLSL
//! (`tags\rasterizer\pixel_shaders_dx9\*.psh`), and the game compiles those
//! same files at map bake. They are read from the user's kit and translated
//! when needed, so no shader source lives in this repo.
//!
//! A file is a header of `#const` bindings followed by `#case` sections, one
//! per variant. Selection follows the game's DX11 path: `DX11` is defined, and
//! `ALPHA_TEST` comes from the pass's alpha-test state.

use std::collections::HashMap;
use std::fmt::Write as _;

use blam_tags::bitmap::SamplerKind;
use blam_tags::render_method::{AlphaCompare, AlphaTest};

use super::{
    Dx9Pixel, RegisterConstant, SamplerBinding, component_count, convert_assignments, float_literal, global_declaration, pixel_stage, preprocessed,
    renamed, rewrite_registers, shaded_depth, statement_head, strip_block_comments, translate_statement,
};
use crate::hlsl::parse::{Direction, Expression, Scalar, TextureKind, Type, parse};
use crate::hlsl::pre::tokenize;
use crate::link_dx9::{VARYINGS, word_count};
use crate::shader_library::{ShaderFault, ShaderFaultKind};

/// `#const C1.rgb= $change_color_primary`: what fills a constant register.
/// Halo CE's files say it by the constant's name, a row of an array as
/// `stages[2]`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConstantBinding {
    pub register: u32,
    pub components: String,
    pub source: String,
}

/// Some kit files stop before their `return` or hold only combiner source, so
/// they could not compile in the game either.
const INCOMPLETE: &str = "The pixel shader file is incomplete.";

/// The section of the file `text` that `cases` selects (`$name` values; one
/// left out reads 0), under the pass's alpha test. The game's own rule for a
/// test against 0 counts: `greater` drops what is fully transparent.
pub fn translate_halo2(text: &str, cases: &[(Box<str>, i32)], alpha_test: Option<AlphaTest>) -> Result<Dx9Pixel, ShaderFault> {
    translate_halo2_with(text, cases, alpha_test, Halo2Variant::default())
}

/// What of a pixel shader is not said by its cases and its alpha test.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Halo2Variant {
    /// The bitmap slots with the original Xbox mip bias. The bias uses the
    /// current view, not the size at translation.
    pub og_xbox_mip_slots: u8,
    /// The files' `MRT` branch: the depth as digits goes to a second target,
    /// [`DEPTH_OUTPUT`]. The game compiles it as variant 2 of every pixel
    /// shader (tag_test `0x915300`).
    pub depth_target: bool,
}

/// The second output of a pixel stage with [`Halo2Variant::depth_target`]. A
/// file without an `MRT` branch does not have it.
pub(crate) const DEPTH_OUTPUT: &str = "layout(location = 1) out vec4 out_depth;";

/// What the game divides the distance by for the digits of the depth, the same
/// for every draw of a view (tag_test `0x69EF35`): c16 of each file. A stage
/// with [`Halo2Variant::depth_target`] reads it from the View row, so that no
/// draw has to bring it.
const DEPTH_RANGE: &str = "zwriteout";

/// As [`translate_halo2`], of `variant`.
pub(crate) fn translate_halo2_with(
    text: &str, cases: &[(Box<str>, i32)], alpha_test: Option<AlphaTest>, variant: Halo2Variant,
) -> Result<Dx9Pixel, ShaderFault> {
    translated(text, cases, alpha_test, variant)
        .map_err(|why| ShaderFault { what: "a Halo 2 pixel shader".to_owned(), why: ShaderFaultKind::Translate(why) })
}

fn translated(text: &str, cases: &[(Box<str>, i32)], alpha_test: Option<AlphaTest>, variant: Halo2Variant) -> Result<Dx9Pixel, String> {
    let source = strip_block_comments(&text.replace("\r\n", "\n"));
    let (header, section) = select_section(&source, cases)?;
    if !section.match_indices("main").any(|(at, name)| section[at + name.len()..].trim_start().starts_with('(')) {
        return Err(INCOMPLETE.to_owned());
    }
    let registers = header
        .lines()
        .filter_map(|line| line.strip_prefix("#const"))
        .map(parse_constant)
        .collect::<Result<Vec<_>, _>>()?;
    let lines = live_code(section, alpha_test, variant.depth_target)?;

    let mut textures = Vec::new();
    let mut constants = Vec::new();
    // The file's own constants, and the functions a hand-written pass declares
    // before `main` (Halo 2 Rebalanced's scopes).
    let mut helpers = String::new();
    let mut main = None;
    let mut outputs = None;
    let mut lines = lines.iter().map(String::as_str);
    while let Some(code) = lines.next() {
        if let Some(name) = code.strip_prefix("struct ") {
            let members: Vec<&str> = lines.by_ref().take_while(|line| *line != "}").collect();
            outputs = outputs.or_else(|| two_outputs(name, &members));
        } else if code.contains("main(") {
            if lines.next() != Some("{") {
                return Err(INCOMPLETE.to_owned());
            }
            main = Some((code, function_body(&mut lines, &constants)));
        } else if is_function(code) {
            if lines.next() != Some("{") {
                return Err(format!("Unsupported declaration: {code}"));
            }
            let _ = writeln!(helpers, "{} {{\n{}}}", translate_statement(&renamed(code)), function_body(&mut lines, &constants));
        } else if let Some(constant) = code.strip_prefix("static const ").or_else(|| code.strip_prefix("const ")) {
            let _ = writeln!(helpers, "const {}", translate_statement(&renamed(constant)));
        } else {
            declaration(code, &mut textures, &mut constants)?;
            if variant.depth_target {
                for constant in constants.iter_mut().filter(|constant| constant.name == DEPTH_RANGE) {
                    constant.value = Some(DEPTH_RANGE.to_owned());
                }
            }
        }
    }
    let Some((signature, body)) = main.filter(|(_, body)| word_count(body, "return") > 0) else {
        return Err(INCOMPLETE.to_owned());
    };

    let mut code = helpers;
    // What `main` returns, and where that goes.
    let two = outputs.and_then(|outputs| Some((signature.strip_prefix(outputs.name)?.strip_prefix(' ')?, outputs)));
    let (inputs, ending) = match &two {
        Some((rest, TwoOutputs { name, color, depth })) => {
            let _ = write!(code, "{DEPTH_OUTPUT}\nstruct {name} {{\n    vec4 {color};\n    vec4 {depth};\n}};\n{name} pixel_main() {{\n");
            let ending = format!("    {name} drawn = pixel_main();\n    out_color = drawn.{color};\n    out_depth = drawn.{depth};\n");
            (format!("float4 {rest}"), ending)
        }
        None => {
            code.push_str("vec4 pixel_main() {\n");
            (signature.to_owned(), "    out_color = pixel_main();\n".to_owned())
        }
    };
    write_inputs(&mut code, &inputs, &body)?;
    code.push_str(&body);
    let _ = write!(code, "}}\nvoid main() {{\n{ending}{}}}\n", shaded_depth());
    bias_samples(&mut code, &textures, variant.og_xbox_mip_slots);
    if variant.depth_target && word_count(&code, DEPTH_RANGE) > 0 {
        code.insert_str(0, &format!("#define {DEPTH_RANGE} vec4(1.0, 0.0, baboon_draw_params.x, 1.0)\n"));
    }
    Ok(pixel_stage(&textures, registers, &code))
}

/// The struct a file's `MRT` branch returns: `COLOR0` and `COLOR1`.
struct TwoOutputs<'a> {
    name: &'a str,
    color: &'a str,
    depth: &'a str,
}

/// The struct `name` as such a return, if it is one. Its members come as
/// `float4 color :COLOR0;`, however spaced.
fn two_outputs<'a>(name: &'a str, members: &[&'a str]) -> Option<TwoOutputs<'a>> {
    let member = |wanted: &str| {
        members.iter().find_map(|member| {
            let (variable, semantic) = member.strip_suffix(';')?.split_once(':')?;
            let name = variable.trim().strip_prefix("float4 ")?;
            semantic.trim().eq_ignore_ascii_case(wanted).then_some(name.trim())
        })
    };
    Some(TwoOutputs { name: name.trim(), color: member("COLOR0")?, depth: member("COLOR1")? })
}

/// The generated DX11 sources use texture `.Sample` or the legacy DX11
/// macros. In our translated text those calls name the sampler as `sN`.
/// Keep it an argument so `pixel_stage` still discovers the same bindings.
fn bias_samples(code: &mut String, textures: &[SamplerBinding], slots: u8) {
    const CALLS: [(&str, &str); 4] = [
        ("texture", "h2_xbox_sample"),
        ("DX11_tex2D", "h2_xbox_sample_2d"),
        ("DX11_tex2Dproj", "h2_xbox_sample_projected"),
        ("DX11_texCUBE", "h2_xbox_sample_cube"),
    ];
    let mut changed = false;
    for texture in textures.iter().filter(|texture| slots & 1u8.checked_shl(texture.slot).unwrap_or(0) != 0) {
        for (call, biased) in CALLS {
            let pattern = format!("{call}(s{},", texture.slot);
            let starts: Vec<_> = code.match_indices(&pattern).map(|(start, _)| start).filter(|&start| {
                !start.checked_sub(1).and_then(|before| code.as_bytes().get(before))
                    .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            }).collect();
            for start in starts.into_iter().rev() {
                code.replace_range(start..start + call.len(), biased);
                changed = true;
            }
        }
    }
    if changed {
        // DrawParams.z is the active viewport height. Using the existing View
        // block makes the rule follow viewport changes without a new pass.
        code.insert_str(0, "\
#define h2_xbox_sample(s, at) texture(s, at, log2(baboon_draw_params.z / 480.0))\n\
#define h2_xbox_sample_2d(s, at) h2_xbox_sample(s, to2(at))\n\
#define h2_xbox_sample_projected(s, at) h2_xbox_sample(s, (at).xy / (at).w)\n\
#define h2_xbox_sample_cube(s, at) h2_xbox_sample(s, to3(at))\n");
    }
}

/// Inputs are local copies because the generated code may assign to them.
/// Use the semantic, rather than the generator's choice of parameter name.
fn write_inputs(code: &mut String, signature: &str, body: &str) -> Result<(), String> {
    let program = parse(&tokenize(&format!("{signature} {{}}")))?;
    let function = program.functions.first().ok_or_else(|| INCOMPLETE.to_owned())?;
    for parameter in &function.parameters {
        let input = &parameter.variable;
        let name = renamed(&input.name);
        if word_count(body, &name) == 0 {
            continue;
        }
        let unsupported = || format!("Unsupported pixel input: {}", input.name);
        if parameter.direction != Direction::In {
            return Err(unsupported());
        }
        let mut semantic = input.semantic.as_deref().ok_or_else(unsupported)?.to_ascii_uppercase();
        if let Some(base) = semantic.strip_suffix("_CENTROID") {
            semantic = base.to_owned();
        }
        if !semantic.ends_with(|c: char| c.is_ascii_digit()) && semantic != "SV_POSITION" {
            semantic.push('0');
        }
        let source = if semantic == "SV_POSITION" {
            "gl_FragCoord"
        } else {
            VARYINGS.iter().find(|(_, known)| *known == semantic).ok_or_else(unsupported)?.0
        };
        match (&input.ty, input.dimensions.as_slice()) {
            (Type::Scalar(Scalar::Float), []) => {
                let component = if source == "v_fog" { "" } else { ".x" };
                let _ = writeln!(code, "    float {name} = {source}{component};");
            }
            (Type::Vector(Scalar::Float, width), []) if source != "v_fog" => {
                let swizzle = ["", "", ".xy", ".xyz", ""][*width];
                let _ = writeln!(code, "    vec{width} {name} = {source}{swizzle};");
            }
            (Type::Vector(Scalar::Float, 4), [Some(Expression::Number(count))]) => {
                let start = semantic.strip_prefix("TEXCOORD").and_then(|index| index.parse::<usize>().ok()).ok_or_else(unsupported)?;
                let count = count.parse::<usize>().ok().filter(|count| *count > 0 && *count <= 8_usize.saturating_sub(start)).ok_or_else(unsupported)?;
                let varyings: Vec<_> = (start..start + count).map(|index| format!("v_tc{index}")).collect();
                let _ = writeln!(code, "    vec4 {name}[{count}] = vec4[{count}]({});", varyings.join(", "));
            }
            _ => return Err(unsupported()),
        }
    }
    Ok(())
}

/// The statements of a function behind its `{`, up to the `}` that closes it.
fn function_body<'a>(lines: &mut impl Iterator<Item = &'a str>, constants: &[RegisterConstant]) -> String {
    let mut out = String::new();
    let mut widths = HashMap::new();
    let mut depth = 1usize;
    for line in lines {
        match line {
            "{" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        let _ = writeln!(out, "    {}", statement(&rewrite_registers(&renamed(line), constants), &mut widths));
    }
    out
}

/// One statement. What an `if` or a loop is before is converted like any
/// other.
fn statement(code: &str, widths: &mut HashMap<String, usize>) -> String {
    match statement_head(code) {
        Some((head, rest)) if rest.trim().is_empty() => translate_statement(head),
        Some((head, rest)) => format!("{} {}", translate_statement(head), statement(rest.trim(), widths)),
        None => convert_assignments(&translate_statement(code), widths),
    }
}

/// Whether `code` is a function's head: a return type, a name and its
/// parameters, and no register or semicolon (a declaration has those).
fn is_function(code: &str) -> bool {
    let mut words = code.split_whitespace();
    let (Some(ty), Some(name)) = (words.next(), words.next()) else {
        return false;
    };
    (ty == "void" || component_count(ty).is_some()) && name.contains('(') && !code.contains(':') && !code.ends_with(';')
}

/// Split a file into its shared header and the section `cases` selects. A
/// file with no `#case` is one section. Sections name every value they depend
/// on, so an unselected variant is an error rather than a guess.
fn select_section<'a>(
    source: &'a str,
    cases: &[(Box<str>, i32)],
) -> Result<(&'a str, &'a str), String> {
    let mut starts = source
        .match_indices("#case")
        .filter(|(at, _)| *at == 0 || source.as_bytes()[at - 1] == b'\n')
        .map(|(at, _)| at)
        .peekable();
    let Some(&first) = starts.peek() else {
        return Ok((source, source));
    };
    let starts: Vec<usize> = starts.collect();
    for (index, &start) in starts.iter().enumerate() {
        let end = starts.get(index + 1).copied().unwrap_or(source.len());
        let (line, rest) = source[start..end].split_once('\n').unwrap_or((&source[start..end], ""));
        let matches = line.split_whitespace().skip(1).all(|pair| {
            let Some((name, value)) = pair.split_once('=') else {
                return false;
            };
            let name = name.trim_start_matches('$');
            let wanted = cases.iter().find(|(known, _)| **known == *name).map_or(0, |(_, value)| *value);
            value.parse::<i32>() == Ok(wanted)
        });
        if matches {
            return Ok((&source[..first], rest));
        }
    }
    Err("No #case section matches the shader's values.".to_owned())
}

fn parse_constant(text: &str) -> Result<ConstantBinding, String> {
    let bad = || format!("Unreadable #const:{text}");
    let (target, source) = text.split_once('=').ok_or_else(bad)?;
    let (register, components) = target.trim().split_once('.').ok_or_else(bad)?;
    let register = register
        .strip_prefix(['C', 'c'])
        .and_then(|number| number.parse().ok())
        .ok_or_else(bad)?;
    Ok(ConstantBinding {
        register,
        components: components.to_owned(),
        source: source.trim().trim_start_matches('$').to_owned(),
    })
}

/// The section's code, one statement to a line, under what the game's compile
/// defines.
fn live_code(section: &str, alpha_test: Option<AlphaTest>, depth_target: bool) -> Result<Vec<String>, String> {
    // A `;` in front makes a line a remark of the generator.
    let source: Vec<&str> = section.lines().filter(|line| !line.starts_with(';') || line.trim_end() == ";").collect();
    let reference = float_literal(alpha_test.map_or(0.0, |test| test.reference));
    let mut defines = vec![("DX11", "1")];
    if depth_target {
        defines.push(("MRT", "1"));
    }
    if let Some(test) = alpha_test {
        defines.push(("ALPHA_TEST", reference.as_str()));
        defines.push(match test.compare {
            AlphaCompare::Greater => ("ALPHA_TEST_GREATER", "1"),
            AlphaCompare::Less => ("ALPHA_TEST_LESS", "1"),
            AlphaCompare::NotEqual => ("ALPHA_TEST_NOT_EQUAL", "1"),
        });
    }
    preprocessed(&source.join("\n"), &defines, &mut |_: &str, _: &str| None)
}

/// A global declaration: a texture, or a constant by its register. A
/// `SamplerState` belongs to its texture, and a `cbuffer`'s members follow as
/// ordinary declarations.
fn declaration(code: &str, textures: &mut Vec<SamplerBinding>, constants: &mut Vec<RegisterConstant>) -> Result<(), String> {
    for (prefix, kind) in [("DX11_sampler2D(", SamplerKind::Texture2D), ("DX11_samplerCUBE(", SamplerKind::Cube)] {
        if let Some(rest) = code.strip_prefix(prefix) {
            let slot = rest.split(')').next().and_then(|number| number.trim().parse().ok()).ok_or_else(|| format!("Unreadable sampler: {code}"))?;
            textures.push(SamplerBinding { slot, kind });
            return Ok(());
        }
    }
    if matches!(code, "{" | "}") || code.starts_with("cbuffer ") {
        return Ok(());
    }
    for variable in global_declaration(code)? {
        let kind = match variable.ty {
            Type::Sampler => continue,
            Type::Texture(TextureKind::Flat) => SamplerKind::Texture2D,
            Type::Texture(TextureKind::Cube) => SamplerKind::Cube,
            Type::Texture(TextureKind::Volume) => SamplerKind::Volume,
            _ => {
                constants.push(RegisterConstant::of(&variable, None)?.0);
                continue;
            }
        };
        let slot = variable.name.strip_prefix('s')
            .and_then(|rest| rest.strip_suffix("tex"))
            .and_then(|number| number.parse().ok())
            .ok_or_else(|| format!("Unreadable texture name: {}", variable.name))?;
        textures.push(SamplerBinding { slot, kind });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::vertex_stages_tests::linked;
    use super::*;

    /// Hand-written in the shape of a generated file, with both API branches.
    const FIXTURE: &str = "; generated\n\
        #const C1.rgb= $tint\n\
        #case $variant=0\n\
        #ifndef DX11\n\
        sampler2D s0 : register(s0);\n\
        #else\n\
        SamplerState s0 : register(s0);\n\
        Texture2D s0tex : register(t0);\n\
        #endif\n\
        float4 c1 : register(C1);\n\
        struct MRT_return\n{\n    float4 color :COLOR0;\n};\n\
        float4 main(\n    float4 tc0 : TEXCOORD0\n)\n    : COLOR\n{\n\
        \x20   float4 r0;\n\
        \x20   r0= s0tex.Sample(s0, tc0.xy/tc0.w);\n\
        \x20   r0.rgb= frac(saturate(r0.rgb)*2) * c1.rgb; // scale\n\
        #ifdef ALPHA_TEST\n\
        \x20   clip(r0.a - ALPHA_TEST);\n\
        #endif\n\
        \x20   return r0;\n}\n\
        #case $variant=1\n\
        float4 main()\n{\n    return 1;\n}\n";

    fn cases(values: &[(&str, i32)]) -> Vec<(Box<str>, i32)> {
        values.iter().map(|(name, value)| ((*name).into(), *value)).collect()
    }

    fn text(source: &str) -> String {
        translate_halo2(source, &[], None).unwrap().text
    }

    /// A hand-written pass (Halo 2 Rebalanced's scrolling compass) may call
    /// HLSL intrinsics GLSL spells otherwise; the control is `frac`, which
    /// already was.
    #[test]
    fn hlsl_intrinsics_become_glsls() {
        let text = text(&FIXTURE.replacen(
            "r0= s0tex.Sample(s0, tc0.xy/tc0.w);",
            "float yaw = atan2(c1.g, c1.r); float s = rsqrt(fmod(yaw, 2.0)); r0= s0tex.Sample(s0, tc0.xy/tc0.w) * s;",
            1,
        ));
        assert!(text.contains("atan(c[1].g, c[1].r)"), "{text}");
        assert!(text.contains("inversesqrt(hlsl_fmod(yaw, 2.0))"), "{text}");
        assert!(text.contains("fract("), "{text}");
        assert!(!text.contains("atan2"), "{text}");
    }

    /// A hand-written pass's own constant and helper function (Halo 2
    /// Rebalanced's scopes), declared before `main`, come across; the
    /// control is that `main` reads them as before.
    #[test]
    fn a_files_own_constants_and_functions_come_across() {
        let source = FIXTURE
            .replacen(
                "float4 c1 : register(C1);\n",
                "float4 c1 : register(C1);\nstatic const float scrollScale = 2;\n\
                 float2 scrolled(float2 uv,\n    float amount)\n{\n    float2 moved = uv;\n\
                 \x20   moved.x = frac(moved.x + amount * scrollScale);\n    float2x2 turn = float2x2(1, 0, 0, 1);\n\
                 \x20   moved = mul(moved, turn);\n    return moved;\n}\n",
                1,
            )
            .replacen("r0= s0tex.Sample(s0, tc0.xy/tc0.w);", "r0= s0tex.Sample(s0, scrolled(tc0.xy, c1.x));", 1);
        let pixel = translate_halo2(&source, &[], None).unwrap();
        let text = &pixel.text;
        assert!(text.contains("const float scrollScale = 2.0;"), "{text}");
        assert!(text.contains("vec2 scrolled(vec2 uv, float amount) {"), "{text}");
        assert!(text.contains("fract(moved.x + amount * scrollScale)"), "{text}");
        assert!(text.contains("mat2 turn= mat2(1.0, 0.0, 0.0, 1.0);"), "{text}");
        assert!(text.contains("moved= to2(hlsl_mul(moved, turn));"), "{text}");
        assert!(text.contains("texture(s0, scrolled(tc0.xy, c[1].x))"), "{text}");
        assert!(!text.contains("float2"), "{text}");
        assert!(text.find("vec2 scrolled(").unwrap() < text.find("vec4 pixel_main()").unwrap(), "{text}");
        linked(&pixel).unwrap();
    }

    /// Hand-written in the shape of the files with more than one narrow
    /// register, an indexed input and a loop.
    #[test]
    fn a_narrow_constant_and_an_indexed_input_are_read_by_their_width() {
        let source = "SamplerState s1 : register(s1);\nTexture2D s1tex : register(t1);\n\
            float3 fog_color : register(C3);\n\
            cbuffer cbPerObject : register(b0)\n{\n    float4 distortion_scale : packoffset(c1);\n};\n\
            float4 main(\n    float4 tc[3] : TEXCOORD0\n) : COLOR\n{\n\
            \x20   float4 r0= 0;\n    tc[0].xyz/=tc[0].w;\n\
            \x20   for (int i = 0; i < 3; i++)\n    {\n        if (tc[i].b < 0.5f)\n            r0.rgb= fog_color;\n    }\n\
            \x20   r0.a= s1tex.Sample(s1, tc[1].xy).a * distortion_scale.x;\n    return r0;\n}\n";
        let pixel = translate_halo2(source, &[], None).unwrap();
        let text = &pixel.text;
        assert!(text.contains("vec4 tc[3] = vec4[3](v_tc0, v_tc1, v_tc2);"), "{text}");
        assert!(text.contains("if (tc[i].b < 0.5) r0.rgb= to3(c[3].xyz);"), "{text}");
        assert!(text.contains("* c[1].x"), "{text}");
        assert!(!text.contains("v_tc3") && !text.contains("v_fog"), "what the code does not read is no input: {text}");
        linked(&pixel).unwrap();
        let past = source.replace("register(C3)", "register(C32)");
        assert!(translate_halo2(&past, &[], None).is_err());
    }

    #[test]
    fn packed_constants_and_named_inputs_follow_their_declarations() {
        let source = "cbuffer Pixel { float2 bias : packoffset(c4.z); };\n\
            float4 main(float2 uv : TEXCOORD1) : COLOR {\n\
                return float4(uv + bias.yx, 0.0, 1.0);\n\
            }";
        let pixel = translate_halo2(source, &[], None).unwrap();
        assert!(pixel.text.contains("vec2 uv = v_tc1.xy;"));
        assert!(pixel.text.contains("uv + c[4].wz"));
        linked(&pixel).unwrap();
    }

    #[test]
    fn halo2_depth_write_back_is_a_fragment_variant() {
        use crate::hlsl::emit::{SHADED_DEPTH, Stage};
        use crate::hlsl::naga_check::naga_check;
        use crate::link_dx9::{Dx9LinkRules, link_dx9};

        let pixel = translate_halo2("float4 main() : COLOR { return float4(0.0, 0.0, 0.0, 1.0); }", &[], None).unwrap();
        let vertex = "void main() { gl_Position = vec4(1.0); }\n";
        let rules = Dx9LinkRules { kit_clip: false, vertex_bank: None, pin_far: false };
        let pass = link_dx9(vertex, &pixel, &rules).unwrap();
        let fragment = pass.pixel.unwrap();
        assert!(fragment.contains(&format!("#ifdef {SHADED_DEPTH}\n    gl_FragDepth = gl_FragCoord.z;")));
        naga_check(&fragment, Stage::Pixel).unwrap();
        let enabled = fragment.replacen("#version 450 core\n", &format!("#version 450 core\n#define {SHADED_DEPTH} 1\n"), 1);
        naga_check(&enabled, Stage::Pixel).unwrap();
    }

    #[test]
    fn the_dx11_branch_of_the_selected_case_is_translated() {
        let pixel = translate_halo2(FIXTURE, &[], None).unwrap();
        let text = &pixel.text;
        assert!(text.contains("r0= to4(texture(s0, tc0.xy / tc0.w));"), "{text}");
        assert!(text.contains("fract(saturate(r0.rgb) * 2.0) * c[1].rgb"), "{text}");
        assert!(!text.contains("clip(r0.a"), "no alpha test was asked for");
        assert_eq!(*pixel.samplers, [SamplerBinding { slot: 0, kind: SamplerKind::Texture2D }]);
        assert_eq!(*pixel.registers, [ConstantBinding { register: 1, components: "rgb".into(), source: "tint".into() }]);
        assert_eq!(pixel.interface.textures[0].name, "s0");
        linked(&pixel).unwrap();
    }

    /// The generated files' own shape: with a second target `main` returns
    /// both colors; without one, and in a file with no such branch, one.
    #[test]
    fn the_mrt_branch_writes_a_second_target() {
        let source = "float4 zwriteout : register(c16);\n\
            struct MRT_return\n{\n    float4 color :COLOR0;\n    float4 depth :COLOR1;\n};\n\
            #ifndef MRT\nfloat4 main(\n#else\nMRT_return main(\n#endif\n\
            \x20   float4 pos_unused : SV_POSITION,\n    float4 color0 : COLOR0,\n    float4 tc7 : TEXCOORD7\n)\n\
            #ifndef MRT\n    : COLOR\n#endif\n{\n    float4 r0 = color0;\n\
            \x20   float linear_depth = tc7.w / zwriteout.z;\n    float3 depth_stripe;\n\
            \x20   depth_stripe.r = floor(linear_depth*256)/256;\n    depth_stripe.g = frac(floor(linear_depth*65536)/256);\n\
            \x20   depth_stripe.b = frac(floor(linear_depth*65536*256)/256);\n\
            #ifndef MRT\n    return r0;\n#else\n    MRT_return retval;\n    retval.color = r0;\n\
            \x20   retval.depth.rgb = depth_stripe.rgb;\n    retval.depth.a = r0.a;\n    return retval;\n#endif\n}\n";
        let with_depth = Halo2Variant { depth_target: true, ..Halo2Variant::default() };
        let two = translate_halo2_with(source, &[], None, with_depth).unwrap();
        assert!(two.text.contains(DEPTH_OUTPUT), "{}", two.text);
        assert!(two.text.contains("out_depth = drawn.depth;"), "{}", two.text);
        // The range of the depth is the view's, not a register of each draw.
        assert!(two.text.contains("baboon_draw_params.x") && !two.text.contains("c[16]"), "{}", two.text);
        linked(&two).unwrap();
        let one = translate_halo2(source, &[], None).unwrap();
        assert!(!one.text.contains("out_depth") && !one.text.contains("MRT_return"), "{}", one.text);
        assert!(one.text.contains("c[16].z") && !one.text.contains("baboon_draw_params"), "{}", one.text);
        linked(&one).unwrap();
        let plain = translate_halo2_with(FIXTURE, &[], None, with_depth).unwrap();
        assert!(!plain.text.contains("out_depth"), "{}", plain.text);
        linked(&plain).unwrap();
    }

    #[test]
    fn original_xbox_bias_changes_only_the_selected_sampler_calls() {
        let source = "\
DX11_sampler2D(0);
DX11_sampler2D(1);
float4 main(float4 tc : TEXCOORD0) : COLOR {
    return s0tex.Sample(s0, tc.xy) + DX11_tex2Dproj(s0, tc) + DX11_tex2D(s1, tc.xy);
}";
        let plain = translate_halo2(source, &[], None).unwrap();
        let biased = translate_halo2_with(source, &[], None, Halo2Variant { og_xbox_mip_slots: 1, ..Halo2Variant::default() }).unwrap();
        assert_eq!(plain.interface.textures, biased.interface.textures);
        assert!(!plain.text.contains("baboon_draw_params"));
        assert!(plain.text.contains("texture(s0,") && plain.text.contains("DX11_tex2Dproj(s0,"));
        assert!(biased.text.contains("h2_xbox_sample(s0,") && biased.text.contains("h2_xbox_sample_projected(s0,"));
        assert!(biased.text.contains("log2(baboon_draw_params.z / 480.0)"));
        assert!(biased.text.contains("DX11_tex2D(s1,"));
        assert!(!biased.text.contains("h2_xbox_sample_2d(s1,"));
        linked(&biased).unwrap();
    }

    #[test]
    fn cases_select_a_section_and_an_unknown_value_is_an_error() {
        let pick = |value| translate_halo2(FIXTURE, &cases(&[("variant", value)]), None);
        assert!(pick(1).unwrap().text.contains("return 1.0;"));
        assert!(pick(0).unwrap().text.contains("return r0;"));
        assert!(pick(2).is_err());
    }

    #[test]
    fn alpha_test_uses_the_pass_reference() {
        let test = AlphaTest { compare: AlphaCompare::Greater, reference: 0.5 };
        let text = translate_halo2(FIXTURE, &[], Some(test)).unwrap().text;
        assert!(text.contains("clip(r0.a - 0.5);"), "{text}");
    }

    /// The generated files' own shape: the comparison picks the branch.
    #[test]
    fn the_comparison_picks_its_branch() {
        let source = "#ifdef ALPHA_TEST\n#ifdef ALPHA_TEST_NOT_EQUAL\nnot_equal;\n#elif ALPHA_TEST_GREATER\ngreater;\n#elif ALPHA_TEST_LESS\nless;\n#endif\n#endif\n";
        let live = |compare| live_code(source, Some(AlphaTest { compare, reference: 0.0 }), false).unwrap();
        assert_eq!(live(AlphaCompare::NotEqual), ["not_equal;"]);
        assert_eq!(live(AlphaCompare::Greater), ["greater;"]);
        assert_eq!(live(AlphaCompare::Less), ["less;"]);
        assert!(live_code(source, None, false).unwrap().is_empty());
    }

    #[test]
    fn assignments_convert_as_hlsl_does() {
        let mut widths = HashMap::new();
        let convert = |text: &str, widths: &mut _| convert_assignments(text, widths);
        assert_eq!(convert("vec3 a, b;", &mut widths), "vec3 a, b;");
        assert_eq!(convert("a= 1.0;", &mut widths), "a= to3(1.0);");
        assert_eq!(convert("vec4 c= b.r;", &mut widths), "vec4 c= to4(b.r);");
        assert_eq!(convert("a.r= b.g= 0.0;", &mut widths), "a.r= to1(b.g= to1(0.0));");
        assert_eq!(convert("a.rg= f(x == 1.0);", &mut widths), "a.rg= to2(f(x == 1.0));");
        assert_eq!(statement("if (x) a = 1;", &mut widths), "if (x) a= to3(1.0);");
    }

    #[test]
    fn block_comments_do_not_reach_the_body() {
        assert_eq!(strip_block_comments("a/*\nb\n*/c/* open"), "ac");
        let source = format!("{FIXTURE}/*\nR0a= C0a*C1a\n*/");
        assert!(translate_halo2(&source, &[], None).is_ok());
    }

    #[test]
    fn array_indices_and_loop_counters_stay_integers() {
        assert_eq!(translate_statement("r0= tc[1].xy;"), "r0= tc[1].xy;");
        assert_eq!(translate_statement("r0= 1.5 + 2;"), "r0= 1.5 + 2.0;");
        assert_eq!(translate_statement("r0= 1.f / 2.f;"), "r0= 1. / 2.;");
        assert_eq!(translate_statement("for (int i = 0; i < 3; i++)"), "for (int i = 0; i < 3; i++)");
    }

    #[test]
    fn unbalanced_conditionals_are_errors() {
        assert!(live_code("#ifdef DX11\n", None, false).is_err());
        assert!(live_code("#endif\n", None, false).is_err());
    }

    #[test]
    fn an_unknown_directive_in_live_code_is_refused_rather_than_dropped() {
        assert!(live_code("#pragma once\na;\n", None, false).is_err());
        // A `#const` binding changes no code, and dead code may hold anything.
        assert_eq!(live_code("; remark\n#const C1.rgb= $tint\na;\n", None, false).unwrap(), ["a;"]);
        assert_eq!(live_code("#ifdef NOPE\n#if X\nb;\n#pragma once\n#endif\nc;\n#endif\nd;\n", None, false).unwrap(), ["d;"]);
    }

    #[test]
    fn an_exponent_stays_part_of_its_number() {
        assert_eq!(translate_statement("x = 1e-3 * y;"), "x = 1e-3 * y;");
        assert_eq!(translate_statement("x = 2.5E+2;"), "x = 2.5E+2;");
        assert_eq!(translate_statement("x = 2;"), "x = 2.0;");
    }

    #[test]
    fn a_reference_that_is_not_finite_still_spells_a_glsl_float() {
        assert_eq!(float_literal(0.5), "0.5");
        assert!(!float_literal(f32::NAN).contains("NaN"));
        assert!(!float_literal(f32::INFINITY).contains("inf"));
        assert!(!float_literal(f32::NEG_INFINITY).contains("inf"));
    }

    /// Every `#case` of a file as option sets.
    fn variants(source: &str) -> Vec<Vec<(Box<str>, i32)>> {
        let found: Vec<_> = source
            .lines()
            .filter(|line| line.starts_with("#case"))
            .map(|line| {
                line.split_whitespace()
                    .skip(1)
                    .filter_map(|pair| {
                        let (name, value) = pair.split_once('=')?;
                        Some((name.trim_start_matches('$').into(), value.parse().ok()?))
                    })
                    .collect()
            })
            .collect();
        if found.is_empty() { vec![Vec::new()] } else { found }
    }

    /// With `BLAM_TEST_H2EK`, every variant of every pixel shader the kit
    /// ships links with a vertex stage and passes naga, under each kind of
    /// alpha test, with a second target and without.
    #[test]
    fn every_kit_pixel_shader_validates() {
        let Some(root) = blam_tags::test_kits::kit_tags("BLAM_TEST_H2EK") else {
            return;
        };
        let shaders = std::path::Path::new(&root).join("rasterizer/pixel_shaders_dx9");
        let tests = [
            None,
            Some(AlphaTest { compare: AlphaCompare::Greater, reference: 0.5 }),
            Some(AlphaTest { compare: AlphaCompare::NotEqual, reference: 0.0 }),
        ];
        let (mut validated, mut incomplete, mut failures) = (0usize, 0usize, Vec::new());
        for entry in std::fs::read_dir(&shaders).unwrap().flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|extension| extension != "psh") {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let source = String::from_utf8_lossy(&std::fs::read(&path).unwrap()).into_owned();
            for (index, cases) in variants(&source).iter().enumerate() {
                for (alpha_test, depth_target) in tests.into_iter().flat_map(|test| [(test, false), (test, true)]) {
                    let variant = Halo2Variant { depth_target, ..Halo2Variant::default() };
                    let done = translate_halo2_with(&source, cases, alpha_test, variant).map_err(|fault| fault.why);
                    match done.map(|pixel| linked(&pixel)) {
                        Ok(Ok(())) => validated += 1,
                        Ok(Err(why)) => failures.push(format!("{name}#{index}: {}", why.lines().take(3).collect::<Vec<_>>().join(" "))),
                        Err(ShaderFaultKind::Translate(why)) if why == INCOMPLETE => incomplete += 1,
                        Err(why) => failures.push(format!("{name}#{index}: {why:?}")),
                    }
                }
            }
        }
        eprintln!("{validated} stages validated, {incomplete} incomplete in the kit");
        assert!(validated > 0, "no shaders under {}", shaders.display());
        assert!(failures.is_empty(), "{} failed:\n{}", failures.len(), failures.join("\n"));
    }
}
