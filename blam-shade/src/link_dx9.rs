//! Linking a pass of Halo CE or Halo 2: a vertex stage
//! ([`vertex_stages`](crate::translate::vertex_stages)) and a translated pixel
//! stage become two GLSL 450 texts with one interface
//! ([`crate::interface`]).
//!
//! Both come in as GLSL without `#version` and without places: `uniform vec4`
//! for each register or bank of them, `in` and `out` by name. The linker gives
//! them their places:
//!
//! - **Uniforms.** The `View` block is the header every stage of the preview
//!   can read (`baboon_draw_*`). A register is in the `Material` block and in
//!   the `Draw` block under one name, because which of them gives it depends
//!   on the pass: one that only the shader and the clock set is written to
//!   `Material`, one that changes with the draw to `Draw`. A component that is
//!   not 0 in `Draw` counts, else `Material`'s does, so a value that can become
//!   0 belongs into one of the two blocks alone. The rows only a draw knows
//!   (its placement, nodes, light and fog) are in `Draw` alone. A stage
//!   declares the blocks it reads, the vertex stage's members first: its text
//!   does not depend on the pixel stage's registers.
//! - **Inputs and outputs** have the fixed locations of their semantics. What
//!   nobody reads is not declared: WebGPU has room for 16 of each.
//! - **Clip space.** The vertex stage's `main` runs as it is, y up. The `main`
//!   the linker adds turns y over after it, as every stage of the renderer
//!   does. So a stage that reads the target at its own place computes it from
//!   an unturned `gl_Position`, and finds the row it is about to write.
//!
//! The vertex text ends with that `main`; the stage's own is
//! `baboon_stage_main`.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::engine_constants::{ConstantFamily, ConstantTable};
use crate::hlsl::emit::LinkedPass;
use crate::hlsl::wgpu_layout::{attribute_location, varying_location};
use crate::interface::{Attribute, BlockLifetime, Interpolation, UNIFORM_GROUP, UniformBlock, UniformMember, ValueType, Varying, WgpuInterface};
use crate::translate::Dx9Pixel;

/// The bank of a kit's vertex stage, for
/// [`write_register`](crate::uniform_writer::UniformWriter::write_register).
/// The pixel stage's registers are the bank `c`.
pub const VERTEX_BANK: &str = "vertex_c";

/// How a vertex stage meets its pixel stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dx9LinkRules {
    /// A kit's stage takes the view's matrix from its own registers `c0` to
    /// `c3`, which the pass writes. Without this they are read from the View
    /// row. Our own stages have no such registers.
    pub kit_clip: bool,
    /// The name of the vertex stage's registers, where they are not the pixel
    /// stage's: Direct3D 9 counts each stage's from 0.
    pub vertex_bank: Option<&'static str>,
    /// Every vertex lands on the far plane, as a sky's does.
    pub pin_far: bool,
}

/// Our vertex stages' inputs by semantic. A kit's are named by theirs. The
/// lightmap's and the transfer's share places: no stage reads both.
const ATTRIBUTES: [(&str, &str); 12] = [
    ("a_position", "POSITION0"),
    ("a_normal", "NORMAL0"),
    ("a_texcoord", "TEXCOORD0"),
    ("a_tangent", "TANGENT0"),
    ("a_binormal", "BINORMAL0"),
    ("a_node_indices", "BLENDINDICES0"),
    ("a_node_weights", "BLENDWEIGHT0"),
    ("a_lightmap_texcoord", "TEXCOORD1"),
    ("a_incident_radiosity", "TEXCOORD2"),
    ("a_lightmap_color", "COLOR0"),
    ("a_prt_cluster", "TEXCOORD1"),
    ("a_prt_weights", "TEXCOORD2"),
];

/// What passes between the stages, by semantic: `oD0`, `oD1`, `oT0` to `oT7`
/// and the fog.
pub(crate) const VARYINGS: [(&str, &str); 11] = [
    ("v_color0", "COLOR0"),
    ("v_color1", "COLOR1"),
    ("v_tc0", "TEXCOORD0"),
    ("v_tc1", "TEXCOORD1"),
    ("v_tc2", "TEXCOORD2"),
    ("v_tc3", "TEXCOORD3"),
    ("v_tc4", "TEXCOORD4"),
    ("v_tc5", "TEXCOORD5"),
    ("v_tc6", "TEXCOORD6"),
    ("v_tc7", "TEXCOORD7"),
    ("v_fog", "FOG0"),
];

/// Our stages' rows that the shader gives, and its animations: the maps'
/// rows, and Halo 2's `Vn10` to `Vn15`.
const SHADER_ROWS: [&str; 2] = ["u_texture_rows", "u_tints"];

/// The registers of a stage, in either.
const BANK: &str = "c";

/// A register the draw gives, or else the material.
const REGISTER: &str = "\
vec4 baboon_register(vec4 base, vec4 drawn) {
    return mix(base, drawn, notEqual(drawn, vec4(0.0)));
}
";

/// The rows of the view's matrix, as registers `c0` to `c3` hold them.
const VIEW_ROW: &str = "\
vec4 baboon_view_row(int at) {
    mat4 view = transpose(baboon_draw_view_projection);
    return at == 0 ? view[0] : at == 1 ? view[1] : at == 2 ? view[2] : view[3];
}
";

/// A loose uniform: one row, or `rows` of them.
struct Uniform<'a> {
    name: &'a str,
    rows: Option<u32>,
}

/// An input or output of a stage.
struct Port<'a> {
    name: &'a str,
    ty: ValueType,
    /// The type as the text spells it.
    glsl: &'a str,
    semantic: &'a str,
}

/// A stage's text taken apart: what it declares, and the rest.
struct Parts<'a> {
    uniforms: Vec<Uniform<'a>>,
    inputs: Vec<Port<'a>>,
    outputs: Vec<Port<'a>>,
    body: String,
}

impl<'a> Parts<'a> {
    fn of(text: &'a str) -> Result<Self, String> {
        let mut parts = Self { uniforms: Vec::new(), inputs: Vec::new(), outputs: Vec::new(), body: String::with_capacity(text.len()) };
        for line in text.lines() {
            let declared = |keyword: &str| line.trim().strip_prefix(keyword)?.strip_suffix(';');
            if let Some(uniform) = declared("uniform ") {
                parts.uniforms.push(Uniform::of(uniform)?);
            } else if let Some(input) = declared("in ") {
                parts.inputs.push(Port::of(input)?);
            } else if let Some(output) = declared("out ") {
                parts.outputs.push(Port::of(output)?);
            } else {
                parts.body.push_str(line);
                parts.body.push('\n');
            }
        }
        Ok(parts)
    }

    fn reads(&self, name: &str) -> bool {
        next_word(&self.body, name, 0).is_some()
    }

    /// Whether the text names a member of the View row.
    fn reads_view(&self, view: &UniformBlock) -> bool {
        view.members.iter().any(|member| self.reads(&member.name))
    }
}

impl<'a> Uniform<'a> {
    fn of(declared: &'a str) -> Result<Self, String> {
        let unreadable = || format!("a uniform that is no row of four: {declared}");
        let name = declared.strip_prefix("vec4 ").ok_or_else(unreadable)?.trim();
        match name.split_once('[') {
            Some((name, rows)) => {
                let rows = rows.trim_end().trim_end_matches(']').trim().parse().map_err(|_| unreadable())?;
                Ok(Self { name: name.trim_end(), rows: Some(rows) })
            }
            None => Ok(Self { name, rows: None }),
        }
    }
}

impl<'a> Port<'a> {
    fn of(declared: &'a str) -> Result<Self, String> {
        let (glsl, name) = declared.trim().split_once(' ').ok_or_else(|| format!("an input or output without a name: {declared}"))?;
        let ty = match glsl {
            "float" => ValueType::Float,
            "vec2" => ValueType::Vec2,
            "vec3" => ValueType::Vec3,
            "vec4" => ValueType::Vec4,
            _ => return Err(format!("an input or output of {glsl}: {declared}")),
        };
        let name = name.trim();
        let ours = ATTRIBUTES.iter().chain(&VARYINGS).find(|(known, _)| *known == name).map(|(_, semantic)| *semantic);
        let semantic = ours
            .or_else(|| name.strip_prefix("a_"))
            .or_else(|| name.strip_prefix("v_"))
            .ok_or_else(|| format!("{name} says nothing about its semantic"))?;
        Ok(Self { name, ty, glsl, semantic })
    }

    fn attribute(&self) -> Result<Attribute, String> {
        let location = attribute_location(self.semantic).ok_or_else(|| format!("no vertex has a {}", self.semantic))?;
        Ok(Attribute { semantic: self.semantic.to_owned(), location, ty: self.ty })
    }

    fn varying(&self) -> Result<Varying, String> {
        let location = varying_location(self.semantic).ok_or_else(|| format!("no place for a {} between the stages", self.semantic))?;
        Ok(Varying { semantic: self.semantic.to_owned(), location, ty: self.ty, interpolation: Interpolation::Smooth })
    }
}

/// A member of the pass's own blocks.
struct Member {
    /// As the interface has it.
    name: String,
    rows: Option<u32>,
    /// In `Material` too: see the module's doc.
    register: bool,
}

impl Member {
    fn is_in(&self, lifetime: BlockLifetime) -> bool {
        match lifetime {
            BlockLifetime::Material => self.register,
            BlockLifetime::Draw => true,
            BlockLifetime::View | BlockLifetime::Object => false,
        }
    }

    /// The blocks have no instance names, so what is in two of them needs two
    /// names in the text.
    fn glsl(&self, lifetime: BlockLifetime) -> String {
        if lifetime == BlockLifetime::Material {
            format!("material_{}", self.name)
        } else if self.register {
            format!("draw_{}", self.name)
        } else {
            self.name.clone()
        }
    }

    /// The register, or row `at` of the bank, wherever it was given.
    fn read(&self, at: Option<&str>) -> String {
        let [material, draw] = [BlockLifetime::Material, BlockLifetime::Draw].map(|lifetime| self.glsl(lifetime));
        match at {
            Some(at) => format!("baboon_register({material}[{at}], {draw}[{at}])"),
            None => format!("baboon_register({material}, {draw})"),
        }
    }

    /// The function that reads a bank by a computed row.
    fn row_reader(&self) -> String {
        format!("baboon_row_{}", self.name)
    }
}

/// The blocks a stage of these members declares.
fn blocks_text(members: &[Member]) -> String {
    let mut text = String::new();
    for lifetime in [BlockLifetime::Material, BlockLifetime::Draw] {
        let mut inside = members.iter().filter(|member| member.is_in(lifetime)).peekable();
        if inside.peek().is_none() {
            continue;
        }
        open_block(&mut text, lifetime);
        for member in inside {
            let name = member.glsl(lifetime);
            let _ = match member.rows {
                Some(rows) => writeln!(text, "    vec4 {name}[{rows}];"),
                None => writeln!(text, "    vec4 {name};"),
            };
        }
        text.push_str("};\n");
    }
    text
}

/// The View row as a block.
fn view_text(view: &UniformBlock) -> Result<String, String> {
    let mut text = String::new();
    open_block(&mut text, BlockLifetime::View);
    for member in &view.members {
        let ty = match member.ty {
            ValueType::Mat4 => "mat4",
            ValueType::Vec4 => "vec4",
            other => return Err(format!("{} of the View row is a {other:?}", member.name)),
        };
        let _ = writeln!(text, "    {ty} {};", member.name);
    }
    text.push_str("};\n");
    Ok(text)
}

fn open_block(text: &mut String, lifetime: BlockLifetime) {
    let _ = writeln!(text, "layout(std140, set = {UNIFORM_GROUP}, binding = {}) uniform baboon_{lifetime:?} {{", lifetime.binding());
}

/// The block as the interface reports it. All members are rows of four, so
/// they follow each other without gaps.
fn block(members: &[Member], lifetime: BlockLifetime) -> Option<UniformBlock> {
    let mut block = UniformBlock::default();
    for member in members.iter().filter(|member| member.is_in(lifetime)) {
        let count = member.rows.unwrap_or(1);
        let stride = if member.rows.is_some() { 16 } else { 0 };
        block.members.push(UniformMember { name: member.name.clone(), ty: ValueType::Vec4, offset: block.size, stride, count });
        block.size += 16 * count;
    }
    (!block.members.is_empty()).then_some(block)
}

/// A pass's two stages as one, by `rules`.
pub fn link_dx9(vertex: &str, pixel: &Dx9Pixel, rules: &Dx9LinkRules) -> Result<LinkedPass, String> {
    let vertex = Parts::of(vertex).map_err(|why| format!("the vertex stage: {why}"))?;
    let pixel_parts = Parts::of(&pixel.text).map_err(|why| format!("the pixel stage: {why}"))?;
    let view = ConstantTable::of(ConstantFamily::Dx9).block(BlockLifetime::View);

    let mut members = Vec::new();
    let vertex_body = vertex_reads(&vertex, rules, &mut members)?;
    let kit_bank = vertex.uniforms.iter().any(|uniform| uniform.name == BANK);
    let (vertex_text, attributes) = vertex_text(&vertex, &vertex_body, &pixel_parts, &view, &members, rules)?;

    let own = members.len();
    // A member `c1` would also take the vertex stage's register of that number
    // (`UniformWriter::write_register`), so two banks are two arrays.
    let pixel_body = pixel_reads(&pixel_parts, kit_bank || rules.vertex_bank.is_some(), &mut members)?;
    if members[own..].iter().any(|member| members[..own].iter().any(|known| known.name == member.name)) {
        return Err("both stages have registers of their own: the vertex stage's need another name".to_owned());
    }
    let (pixel_text, varyings) = pixel_text(&pixel_parts, &pixel_body, &vertex, &view, &members, members.len() > own)?;

    let mut interface = WgpuInterface {
        textures: pixel.interface.textures.clone(),
        samplers: pixel.interface.samplers.clone(),
        attributes,
        varyings,
        ..WgpuInterface::default()
    };
    interface.blocks[BlockLifetime::Material as usize] = block(&members, BlockLifetime::Material);
    interface.blocks[BlockLifetime::Draw as usize] = block(&members, BlockLifetime::Draw);
    if declares_view(&vertex_text) || declares_view(&pixel_text) {
        interface.blocks[BlockLifetime::View as usize] = Some(view);
    }
    Ok(LinkedPass { vertex: vertex_text.into(), pixel: Some(pixel_text.into()), interface })
}

fn declares_view(text: &str) -> bool {
    text.contains(" uniform baboon_View {")
}

/// What the kit translator declares a vertex stage's registers with, on a line
/// of its own.
const LOOSE_BANK: &str = "uniform vec4 c[";

/// A stage's text before that declaration, its rows, and the text after it.
fn split_bank(text: &str) -> Option<(&str, u32, &str)> {
    let (start, _) = text.match_indices(LOOSE_BANK).find(|&(at, _)| at == 0 || text.as_bytes()[at - 1] == b'\n')?;
    let (declared, after) = text[start + LOOSE_BANK.len()..].split_once("];\n")?;
    let rows: u32 = declared.parse().ok()?;
    (declared == rows.to_string()).then_some((&text[..start], rows, after))
}

/// Shorten a CE kit vertex bank before linking, keeping each register at its
/// original index. Everything other than the declaration is left as emitted.
pub(crate) fn trim_static_vertex_bank(text: &str) -> Option<String> {
    let (before, rows, after) = split_bank(text)?;
    let mut read = rows_read(before).ok()?;
    read.append(&mut rows_read(after).ok()?);
    let used = read.last()? + 1;
    (used < rows).then(|| format!("{before}{LOOSE_BANK}{used}];\n{after}"))
}

/// A stage's text with a bank that has a row for each of `registers`, in their
/// order, and no others. An error if it reads one that is not among them.
pub(crate) fn pack_vertex_bank(text: &str, registers: &[u32]) -> Result<String, String> {
    let (before, _, after) = split_bank(text).ok_or("it has no bank of registers")?;
    let packed = |part: &str| packed_reads(part, BANK, registers, &|_| None);
    Ok(format!("{}{LOOSE_BANK}{}];\n{}", packed(before)?, registers.len(), packed(after)?))
}

/// The registers `c` that `text` reads. An error if it works one out.
pub(crate) fn rows_read(text: &str) -> Result<BTreeSet<u32>, String> {
    let mut rows = BTreeSet::new();
    let mut computed = None;
    replace_reads(text, BANK, true, &mut |at| {
        let at = at.unwrap_or_default();
        match static_vertex_row(at) {
            Some(row) => {
                rows.insert(row);
            }
            None => computed = Some(at.to_owned()),
        }
        format!("{BANK}[{at}]")
    })?;
    match computed {
        Some(row) => Err(format!("it reads a register whose number it works out: c[{row}]")),
        None => Ok(rows),
    }
}

/// `text` with its registers read from the array `packed`, which has a row for
/// each of `registers`, in their order. `own` gives those that have their value
/// from elsewhere. An error if it reads any other.
pub(crate) fn packed_reads(text: &str, packed: &str, registers: &[u32], own: &dyn Fn(u32) -> Option<String>) -> Result<String, String> {
    let mut unknown = None;
    let text = replace_reads(text, BANK, true, &mut |at| {
        let at = at.unwrap_or_default();
        let read = static_vertex_row(at).and_then(|row| {
            own(row).or_else(|| registers.iter().position(|&known| known == row).map(|place| format!("{packed}[{place}]")))
        });
        read.unwrap_or_else(|| {
            unknown = Some(format!("c[{at}] is no register the game fills for this shader"));
            String::new()
        })
    })?;
    match unknown {
        Some(why) => Err(why),
        None => Ok(text),
    }
}

/// Recognize just the decimal literals and parenthesized sums emitted for
/// CE's register-offset macros. Reject other syntax and signed overflow.
pub(crate) fn static_vertex_row(row: &str) -> Option<u32> {
    fn term(rest: &mut &str, depth: u8) -> Option<i32> {
        *rest = rest.trim_ascii_start();
        if let Some(inner) = rest.strip_prefix('(') {
            *rest = inner;
            let value = sum(rest, depth.checked_sub(1)?)?;
            *rest = rest.trim_ascii_start().strip_prefix(')')?;
            return Some(value);
        }
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let (literal, after) = rest.split_at(digits);
        if literal.len() > 1 && literal.starts_with('0') {
            return None;
        }
        *rest = after;
        literal.parse().ok()
    }

    fn sum(rest: &mut &str, depth: u8) -> Option<i32> {
        let mut total = term(rest, depth)?;
        while let Some(after) = rest.trim_ascii_start().strip_prefix('+') {
            *rest = after;
            total = total.checked_add(term(rest, depth)?)?;
        }
        Some(total)
    }

    let mut rest = row;
    let value = sum(&mut rest, 32)?;
    rest.trim_ascii().is_empty().then_some(value as u32)
}

/// The vertex stage's body with its registers read from the blocks, `members`
/// filled with those it reads, and the functions it needs in front.
fn vertex_reads(vertex: &Parts<'_>, rules: &Dx9LinkRules, members: &mut Vec<Member>) -> Result<String, String> {
    let mut body = vertex.body.clone();
    let mut functions = String::new();
    for uniform in vertex.uniforms.iter().filter(|uniform| vertex.reads(uniform.name)) {
        let bank = uniform.name == BANK;
        let name = if bank { rules.vertex_bank.unwrap_or(BANK) } else { uniform.name };
        let member = Member { name: name.to_owned(), rows: uniform.rows, register: bank || SHADER_ROWS.contains(&uniform.name) };
        if member.register {
            let of_view = bank && !rules.kit_clip;
            let mut computed = false;
            body = replace_reads(&body, uniform.name, uniform.rows.is_some(), &mut |at| match at {
                // The registers of Halo CE's headers are sums: `c[(18 + 0)]`.
                Some(at) => match static_vertex_row(at).filter(|row| uniform.rows.is_some_and(|rows| *row < rows)) {
                    Some(row) if of_view && row < 4 => format!("baboon_view_row({row})"),
                    Some(row) => member.read(Some(&row.to_string())),
                    None => {
                        computed = true;
                        format!("{}(int({at}))", member.row_reader())
                    }
                },
                None => member.read(None),
            })?;
            if computed {
                let early = if of_view { "    if (at < 4) {\n        return baboon_view_row(at);\n    }\n" } else { "" };
                let _ = write!(functions, "vec4 {}(int at) {{\n{early}    return {};\n}}\n", member.row_reader(), member.read(Some("at")));
            }
        }
        members.push(member);
    }
    Ok(with_functions(&functions, &body))
}

/// The pixel stage's body with its registers read from the blocks, and
/// `members` with them added: each by its number, or all as one array where
/// that is wanted, or needed for a computed row.
fn pixel_reads(pixel: &Parts<'_>, array: bool, members: &mut Vec<Member>) -> Result<String, String> {
    let Some(uniform) = pixel.uniforms.iter().find(|uniform| pixel.reads(uniform.name)) else {
        return Ok(pixel.body.clone());
    };
    let (true, Some(rows)) = (uniform.name == BANK && pixel.uniforms.len() == 1, uniform.rows) else {
        return Err(format!("the pixel stage: {} is no bank of registers", uniform.name));
    };
    let mut read = BTreeSet::new();
    let mut computed = false;
    replace_reads(&pixel.body, BANK, true, &mut |at| {
        match at.and_then(|at| at.parse::<u32>().ok()) {
            Some(row) => {
                read.insert(row);
            }
            None => computed = true,
        }
        String::new()
    })?;
    if let Some(row) = read.iter().find(|row| **row >= rows) {
        return Err(format!("the pixel stage reads c{row} of {rows}"));
    }
    if !array && !computed {
        members.extend(read.iter().map(|row| Member { name: format!("{BANK}{row}"), rows: None, register: true }));
        let body = replace_reads(&pixel.body, BANK, true, &mut |at| {
            Member { name: format!("{BANK}{}", at.unwrap_or("0")), rows: None, register: true }.read(None)
        })?;
        return Ok(with_functions("", &body));
    }
    let rows = if computed { rows } else { read.last().map_or(rows, |last| last + 1) };
    let bank = Member { name: BANK.to_owned(), rows: Some(rows), register: true };
    let body = replace_reads(&pixel.body, BANK, true, &mut |at| match at {
        Some(at) if at.parse::<u32>().is_err() => format!("{}(int({at}))", bank.row_reader()),
        at => bank.read(at),
    })?;
    let reader = if computed {
        format!("vec4 {}(int at) {{\n    return {};\n}}\n", bank.row_reader(), bank.read(Some("at")))
    } else {
        String::new()
    };
    members.push(bank);
    Ok(with_functions(&reader, &body))
}

/// `body` with the functions it reads registers by in front.
fn with_functions(functions: &str, body: &str) -> String {
    let mut text = String::with_capacity(functions.len() + body.len() + VIEW_ROW.len() + REGISTER.len());
    for (name, function) in [("baboon_view_row", VIEW_ROW), ("baboon_register", REGISTER)] {
        if word_count(functions, name) + word_count(body, name) > 0 {
            text.push_str(function);
        }
    }
    text.push_str(functions);
    text.push_str(body);
    text
}

/// The vertex stage, and the attributes it reads.
fn vertex_text(
    vertex: &Parts<'_>,
    body: &str,
    pixel: &Parts<'_>,
    view: &UniformBlock,
    members: &[Member],
    rules: &Dx9LinkRules,
) -> Result<(String, Vec<Attribute>), String> {
    const MAIN: &str = "void main()";
    if body.matches(MAIN).count() != 1 || word_count(body, "gl_Position") == 0 {
        return Err("the vertex stage: one main has to write gl_Position".to_owned());
    }
    // Passes that test depth equal against another's need the same positions
    // bit for bit.
    let mut text = String::from("#version 450 core\ninvariant gl_Position;\n");
    if vertex.reads_view(view) || word_count(body, "baboon_view_row") > 0 {
        text.push_str(&view_text(view)?);
    }
    text.push_str(&blocks_text(members));
    let mut attributes: Vec<Attribute> = Vec::new();
    for input in vertex.inputs.iter().filter(|input| vertex.reads(input.name)) {
        let attribute = input.attribute().map_err(|why| format!("the vertex stage: {why}"))?;
        if let Some(other) = attributes.iter().find(|other| other.location == attribute.location) {
            return Err(format!("the vertex stage: {} and {} share a place", other.semantic, attribute.semantic));
        }
        let _ = writeln!(text, "layout(location = {}) in {} {};", attribute.location, input.glsl, input.name);
        attributes.push(attribute);
    }
    for output in &vertex.outputs {
        if pixel.inputs.iter().any(|input| input.semantic == output.semantic && pixel.reads(input.name)) {
            let location = output.varying()?.location;
            let _ = writeln!(text, "layout(location = {location}) out {} {};", output.glsl, output.name);
        } else {
            let _ = writeln!(text, "{} {};", output.glsl, output.name);
        }
    }
    text.push_str(&body.replacen(MAIN, "void baboon_stage_main()", 1));
    text.push_str("void main() {\n    baboon_stage_main();\n");
    if rules.pin_far {
        // Depth is reversed: the far plane is at 0.
        text.push_str("    gl_Position.z = 0.0;\n");
    }
    text.push_str("    gl_Position.y = -gl_Position.y;\n}\n");
    Ok((text, attributes))
}

/// The pixel stage, and what it takes from the vertex stage.
fn pixel_text(
    pixel: &Parts<'_>,
    body: &str,
    vertex: &Parts<'_>,
    view: &UniformBlock,
    members: &[Member],
    reads_registers: bool,
) -> Result<(String, Vec<Varying>), String> {
    let mut text = String::from("#version 450 core\n");
    if pixel.reads_view(view) {
        text.push_str(&view_text(view)?);
    }
    if reads_registers {
        text.push_str(&blocks_text(members));
    }
    let mut varyings = Vec::new();
    for input in pixel.inputs.iter().filter(|input| pixel.reads(input.name)) {
        match vertex.outputs.iter().find(|output| output.semantic == input.semantic) {
            Some(output) if output.ty != input.ty => {
                return Err(format!("{} is a {} in the vertex stage and a {} in the pixel stage", input.semantic, output.glsl, input.glsl));
            }
            Some(_) => {
                let varying = input.varying()?;
                let _ = writeln!(text, "layout(location = {}) in {} {};", varying.location, input.glsl, input.name);
                varyings.push(varying);
            }
            // Direct3D leaves what no vertex stage writes undefined; its
            // drivers read an unwritten register as 0.
            None => {
                let _ = writeln!(text, "{0} {1} = {0}(0.0);", input.glsl, input.name);
            }
        }
    }
    text.push_str(body);
    Ok((text, varyings))
}

/// `text` with each read of the uniform `name` as `read` writes it, which is
/// given the row of an array.
pub(crate) fn replace_reads(text: &str, name: &str, array: bool, read: &mut dyn FnMut(Option<&str>) -> String) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut done = 0;
    while let Some(at) = next_word(text, name, done) {
        out.push_str(&text[done..at]);
        done = at + name.len();
        if !array {
            out.push_str(&read(None));
            continue;
        }
        let rest = &text[done..];
        let open = done + rest.len() - rest.trim_start().len();
        let close = open + closing_bracket(&text[open..]).ok_or_else(|| format!("{name} is read without a row"))?;
        // A row can be computed from another register.
        let row = replace_reads(&text[open + 1..close], name, true, &mut *read)?;
        out.push_str(&read(Some(row.trim())));
        done = close + 1;
    }
    out.push_str(&text[done..]);
    Ok(out)
}

/// Where the bracket `text` opens with closes.
fn closing_bracket(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (at, byte) in text.bytes().enumerate() {
        match byte {
            b'[' => depth += 1,
            b']' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(at);
                }
            }
            _ if depth == 0 => return None,
            _ => {}
        }
    }
    None
}

/// Where `name` next stands in `text` as a word that is no member (`o.name`).
fn next_word(text: &str, name: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let in_word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let mut from = from;
    while let Some(at) = text[from..].find(name).map(|offset| from + offset) {
        let end = at + name.len();
        let before = at.checked_sub(1).map(|at| bytes[at]);
        let after = bytes.get(end).copied();
        if !before.is_some_and(|byte| in_word(byte) || byte == b'.') && !after.is_some_and(in_word) {
            return Some(at);
        }
        from = end;
    }
    None
}

/// How often `name` stands in `text` as a word.
pub(crate) fn word_count(text: &str, name: &str) -> usize {
    let mut count = 0;
    let mut from = 0;
    while let Some(at) = next_word(text, name, from) {
        count += 1;
        from = at + name.len();
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlsl::emit::Stage;
    use crate::hlsl::naga_check::naga_check;

    const OURS: Dx9LinkRules = Dx9LinkRules { kit_clip: false, vertex_bank: None, pin_far: false };
    const KIT: Dx9LinkRules = Dx9LinkRules { kit_clip: true, vertex_bank: Some(VERTEX_BANK), pin_far: false };

    const VERTEX: &str = "\
in vec3 a_position;
in vec2 a_texcoord;
in vec4 a_node_weights;
out vec4 v_tc0;
out vec4 v_tc1;
out float v_fog;
uniform vec4 u_texture_rows[10];
uniform vec4 u_object[3];
uniform vec4 u_unread;
float row(int index, vec3 point) {
    return dot(u_texture_rows[index].xyz, point) + u_texture_rows[index].w;
}
void main() {
    vec3 position = a_position + vec3(u_object[0].w, u_object[1].w, u_object[2].w);
    gl_Position = baboon_draw_view_projection * vec4(position, 1.0);
    v_tc0 = vec4(row(0, vec3(a_texcoord, 0.0)), row(1, vec3(a_texcoord, 0.0)), 0.0, 1.0);
    v_tc1 = vec4((gl_Position.xy + gl_Position.w) * 0.5, gl_Position.ww);
    v_fog = 1.0;
}
";

    const KIT_VERTEX: &str = "\
uniform vec4 c[208];
in vec4 a_POSITION0;
in vec2 a_BLENDINDICES0;
out vec4 v_TEXCOORD0;
void main() {
    vec4 p = a_POSITION0;
    int node = int(a_BLENDINDICES0.x);
    v_TEXCOORD0 = p * c[18] + c[29 + node * 3];
    gl_Position = vec4(dot(p, c[0]), dot(p, c[1]), dot(p, c[2]), dot(p, c[3]));
}
";

    fn pixel(text: &str) -> Dx9Pixel {
        Dx9Pixel { text: text.to_owned(), interface: WgpuInterface::default(), registers: Box::default(), samplers: Box::default() }
    }

    fn one_input(body: &str) -> Dx9Pixel {
        pixel(&format!(
            "uniform vec4 c[32];\nin vec4 v_tc0;\nin vec4 v_tc7;\nlayout(location = 0) out vec4 out_color;\nvoid main() {{\n    out_color = {body};\n}}\n"
        ))
    }

    /// Both stages, each of them valid, with every member of its blocks where
    /// the interface has it.
    fn checked(linked: &LinkedPass) -> (&str, &str) {
        let pixel = linked.pixel.as_deref().expect("a pixel stage");
        for (text, stage) in [(&*linked.vertex, Stage::Vertex), (pixel, Stage::Pixel)] {
            let module = naga_check(text, stage).unwrap_or_else(|why| panic!("{why}\n{text}"));
            for (_, global) in module.global_variables.iter().filter(|(_, global)| global.space == naga::AddressSpace::Uniform) {
                let binding = global.binding.as_ref().expect("a binding");
                assert_eq!(binding.group, UNIFORM_GROUP);
                let block = linked.interface.blocks[binding.binding as usize].as_ref().expect("a block of the interface");
                let naga::TypeInner::Struct { members, .. } = &module.types[global.ty].inner else { panic!("{text}") };
                for member in members {
                    let name = member.name.as_deref().unwrap_or_default();
                    let name = name.strip_prefix("material_").or_else(|| name.strip_prefix("draw_")).unwrap_or(name);
                    let known = block.members.iter().find(|known| known.name == name);
                    assert_eq!(known.map(|known| known.offset), Some(member.offset), "{name}\n{text}");
                }
            }
        }
        (&linked.vertex, pixel)
    }

    fn names(block: Option<&UniformBlock>) -> Vec<(&str, u32, u32)> {
        block.map_or_else(Vec::new, |block| block.members.iter().map(|member| (member.name.as_str(), member.offset, member.count)).collect())
    }

    /// Registers are in both blocks at the same places, the draw's own rows in
    /// one, and what neither stage reads in none.
    #[test]
    fn a_pass_has_its_registers_by_lifetime() {
        let linked = link_dx9(VERTEX, &one_input("v_tc0 * c[1] + c[16]"), &OURS).unwrap();
        let (vertex, pixel) = checked(&linked);
        let interface = &linked.interface;
        assert_eq!(interface.block(BlockLifetime::View).map(|view| view.size), Some(96));
        assert_eq!(names(interface.block(BlockLifetime::Material)), [("u_texture_rows", 0, 10), ("c1", 160, 1), ("c16", 176, 1)]);
        assert_eq!(
            names(interface.block(BlockLifetime::Draw)),
            [("u_texture_rows", 0, 10), ("u_object", 160, 3), ("c1", 208, 1), ("c16", 224, 1)]
        );
        assert!(interface.block(BlockLifetime::Object).is_none());
        assert!(!vertex.contains("c16") && pixel.contains("draw_c16"), "{vertex}\n{pixel}");
        let semantics: Vec<&str> = interface.attributes.iter().map(|attribute| attribute.semantic.as_str()).collect();
        assert_eq!(semantics, ["POSITION0", "TEXCOORD0"]);
        assert_eq!(interface.varyings.len(), 1, "only tc0 is read");
        assert!(vertex.contains("\nvec4 v_tc1;\n"), "an output nobody reads is no output: {vertex}");
    }

    /// The stage's own `main` sees the position as OpenGL has it; the turn is
    /// the last thing that happens.
    #[test]
    fn y_is_turned_after_the_stage() {
        let linked = link_dx9(VERTEX, &one_input("v_tc0"), &OURS).unwrap();
        assert!(linked.vertex.ends_with("void main() {\n    baboon_stage_main();\n    gl_Position.y = -gl_Position.y;\n}\n"));
        let sky = link_dx9(VERTEX, &one_input("v_tc0"), &Dx9LinkRules { pin_far: true, ..OURS }).unwrap();
        checked(&sky);
        assert!(sky.vertex.contains("    baboon_stage_main();\n    gl_Position.z = 0.0;\n"));
    }

    /// Each stage of the kit counts its registers from 0.
    #[test]
    fn a_kits_vertex_registers_are_apart() {
        let linked = link_dx9(KIT_VERTEX, &one_input("v_tc0 * c[1]"), &KIT).unwrap();
        checked(&linked);
        let draw = linked.interface.block(BlockLifetime::Draw);
        assert_eq!(names(draw), [(VERTEX_BANK, 0, 208), ("c", 3328, 2)]);
        assert!(linked.interface.block(BlockLifetime::View).is_none());
        // The same name for both would write one stage's values to the other.
        assert!(link_dx9(KIT_VERTEX, &one_input("v_tc0 * c[1]"), &Dx9LinkRules { vertex_bank: None, ..KIT }).is_err());
        let viewed = link_dx9(KIT_VERTEX, &one_input("v_tc0"), &Dx9LinkRules { kit_clip: false, ..KIT }).unwrap();
        let (vertex, _) = checked(&viewed);
        assert!(vertex.contains("dot(p, baboon_view_row(3))") && vertex.contains("if (at < 4) {"), "{vertex}");
        assert!(viewed.interface.block(BlockLifetime::View).is_some());
    }

    #[test]
    fn static_vertex_bank_trims_only_the_tail_in_both_blocks() {
        let source = KIT_VERTEX.replace("c[18]", "c[(10 + 2)]")
            .replace("c[29 + node * 3]", "c[(13 + (2 + 1))]");
        let trimmed = trim_static_vertex_bank(&source).expect("the last register read is c16");
        assert_eq!(trimmed, source.replace("c[208];", "c[17];"));

        let pixel = one_input("v_tc0 * c[1]");
        let full = link_dx9(&source, &pixel, &KIT).unwrap();
        let linked = link_dx9(&trimmed, &pixel, &KIT).unwrap();
        let (vertex, pixel) = checked(&linked);
        assert!(vertex.contains("draw_vertex_c[12]") && !vertex.contains("baboon_row_vertex_c"), "a sum is a known row: {vertex}");
        let restore = |text: &str| text.replace("vertex_c[17];", "vertex_c[208];");
        assert_eq!(restore(vertex), &*full.vertex);
        assert_eq!(restore(pixel), full.pixel.as_deref().unwrap());

        for lifetime in [BlockLifetime::Material, BlockLifetime::Draw] {
            let block = linked.interface.block(lifetime).unwrap();
            assert_eq!(names(Some(block)), [(VERTEX_BANK, 0, 17), ("c", 272, 2)]);
            assert_eq!(block.members[0].stride, 16);
            assert_eq!(block.size, 304);

            use crate::uniform_writer::UniformWriter;
            let mut bytes = vec![0; block.size as usize];
            let mut writer = UniformWriter::new(block, &mut bytes);
            writer.write_register(VERTEX_BANK, 16, [1.0; 4]);
            writer.write_register("c", 1, [2.0; 4]);
            writer.write_register(VERTEX_BANK, 18, [3.0; 4]);
            assert_eq!(&bytes[256..272], &[1.0f32.to_ne_bytes(); 4].concat());
            assert_eq!(&bytes[288..304], &[2.0f32.to_ne_bytes(); 4].concat());
        }
    }

    /// A packed bank has the given registers alone, in their order.
    #[test]
    fn a_packed_bank_has_only_its_registers() {
        let source = "uniform vec4 c[218];\nin vec4 a_POSITION0;\nvoid main() {\n    gl_Position = a_POSITION0 * c[(13 + 2)] + c[18] + c[13];\n}\n";
        assert_eq!(rows_read("c[(13 + 2)] + c[18] + c[13]"), Ok([13, 15, 18].into()));
        let packed = pack_vertex_bank(source, &[13, 14, 15, 18]).unwrap();
        assert!(packed.starts_with("uniform vec4 c[4];\n") && packed.contains("a_POSITION0 * c[2] + c[3] + c[0];"), "{packed}");
        // One that the game does not fill, and one with a number worked out.
        assert!(pack_vertex_bank(source, &[13, 14, 15]).is_err());
        assert!(pack_vertex_bank(&source.replace("c[18]", "c[int(c[13].x)]"), &[13, 15]).is_err());
        assert!(rows_read("c[int(c[13].x)]").is_err());
        let own = |row: u32| (row == 18).then(|| "feed_c18".to_owned());
        assert_eq!(packed_reads("c[18] + c[15]", "kit_registers", &[15], &own), Ok("feed_c18 + kit_registers[0]".to_owned()));
    }

    #[test]
    fn a_dynamic_vertex_read_keeps_the_full_bank_even_with_static_reads() {
        for index in ["29 + node * 3", "int(c[19].x)", "node == 0 ? 1 : 2"] {
            let source = KIT_VERTEX.replace("29 + node * 3", index);
            assert!(trim_static_vertex_bank(&source).is_none(), "{index}");
            let linked = link_dx9(&source, &one_input("v_tc0 * c[1]"), &KIT).unwrap();
            let (vertex, _) = checked(&linked);
            assert!(vertex.contains("vec4 baboon_row_vertex_c(int at)"));
            assert_eq!(names(linked.interface.block(BlockLifetime::Draw)), [(VERTEX_BANK, 0, 208), ("c", 3328, 2)]);
        }
    }

    #[test]
    fn an_unproven_vertex_read_never_shortens_the_bank() {
        for index in [
            "0x10", "010", "16u", "int(16.0)", "17 - 1", "2 * 8", "-1", "(16 + )",
            "16/* comment */", "208", "4294967296", "2147483647 + 1",
        ] {
            let source = KIT_VERTEX.replace("29 + node * 3", index);
            assert!(trim_static_vertex_bank(&source).is_none(), "{index}");
        }
        let source = KIT_VERTEX.replace("c[29 + node * 3]", "c");
        assert!(trim_static_vertex_bank(&source).is_none(), "a whole-bank use");
        let source = KIT_VERTEX.replace("29 + node * 3", "207");
        assert!(trim_static_vertex_bank(&source).is_none(), "the declared tail is read");
    }

    /// A computed row keeps the whole bank, and can come from a register.
    #[test]
    fn a_computed_row_reads_the_bank() {
        let linked = link_dx9(VERTEX, &one_input("v_tc0 * c[int(c[19].x)]"), &OURS).unwrap();
        checked(&linked);
        assert!(names(linked.interface.block(BlockLifetime::Material)).contains(&("c", 160, 32)));
    }

    /// What the vertex stage does not write is 0. Another type, an attribute no
    /// vertex has and a stage without a position are mistakes.
    #[test]
    fn what_does_not_fit_is_told() {
        let linked = link_dx9(VERTEX, &one_input("v_tc0 + v_tc7"), &OURS).unwrap();
        let (_, text) = checked(&linked);
        assert!(text.contains("vec4 v_tc7 = vec4(0.0);"), "{text}");
        let float = pixel("in vec4 v_fog;\nlayout(location = 0) out vec4 out_color;\nvoid main() {\n    out_color = v_fog;\n}\n");
        assert!(link_dx9(VERTEX, &float, &OURS).is_err());
        assert!(link_dx9(&VERTEX.replace("a_texcoord", "a_bucket"), &one_input("v_tc0"), &OURS).is_err());
        assert!(link_dx9(&VERTEX.replace("gl_Position", "place"), &one_input("v_tc0"), &OURS).is_err());
        assert!(link_dx9(VERTEX, &one_input("v_tc0 * c[32]"), &OURS).is_err());
    }
}
