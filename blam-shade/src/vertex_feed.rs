//! A translated pass whose vertices come from a storage buffer.
//!
//! The games write the corners of sprites, flares and widgets into a vertex
//! buffer on the CPU. Here they are records of a storage buffer, picked by the
//! vertex index: a [`VertexFeed`] puts a few statements in front of the kit's
//! own `main`, which give the stage its inputs. The kit's text stays as it is.
//!
//! Many quads are one draw. A constant that the game sets for each of them
//! ([`VertexFeed::constants`], [`VertexFeed::registers`]) is therefore worked
//! out with the corner, and reaches a pixel stage as a flat input.
//!
//! Halo 2's built-in pixel shaders have a feed of their own
//! ([`BlobFeed`](crate::translate::blob_vertex_halo2::BlobFeed)); both name the
//! buffer `feed_buffer`, so the same statements serve both.

use std::fmt::Write as _;
use std::sync::Arc;

use crate::interface::{
    BlockLifetime, STORAGE_GROUP, StorageBinding, TEXTURE_GROUP, TextureBinding, TextureKind, UNIFORM_GROUP, ValueType, texture_binding,
};
use crate::link_dx9::{VERTEX_BANK, static_vertex_row};
use crate::shader_library::TranslatedPass;
use crate::stage::{ShaderStage, StageSource};

/// The storage buffer, `uvec4` rows, in a pass's interface.
pub const FEED_BUFFER: &str = "feed_buffer";

/// Places between two stages. A feed takes the last free ones.
const PLACES: u32 = 16;

const MAIN: &str = "void main() {\n";

/// Where a vertex stage's inputs come from. The texts are GLSL and see
/// `feed_buffer[n]` and `gl_VertexIndex`, the statements also the stage's own
/// blocks.
#[derive(Debug, Clone, Copy, Default)]
pub struct VertexFeed<'a> {
    /// Textures that the statements read with `texelFetch`, by name.
    pub textures: &'a [&'a str],
    /// Functions, in front of the stage.
    pub functions: &'a str,
    /// Statements, run before the stage.
    pub code: &'a str,
    /// Inputs by semantic, each with a `vec4`, of which it takes as much as it
    /// has. One that is not here is `(0, 0, 0, 1)`.
    pub inputs: &'a [(&'a str, &'a str)],
    /// Registers of a Halo CE vertex shader that differ from quad to quad.
    pub registers: &'a [(u32, &'a str)],
    /// Constants of the pixel stage that differ from quad to quad, each with a
    /// `vec4` as the inputs. One that the stage does not have is passed over.
    pub constants: &'a [(&'a str, &'a str)],
}

impl VertexFeed<'_> {
    /// `pass` with its vertices from the buffer. It reads no vertex stream.
    pub fn apply(&self, pass: &TranslatedPass) -> Result<TranslatedPass, String> {
        let mut interface = (*pass.interface).clone();
        let mut head = String::new();
        let mut before = self.code.to_owned();

        if !interface.buffers.is_empty() {
            return Err("the stage has a buffer of its own".to_owned());
        }
        interface.buffers.push(StorageBinding { name: FEED_BUFFER.to_owned(), binding: 0 });
        let _ = writeln!(head, "layout(std430, set = {STORAGE_GROUP}, binding = 0) readonly buffer FeedBuffer {{ uvec4 {FEED_BUFFER}[]; }};");
        for name in self.textures {
            let place = interface.textures.len() as u32;
            let binding = texture_binding(place);
            let _ = writeln!(head, "layout(set = {TEXTURE_GROUP}, binding = {binding}) uniform texture2D {name};");
            interface.textures.push(TextureBinding { name: (*name).to_owned(), kind: TextureKind::D2, binding, sampler_slot: place });
        }

        // The pixel stage: a member of its block becomes an input.
        let fragment = match &pass.fragment {
            Some(stage) if !self.constants.is_empty() => {
                let mut text = glsl(stage)?.to_string();
                for (name, value) in self.constants {
                    let found = interface.blocks.iter_mut().flatten().flat_map(|block| &mut block.members).find(|member| member.name == *name);
                    let Some(member) = found else { continue };
                    let ty = float_type(member.ty).ok_or_else(|| format!("{name} is a {:?}", member.ty))?;
                    let taken = |place: &u32| interface.varyings.iter().any(|varying| varying.location == *place) || head.contains(&format!("(location = {place})"));
                    let place = (0..PLACES).rev().find(|place| !taken(place)).ok_or("no place is free between the stages")?;
                    let declared = format!("    {ty} {name};\n");
                    if text.matches(&declared).count() != 1 {
                        return Err(format!("the pixel stage does not declare {name} once"));
                    }
                    text = text.replace(&declared, &format!("    {ty} feed_unused_{name};\n"));
                    text = after_version(&text, &format!("layout(location = {place}) flat in {ty} {name};\n"))?;
                    member.name = format!("feed_unused_{name}");
                    let _ = writeln!(head, "layout(location = {place}) flat out {ty} feed_{name};");
                    let _ = writeln!(before, "    feed_{name} = ({value}){};", lanes(ty));
                }
                Some(ShaderStage::new(stage.label(), StageSource::Glsl { source: text.into(), fragment: true }, stage.entry()))
            }
            other => other.clone(),
        };

        // The vertex stage: its inputs become globals.
        let mut text = String::new();
        for line in glsl(&pass.vertex)?.lines() {
            match line.strip_prefix("layout(location = ").and_then(|line| line.split_once(") in ")) {
                Some((_, declared)) => {
                    let (ty, name) = declared.trim_end_matches(';').split_once(' ').ok_or_else(|| format!("an input without a name: {line}"))?;
                    let semantic = name.trim_start_matches("a_");
                    let value = self.inputs.iter().find(|(own, _)| *own == semantic).map_or("vec4(0.0, 0.0, 0.0, 1.0)", |&(_, value)| value);
                    if !matches!(ty, "float" | "vec2" | "vec3" | "vec4") {
                        return Err(format!("the input {name} is a {ty}"));
                    }
                    let _ = writeln!(text, "{ty} {name};");
                    let _ = writeln!(before, "    {name} = ({value}){};", lanes(ty));
                }
                None => {
                    text.push_str(line);
                    text.push('\n');
                }
            }
        }
        interface.attributes.clear();
        for (row, value) in self.registers {
            text = own_register(&text, *row)?;
            let _ = writeln!(head, "vec4 feed_c{row};");
            let _ = writeln!(before, "    feed_c{row} = {value};");
        }
        head.push_str(self.functions);
        let text = after_version(&text, &head)?;
        let main = text.rfind(MAIN).filter(|_| text.matches(MAIN).count() == 1).ok_or("the vertex stage has no single main")? + MAIN.len();
        let text = format!("{}{before}{}", &text[..main], &text[main..]);

        Ok(TranslatedPass {
            vertex: ShaderStage::new(pass.vertex.label(), StageSource::Glsl { source: text.into(), fragment: false }, pass.vertex.entry()),
            fragment,
            interface: Arc::new(interface),
            family: pass.family,
            scope: pass.scope,
            unknown: pass.unknown.clone(),
            registers: pass.registers.clone(),
            samplers: pass.samplers.clone(),
        })
    }
}

fn glsl(stage: &ShaderStage) -> Result<&Arc<str>, String> {
    match stage.source() {
        StageSource::Glsl { source, .. } => Ok(source),
        StageSource::Wgsl(_) | StageSource::Compute(_) => Err(format!("{} is not translated GLSL", stage.label())),
    }
}

/// What a value of `ty` takes of a `vec4`.
fn lanes(ty: &str) -> &'static str {
    match ty {
        "float" => ".x",
        "vec2" => ".xy",
        "vec3" => ".xyz",
        _ => "",
    }
}

fn float_type(ty: ValueType) -> Option<&'static str> {
    match ty {
        ValueType::Float => Some("float"),
        ValueType::Vec2 => Some("vec2"),
        ValueType::Vec3 => Some("vec3"),
        ValueType::Vec4 => Some("vec4"),
        _ => None,
    }
}

/// `text` with `lines` behind its first line, the version.
fn after_version(text: &str, lines: &str) -> Result<String, String> {
    let (version, rest) = text.split_once('\n').filter(|(version, _)| version.starts_with("#version")).ok_or("the stage names no version")?;
    Ok(format!("{version}\n{lines}{rest}"))
}

/// `text` with the reads of vertex register `row`
/// ([`link_dx9`](crate::link_dx9)) turned to `feed_c<row>`.
fn own_register(text: &str, row: u32) -> Result<String, String> {
    let open = format!("baboon_register(material_{VERTEX_BANK}[");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut found = false;
    while let Some(at) = rest.find(&open) {
        let (before, read) = rest.split_at(at);
        out.push_str(before);
        let place = read[open.len()..].split_once(']').map(|(place, _)| place);
        let whole = place.map(|place| format!("{open}{place}], draw_{VERTEX_BANK}[{place}])"));
        match (place, whole) {
            (Some(place), Some(whole)) if static_vertex_row(place) == Some(row) && read.starts_with(&whole) => {
                let _ = write!(out, "feed_c{row}");
                rest = &read[whole.len()..];
                found = true;
            }
            _ => {
                out.push_str(&open);
                rest = &read[open.len()..];
            }
        }
    }
    out.push_str(rest);
    if found { Ok(out) } else { Err(format!("the vertex stage does not read c{row}")) }
}

/// The WGSL of a built-in Halo 2 pixel shader
/// ([`remap`](crate::interface::remap)) with rows of its constants taken from
/// flat inputs: `rows` are each a row and its place between the stages. No block
/// is left; the other rows read 0.
pub fn constants_from_stage(text: &str, rows: &[(u32, u32)]) -> Result<String, String> {
    let mut fields = String::new();
    let mut code = String::new();
    for (row, place) in rows {
        let _ = writeln!(fields, "    @location({place}) @interpolate(flat) feed_c{row}: vec4<f32>,");
        let _ = writeln!(code, "    cb0.v[{row}] = bitcast<vec4<u32>>(input.feed_c{row});");
    }
    let block = format!("@group({UNIFORM_GROUP}) @binding({}) var<uniform> cb0:", BlockLifetime::Draw.binding());
    let mut text = text.to_owned();
    for (from, to) in [
        (block.as_str(), "var<private> cb0:".to_owned()),
        ("struct In {\n", format!("struct In {{\n{fields}")),
        ("fn ps_main(input: In) -> Out {\n", format!("fn ps_main(input: In) -> Out {{\n{code}")),
    ] {
        if text.matches(from).count() != 1 {
            return Err(format!("the translation does not have `{}` once", from.trim_end()));
        }
        text = text.replace(from, &to);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_constants::{ConstantFamily, PassScope};
    use crate::hlsl::emit::Stage;
    use crate::hlsl::naga_check::naga_check;
    use crate::interface::{Attribute, UniformBlock, UniformMember, WgpuInterface};

    const VERTEX: &str = "\
#version 450 core
invariant gl_Position;
layout(std140, set = 3, binding = 1) uniform baboon_Material {
    vec4 material_vertex_c[20];
};
layout(std140, set = 3, binding = 3) uniform baboon_Draw {
    vec4 draw_vertex_c[20];
};
vec4 baboon_register(vec4 base, vec4 drawn) {
    return mix(base, drawn, notEqual(drawn, vec4(0.0)));
}
layout(location = 0) in vec3 a_POSITION0;
layout(location = 2) in vec2 a_TEXCOORD0;
layout(location = 0) out vec2 v_TEXCOORD0;
void baboon_stage_main() {
    gl_Position = vec4(a_POSITION0, 1.0) * baboon_register(material_vertex_c[(18 + 0)], draw_vertex_c[(18 + 0)]) + baboon_register(material_vertex_c[1], draw_vertex_c[1]);
    v_TEXCOORD0 = a_TEXCOORD0;
}
void main() {
    baboon_stage_main();
    gl_Position.y = -gl_Position.y;
}
";

    const PIXEL: &str = "\
#version 450 core
layout(std140, set = 3, binding = 3) uniform hlsl_Draw {
    vec4 tint;
    float legacy;
};
layout(location = 0) in vec2 v_TEXCOORD0;
layout(location = 0) out vec4 o_target0;
void main() {
    o_target0 = tint * legacy + v_TEXCOORD0.xyxy;
}
";

    fn pass() -> TranslatedPass {
        let member = |name: &str, ty, offset| UniformMember { name: name.to_owned(), ty, offset, stride: 0, count: 1 };
        let mut interface = WgpuInterface { attributes: vec![Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Vec3 }], ..WgpuInterface::default() };
        interface.blocks[BlockLifetime::Draw as usize] =
            Some(UniformBlock { size: 32, members: vec![member("tint", ValueType::Vec4, 0), member("legacy", ValueType::Float, 16)] });
        let stage = |source: &str, fragment| ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment }, "main");
        TranslatedPass {
            vertex: stage(VERTEX, false),
            fragment: Some(stage(PIXEL, true)),
            interface: Arc::new(interface),
            family: ConstantFamily::Dx9,
            scope: PassScope::Screen,
            unknown: Box::default(),
            registers: Box::default(),
            samplers: Box::default(),
        }
    }

    const FEED: VertexFeed<'static> = VertexFeed {
        textures: &["feed_counts"],
        functions: "vec4 record(int at) { return uintBitsToFloat(feed_buffer[at]); }\n",
        code: "    vec4 place = record(int(gl_VertexIndex)) + texelFetch(feed_counts, ivec2(0, 0), 0);\n",
        inputs: &[("POSITION0", "place")],
        registers: &[(18, "draw_vertex_c[18] * place")],
        constants: &[("tint", "place"), ("legacy", "place"), ("not there", "place")],
    };

    #[test]
    fn a_fed_pass_reads_a_buffer_and_no_stream() {
        let fed = FEED.apply(&pass()).expect("both stages are translated ones");
        let text = fed.vertex.source().text();
        naga_check(text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
        assert!(!text.contains(") in "), "{text}");
        assert!(text.contains("vec4(a_POSITION0, 1.0) * feed_c18 + baboon_register(material_vertex_c[1]"), "only c18 is the quad's own: {text}");
        let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{what}: {text}"));
        assert!(at("    a_POSITION0 = (place).xyz;") < at("    baboon_stage_main();\n"), "{text}");
        assert!(at("    a_TEXCOORD0 = (vec4(0.0, 0.0, 0.0, 1.0)).xy;") < at("    baboon_stage_main();\n"), "{text}");
        assert!(fed.interface.attributes.is_empty());
        assert_eq!(fed.interface.buffers, [StorageBinding { name: FEED_BUFFER.to_owned(), binding: 0 }]);
        assert_eq!(fed.interface.textures[0].name, "feed_counts");
    }

    #[test]
    fn a_quads_own_constants_reach_the_pixel_stage_flat() {
        let fed = FEED.apply(&pass()).expect("both stages are translated ones");
        let vertex = fed.vertex.source().text();
        let pixel = fed.fragment.as_ref().expect("the pass has a pixel stage").source().text();
        naga_check(pixel, Stage::Pixel).unwrap_or_else(|why| panic!("{why}\n{pixel}"));
        for (place, declared) in [(15, "vec4 tint;"), (14, "float legacy;")] {
            assert!(pixel.contains(&format!("layout(location = {place}) flat in {declared}")), "{pixel}");
            assert!(vertex.contains(&format!("layout(location = {place}) flat out ")), "{vertex}");
        }
        // The block keeps its shape, and nobody can set what is not read.
        assert!(pixel.contains("    vec4 feed_unused_tint;\n    float feed_unused_legacy;\n"), "{pixel}");
        assert!(fed.interface.members().all(|(_, member)| member.name.starts_with("feed_unused_")));
    }

    #[test]
    fn a_register_that_is_not_read_is_an_error() {
        let feed = VertexFeed { registers: &[(7, "vec4(0.0)")], ..VertexFeed::default() };
        assert!(feed.apply(&pass()).is_err_and(|why| why.contains("c7")));
    }

    #[test]
    fn a_built_in_shader_takes_rows_from_its_vertex_stage() {
        let text = "\
struct Cb0 { v: array<vec4<u32>, 3> }
@group(3) @binding(3) var<uniform> cb0: Cb0;
struct In {
    @builtin(position) position: vec4<f32>,
}
struct Out {
    @location(0) o0: vec4<f32>,
}
@fragment
fn ps_main(input: In) -> Out {
    return Out(bitcast<vec4<f32>>(cb0.v[2]));
}
";
        let moved = constants_from_stage(text, &[(2, 14)]).expect("it has each of the three once");
        let module = naga::front::wgsl::parse_str(&moved).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&moved)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}"));
        assert!(!moved.contains("var<uniform>"), "{moved}");
        assert!(constants_from_stage(&moved, &[(2, 14)]).is_err(), "it has no block any more");
    }
}
