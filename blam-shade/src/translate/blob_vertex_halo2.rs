//! Halo 2's vertex shaders in front of its built-in pixel shaders.
//!
//! The pixel shaders that are only in the kit's executables become WGSL
//! ([`crate::dxbc`]), the `vertex_shader` tags HLSL and then GLSL. A pipeline
//! takes one of each as long as the outputs stand where the inputs are, which
//! is the table of [`varying_location`], not the one
//! [`link_dx9`](crate::link_dx9) gives two translated stages.
//!
//! The text is the first of a tag's `geometry classifications dx11`, which is
//! what MCC runs. Where it ends in `lerp(oPos, .., useW)` it works the depth out
//! again from `w`, as `c[10].z + c[10].w * oPos.w`.
//!
//! What the game writes into a vertex buffer on the CPU, a [`BlobFeed`] may
//! work out from a record: its statements run before the shader's own `main`
//! and give it its inputs.

use std::fmt::Write as _;
use std::sync::Arc;

use super::decorator_vertex_shaders_halo2::kit_vertex_stage;
use super::vertex_stages::{fault, read};
use crate::dxbc::wgsl::varying_location;
use crate::interface::{Attribute, BlockLifetime, STORAGE_GROUP, UNIFORM_GROUP, ValueType};
use crate::link_dx9::{packed_reads, rows_read};
use crate::shader_library::{ShaderFault, ShaderFile, ShaderSources};
use crate::stage::{ShaderStage, StageSource};

/// The first classification of a tag, which is the one these passes draw with.
const CODE: &str = "geometry classifications dx11[0]/code";

/// Where a vertex shader's inputs come from. The texts are GLSL and see
/// `mesh_<semantic>` (each of `attributes`), `feed_rows[n]` and
/// `feed_buffer[n]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlobFeed<'a> {
    /// What the mesh has: a semantic and its location. A value of fewer than
    /// four numbers is filled up with `(0, 0, 0, 1)`.
    pub attributes: &'a [(&'a str, u32)],
    /// Rows of the draw's block that the texts below read.
    pub rows: u32,
    /// Whether they read a storage buffer of `uvec4`.
    pub buffer: bool,
    /// Functions, in front of the shader.
    pub functions: &'a str,
    /// Statements, run before the shader.
    pub code: &'a str,
    /// Inputs of the shader by semantic, each with its value. One that is not
    /// here is the mesh's own, or `(0, 0, 0, 1)`.
    pub inputs: &'a [(&'a str, &'a str)],
    /// Registers that are no constant of the draw, each with its value: what
    /// the game sets once a draw and we draw many of at once.
    pub registers: &'a [(u32, &'a str)],
}

/// A `vertex_shader` tag's stage with its feed, for any pixel shader.
#[derive(Debug, Clone)]
pub struct BlobVertexShader {
    text: String,
    registers: Vec<u32>,
    attributes: Vec<Attribute>,
    feed_rows: u32,
    buffer: bool,
}

impl BlobVertexShader {
    /// The tag `name` (`rasterizer\vertex_shaders_dx9\screen_1_stage`).
    pub fn load(sources: &dyn ShaderSources, name: &str, feed: &BlobFeed<'_>) -> Result<Self, ShaderFault> {
        let file = ShaderFile::Tag { group: *b"vrtx", name: name.to_owned(), field: CODE };
        let source = read(&file, sources)?;
        Self::of(&source, feed).map_err(|why| fault(&file, why))
    }

    fn of(source: &str, feed: &BlobFeed<'_>) -> Result<Self, String> {
        let loose = kit_vertex_stage(source, &mut |_: &str, _: &str| None)?;
        let mut head = String::new();
        let mut body = String::new();
        let mut inputs = Vec::new();
        for line in loose.lines() {
            let declared = |rest: &str| {
                let (ty, name) = rest.trim_end_matches(';').rsplit_once(' ')?;
                Some((ty.to_owned(), name.to_owned()))
            };
            if let Some(uniform) = line.strip_prefix("uniform ") {
                if !uniform.starts_with("vec4 c[") {
                    return Err(format!("`{uniform}` is no bank of registers"));
                }
            } else if let Some((ty, name)) = line.strip_prefix("in ").and_then(declared) {
                if ty != "vec4" {
                    return Err(format!("the input {name} is a {ty}"));
                }
                let _ = writeln!(head, "vec4 {name} = vec4(0.0, 0.0, 0.0, 1.0);");
                inputs.push(name);
            } else if let Some((ty, name)) = line.strip_prefix("out ").and_then(declared) {
                match place(&name) {
                    Some(location) if ty == "vec4" => {
                        let _ = writeln!(head, "layout(location = {location}) out vec4 {name};");
                    }
                    Some(_) => return Err(format!("the output {name} is a {ty}")),
                    None => {
                        let _ = writeln!(head, "{ty} {name};");
                    }
                }
            } else {
                body.push_str(line);
                body.push('\n');
            }
        }
        const MAIN: &str = "void main()";
        if body.matches(MAIN).count() != 1 {
            return Err("it has no single main".to_owned());
        }

        let own = |row: u32| feed.registers.iter().any(|&(own, _)| own == row).then(|| format!("feed_c{row}"));
        let registers: Vec<u32> = rows_read(&body)?.into_iter().filter(|&row| own(row).is_none()).collect();
        let body = packed_reads(&body, "kit_registers", &registers, &own)?;

        let mut text = String::new();
        if feed.buffer {
            let _ = writeln!(text, "layout(std430, set = {STORAGE_GROUP}, binding = 0) readonly buffer FeedBuffer {{ uvec4 feed_buffer[]; }};");
        }
        for (semantic, location) in feed.attributes {
            let _ = writeln!(text, "layout(location = {location}) in vec4 mesh_{semantic};");
        }
        for (row, _) in feed.registers {
            let _ = writeln!(text, "vec4 feed_c{row};");
        }
        text.push_str(&head);
        text.push_str(feed.functions);
        text.push_str(&body.replacen(MAIN, "void kit_main()", 1));
        let _ = write!(text, "void main() {{\n{}", feed.code);
        for name in &inputs {
            let semantic = name.trim_start_matches("a_");
            if let Some((_, value)) = feed.inputs.iter().find(|(own, _)| *own == semantic) {
                let _ = writeln!(text, "    {name} = {value};");
            } else if feed.attributes.iter().any(|(own, _)| *own == semantic) {
                let _ = writeln!(text, "    {name} = mesh_{semantic};");
            }
        }
        for (row, value) in feed.registers {
            let _ = writeln!(text, "    feed_c{row} = {value};");
        }
        // Rows of every target run from the bottom of the picture up.
        text.push_str("    kit_main();\n    gl_Position.y = -gl_Position.y;\n}\n");
        let attributes = feed.attributes.iter();
        let attributes = attributes.map(|&(semantic, location)| Attribute { semantic: semantic.to_owned(), location, ty: ValueType::Vec4 });
        Ok(Self { text, registers, attributes: attributes.collect(), feed_rows: feed.rows, buffer: feed.buffer })
    }

    /// The stage in front of a pixel shader of `pixel_rows` rows of constants.
    /// The draw's block has those rows, then the feed's, then
    /// [`Self::registers`].
    pub fn stage(&self, pixel_rows: u32) -> Arc<ShaderStage> {
        let mut text = String::from("#version 450 core\n");
        let members = [("pixel_rows", pixel_rows), ("feed_rows", self.feed_rows), ("kit_registers", self.registers.len() as u32)];
        if members.iter().any(|&(_, rows)| rows > 0) {
            let _ = writeln!(text, "layout(std140, set = {UNIFORM_GROUP}, binding = {}) uniform DrawBlock {{", BlockLifetime::Draw as u32);
            for (name, rows) in members.into_iter().filter(|&(_, rows)| rows > 0) {
                let _ = writeln!(text, "    vec4 {name}[{rows}];");
            }
            text.push_str("};\n");
        }
        text.push_str(&self.text);
        ShaderStage::new("halo 2 kit vertex", StageSource::Glsl { source: text.into(), fragment: false }, "main")
    }

    /// The registers the shader reads, in the order of their rows in the block.
    pub fn registers(&self) -> &[u32] {
        &self.registers
    }

    /// Rows of the feed in the block.
    pub fn feed_rows(&self) -> u32 {
        self.feed_rows
    }

    pub fn attributes(&self) -> &[Attribute] {
        &self.attributes
    }

    /// Whether a draw binds a storage buffer.
    pub fn reads_buffer(&self) -> bool {
        self.buffer
    }
}

/// Where the pixel shader has the output `name` (`v_TEXCOORD3`), if it can read
/// it at all.
fn place(name: &str) -> Option<u32> {
    let semantic = name.strip_prefix("v_")?;
    let digits = semantic.find(|c: char| c.is_ascii_digit())?;
    let (semantic, index) = semantic.split_at(digits);
    varying_location(semantic, index.parse().ok()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlsl::emit::Stage;
    use crate::hlsl::naga_check::naga_check;

    const SHADER: &str = "\
struct VS_OUTPUT { float4 oPos : SV_POSITION; float4 oD0 : COLOR0; float4 oT3 : TEXCOORD3; float oPts : PSIZE; };
float4 c[208] : register(c0);
VS_OUTPUT main(float4 p : POSITION0, float4 t : TEXCOORD0, float4 d : COLOR0) {
    VS_OUTPUT o;
    o.oPos = float4(dot(p, c[0]), dot(p, c[1]), c[10].z, 1.0f);
    o.oD0 = c[202] * d;
    o.oT3 = t;
    o.oPts = 1.0f;
    return o;
}
";

    fn text(shader: &BlobVertexShader, rows: u32) -> String {
        let stage = shader.stage(rows);
        let text = stage.source().text().to_string();
        naga_check(&text, Stage::Vertex).unwrap_or_else(|why| panic!("{why}\n{text}"));
        text
    }

    /// Outputs stand where a built-in pixel shader has its inputs, and only the
    /// registers that are read take room behind its constants.
    #[test]
    fn outputs_and_registers_take_the_pixel_shaders_places() {
        let feed = BlobFeed { attributes: &[("POSITION0", 0), ("TEXCOORD0", 2)], ..BlobFeed::default() };
        let shader = BlobVertexShader::of(SHADER, &feed).expect("translated");
        assert_eq!(shader.registers().iter().copied().collect::<std::collections::BTreeSet<_>>(), [0, 1, 10, 202].into());
        let text = text(&shader, 3);
        assert!(text.contains("layout(location = 1) out vec4 v_COLOR0;") && text.contains("layout(location = 6) out vec4 v_TEXCOORD3;"), "{text}");
        assert!(text.contains("vec4 pixel_rows[3];") && text.contains("vec4 kit_registers[4];") && !text.contains("feed_rows"), "{text}");
        assert!(text.contains("a_TEXCOORD0 = mesh_TEXCOORD0;") && !text.contains("a_COLOR0 = mesh"), "{text}");
        assert!(!shader.stage(0).source().text().contains("pixel_rows"));
        assert!(!text.contains("PSIZE") && !text.contains("COLOR3"), "a point's size goes nowhere: {text}");
    }

    /// A feed gives inputs and registers from a buffer.
    #[test]
    fn a_feed_runs_before_the_shader() {
        let feed = BlobFeed {
            rows: 1,
            buffer: true,
            code: "    vec4 corner = uintBitsToFloat(feed_buffer[gl_VertexIndex]) + feed_rows[0];\n",
            inputs: &[("POSITION0", "corner")],
            registers: &[(202, "corner.wzyx")],
            ..BlobFeed::default()
        };
        let shader = BlobVertexShader::of(SHADER, &feed).expect("translated");
        assert!(shader.reads_buffer() && !shader.registers().contains(&202) && shader.attributes().is_empty());
        let text = text(&shader, 0);
        let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{what}: {text}"));
        assert!(at("feed_c202 = corner.wzyx;") < at("    kit_main();"), "{text}");
        assert!(at("a_POSITION0 = corner;") < at("    kit_main();"), "{text}");
    }
}
