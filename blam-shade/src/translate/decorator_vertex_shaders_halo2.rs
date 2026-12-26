//! The kits' own vertex shaders as stages for [`link_dx9`](crate::link_dx9).
//!
//! A Halo 2 `vertex_shader` tag keeps the HLSL of each geometry
//! classification ("asm-converted vs 2.0", every constant in one `float4
//! c[208]`) in its `code`. Halo CE's kit has files that are written alike.
//!
//! Which classification draws a decorator is its class's, not its shader's
//! (MCC `halo2_tag_test`'s `sub_94BB80`): a model draws through the rigid
//! one, a screen-facing quad the seventh, an axis-rotating quad the eighth,
//! a cross quad the first, and a decal `decorator_decal`'s first. The dx11
//! classifications are translated, which are what MCC runs. They work the
//! depth out again through an engine constant (`c[10]`, [`OWN_DEPTH`]).

use std::fmt::Write as _;

use crate::engine_constants::{ConstantFamily, PassScope};
use crate::hlsl::emit::{ScreenCoordinates, Stage, TranslateOptions, translate};
use crate::hlsl::parse::parse;
use crate::hlsl::pre::{Include, Preprocessor};
use crate::link_dx9::{VARYINGS, replace_reads};

/// The inputs a vertex of Halo 2 can have. Its `TEXCOORD2` is the way the
/// light comes in, which the shaders call `COLOR1`; `TEXCOORD2` is something
/// else to them (`isq select`), so neither is fed. `BINORMAL1` is a sprite's
/// second frame: of the kit's stages, only `particle` reads it.
const FED: [&str; 12] = [
    "POSITION0", "NORMAL0", "TEXCOORD0", "TANGENT0", "BINORMAL0", "BLENDINDICES0", "BLENDWEIGHT0", "TEXCOORD1", "COLOR0", "TEXCOORD4", "TEXCOORD5",
    "BINORMAL1",
];

/// `c[10]`, from which MCC works the depth out again as `c10.z + c10.w * w`.
/// The view here has its depth the other way round and gives it whole in c2.
pub(super) const OWN_DEPTH: &str = "vec4(0.0, 0.0, l_oPos.z, 0.0)";

/// `main` of a kit's vertex shader as GLSL with loose registers and names by
/// semantic. The position leaves as the source computes it.
pub(super) fn kit_vertex_stage(source: &str, include: &mut Include<'_>) -> Result<String, String> {
    let tokens = Preprocessor::new(&[], include).run(source)?;
    let options = TranslateOptions {
        arguments: &[],
        integer_inputs: &[],
        instance_vertices: None,
        lod_bias: false,
        constants: ConstantFamily::Dx9,
        scope: PassScope::Surface,
        // The linker turns y, once for every stage.
        screen: ScreenCoordinates::SourceRows,
        turned_dfdy: false,
        loaded: &[],
    };
    let translated = translate(&parse(&tokens)?, "main", Stage::Vertex, &options)?;
    Ok(loose(&translated.source))
}

/// An emitted stage without its places: those are the linker's to give.
fn loose(emitted: &str) -> String {
    let mut out = String::with_capacity(emitted.len());
    let mut in_block = false;
    for line in emitted.lines() {
        let code = line.trim();
        if in_block {
            in_block = code != "};";
            if in_block {
                let _ = writeln!(out, "uniform {code}");
            }
        } else if code.starts_with("layout(std140") {
            in_block = true;
        } else if let Some((_, declared)) = code.strip_prefix("layout(location = ").and_then(|place| place.split_once(") ")) {
            let _ = writeln!(out, "{declared}");
        } else if !code.starts_with("#version") && !code.starts_with("//") && code != "invariant gl_Position;" {
            let _ = writeln!(out, "{line}");
        }
    }
    out
}

/// Halo 2's stage as its pixel stages take it: every output, one the source
/// does not write as the preview's own stages leave it, and Direct3D's value
/// in an input no vertex has.
///
/// A stage that works out its clip position may hand on where that is on the
/// screen, to read a target there, by Direct3D's rows, which run down. The
/// renderer's run up. `c[1]` is the view's y row in every vertex shader of the
/// kit and is read for nothing else, so the source computes with y turned and
/// the position is turned back once it is done.
pub(super) fn as_dx9_stage(source: &str) -> String {
    let mut turned = false;
    let read = replace_reads(source, "c", true, &mut |row| {
        let row = row.unwrap_or("0");
        if row == "1" {
            turned = true;
            return "(-c[1])".to_owned();
        }
        if row == "10" {
            return OWN_DEPTH.to_owned();
        }
        format!("c[{row}]")
    });
    // Without registers there is nothing to replace.
    let mut source = read.unwrap_or_else(|_| source.to_owned());
    let inputs: Vec<String> = source.lines().filter(|line| line.starts_with("in ")).map(str::to_owned).collect();
    for input in inputs {
        let Some((ty, name)) = input.trim_start_matches("in ").trim_end_matches(';').split_once(' ') else { continue };
        if name.strip_prefix("a_").is_some_and(|semantic| !FED.contains(&semantic)) {
            source = source.replacen(&input, &format!("{ty} {name} = {};", unfed(ty)), 1);
        }
    }

    dx9_outputs(source, "", &StageEnds { turned, after: "" })
}

/// Give a CE kit shader the same varying widths as the linked pixel stage.
pub(super) fn as_halo1_stage(source: &str) -> String {
    dx9_outputs(source.to_owned(), "", &StageEnds { turned: false, after: "" })
}

/// What a stage needs once its own text has run.
pub(super) struct StageEnds<'a> {
    /// The text works with the view's y row turned over, and its position is
    /// turned back.
    pub(super) turned: bool,
    /// Statements on the varyings, by the names the linker knows.
    pub(super) after: &'a str,
}

/// `source` with its outputs named as the linker knows them, and a `main` that
/// runs the statements `feed`, then the text's own.
pub(super) fn dx9_outputs(mut source: String, feed: &str, ends: &StageEnds<'_>) -> String {
    let mut declarations = String::new();
    let mut before = feed.to_owned();
    let mut after = String::new();
    if ends.turned {
        after.push_str("    gl_Position.y = -gl_Position.y;\n");
    }
    for (varying, semantic) in VARYINGS {
        let written = format!("v_{semantic}");
        let kind = if varying == "v_fog" { "float" } else { "vec4" };
        if source.contains(&format!("out {kind} {written};")) {
            // Declared as the pass reads it: renamed, and its value stands.
            source = source.replace(&written, varying);
            continue;
        }
        let _ = writeln!(declarations, "out {kind} {varying};");
        let narrower = ["float", "vec2", "vec3"].iter().position(|ty| kind == "vec4" && source.contains(&format!("out {ty} {written};")));
        let resting = resting(varying);
        match narrower {
            // A narrower output (a two-component texcoord) is kept as a plain
            // global the body writes, then widened into the varying with the
            // default's remaining components once the body has run.
            Some(at) => {
                let ty = ["float", "vec2", "vec3"][at];
                source = source.replace(&format!("out {ty} {written};"), &format!("{ty} {written};"));
                let _ = writeln!(after, "    {varying} = vec4({written}, {});", resting[at + 1..].join(", "));
            }
            None if kind == "float" => {
                let _ = writeln!(before, "    {varying} = {};", resting[0]);
            }
            None => {
                let _ = writeln!(before, "    {varying} = vec4({});", resting.join(", "));
            }
        }
    }
    after.push_str(ends.after);
    // The body may return early, so it runs as a function of its own.
    source = source.replacen("void main() {\n", &format!("{declarations}void kit_stage_main() {{\n"), 1);
    let _ = write!(source, "void main() {{\n{before}    kit_stage_main();\n{after}}}\n");
    source
}

/// What a varying holds where a stage writes nothing to it.
fn resting(varying: &str) -> [&'static str; 4] {
    match varying {
        "v_color0" | "v_color1" | "v_fog" => ["1.0"; 4],
        _ => ["0.0", "0.0", "0.0", "1.0"],
    }
}

/// Direct3D's value for an input no stream feeds: `(0, 0, 0, 1)`.
pub(super) fn unfed(ty: &str) -> &'static str {
    match ty {
        "vec4" => "vec4(0.0, 0.0, 0.0, 1.0)",
        "vec3" => "vec3(0.0)",
        "vec2" => "vec2(0.0)",
        _ => "0.0",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a classification writes keeps its value under the dx9 name;
    /// what it does not is written as the preview's stage writes it.
    #[test]
    fn a_translated_stage_writes_every_dx9_varying() {
        let stage = as_dx9_stage(
            "out vec4 v_COLOR0;\nout vec4 v_TEXCOORD0;\nvoid main() {\n    v_COLOR0 = vec4(0.5);\n    v_TEXCOORD0 = vec4(1.0);\n}\n",
        );
        assert!(stage.contains("out vec4 v_color0;") && stage.contains("v_color0 = vec4(0.5);"), "{stage}");
        assert!(stage.contains("v_tc0 = vec4(1.0);"), "{stage}");
        assert!(stage.contains("out vec4 v_color1;\n") && stage.contains("out float v_fog;\n"), "{stage}");
        let defaults = stage.find("v_color1 = vec4(1.0, 1.0, 1.0, 1.0);").unwrap();
        let body = stage.find("    kit_stage_main();").unwrap();
        assert!(defaults < body, "defaults first, so the body's own writes stand");
        assert!(!stage.contains("v_COLOR0"));
    }

    /// `particle` takes a sprite's second frame from `BINORMAL1`, which stays an
    /// input; one that no vertex has does not.
    #[test]
    fn a_sprites_second_frame_is_an_input() {
        let kit = "float4 c[208] : register(c0);\n\
            struct VS_OUTPUT { float4 oPos : POSITION; float4 oT1 : TEXCOORD1; };\n\
            VS_OUTPUT main(float4 p : POSITION0, float4 next : BINORMAL1, float4 select : TEXCOORD2) {\n\
            \x20   VS_OUTPUT o;\n    o.oPos = p + c[4];\n    o.oT1 = next * select;\n    return o;\n}\n";
        let stage = as_dx9_stage(&kit_vertex_stage(kit, &mut |_: &str, _: &str| None).unwrap());
        assert!(stage.contains("in vec4 a_BINORMAL1;\n") && stage.contains("vec4 a_TEXCOORD2 = vec4(0.0, 0.0, 0.0, 1.0);"), "{stage}");
    }

    /// A two-component texcoord keeps its value, widened with the default's
    /// last two components, and is not declared twice.
    #[test]
    fn a_narrower_texcoord_is_widened_into_its_varying() {
        let stage = as_dx9_stage("out vec2 v_TEXCOORD0;\nvoid main() {\n    v_TEXCOORD0 = vec2(0.5, 0.25);\n}\n");
        assert!(!stage.contains("out vec2 v_TEXCOORD0;"), "{stage}");
        assert!(stage.contains("vec2 v_TEXCOORD0;"), "{stage}");
        assert_eq!(stage.matches("out vec4 v_tc0;").count(), 1, "{stage}");
        let call = stage.find("    kit_stage_main();").unwrap();
        let widen = stage.find("v_tc0 = vec4(v_TEXCOORD0, 0.0, 1.0);").unwrap();
        assert!(call < widen, "widened after the body has run: {stage}");
        assert!(!stage.contains("v_tc0 = vec4(0.0, 0.0, 0.0, 1.0);"), "{stage}");
    }

    /// The emitter declares a float output as `float`, so a classification's
    /// fog keeps its value, and is not declared a second time.
    #[test]
    fn a_translated_float_fog_keeps_its_value() {
        let stage = as_dx9_stage("out float v_FOG0;\nvoid main() {\n    v_FOG0 = 0.25;\n}\n");
        assert!(stage.contains("v_fog = 0.25;"), "{stage}");
        assert_eq!(stage.matches("out float v_fog;").count(), 1, "{stage}");
        assert!(!stage.contains("v_fog = 1.0;"), "{stage}");
    }

    /// The source's own arithmetic on the clip position gives the target's row,
    /// and the position itself is what it was.
    #[test]
    fn a_stage_that_projects_reads_the_targets_own_rows() {
        let kit = "float4 c[208] : register(c0);\nstruct VS_OUTPUT { float4 position : SV_POSITION; float2 screen : TEXCOORD0; };\n\
            VS_OUTPUT main(float4 p : POSITION0, float4 light : COLOR1) {\n    VS_OUTPUT o;\n    float4 place = float4(dot(p, c[0]), dot(p, c[1]), dot(p, c[2]), dot(p, c[3]));\n\
            \x20   o.position = place;\n    o.screen = float2(place.x + place.w, place.w - place.y) * light.w;\n    return o;\n}\n";
        let plain = kit_vertex_stage(kit, &mut |_: &str, _: &str| None).unwrap();
        for declared in ["uniform vec4 c[208];", "in vec4 a_POSITION0;", "out vec2 v_TEXCOORD0;"] {
            assert!(plain.lines().any(|line| line == declared), "{declared}: {plain}");
        }
        assert!(!plain.contains("gl_Position.y") && !plain.contains("layout("), "{plain}");
        let stage = as_dx9_stage(&plain);
        assert!(stage.contains("(-c[1])") && !stage.contains(", c[1])"), "{stage}");
        assert!(stage.contains("    kit_stage_main();\n    gl_Position.y = -gl_Position.y;\n"), "{stage}");
        assert!(stage.contains("vec4 a_COLOR1 = vec4(0.0, 0.0, 0.0, 1.0);"), "no vertex has it: {stage}");
    }
}
