//! Linking a dx9 pass's two GL stages into one wgpu pass, as text (Halo 2's
//! object and level passes, H2-B): the vertex stage (the dx9 family's GL
//! stage text, or one translated from a vertex shader tag's HLSL) and the
//! pixel stage `translate_halo2` writes, rewritten for the binding
//! convention ([`crate::interface`]) and given one uniform block. The
//! renderer (blam-render `rasterizer_shader_definitions_halo2`) wraps the
//! linked text as its stages.
//!
//! What the rewrite does, and nothing more, so the GL preview stays the
//! pixel oracle of the same text:
//!
//! - **Uniforms.** Every loose `uniform` of either stage becomes a member of
//!   one std140 block (`hlsl_Params`, group 0 binding 0), declared alike in
//!   both stages, with the executor's 96-byte header first
//!   ([`HEADER_MEMBERS`]): view-projection, eye, params.
//! - **Attributes and varyings.** The vertex stage's `a_*` inputs sit at the
//!   fixed locations of their semantics (`core::hlsl::wgpu`), its `v_*`
//!   outputs at the locations the pixel stage's inputs have
//!   ([`H2_VARYINGS`], the same table `shader_translate::h2` uses). The GL
//!   prelude's own outputs (`v_uv`, `v_normal`, ...), which no pass reads,
//!   become private globals.
//! - **Clip space.** `gl_Position = clip_position(...)` becomes
//!   [`BABOON_CLIP`]: under the object view's `GlFixup` (header `params.x`)
//!   the GL preview's own projection with the reversed-depth fix-up
//!   `z = (w - z) / 2`; under the level view's `Direct` depth the header's
//!   view-projection. Then the pass's decal bias (`baboon_depth_bias`, the
//!   GL `polygon_offset` of `depth_bias × DEPTH_UNITS`, which moves window
//!   depth by `depth_bias`; reversed depth moves it the other way), then the
//!   y turn every renderer stage makes (FrontFace `Cw`). The turn keeps the
//!   targets in GL's rows, so a varying computed from `gl_Position` (the
//!   texaccum and frame-copy reads) must read GL's clip: every pass, the
//!   object path's (`pass_stages`, SW-H2CE) and the level path's
//!   (`level_pass_stages`, [`link`], F3-H2CE), turns after the GL `main`
//!   ([`ClipTurn::AfterMain`]); read after the turn it would land on the
//!   mirror row (`1 − v`). [`ClipTurn::InClip`] is kept for the tests'
//!   control.
//!
//! - **PRT** (SW-H2b): the PRT stages' cluster and weights inputs are rows
//!   of [`H2_ATTRIBUTES`] (`TEXCOORD1`, `TEXCOORD2`: the level's world
//!   lightmap inputs' locations, which no object stage reads), fed by the
//!   object mesh's PRT stream (`materials::h2_prt_stream`). The level path
//!   (`level_pass_stages`) refuses them: the level vertex carries no PRT
//!   stream.
//! - **Self shadow** (SW-H2b, `dx9::shadow`): the caster's own clip write
//!   (`gl_Position = u_shadow_matrix * …`, after the camera's) goes through
//!   [`BABOON_SHADOW_CLIP`] (reversed depth, the y turn) into the shadow
//!   map; the mask's read of the map is turned back into GL's depth
//!   (`SHADOW_MASK_READ`), the map storing reversed depth.
//! - **Gel mask** (`h2/shaders/gel_mask.frag`): its output `color` gets
//!   location 0.
//!
//! Refused: a decorator's own vertex source and Halo CE's stages.


use std::fmt::Write as _;
use std::sync::Arc;

use crate::hlsl::wgpu_layout::{Layout, attribute_location, uniform_block, varying_location};
use crate::interface::{Attribute, ValueType, WgpuInterface};
use crate::translate::wgpu_pixel_stage;


/// Each `v_` varying's semantic: the vertex stage's `oD0`, `oD1`, `oT0`..`oT7`
/// and fog, as `shader_translate::h2` names the pixel stage's inputs.
pub const H2_VARYINGS: [(&str, &str); 11] = [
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

/// The GL prelude's attributes (`renderer/shaders/model.vert`) by semantic:
/// the preview's own vertex, which [`h2_skinned_layout`](crate::render_methods::render_method_submit_halo2::h2_skinned_layout) lays out.
/// The last three are the level's world lightmap stages' (LV-2,
/// `h2::shader::level_resolve`): the lightmap UV, the incident radiosity and
/// the bucket colour, which `structure::h2_level_layout` lays out.
/// The last two are the PRT stages' cluster and weights (`dx9/stage/shaders/
/// prt.glsl`, the GL preview's attributes 14 and 15, fed by `H2PrtStream`),
/// at the level's lightmap UV and radiosity locations, which no object stage
/// reads (SW-H2b; SW-H2 renamed them in `materials` instead).

/// The GL prelude's attributes (`renderer/shaders/model.vert`) by semantic:
/// the preview's own vertex, which [`h2_skinned_layout`](crate::render_methods::render_method_submit_halo2::h2_skinned_layout) lays out.
/// The last three are the level's world lightmap stages' (LV-2,
/// `h2::shader::level_resolve`): the lightmap UV, the incident radiosity and
/// the bucket colour, which `structure::h2_level_layout` lays out.
/// The last two are the PRT stages' cluster and weights (`dx9/stage/shaders/
/// prt.glsl`, the GL preview's attributes 14 and 15, fed by `H2PrtStream`),
/// at the level's lightmap UV and radiosity locations, which no object stage
/// reads (SW-H2b; SW-H2 renamed them in `materials` instead).
pub const H2_ATTRIBUTES: [(&str, &str); 12] = [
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

/// The header the executor writes first in every block
/// (`stages/executor.rs`, `header`), as block members.

/// The header the executor writes first in every block
/// (blam-render `render::render`'s `HEADER_BYTES`, 96 bytes), as block
/// members.
pub const HEADER_MEMBERS: [(&str, ValueType); 3] =
    [("baboon_draw_view_projection", ValueType::Mat4), ("baboon_draw_eye", ValueType::Vec4), ("baboon_draw_params", ValueType::Vec4)];

/// The member carrying the pass's decal bias (window depth, GL's sign).
pub const DEPTH_BIAS_MEMBER: &str = "baboon_depth_bias";

/// The member that, above 0.5, puts the vertex on the far plane (reversed
/// depth 0): what the `*_sky` vertex shaders do for a sky (LV-2). Objects
/// leave it 0.
pub const PIN_FAR_MEMBER: &str = "baboon_pin_far";

/// The line that opens the linked block.
pub const BLOCK_OPENING: &str = "layout(std140, set = 0, binding = 0) uniform hlsl_Params {";

/// What replaces `clip_position` (see the module doc). Placed just before
/// the vertex stage's `main`, after the prelude's `clip_position`.
pub const BABOON_CLIP: &str = "\
vec4 baboon_clip(vec3 p) {
    vec4 clip;
    if (baboon_draw_params.x > 0.5) {
        clip = clip_position(p);
        clip.z = (clip.w - clip.z) * 0.5;
    } else {
        clip = baboon_draw_view_projection * vec4(p, 1.0);
    }
    clip.z -= baboon_depth_bias * clip.w;
    if (baboon_pin_far > 0.5) {
        clip.z = 0.0;
    }
    clip.y = -clip.y;
    return clip;
}
";

/// What the self-shadow caster's clip write goes through (SW-H2b): the GL
/// preview's orthographic light clip (`dx9::shadow::shadow_matrix`, `w` 1)
/// with GL's window depth `(z + 1) / 2` stored reversed, `(w − z) / 2`, so
/// the caster's `LessOrEqual` (reversed `GreaterEqual`) over a map cleared
/// to 0 keeps the nearest, and the renderer's y turn, so the map's rows lie
/// as GL's (row 0 at the light's bottom, read at `v` 0).
pub const BABOON_SHADOW_CLIP: &str = "\
vec4 baboon_shadow_clip(vec4 clip) {
    clip.z = (clip.w - clip.z) * 0.5;
    clip.y = -clip.y;
    return clip;
}
";

/// Where a linked stage turns its clip position's y over.
///
/// SW-H2CE: the renderer's targets keep OpenGL's rows (the y turn,
/// `camera/projection.rs`, finding 7: row 0 is the picture's bottom, as
/// `gl_FragCoord` and a texture's `v` 0 are in both pictures). A stage that
/// reads `gl_Position` after writing it (the texaccum and frame-copy reads:
/// `LightmapTarget`, `Prt`, `Hologram`, the `*Target` lights, `ActiveCamo`,
/// `Water`) must read GL's clip to sample its own pixel: read after the
/// turn, `(y + w) / 2w` is `1 − v`, the mirror of its row. The object path
/// turns after the stage's `main` (as Halo CE's `OBJECT_MAIN` does), and so
/// does the level path (F3-H2CE: its stages are the same GL text, a world
/// lightmap pass's from its dynamic twin's stage, so `lightmap_env`'s
/// `LightmapTarget` reads the level's texaccum from `gl_Position` too).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipTurn {
    /// `baboon_clip` / `baboon_shadow_clip` turn y themselves: a stage
    /// reading `gl_Position` reads the mirror row (the tests' control: no
    /// path builds it since F3-H2CE).
    InClip,
    /// The stage's `main` becomes `h2_stage_main`, and [`TURN_AFTER_MAIN`]
    /// turns y once it returns.
    AfterMain,
}

/// [`BABOON_CLIP`] without the y turn, for [`ClipTurn::AfterMain`].
pub const BABOON_CLIP_HELD: &str = "\
vec4 baboon_clip(vec3 p) {
    vec4 clip;
    if (baboon_draw_params.x > 0.5) {
        clip = clip_position(p);
        clip.z = (clip.w - clip.z) * 0.5;
    } else {
        clip = baboon_draw_view_projection * vec4(p, 1.0);
    }
    clip.z -= baboon_depth_bias * clip.w;
    if (baboon_pin_far > 0.5) {
        clip.z = 0.0;
    }
    return clip;
}
";

/// [`BABOON_SHADOW_CLIP`] without the y turn, for [`ClipTurn::AfterMain`].
pub const BABOON_SHADOW_CLIP_HELD: &str = "\
vec4 baboon_shadow_clip(vec4 clip) {
    clip.z = (clip.w - clip.z) * 0.5;
    return clip;
}
";

/// The `main` a [`ClipTurn::AfterMain`] stage ends with: the GL stage's
/// own, then the renderer's y turn.
pub const TURN_AFTER_MAIN: &str = "void main() {
    h2_stage_main();
    gl_Position.y = -gl_Position.y;
}
";

/// A pass's two stages as linked text, and the one interface they share.
#[derive(Debug, Clone)]
pub struct LinkedStages {
    /// The vertex stage's GLSL.
    pub vertex: String,
    /// The pixel stage's GLSL.
    pub fragment: String,
    pub interface: Arc<WgpuInterface>,
}

/// A GL vertex stage, its uniforms taken out.
#[derive(Debug, Default)]
struct VertexParts {
    /// The text after the `#version` line, rewritten (no block yet).
    body: String,
    members: Vec<(String, Layout)>,
    attributes: Vec<Attribute>,
}

fn value_type(ty: &str) -> Option<ValueType> {
    Some(match ty {
        "float" => ValueType::Float,
        "vec2" => ValueType::Vec2,
        "vec3" => ValueType::Vec3,
        "vec4" => ValueType::Vec4,
        "mat4" => ValueType::Mat4,
        _ => return None,
    })
}

fn glsl_type(ty: ValueType) -> Result<&'static str, String> {
    Ok(match ty {
        ValueType::Float => "float",
        ValueType::Vec2 => "vec2",
        ValueType::Vec3 => "vec3",
        ValueType::Vec4 => "vec4",
        ValueType::Mat4 => "mat4",
        other => return Err(format!("a block member of {other:?}")),
    })
}

/// `uniform <ty> <name>;` or `uniform <ty> <name>[N];` as a member.
fn uniform_member(rest: &str) -> Result<(String, Layout), String> {
    let (ty, name) = rest.trim_end_matches(';').trim().split_once(' ').ok_or_else(|| format!("unreadable uniform: {rest}"))?;
    let value = value_type(ty).ok_or_else(|| format!("a uniform of {ty}: {rest}"))?;
    match name.split_once('[') {
        Some((name, count)) => {
            let count: u32 = count.trim_end_matches(']').parse().map_err(|_| format!("unreadable uniform array: {rest}"))?;
            if value != ValueType::Vec4 {
                return Err(format!("a uniform array of {ty}: {rest}"));
            }
            Ok((name.to_owned(), Layout::Array(Box::new(Layout::Value(value)), count)))
        }
        None => Ok((name.trim().to_owned(), Layout::Value(value))),
    }
}

/// The GL vertex text's parts (see the module doc).
fn vertex_parts(gl: &str, turn: ClipTurn) -> Result<VertexParts, String> {
    let mut parts = VertexParts::default();
    let mut lines = gl.lines();
    lines.next().filter(|line| line.starts_with("#version")).ok_or("the vertex stage has no #version line")?;
    let (mut clips, mut mains) = (0, 0);
    for line in lines {
        let code = line.trim();
        if let Some(rest) = code.strip_prefix("uniform ") {
            parts.members.push(uniform_member(rest)?);
            continue;
        }
        if let Some(rest) = code.strip_prefix("in ") {
            let (ty, name) = rest.trim_end_matches(';').split_once(' ').ok_or_else(|| format!("unreadable input: {line}"))?;
            let semantic = H2_ATTRIBUTES
                .iter()
                .find(|(known, _)| *known == name)
                .map(|(_, semantic)| *semantic)
                .ok_or_else(|| format!("no vertex stream feeds {name}"))?;
            let location = attribute_location(semantic).ok_or_else(|| format!("no location for {semantic}"))?;
            let value = value_type(ty).filter(|value| *value != ValueType::Mat4).ok_or_else(|| format!("an input of {ty}"))?;
            let _ = writeln!(parts.body, "layout(location = {location}) {code}");
            parts.attributes.push(Attribute { semantic: semantic.to_owned(), location, ty: value });
            continue;
        }
        if let Some(rest) = code.strip_prefix("out ") {
            let (ty, name) = rest.trim_end_matches(';').split_once(' ').ok_or_else(|| format!("unreadable output: {line}"))?;
            match H2_VARYINGS.iter().find(|(known, _)| *known == name) {
                Some((_, semantic)) => {
                    let location = varying_location(semantic).ok_or_else(|| format!("no location for {semantic}"))?;
                    let _ = writeln!(parts.body, "layout(location = {location}) {code}");
                }
                // The prelude's own outputs: written by no stage's `main`.
                None => {
                    let _ = writeln!(parts.body, "{ty} {name};");
                }
            }
            continue;
        }
        if code.starts_with("void main()") {
            let held = turn == ClipTurn::AfterMain;
            parts.body.push_str(if held { BABOON_CLIP_HELD } else { BABOON_CLIP });
            if gl.contains("baboon_shadow_clip(") {
                parts.body.push_str(if held { BABOON_SHADOW_CLIP_HELD } else { BABOON_SHADOW_CLIP });
            }
            mains += 1;
            if held {
                parts.body.push_str(&line.replacen("void main()", "void h2_stage_main()", 1));
                parts.body.push('\n');
                continue;
            }
        }
        if line.contains("gl_Position = clip_position(") {
            parts.body.push_str(&line.replace("gl_Position = clip_position(", "gl_Position = baboon_clip("));
            parts.body.push('\n');
            clips += 1;
            continue;
        }
        parts.body.push_str(line);
        parts.body.push('\n');
    }
    if mains != 1 {
        return Err(format!("the vertex stage has {mains} mains"));
    }
    if clips != 1 {
        return Err(format!("the vertex stage writes its clip position {clips} times through clip_position"));
    }
    if turn == ClipTurn::AfterMain {
        parts.body.push_str(TURN_AFTER_MAIN);
    }
    Ok(parts)
}

/// The pixel stage's members, as its interface reports them.
fn pixel_members(interface: &WgpuInterface) -> Vec<(String, Layout)> {
    interface
        .block
        .iter()
        .flat_map(|block| &block.members)
        .map(|member| {
            let layout = if member.count > 1 {
                Layout::Array(Box::new(Layout::Value(member.ty)), member.count)
            } else {
                Layout::Value(member.ty)
            };
            (member.name.clone(), layout)
        })
        .collect()
}

/// The block holding `members`, as both stages declare it.
fn block_text(members: &[(String, Layout)]) -> Result<String, String> {
    let mut text = format!("{BLOCK_OPENING}\n");
    for (name, layout) in members {
        match layout {
            Layout::Value(ty) => {
                let _ = writeln!(text, "    {} {name};", glsl_type(*ty)?);
            }
            Layout::Array(element, count) => match **element {
                Layout::Value(ty) => {
                    let _ = writeln!(text, "    {} {name}[{count}];", glsl_type(ty)?);
                }
                _ => return Err(format!("member {name}: an array of arrays")),
            },
            _ => return Err(format!("member {name}: not a value or an array of values")),
        }
    }
    text.push_str("};\n");
    Ok(text)
}

/// `pixel` (the wgpu pixel stage) with its block replaced by `block`, or
/// `block` put after its `#version` line where it has none.
fn with_block(pixel: &str, block: &str) -> Result<String, String> {
    match pixel.find(BLOCK_OPENING) {
        Some(start) => {
            let close = pixel[start..].find("};\n").ok_or("the pixel stage's block never closes")? + start + 3;
            Ok(format!("{}{block}{}", &pixel[..start], &pixel[close..]))
        }
        None => {
            let line = pixel.find('\n').ok_or("an empty pixel stage")? + 1;
            Ok(format!("{}{block}{}", &pixel[..line], &pixel[line..]))
        }
    }
}

/// Link a GL vertex stage and a GL pixel stage of `shader_translate::h2`'s
/// shape into one wgpu pass (see the module doc), the y turned after its
/// `main` ([`ClipTurn::AfterMain`], F3-H2CE: a level stage that reads
/// `gl_Position`, `LightmapTarget`'s texaccum read, reads GL's row).
pub fn link(gl_vertex: &str, gl_pixel: &str) -> Result<LinkedStages, String> {
    link_parts(vertex_parts(gl_vertex, ClipTurn::AfterMain)?, gl_pixel)
}

/// A GL vertex stage turned as `turn` says linked with a GL pixel stage
/// (what [`link`] does turned after its `main`).
pub fn link_turned(gl_vertex: &str, turn: ClipTurn, gl_pixel: &str) -> Result<LinkedStages, String> {
    link_parts(vertex_parts(gl_vertex, turn)?, gl_pixel)
}

/// The semantics the level vertex (`level::h2_level_layout`) feeds a
/// translated stage as the kit's HLSL names them: the object vertex and
/// `TEXCOORD1` (`secondary texcoord`), `COLOR0` (`color`). The level
/// vertex's `TEXCOORD2` holds the incident radiosity, which the HLSL calls
/// `COLOR1` (location 29, past WebGPU's 16): a stage reading `COLOR1` or
/// `TEXCOORD2` (`isq select`) gets D3D's unfed default.
pub const TRANSLATED_FED: [&str; 11] =
    ["POSITION0", "NORMAL0", "TEXCOORD0", "TANGENT0", "BINORMAL0", "BLENDINDICES0", "BLENDWEIGHT0", "TEXCOORD1", "COLOR0", "TEXCOORD4", "TEXCOORD5"];

/// What replaces a translated stage's `gl_Position = …`: the HLSL computes
/// its clip position from the engine bank (`c[0..3]`, which the level
/// material fills with the view's own reversed-depth view-projection rows),
/// so only the decal bias, the far pin and the renderer's y turn follow.
pub const BABOON_TRANSLATED_CLIP: &str = "\
vec4 baboon_translated_clip(vec4 clip) {
    clip.z -= baboon_depth_bias * clip.w;
    if (baboon_pin_far > 0.5) {
        clip.z = 0.0;
    }
    clip.y = -clip.y;
    return clip;
}
";

/// D3D's value for an input no stream feeds: `(0, 0, 0, 1)`.
fn unfed_default(ty: &str) -> &'static str {
    match ty {
        "vec4" => "vec4(0.0, 0.0, 0.0, 1.0)",
        "vec3" => "vec3(0.0)",
        "vec2" => "vec2(0.0)",
        _ => "0.0",
    }
}

/// A stage translated from a vertex shader tag's HLSL (`core::hlsl` GL
/// text, a decorator's classification, `h2::shader::decorator_stage`)
/// linked with a GL pixel stage (LV-2): its loose uniforms (the engine bank
/// `vec4 c[208]`) join the one block; its `a_<SEMANTIC>` inputs sit at
/// their semantics' locations where the level vertex feeds them
/// ([`TRANSLATED_FED`]), else become globals holding D3D's default; its
/// outputs at [`H2_VARYINGS`]' locations; its clip position through
/// [`BABOON_TRANSLATED_CLIP`].
pub fn link_translated(translated_vertex: &str, gl_pixel: &str) -> Result<LinkedStages, String> {
    link_parts(translated_parts(translated_vertex, BABOON_TRANSLATED_CLIP)?, gl_pixel)
}

/// [`BABOON_TRANSLATED_CLIP`] without the y turn: for a stage whose bank
/// rows `c[0..3]` already hold the turned view-projection
/// (`turn_bank_clip`).
pub const BABOON_TRANSLATED_CLIP_TURNED_IN_BANK: &str = "\
vec4 baboon_translated_clip(vec4 clip) {
    clip.z -= baboon_depth_bias * clip.w;
    if (baboon_pin_far > 0.5) {
        clip.z = 0.0;
    }
    return clip;
}
";

/// [`link_translated`] for a stage that projects screen texcoords from its
/// clip position (the water's `oT1`/`oT2`: `((x + w), (w − y)) / 2w` through
/// c21, or `−r10.y·½ + ½w` written out): D3D's texture row 0 is the top of
/// the screen, but the renderer's targets keep GL's rows (the top of the
/// view at the last row), so read from the unturned clip that formula lands
/// on the mirror row `1 − v` and the reflection and refraction show the
/// scene upside down. Here the turn moves into the bank (the caller turns
/// `c[1]` with `turn_bank_clip`): the clip the HLSL computes is the turned
/// one, the formulas give the target's own row, and the position the
/// rasterizer gets is the same as [`link_translated`]'s.
pub fn link_translated_turned_in_bank(translated_vertex: &str, gl_pixel: &str) -> Result<LinkedStages, String> {
    link_parts(translated_parts(translated_vertex, BABOON_TRANSLATED_CLIP_TURNED_IN_BANK)?, gl_pixel)
}

fn translated_parts(text: &str, clip: &str) -> Result<VertexParts, String> {
    let mut parts = VertexParts::default();
    let mut lines = text.lines();
    lines.next().filter(|line| line.starts_with("#version")).ok_or("the translated stage has no #version line")?;
    parts.body.push_str("invariant gl_Position;\n");
    let (mut positions, mut mains) = (0, 0);
    for line in lines {
        let code = line.trim();
        if code == "invariant gl_Position;" {
            continue;
        }
        if let Some(rest) = code.strip_prefix("uniform ") {
            parts.members.push(uniform_member(rest)?);
            continue;
        }
        if let Some(rest) = code.strip_prefix("in ") {
            let (ty, name) = rest.trim_end_matches(';').split_once(' ').ok_or_else(|| format!("unreadable input: {line}"))?;
            let semantic = name.strip_prefix("a_").ok_or_else(|| format!("an input not named by its semantic: {line}"))?;
            if TRANSLATED_FED.contains(&semantic) {
                let location = attribute_location(semantic).ok_or_else(|| format!("no location for {semantic}"))?;
                let value = value_type(ty).filter(|value| *value != ValueType::Mat4).ok_or_else(|| format!("an input of {ty}"))?;
                let _ = writeln!(parts.body, "layout(location = {location}) {code}");
                parts.attributes.push(Attribute { semantic: semantic.to_owned(), location, ty: value });
            } else {
                let _ = writeln!(parts.body, "{ty} {name} = {};", unfed_default(ty));
            }
            continue;
        }
        if let Some(rest) = code.strip_prefix("out ") {
            let (ty, name) = rest.trim_end_matches(';').split_once(' ').ok_or_else(|| format!("unreadable output: {line}"))?;
            match H2_VARYINGS.iter().find(|(known, _)| *known == name) {
                Some((_, semantic)) => {
                    let location = varying_location(semantic).ok_or_else(|| format!("no location for {semantic}"))?;
                    let _ = writeln!(parts.body, "layout(location = {location}) {code}");
                }
                None => {
                    let _ = writeln!(parts.body, "{ty} {name};");
                }
            }
            continue;
        }
        if code.starts_with("void main()") {
            parts.body.push_str(clip);
            mains += 1;
        }
        if let Some(expression) = code.strip_prefix("gl_Position = ").and_then(|rest| rest.strip_suffix(';')) {
            let _ = writeln!(parts.body, "    gl_Position = baboon_translated_clip({expression});");
            positions += 1;
            continue;
        }
        parts.body.push_str(line);
        parts.body.push('\n');
    }
    if mains != 1 {
        return Err(format!("the translated stage has {mains} mains"));
    }
    if positions != 1 {
        return Err(format!("the translated stage writes its clip position {positions} times"));
    }
    Ok(parts)
}

fn link_parts(vertex: VertexParts, gl_pixel: &str) -> Result<LinkedStages, String> {
    let (pixel, pixel_interface) = wgpu_pixel_stage(gl_pixel, &H2_VARYINGS)?;
    let mut members: Vec<(String, Layout)> = HEADER_MEMBERS.iter().map(|(name, ty)| ((*name).to_owned(), Layout::Value(*ty))).collect();
    members.push((DEPTH_BIAS_MEMBER.to_owned(), Layout::Value(ValueType::Float)));
    members.push((PIN_FAR_MEMBER.to_owned(), Layout::Value(ValueType::Float)));
    for (name, layout) in vertex.members.into_iter().chain(pixel_members(&pixel_interface)) {
        match members.iter().find(|(known, _)| *known == name) {
            Some((_, known)) if *known == layout => {}
            Some(_) => return Err(format!("the two stages declare {name} differently")),
            None => members.push((name, layout)),
        }
    }
    let block = block_text(&members)?;
    let vertex_text = format!("#version 450 core\n{block}{}", vertex.body);
    let pixel_text = with_block(&pixel, &block)?;
    let interface = WgpuInterface {
        block: Some(uniform_block(&members)),
        textures: pixel_interface.textures,
        samplers: pixel_interface.samplers,
        buffers: Vec::new(),
        attributes: vertex.attributes,
        varyings: pixel_interface.varyings,
    };
    Ok(LinkedStages { vertex: vertex_text, fragment: pixel_text, interface: Arc::new(interface) })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX: &str = "#version 330\nin vec3 a_position;\nin vec2 a_texcoord;\nuniform vec3 u_center;\nuniform vec4 u_bones[6];\nout vec2 v_uv;\nvec4 clip_position(vec3 p) { return vec4(p - u_center, 1.0); }\ninvariant gl_Position;\nout vec4 v_tc0;\nout float v_fog;\nuniform vec4 u_texture_rows[10];\nvoid main() {\n    vec3 position = a_position;\n    gl_Position = clip_position(position);\n    v_tc0 = vec4(a_texcoord, 0.0, 1.0) * u_texture_rows[0];\n    v_fog = 1.0;\n}\n";

    const PIXEL: &str = "#version 330\nin vec4 v_color0;\nin vec4 v_tc0;\nin float v_fog;\nout vec4 out_color;\nuniform vec4 c1;\nuniform sampler2D s0;\nvec4 pixel_main() {\n    return texture(s0, v_tc0.xy) * c1;\n}\nvoid main() { out_color = pixel_main(); }\n";

    /// One block in both stages: the header first, then the bias, the
    /// vertex stage's uniforms and the pixel stage's; inputs and outputs at
    /// their semantics' locations; the prelude's own output a private
    /// global; the clip write through `baboon_clip`, placed before `main`.

    /// One block in both stages: the header first, then the bias, the
    /// vertex stage's uniforms and the pixel stage's; inputs and outputs at
    /// their semantics' locations; the prelude's own output a private
    /// global; the clip write through `baboon_clip`, placed before `main`.
    #[test]
    fn a_pass_links_into_one_block_and_fixed_locations() {
        let linked = link(VERTEX, PIXEL).unwrap();
        let (vertex, pixel) = (&linked.vertex, &linked.fragment);
        let block_of = |text: &str| {
            let start = text.find(BLOCK_OPENING).expect("a block");
            text[start..start + text[start..].find("};\n").unwrap()].to_owned()
        };
        assert_eq!(block_of(vertex), block_of(pixel), "both stages declare the same block");
        assert_eq!(pixel.matches(BLOCK_OPENING).count(), 1);
        let block = linked.interface.block.as_ref().unwrap();
        let names: Vec<&str> = block.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            ["baboon_draw_view_projection", "baboon_draw_eye", "baboon_draw_params", DEPTH_BIAS_MEMBER, PIN_FAR_MEMBER, "u_center", "u_bones", "u_texture_rows", "c1"]
        );
        assert_eq!(block.members[3].offset as usize, 64 + 16 + 16, "the bias right after the header");
        let bones = &block.members[6];
        assert_eq!((bones.count, bones.stride), (6, 16));
        assert!(vertex.contains("layout(location = 0) in vec3 a_position;"), "{vertex}");
        assert!(vertex.contains("layout(location = 2) in vec2 a_texcoord;"));
        assert!(vertex.contains("layout(location = 0) out vec4 v_tc0;"), "TEXCOORD0 is varying 0");
        assert!(vertex.contains("layout(location = 15) out float v_fog;"));
        assert!(vertex.contains("\nvec2 v_uv;\n"), "the prelude's output is a global");
        assert!(vertex.contains("gl_Position = baboon_clip(position);"));
        assert!(vertex.find("vec4 baboon_clip(").unwrap() < vertex.find("void main()").unwrap());
        assert!(vertex.find("vec4 clip_position(").unwrap() < vertex.find("vec4 baboon_clip(").unwrap());
        assert!(!vertex.contains("uniform vec3") && !vertex.contains("#version 330"));
        assert_eq!(linked.interface.textures.len(), 1);
        assert_eq!(linked.interface.attributes.len(), 2);
    }

    /// The controls: an attribute no stream feeds, a stage that never goes
    /// through `clip_position`, and a uniform the two stages declare with

    /// The controls: an attribute no stream feeds, a stage that never goes
    /// through `clip_position`, and a uniform the two stages declare with
    /// two types are refused.
    #[test]
    fn what_cannot_link_is_refused() {
        assert!(link(&VERTEX.replace("a_texcoord", "a_bucket_weights"), PIXEL).is_err());
        assert!(link(&VERTEX.replace("gl_Position = clip_position(position);", "gl_Position = vec4(position, 1.0);"), PIXEL).is_err());
        assert!(link(&VERTEX.replace("uniform vec3 u_center;", "uniform vec3 u_center;\nuniform vec3 c1;"), PIXEL).is_err());
    }

    /// A world lightmap stage (LV-2) links with its three extra attributes
    /// at their semantics' locations and validates in naga; a level pass
    /// carrying such a stage links through it, one carrying a translated
    /// stage is refused; the control, an attribute no stream feeds, is

    /// A translated stage links: the engine bank joins the block, fed
    /// inputs sit at their locations, unfed ones become D3D's default, the
    /// clip write goes through the translated fix-up, and it validates in
    /// naga; the controls: two clip writes, or none, are refused.
    #[test]
    fn translated_stages_link_with_their_bank() {
        use crate::hlsl::emit::Stage;
        use crate::hlsl::naga_check::naga_check;
        const TRANSLATED: &str = "#version 410 core\nuniform vec4 c[208];\nin vec4 a_POSITION0;\nin vec4 a_TEXCOORD0;\nin vec4 a_COLOR1;\nout vec4 v_tc0;\nout vec4 v_color0;\nvoid main() {\n    vec4 p = a_POSITION0;\n    v_tc0 = a_TEXCOORD0 * c[18] + a_COLOR1;\n    v_color0 = vec4(1.0);\n    gl_Position = vec4(dot(p, c[0]), dot(p, c[1]), dot(p, c[2]), dot(p, c[3]));\n}\n";
        let linked = link_translated(TRANSLATED, PIXEL).unwrap();
        let vertex = &linked.vertex;
        assert!(vertex.contains("    vec4 c[208];"), "{vertex}");
        assert!(vertex.contains("layout(location = 0) in vec4 a_POSITION0;"));
        assert!(vertex.contains("vec4 a_COLOR1 = vec4(0.0, 0.0, 0.0, 1.0);"), "COLOR1 is not fed: {vertex}");
        assert!(vertex.contains("gl_Position = baboon_translated_clip(vec4(dot(p, c[0])"));
        assert_eq!(linked.interface.attributes.len(), 2);
        let bank = linked.interface.block.as_ref().unwrap().members.iter().find(|m| m.name == "c").expect("the bank");
        assert_eq!(bank.count, 208);
        naga_check(vertex, Stage::Vertex).unwrap();
        let twice = TRANSLATED.replace("    gl_Position = ", "    gl_Position = vec4(0.0);\n    gl_Position = ");
        assert!(link_translated(&twice, PIXEL).is_err());
        let none = TRANSLATED.replace("    gl_Position = ", "    vec4 unused = ");
        assert!(link_translated(&none, PIXEL).is_err());
    }

    /// The kit's decorator vertex shader, translated for each class, links

    /// The fix-up: under `GlFixup` near (z = -w) lands on 1 and far on 0; a
    /// positive GL bias (farther) lowers reversed depth by the same amount.
    #[test]
    fn the_clip_fixup_reverses_depth_and_biases_it_away() {
        let fix = |z: f32, w: f32, bias: f32| ((w - z) * 0.5 - bias * w) / w;
        assert_eq!(fix(-2.0, 2.0, 0.0), 1.0);
        assert_eq!(fix(2.0, 2.0, 0.0), 0.0);
        let gl_window = |z: f32, w: f32| (z / w + 1.0) * 0.5;
        assert!((fix(0.5, 2.0, 0.0) - (1.0 - gl_window(0.5, 2.0))).abs() < 1e-6, "wgpu depth is one minus GL's");
        assert!((fix(0.5, 2.0, 0.001) - (fix(0.5, 2.0, 0.0) - 0.001)).abs() < 1e-6);
        assert!(BABOON_CLIP.contains("clip.z = (clip.w - clip.z) * 0.5;") && BABOON_CLIP.contains("clip.y = -clip.y;"));
    }

    /// Every object pass of the kit's masterchief and warthog (the gate's
    /// objects) that is not refused links, and both stages validate in naga:
    /// the GL preview's own text is what the wgpu passes draw.
}
