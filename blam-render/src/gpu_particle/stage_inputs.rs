//! The games' vertex stages, fed from one buffer a frame. The games draw some
//! effects from a stream made for the draw; ours are index ranges over storage,
//! so what a stage takes is read by the vertex index in its translated text.
//! What it does with it stays the kit's.

use std::fmt::Write as _;
use std::sync::Arc;

use blam_shade::interface::{STORAGE_GROUP, StorageBinding};
use blam_shade::stage::{ShaderStage, StageSource};

use crate::render_methods::render_method_submit::{Pass, PassRef};

/// The buffer [`with_corners`] adds: [`CornerRecord`](crate::effects::effect_feed::CornerRecord)s
/// as words, `at` the first of the vertex's.
const CORNERS: &str = "corner_words";

fn vertex_text(base: &Pass) -> Result<&str, String> {
    match base.vertex.source() {
        StageSource::Glsl { source, fragment: false } => Ok(source),
        StageSource::Glsl { fragment: true, .. } | StageSource::Wgsl(_) | StageSource::Compute(_) => {
            Err("the vertex stage is not a translated one".to_owned())
        }
    }
}

fn glsl(label: &'static str, text: String, base: &Pass) -> Arc<ShaderStage> {
    ShaderStage::new(label, StageSource::Glsl { source: text.into(), fragment: false }, base.vertex.entry())
}

/// `base` with each vertex attribute read from a buffer of corners, and that
/// buffer's binding. `value_of`: the `vec4` a semantic stands for, in terms of
/// `corner_words[at + n]`; `None` refuses the stage.
pub(crate) fn with_corners(label: &'static str, base: &Pass, value_of: impl Fn(&str) -> Option<&'static str>) -> Result<(PassRef, u32), String> {
    let mut interface = base.interface.as_deref().cloned().ok_or("no translated shader interface")?;
    let source = vertex_text(base)?;
    let storage = interface.buffers.iter().map(|binding| binding.binding + 1).max().unwrap_or(0);
    let mut text = String::new();
    let mut reads = String::new();
    let mut found_main = false;
    let mut bound = 0;
    for line in source.lines() {
        if line == "void main() {" {
            found_main = true;
            let _ = writeln!(text, "layout(std430, set = {STORAGE_GROUP}, binding = {storage}) readonly buffer CornerWords {{ float {CORNERS}[]; }};");
            let _ = writeln!(text, "{line}\n    uint at = uint(gl_VertexIndex) * 12u;\n{reads}");
            continue;
        }
        let input = interface.attributes.iter().find_map(|attribute| {
            let prefix = format!("layout(location = {}) in ", attribute.location);
            line.strip_prefix(&prefix).map(|decl| (attribute, decl))
        });
        let Some((attribute, decl)) = input else {
            let _ = writeln!(text, "{line}");
            continue;
        };
        let (ty, name) = decl.trim_end_matches(';').split_once(' ').ok_or("invalid vertex attribute")?;
        let swizzle = match ty {
            "float" | "int" | "uint" => ".x",
            "vec2" | "ivec2" | "uvec2" => ".xy",
            "vec3" | "ivec3" | "uvec3" => ".xyz",
            "vec4" | "ivec4" | "uvec4" => "",
            _ => return Err(format!("unsupported vertex attribute type {ty}")),
        };
        let value = value_of(&attribute.semantic).ok_or_else(|| format!("unsupported vertex attribute {}", attribute.semantic))?;
        let _ = writeln!(text, "{decl}");
        let _ = writeln!(reads, "    {name} = {ty}(({value}){swizzle});");
        bound += 1;
    }
    if !found_main {
        return Err("the vertex stage has no main".to_owned());
    }
    if bound != interface.attributes.len() {
        return Err("the vertex stage has unmatched inputs".to_owned());
    }
    interface.attributes.clear();
    interface.buffers.push(StorageBinding { name: CORNERS.to_owned(), binding: storage });
    let pass = Arc::new(Pass {
        vertex: glsl(label, text, base),
        fragment: base.fragment.clone(),
        layout: base.layout,
        interface: Some(Arc::new(interface)),
        state: base.state.clone(),
        rows: base.rows,
    });
    Ok((pass, storage))
}
