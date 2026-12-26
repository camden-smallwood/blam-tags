//! Halo 4's material shaders, from the source each tag carries.
//!
//! A `material_shader` embeds every file its offline compile opened, its
//! `.fx` first, under `source shader files` (`data\shaders\material_shaders\..`
//! paths). The `.fx` is a D3DX effect: one `technique11` per entry point, a
//! `_default` pass naming the pixel shader and a pass per vertex kind
//! (`world`, `rigid`, `skinned`, `rigid_boned`, `rigid_blendshaped`,
//! `skinned_blendshaped`) naming its vertex shader. `DX_VERSION=11` is the
//! only define the compile needs; `pc` follows from it in `core.fxh`.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Entry, PassRecipe, StageEntry, StageRecipe, StageText};
use crate::hlsl::emit::ScreenCoordinates;
use crate::hlsl::parse::{PassShader, Program, Technique};
use crate::shader_library::{Gen3Dialect, VertexType};

/// Where an `#include` falls back to when the including file's own folder
/// doesn't hold it.
const INCLUDE_ROOT: &str = "data\\shaders\\material_shaders\\include";

/// A path as the tool wrote it, folded to one spelling: backslashes, `.` and
/// `..` resolved, lowercase (Windows paths ignore case).
pub fn normalize_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(['\\', '/']) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    parts.join("\\").to_ascii_lowercase()
}

/// The files inside one `material_shader`, by name.
#[derive(Debug)]
pub(crate) struct EmbeddedFiles {
    /// The `.fx` the material shader was compiled from.
    main: Arc<str>,
    /// The name as the tag has it, by its normalized path.
    names: HashMap<String, Arc<str>>,
}

impl EmbeddedFiles {
    /// From the list a source gives for the empty name: one name a line, the
    /// main file first. `None`: the tag has no files.
    pub(crate) fn of_list(list: &str) -> Option<Self> {
        let names: Vec<Arc<str>> = list.lines().filter(|name| !name.is_empty()).map(Arc::from).collect();
        let main = Arc::clone(names.first()?);
        Some(Self { main, names: names.into_iter().map(|name| (normalize_path(&name), name)).collect() })
    }

    pub(crate) fn main(&self) -> &str {
        &self.main
    }

    /// An `#include`: beside the including file first, then the include root.
    /// Text of the main file itself names no includer.
    pub(crate) fn resolve(&self, name: &str, includer: &str) -> Option<&Arc<str>> {
        let includer = if includer.is_empty() { self.main() } else { includer };
        let folder = includer.rsplit_once(['\\', '/']).map_or("", |(folder, _)| folder);
        [format!("{folder}\\{name}"), format!("{INCLUDE_ROOT}\\{name}")]
            .iter()
            .find_map(|candidate| self.names.get(&normalize_path(candidate)))
    }
}

/// The defines every PC material shader compiles with: the DX11 path, and
/// `BLEND_MODE_<mode>` for each `alpha_blend_mode_enum` option by its index,
/// which effect shaders compare `vs_alpha_blend_mode` and
/// `ps_alpha_blend_mode` against (`blend_modes.fxh`) [inferred: the engine's
/// compile passes them]. Built once from the engine's
/// [`AlphaBlendMode`](blam_tags::render_method::AlphaBlendMode), whose
/// first [`HALO4_COUNT`](blam_tags::render_method::AlphaBlendMode::HALO4_COUNT)
/// options are the definitions' by name and order; its strings live
/// for the process.
pub static H4_DEFINES: std::sync::LazyLock<Vec<(&'static str, &'static str)>> =
    std::sync::LazyLock::new(|| {
        use blam_tags::SchemaEnum;
        use blam_tags::render_method::AlphaBlendMode;
        std::iter::once(("DX_VERSION", "11"))
            .chain(AlphaBlendMode::variants()[..AlphaBlendMode::HALO4_COUNT].iter().map(|&mode| {
                let name: &'static str = format!("BLEND_MODE_{}", mode.schema_name()).leak();
                let index: &'static str = mode.to_index().to_string().leak();
                (name, index)
            }))
            .collect()
    });

/// A stage of the effect in `shader`, with `extra` defines.
pub(crate) fn effect_stage(shader: &str, entry: StageEntry, extra: &[(String, String)]) -> StageRecipe {
    let mut defines: Vec<(String, String)> = H4_DEFINES.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect();
    defines.extend_from_slice(extra);
    StageRecipe { text: StageText::Effect(shader.to_owned()), defines, entry, integer_inputs: &[], instance_vertices: None }
}

/// A technique's pass on `vertex`. `from`: another technique's vertex stage,
/// or, where no technique has the name, another vertex pass of this one.
pub(crate) fn technique_recipe(shader: &str, technique: &str, vertex: VertexType, from: Option<&str>, lod_bias: bool) -> PassRecipe {
    let pass = vertex_pass(vertex);
    let (technique, from) = (technique.to_owned(), from.map(str::to_owned));
    PassRecipe {
        dialect: Gen3Dialect::Halo4,
        vertex: effect_stage(shader, StageEntry::Vertex { technique: technique.clone(), pass, from: from.clone() }, &[]),
        pixel: effect_stage(shader, StageEntry::Pixel { technique, pass: Some(pass), from }, &[]),
        lod_bias,
        // Its water finds its place by `SV_Position`.
        screen: ScreenCoordinates::Native,
        turned_dfdy: true,
        loaded: &[],
    }
}

/// What the effects call the pass for a vertex type.
pub(crate) fn vertex_pass(vertex: VertexType) -> &'static str {
    match vertex {
        VertexType::World => "world",
        VertexType::Rigid => "rigid",
        VertexType::Skinned => "skinned",
        VertexType::FlatWorld => "flat_world",
        VertexType::FlatRigid => "flat_rigid",
        VertexType::ChudSimple => "chud_simple",
        VertexType::ChudFancy => "chud_fancy",
        VertexType::TinyPosition => "tiny_position",
        VertexType::Decorator => "decorator",
        VertexType::Screen => "screen",
        VertexType::PatchyFog => "patchy_fog",
        VertexType::Ripple => "ripple",
        VertexType::InstanceImposter => "structure_instance_imposter",
        VertexType::ObjectImposter => "object_imposter",
        VertexType::Water => "water",
        VertexType::Particle => "particle",
        VertexType::ParticleModel => "particle_model",
        VertexType::LightVolume => "light_volume",
        VertexType::Beam => "beam",
        VertexType::Contrail => "contrail",
        VertexType::Transparent => "transparent",
    }
}

/// The names an effect's techniques are asked for by, in the source's order: a
/// technique without a name by its place.
pub(crate) fn technique_names(program: &Program) -> Arc<[Box<str>]> {
    program
        .techniques
        .iter()
        .enumerate()
        .map(|(place, technique)| -> Box<str> { if technique.name.is_empty() { place.to_string().into() } else { technique.name[..].into() } })
        .collect()
}

fn technique<'a>(program: &'a Program, name: &str) -> Option<&'a Technique> {
    let by_name = program.techniques.iter().find(|technique| !name.is_empty() && *technique.name == *name);
    by_name.or_else(|| program.techniques.get(name.parse::<usize>().ok()?))
}

/// The passes of `technique` that `accepted` takes, and their function for
/// `stage` (`vs`, `ps`).
fn stage_function<'a>(technique: &'a Technique, accepted: impl Fn(&str) -> bool, stage: &str) -> Option<&'a PassShader> {
    let passes = technique.passes.iter().filter(|(name, _)| accepted(name));
    passes.flat_map(|(_, shaders)| shaders).find(|shader| *shader.stage == *stage)
}

pub(crate) fn vertex_entry<'a>(program: &'a Program, name: &str, pass: &str, from: Option<&str>) -> Entry<'a> {
    let (found, pass) = match from.map(|from| (technique(program, from), from)) {
        None => (technique(program, name), pass),
        Some((Some(other), _)) => (Some(other), pass),
        Some((None, from)) => (technique(program, name), from),
    };
    let shader = found.and_then(|technique| stage_function(technique, |known| known == pass, "vs"));
    shader.map_or(Entry::Missing, |shader| Entry::Function(&shader.function, &shader.arguments))
}

pub(crate) fn pixel_entry<'a>(program: &'a Program, name: &str, pass: Option<&str>, from: Option<&str>) -> Entry<'a> {
    let Some(found) = technique(program, name) else { return Entry::Missing };
    // The pass the vertex stage is from, where it is one of this technique's.
    let pass = pass.map(|pass| from.filter(|from| technique(program, from).is_none()).unwrap_or(pass));
    let shader = stage_function(found, |known| known == "_default", "ps")
        .or_else(|| stage_function(found, |known| pass.is_none_or(|pass| pass == known), "ps"));
    match shader {
        Some(shader) => Entry::Function(&shader.function, &shader.arguments),
        None => Entry::NoStage,
    }
}

pub(crate) fn compute_entry<'a>(program: &'a Program, name: &str) -> Entry<'a> {
    let shader = technique(program, name).and_then(|found| stage_function(found, |_| true, "cs"));
    shader.map_or(Entry::Missing, |shader| Entry::Function(&shader.function, &shader.arguments))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlsl::parse::Expression;

    #[test]
    fn paths_fold_case_folders_and_parents() {
        assert_eq!(
            normalize_path(
                "data\\shaders\\material_shaders\\include\\parameters\\..\\core\\Core.fxh"
            ),
            "data\\shaders\\material_shaders\\include\\core\\core.fxh"
        );
        assert_eq!(normalize_path("a/./b//c"), "a\\b\\c");
    }

    #[test]
    fn includes_look_beside_the_includer_before_the_root() {
        const ROOT: &str = "data\\shaders\\material_shaders";
        let list = ["materials\\a.fx", "materials\\common.fxh", "include\\common.fxh", "include\\core\\core.fxh"].map(|name| format!("{ROOT}\\{name}"));
        let files = EmbeddedFiles::of_list(&list.join("\n")).unwrap();
        let resolved = |name: &str, includer: &str| files.resolve(name, includer).map(|name| name.to_string());
        assert_eq!(files.main(), list[0]);
        assert_eq!(resolved("common.fxh", &list[0]), Some(list[1].clone()), "beside");
        assert_eq!(resolved("common.fxh", ""), Some(list[1].clone()), "the main file's own");
        assert_eq!(resolved("common.fxh", &list[3]), Some(list[2].clone()), "the root");
        assert_eq!(resolved("Core/Core.fxh", &list[0]), Some(list[3].clone()));
        assert_eq!(resolved("missing.fxh", &list[0]), None);
        assert!(EmbeddedFiles::of_list("").is_none());
    }

    /// `(pass, its stages' functions)`.
    type EffectPass<'a> = (&'a str, &'a [(&'a str, &'a str)]);

    fn effect(techniques: &[(&str, &[EffectPass<'_>])]) -> Program {
        let shader = |(stage, function): &(&str, &str)| PassShader {
            stage: Arc::from(*stage),
            function: Arc::from(*function),
            arguments: vec![Expression::Number(Arc::from("1"))],
        };
        let techniques = techniques.iter().map(|(name, passes)| Technique {
            name: Arc::from(*name),
            passes: passes.iter().map(|(name, shaders)| (Arc::from(*name), shaders.iter().map(shader).collect())).collect(),
        });
        Program { techniques: techniques.collect(), ..Program::default() }
    }

    fn found<'a>(entry: &Entry<'a>) -> &'a str {
        match entry {
            Entry::Function(name, _) => name,
            Entry::NoStage => "no stage",
            Entry::Missing => "missing",
        }
    }

    #[test]
    fn a_pixel_stage_is_the_default_pass_else_the_vertex_passs_own() {
        let program = effect(&[
            ("albedo", &[("_default", &[("ps", "albedo_ps")]), ("world", &[("vs", "world_vs")]), ("skinned", &[("vs", "skinned_vs")])]),
            ("shadow_generate", &[("_default", &[("vs", "depth_vs")]), ("world", &[("vs", "depth_world_vs")])]),
            ("", &[("screen", &[("vs", "screen_vs"), ("ps", "screen_ps")]), ("tracer", &[("vs", "tracer_vs"), ("ps", "tracer_ps")])]),
        ]);
        assert_eq!(found(&vertex_entry(&program, "albedo", "skinned", None)), "skinned_vs");
        assert_eq!(found(&pixel_entry(&program, "albedo", Some("skinned"), None)), "albedo_ps");
        assert_eq!(found(&vertex_entry(&program, "albedo", "tiny_position", None)), "missing");
        assert_eq!(found(&pixel_entry(&program, "shadow_generate", Some("world"), None)), "no stage", "it only writes depth");
        assert_eq!(found(&vertex_entry(&program, "albedo", "world", Some("shadow_generate"))), "depth_world_vs", "another technique's");
        assert_eq!(found(&vertex_entry(&program, "2", "world", Some("tracer"))), "tracer_vs", "another pass");
        assert_eq!(found(&pixel_entry(&program, "2", Some("world"), Some("tracer"))), "tracer_ps");
        assert_eq!(found(&pixel_entry(&program, "2", None, None)), "screen_ps", "under our own triangle");
        assert_eq!(found(&pixel_entry(&program, "none", None, None)), "missing");
        assert_eq!(*technique_names(&program), ["albedo", "shadow_generate", "2"].map(Box::<str>::from));
    }

    #[test]
    fn a_compute_function_is_found_in_whatever_pass_has_it() {
        let program = effect(&[("", &[("tiny_position", &[("cs", "update_cs")])]), ("_default", &[("world", &[("vs", "world_vs")])])]);
        assert_eq!(found(&compute_entry(&program, "0")), "update_cs");
        assert_eq!(found(&compute_entry(&program, "_default")), "missing");
    }

    /// The effect shaders' `BLEND_MODE_<mode>` defines are the engine enum's
    /// options by name and index, as `vs_alpha_blend_mode` sends them.
    #[test]
    fn every_blend_mode_is_defined_by_its_name_and_index() {
        use blam_tags::SchemaEnum;
        use blam_tags::render_method::AlphaBlendMode as Mode;
        assert_eq!(H4_DEFINES.len(), 1 + Mode::HALO4_COUNT);
        assert_eq!(H4_DEFINES[0], ("DX_VERSION", "11"));
        for &mode in &Mode::variants()[..Mode::HALO4_COUNT] {
            let name = format!("BLEND_MODE_{}", mode.schema_name());
            let index = (mode as u8).to_string();
            assert!(
                H4_DEFINES.iter().any(|&(define, value)| define == name && value == index),
                "{name} = {index}"
            );
        }
        assert!(H4_DEFINES.iter().any(|&(define, value)| define == "BLEND_MODE_alpha_blend_additive_transparent" && value == "24"));
    }
}
