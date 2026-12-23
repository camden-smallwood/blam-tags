//! Every vertex stage is one the linker and naga take, and the rules of the
//! games that a stage's text carries.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::vertex_stages::{CLASSIFICATIONS, HALO1_PROGRAMS, HALO2_PROGRAMS, Halo1Vertex, Halo2Vertex};
use super::{Dx9Pixel, pixel_stage};
use crate::hlsl::emit::{LinkedPass, Stage};
use crate::hlsl::naga_check::naga_check;
use crate::link_dx9::{Dx9LinkRules, VARYINGS, link_dx9};
use crate::shader_library::{ShaderFaultKind, ShaderFile, ShaderSources, SourceError, SourceText};

/// A kit's shader files.
pub(super) struct KitFiles(PathBuf);

impl KitFiles {
    /// The kit whose tags are in `tags`.
    pub(super) fn beside(tags: &Path) -> Self {
        Self(tags.join(".."))
    }
}

impl ShaderSources for KitFiles {
    fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
        let ShaderFile::Kit(path) = file else { return Err(SourceError::Missing) };
        let bytes = std::fs::read(self.0.join(path.replace('\\', "/"))).map_err(|_| SourceError::Missing)?;
        Ok(Arc::new(SourceText::of(&String::from_utf8_lossy(&bytes))))
    }
}

/// Our stages read nothing.
struct NoFiles;

impl ShaderSources for NoFiles {
    fn file(&self, _: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
        Err(SourceError::Missing)
    }
}

/// `pixel` behind a vertex stage, through naga.
pub(super) fn linked(pixel: &Dx9Pixel) -> Result<(), String> {
    let vertex = Halo2Vertex::World;
    let text = vertex.text(&NoFiles).map_err(|fault| format!("{:?}", fault.why))?;
    let linked = link_dx9(&text, pixel, &vertex.link_rules())?;
    let text = linked.pixel.as_deref().ok_or("no pixel stage")?;
    naga_check(text, Stage::Pixel).map(drop).map_err(|why| format!("{why}\n{text}"))
}

/// `vertex` in front of a pixel stage that reads all it can hand on.
fn checked(name: &str, vertex: &str, rules: &Dx9LinkRules) -> LinkedPass {
    let sum: Vec<String> = VARYINGS.iter().map(|(varying, _)| if *varying == "v_fog" { "vec4(v_fog)".to_owned() } else { (*varying).to_owned() }).collect();
    let pixel = pixel_stage(&[], Vec::new(), &format!("void main() {{\n    out_color = {};\n}}\n", sum.join(" + ")));
    let linked = link_dx9(vertex, &pixel, rules).unwrap_or_else(|why| panic!("{name}: {why}"));
    for (text, stage) in [(Some(&linked.vertex), Stage::Vertex), (linked.pixel.as_ref(), Stage::Pixel)] {
        let text = text.expect("both stages");
        naga_check(text, stage).unwrap_or_else(|why| panic!("{name}: {why}\n{text}"));
    }
    linked
}

/// The `vertex_shader` tag `name` as the classification of that number.
fn tag(name: &str, classification: usize) -> Halo2Vertex {
    let name = format!("rasterizer\\vertex_shaders_dx9\\{name}");
    Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name, field: CLASSIFICATIONS[classification].1 })
}

fn kit(name: &str) -> Halo1Vertex {
    Halo1Vertex::Kit(format!("{name}.vsh"))
}

fn semantics(linked: &LinkedPass) -> Vec<&str> {
    linked.interface.attributes.iter().map(|attribute| attribute.semantic.as_str()).collect()
}

#[test]
fn every_halo_2_stage_links() {
    let lightmaps = HALO2_PROGRAMS.iter().filter_map(|(name, _)| name.strip_prefix("lightmap_dynamic"));
    let baked = lightmaps.flat_map(|rest| [format!("lightmap_perpixel{rest}"), format!("lightmap_pervertex{rest}")]);
    for name in HALO2_PROGRAMS.iter().map(|(name, _)| (*name).to_owned()).chain(baked) {
        for (classification, nodes) in [(0, false), (1, false), (6, true)] {
            let vertex = tag(&name, classification);
            let text = vertex.text(&NoFiles).unwrap();
            let linked = checked(&name, &text, &vertex.link_rules());
            assert_eq!(semantics(&linked).contains(&"BLENDWEIGHT0"), nodes, "{name}");
            assert_eq!(semantics(&linked).contains(&"TEXCOORD2"), name.starts_with("lightmap_per") || name.starts_with("prt"), "{name}");
        }
    }
    let rigid = tag("hologram", 1).text(&NoFiles).unwrap();
    assert!(rigid.contains("uniform vec4 u_bones[3];") && !tag("hologram", 0).text(&NoFiles).unwrap().contains("u_bones"));
}

/// A `*_sky` shader is its namesake on the far plane.
#[test]
fn a_sky_stage_is_pinned_to_the_far_plane() {
    let (near, far) = (tag("transparent_generic_default", 0), tag("transparent_generic_default_sky", 0));
    assert_eq!(near.text(&NoFiles).unwrap(), far.text(&NoFiles).unwrap());
    assert!(!near.link_rules().pin_far && far.link_rules().pin_far);
    assert_eq!(Halo2Vertex::World.text(&NoFiles).unwrap(), near.text(&NoFiles).unwrap());
}

#[test]
fn every_halo_ce_stage_links() {
    for (name, _) in HALO1_PROGRAMS {
        let vertex = kit(name);
        let text = vertex.text(&NoFiles).unwrap();
        let linked = checked(name, &text, &vertex.link_rules());
        assert!(!semantics(&linked).contains(&"BLENDWEIGHT0"), "{name}");
        let model = vertex.for_mesh(true);
        let linked = checked(name, &model.text(&NoFiles).unwrap(), &model.link_rules());
        assert!(semantics(&linked).contains(&"BLENDWEIGHT0"), "{name}");
    }
    for vertex in [
        Halo1Vertex::Model,
        Halo1Vertex::ModelReflection,
        Halo1Vertex::Transparent,
        Halo1Vertex::TransparentCube,
        Halo1Vertex::TransparentLit,
        Halo1Vertex::GlassDiffuseLight,
    ] {
        checked(&format!("{vertex:?}"), &vertex.text(&NoFiles).unwrap(), &vertex.link_rules());
    }
    let fault = Halo1Vertex::Screen.text(&NoFiles).unwrap_err();
    assert_eq!(fault.why, ShaderFaultKind::MissingFile(ShaderFile::Kit("shaders\\vsh\\screen.vsh".to_owned())));
}

/// Only a surface with a lightmap page has the page's coordinates: what
/// draws glass on an object feeds none.
#[test]
fn glass_reads_the_lightmap_page_only_where_there_is_one() {
    for (vertex, page) in [(Halo1Vertex::GlassDiffuseLight, true), (kit("transparent_glass_diffuse_light"), false)] {
        let linked = checked("glass", &vertex.text(&NoFiles).unwrap(), &vertex.link_rules());
        assert_eq!(semantics(&linked).contains(&"TEXCOORD1"), page);
        assert_eq!(linked.vertex.contains("v_tc2.xy = a_lightmap_texcoord;"), page);
        assert!(!semantics(&linked).contains(&"BLENDWEIGHT0"));
    }
}

#[test]
fn ce_kit_outputs_link_with_the_structure_stream() {
    let vertex = super::decorator_vertex_shaders_halo2::as_halo1_stage(
        "in vec3 a_NORMAL1;\nout vec2 v_TEXCOORD0;\nvoid main() {\n    gl_Position = vec4(1.0);\n    v_TEXCOORD0 = a_NORMAL1.xy;\n}\n",
    );
    let rules = Dx9LinkRules { kit_clip: true, vertex_bank: None, pin_far: false };
    let linked = checked("CE structure", &vertex, &rules);
    assert!(semantics(&linked).contains(&"NORMAL1"));
    assert!(linked.vertex.contains("v_tc0 = vec4(v_TEXCOORD0, 0.0, 1.0);"));
    assert_eq!(linked.vertex.matches("gl_Position.y = -gl_Position.y;").count(), 1);
}

#[test]
fn ce_environment_kit_stages_trim_their_static_vertex_banks() {
    use crate::interface::BlockLifetime;
    use crate::link_dx9::VERTEX_BANK;

    let Some(root) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else { return };
    let sources = KitFiles::beside(&root);
    for (vertex, rows) in [
        (Halo1Vertex::Environment, 17),
        (kit("environment_texture"), 13),
        (kit("environment_fog"), 9),
    ] {
        let name = format!("{vertex:?}");
        let text = vertex.text(&sources).unwrap_or_else(|fault| panic!("{name}: {:?}", fault.why));
        assert!(text.contains(&format!("uniform vec4 c[{rows}];")), "{name}: {text}");
        let linked = checked(&name, &text, &vertex.link_rules());
        for lifetime in [BlockLifetime::Material, BlockLifetime::Draw] {
            let block = linked.interface.block(lifetime).unwrap();
            assert_eq!(block.members[0].name, VERTEX_BANK, "{name}");
            assert_eq!(block.members[0].count, rows, "{name}");
            assert_eq!(block.members[0].offset, 0, "{name}");
        }
    }
}

/// A shiny part fades by where its object is, not by where it is itself
/// (sapien 0x61EEF0), so that all parts of one object fade together.
#[test]
fn a_models_reflection_fades_by_the_objects_center() {
    let text = Halo1Vertex::Model.text(&NoFiles).unwrap();
    let center = text.split("void main()").nth(1).expect("a main").matches("object_center()").count();
    assert!(center > 0 && text.contains("uniform vec4 u_object_center;"), "{text}");
}

/// With `BLAM_TEST_HCEEK`, every vertex shader of the kit links as a stage of
/// its own.
#[test]
fn every_kit_vertex_shader_validates() {
    let Some(root) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else {
        return;
    };
    let kit = KitFiles::beside(&root);
    let mut files: Vec<String> = std::fs::read_dir(root.join("../shaders/vsh"))
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".vsh"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no shaders beside {}", root.display());
    for file in files {
        let vertex = Halo1Vertex::Kit(file.clone());
        let text = vertex.text(&kit).unwrap_or_else(|fault| panic!("{file}: {:?}", fault.why));
        checked(&file, &text, &vertex.link_rules());
    }
}
