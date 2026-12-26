//! Every vertex stage is one the linker and naga take, and the rules of the
//! games that a stage's text carries.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::vertex_registers::{BAKED_LIGHTMAPS, HALO1_SURFACES, HALO2_SURFACES};
use super::vertex_stages::{CLASSIFICATIONS, Halo1Vertex, Halo2Vertex};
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

/// A vertex shader as Halo 2's tags have it, whatever the tag, by the element
/// asked for: the second has one node, the seventh some.
struct OneShader;

impl ShaderSources for OneShader {
    fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
        let ShaderFile::Tag { group: [b'v', b'r', b't', b'x'], field, .. } = file else { return Err(SourceError::Missing) };
        let skinned = field.contains("dx11[6]");
        let nodes = if skinned { ", float4 n : BLENDINDICES0, float4 w : BLENDWEIGHT0" } else { "" };
        let place = if skinned {
            "int4 a0; float4 at = n * c[7].wwww; a0.x = at.x; float4 r0 = float4(0, 0, 0, 1); \
             r0.x = dot(p, w.xxxx * c[a0.x + 50]); r0.y = dot(p, w.xxxx * c[a0.x + 51]); r0.z = dot(p, w.xxxx * c[a0.x + 52]);"
        } else if field.contains("dx11[1]") {
            "float4 r0 = float4(dot(p, c[50]), dot(p, c[51]), dot(p, c[52]), 1);"
        } else {
            "float4 r0 = p;"
        };
        Ok(Arc::new(SourceText::of(&format!(
            "struct VS_OUTPUT {{ float4 oPos : SV_POSITION; float4 oT0 : TEXCOORD0; float4 oT7 : TEXCOORD7; }};\n\
             float4 c[96*2+16] : register(c0);\n\
             VS_OUTPUT main(float4 p : POSITION0, float4 t : TEXCOORD0{nodes}) {{\n\
             \x20   VS_OUTPUT o;\n    {place}\n    float4 oPos = float4(dot(r0, c[0]), dot(r0, c[1]), dot(r0, c[2]), dot(r0, c[3]));\n\
             \x20   o.oT0 = t * c[18 + 2].xyyy + c[18 + 2].zwww;\n    o.oPos = float4(oPos.x, oPos.y, c[10].z + c[10].w * oPos.w, oPos.w);\n\
             \x20   o.oT7 = oPos;\n    return o;\n}}\n"
        ))))
    }
}

/// `pixel` behind a vertex stage, through naga.
pub(super) fn linked(pixel: &Dx9Pixel) -> Result<(), String> {
    let outputs = |write: &dyn Fn(&str, &str) -> String| -> String {
        VARYINGS.iter().map(|(name, _)| write(if *name == "v_fog" { "float" } else { "vec4" }, name)).collect()
    };
    let text = format!(
        "in vec3 a_position;\n{}void main() {{\n    gl_Position = baboon_draw_view_projection * vec4(a_position, 1.0);\n{}}}\n",
        outputs(&|ty, name| format!("out {ty} {name};\n")),
        outputs(&|ty, name| format!("    {name} = {ty}(1.0);\n")),
    );
    let linked = link_dx9(&text, pixel, &Dx9LinkRules { kit_clip: false, vertex_bank: None, pin_far: false })?;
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

/// The registers of a surface's stage are the renderer's rows and its vertices
/// the mesh's, whole. Every stage of the surface finds the place by the same
/// lines, and hands on the clip position that the depth's digits are from.
#[test]
fn a_halo_2_surface_reads_the_renderers_rows() {
    for (classification, nodes) in [(0, false), (1, false), (6, true)] {
        let vertex = tag("lightmap_dynamic_tex", classification);
        let text = vertex.text(&OneShader).unwrap_or_else(|fault| panic!("{:?}", fault.why));
        assert!(!text.contains("c[") && text.contains("u_texture_rows[2]") && text.contains("(-baboon_view_row(1))"), "{text}");
        assert_eq!(text.contains("node_row(int("), nodes, "{text}");
        assert_eq!((text.contains("uniform vec4 u_bones[192];"), text.contains("uniform vec4 u_bones[3];")), (nodes, classification == 1), "{text}");
        let linked = checked("lightmap_dynamic_tex", &text, &vertex.link_rules());
        assert_eq!(semantics(&linked).contains(&"BLENDWEIGHT0"), nodes);
        assert!(text.contains("v_tc7 = "), "{text}");
    }
    // `water_static` has codes for vertices in the world and for one node, so
    // a skinned mesh's are brought into the world first.
    let brought = tag("water_static", 6);
    let text = brought.text(&OneShader).unwrap();
    assert!(text.contains("a_POSITION0 = (vec4(brought_point(), 1.0));") && text.contains("uniform vec4 u_bones[192];"), "{text}");
    checked("water_static", &text, &brought.link_rules());
}

/// A `*_sky` shader is on the far plane, and so is what is drawn there.
#[test]
fn a_sky_stage_is_pinned_to_the_far_plane() {
    let (near, far) = (tag("transparent_generic_default", 0), tag("transparent_generic_default_sky", 0));
    assert!(!near.link_rules().pin_far && far.link_rules().pin_far && near.clone().at_far_plane().link_rules().pin_far);
    assert_eq!(Halo2Vertex::World.source_file(), near.source_file());
    assert!(!near.uses_scale_rows() && !far.uses_scale_rows() && tag("hologram", 0).uses_scale_rows());
}

/// Every vertex shader asks for the code that MCC runs, a surface's and one
/// with its own bank of registers alike: the grid's `water` once took the
/// `dx9` code, which reads the picture behind it another way.
#[test]
fn halo_2_shaders_take_the_dx11_code() {
    let baked = BAKED_LIGHTMAPS.map(|prefix| format!("{prefix}_tex"));
    let banks = ["water", "effect", "particle", "particle_distortion", "weather_particle", "decal", "screen"].map(str::to_owned);
    for name in HALO2_SURFACES.iter().map(|(name, _)| (*name).to_owned()).chain(baked).chain(banks) {
        for classification in [0, 1, 6] {
            let Some(ShaderFile::Tag { field, .. }) = tag(&name, classification).source_file() else { panic!("{name}: no tag") };
            assert!(field.starts_with("geometry classifications dx11["), "{name}: {field}");
        }
    }
    let grid = Halo2Vertex::Decorator(r"rasterizer\vertex_shaders_dx9\water[0]".to_owned());
    assert!(matches!(grid.source_file(), Some(ShaderFile::Tag { field: "geometry classifications dx11[0]/code", .. })));
    assert!(grid.link_rules().kit_clip && tag("screen", 0).link_rules().kit_clip);
}

/// Without the kit's file there is no stage, and the fault names the file.
#[test]
fn a_missing_file_is_named() {
    for (vertex, file) in [(Halo1Vertex::Screen, "screen.vsh"), (Halo1Vertex::Model, "model_fogged.vsh"), (kit("transparent_plasma"), "transparent_plasma_m.vsh")] {
        let fault = vertex.text(&OneShader).unwrap_err();
        assert_eq!(fault.why, ShaderFaultKind::MissingFile(ShaderFile::Kit(format!("shaders\\vsh\\{file}"))));
    }
}

/// With `BLAM_TEST_HCEEK`, every surface's stage links for a level's vertices
/// and for an object's, with the renderer's rows for all of its registers.
#[test]
fn every_halo_ce_surface_links() {
    let Some(root) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else { return };
    let sources = KitFiles::beside(&root);
    let text = |vertex: &Halo1Vertex| vertex.text(&sources).unwrap_or_else(|fault| panic!("{vertex:?}: {:?}", fault.why));
    for (name, ..) in HALO1_SURFACES {
        for skinned in [false, true] {
            let vertex = kit(name).for_mesh(skinned);
            let text = text(&vertex);
            assert!(!text.contains("uniform vec4 c["), "{name}: {text}");
            let linked = checked(name, &text, &vertex.link_rules());
            assert_eq!(semantics(&linked).contains(&"BLENDWEIGHT0"), skinned, "{name}");
        }
    }
    for vertex in [
        Halo1Vertex::Model,
        Halo1Vertex::ModelReflection,
        Halo1Vertex::Transparent,
        Halo1Vertex::TransparentCube,
        Halo1Vertex::TransparentLit,
        Halo1Vertex::GlassDiffuseLight,
    ] {
        checked(&format!("{vertex:?}"), &text(&vertex), &vertex.link_rules());
    }

    // Only a surface with a lightmap page has the page's coordinates: what
    // draws glass on an object feeds none.
    for (vertex, page) in [(Halo1Vertex::GlassDiffuseLight, true), (kit("transparent_glass_diffuse_light"), false)] {
        let linked = checked("glass", &text(&vertex), &vertex.link_rules());
        assert_eq!(semantics(&linked).contains(&"TEXCOORD1"), page);
    }

    // A shiny part fades by where its object is, not by where it is itself
    // (sapien 0x61EEF0), so that all parts of one object fade together.
    let model = text(&Halo1Vertex::Model);
    assert!(model.contains("faded(u_tints[0])") && model.contains("uniform vec4 u_object_center;"), "{model}");
    // The fog's rows are read by every stage that fogs.
    for name in ["model", "transparent_generic", "transparent_glass_tint", "transparent_plasma", "transparent_water_opacity"] {
        assert!(text(&kit(name)).contains("u_gel_rows["), "{name}");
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
        // These four have only the registers they read.
        (kit("convolution"), 8),
        (kit("lens_flare"), 5),
        (kit("screen"), 5),
        (kit("screen2"), 11),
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
