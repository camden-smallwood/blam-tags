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

/// Halo CE's vertex fog (the fog block of the kit's `transparent_*.vsh`)
/// runs only when the draw sets texture row 9's `w`, and after the stage's
/// own outputs, which it scales: every transparent stage fogs both fades
/// (`D0.a`, `D1`), glass and plasma `D0.a` alone, water's opacity writes the
/// atmospheric term to `T2`, the bumped reflections `T4`. The model stage
/// writes the planar term to `D0.a`.
#[test]
fn transparent_stages_fog_only_when_the_level_feeds_it() {
    const GATE: &str = "if (u_texture_rows[9].w != 0.0)";
    let text = |vertex: Halo1Vertex| {
        let name = format!("{vertex:?}");
        let text = vertex.text(&NoFiles).unwrap_or_else(|fault| panic!("{name}: {:?}", fault.why));
        let main = text.split_once("void main()").map(|(_, main)| main.to_owned()).unwrap_or_else(|| panic!("{name}: no main"));
        (name, main)
    };
    for vertex in [Halo1Vertex::Transparent, Halo1Vertex::TransparentCube, Halo1Vertex::TransparentLit, kit("transparent_generic_screenspace")] {
        let (name, main) = text(vertex);
        let (before, after) = main.split_once(GATE).unwrap_or_else(|| panic!("{name}: no fog block"));
        assert!(before.contains("v_color0 = ") && before.contains("v_color1 = "), "{name}: the fade is written first");
        assert!(after.contains("v_color0.a *= fog_survival;") && after.contains("v_color1 *= fog_survival;"), "{name}");
    }
    let (_, model) = text(Halo1Vertex::Model);
    let (_, fog) = model.split_once(GATE).expect("the model's fog block");
    assert!(fog.contains("v_color0.a = fog_planar;"), "`model_fogged.vsh`: {model}");
    for vertex in [kit("transparent_glass_tint"), kit("transparent_glass_reflection_flat"), kit("transparent_plasma")] {
        let (name, main) = text(vertex);
        let (before, after) = main.split_once(GATE).unwrap_or_else(|| panic!("{name}: no fog block"));
        assert!(before.contains("v_tc0."), "{name}: after the stage's own outputs");
        assert!(after.contains("v_color0.a *= fog_survival;") && !after.contains("v_color1 *="), "{name}: glass fogs D0.a only");
    }
    let (_, water) = text(kit("transparent_water_opacity"));
    let (_, fog) = water.split_once(GATE).expect("water's fog block");
    assert!(fog.contains("v_tc2 = vec4(clamp(dot(vec4(position, 1.0), u_gel_rows[0]), 0.0, 1.0));"), "{water}");
    for vertex in [kit("transparent_glass_reflection_bumped"), kit("transparent_water_reflection")] {
        let (name, main) = text(vertex);
        let (_, fog) = main.split_once(GATE).unwrap_or_else(|| panic!("{name}: no fog block"));
        assert!(fog.contains("v_tc4 = vec4(clamp(fog_z, 0.0, 1.0));") && fog.contains("v_color0.a *= fog_survival;"), "{name}");
    }
}

/// The kit's files that do the same as one of our stages line for line take
/// that stage.
#[test]
fn halo_2_files_that_match_a_stage_share_it() {
    let text = |name: &str| tag(name, 0).text(&NoFiles).unwrap();
    for same in [
        &["lightaccum_frustum_no_specular_tex", "lightaccum_frustum_tex_first_person"][..],
        &["lightaccum_frustum_no_specular_tex_detail", "lightaccum_frustum_tex_first_person_detail", "lightaccum_frustum_tex_first_person_change_color"],
        &["water_edge_blend", "texture_camera"],
    ] {
        for name in &same[1..] {
            assert_eq!(text(name), text(same[0]), "{name}");
        }
    }
    // Detail at `tc3`, not `tc4` as the gel's own.
    assert!(text("lightaccum_frustum_no_specular_tex_detail").contains("v_tc3.xy = base * u_texture_rows[1].xy"));
    assert!(!text("lightaccum_frustum_no_specular_tex").contains("v_tc3.xy = base"));
}

/// The lightmap pass of a change-color shader reads `Vn11` to `Vn15`, which
/// the game has at c203 to c207.
#[test]
fn a_change_color_lightmap_reads_vn11_to_vn15() {
    for name in ["lightmap_dynamic_tex_change_color", "lightmap_dynamic_tex_change_color_env"] {
        let vertex = tag(name, 6);
        let text = vertex.text(&NoFiles).unwrap();
        for register in 1..6 {
            assert!(text.contains(&format!("u_tints[{register}]")), "{name}: Vn{}", register + 10);
        }
        let linked = checked(name, &text, &vertex.link_rules());
        assert!(linked.vertex.contains("u_tints"), "{name}");
    }
    let env = tag("lightmap_dynamic_tex_change_color_env", 0).text(&NoFiles).unwrap();
    assert!(env.contains("v_tc2.xyz = normal * dot(normal, to_eye)"));
}

/// The water stages read c21 to c25 from the draw; no other stage has them.
#[test]
fn only_the_water_stages_read_the_water_rows() {
    for (name, _) in HALO2_PROGRAMS {
        let text = tag(name, 0).text(&NoFiles).unwrap();
        assert_eq!(text.contains("uniform vec4 u_water_rows[5];"), name.starts_with("water_") && name != "water_edge_blend", "{name}");
    }
    let pool = tag("water_pool", 0).text(&NoFiles).unwrap();
    // Held to the screen, and the screen's y turned as the game's runs down.
    assert!(pool.contains("max(min(screen.xy / screen.w, water_row(0).x), 0.0)"));
    assert!(pool.contains("vec4(drawn.x, -drawn.y, drawn.zw)"));
}

/// `transparent_simple_world` draws the vertex's color.
#[test]
fn the_simple_world_stage_reads_the_vertex_color() {
    let vertex = tag("transparent_simple_world", 0);
    let linked = checked("transparent_simple_world", &vertex.text(&NoFiles).unwrap(), &vertex.link_rules());
    assert!(semantics(&linked).contains(&"COLOR0"));
}
