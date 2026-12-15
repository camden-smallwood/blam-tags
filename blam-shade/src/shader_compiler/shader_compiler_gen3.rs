//! Halo 3's and Reach's render method compiles (Ares
//! `shader_compiler/shader_compiler.h`, `c_shader_compilation_interface::
//! compile_shader`): the entry points and vertex types tool compiles a
//! definition with, and the pass its two translated stages are put
//! together into (its programs' sources, what it binds). Halo 4's material
//! shaders share the pass.

use crate::hlsl::emit::Translated;
use crate::hlsl::parse::{TextureKind, Type};
use blam_tags::render_method::dialect::RenderMethodDialect;

/// `default_vs` of `screen.fx`, for a triangle that covers the picture.
pub const SCREEN_VERTEX: &str = include_str!("screen.vert");

/// What a pass names, whichever stage reads it.
#[derive(Debug)]
pub struct Gen3Pass {
    /// Over the whole picture, with no geometry: a `shader_screen`.
    pub fullscreen: bool,
    pub vertex: String,
    pub pixel: String,
    pub uniforms: Vec<(String, Type)>,
    pub textures: Vec<(String, TextureKind)>,
}

/// The game's `Nodes[70]` holds one mesh's node map, uploaded a mesh at a time.
/// The renderer's vertices name the skeleton's own nodes, all at once (up to
/// its bone budget, `bones`), with the last kept spare.
const fn node_slots(bones: usize) -> usize {
    bones + 1
}

/// Indices into [`VERTEX_TYPES`]. The rigid one is read only by the shader
/// sweeps (Baboon's `harness::wgpu_sweeps`).
pub const VERTEX_RIGID: usize = 1;

pub const VERTEX_SKINNED: usize = 2;

/// tool's tables of entry point, vertex type and deform names, in the order
/// of the definitions' `vertex type` options (world, rigid, skinned), then the flat types decals draw on.
pub const VERTEX_TYPES: [(&str, &str); 5] = [
    ("s_world_vertex", "deform_world"),
    ("s_rigid_vertex", "deform_rigid"),
    ("s_skinned_vertex", "deform_skinned"),
    ("s_flat_world_vertex", "deform_flat_world"),
    ("s_flat_rigid_vertex", "deform_flat_rigid"),
];

/// tool's name for an entry point, where the tag's enum spells it for people.
pub fn entry_name(dialect: RenderMethodDialect, option: &str) -> &str {
    match (dialect, option) {
        (_, "vertex color lighting") => "static_per_vertex_color",
        (_, "water tessellation") => "water_tessellation",
        (_, "water shading") => "water_shading",
        // Reach tool's `entry_point` table, `off_14290E110`.
        (RenderMethodDialect::Reach, "imposter_static_lighting_sh") => "imposter_static_sh",
        (RenderMethodDialect::Reach, "imposter_static_lighting_prt_ambient") => {
            "imposter_static_prt_ambient"
        }
        (_, other) => other,
    }
}

/// The function each stage compiles. Some entry points share one. Reach's
/// are tool's `off_14290DCC0` (vertex) and `off_14290DBD0` (pixel).
pub fn entry_functions(dialect: RenderMethodDialect, entry: &str) -> (String, String) {
    let pair = |vertex: &str, pixel: &str| (vertex.to_owned(), pixel.to_owned());
    match (dialect, entry) {
        (_, "static_prt_ambient" | "static_prt_linear" | "static_prt_quadratic") => {
            (format!("{entry}_vs"), "static_prt_ps".to_owned())
        }
        (RenderMethodDialect::Halo3, "dynamic_light_cinematic") => {
            pair("dynamic_light_cine_vs", "dynamic_light_cine_ps")
        }
        (RenderMethodDialect::Reach, "dynamic_light") => {
            pair("default_dynamic_light_vs", "dynamic_light_ps")
        }
        (RenderMethodDialect::Reach, "dynamic_light_cinematic") => {
            pair("default_dynamic_light_vs", "dynamic_light_cine_ps")
        }
        (RenderMethodDialect::Reach, "dynamic_light_hq_shadows") => {
            pair("default_dynamic_light_vs", "dynamic_light_hq_shadows_ps")
        }
        (RenderMethodDialect::Reach, "dynamic_light_cinematic_hq_shadows") => pair(
            "default_dynamic_light_vs",
            "dynamic_light_cine_hq_shadows_ps",
        ),
        (RenderMethodDialect::Reach, "imposter_static_prt_ambient") => {
            pair("imposter_static_prt_ambient_vs", "imposter_static_prt_ps")
        }
        (_, other) => (format!("{other}_vs"), format!("{other}_ps")),
    }
}

/// Direct3D lets a stage write less of a semantic than the next reads, as
/// `cortana.fx`'s `static_sh_vs` does with `COLOR1`, the rest reading 0; GLSL
/// will not link that. The vertex stage writes them all instead.
fn widen_varyings(vertex: &str, pixel: &str) -> String {
    let mut source = vertex.to_owned();
    for line in vertex.lines() {
        let Some((width, name)) = line
            .strip_prefix("out vec")
            .and_then(|rest| rest.split_once(' '))
        else {
            continue;
        };
        let name = name.trim_end_matches(';');
        let Ok(width) = width.parse::<usize>() else {
            continue;
        };
        let wanted = (2..=4).find(|wider| {
            *wider > width
                && pixel
                    .lines()
                    .any(|line| line == format!("in vec{wider} {name};"))
        });
        let Some(wider) = wanted else {
            continue;
        };
        let zeros = ", 0.0".repeat(wider - width);
        source = source.replace(line, &format!("out vec{wider} {name};"));
        let prefix = format!("{name} = ");
        let widened: Vec<String> = source
            .lines()
            .map(|line| {
                match line
                    .trim_start()
                    .strip_prefix(&prefix)
                    .and_then(|value| value.strip_suffix(';'))
                {
                    Some(value) => format!("    {name} = vec{wider}({value}{zeros});"),
                    None => line.to_owned(),
                }
            })
            .collect();
        source = widened.join("\n");
    }
    source
}

/// Which stage's source a text patch looks in.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchStage {
    Vertex,
    Pixel,
}

/// Halo 3's and Reach's node rows, flat in the source.
const NODES_ROWS: &str = "Nodes[210]";
/// Halo 4's node rows, the same shape.
const H4_NODES_ROWS: &str = "vs_model_skinning_matrices[210]";
/// A skinned vertex's weights, which the spare node takes over when there
/// are none.
const NODE_WEIGHTS: &str = "hlsl_p0.node_weights = a_BLENDWEIGHT0;";
/// The vertex's occlusion ratio, clamped after.
const PRT_RAVI: &str = "v_TEXCOORD7 = hlsl_result.prt_ravi_diff;";
/// Reach's binormal handedness from the position's w.
const AUTHORED_BINORMAL_SCALE: &str = "float l_binormal_scale = ((l_vertex.position.w * 2.) - 1.);";
/// Halo 4's tangent, whose w would carry the handedness.
const TANGENT_WITHOUT_HANDEDNESS: &str = "hlsl_p0.tangent = a_TANGENT0;";
/// Halo 4's shadow mask read at the pixel.
const SHADOW_MASK_FETCH: &str = "texelFetch(l_shadowMask, l_screen_texcoord.xy, l_screen_texcoord.z)";
/// The camo's frame read, ahead of the tone curve.
const TRUE_SCENE_COLOR: &str = "vec3 l_true_scene_color = l_ldr_color.xyz;";

/// Every exact emitter text [`pass_of`] patches, with the stage it looks
/// in. A miss is silent, so a sweep checks each still occurs in some kit
/// pass's source before the patches (WP16b-03).
#[cfg(any(test, feature = "test-support"))]
pub const PATCH_ANCHORS: [(PatchStage, &str); 8] = [
    (PatchStage::Vertex, NODES_ROWS),
    (PatchStage::Vertex, H4_NODES_ROWS),
    (PatchStage::Vertex, NODE_WEIGHTS),
    (PatchStage::Vertex, PRT_RAVI),
    (PatchStage::Vertex, AUTHORED_BINORMAL_SCALE),
    (PatchStage::Vertex, TANGENT_WITHOUT_HANDEDNESS),
    (PatchStage::Pixel, SHADOW_MASK_FETCH),
    (PatchStage::Pixel, TRUE_SCENE_COLOR),
];

/// Which of [`PATCH_ANCHORS`], by index, occur in a pass's `vertex` and
/// `pixel` sources as translated, before [`pass_of`] patches them.
#[cfg(any(test, feature = "test-support"))]
pub fn anchors_in<'a>(
    vertex: &'a str,
    pixel: &'a str,
) -> impl Iterator<Item = usize> + 'a {
    PATCH_ANCHORS
        .iter()
        .enumerate()
        .filter(move |(_, (stage, anchor))| match stage {
            PatchStage::Vertex => vertex.contains(anchor),
            PatchStage::Pixel => pixel.contains(anchor),
        })
        .map(|(index, _)| index)
}

/// What a pass binds, from its two stages' reflections, with no text
/// (LOAD-PERF E): the uniforms and textures [`pass_of`] keeps, the node
/// palette sized as there. What a level load's materials learn their
/// values and textures from, translated for wgpu.
/// `bones` is the renderer's bone budget, which sizes the node palette.
pub fn reflection_of(vertex: Translated, pixel: Translated, bones: usize) -> Gen3Pass {
    pass_of_texts(vertex, pixel, bones, false)
}

/// The pass `vertex` and `pixel` make, its text patched for the renderer:
/// the node palette sized to `bones` (the renderer's bone budget) plus a
/// spare, and the text patches at the emitter anchors below.
pub fn pass_of(vertex: Translated, pixel: Translated, bones: usize) -> Gen3Pass {
    pass_of_texts(vertex, pixel, bones, true)
}

/// [`pass_of`]; without `texts`, only its reflection is worked out.
fn pass_of_texts(vertex: Translated, pixel: Translated, bones: usize, texts: bool) -> Gen3Pass {
    let node_slots = node_slots(bones);
    let mut uniforms = vertex.uniforms;
    // Halo 4 calls them `vs_model_skinning_matrices`, the same shape.
    let nodes = uniforms.iter_mut().find_map(|(name, ty)| match ty {
        Type::Array(_, Some(nodes)) if name == "Nodes" || name == "vs_model_skinning_matrices" => {
            Some(nodes)
        }
        _ => None,
    });
    let spare = nodes.map(|nodes| {
        *nodes = node_slots;
        node_slots - 1
    });
    for uniform in pixel.uniforms {
        if !uniforms.iter().any(|known| known.0 == uniform.0) {
            uniforms.push(uniform);
        }
    }
    let mut textures = vertex.textures;
    for texture in pixel.textures {
        if !textures.iter().any(|known| known.0 == texture.0) {
            textures.push(texture);
        }
    }
    if !texts {
        return Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms, textures };
    }
    // The albedo pass lays depth that later passes test equal against, from
    // other shaders' arithmetic: Direct3D's `precise` positions, in GLSL terms.
    let invariant = vertex
        .source
        .replacen('\n', "\ninvariant gl_Position;\n", 1);
    // Flat in the source, three rows to a node.
    let source = widen_varyings(&invariant, &pixel.source)
        .replace(NODES_ROWS, &format!("Nodes[{}]", node_slots * 3))
        .replace(H4_NODES_ROWS, &format!("vs_model_skinning_matrices[{}]", node_slots * 3));
    // A skinned vertex without weights rides the spare node, which holds still.
    let source = source.replace(
        NODE_WEIGHTS,
        "hlsl_p0.node_weights = a_BLENDWEIGHT0;
    if (dot(a_BLENDWEIGHT0, vec4(1.0)) <= 0.0) {
        hlsl_p0.node_weights = vec4(1.0, 0.0, 0.0, 0.0);
        hlsl_p0.node_indices = uvec4(STILL_NODE_SLOT);
    }",
    );
    let source = source.replace("STILL_NODE_SLOT", &format!("{}u", spare.unwrap_or(0)));
    // A vertex's occlusion ratio divides by the light's response to its
    // normal. Level probes keep that well above its floor, but the default
    // probe is lit nearly from one side, so on knobbly geometry a ratio of 100
    // interpolates across pixels that are properly lit. Occlusion only dims.
    let source = source.replace(
        PRT_RAVI,
        "v_TEXCOORD7 = hlsl_result.prt_ravi_diff;\n    v_TEXCOORD7.x = min(v_TEXCOORD7.x, 1.0);",
    );
    // Reach keeps the binormal's handedness in the position's w, which the
    // preview's three-component positions leave at 1: every mirrored half
    // lit with the wrong binormal. The preview carries the authored
    // binormal, so its side of the normal and tangent gives the sign.
    let source = if source.contains(AUTHORED_BINORMAL_SCALE) {
        // Functions come before the inputs they would read, so `main` works
        // the sign out into a global first.
        let source = source
            .replace(AUTHORED_BINORMAL_SCALE, "float l_binormal_scale = g_reach_binormal_sign;")
            .replacen("void main() {", "void main() {\n    g_reach_binormal_sign = (dot(cross(a_NORMAL0, a_TANGENT0), a_BINORMAL0) < 0.0) ? -1.0 : 1.0;", 1);
        let source = if source.contains("in vec3 a_BINORMAL0;") {
            source
        } else {
            source.replacen(
                "in vec3 a_NORMAL0;",
                "in vec3 a_NORMAL0;\nin vec3 a_BINORMAL0;",
                1,
            )
        };
        let (version, rest) = source.split_once('\n').unwrap_or((&source, ""));
        format!("{version}\nfloat g_reach_binormal_sign = 1.0;\n{rest}")
    } else {
        source
    };
    // Halo 4 keeps the binormal's handedness in the tangent's w
    // (`generate_binormal(normal, tangent, vertex.tangent.w)`), which the
    // preview's three-component tangents leave at 1. As for Reach, the
    // authored binormal's side of the normal and tangent gives it.
    let source = if source.contains(TANGENT_WITHOUT_HANDEDNESS)
        && source.contains("in vec4 a_NORMAL0;")
    {
        let source = source.replace(
            TANGENT_WITHOUT_HANDEDNESS,
            "hlsl_p0.tangent = vec4(a_TANGENT0.xyz, (dot(cross(a_NORMAL0.xyz, a_TANGENT0.xyz), a_BINORMAL0) < 0.0) ? -1.0 : 1.0);",
        );
        if source.contains("in vec3 a_BINORMAL0;") {
            source
        } else {
            source.replacen(
                "in vec4 a_NORMAL0;",
                "in vec4 a_NORMAL0;\nin vec3 a_BINORMAL0;",
                1,
            )
        }
    } else {
        source
    };
    // Halo 4's lit passes `Load` the shadow mask at their pixel. With no level
    // it is white everywhere, which a texel bound smaller than the picture
    // stands for once the read stays inside it.
    let pixel_source = pixel.source.replace(
        SHADOW_MASK_FETCH,
        "texelFetch(l_shadowMask, min(l_screen_texcoord.xy, textureSize(l_shadowMask, 0) - 1), 0)",
    );
    // The game's camo reads the frame ahead of its tone curve; the preview's
    // copy of what lies behind has been through it. This is that curve undone,
    // the root of `1.5x - 0.5x^3`.
    let pixel_source = pixel_source.replace(
        TRUE_SCENE_COLOR,
        "vec3 l_true_scene_color = 2.0 * sin(asin(clamp(l_ldr_color.xyz, 0.0, 1.0)) / 3.0);",
    );
    Gen3Pass {
        fullscreen: false,
        vertex: source,
        pixel: pixel_source,
        uniforms,
        textures,
    }
}

/// `pass`'s reflection, no text.
pub fn without_text(pass: &Gen3Pass) -> Gen3Pass {
    Gen3Pass { fullscreen: pass.fullscreen, vertex: String::new(), pixel: String::new(), uniforms: pass.uniforms.clone(), textures: pass.textures.clone() }
}

#[cfg(test)]
mod varying_tests {
    use super::widen_varyings;

    #[test]
    fn a_vertex_stage_writes_as_much_as_the_pixel_stage_reads() {
        let vertex = "out vec3 v_COLOR1;\nout vec2 v_TEXCOORD0;\nvoid main() {\n    v_COLOR1 = a.xyz;\n    v_TEXCOORD0 = b;\n}";
        let pixel = "in vec4 v_COLOR1;\nin vec2 v_TEXCOORD0;";
        let widened = widen_varyings(vertex, pixel);
        assert!(widened.contains("out vec4 v_COLOR1;"), "{widened}");
        assert!(
            widened.contains("v_COLOR1 = vec4(a.xyz, 0.0);"),
            "{widened}"
        );
        assert!(widened.contains("out vec2 v_TEXCOORD0;"));
        assert!(widened.contains("v_TEXCOORD0 = b;"));
        assert_eq!(
            widen_varyings(vertex, "in vec3 v_COLOR1;\nin vec2 v_TEXCOORD0;"),
            vertex
        );
    }
}

/// Each of [`pass_of`]'s text patches, fed a stage holding its anchor: a
/// change to what the emitter writes there shows here, not as a silent miss.
#[cfg(test)]
mod patch_tests {
    use super::{PATCH_ANCHORS, PatchStage, anchors_in};

    /// Each anchor is found in its own stage's source and not in the
    /// other's, so the sweep's finding is about the stage `pass_of` patches.
    #[test]
    fn each_anchor_is_found_only_in_the_stage_it_patches() {
        for (index, (stage, anchor)) in PATCH_ANCHORS.iter().enumerate() {
            let (vertex, pixel) = match stage {
                PatchStage::Vertex => (*anchor, ""),
                PatchStage::Pixel => ("", *anchor),
            };
            assert!(anchors_in(vertex, pixel).any(|found| found == index), "{anchor}");
            let (vertex, pixel) = (pixel, vertex);
            assert!(!anchors_in(vertex, pixel).any(|found| found == index), "{anchor} in the other stage");
        }
    }

    use super::pass_of;
    use crate::hlsl::emit::Translated;
    use crate::hlsl::parse::{Scalar, Type};

    /// A renderer's bone budget (Baboon's preview: 256).
    const BONES: usize = 256;
    const NODE_SLOTS: usize = BONES + 1;

    fn stage(source: &str) -> Translated {
        Translated {
            source: source.to_owned(),
            uniforms: Vec::new(),
            textures: Vec::new(),
            attributes: Vec::new(),
            interface: None,
            bindings: None,
        }
    }

    fn vertex_of(source: &str) -> String {
        pass_of(stage(source), stage("#version 410\n"), BONES).vertex
    }

    fn pixel_of(source: &str) -> String {
        pass_of(stage("#version 410\n"), stage(source), BONES).pixel
    }

    #[test]
    fn the_skinning_palette_grows_to_the_preview_s_node_slots() {
        let mut vertex = stage("#version 410\nuniform vec4 Nodes[210];\nuniform vec4 vs_model_skinning_matrices[210];\n");
        vertex.uniforms.push((
            "Nodes".to_owned(),
            Type::Array(Box::new(Type::Vector(Scalar::Float, 4)), Some(70)),
        ));
        let pass = pass_of(vertex, stage("#version 410\n"), BONES);
        let rows = NODE_SLOTS * 3;
        assert!(pass.vertex.contains(&format!("Nodes[{rows}]")), "{}", pass.vertex);
        assert!(
            pass.vertex.contains(&format!("vs_model_skinning_matrices[{rows}]")),
            "{}",
            pass.vertex
        );
        assert!(!pass.vertex.contains("[210]"), "{}", pass.vertex);
        assert!(matches!(
            &pass.uniforms[0].1,
            Type::Array(_, Some(nodes)) if *nodes == NODE_SLOTS
        ));
    }

    #[test]
    fn a_weightless_vertex_rides_the_spare_node() {
        let anchor = "hlsl_p0.node_weights = a_BLENDWEIGHT0;";
        let mut vertex = stage(&format!("#version 410\nvoid main() {{\n    {anchor}\n}}\n"));
        vertex.uniforms.push((
            "Nodes".to_owned(),
            Type::Array(Box::new(Type::Vector(Scalar::Float, 4)), Some(70)),
        ));
        let source = pass_of(vertex, stage("#version 410\n"), BONES).vertex;
        assert!(source.contains(anchor), "{source}");
        assert!(
            source.contains(&format!("hlsl_p0.node_indices = uvec4({}u);", NODE_SLOTS - 1)),
            "{source}"
        );
        assert!(!source.contains("STILL_NODE_SLOT"), "{source}");
        // With no palette, the spare is node 0.
        let source = vertex_of(&format!("#version 410\nvoid main() {{\n    {anchor}\n}}\n"));
        assert!(source.contains("uvec4(0u)"), "{source}");
    }

    #[test]
    fn a_vertex_s_occlusion_ratio_is_held_to_one() {
        let source = vertex_of("#version 410\nvoid main() {\n    v_TEXCOORD7 = hlsl_result.prt_ravi_diff;\n}\n");
        assert!(source.contains("v_TEXCOORD7.x = min(v_TEXCOORD7.x, 1.0);"), "{source}");
    }

    #[test]
    fn reach_s_binormal_sign_comes_from_the_authored_binormal() {
        let source = vertex_of(
            "#version 410\nin vec3 a_NORMAL0;\nvoid main() {\n    float l_binormal_scale = ((l_vertex.position.w * 2.) - 1.);\n}\n",
        );
        assert!(source.contains("float l_binormal_scale = g_reach_binormal_sign;"), "{source}");
        assert!(source.contains("float g_reach_binormal_sign = 1.0;"), "{source}");
        assert!(source.contains("in vec3 a_BINORMAL0;"), "{source}");
        assert!(source.contains("g_reach_binormal_sign = (dot(cross("), "{source}");
    }

    #[test]
    fn halo_4_s_tangent_gains_its_handedness() {
        let source = vertex_of(
            "#version 410\nin vec4 a_NORMAL0;\nvoid main() {\n    hlsl_p0.tangent = a_TANGENT0;\n}\n",
        );
        assert!(!source.contains("hlsl_p0.tangent = a_TANGENT0;"), "{source}");
        assert!(source.contains("hlsl_p0.tangent = vec4(a_TANGENT0.xyz,"), "{source}");
        assert!(source.contains("in vec3 a_BINORMAL0;"), "{source}");
    }

    #[test]
    fn the_shadow_mask_read_stays_inside_the_texture() {
        let source = pixel_of(
            "#version 410\nvoid main() {\n    x = texelFetch(l_shadowMask, l_screen_texcoord.xy, l_screen_texcoord.z);\n}\n",
        );
        assert!(
            source.contains("texelFetch(l_shadowMask, min(l_screen_texcoord.xy, textureSize(l_shadowMask, 0) - 1), 0)"),
            "{source}"
        );
    }

    #[test]
    fn camo_undoes_the_tone_curve_on_what_lies_behind() {
        let source = pixel_of("#version 410\nvoid main() {\n    vec3 l_true_scene_color = l_ldr_color.xyz;\n}\n");
        assert!(source.contains("2.0 * sin(asin(clamp(l_ldr_color.xyz, 0.0, 1.0)) / 3.0)"), "{source}");
    }
}
