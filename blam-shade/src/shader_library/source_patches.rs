//! The changes made to the games' **source**, because Direct3D 11 and naga's
//! back ends differ or because our renderer gives a pass its values another
//! way. There is no other place that changes a shader's text.

use std::borrow::Cow;
use std::sync::Arc;

use super::{Gen3Dialect, ShaderFile, SourceText};
use crate::shader_compiler::material_shader_halo4::normalize_path;
use crate::shader_compiler::shader_include_gen3::include_tag;

/// One change of one file, made when a request reads it, whatever the request
/// is, and before its text is hashed: a changed row makes other passes.
///
/// The file may hold `anchor` `count` times, or not at all (a mod's own
/// version). Anything else means that the row no longer knows the file, and
/// the request answers a fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourcePatch {
    pub dialect: Gen3Dialect,
    /// As the game's source names it in an `#include`.
    pub file: &'static str,
    /// Empty: `replacement` is the whole file, which no kit has.
    pub anchor: &'static str,
    pub replacement: &'static str,
    pub count: u8,
}

/// The light arrays of `lighting_data`, written through a counted index, the
/// first light's: `[0]`, since both functions run before any other light is
/// added. Metal's compiler faults on the write through a counter that naga
/// bounds, on some machines.
const FLOATING_SHADOW: &str = "lighting\\floating_shadow.fxh";
const DYNAMIC_LIGHTING: &str = "entrypoints\\dynamic_lighting.fxh";

/// Both games use this include name, but only Halo 3 has the early depth return.
pub const HALO3_WATER_SHADING: &str = "water_shading.fx";
const WATER_DEPTH_TEST: &str = "if (depth_water > INTERPOLATORS.position.z)";
const WATER_SCENE_RETURN: &str = "return convert_to_render_target(scene_ldr_texture_color, true, true);";
const WATER_FINAL_RETURN: &str = "return convert_to_render_target(float4(output_color, 1.0f), true, true);";
const CE_WATER_REFLECTION: &str = "shaders\\fx\\transparent_water_reflection.psh";
const CE_RIPPLE_SAMPLE: &str = "Texture0.Sample(TexS0, Tex0.xy)";
const CE_RIPPLE_SAMPLE_BIASED: &str = "Texture0.SampleBias(TexS0, Tex0.xy, c1.y)";
const PARTICLE_ENTRYPOINTS: &str = "fx\\entrypoints\\particle.fxh";
const SOFT_DEPTH: &str = "depth_fade.fxh";
const SOFT_DEPTH_DECODE: &str = "float sceneDepth = 1.0f / ((psDepthConstants.x + psDepthConstants.y) - psDepthConstants.y * depthValue.x);";
const HALO3_SOFT_FADE: &str = "common.fx";
const HALO3_ENTRY_POINTS: &str = "entry_points.fx";
const HALO3_Z_TO_W: &str = "return k.y / (z - k.x);";

pub static SOURCE_PATCHES: &[SourcePatch] = &[
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: FLOATING_SHADOW,
        anchor: "light_direction_specular_scalar[shader_data.lighting_data.light_component_count]",
        replacement: "light_direction_specular_scalar[0]",
        count: 3,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: FLOATING_SHADOW,
        anchor: "light_intensity_diffuse_scalar[shader_data.lighting_data.light_component_count]",
        replacement: "light_intensity_diffuse_scalar[0]",
        count: 3,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: DYNAMIC_LIGHTING,
        anchor: "light_direction_specular_scalar[lighting_data.light_component_count]",
        replacement: "light_direction_specular_scalar[0]",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: DYNAMIC_LIGHTING,
        anchor: "light_intensity_diffuse_scalar[lighting_data.light_component_count]",
        replacement: "light_intensity_diffuse_scalar[0]",
        count: 1,
    },
    // Halo 3's and ODST's patchy fog: the quad is the fixed (x, y, 1, 1), and
    // this matrix, the draw's own, puts it into the view, so that
    // `View_Projection` stays the one every pass of the view reads.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: "patchy_fog.hlsl",
        anchor: "struct s_vertex_in",
        replacement: "float4x4 baboon_patchy_world;\nstruct s_vertex_in",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: "patchy_fog.hlsl",
        anchor: "vertex_out.position= mul(vertex_in.position, View_Projection);",
        replacement: "vertex_in.position= mul(vertex_in.position, baboon_patchy_world);\n\tvertex_out.position= mul(vertex_in.position, View_Projection);",
        count: 1,
    },
    // Halo 3 and ODST pass the offset through a helper parameter, which naga
    // cannot use as a constant sample offset. FXAA samples mip zero, so shift
    // the UV by the offset times the reciprocal frame size before sampling.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: "fxaa3_11.fx",
        anchor: "#define FxaaTexOff(_t, _p, _o, _r) sample2DlodOffset(_t, _p, 0.0, _o)",
        replacement: "#define FxaaTexOff(_t, _p, _o, _r) sample2Dlod(_t, (_p) + float2(_o) * (_r), 0.0)",
        count: 1,
    },
    // Reach's `decorators.hlsl` includes this header, which the include rule
    // cuts to `decorators\decorators`: the decorator source itself. No kit has
    // it. It only sets the alpha test, and Reach's compiled decorator shaders
    // clip at 0.5.
    SourcePatch {
        dialect: Gen3Dialect::Reach,
        file: "decorators\\decorators.h",
        anchor: "",
        replacement: "#define k_decorator_alpha_test_threshold 0.5f\n",
        count: 1,
    },
    // Keep every lane in the quad running through the implicit-derivative
    // samples after the depth test. Select the original result at the end,
    // so the shoreline's mip choice no longer depends on divergent returns.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_WATER_SHADING,
        anchor: WATER_DEPTH_TEST,
        replacement: "\n#define BABOON_WATER_DEPTH_SELECT 1\n\
                      bool baboon_water_behind = (depth_water > INTERPOLATORS.position.z);\n\
                      float4 baboon_water_scene_color = float4(0.0f, 0.0f, 0.0f, 0.0f);\n",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_WATER_SHADING,
        anchor: WATER_SCENE_RETURN,
        replacement: "baboon_water_scene_color = scene_ldr_texture_color;",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_WATER_SHADING,
        anchor: WATER_FINAL_RETURN,
        replacement: "\n#ifdef BABOON_WATER_DEPTH_SELECT\n\
                      return convert_to_render_target(baboon_water_behind ? baboon_water_scene_color : float4(output_color, 1.0f), true, true);\n\
                      #undef BABOON_WATER_DEPTH_SELECT\n\
                      #else\n\
                      return convert_to_render_target(float4(output_color, 1.0f), true, true);\n\
                      #endif\n",
        count: 1,
    },
    // In both MCC particle_base tags, only the particle model reads these
    // values to unpack mesh_vertices. They describe that buffer, not an object.
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: PARTICLE_ENTRYPOINTS,
        anchor: "#include \"fx/particle_index_registers.fxh\"",
        replacement: "#include \"fx/particle_index_registers.fxh\"\n\
                      float4 baboon_particle_position_scale;\n\
                      float4 baboon_particle_position_offset;\n\
                      float4 baboon_particle_uv_scale_offset;",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: PARTICLE_ENTRYPOINTS,
        anchor: "pos_sample.xyz * vs_mesh_position_compression_scale.xyz + vs_mesh_position_compression_offset.xyz",
        replacement: "pos_sample.xyz * baboon_particle_position_scale.xyz + baboon_particle_position_offset.xyz",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: PARTICLE_ENTRYPOINTS,
        anchor: "uv_sample.xy * vs_mesh_uv_compression_scale_offset.xy + vs_mesh_uv_compression_scale_offset.zw",
        replacement: "uv_sample.xy * baboon_particle_uv_scale_offset.xy + baboon_particle_uv_scale_offset.zw",
        count: 1,
    },
    // ComputeDepthFade in both kits assumes Sapien's perspective projection
    // (H4-Q62). Only change its depth decode. Other users of psDepthConstants
    // still get the kit's original register, including its pixel scale.
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: SOFT_DEPTH,
        anchor: "float ComputeDepthFade(float2 screenCoords, float inputDepth)",
        replacement: "float4 baboon_soft_depth_to_distance;\nfloat ComputeDepthFade(float2 screenCoords, float inputDepth)",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: SOFT_DEPTH,
        anchor: SOFT_DEPTH_DECODE,
        replacement: "float sceneDepth = (baboon_soft_depth_to_distance.x + baboon_soft_depth_to_distance.y * depthValue.x) / \
                      (baboon_soft_depth_to_distance.z + baboon_soft_depth_to_distance.w * depthValue.x);",
        count: 1,
    },
    // Halo 3's soft fade turns the scene's depth into distance with the game
    // camera's planes, compiled in (`z_to_w_coeffs`: 0.0078125 and 10240). An
    // object page draws its depth with its own camera, perspective or
    // orthographic, so the drawing view gives the numbers: the game's own in a
    // level. The fade itself is the game's.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_SOFT_FADE,
        anchor: "float z_to_w(float z)",
        replacement: "float4 baboon_soft_depth_to_distance;\n\
                      float baboon_view_distance(float4 position)\n\
                      {\n\
                      \tif (baboon_soft_depth_to_distance.w != 0.0f) { return position.w; }\n\
                      \treturn (baboon_soft_depth_to_distance.x * position.w + baboon_soft_depth_to_distance.y * position.z) / \
                      (baboon_soft_depth_to_distance.z * position.w + baboon_soft_depth_to_distance.w * position.z);\n\
                      }\n\
                      float z_to_w(float z)",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_SOFT_FADE,
        anchor: HALO3_Z_TO_W,
        replacement: "return (baboon_soft_depth_to_distance.x + baboon_soft_depth_to_distance.y * z) / \
                      (baboon_soft_depth_to_distance.z + baboon_soft_depth_to_distance.w * z);",
        count: 1,
    },
    // The fade's own distance is the vertex's clip w, which an orthographic
    // view holds at 1: there it is the distance from the same numbers. In a
    // perspective view (`w` of the numbers not 0) it stays the clip w.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_ENTRY_POINTS,
        anchor: "float3(vertex.texcoord, vsout.position.w)",
        replacement: "float3(vertex.texcoord, baboon_view_distance(vsout.position))",
        count: 5,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: HALO3_ENTRY_POINTS,
        anchor: "vsout.texcoord.z = vsout.position.w;",
        replacement: "vsout.texcoord.z = baboon_view_distance(vsout.position);",
        count: 1,
    },
    // Object PCA is applied before uploading the ordinary rigid/skinned
    // vertex. Its two extra channels ride in position.w and normal.w.
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: "deform.fxh",
        anchor: "deform_flat_rigid(vertex, vertexColor, local_to_world_transform);\n}\n\nvoid deform_previous_rigid(",
        replacement: "if (vertex.normal.w >= 2.0) {\n\
                         vertexColor = float4(1.0 - vertex.position.w, 1.0, 1.0 - f16tof32((uint)(vertex.normal.w - 2.0)), 1.0);\n\
                         vertex.position.w = 1.0;\n\
                         vertex.normal.w = 1.0;\n\
                      }\n\
                      deform_flat_rigid(vertex, vertexColor, local_to_world_transform);\n}\n\nvoid deform_previous_rigid(",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: "deform.fxh",
        anchor: "deform_flat_skinned(vertex, vertexColor, local_to_world_transform);\n}\n\nvoid deform_previous_skinned(",
        replacement: "if (vertex.normal.w >= 2.0) {\n\
                         vertexColor = float4(1.0 - vertex.position.w, 1.0, 1.0 - f16tof32((uint)(vertex.normal.w - 2.0)), 1.0);\n\
                         vertex.position.w = 1.0;\n\
                         vertex.normal.w = 1.0;\n\
                      }\n\
                      deform_flat_skinned(vertex, vertexColor, local_to_world_transform);\n}\n\nvoid deform_previous_skinned(",
        count: 1,
    },
];

impl SourcePatch {
    /// Whether `file` is the one this row changes.
    pub fn is_of(&self, file: &ShaderFile) -> bool {
        if self.anchor.is_empty() {
            return false;
        }
        match file {
            ShaderFile::Include(name) => {
                self.dialect != Gen3Dialect::Halo4 && name.eq_ignore_ascii_case(&include_tag(self.dialect, self.file))
            }
            ShaderFile::Embedded { file, .. } => {
                let path = normalize_path(file);
                let folder = path.strip_suffix(self.file);
                self.dialect == Gen3Dialect::Halo4 && folder.is_some_and(|folder| folder.is_empty() || folder.ends_with('\\'))
            }
            ShaderFile::Kit(_) | ShaderFile::Tag { .. } => false,
        }
    }
}

/// The text for an `#include` that no kit has a file for.
pub(super) fn whole_file(dialect: Gen3Dialect, name: &str) -> Option<&'static str> {
    let name = name.replace('/', "\\");
    let row = SOURCE_PATCHES.iter().find(|patch| patch.anchor.is_empty() && patch.dialect == dialect && patch.file.eq_ignore_ascii_case(&name));
    row.map(|patch| patch.replacement)
}

/// `source`, the text of `file`, as our passes compile it.
pub(super) fn patched(file: &ShaderFile, source: Arc<SourceText>) -> Result<Arc<SourceText>, String> {
    if let ShaderFile::Include(name) = file
        && name.eq_ignore_ascii_case(&include_tag(Gen3Dialect::Halo3, HALO3_WATER_SHADING))
        && !water_depth_select(&source.text)?
    {
        return Ok(source);
    }
    let mut text = Cow::Borrowed(&*source.text);
    if let ShaderFile::Kit(path) = file
        && path.replace('/', "\\").eq_ignore_ascii_case(CE_WATER_REFLECTION)
    {
        // wgpu does not have a sampler MipLODBias. Carry the water-only
        // stage-0 state in an unused lane of the reflection's fog register.
        match text.matches(CE_RIPPLE_SAMPLE).count() {
            0 => {}
            1 => text = Cow::Owned(text.replace(CE_RIPPLE_SAMPLE, CE_RIPPLE_SAMPLE_BIASED)),
            found => return Err(format!("{path}: expected one ripple sample, found {found}")),
        }
    }
    if let ShaderFile::Kit(path) = file
        && matches!(path.replace('/', "\\").to_ascii_lowercase().as_str(), "shaders\\psh\\fog.psh" | "shaders\\psh\\fog_akill.psh")
    {
        // D3D splats the returned scalar into RGBA; the GLSL linker needs
        // the conversion written out. Leave the base-map clip alone.
        let scalar = "return lerp(1 - input.T0.x, result, fog_c.y);";
        if text.contains(scalar) {
            text = Cow::Owned(text.replace(scalar, "return float4(lerp(1 - input.T0.x, result, fog_c.y));"));
        }
    }
    for patch in SOURCE_PATCHES.iter().filter(|patch| patch.is_of(file)) {
        let found = text.matches(patch.anchor).count();
        if found == 0 {
            continue;
        }
        if found != usize::from(patch.count) {
            return Err(format!("{}: {found} times \"{}\", which our change of it expects {} times", patch.file, patch.anchor, patch.count));
        }
        text = Cow::Owned(text.replace(patch.anchor, patch.replacement));
    }
    let changed = match text {
        Cow::Borrowed(_) => None,
        Cow::Owned(text) => Some(Arc::new(SourceText::of(&text))),
    };
    Ok(changed.unwrap_or(source))
}

/// The three changes are one rewrite. ODST and modified shaders that have
/// neither early anchor keep their own final return unchanged.
fn water_depth_select(text: &str) -> Result<bool, String> {
    let depth = text.find(WATER_DEPTH_TEST);
    let early = text.find(WATER_SCENE_RETURN);
    match (depth, early, text.find(WATER_FINAL_RETURN)) {
        (None, None, _) => Ok(false),
        (Some(depth), Some(early), Some(last)) if depth < early && early < last => Ok(true),
        _ => Err(format!("{HALO3_WATER_SHADING}: incomplete or out-of-order depth-select anchors")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(text: &str) -> Arc<SourceText> {
        Arc::new(SourceText::of(text))
    }

    fn embedded(file: &str) -> ShaderFile {
        ShaderFile::Embedded { shader: "shaders\\a".to_owned(), file: file.to_owned() }
    }

    #[test]
    fn a_patch_finds_its_file_and_no_other() {
        let shadow = &SOURCE_PATCHES[0];
        assert!(shadow.is_of(&embedded("data\\shaders\\material_shaders\\include\\materials\\..\\lighting\\Floating_Shadow.fxh")));
        assert!(!shadow.is_of(&embedded("data\\shaders\\material_shaders\\include\\lighting\\dynamic_lighting.fxh")));
        assert!(!shadow.is_of(&embedded("include\\old_lighting\\floating_shadow.fxh")));
        let fog = &SOURCE_PATCHES[4];
        assert!(fog.is_of(&ShaderFile::Include("shaders\\patchy_fog_hlsl".to_owned())));
        assert!(!fog.is_of(&ShaderFile::Include("shaders\\explicit\\patchy_fog".to_owned())), "Reach's");
        assert!(!fog.is_of(&ShaderFile::Kit("shaders\\patchy_fog_hlsl".to_owned())));
    }

    #[test]
    fn a_patch_is_made_as_often_as_it_says_or_not_at_all() {
        let file = embedded("include\\entrypoints\\dynamic_lighting.fxh");
        let line = SOURCE_PATCHES[2].anchor;
        let raw = source(&format!("a.{line} = 1;"));
        let once = patched(&file, Arc::clone(&raw)).unwrap();
        assert_eq!(&*once.text, "a.light_direction_specular_scalar[0] = 1;");
        assert_ne!(once.hash, raw.hash, "another text, another pass");
        let none = source("a mod's own");
        assert!(Arc::ptr_eq(&patched(&file, Arc::clone(&none)).unwrap(), &none));
        assert!(patched(&file, source(&format!("{line} {line}"))).is_err());
    }

    #[test]
    fn halo4_effect_patches_leave_the_legacy_depth_register_and_object_compression_alone() {
        let depth = source(&format!(
            "float ComputeDepthFade(float2 screenCoords, float inputDepth) {{\n\
             {SOFT_DEPTH_DECODE}\n\
             return saturate(sceneDepth - inputDepth);\n}}\n\
             float2 DepthFadePixels(float2 screenCoords) {{ return screenCoords * psDepthConstants.z; }}"
        ));
        let patched_depth = patched(&embedded("include\\depth_fade.fxh"), depth).unwrap();
        assert!(patched_depth.text.contains("float4 baboon_soft_depth_to_distance;"));
        assert!(patched_depth.text.contains("return saturate(sceneDepth - inputDepth);"));
        assert!(patched_depth.text.contains("screenCoords * psDepthConstants.z"));
        assert!(!patched_depth.text.contains(SOFT_DEPTH_DECODE));

        let particle = source(
            "#include \"fx/particle_index_registers.fxh\"\n\
             vertex_pos = pos_sample.xyz * vs_mesh_position_compression_scale.xyz + vs_mesh_position_compression_offset.xyz;\n\
             vertex_uv = uv_sample.xy * vs_mesh_uv_compression_scale_offset.xy + vs_mesh_uv_compression_scale_offset.zw;",
        );
        let patched_particle = patched(&embedded("include\\fx\\entrypoints\\particle.fxh"), Arc::clone(&particle)).unwrap();
        assert!(patched_particle.text.contains("pos_sample.xyz * baboon_particle_position_scale.xyz + baboon_particle_position_offset.xyz"));
        assert!(patched_particle.text.contains("uv_sample.xy * baboon_particle_uv_scale_offset.xy + baboon_particle_uv_scale_offset.zw"));
        assert!(Arc::ptr_eq(&patched(&embedded("include\\core\\model.fxh"), Arc::clone(&particle)).unwrap(), &particle));
    }

    /// Halo 3's soft fade reads the drawing view's numbers in place of the
    /// planes compiled into `z_to_w_coeffs`, and its own distance from them in
    /// every entry that hands it on.
    #[test]
    fn halo3_soft_fade_reads_the_drawing_views_depth() {
        let include = |file: &str| ShaderFile::Include(include_tag(Gen3Dialect::Halo3, file));
        let common = source(&format!(
            "float2 z_to_w_coeffs()\r\n{{\r\n\tconst float zf = 0.007812500f;\r\n}}\r\n\
             float z_to_w(float z)\r\n{{\r\n\tfloat2 k = z_to_w_coeffs();\r\n\t{HALO3_Z_TO_W}\r\n}}\r\n"
        ));
        let patched_common = patched(&include(HALO3_SOFT_FADE), common).unwrap();
        assert!(patched_common.text.contains("float4 baboon_soft_depth_to_distance;"));
        assert!(patched_common.text.contains("float baboon_view_distance(float4 position)"));
        assert!(!patched_common.text.contains(HALO3_Z_TO_W));
        assert_eq!(patched_common.text.matches("float z_to_w(float z)").count(), 1);

        let entry = |file: &str| {
            let lines = "vsout.texcoord = float3(vertex.texcoord, vsout.position.w);\r\n".repeat(2)
                + &"vsout.texcoord= float3(vertex.texcoord, vsout.position.w);\r\n".repeat(3)
                + "vsout.texcoord.z = vsout.position.w;\r\nvsout.normal.w = vsout.position.w;\r\n";
            patched(&include(file), source(&lines)).unwrap()
        };
        let entries = entry(HALO3_ENTRY_POINTS);
        assert_eq!(entries.text.matches("baboon_view_distance(vsout.position)").count(), 6);
        assert!(entries.text.contains("vsout.normal.w = vsout.position.w;"), "only the fade's distance");
        assert!(!entry("entry_points.hlsl").text.contains("baboon_view_distance"), "another file");
    }

    #[test]
    fn ce_water_bias_only_changes_the_reflections_ripple_sample() {
        let file = ShaderFile::Kit(CE_WATER_REFLECTION.to_owned());
        let cube = "Texture3.Sample(TexS3, uvw2.xyz)";
        let reflection = patched(&file, source(&format!("{CE_RIPPLE_SAMPLE}; {cube};"))).unwrap();
        assert_eq!(&*reflection.text, format!("{CE_RIPPLE_SAMPLE_BIASED}; {cube};"));
        assert!(patched(&file, source(&format!("{CE_RIPPLE_SAMPLE}; {CE_RIPPLE_SAMPLE};"))).is_err());
    }

    #[test]
    fn ce_fog_akill_keeps_the_base_map_clip_when_linked() {
        use crate::hlsl::{emit::Stage, naga_check::naga_check};
        use crate::link_dx9::link_dx9;
        use crate::shader_library::{Halo1Vertex, ShaderSources, SourceError};
        use crate::translate::translate_halo1::translate_halo1;

        struct NoIncludes;
        impl ShaderSources for NoIncludes {
            fn file(&self, _: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
                Err(SourceError::Missing)
            }
        }

        let path = "shaders\\psh\\fog_akill.psh";
        let shader = source(
            "SamplerState S0 : register(s0);\nTexture2D S0Tex : register(t0);\n\
             SamplerState S1 : register(s1);\nTexture2D S1Tex : register(t1);\n\
             struct PS_INPUT {\nfloat4 T0 : TEXCOORD0;\nfloat4 T1 : TEXCOORD1;\n};\n\
             float4 fog_c : register(c0);\n\
             half4 main(PS_INPUT input) : SV_TARGET\n{\n\
             half4 tex1 = S1Tex.Sample(S1, input.T1.xy);\n\
             clip(tex1.a - 0.001);\n\
             half4 tex = S0Tex.Sample(S0, input.T0.xy);\n\
             half result = 1 - lerp(fog_c.x, 1, tex.b);\n\
             return lerp(1 - input.T0.x, result, fog_c.y);\n}\n",
        );
        let shader = patched(&ShaderFile::Kit(path.to_owned()), shader).unwrap();
        let pixel = translate_halo1(path, &shader.text, "main", None, &NoIncludes).unwrap();
        assert!(pixel.text.contains("clip(tex1.a - 0.001);"));
        assert_eq!(pixel.samplers.iter().map(|binding| binding.slot).collect::<Vec<_>>(), [0, 1]);
        let vertex = Halo1Vertex::Kit("model_fog_screen.vsh".to_owned()).for_mesh(true);
        let linked = link_dx9(&vertex.text(&NoIncludes).unwrap(), &pixel, &vertex.link_rules()).unwrap();
        naga_check(&linked.vertex, Stage::Vertex).unwrap();
        naga_check(linked.pixel.as_deref().unwrap(), Stage::Pixel).unwrap();
    }

    #[test]
    fn halo4_facial_channels_are_read_only_when_the_morph_stream_marks_them() {
        let file = embedded("data\\shaders\\material_shaders\\include\\deform.fxh");
        for kind in ["rigid", "skinned"] {
            let call = format!("deform_flat_{kind}(vertex, vertexColor, local_to_world_transform);");
            let words = format!("{call}\n}}\n\nvoid deform_previous_{kind}(");
            let edited = patched(&file, source(&words)).unwrap();
            let guard = edited.text.find("if (vertex.normal.w >= 2.0)").unwrap();
            let color = edited.text.find("1.0 - f16tof32((uint)(vertex.normal.w - 2.0))").unwrap();
            assert!(guard < color && color < edited.text.find(&call).unwrap());
            assert!(edited.text.contains("vertexColor = float4(1.0 - vertex.position.w, 1.0,"));
            assert!(edited.text.contains("vertex.normal.w = 1.0;"));
        }
    }

    #[test]
    fn halo3_water_keeps_sampling_before_selecting_the_original_result() {
        use crate::hlsl::emit::{Stage, TranslateOptions, translate};
        use crate::hlsl::parse::parse;
        use crate::hlsl::pre::Preprocessor;

        let file = ShaderFile::Include("shaders\\water_shading_fx".to_owned());
        let shader = format!(
            "Texture2D refraction; SamplerState linear_sampler;\n\
             struct Interpolators {{ float4 position : SV_Position; float2 uv : TEXCOORD0; }};\n\
             float4 convert_to_render_target(float4 color, bool a, bool b) {{ return color; }}\n\
             float4 main_ps(Interpolators INTERPOLATORS) : SV_Target {{\n\
             #ifndef OMIT_DEPTH_TEST\n\
                 float depth_water = 0.5f;\n\
                 {WATER_DEPTH_TEST} {{\n\
                     float4 scene_ldr_texture_color = refraction.SampleLevel(linear_sampler, INTERPOLATORS.uv, 0.0f);\n\
                     {WATER_SCENE_RETURN}\n\
                 }}\n\
             #endif\n\
                 float3 output_color = refraction.Sample(linear_sampler, INTERPOLATORS.uv).rgb;\n\
                 {WATER_FINAL_RETURN}\n\
             }}"
        );
        let changed = patched(&file, source(&shader)).unwrap();
        let emit = |defines: &[(&str, &str)]| {
            let mut include = |_: &str, _: &str| None;
            let tokens = Preprocessor::new(defines, &mut include).run(&changed.text).unwrap();
            let program = parse(&tokens).unwrap();
            translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap().source
        };
        let emitted = emit(&[]);
        let sample = emitted.find("texture(").unwrap();
        let select = emitted.find("? l_baboon_water_scene_color").unwrap();
        assert!(sample < select);
        assert_eq!(emitted.matches("return ").count(), 2, "one helper return and one pixel-function return");
        assert!(!emit(&[("OMIT_DEPTH_TEST", "1")]).contains("baboon_water_"));
    }

    #[test]
    fn odst_water_shared_return_is_unchanged_and_a_partial_rewrite_is_refused() {
        let file = ShaderFile::Include("shaders\\water_shading_fx".to_owned());
        let odst = source(WATER_FINAL_RETURN);
        assert!(Arc::ptr_eq(&patched(&file, Arc::clone(&odst)).unwrap(), &odst));
        let partial = source(&format!("{WATER_DEPTH_TEST} {{}}\n{WATER_FINAL_RETURN}"));
        assert!(patched(&file, partial).is_err());
        let reversed = source(&format!("{WATER_SCENE_RETURN}\n{WATER_DEPTH_TEST}\n{WATER_FINAL_RETURN}"));
        assert!(patched(&file, reversed).is_err());
    }

    #[test]
    fn the_first_light_uses_literal_indices_without_removing_later_counted_work() {
        use crate::hlsl::emit::{Stage, TranslateOptions, translate};
        use crate::hlsl::naga_check::naga_check;
        use crate::hlsl::parse::parse;
        use crate::hlsl::pre::tokenize;

        let file = embedded("data\\shaders\\material_shaders\\include\\entrypoints\\dynamic_lighting.fxh");
        let text = source(
            "struct Lighting {
                 float4 light_direction_specular_scalar[4];
                 float4 light_intensity_diffuse_scalar[4];
                 int light_component_count;
             };
             float4 main_ps(float4 position : SV_Position) : SV_Target {
                 Lighting lighting_data;
                 lighting_data.light_component_count = 0;
                 lighting_data.light_direction_specular_scalar[lighting_data.light_component_count] = float4(1, 2, 3, 4);
                 lighting_data.light_intensity_diffuse_scalar[lighting_data.light_component_count] = float4(4, 3, 2, 1);
                 float4 result = float4(0, 0, 0, 0);
                 for (int i = 0; i <= lighting_data.light_component_count; ++i) {
                     result += lighting_data.light_direction_specular_scalar[i] + lighting_data.light_intensity_diffuse_scalar[i];
                 }
                 return result;
             }",
        );
        let patched = patched(&file, text).unwrap();
        assert!(!patched.text.contains("[lighting_data.light_component_count]"));
        let program = parse(&tokenize(&patched.text)).unwrap();
        let stage = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap();
        assert!(stage.source.contains("light_direction_specular_scalar[0]"));
        assert!(stage.source.contains("light_intensity_diffuse_scalar[0]"));
        assert!(stage.source.contains("for ("));
        naga_check(&stage.source, Stage::Pixel).unwrap();
    }

    #[test]
    fn the_header_no_kit_has_goes_by_the_name_in_the_include() {
        assert!(whole_file(Gen3Dialect::Reach, "decorators/decorators.h").is_some());
        assert!(whole_file(Gen3Dialect::Reach, "decorators\\decorators.hlsl").is_none());
        assert!(whole_file(Gen3Dialect::Halo3, "decorators\\decorators.h").is_none());
    }
}
