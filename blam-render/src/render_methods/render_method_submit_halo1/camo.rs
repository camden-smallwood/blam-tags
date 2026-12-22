//! Active camouflage: its settings and its pass.

use crate::render_methods::render_method_submit_halo1::base::CAMO_FILE;
use crate::render_methods::render_method_submit_halo1::base::SimplePass;
use crate::render_methods::render_method_submit_halo1::base::WHITE;
use crate::render_methods::render_method_submit_halo1::base::flat;
use crate::render_methods::render_method_submit_halo1::base::plain_blend;
use crate::render_methods::render_method_submit_halo1::base::read_shader_source;
use crate::render_methods::render_method_submit_halo1::base::shader_directory;
use crate::render_methods::render_method_submit_halo1::base::source_error;
use crate::render_methods::render_method_submit_halo1::base::texture;
use blam_sim::render::pass_animation_halo1::CeModelAnimation;
use blam_sim::render::pass_animation_halo1::read_map_animation;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render::render_method_resolve_halo1::ModelShaderScales;
use blam_sim::tag_files::tag_fields as fields;
use crate::render_methods::render_method_submit_halo1::Dx9Compare;
use crate::render_methods::render_method_submit_halo1::Dx9Cull;
use crate::render_methods::render_method_submit_halo1::Dx9Depth;
use crate::render_methods::render_method_submit_halo1::Dx9DrawPass;
use crate::render_methods::render_method_submit_halo1::Dx9DrawTexture;
use crate::render_methods::render_method_submit_halo1::Dx9TextureSource;
use crate::render_methods::render_method_submit_halo1::Dx9VertexStage;
use blam_sim::bitmaps::bitmap_images::Image;
use crate::render_methods::render_method_submit_halo1::PASS_GLSL_VERSION;
use blam_tags::TagStruct;
use blam_tags::bitmap::SamplerKind;
use crate::render_methods::render_method_submit_halo1::TagLoader;
use blam_sim::render::render_active_camo_halo1::CeActiveCamo;
use blam_shade::translate::translate_halo1::translate_fx;
use std::sync::Arc;

/// What `globals` gives every object's active camouflage.
#[derive(Debug, Clone, PartialEq)]
pub struct CeCamoSettings {
    fragment: String,
    effect_register: u32,
    screen_register: u32,
    pub refraction: f32,
    falloff: f32,
    tint: [f32; 3],
    pub distortion: Option<String>,
}

/// `globals\globals`'s rasterizer data ([`CeActiveCamo`]), and the kit's shader for it, or why
/// there is none, for the footer: without it Active Camo draws the plain
/// model.
pub fn read_ce_camo_settings(
    reader: &TagLoader,
) -> Result<CeCamoSettings, String> {
    let directory = shader_directory(reader)
        .ok_or_else(|| "the shader source is read from an editing kit's folder".to_owned())?;
    let camo = CeActiveCamo::read(reader)?;
    let read = |name: &str| read_shader_source(&directory, name);
    let shader = translate_fx(CAMO_FILE, PASS_GLSL_VERSION, &[], read)
        .map_err(|error| source_error(&directory, &error))?;
    let register = |name: &str| {
        shader
            .register(name)
            .ok_or_else(|| format!("the active camo shader has no {name}"))
    };
    let entry = if camo.tint_edge_density {
        "main_T0_P1(i)"
    } else {
        "main_T0_P0(i)"
    };
    Ok(CeCamoSettings {
        fragment: shader.entry(entry),
        effect_register: register("c_effect_intensity")?,
        screen_register: register("c_split_screen_offset_and_scale")?,
        refraction: camo.refraction,
        falloff: camo.falloff,
        tint: camo.tint,
        distortion: camo.distortion,
    })
}

/// `rasterizer_active_camouflage_draw` (tag_test `0x8417B0`) at full
/// intensity for a shader of `group`: a `shader_model` lays its depth, then
/// draws the camo where that depth is its own.
pub fn ce_camo_passes(
    settings: &CeCamoSettings,
    root: TagStruct<'_>,
    group: [u8; 4],
    two_sided: bool,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Vec<Dx9DrawPass> {
    let mut camo = ce_camo_pass(settings, two_sided, bitmap);
    if &group != b"soso" {
        return vec![camo];
    }
    camo.depth = Dx9Depth {
        compare: Some(Dx9Compare::Equal),
        write: false,
    };
    vec![camo_depth_pass(root, two_sided, bitmap), camo]
}

/// The depth a camouflaged `shader_model` lays: no color, and only where
/// the base map's alpha is above 127, whatever `not alpha-tested` says. The
/// map moves by its texture animation on the game's clock, as in the
/// model's own pass.
fn camo_depth_pass(
    root: TagStruct<'_>,
    two_sided: bool,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Dx9DrawPass {
    // The kit's `decal_shader.psh` with nothing blended: it clips below the
    // reference it is handed, 127 / 255 + 0.001.
    let fragment = format!(
        "{PASS_GLSL_VERSION}in vec4 v_tc0;\nuniform sampler2D s0;\nout vec4 out_color;\nvoid main() {{\n    \
         if (texture(s0, v_tc0.xy).a < 127.0 / 255.0 + 0.001) {{ discard; }}\n    out_color = vec4(0.0);\n}}\n"
    );
    let depth = Dx9Depth {
        compare: Some(Dx9Compare::LessOrEqual),
        write: true,
    };
    let mut pass = Dx9DrawPass::new(Dx9VertexStage::CeModel, fragment, depth);
    pass.cull = if two_sided { Dx9Cull::None } else { Dx9Cull::Back };
    pass.channels = [false; 4];
    let base = fields::ref_path(root, "base map").and_then(|path| bitmap(&path, SamplerKind::Texture2D));
    pass.textures = vec![texture(0, SamplerKind::Texture2D, base.or_else(|| Some(flat(WHITE))))];
    let scale = ModelShaderScales::of(root).map;
    pass.texture_rows[0] = [scale[0], 0.0, 0.0, 0.0];
    pass.texture_rows[1] = [0.0, scale[1], 0.0, 0.0];
    pass.own_animation = Some(Arc::new(CeModelAnimation {
        maps: vec![read_map_animation(root, 0, scale, [0.0; 2], 0.0)],
        ..Default::default()
    }));
    pass
}

/// The camo draw itself, over depth it lays itself. A cheap copy of the
/// frame behind stands in for its own primary target, as Halo 2's camo does.
pub fn ce_camo_pass(
    settings: &CeCamoSettings,
    two_sided: bool,
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<Arc<Image>>,
) -> Dx9DrawPass {
    /// `refraction amount` is in pixels of the half-width the game draws at.
    const HALF_WIDTH: f32 = 320.0;
    let distortion = settings
        .distortion
        .as_deref()
        .and_then(|path| bitmap(path, SamplerKind::Cube));
    let frame = Dx9DrawTexture {
        slot: 2,
        kind: SamplerKind::Texture2D,
        source: Dx9TextureSource::FrameCopy,
        mips: None,
        address: None,
    };
    let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
    rows[0] = [settings.refraction / HALF_WIDTH, settings.falloff, 0.0, 0.0];
    let [red, green, blue] = settings.tint;
    rows[1] = [red, green, blue, 0.0];
    SimplePass {
        stage: Dx9VertexStage::CeActiveCamo,
        fragment: settings.fragment.clone(),
        blend: plain_blend(Dx9BlendFactor::One, Dx9BlendFactor::Zero),
        two_sided,
        write_depth: true,
        channels: [true, true, true, false],
        textures: vec![texture(0, SamplerKind::Cube, distortion), frame],
        constants: vec![
            (settings.effect_register, [1.0; 4]),
            (settings.screen_register, [0.0, 1.0, 0.0, 1.0]),
        ],
        rows,
    }
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_states::VertexLayoutId;
    use crate::render_methods::render_method_submit_halo1::materials::{CePassMaterial, OPAQUE};
    use blam_tags::tag_files::tag_files_dx9::ClassicEngine;
    use blam_tags::tag_files::tag_group_editing::set_field_value;
    use blam_tags::{TagFieldData, TagFile};

    #[test]
    fn a_camouflaged_model_draws_where_its_base_map_laid_depth() {
        let settings = CeCamoSettings {
            fragment: String::new(),
            effect_register: 0,
            screen_register: 1,
            refraction: 1.0,
            falloff: 1.0,
            tint: [1.0; 3],
            distortion: None,
        };
        let schema = blam_tags::test_kits::definition("haloce_mcc/shader_model.json");
        let mut tag = TagFile::new_classic(schema, ClassicEngine::HaloCe).unwrap();
        for (name, scale) in [("map u-scale", 2.0), ("map v-scale", 3.0)] {
            set_field_value(&mut tag, name, TagFieldData::Real(scale)).unwrap();
        }
        let passes = |group: &[u8; 4]| ce_camo_passes(&settings, tag.root(), *group, false, &mut |_, _| None);

        let [depth, camo]: [Dx9DrawPass; 2] = passes(b"soso").try_into().unwrap();
        assert_eq!(depth.depth, Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true });
        assert_eq!(depth.channels, [false; 4]);
        assert_eq!((depth.texture_rows[0][0], depth.texture_rows[1][1]), (2.0, 3.0), "the base map's own scale");
        assert_eq!(camo.depth, Dx9Depth { compare: Some(Dx9Compare::Equal), write: false });
        // The depth goes down in the stage before the camo's.
        assert!(depth.blend.is_none() && camo.blend.is_some());
        CePassMaterial::new(depth, OPAQUE, VertexLayoutId(0), false).unwrap();

        // Any other shader's camo lays its own depth.
        let [camo]: [Dx9DrawPass; 1] = passes(b"senv").try_into().unwrap();
        assert_eq!(camo.depth, Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true });
    }
}
