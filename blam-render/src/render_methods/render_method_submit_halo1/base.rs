//! What every Halo CE shader pass builds from: the kit's shader files, the default lights, flags, plain maps and simple passes.

use crate::host::RenderLoader as _;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render::render_blend_dx9::Dx9BlendEquation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use crate::render_methods::render_method_submit_halo1::Dx9Compare;
use crate::render_methods::render_method_submit_halo1::Dx9Cull;
use crate::render_methods::render_method_submit_halo1::Dx9Depth;
use crate::render_methods::render_method_submit_halo1::Dx9DrawPass;
use crate::render_methods::render_method_submit_halo1::Dx9DrawTexture;
use crate::render_methods::render_method_submit_halo1::Dx9TextureSource;
use crate::render_methods::render_method_submit_halo1::Dx9VertexStage;
use blam_sim::bitmaps::bitmap_images::Image;
use crate::render_methods::render_method_submit_halo1::PASS_GLSL_VERSION;
use blam_tags::bitmap::SamplerKind;
use crate::render_methods::render_method_submit_halo1::TagLoader;
use blam_shade::translate::translate_halo1::TranslatedFxShader;
use blam_sim::tag_files::tag_fields::has_flag_in_any;
use blam_shade::translate::translate_halo1::translate_fx;
use blam_tags::TagStruct;
use std::sync::Arc;

pub const COMMON_FILE: &str = "model_common.h";

pub const GENERIC_FILE: &str = "transparent_generic_shader.psh";

pub const CHICAGO_FILE: &str = "chicago_shader.psh";

pub const GLASS_TINT_FILE: &str = "transparent_glass_tint.psh";

pub const GLASS_FLAT_FILE: &str = "transparent_glass_reflection_flat.psh";

pub const GLASS_BUMPED_FILE: &str = "transparent_glass_reflection_bumped.psh";

pub const GLASS_DIFFUSE_FILE: &str = "transparent_glass_diffuse.psh";

pub const METER_FILE: &str = "transparent_meter.psh";

pub const PLASMA_FILE: &str = "transparent_plasma.psh";

pub const CAMO_FILE: &str = "active_camouflage_draw.psh";

pub const WATER_OPACITY_FILE: &str = "transparent_water_opacity.psh";

pub const WATER_REFLECTION_FILE: &str = "transparent_water_reflection.psh";

pub const AMBIENT: [f32; 3] = [0.2, 0.2, 0.2];

pub const FIRST_LIGHT_DIRECTION: [f32; 3] = [-0.577, -0.577, -0.577];

pub const FIRST_LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];

pub const SECOND_LIGHT_DIRECTION: [f32; 3] = [0.0, 0.0, 1.0];

pub const SECOND_LIGHT_COLOR: [f32; 3] = [0.4, 0.4, 0.5];

/// `reflection_tint_color`: alpha, then red, green and blue.
pub const REFLECTION_TINT: [f32; 4] = [0.5, 1.0, 1.0, 1.0];

/// `AlphaTest_Greater7F`: between 0x7F and 0x80.
pub const ALPHA_REFERENCE: f32 = 0.5;

/// What a map defaults to, as `rasterizer_set_texture_for_effect`'s usage has
/// it: the shape of `global_rasterizer_data`'s default bitmaps.
pub fn flat(value: u8) -> Arc<Image> {
    Arc::new(Image::Flat(blam_sim::bitmaps::bitmap_texels::TextureImage {
        rgba: Arc::new(vec![value, value, value, value].into()),
        width: 1,
        height: 1,
        repeat_x: true,
        repeat_y: true,
        scale: [1.0, 1.0],
    }))
}

pub const WHITE: u8 = 255;

pub const GREY: u8 = 128;

pub fn texture(slot: u32, kind: SamplerKind, image: Option<Arc<Image>>) -> Dx9DrawTexture {
    Dx9DrawTexture::image(slot, kind, image)
}

pub fn read_shader_source(
    directory: &std::path::Path,
    name: &str,
) -> Result<String, String> {
    let path = directory.join(name);
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Why the kit's shader source in `directory` gave no shader: the folder is
/// missing, which is said so the user can find it, or `error` translating it.
pub fn source_error(directory: &std::path::Path, error: &str) -> String {
    if directory.is_dir() {
        format!("the kit's shader source in {} could not be translated: {error}", directory.display())
    } else {
        format!(
            "the kit's shader source is not in {}: Game Shaders need the shaders folder in the \
             editing kit's root folder",
            directory.display()
        )
    }
}

/// The kit's pass shaders translated so far, by file and defines: many
/// materials and extra layers translate the same few (chicago's two
/// variants, glass, meter, water and plasma take no defines at all).
pub type CeTranslated =
    std::collections::HashMap<(&'static str, Vec<(String, String)>), Result<Arc<TranslatedFxShader>, String>>;

/// The kit's shader source in `directory`, each file and defines translated
/// once into `translated` for the whole resolve.
pub struct CeShaderSource<'a> {
    pub directory: &'a std::path::Path,
    pub translated: &'a mut CeTranslated,
}

impl CeShaderSource<'_> {
    /// `file` with `defines`, as a pass shader: translated on first ask.
    pub fn translate(
        &mut self,
        file: &'static str,
        defines: &[(&str, &str)],
    ) -> Result<Arc<TranslatedFxShader>, String> {
        let key = (
            file,
            defines
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
        );
        let directory = self.directory;
        self.translated
            .entry(key)
            .or_insert_with(|| {
                let read = |name: &str| read_shader_source(directory, name);
                translate_fx(file, PASS_GLSL_VERSION, defines, read).map(Arc::new)
            })
            .clone()
    }
}

/// Where the editing kit keeps the shader source Game Shaders translate:
/// `shaders\fx` in the kit's root folder, the one the kit names when its
/// tags folder is elsewhere (`monaco\tags`, say).
pub fn shader_directory(reader: &TagLoader) -> Option<std::path::PathBuf> {
    Some(reader.kit_root()?.join("shaders").join("fx"))
}

/// A Halo CE shader's flags by name. Its root holds a `flags` field per
/// section (the shader's own and its kind's) and sometimes `extra flags`,
/// whose options don't repeat, so a name is asked of each.
#[derive(Clone, Copy)]
pub struct ShaderFlags<'a>(TagStruct<'a>);

impl<'a> ShaderFlags<'a> {
    pub fn of(root: TagStruct<'a>) -> Self {
        Self(root)
    }

    /// Whether the option `name` is set in any of the root's flags.
    pub fn has(&self, name: &str) -> bool {
        has_flag_in_any(self.0, "flags", name) || has_flag_in_any(self.0, "extra flags", name)
    }
}

/// A pass of the shaders below: nothing but what differs.
pub struct SimplePass {
    pub stage: Dx9VertexStage,
    pub fragment: String,
    pub blend: Dx9Blend,
    pub two_sided: bool,
    pub write_depth: bool,
    pub channels: [bool; 4],
    pub textures: Vec<Dx9DrawTexture>,
    pub constants: Vec<(u32, [f32; 4])>,
    pub rows: [[f32; 4]; DX9_TEXTURE_ROWS],
}

impl SimplePass {
    pub fn build(self) -> Dx9DrawPass {
        let depth = Dx9Depth {
            compare: Some(Dx9Compare::LessOrEqual),
            write: self.write_depth,
        };
        let mut pass = Dx9DrawPass::new(self.stage, self.fragment, depth);
        pass.blend = Some(self.blend);
        pass.cull = if self.two_sided {
            Dx9Cull::None
        } else {
            Dx9Cull::Back
        };
        pass.channels = self.channels;
        pass.textures = self.textures;
        pass.constants = self.constants;
        pass.texture_rows = self.rows;
        pass.light_direct = FIRST_LIGHT_DIRECTION;
        pass
    }
}

pub fn plain_blend(source: Dx9BlendFactor, destination: Dx9BlendFactor) -> Dx9Blend {
    Dx9Blend {
        equation: Dx9BlendEquation::Add,
        source,
        destination,
        constant: [0; 4],
    }
}

pub fn normalization(slot: u32) -> Dx9DrawTexture {
    Dx9DrawTexture {
        slot,
        kind: SamplerKind::Cube,
        source: Dx9TextureSource::Normalization,
        mips: None,
        address: None,
    }
}

/// A flat normal, as the default vector bitmap has it.
pub fn flat_normal() -> Arc<Image> {
    Arc::new(Image::Flat(blam_sim::bitmaps::bitmap_texels::TextureImage {
        rgba: Arc::new(vec![128, 128, 255, 255].into()),
        width: 1,
        height: 1,
        repeat_x: true,
        repeat_y: true,
        scale: [1.0, 1.0],
    }))
}
