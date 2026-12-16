//! Halo 2's shaders prepared for draw: each resolved pass's externs, masks
//! and the pixel and vertex constants it uploads, and a shader resolved over
//! its template's defaults to the passes and textures the renderer draws.

use crate::host::RenderLoader as _;
use blam_shade::translate::SamplerBinding;
use blam_shade::translate::decorator_vertex_shaders_halo2::decorator_vertex_source;
use blam_shade::translate::translate_halo2::{ConstantBinding, PixelShaderOptions, translate};
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_texels::TextureImage;
use blam_sim::decorators::decorators_halo2::{DecoratorSlot, is_decorator_vertex_shader};
use blam_sim::render::pass_animation_dx9::{Dx9AnimatedRow, Dx9Animation, Dx9RowForm};
use blam_sim::render::render_globals_dx9::{DEFAULT_DIRECT_VECTOR, DEFAULT_INDIRECT_VECTOR, DX9_TEXTURE_ROWS, fill_components};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::material_resolve::binding::{SlotBitmap, cached_bitmap};
use blam_sim::bitmaps::bitmap_images::decode_image;
use blam_sim::render_methods::material_resolve::slots::SLOT_PARAMETERS;
use blam_sim::render_methods::material_resolve::textures::{DetailComposition, DetailFunction};
use blam_sim::render_methods::render_method_definitions_halo2::passes::{
    ACTIVE_CAMO_AMOUNT, ACTIVE_CAMO_BUMP, CAMERA_FEEDS, LIGHT_FALLOFF, LIGHT_GEL, TEXACCUM_TARGET, VECTOR_NORMALIZATION,
    change_color_channel, extern_value, h2_pass_needs_frame_texture, reads_frame_copy, resolve_h2_layer_passes,
};
use blam_sim::render_methods::render_method_definitions_halo2::template::{
    H2TemplateDefaults, cached_h2_template, h2_bitmap_scale, h2_shader_parameters, h2_stored_mips,
};
use blam_sim::render_methods::render_method_definitions_halo2::{
    ChannelMask, ComponentMask, Dx9ParameterValue, Dx9Pass, RegisterBank,
};
use blam_sim::tag_files::tag_fields::has_flag;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::{TagFile, TagStruct};
use blam_tags::bitmap::SamplerKind;
use std::collections::HashMap;
use std::sync::Arc;

use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use crate::render_methods::render_method_submit::ResolvedMaterial;
use crate::render_methods::render_method_submit_dx9::{
    Dx9DrawPass, Dx9DrawTexture, Dx9TextureSource, PASS_GLSL_VERSION, identity_rows,
};

/// Vertex registers holding a lightmap pass's light vectors.
const LIGHT_DIRECT_REGISTER: i32 = 8;

const LIGHT_INDIRECT_REGISTER: i32 = 9;

/// Vertex registers a pass's `Vn` constants tint through: the colour facing
/// the eye, and at a glancing angle.
const TINT_FACING_REGISTER: i32 = 10;

const TINT_GLANCING_REGISTER: i32 = 11;

fn parameter_vector(value: &Dx9ParameterValue, specular_brightness: f32) -> [f32; 4] {
    match value {
        Dx9ParameterValue::Value(value) => [*value; 4],
        Dx9ParameterValue::Color([r, g, b]) => [*r, *g, *b, 1.0],
        Dx9ParameterValue::Extern(name) => extern_value(name, specular_brightness),
        Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Missing => [0.0, 0.0, 0.0, 1.0],
    }
}

/// The components a vertex constant's `component mask` writes. Color and
/// brightness are separate parameters sharing a register, as rgb and alpha.
fn component_mask(components: ComponentMask) -> [bool; 4] {
    match components {
        ComponentMask::Rgb => [true, true, true, false],
        mask => match mask.value_channel() {
            Some(channel) => std::array::from_fn(|at| at == channel),
            None => [true; 4],
        },
    }
}

/// What a pass writes of `channels` that is not `custom`.
fn channel_mask(channels: ChannelMask) -> [bool; 4] {
    match channels {
        ChannelMask::ColorOnly => [true, true, true, false],
        ChannelMask::AlphaOnly => [false, false, false, true],
        ChannelMask::All | ChannelMask::Custom => [true; 4],
    }
}

/// A pass's decoded map and the levels its bitmap stores past it: none for
/// a bitmap built without mips; `None` where they are not known, so both
/// renderers build `materials::generated_mips`' chain.
pub type H2Map = (std::sync::Arc<Image>, Option<std::sync::Arc<[Image]>>);

/// Turn a resolved pass into what the renderer draws. `bitmap` decodes a map
/// by path in the shape its sampler wants; `scale` gives a parameter's tiling.
/// Its maps carry no stored levels: [`prepare_draw_pass_stored`] with them.
pub fn prepare_draw_pass(
    pass: &Dx9Pass,
    psh: &str,
    cases: HashMap<String, i32>,
    specular_brightness: f32,
    mut bitmap: impl FnMut(&str, SamplerKind) -> Option<std::sync::Arc<Image>>,
    scale: impl Fn(&str) -> [f32; 2],
    vertex: Option<(Dx9VertexStage, std::sync::Arc<str>)>,
) -> Result<Dx9DrawPass, String> {
    let bitmap = |path: &str, kind: SamplerKind| -> Option<H2Map> { bitmap(path, kind).map(|image| (image, None)) };
    prepare_draw_pass_stored(pass, psh, cases, specular_brightness, bitmap, scale, vertex)
}

/// [`prepare_draw_pass`] where `bitmap` also hands back each map's stored
/// levels, which its unit carries to both renderers' uploads.
pub fn prepare_draw_pass_stored(
    pass: &Dx9Pass,
    psh: &str,
    cases: HashMap<String, i32>,
    specular_brightness: f32,
    mut bitmap: impl FnMut(&str, SamplerKind) -> Option<H2Map>,
    scale: impl Fn(&str) -> [f32; 2],
    // A stage translated from the vertex shader's own source, in place of
    // the one `pass` names written out.
    vertex: Option<(Dx9VertexStage, std::sync::Arc<str>)>,
) -> Result<Dx9DrawPass, String> {
    let (stage, vertex_source) = match vertex {
        Some((stage, source)) => (stage, Some(source)),
        None => (
            Dx9VertexStage::from_path(&pass.vertex_shader)
                .ok_or_else(|| format!("No vertex stage for {}", pass.vertex_shader))?,
            None,
        ),
    };
    let options = PixelShaderOptions {
        cases,
        alpha_test: pass.alpha_test,
    };
    let translated = translate(psh, PASS_GLSL_VERSION, &options)?;
    let pixel = pixel_constants(pass, &translated.constants, specular_brightness);
    let textures = draw_textures(pass, &translated.samplers, &mut bitmap);
    let vertex = vertex_constants(pass, stage, specular_brightness, &scale);
    Ok(Dx9DrawPass {
        stage,
        vertex_source,
        fragment: translated.glsl.into(),
        blend: pass.blend,
        depth: pass.depth,
        depth_bias: 0.0,
        cull: pass.cull,
        hidden_by_camo: false,
        numeric: None,
        channels: pass
            .custom_channels
            .unwrap_or_else(|| channel_mask(pass.channels)),
        textures,
        constants: pixel.constants,
        texture_rows: vertex.texture_rows,
        tint_facing: vertex.tint_facing,
        tint_glancing: vertex.tint_glancing,
        change_colors: pixel.change_colors,
        light_colors: pixel.light_colors,
        camo_amounts: pixel.camo_amounts,
        light_direct: vertex.light_direct,
        light_indirect: vertex.light_indirect,
        animated_constants: pixel.animated_constants,
        animated_rows: vertex.animated_rows,
        animated_row_values: vertex.animated_row_values,
        animated_tint_facing: vertex.animated_tint_facing,
        animated_tint_glancing: vertex.animated_tint_glancing,
        own_animation: None,
    })
}

/// `pass`'s value for the parameter `name`, if it has one.
fn parameter_of<'a>(pass: &'a Dx9Pass, name: &str) -> Option<&'a Dx9ParameterValue> {
    pass.parameters
        .iter()
        .find(|(parameter, _)| parameter == name)
        .map(|(_, value)| value)
}

/// The animations `pass` runs on the parameter `name`.
fn animations_of(pass: &Dx9Pass, name: &str) -> Vec<Dx9Animation> {
    pass.animations.get(name).cloned().unwrap_or_default()
}

/// The pixel shader's constants, and which of their components animate, take
/// a change color, a light's color or the active camo amount.
struct PixelConstants {
    constants: Vec<(u32, [f32; 4])>,
    animated_constants: Vec<(u32, usize, Vec<Dx9Animation>)>,
    change_colors: Vec<(u32, usize, usize)>,
    light_colors: Vec<(u32, usize)>,
    camo_amounts: Vec<(u32, usize)>,
}

/// The translated pixel shader's constant bindings, filled from `pass`'s
/// parameters component by component.
fn pixel_constants(
    pass: &Dx9Pass,
    bindings: &[ConstantBinding],
    specular_brightness: f32,
) -> PixelConstants {
    let lookup = |name: &str| parameter_of(pass, name);
    let mut constants: Vec<(u32, [f32; 4])> = Vec::new();
    let mut animated_constants = Vec::new();
    let mut change_colors = Vec::new();
    let mut light_colors = Vec::new();
    let mut camo_amounts = Vec::new();
    for binding in bindings {
        // Looked up once a binding, not once a component.
        let found = lookup(&binding.source);
        let extern_name = match found {
            Some(Dx9ParameterValue::Extern(name)) => Some(name.as_str()),
            _ => None,
        };
        let animations = animations_of(pass, &binding.source);
        let animated = animations.iter().any(|animation| !animation.is_transform());
        let value = found.map_or([0.0, 0.0, 0.0, 1.0], |value| {
            parameter_vector(value, specular_brightness)
        });
        let at = constants
            .iter()
            .position(|(register, _)| *register == binding.register);
        let at = at.unwrap_or_else(|| {
            constants.push((binding.register, [0.0; 4]));
            constants.len() - 1
        });
        for component in binding.components.chars() {
            let index = match component {
                'r' | 'x' => 0,
                'g' | 'y' => 1,
                'b' | 'z' => 2,
                _ => 3,
            };
            constants[at].1[index] = value[index];
            if animated {
                animated_constants.push((binding.register, index, animations.clone()));
            }
            if let Some(source) = extern_name
                && let Some(channel) = change_color_channel(source)
                && index < 3
            {
                change_colors.push((binding.register, index, channel));
            }
            if let Some(source) = extern_name
                && matches!(
                    source,
                    "LIGHT diffuse color"
                        | "LIGHT specular color"
                        | "LIGHTMAP object direct color"
                        | "LIGHTMAP object specular color"
                        | "LIGHTMAP object specular color times one half"
                )
                && index < 3
            {
                light_colors.push((binding.register, index));
            }
            if extern_name == Some(ACTIVE_CAMO_AMOUNT) {
                camo_amounts.push((binding.register, index));
            }
        }
    }
    PixelConstants {
        constants,
        animated_constants,
        change_colors,
        light_colors,
        camo_amounts,
    }
}

/// Each sampler's map: a bitmap decoded by `bitmap`, a black feed for the
/// camera externs, the bump map for active camo's, or an extern the renderer
/// binds (normalization, texaccum, falloff, gel, the frame copy).
fn draw_textures(
    pass: &Dx9Pass,
    samplers: &[SamplerBinding],
    bitmap: &mut impl FnMut(&str, SamplerKind) -> Option<H2Map>,
) -> Vec<Dx9DrawTexture> {
    samplers
        .iter()
        .map(|sampler| {
            let value = pass
                .textures
                .get(sampler.slot as usize)
                .map(|texture| &texture.value);
            let image = match value {
                Some(Dx9ParameterValue::Bitmap(path)) => bitmap(path.as_str(), sampler.kind),
                Some(Dx9ParameterValue::Extern(name)) if CAMERA_FEEDS.contains(&name.as_str()) => {
                    let black = Image::Flat(TextureImage {
                        rgba: std::sync::Arc::new(vec![0, 0, 0, 255].into()),
                        width: 1,
                        height: 1,
                        repeat_x: false,
                        repeat_y: false,
                        scale: [1.0, 1.0],
                    });
                    Some((std::sync::Arc::new(black), None))
                }
                Some(Dx9ParameterValue::Extern(name)) if name == ACTIVE_CAMO_BUMP => {
                    match parameter_of(pass, "bump_map") {
                        Some(Dx9ParameterValue::Bitmap(path)) => {
                            bitmap(path.as_str(), sampler.kind)
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let (image, mips) = image.map_or((None, None), |(image, mips)| (Some(image), mips));
            // The externs the renderer binds, each by its own name.
            let source = match value {
                Some(Dx9ParameterValue::Extern(name)) if name == VECTOR_NORMALIZATION => {
                    Dx9TextureSource::Normalization
                }
                Some(Dx9ParameterValue::Extern(name)) if name == TEXACCUM_TARGET => {
                    Dx9TextureSource::Texaccum
                }
                Some(Dx9ParameterValue::Extern(name)) if name == LIGHT_FALLOFF => {
                    Dx9TextureSource::Falloff
                }
                Some(Dx9ParameterValue::Extern(name)) if name == LIGHT_GEL => Dx9TextureSource::Gel,
                Some(Dx9ParameterValue::Extern(name)) if reads_frame_copy(name) => {
                    Dx9TextureSource::FrameCopy
                }
                _ => Dx9TextureSource::Image(image),
            };
            Dx9DrawTexture {
                slot: sampler.slot,
                kind: sampler.kind,
                source,
                mips,
                address: pass.textures.get(sampler.slot as usize).and_then(|texture| texture.address),
            }
        })
        .collect()
}

/// The vertex shader's constants: the texture rows (scales and transforms),
/// the facing and glancing tints, the lightmap's two light vectors, and
/// which of them animate.
struct VertexConstants {
    texture_rows: [[f32; 4]; DX9_TEXTURE_ROWS],
    tint_facing: [f32; 4],
    tint_glancing: [f32; 4],
    animated_tint_facing: Vec<([bool; 4], Vec<Dx9Animation>)>,
    animated_tint_glancing: Vec<([bool; 4], Vec<Dx9Animation>)>,
    animated_rows: Vec<Dx9AnimatedRow>,
    animated_row_values: Vec<(usize, usize, Vec<Dx9Animation>)>,
    light_direct: [f32; 3],
    light_indirect: [f32; 3],
}

/// The texture rows a `stage` starts from before its constants fill them.
fn default_texture_rows(stage: Dx9VertexStage) -> [[f32; 4]; DX9_TEXTURE_ROWS] {
    if stage.uses_scale_rows() {
        std::array::from_fn(|row| {
            if (row == 3 && stage.is_lightmap()) || (row == 2 && stage == Dx9VertexStage::Texaccum)
            {
                [1.0; 4]
            } else {
                [1.0, 1.0, 0.0, 0.0]
            }
        })
    } else {
        identity_rows()
    }
}

/// `pass`'s vertex constants, in order: a lightmap stage's light vectors, the
/// `Vn` tints, then the texture rows, by value or by `scale`'s tiling.
fn vertex_constants(
    pass: &Dx9Pass,
    stage: Dx9VertexStage,
    specular_brightness: f32,
    scale: &impl Fn(&str) -> [f32; 2],
) -> VertexConstants {
    let lookup = |name: &str| parameter_of(pass, name);
    let mut texture_rows = default_texture_rows(stage);
    let (mut tint_facing, mut tint_glancing) = ([1.0; 4], [1.0; 4]);
    let (mut animated_tint_facing, mut animated_tint_glancing) = (Vec::new(), Vec::new());
    let mut animated_rows = Vec::new();
    let mut animated_row_values = Vec::new();
    let [x, y, z, _] = DEFAULT_DIRECT_VECTOR;
    let mut light_direct = [x, y, z];
    let [x, y, z, _] = DEFAULT_INDIRECT_VECTOR;
    let mut light_indirect = [x, y, z];
    for constant in &pass.vertex_constants {
        if stage.is_lightmap()
            && matches!(
                constant.register,
                LIGHT_DIRECT_REGISTER | LIGHT_INDIRECT_REGISTER
            )
        {
            let vector = if constant.register == LIGHT_DIRECT_REGISTER {
                &mut light_direct
            } else {
                &mut light_indirect
            };
            let value = lookup(&constant.parameter).map_or([0.0; 4], |value| {
                parameter_vector(value, specular_brightness)
            });
            match constant.components.value_channel() {
                Some(channel @ 0..3) => vector[channel] = value[channel],
                _ => *vector = [value[0], value[1], value[2]],
            }
            continue;
        }
        if constant.bank == RegisterBank::Vn {
            let value = lookup(&constant.parameter).map_or([1.0; 4], |value| {
                parameter_vector(value, specular_brightness)
            });
            let mask = component_mask(constant.components);
            let (tint, animated) = match constant.register {
                TINT_FACING_REGISTER => (&mut tint_facing, &mut animated_tint_facing),
                TINT_GLANCING_REGISTER => (&mut tint_glancing, &mut animated_tint_glancing),
                _ => continue,
            };
            fill_components(tint, value, mask);
            animated.push((mask, animations_of(pass, &constant.parameter)));
            continue;
        }
        let Some(row) = texture_rows.get_mut(constant.register.max(0) as usize) else {
            continue;
        };
        if stage.takes_row_values()
            && let Some(channel) = constant.components.value_channel()
        {
            let value = lookup(&constant.parameter).map_or(0.0, |value| {
                parameter_vector(value, specular_brightness)[channel]
            });
            row[channel] = value;
            let animations = animations_of(pass, &constant.parameter);
            if animations.iter().any(|animation| !animation.is_transform()) {
                animated_row_values.push((
                    constant.register.max(0) as usize,
                    channel,
                    animations,
                ));
            }
            continue;
        }
        let [x, y] = scale(&constant.parameter);
        let Some(form) = scale_row(row, constant.components, [x, y]) else {
            continue;
        };
        let animations: Vec<_> = animations_of(pass, &constant.parameter)
            .into_iter()
            .filter(Dx9Animation::is_transform)
            .collect();
        if !animations.is_empty() {
            animated_rows.push(Dx9AnimatedRow {
                register: constant.register.max(0) as usize,
                form,
                scale: [x, y, x],
                animations,
            });
        }
    }
    VertexConstants {
        texture_rows,
        tint_facing,
        tint_glancing,
        animated_tint_facing,
        animated_tint_glancing,
        animated_rows,
        animated_row_values,
        light_direct,
        light_indirect,
    }
}

/// A texture row filled from a parameter's tiling, in the form its
/// `components` name; `None` when they name none.
fn scale_row(row: &mut [f32; 4], components: ComponentMask, [x, y]: [f32; 2]) -> Option<Dx9RowForm> {
    let form = match components {
        ComponentMask::Row1 => {
            *row = [x, 0.0, 0.0, 0.0];
            Dx9RowForm::Row1
        }
        ComponentMask::Row2 => {
            *row = [0.0, y, 0.0, 0.0];
            Dx9RowForm::Row2
        }
        ComponentMask::Row3 => {
            *row = [0.0, 0.0, x, 0.0];
            Dx9RowForm::Row3
        }
        ComponentMask::SimpleXform => {
            *row = [x, y, 0.0, 0.0];
            Dx9RowForm::SimpleXform
        }
        ComponentMask::ScaleXy => {
            row[0] = x;
            row[1] = y;
            Dx9RowForm::ScaleXy
        }
        ComponentMask::ScaleZw => {
            row[2] = x;
            row[3] = y;
            Dx9RowForm::ScaleZw
        }
        _ => return None,
    };
    Some(form)
}

/// What a resolve keeps of Halo 2's across a model's materials.
#[derive(Default)]
pub struct H2ResolveCaches {
    /// Shader templates' parameter defaults, by template path. 1,637 shaders
    /// share a few dozen templates; `tex_bump` alone serves 296.
    pub templates: HashMap<String, Option<Arc<H2TemplateDefaults>>>,
    /// The kit's `global shader`, read at most once; see
    /// [`prepare_h2_camo_passes`].
    pub camo_shader: blam_sim::tag_files::lazy::Tried<Arc<TagFile>>,
    /// Decorator vertex stages, translated, by vertex shader and slot.
    pub decorator_stages: HashMap<(String, DecoratorSlot), Result<Arc<str>, String>>,
    /// Pass maps' stored levels ([`h2_stored_mips`]), by path and shape.
    pub stored_mips: HashMap<(String, SamplerKind), Option<Arc<[Image]>>>,
}

/// Halo 2's `shader` names its bitmaps in a `parameters` block, by the same
/// names Halo 3's render methods use (`base_map` 1,161 of the 1,637 shaders
/// halo2_mcc render_models use, `bump_map` 917, `detail_map` 528). What a
/// shader leaves out, its template's `categories[]/parameters[]` defaults:
/// `gray_50_percent` for `base_map`, `default_detail` at scale 16 for
/// `detail_map`, as the game does.
pub fn resolve_h2_shader(
    reader: &TagLoader,
    shader: &TagFile,
    caches: &mut ResolveCaches,
    // A decorator's: which classification of its vertex shader draws it.
    decorator: Option<DecoratorSlot>,
) -> ResolvedMaterial {
    let root = shader.root();
    let template = root
        .read_tag_ref_path("template")
        .filter(|path| !path.is_empty())
        .and_then(|path| cached_h2_template(reader, &path, &mut caches.h2.templates));
    let parameters = h2_shader_parameters(root);

    let mut textures = ResolvedMaterial::from(blam_sim::render_methods::material_resolve::textures::MaterialTextures {
        // Halo 2 combines on the stored values, as every pre-sRGB engine did.
        detail: DetailComposition {
            function: DetailFunction::BiasedMultiply,
            ..Default::default()
        },
        ..Default::default()
    });
    for (slot, name) in SLOT_PARAMETERS {
        let authored = parameters.get(name);
        let defaults = template
            .as_ref()
            .and_then(|template| template.parameters.get(name));
        let path = authored
            .and_then(|parameter| parameter.read_tag_ref_path("bitmap"))
            .filter(|path| !path.is_empty())
            .or_else(|| defaults.map(|defaults| defaults.default_bitmap.clone()))
            .filter(|path| !path.is_empty());
        let Some(path) = path else {
            continue;
        };
        let scale = h2_bitmap_scale(authored, defaults, template.is_some());
        let binding = SlotBitmap {
            path,
            image_index: 0,
            // Halo 2 shaders carry no address mode; its samplers wrap.
            repeat_x: true,
            repeat_y: true,
            scale,
        };
        textures.set(slot, cached_bitmap(reader, &binding, &mut caches.description.bitmaps));
    }
    // Inferred from the templates rather than read from their passes: the
    // `*alpha_test*` templates that declare no `alpha_test_map`
    // (`tex_alpha_test`, `tex_bump_alpha_test_single_pass`, ...) can only be
    // cutting out on the base map's alpha.
    if template
        .as_ref()
        .is_some_and(|template| template.alpha_tested)
    {
        textures.alpha_test_from_base();
    }
    // Without the template, what the shader authors still resolves; what is
    // lost is the defaults, the same as a render method without its definition.
    textures.used_shader_parameters_only = template.is_none();
    // The game skips the specular pass for a shader with no specular type.
    let has_specular = !root
        .field("specular type")
        .is_some_and(|field| field.enum_is("none"));
    for layer in Dx9Layer::ALL {
        if (layer == Dx9Layer::LightSpecular && !has_specular) || layer.tag_name().is_empty() {
            continue;
        }
        let has_texaccum = [Dx9Layer::Texaccum, Dx9Layer::LightAlbedo]
            .iter()
            .any(|layer| !textures.dx9_layers[*layer as usize].is_empty());
        let source = H2ShaderSource {
            shader,
            parameters: &parameters,
            template: template.as_deref(),
        };
        let request = H2LayerRequest {
            layer,
            has_texaccum,
            camo_bump: None,
            decorator,
        };
        let prepared = prepare_h2_passes(reader, source, caches, request);
        textures.dx9_layers[layer as usize] = keep_passes(&mut textures, layer, prepared);
    }
    if !has_flag(root, "flags", "no active camo") {
        const BUMP: &str = "active_camo_bump_map";
        let bump = parameters
            .get(BUMP)
            .and_then(|parameter| parameter.read_tag_ref_path("bitmap"))
            .filter(|path| !path.is_empty())
            .or_else(|| {
                let defaults = template.as_ref()?.parameters.get(BUMP)?;
                Some(defaults.default_bitmap.clone()).filter(|path| !path.is_empty())
            });
        let prepared = prepare_h2_camo_passes(reader, bump, caches);
        textures.dx9_layers[Dx9Layer::ActiveCamo as usize] =
            keep_passes(&mut textures, Dx9Layer::ActiveCamo, prepared);
    }
    // Passes draw it with Game Shaders on, transparent ones too: an emblem's
    // overlay does, and is only off for want of a player. Without them, and
    // with no slots, it is bare.
    if textures.slots.iter().all(Option::is_none) {
        let template = root.read_tag_ref_path("template").unwrap_or_default();
        let leaf = blam_tags::paths::name(&template);
        let reason = format!("its template ({leaf}) uses none of the maps this preview draws");
        if textures.dx9_layers.iter().all(Vec::is_empty) {
            textures.error = Some(reason);
        } else {
            textures.bare_without_passes = Some(format!("{reason} without Game Shaders"));
        }
    }
    textures
}

/// A layer's prepared passes, or none when preparing them failed, with the
/// first failure kept on the material so the panel can say why a layer is
/// missing (a console line is invisible in a Windows release build).
fn keep_passes(
    textures: &mut ResolvedMaterial,
    layer: Dx9Layer,
    prepared: Result<Vec<Dx9DrawPass>, String>,
) -> Vec<Dx9DrawPass> {
    prepared.unwrap_or_else(|error| {
        textures
            .passes_dropped
            .get_or_insert_with(|| format!("its {} passes were left out: {error}", layer.tag_name()));
        Vec::new()
    })
}

/// The passes a shader draws active camo with. The game swaps every shader
/// but those flagged `no active camo` for one global on this layer (see
/// `rasterizer_visible_section_build_rendered_geometry`): `globals.globals`'
/// `global shader`, which reads the bump of the shader it replaced.
fn prepare_h2_camo_passes(
    reader: &TagLoader,
    bump: Option<String>,
    caches: &mut ResolveCaches,
) -> Result<Vec<Dx9DrawPass>, String> {
    let shader = caches
        .h2
        .camo_shader
        .get_or_try(|| {
            let globals = reader.load("globals\\globals", "globals", *b"matg").ok()?;
            let root = globals.root();
            let path = root
                .descend("rasterizer data[0]")?
                .read_tag_ref_path("global shader")?;
            reader.load(&path, "shader", *b"shad").ok()
        })
        .cloned();
    // A kit without the global camo shader draws no camo passes, which is
    // the slots' camo and not a failure of this material's.
    let Some(shader) = shader else {
        return Ok(Vec::new());
    };
    let root = shader.root();
    let template = root
        .read_tag_ref_path("template")
        .filter(|path| !path.is_empty())
        .and_then(|path| cached_h2_template(reader, &path, &mut caches.h2.templates));
    let parameters = h2_shader_parameters(root);
    let source = H2ShaderSource {
        shader: &shader,
        parameters: &parameters,
        template: template.as_deref(),
    };
    let request = H2LayerRequest {
        layer: Dx9Layer::ActiveCamo,
        has_texaccum: false,
        camo_bump: bump,
        decorator: None,
    };
    prepare_h2_passes(reader, source, caches, request)
}

/// The shader a material's passes are prepared from: its tag, its
/// `parameters` by name, and its template's defaults when it has one.
#[derive(Clone, Copy)]
struct H2ShaderSource<'a, 'tag> {
    shader: &'a TagFile,
    parameters: &'a HashMap<String, TagStruct<'tag>>,
    template: Option<&'a H2TemplateDefaults>,
}

/// Which of a shader's layers [`prepare_h2_passes`] prepares, and for what.
struct H2LayerRequest {
    layer: Dx9Layer,
    /// Whether this material's own texaccum or light albedo pass fills the
    /// texaccum target, so a pass that samples it can draw.
    has_texaccum: bool,
    /// Active camo's: the bump map that takes the place of `bump_map`.
    camo_bump: Option<String>,
    /// A decorator's: which classification of its vertex shader draws it.
    decorator: Option<DecoratorSlot>,
}

/// A shader's passes on the request's layer, ready to draw. A pass that cannot be
/// prepared drops them all, and the material keeps its slot drawing rather
/// than losing a layer: the error says why, for the panel. None outside a
/// loose kit, whose `.psh` files this needs, and none where a pass needs a
/// frame texture this preview does not draw: both are what the preview
/// does, not failures.
fn prepare_h2_passes(
    reader: &TagLoader,
    source: H2ShaderSource<'_, '_>,
    caches: &mut ResolveCaches,
    request: H2LayerRequest,
) -> Result<Vec<Dx9DrawPass>, String> {
    let H2ShaderSource {
        shader,
        parameters,
        template,
    } = source;
    let H2LayerRequest {
        layer,
        has_texaccum,
        camo_bump,
        decorator,
    } = request;
    let Some(root) = reader.source().loose_root() else {
        return Ok(Vec::new());
    };
    let load =
        |path: &str, extension: &str, group: &[u8; 4]| reader.load(path, extension, *group).ok();
    // A decorator's lightmap pass (`lightmap\\decorator`) has one
    // implementation, which the decorator renderer draws, where an object's
    // takes the second or third.
    let implementation = match (decorator, layer) {
        (Some(_), Dx9Layer::Lightmap | Dx9Layer::ObjectLightmap) => 0,
        _ => layer.implementation(),
    };
    let mut passes = resolve_h2_layer_passes(shader, load, layer.tag_name(), implementation)?;
    if let Some(path) = camo_bump {
        for pass in &mut passes {
            pass.parameters.retain(|(name, _)| name != "bump_map");
            pass.parameters.push((
                "bump_map".to_owned(),
                Dx9ParameterValue::Bitmap(path.clone()),
            ));
        }
    }
    let mut cases = HashMap::from(["specular", "lightmap"].map(|name| {
        let value = shader
            .root()
            .read_int_any(&format!("{name} type"))
            .unwrap_or(0) as i32;
        (format!("{name}_type"), value)
    }));
    // A default light's definition has specular on; see `rasterizer_get_switch_extern`.
    cases.insert("light_definition_specular_enabled".to_owned(), 1);
    cases.insert(
        "light_diffuse_contrast".to_owned(),
        layer.diffuse_contrast(),
    );
    let directory = root.join("rasterizer").join("pixel_shaders_dx9");
    let specular_brightness = shader
        .root()
        .read_real("lightmap specular brightness")
        .unwrap_or(1.0);
    let mut prepared = Vec::with_capacity(passes.len());
    for pass in &passes {
        // The texaccum target and friends need a frame this preview does not
        // render, so such a material keeps the slots.
        if layer != Dx9Layer::Transparent && h2_pass_needs_frame_texture(pass, has_texaccum) {
            return Ok(Vec::new());
        }
        let file = directory.join(pass.pixel_shader_file());
        let bytes = std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
        let psh = String::from_utf8_lossy(&bytes);
        // A decorator draws through its class's classification of its vertex
        // shader, translated from the tag.
        let vertex = match decorator.filter(|_| is_decorator_vertex_shader(&pass.vertex_shader)) {
            Some(slot) => {
                let key = (pass.vertex_shader.to_ascii_lowercase(), slot);
                let source = caches
                    .h2
                    .decorator_stages
                    .entry(key)
                    .or_insert_with(|| {
                        let path = &pass.vertex_shader;
                        reader
                            .load(path, "vertex_shader", *b"vrtx")
                            .map_err(|error| format!("{path}: {error}"))
                            .and_then(|tag| decorator_vertex_source(&tag, path, slot.classification(), &slot))
                    })
                    .clone();
                Some((Dx9VertexStage::Decorator(slot), source?))
            }
            None => None,
        };
        let drawn = prepare_draw_pass_stored(
            pass,
            &psh,
            cases.clone(),
            specular_brightness,
            |path, kind| cached_h2_map(reader, caches, path, kind),
            |name| {
                h2_bitmap_scale(
                    parameters.get(name),
                    template.and_then(|template| template.parameters.get(name)),
                    template.is_some(),
                )
            },
            vertex,
        );
        prepared.push(drawn.map_err(|error| format!("{}: {error}", pass.path))?);
    }
    Ok(prepared)
}

#[cfg(test)]
mod keep_passes_tests {
    use super::*;

    /// A layer that failed to prepare draws nothing, and the material keeps
    /// the first reason for the panel instead of losing it to the console.
    #[test]
    fn a_layer_that_fails_to_prepare_leaves_its_reason_on_the_material() {
        let mut textures = ResolvedMaterial::default();
        let kept = keep_passes(&mut textures, Dx9Layer::Transparent, Ok(Vec::new()));
        assert!(kept.is_empty());
        assert_eq!(textures.passes_dropped, None, "no passes is not a failure");
        let kept = keep_passes(
            &mut textures,
            Dx9Layer::Transparent,
            Err("pixel_shaders_dx9\\a.psh: not found".to_owned()),
        );
        assert!(kept.is_empty());
        let first = textures.passes_dropped.clone().expect("the reason is kept");
        assert!(first.contains("a.psh: not found"), "{first}");
        assert!(first.contains(Dx9Layer::Transparent.tag_name()), "{first}");
        keep_passes(&mut textures, Dx9Layer::Lightmap, Err("later".to_owned()));
        assert_eq!(textures.passes_dropped, Some(first), "the first reason stands");
    }
}

/// A Halo 2 pass's map: `decode_image`'s decode of the bitmap at `path` in
/// `kind`'s shape (image 0, as the game binds a pass's bitmap), with the
/// levels the bitmap stores past it ([`h2_stored_mips`]); each read once per
/// resolve, however many passes bind it.
pub fn cached_h2_map(
    reader: &TagLoader,
    caches: &mut ResolveCaches,
    path: &str,
    kind: SamplerKind,
) -> Option<H2Map> {
    let key = (path.to_owned(), kind, 0);
    let image = match caches.dx9_images.get(&key) {
        Some(cached) => cached.clone(),
        None => {
            let decoded = decode_image(reader, path, kind, 0).map(Arc::new);
            caches.dx9_images.insert(key, decoded.clone());
            decoded
        }
    }?;
    let mips = caches
        .h2
        .stored_mips
        .entry((path.to_owned(), kind))
        .or_insert_with(|| h2_stored_mips(reader, path, &image))
        .clone();
    Some((image, mips))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render_methods::render_method_definitions_halo2::Dx9VertexConstant;

    #[test]
    fn rows_and_constants_come_from_the_pass() {
        let pass = Dx9Pass {
            vertex_shader: "rasterizer\\vertex_shaders_dx9\\transparent_generic_default".to_owned(),
            channels: ChannelMask::named("color only"),
            parameters: vec![
                (
                    "tint".to_owned(),
                    Dx9ParameterValue::Color([0.25, 0.5, 0.75]),
                ),
                ("glow".to_owned(), Dx9ParameterValue::Value(0.5)),
                (
                    "primary".to_owned(),
                    Dx9ParameterValue::Extern("OBJECT change color primary".to_owned()),
                ),
            ],
            vertex_constants: vec![
                Dx9VertexConstant {
                    parameter: "map".to_owned(),
                    bank: RegisterBank::Cn,
                    register: 2,
                    components: ComponentMask::named("xyw row1 (2D affine xform)"),
                },
                Dx9VertexConstant {
                    parameter: "map".to_owned(),
                    bank: RegisterBank::Cn,
                    register: 3,
                    components: ComponentMask::named("xyw row2 (2D affine xform)"),
                },
                Dx9VertexConstant {
                    parameter: "tint".to_owned(),
                    bank: RegisterBank::Vn,
                    register: 10,
                    components: ComponentMask::named("xyzw"),
                },
            ],
            ..Default::default()
        };
        let psh = "#const C1.rgb= $tint\n#const C1.a= $glow\n#const C2.rgb= $primary\n\
                       float4 c1 : register(C1);\nfloat4 c2 : register(C2);\n\
                       float4 main(\n)\n{\n    return c1 * c2;\n}\n";
        let drawn =
            prepare_draw_pass(&pass, psh, HashMap::new(), 1.0, |_, _| None, |_| [4.0, 8.0], None).unwrap();
        assert_eq!(drawn.stage, Dx9VertexStage::Default);
        assert_eq!(drawn.channels, [true, true, true, false]);
        assert_eq!(
            drawn.constants,
            [(1, [0.25, 0.5, 0.75, 0.5]), (2, [1.0, 1.0, 1.0, 0.0])]
        );
        assert_eq!(drawn.texture_rows[2], [4.0, 0.0, 0.0, 0.0]);
        assert_eq!(drawn.texture_rows[3], [0.0, 8.0, 0.0, 0.0]);
        assert_eq!(drawn.texture_rows[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(drawn.tint_facing, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(drawn.tint_glancing, [1.0; 4]);
        assert_eq!(drawn.change_colors, [(2, 0, 0), (2, 1, 0), (2, 2, 0)]);
    }

    #[test]
    fn tint_color_and_brightness_share_a_register() {
        let pass = Dx9Pass {
            vertex_shader: "rasterizer\\vertex_shaders_dx9\\transparent_generic_default".to_owned(),
            channels: ChannelMask::named("color only"),
            parameters: vec![
                (
                    "color".to_owned(),
                    Dx9ParameterValue::Color([0.5, 0.0, 0.25]),
                ),
                ("bright".to_owned(), Dx9ParameterValue::Value(0.8)),
            ],
            vertex_constants: vec![
                Dx9VertexConstant {
                    parameter: "color".to_owned(),
                    bank: RegisterBank::Vn,
                    register: 10,
                    components: ComponentMask::named("xyz/rgb (color)"),
                },
                Dx9VertexConstant {
                    parameter: "bright".to_owned(),
                    bank: RegisterBank::Vn,
                    register: 10,
                    components: ComponentMask::named("w (value)"),
                },
            ],
            ..Default::default()
        };
        let drawn = prepare_draw_pass(
            &pass,
            "float4 main(\n)\n{\n    return 0;\n}\n",
            HashMap::new(),
            1.0,
            |_, _| None,
            |_| [1.0, 1.0],
            None,
        )
        .unwrap();
        assert_eq!(drawn.tint_facing, [0.5, 0.0, 0.25, 0.8]);
    }
}
