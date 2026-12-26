//! Where a Halo 2 pass puts the values its shader gives it.
//!
//! The vertex side is known from the pass alone: the rows of the maps'
//! transforms, the two tints and the vectors of a lightmap stage
//! ([`fill_vertex`]). Which parameter a pixel register or a texture unit takes
//! stands in the pass's pixel shader (`#const C1.rgb= $tint`), so those are
//! filled once it is translated ([`fill_template`]).

use blam_shade::interface::TextureKind;
use std::sync::Arc;

use blam_shade::shader_library::{Halo2Vertex, PassRequest, ShaderFile, TranslatedPass};
use blam_shade::translate::SamplerBinding;
use blam_shade::translate::translate_halo2::ConstantBinding;
use blam_sim::effects::particles_halo2::h2_scale_row;
use blam_sim::render::parameter_animation::{Dx9AnimatedRow, Dx9Animation};
use blam_sim::render::render_globals_dx9::{DEFAULT_DIRECT_VECTOR, DEFAULT_INDIRECT_VECTOR, DX9_TEXTURE_ROWS, fill_components};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::material_rules::ConstantPrecision;
use blam_sim::render_methods::render_method_definitions_halo2::passes::{
    ACTIVE_CAMO_BUMP, CAMERA_FEEDS, FRAMEBUFFER_TARGET, FRAME_COPY, LIGHT_FALLOFF, LIGHT_GEL, TEXACCUM_TARGET, VECTOR_NORMALIZATION, WATER_REFLECTION, WATER_REFRACTION,
};
use blam_sim::render_methods::render_method_definitions_halo2::{ChannelMask, ComponentMask, Dx9ParameterValue, Dx9Pass, H2Extern, RegisterBank};
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, ExternTexture};
use blam_sim::tag_files::Tags;
use blam_tags::bitmap::{BitmapGroupFlags, BitmapHeader, SamplerKind};

use crate::rasterizer::Filter;
use crate::render::render_stages::CopyWhen;
use crate::render::views::render_player_view_halo2::entries::SCREEN_EFFECT;
use crate::render_methods::dx9_material::{Dx9Place, layer_entry};
use crate::render_methods::render_method_submit::VertexKind;
use crate::render_methods::render_method_submit_dx9::{DX9_TINT_REGISTERS, Dx9DrawPass, Dx9DrawTexture, Dx9Target, Dx9TextureSource, Dx9Tints, identity_rows};

/// Vertex registers holding a lightmap pass's light vectors.
const LIGHT_DIRECT_REGISTER: i32 = 8;
const LIGHT_INDIRECT_REGISTER: i32 = 9;

/// The first of the `Vn` registers the kit's vertex shaders read (`Vn10`,
/// c202): [`Dx9Tints`] holds it and the five after it.
const FIRST_TINT_REGISTER: i32 = 10;

/// `zwriteout`, which no pass sets: `render_scene` writes it once as (1, 0, far
/// less near, 1) (tag_test `0x69EF35`). The shaders read its z alone, for the
/// digits of the depth ([`writes_depth_digits`]), and those take it from the
/// View row (`blam_shade`'s `translate_halo2.rs`).
const Z_WRITE_OUT_REGISTER: u32 = 16;
const Z_WRITE_OUT: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// Whether the passes of `layer` write the depth as digits to a second target.
/// The game takes that variant of its shaders for render layers 1, 3 and 5 and
/// binds the target only beside the picture (tag_test `0x69F09D`, `0x9222C0`),
/// which leaves out layer 1: it draws into the texaccum target.
fn writes_depth_digits(layer: Dx9Layer) -> bool {
    matches!(layer, Dx9Layer::Lightmap | Dx9Layer::ObjectLightmap | Dx9Layer::LightmapPerPixel | Dx9Layer::LightmapPerVertex | Dx9Layer::Prt)
}

/// `bumpenv1` to `bumpenv3`, registers 0 to 2 of the kit's water shaders.
const CARRIED_BUMPS: u8 = 3;
const WATER_PASSES: &str = "\\shader_passes\\water\\";

/// `GLOBAL particle distortion`: the frame behind a ripple, copied anew for
/// each draw (0xA7D3D0).
const PARTICLE_DISTORTION: &str = "GLOBAL particle distortion";
/// The two rows of `rasterizer\gradients`, as images 0 and 1 of the tag.
const GRADIENTS: [&str; 2] = ["GLOBAL gradient separate", "GLOBAL gradient product"];
const GRADIENT_BITMAP: &str = "rasterizer\\gradients";
/// Extern that reads the lightmap's intensity image.
const LIGHTMAP: &str = "LIGHTMAP";

pub(super) fn draw_pass(pass: &Dx9Pass, layer: Dx9Layer, place: Dx9Place) -> Dx9DrawPass {
    let kind = match place {
        Dx9Place::Structure | Dx9Place::Decal | Dx9Place::Effect | Dx9Place::Hud => VertexKind::World,
        Dx9Place::Object | Dx9Place::Sky => VertexKind::Skinned,
    };
    let vertex = vertex_for(pass, place, kind, None);
    let request = PassRequest::Halo2 {
        file: ShaderFile::Kit(format!("tags\\rasterizer\\pixel_shaders_dx9\\{}", pass.pixel_shader_file())),
        vertex,
        cases: [
            ("light_definition_specular_enabled", 1),
            ("light_diffuse_contrast", layer.diffuse_contrast()),
            ("lightmap_type", pass.switches.lightmap_type),
            ("specular_type", pass.switches.specular_type),
        ].map(|(name, value)| (Box::<str>::from(name), value)).into(),
        alpha_test: pass.alpha_test,
        og_xbox_mip_slots: 0,
        depth_target: writes_depth_digits(layer),
    };
    let mut draw = Dx9DrawPass::new(layer_entry(layer), layer, request, pass.depth);
    draw.blend = pass.blend;
    draw.depth_bias = pass.depth_bias;
    draw.cull = pass.cull;
    draw.channels = channel_mask(pass);
    draw.hidden_by_camo = !matches!(layer, Dx9Layer::ActiveCamo | Dx9Layer::ShadowCaster | Dx9Layer::ShadowMask | Dx9Layer::ShadowApply);
    draw.template = Some(Arc::new(pass.clone()));
    draw
}

pub(crate) fn vertex_for(pass: &Dx9Pass, place: Dx9Place, kind: VertexKind, classification: Option<u8>) -> Halo2Vertex {
    const FIELDS: [&str; 12] = [
        "geometry classifications dx11[0]/code", "geometry classifications dx11[1]/code",
        "geometry classifications dx11[2]/code", "geometry classifications dx11[3]/code",
        "geometry classifications dx11[4]/code", "geometry classifications dx11[5]/code",
        "geometry classifications dx11[6]/code", "geometry classifications dx11[7]/code",
        "geometry classifications dx11[8]/code", "geometry classifications dx11[9]/code",
        "geometry classifications dx11[10]/code", "geometry classifications dx11[11]/code",
    ];
    if place == Dx9Place::Hud {
        return Halo2Vertex::Screen;
    }
    let raw = pass.vertex_shader.replace('/', "\\");
    if raw.is_empty() {
        return match kind {
            VertexKind::World => Halo2Vertex::World,
            VertexKind::Rigid => Halo2Vertex::Rigid,
            VertexKind::Skinned | VertexKind::SkinnedBlendshaped => Halo2Vertex::Skinned,
        };
    }
    let default = match kind { VertexKind::World => 0, VertexKind::Rigid => 1, VertexKind::Skinned | VertexKind::SkinnedBlendshaped => 6 };
    let field = classification.and_then(|index| FIELDS.get(usize::from(index)).copied()).unwrap_or(FIELDS[default]);
    let name = if raw.contains('\\') { raw } else { format!("rasterizer\\vertex_shaders_dx9\\{raw}") };
    Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name, field })
}

pub(in crate::render_methods) fn channel_mask(pass: &Dx9Pass) -> [bool; 4] {
    pass.custom_channels.unwrap_or(match pass.channels {
        ChannelMask::ColorOnly => [true, true, true, false],
        ChannelMask::AlphaOnly => [false, false, false, true],
        ChannelMask::All | ChannelMask::Custom => [true; 4],
    })
}

/// A parameter's value for a register. What an extern gives is not known here:
/// it reads as an option nothing answers, (0, 0, 0, 1), until the draw fills it.
fn parameter_vector(value: &Dx9ParameterValue) -> [f32; 4] {
    match value {
        Dx9ParameterValue::Value(value) => [*value; 4],
        Dx9ParameterValue::Color([r, g, b]) => [*r, *g, *b, 1.0],
        Dx9ParameterValue::Extern(_) | Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Missing => [0.0, 0.0, 0.0, 1.0],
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

/// `pass`'s value for the parameter `name`, if it has one.
fn parameter_of<'a>(pass: &'a Dx9Pass, name: &str) -> Option<&'a Dx9ParameterValue> {
    pass.parameters.iter().find(|(parameter, _)| parameter == name).map(|(_, value)| value)
}

/// The animations `pass` runs on the parameter `name`.
fn animations_of(pass: &Dx9Pass, name: &str) -> Vec<Dx9Animation> {
    pass.animations.get(name).cloned().unwrap_or_default()
}

/// What a parameter's extern asks for, if it is one the engine answers.
fn extern_of(value: Option<&Dx9ParameterValue>, tags: &Tags) -> Option<H2Extern> {
    match value? {
        Dx9ParameterValue::Extern(name) => {
            let which = H2Extern::named(name);
            if which.is_none() {
                tags.note(format!("Halo 2 shader extern {name}: no numeric value"));
            }
            which
        }
        Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Missing => None,
    }
}

// ------------------------------------------------------------ the vertex side

/// Whether a stage of the kit lights by the two vectors of a lightmap pass
/// (`lightmap_*`, and the texaccum's `stencil_texture`), by its file name.
fn lights_by_vectors(vertex_shader: &str) -> bool {
    leaf(vertex_shader).starts_with("lightmap_") || fills_texaccum(vertex_shader)
}

fn fills_texaccum(vertex_shader: &str) -> bool {
    leaf(vertex_shader) == "stencil_texture"
}

/// The file name at the end of `path`, without the ending of the variant for a
/// sky.
fn leaf(path: &str) -> String {
    let leaf = path.rsplit('\\').next().unwrap_or(path).to_ascii_lowercase();
    leaf.strip_suffix("_sky").map_or(leaf.clone(), str::to_owned)
}

/// How a vertex stage reads its ten rows: as scales or as transforms, and
/// whether some of their components are lone values.
#[derive(Debug, Clone, Copy)]
struct RowUse {
    scales: bool,
    values: bool,
}

/// The rows a stage starts from before its constants fill them.
fn default_texture_rows(vertex_shader: &str, scales: bool) -> [[f32; 4]; DX9_TEXTURE_ROWS] {
    if !scales {
        return identity_rows();
    }
    let lightmap = lights_by_vectors(vertex_shader);
    let texaccum = fills_texaccum(vertex_shader);
    std::array::from_fn(|row| if (row == 3 && lightmap) || (row == 2 && texaccum) { [1.0; 4] } else { [1.0, 1.0, 0.0, 0.0] })
}

/// `pass`'s vertex constants, in order: a lightmap stage's light vectors, the
/// `Vn10` to `Vn15` registers, then the rows, by value or by the map's tiling.
fn fill_vertex(draw: &mut Dx9DrawPass, pass: &Dx9Pass, uses: RowUse, tags: &Tags) {
    let lightmap = lights_by_vectors(&pass.vertex_shader);
    draw.texture_rows = default_texture_rows(&pass.vertex_shader, uses.scales);
    draw.tints = Dx9Tints::default();
    let [x, y, z, _] = DEFAULT_DIRECT_VECTOR;
    draw.light_direct = [x, y, z];
    let [x, y, z, _] = DEFAULT_INDIRECT_VECTOR;
    draw.light_indirect = [x, y, z];
    for constant in &pass.vertex_constants {
        let value = parameter_of(pass, &constant.parameter);
        let which = extern_of(value, tags);
        if lightmap && matches!(constant.register, LIGHT_DIRECT_REGISTER | LIGHT_INDIRECT_REGISTER) {
            let direct = constant.register == LIGHT_DIRECT_REGISTER;
            let vector = if direct { &mut draw.light_direct } else { &mut draw.light_indirect };
            let mask = match constant.components.value_channel() {
                Some(channel @ 0..3) => std::array::from_fn(|component| component == channel),
                _ => [true, true, true, false],
            };
            let value = value.map_or([0.0; 4], parameter_vector);
            for component in written(mask) {
                vector[component] = value[component];
                if let Some(which) = which {
                    draw.externs.push((Dx9Target::LightVector { direct, component }, which));
                }
            }
            continue;
        }
        if constant.bank == RegisterBank::Vn {
            // Below `Vn10` no stage of the kit reads them.
            let Some(register) = tint_register(constant.register) else { continue };
            let mask = component_mask(constant.components);
            let animations = animations_of(pass, &constant.parameter);
            fill_components(&mut draw.tints.values[register], value.map_or([1.0; 4], parameter_vector), mask);
            if !animations.is_empty() {
                draw.tints.animated[register].push((mask, animations));
            }
            if let Some(which) = which {
                draw.externs.extend(written(mask).map(|component| (Dx9Target::Tint { register, component }, which)));
            }
            continue;
        }
        let at = constant.register.max(0) as usize;
        let Some(row) = draw.texture_rows.get_mut(at) else { continue };
        if uses.values
            && let Some(channel) = constant.components.value_channel()
        {
            row[channel] = value.map_or(0.0, |value| parameter_vector(value)[channel]);
            let animations = animations_of(pass, &constant.parameter);
            if animations.iter().any(|animation| !animation.is_transform()) {
                draw.animated_row_values.push((at, channel, animations));
            }
            if let Some(which) = which {
                draw.externs.push((Dx9Target::Row { row: at, component: channel }, which));
            }
            continue;
        }
        let [x, y] = pass.scale(&constant.parameter);
        let Some(form) = h2_scale_row(row, constant.components, [x, y]) else { continue };
        let animations: Vec<_> = animations_of(pass, &constant.parameter).into_iter().filter(Dx9Animation::is_transform).collect();
        if !animations.is_empty() {
            draw.animated_rows.push(Dx9AnimatedRow { register: at, form, scale: [x, y, x], animations });
        }
    }
}

/// The place in [`Dx9Tints`] of the `Vn` register `register`.
fn tint_register(register: i32) -> Option<usize> {
    let at = usize::try_from(register.checked_sub(FIRST_TINT_REGISTER)?).ok()?;
    (at < DX9_TINT_REGISTERS).then_some(at)
}

/// The components `mask` writes.
fn written(mask: [bool; 4]) -> impl Iterator<Item = usize> {
    (0..4).filter(move |&component| mask[component])
}

// ------------------------------------------------------------- the pixel side

/// MCC applies the viewport bias only in the ordinary bitmap-parameter branch
/// of shader submit (0xA806E0, flag check at 0xA80887). The flag is on the bitmap
/// group, so all frames of an animated image have the same rule.
pub(in crate::render_methods) fn og_xbox_mip_slots(pass: &Dx9Pass, tags: &Tags) -> u8 {
    pass.textures.iter().take(u8::BITS as usize).enumerate().fold(0, |mask, (slot, stage)| {
        let Dx9ParameterValue::Bitmap(path) = &stage.value else { return mask };
        if path.is_empty() {
            return mask;
        }
        let flagged = tags.runtime::<BitmapHeader>((b"bitm", path.as_str()), &())
            .is_ok_and(|bitmap| bitmap.flags.contains(BitmapGroupFlags::OgXboxMipmapSelection));
        mask | (u8::from(flagged) << slot)
    })
}

/// Fills what only the translated pixel shader says: which registers and
/// texture units `draw`'s parameters go to. `Err`: a unit asks for a picture of
/// the frame that nothing here draws, so the pass cannot be. A pass that did
/// not come from a template keeps what it has.
pub(crate) fn fill_template(draw: &mut Dx9DrawPass, shader: &TranslatedPass, tags: &Tags) -> Result<(), String> {
    let Some(pass) = draw.template.clone() else { return Ok(()) };
    if let PassRequest::Halo2 { vertex, .. } = &draw.request {
        let uses = RowUse { scales: vertex.uses_scale_rows(), values: vertex.takes_row_values() };
        fill_vertex(draw, &pass, uses, tags);
    }
    fill_constants(draw, &pass, &shader.registers, tags.rules().materials.pixel_constants, tags);
    for &sampler in &*shader.samplers {
        let texture = draw_texture(draw, &pass, sampler, tags)?;
        draw.textures.push(texture);
    }
    Ok(())
}

/// The pixel shader's registers, component by component. The game keeps a
/// tag's number for them as a byte (`precision`); what an extern gives is not
/// cut.
fn fill_constants(draw: &mut Dx9DrawPass, pass: &Dx9Pass, bindings: &[ConstantBinding], precision: ConstantPrecision, tags: &Tags) {
    let mut constants: Vec<(u32, [f32; 4])> = Vec::new();
    for binding in bindings {
        let found = parameter_of(pass, &binding.source);
        let which = extern_of(found, tags);
        let animations = animations_of(pass, &binding.source);
        let animated = animations.iter().any(|animation| !animation.is_transform());
        let value = match found {
            Some(value @ (Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_))) => precision.pixel_constant(parameter_vector(value), animated),
            Some(Dx9ParameterValue::Extern(_) | Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Missing) | None => [0.0, 0.0, 0.0, 1.0],
        };
        let at = constants.iter().position(|(register, _)| *register == binding.register).unwrap_or_else(|| {
            constants.push((binding.register, [0.0; 4]));
            constants.len() - 1
        });
        for letter in binding.components.chars() {
            let component = match letter {
                'r' | 'x' => 0,
                'g' | 'y' => 1,
                'b' | 'z' => 2,
                _ => 3,
            };
            constants[at].1[component] = value[component];
            if animated {
                draw.animated_constants.push((binding.register, component, animations.clone()));
            }
            if let Some(which) = which {
                draw.externs.push((Dx9Target::Constant { register: binding.register, component }, which));
            }
        }
    }
    if !constants.iter().any(|(register, _)| *register == Z_WRITE_OUT_REGISTER) {
        constants.push((Z_WRITE_OUT_REGISTER, Z_WRITE_OUT));
    }
    draw.carried_bumps = unfilled_water_bumps(pass, bindings);
    constants.retain(|(register, _)| !draw.carried_bumps.iter().any(|(carried, _)| carried == register));
    draw.constants = constants;
}

fn unfilled_water_bumps(pass: &Dx9Pass, bindings: &[ConstantBinding]) -> Vec<(u32, u8)> {
    if !pass.path.to_ascii_lowercase().contains(WATER_PASSES) {
        return Vec::new();
    }
    let given = |register: u32| bindings.iter().any(|binding| {
        binding.register == register && parameter_of(pass, &binding.source).is_some()
    });
    (0..CARRIED_BUMPS).map(|bump| (u32::from(bump), bump)).filter(|&(register, _)| !given(register)).collect()
}

/// The shape a sampler reads.
fn kind_of(kind: SamplerKind) -> TextureKind {
    match kind {
        SamplerKind::Texture2D => TextureKind::D2,
        SamplerKind::Cube => TextureKind::Cube,
        SamplerKind::Volume => TextureKind::D3,
    }
}

/// The picture of the bitmap tag `path`; an empty path has the game's black
/// one.
fn bitmap_use(tags: &Tags, path: &str, kind: TextureKind) -> BitmapUse {
    if path.is_empty() {
        return tags.rules().materials.empty.of(kind, tags);
    }
    match tags.key((b"bitm", path)) {
        Ok(key) if tags.exists(&key) => BitmapUse::Tag(key),
        Ok(key) => BitmapUse::Missing(key),
        Err(_) => tags.rules().materials.empty.of(kind, tags),
    }
}

/// What one texture unit of `pass` is bound to, with the states the pass sets
/// for it (0x83C3C0).
fn draw_texture(draw: &mut Dx9DrawPass, pass: &Dx9Pass, sampler: SamplerBinding, tags: &Tags) -> Result<Dx9DrawTexture, String> {
    let kind = kind_of(sampler.kind);
    let stage = pass.textures.get(sampler.slot as usize);
    let bitmap = |path: &str| Dx9TextureSource::Bitmap { bitmap: bitmap_use(tags, path, kind), image: 0 };
    let source = match stage.map(|stage| (stage, &stage.value)) {
        Some((stage, Dx9ParameterValue::Bitmap(path))) => match pass.image_animations.get(&stage.parameter) {
            Some(index) => Dx9TextureSource::Frames { bitmap: bitmap_use(tags, path, kind), index: index.clone() },
            None => bitmap(path),
        },
        Some((_, Dx9ParameterValue::Extern(name))) => extern_picture(draw, pass, name, &bitmap)?,
        Some((_, Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Missing)) | None => bitmap(""),
    };
    if let Some(state) = stage.and_then(|stage| stage.sampler) {
        let filter = h2_filter(state.filters);
        return Ok(Dx9DrawTexture {
            filter,
            address: Some(state.address),
            anisotropy: if filter == Filter::Anisotropic { 8 } else { 1 },
            halo2_border: state.border_axes.contains(&true).then_some((state.border_axes, state.border_argb)),
            ..Dx9DrawTexture::of(sampler.slot, kind, source)
        });
    }
    let anisotropy = stage.map_or(1, |stage| stage.anisotropy);
    let filter = match &source {
        // The engine's own pictures have one level.
        Dx9TextureSource::Texaccum | Dx9TextureSource::FrameCopy | Dx9TextureSource::WaterRefraction
        | Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::WaterReflection), .. } => Filter::Bilinear,
        Dx9TextureSource::Bitmap { .. }
        | Dx9TextureSource::Frames { .. }
        | Dx9TextureSource::Normalization
        | Dx9TextureSource::Falloff
        | Dx9TextureSource::Gel => {
            if anisotropy > 1 {
                Filter::Anisotropic
            } else {
                Filter::Trilinear
            }
        }
    };
    Ok(Dx9DrawTexture { filter, address: stage.and_then(|stage| stage.address), anisotropy, ..Dx9DrawTexture::of(sampler.slot, kind, source) })
}

/// MCC maps either point or "none" to the nearest DX11 mip/filter bit
/// (0xA8EEB0). An anisotropic min or mip selects its full anisotropic filter.
/// The kit's ordinary stages use the combinations representable by `Filter`.
fn h2_filter([mag, min, mip]: [u8; 3]) -> Filter {
    match (mag > 1, min > 1, mip > 1) {
        _ if min == 3 || mip == 3 => Filter::Anisotropic,
        (false, false, _) => Filter::Point,
        (true, false, _) => Filter::PointMinified,
        (false, true, true) => Filter::TrilinearCrisp,
        (_, true, true) => Filter::Trilinear,
        (_, true, false) => Filter::Bilinear,
    }
}

/// The picture the engine puts in a stage by its extern's name.
fn extern_picture(
    draw: &mut Dx9DrawPass,
    pass: &Dx9Pass,
    name: &str,
    bitmap: &dyn Fn(&str) -> Dx9TextureSource,
) -> Result<Dx9TextureSource, String> {
    if let Some(when) = copy_of_the_frame(name) {
        // A pass that reads two of them copies as often as the more eager asks.
        draw.copies_frame = Some(match draw.copies_frame {
            Some(CopyWhen::EachDraw) => CopyWhen::EachDraw,
            Some(CopyWhen::EachGroup) if when == CopyWhen::Once => CopyWhen::EachGroup,
            Some(CopyWhen::EachGroup | CopyWhen::Once) | None => when,
        });
        return Ok(match when {
            CopyWhen::Once => Dx9TextureSource::WaterRefraction,
            CopyWhen::EachDraw | CopyWhen::EachGroup => Dx9TextureSource::FrameCopy,
        });
    }
    if let Some(image) = GRADIENTS.iter().position(|gradient| *gradient == name) {
        return Ok(match bitmap(GRADIENT_BITMAP) {
            Dx9TextureSource::Bitmap { bitmap, .. } => Dx9TextureSource::Bitmap { bitmap, image: image as u32 },
            other => other,
        });
    }
    if CAMERA_FEEDS.contains(&name) {
        return Ok(Dx9TextureSource::Bitmap { bitmap: BitmapUse::Empty(DefaultImage::OpaqueBlack), image: 0 });
    }
    Ok(match name {
        ACTIVE_CAMO_BUMP => match parameter_of(pass, "bump_map") {
            Some(Dx9ParameterValue::Bitmap(path)) => bitmap(path),
            _ => bitmap(""),
        },
        VECTOR_NORMALIZATION => Dx9TextureSource::Normalization,
        TEXACCUM_TARGET => Dx9TextureSource::Texaccum,
        // Its stage makes the copy (`Halo2ScreenEffects`).
        FRAMEBUFFER_TARGET if draw.entry == SCREEN_EFFECT => Dx9TextureSource::FrameCopy,
        LIGHT_FALLOFF => Dx9TextureSource::Falloff,
        LIGHT_GEL => Dx9TextureSource::Gel,
        LIGHTMAP => Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::LightmapIntensity), image: 0 },
        WATER_REFLECTION => Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::WaterReflection), image: 0 },
        _ => return Err(format!("texture extern {name} has no level source")),
    })
}

/// How often the frame is copied for the extern `name`, if it reads a copy.
fn copy_of_the_frame(name: &str) -> Option<CopyWhen> {
    match name {
        PARTICLE_DISTORTION => Some(CopyWhen::EachDraw),
        FRAME_COPY => Some(CopyWhen::EachGroup),
        WATER_REFRACTION => Some(CopyWhen::Once),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::render_method_submit_dx9::Dx9Cull;

    /// `Vn10` to `Vn15` are the six tint registers; the kit's vertex shaders
    /// read no other `Vn`.
    #[test]
    fn vn10_to_vn15_are_the_tint_registers() {
        let places: Vec<Option<usize>> = (8..=17).map(tint_register).collect();
        assert_eq!(places, [None, None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), None, None]);
        assert_eq!(tint_register(-1), None);
    }

    #[test]
    fn ordinary_stage_filters_match_the_mcc_sampler_bits() {
        assert_eq!(h2_filter([1, 1, 0]), Filter::Point);
        assert_eq!(h2_filter([1, 1, 1]), Filter::Point);
        assert_eq!(h2_filter([2, 2, 0]), Filter::Bilinear);
        assert_eq!(h2_filter([2, 2, 2]), Filter::Trilinear);
        assert_eq!(h2_filter([2, 3, 2]), Filter::Anisotropic);
    }

    #[test]
    fn water_reflection_uses_the_view_target_without_a_scene_copy() {
        let pass = Dx9Pass::default();
        let mut draw = draw_pass(&pass, Dx9Layer::Lightmap, Dx9Place::Structure);
        let no_bitmap = |_: &str| panic!("water uses frame targets");

        let reflection = extern_picture(&mut draw, &pass, WATER_REFLECTION, &no_bitmap).expect("reflection");
        assert!(matches!(reflection, Dx9TextureSource::Bitmap { bitmap: BitmapUse::Extern(ExternTexture::WaterReflection), image: 0 }));
        assert_eq!(draw.copies_frame, None);

        let refraction = extern_picture(&mut draw, &pass, WATER_REFRACTION, &no_bitmap).expect("refraction");
        assert!(matches!(refraction, Dx9TextureSource::WaterRefraction));
        assert_eq!(draw.copies_frame, Some(CopyWhen::Once));

        let distortion = extern_picture(&mut draw, &pass, PARTICLE_DISTORTION, &no_bitmap).expect("distortion");
        assert!(matches!(distortion, Dx9TextureSource::FrameCopy));
        assert_eq!(draw.copies_frame, Some(CopyWhen::EachDraw));
    }

    /// Only a screen effect's own stage copies the picture for it.
    #[test]
    fn the_framebuffer_is_read_by_screen_effects_alone() {
        let pass = Dx9Pass::default();
        let mut draw = draw_pass(&pass, Dx9Layer::Transparent, Dx9Place::Effect);
        let no_bitmap = |_: &str| panic!("the framebuffer is a frame target");
        assert!(extern_picture(&mut draw, &pass, FRAMEBUFFER_TARGET, &no_bitmap).is_err());

        let mut draw = super::super::screen_effect_pass(&pass);
        let picture = extern_picture(&mut draw, &pass, FRAMEBUFFER_TARGET, &no_bitmap).expect("the picture");
        assert!(matches!(picture, Dx9TextureSource::FrameCopy));
        assert_eq!((draw.copies_frame, draw.cull, draw.blend, draw.channels), (None, Dx9Cull::None, None, [true; 4]));
    }

    #[test]
    fn water_only_inherits_bump_registers_not_set_by_the_pass() {
        let pass = Dx9Pass {
            path: r"shaders\shader_passes\water\water_pool".to_owned(),
            parameters: vec![("authored_bump".to_owned(), Dx9ParameterValue::Value(0.0))],
            ..Dx9Pass::default()
        };
        let bindings = [ConstantBinding { register: 1, components: "rgba".to_owned(), source: "authored_bump".to_owned() }];
        assert_eq!(unfilled_water_bumps(&pass, &bindings), [(0, 0), (2, 2)]);
        assert!(unfilled_water_bumps(&Dx9Pass::default(), &bindings).is_empty());
    }
}
