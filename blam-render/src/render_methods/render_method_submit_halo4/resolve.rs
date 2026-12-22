//! A Halo 4 material resolved for draw, with the screen and hologram materials.

use blam_sim::bitmaps::bitmap_images::read_gen3_bitmap;
use crate::render_methods::render_method_submit::{ResolvedMaterial, read_bound_bitmap};
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use blam_sim::bitmaps::bitmap_texels::TextureImage;
use blam_sim::render_methods::material_resolve::slots::TextureSlot;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use super::shader::{
    ENTRY_ALBEDO, ENTRY_DEFAULT, ENTRY_SINGLE_PASS_SINGLE_PROBE, ENTRY_STATIC_PROBE, H4Shader,
    h4_blend, h4_sampler, read_shader,
};
use crate::render_methods::render_method_submit::Gen3Material;
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::render_methods::render_method_types::{Gen3MaterialDialect, Gen3Texture};
use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;
use blam_sim::render_methods::material_submit_halo4::{H4HologramPost, H4ScreenMaterial, H4Submit};
use blam_sim::bitmaps::bitmap_images::Sampler;
use blam_tags::bitmap::SamplerKind;
use blam_shade::hlsl::emit::Stage;
use blam_shade::hlsl::parse::TextureKind;
use blam_sim::tag_files::tag_fields::elements;
use blam_tags::material::{
    BakedMaterial, BakedTexture, Material, MaterialShader, TransparentShadowPolicy,
};
use super::{AS_DECAL_TECHNIQUE, SHADOWED_TRANSPARENT_TECHNIQUES};
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use std::collections::HashMap;
use blam_sim::render_methods::material_halo4::{H4MaterialDescription, bitmap_frames};
use std::sync::Arc;

/// What a resolve keeps of Halo 4's across a model's materials.
#[derive(Default)]
pub struct H4ResolveCaches {
    /// The material shaders by path, read and parsed once.
    pub shaders: HashMap<String, Result<H4Shader, Arc<str>>>,
    /// The explicit shaders' parsed effects by path ([`crate::rasterizer::rasterizer_shader_definitions_halo4::h4_program`]).
    pub programs:
        HashMap<String, Result<Arc<blam_shade::hlsl::parse::Program>, Arc<str>>>,
    /// Bitmaps by path: whether each exists, and is a cube.
    pub bitmap_kinds: HashMap<String, Option<bool>>,
    /// `rasterizer_globals`' two hologram screen materials, read once, or
    /// why they could not be.
    pub hologram_post:
        Option<Result<Arc<H4HologramPost>, Arc<str>>>,
    /// `globals`' `camo distortion texture`, read once.
    pub camo_texture: blam_sim::tag_files::lazy::Tried<String>,
}


/// One of `rasterizer_globals`' explicit shaders that is a `material`, baked
/// as any material is, its one pass (`screen`) over the picture.
fn screen_material(
    reader: &TagLoader,
    path: &str,
    caches: &mut ResolveCaches,
) -> Result<H4ScreenMaterial, String> {
    let tag = reader
        .load(path, "material", *b"mat ")
        .map_err(|error| error.to_string())?;
    let material = Material::from_tag(&tag);
    // Taken out of the cache while it is borrowed alongside the caches, and
    // put back either way, a failure too, so the next material that names
    // it neither reads nor parses it again.
    let shader = match caches.h4.shaders.remove(&material.shader) {
        Some(known) => known,
        None => read_shader(reader, &material.shader).map_err(Arc::<str>::from),
    };
    let shader = match shader {
        Ok(shader) => shader,
        Err(error) => {
            caches
                .h4
                .shaders
                .insert(material.shader.clone(), Err(Arc::clone(&error)));
            return Err(error.to_string());
        }
    };
    // Its textures by the wgpu reflection (GL removal P4).
    let reflected = shader.program.kept("screen pixel|wgpu reflection", |program| {
        blam_shade::shader_compiler::material_shader_halo4::reflect_pass(program, "", "screen", Stage::Pixel)
    });
    let baked = bake_material(reader, &material, &shader.shader, caches);
    caches
        .h4
        .shaders
        .insert(material.shader.clone(), Ok(shader));
    let reflected = reflected?;
    let pass = Arc::new(Gen3Pass {
        fullscreen: true,
        vertex: String::new(),
        pixel: String::new(),
        uniforms: reflected.uniforms,
        textures: reflected.textures,
    });
    let mut textures: Vec<Gen3Texture> = Vec::new();
    for texture in &baked.textures {
        if let Some((texture, _)) =
            baked_texture(reader, texture, &pass.textures, &textures, Frames::None)
        {
            textures.push(texture);
        }
    }
    // `set_explicit_shaders` (X360 0x82AA4FC8) submits for every phase.
    let submit = H4Submit::new(baked, 0, 0, None);
    let mut values = submit.baked_values();
    blam_sim::render_methods::render_method_types::insert_lod_biases(&mut values, &textures);
    Ok(H4ScreenMaterial {
        values,
        submit,
        textures,
    })
}

/// `rasterizer_globals`' explicit shaders 22 ("postprocess hologram") and 24
/// ("hologram composite"), whose pixel shaders are `material`s, read once.
fn hologram_post(
    reader: &TagLoader,
    caches: &mut ResolveCaches,
) -> Result<Arc<H4HologramPost>, Arc<str>> {
    const POSTPROCESS_HOLOGRAM: usize = 22;
    const HOLOGRAM_COMPOSITE: usize = 24;
    if let Some(known) = &caches.h4.hologram_post {
        return known.clone();
    }
    let post = (|| {
        let globals = reader
            .load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg")
            .map_err(|error| format!("rasterizer_globals: {error}"))?;
        let explicit = elements(globals.root(), "explicit shaders");
        let path = |index: usize| {
            explicit
                .get(index)
                .and_then(|shader| shader.read_tag_ref_path("explicit pixel shader"))
                .filter(|path| !path.is_empty())
                .ok_or_else(|| format!("rasterizer_globals names no explicit shader {index}"))
        };
        let (combine, composite) = (path(POSTPROCESS_HOLOGRAM)?, path(HOLOGRAM_COMPOSITE)?);
        Ok::<_, String>(Arc::new(H4HologramPost {
            combine: screen_material(reader, &combine, caches)
                .map_err(|error| format!("{combine}: {error}"))?,
            composite: screen_material(reader, &composite, caches)
                .map_err(|error| format!("{composite}: {error}"))?,
        }))
    })()
    .map_err(Arc::<str>::from);
    caches.h4.hologram_post = Some(post.clone());
    post
}

/// The pass's sampler for a parameter. Parameter names are string ids, which
/// hold lowercase; the source spells the sampler as it likes
/// (`control_map_SpGlRf`) and GLSL names are exact, so the pass's spelling
/// is the one to bind.
pub(crate) fn texture_uniform<'a>(
    wanted: &'a [(String, TextureKind)],
    parameter: &str,
) -> Option<(&'a str, &'a TextureKind)> {
    let lowercase = format!("{parameter}Texture");
    wanted
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(&lowercase))
        .map(|(name, kind)| (name.as_str(), kind))
}

/// What a baked texture's sampler holds besides its first image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Frames {
    /// The first image alone.
    None,
    /// Every image as a texture array's layers, where the pass samples an
    /// array (an effect material's).
    Array,
    /// Every image, where the texture's frame-index function picks one per
    /// draw.
    Indexed,
}

/// `texture` read for the pass sampler it names in `wanted`, with its
/// sampler and the images `frames` asks for, and the bitmap's image count
/// where those were read (0 otherwise). None where no sampler wants it, a
/// texture in `known` already took that sampler, or its bitmap does not
/// read.
pub(crate) fn baked_texture(
    reader: &blam_sim::tag_files::tag_loader::TagLoader,
    texture: &BakedTexture,
    wanted: &[(String, TextureKind)],
    known: &[Gen3Texture],
    frames: Frames,
) -> Option<(Gen3Texture, usize)> {
    let (uniform, kind) = texture_uniform(wanted, &texture.parameter)?;
    if known.iter().any(|known| known.uniform == uniform) {
        return None;
    }
    let (read_as, (image, texels, mips)) =
        read_bound_bitmap(reader, &texture.bitmap, 0, *kind)?;
    let image_count = || {
        let tag = reader.load(&texture.bitmap, "bitmap", *b"bitm").ok();
        tag.as_ref()
            .map_or(0, |tag| elements(tag.root(), "bitmaps*").len())
    };
    let (frames, count) = match frames {
        // A texture array holds the bitmap's images as its layers.
        Frames::Array if *kind == TextureKind::FlatArray => {
            let count = image_count().max(1);
            let layers =
                bitmap_frames(reader, &texture.bitmap, count, SamplerKind::Texture2D, &image);
            (layers, count)
        }
        Frames::Indexed if texture.frame_index_function.is_some() => {
            let count = image_count();
            let images = bitmap_frames(reader, &texture.bitmap, count, read_as, &image);
            (images, count)
        }
        _ => (Vec::new(), 0),
    };
    Some((
        Gen3Texture {
            uniform: uniform.to_owned(),
            image,
            texels,
            mips,
            sampler: Some(h4_sampler(texture)),
            frames,
            // `MipLODBias = 2 − 0.25 × mode` (`h4_sampler`'s notes).
            lod_bias: blam_sim::bitmaps::bitmap_images::LodBias { mode: texture.mip_bias_mode & 0xF, by_height: false },
        },
        count,
    ))
}

/// `material` baked over its `shader` (the engine's
/// [`blam_sim::render_methods::material_halo4::bake_material`]), each
/// bitmap's kind looked up once in the resolve's caches.
pub(crate) fn bake_material(
    reader: &blam_sim::tag_files::tag_loader::TagLoader,
    material: &Material,
    shader: &MaterialShader,
    caches: &mut ResolveCaches,
) -> BakedMaterial {
    blam_sim::render_methods::material_halo4::bake_material(reader, material, shader, &mut caches.h4.bitmap_kinds)
}

/// The baked material's `color_map`, which the plain shaded preview shows.
fn color_map(reader: &TagLoader, baked: &BakedMaterial, caches: &mut ResolveCaches) -> Option<TextureImage> {
    blam_sim::render_methods::material_halo4::color_map(reader, baked, &mut caches.description.bitmaps)
}

pub fn resolve_h4_material(
    reader: &TagLoader,
    tag: &TagFile,
    caches: &mut ResolveCaches,
) -> ResolvedMaterial {
    let material = Material::from_tag(tag);
    resolve_h4_read_material(reader, tag, &material, caches)
}

/// [`resolve_h4_material`] for a material the caller has read already.
pub(crate) fn resolve_h4_read_material(
    reader: &TagLoader,
    tag: &TagFile,
    material: &Material,
    caches: &mut ResolveCaches,
) -> ResolvedMaterial {
    resolve_material(reader, tag, material, caches, MaterialRoute::Ordinary)
}

/// Used only by level policy queues when the ordinary material resolve
/// failed. The queue uses the baked material, even if neither the ordinary
/// preview entries nor the selected policy entry can draw.
pub(crate) fn resolve_h4_shadow_policy_material(
    reader: &TagLoader,
    tag: &TagFile,
    material: &Material,
    caches: &mut ResolveCaches,
    include_opaque_no_fog: bool,
) -> ResolvedMaterial {
    if material.transparent_shadow_policy == TransparentShadowPolicy::None || !reader.game_shaders() {
        return ResolvedMaterial::default();
    }
    resolve_material(reader, tag, material, caches, MaterialRoute::ShadowPolicy { include_opaque_no_fog })
}

/// Reflect only the policy entries. Entries 24 and 31–33 share render
/// phase 4; the vertex layout and the actual entry are picked at the draw.
fn shadow_policy_pass(shader: &mut H4Shader, policy: TransparentShadowPolicy) -> (Arc<Gen3Pass>, usize) {
    let (techniques, entry): (&[&'static str], _) = match policy {
        TransparentShadowPolicy::RenderAsDecal => (&[AS_DECAL_TECHNIQUE], 24),
        TransparentShadowPolicy::RenderWithMaterial => (&SHADOWED_TRANSPARENT_TECHNIQUES, 33),
        TransparentShadowPolicy::None => unreachable!("only a queued policy needs this pass"),
    };
    let textures = techniques.iter().filter_map(|&technique| shader.pass(technique)).flat_map(|pass| pass.textures.clone()).collect();
    (Arc::new(Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms: Vec::new(), textures }), entry)
}

/// Which of the material's passes the resolve looks for.
#[derive(Clone, Copy)]
enum MaterialRoute {
    /// Those its cluster, instance and object parts draw with.
    Ordinary,
    /// The shadowed transparents' ([`resolve_h4_shadow_policy_material`]).
    ShadowPolicy { include_opaque_no_fog: bool },
}

fn resolve_material(
    reader: &TagLoader,
    tag: &TagFile,
    material: &Material,
    caches: &mut ResolveCaches,
    route: MaterialRoute,
) -> ResolvedMaterial {
    if material.shader.is_empty() {
        return ResolvedMaterial::failed("the material names no material shader");
    }
    // Without Game Shaders only the colour map draws: no effect to parse and
    // no pass to translate (see `TagLoader::game_shaders`).
    if !reader.game_shaders() {
        let shader = match reader.load(&material.shader, "material_shader", *b"mats") {
            Ok(tag) => MaterialShader::from_tag(&tag),
            Err(error) => {
                return ResolvedMaterial::failed(format!(
                    "Halo 4 material shader not read: {error}"
                ));
            }
        };
        let baked = bake_material(reader, material, &shader, caches);
        let mut textures = ResolvedMaterial::default();
        textures.set(TextureSlot::Base, color_map(reader, &baked, caches));
        return textures;
    }
    let shader = match caches.h4.shaders.remove(&material.shader) {
        Some(known) => known,
        None => read_shader(reader, &material.shader).map_err(Arc::<str>::from),
    };
    let mut shader = match shader {
        Ok(shader) => shader,
        Err(error) => {
            caches
                .h4
                .shaders
                .insert(material.shader.clone(), Err(Arc::clone(&error)));
            return ResolvedMaterial::failed(format!("Halo 4 material shader not read: {error}"));
        }
    };
    let description = H4MaterialDescription::describe(reader, tag.root(), material, &shader.shader, &mut caches.h4.bitmap_kinds);
    let H4MaterialDescription { decal, hologram, blended_hologram, blend, .. } = description;
    let opaque = blend == AlphaBlendMode::Opaque;
    // ZAN-FOG: an opaque material that disables the atmosphere fog is drawn
    // among the transparents, once, through its single-pass entry
    // (`H4Submit::draws_opaque_among_transparents`), never in the albedo and
    // lighting passes.
    let no_fog = description.baked.flags & blam_tags::material::postprocess_flags::DISABLE_ATMOSPHERE_FOG != 0;
    let single_pass = |shader: &mut H4Shader| {
        shader
            .pass("single_pass_single_probe")
            .map(|pass| (pass, ENTRY_SINGLE_PASS_SINGLE_PROBE))
    };
    let shadow_policy = matches!(route, MaterialRoute::ShadowPolicy { .. });
    // Its `albedo` entry already lights the surface and writes packed RGBk,
    // and no other pass takes the part (`Gen3Material::draws_albedo_only`).
    let packed_albedo = !shadow_policy
        && opaque && !no_fog && !decal && !hologram && !blended_hologram
        && description.baked.flags & blam_tags::material::postprocess_flags::FORCE_SINGLE_PASS != 0;
    let (albedo, lit) = if let MaterialRoute::ShadowPolicy { include_opaque_no_fog } = route {
        let opaque_no_fog = no_fog && matches!(description.baked.alpha_blend_mode, AlphaBlendMode::Opaque | AlphaBlendMode::OpaqueAlphaBlend);
        let queued = !opaque || (include_opaque_no_fog && opaque_no_fog);
        (None, queued.then(|| shadow_policy_pass(&mut shader, material.transparent_shadow_policy)))
    } else if packed_albedo {
        (None, shader.pass("albedo").map(|pass| (pass, ENTRY_ALBEDO)))
    } else if hologram || blended_hologram {
        (None, single_pass(&mut shader))
    } else if decal {
        (
            None,
            shader.pass("_default").map(|pass| (pass, ENTRY_DEFAULT)),
        )
    } else if opaque
        && !no_fog
        && let (Some(albedo), Some(lit)) = (shader.pass("albedo"), shader.pass("static_probe"))
    {
        (Some(albedo), Some((lit, ENTRY_STATIC_PROBE)))
    } else if opaque {
        // `opaque_alpha_blend` counts as transparent too (`GetIsTransparent`,
        // X360 0x82A9EAB0), and its blend state is off: a shader with no
        // deferred techniques (Cortana's hair compiles only `single_pass_*`)
        // shows through that pass, drawn as opaque.
        (None, single_pass(&mut shader))
    } else {
        (
            None,
            single_pass(&mut shader)
                .or_else(|| shader.pass("albedo").map(|pass| (pass, ENTRY_ALBEDO))),
        )
    };
    // `opaque_alpha_blend`'s fringe, over an albedo pass.
    let fringe = (description.draws_fringe() && albedo.is_some())
        .then(|| shader.pass("single_pass_single_probe"))
        .flatten();
    let mut textures = ResolvedMaterial::default();
    let result = match lit {
        Some((lit, lit_entry)) => {
            let clip = description.hologram_clip();
            // A hologram whose screen materials do not read draws in the
            // ordinary scene, opaque; the panel says why.
            let post = match clip.map(|_| hologram_post(reader, caches)) {
                Some(Ok(post)) => Some(post),
                Some(Err(error)) => {
                    textures.error =
                        Some(format!("hologram screen materials not read: {error}"));
                    None
                }
                None => None,
            };
            let submit =
                H4Submit::new(description.baked.clone(), ENTRY_ALBEDO, lit_entry, clip).with_post(post).with_sort_offset(material.sort_offset);
            let values = submit.baked_values();
            let mut h3 = Gen3Material {
                dialect: Gen3MaterialDialect::Halo4(Arc::new(submit)),
                albedo: albedo.filter(|_| opaque),
                lit: Arc::clone(&lit),
                fringe,
                screen_maps: Vec::new(),
                decal,
                decal_modulates_specular: false,
                after_lighting: description.after_lighting,
                sort_layer: description.baked.sort_layer,
                prt: [None, None, None],
                camo: (!shadow_policy && !packed_albedo).then(|| shader.pass("active_camo")).flatten(),
                shadow_generate: (!shadow_policy && !packed_albedo).then(|| shader.pass("shadow_generate").filter(|_| opaque)).flatten(),
                dynamic_light: None,
                blend,
                values,
                textures: Vec::new(),
                change_colors: Vec::new(),
                animations: Vec::new(),
                shield: None,
                decorator: false,
            };
            let mut submit_frames = Vec::new();
            let passes = [h3.albedo.as_ref(), Some(&lit), h3.fringe.as_ref()];
            let wanted: Vec<(String, TextureKind)> = passes
                .into_iter()
                .flatten()
                .flat_map(|pass| pass.textures.iter().cloned())
                .collect();
            for texture in &description.baked.textures {
                let Some((read, count)) =
                    baked_texture(reader, texture, &wanted, &h3.textures, Frames::Indexed)
                else {
                    continue;
                };
                // A frame-index function picks among the bitmap's images per draw.
                if let Some(function) = texture.frame_index_function
                    && count > 1
                {
                    submit_frames.push((read.uniform.clone(), function, count));
                }
                h3.textures.push(read);
            }
            // The textures' sampler LOD bias, for every pass's writer.
            blam_sim::render_methods::render_method_types::insert_lod_biases(&mut h3.values, &h3.textures);
            // `c_render_active_camo` binds `globals`' distortion texture at s13.
            let camo_texture = caches
                .h4
                .camo_texture
                .get_or_try(|| {
                    blam_sim::render::render_active_camo_halo4::H4Camo::read(reader)
                        .and_then(|camo| camo.texture)
                })
                .cloned();
            let camo_uniform = h3.camo.as_ref().and_then(|pass| {
                pass.textures
                    .iter()
                    .find(|(name, _)| name == "distortionTexture_texture")
                    .map(|(name, _)| name.clone())
            });
            if let (Some(path), Some(uniform)) = (camo_texture, camo_uniform)
                && let Some((image, texels, mips)) =
                    read_gen3_bitmap(reader, &path, 0, SamplerKind::Texture2D)
            {
                // Address 0 (wrap), filter 2 (bilinear).
                let sampler = Sampler {
                    address: [BitmapAddressMode::Wrap; 2],
                    filter: BitmapFilterMode::Bilinear,
                    mips: [None; 2],
                };
                h3.textures.push(Gen3Texture::sampled(uniform, image, texels, mips, Some(sampler)));
            }
            // Still this material's alone, so the submit takes them in place.
            if let Some(submit) = h3.h4_mut() {
                for (uniform, function, count) in submit_frames {
                    submit.add_frames(uniform, function, count);
                }
            }
            Ok(h3)
        }
        None => Err("no object pass compiled".to_owned()),
    };
    // The plain shaded preview still shows the colour map.
    if !shadow_policy {
        textures.set(TextureSlot::Base, color_map(reader, &description.baked, caches));
    }
    match result {
        Ok(h3) => textures.gen3 = Some(Arc::new(h3)),
        Err(error) => textures.error = Some(format!("Halo 4 material not drawn: {error}")),
    }
    caches.h4.shaders.insert(material.shader.clone(), Ok(shader));
    textures
}

/// A water material for the wgpu water draw (`next::games::halo4::water`).
/// Water's techniques go unnamed, one pass `water` each, whose vertex stage
/// reads its triangles from a structured buffer, so [`resolve_h4_material`]
/// finds no pass to draw and leaves water out. This bakes it as that resolve
/// does: values, the textures the samplers in `wanted` name, and per-draw
/// functions on entry 2's phases (`render_water`'s refractive entry, M
/// `0x1408A0010`). `lit` names `wanted` alone and has no sources: nothing
/// draws it.
pub fn resolve_h4_water_material(
    reader: &TagLoader,
    tag: &TagFile,
    caches: &mut ResolveCaches,
    wanted: Vec<(String, TextureKind)>,
) -> Result<Gen3Material, String> {
    const ENTRY_WATER: usize = 2;
    let material = Material::from_tag(tag);
    if material.shader.is_empty() {
        return Err("the material names no material shader".to_owned());
    }
    let shader = match caches.h4.shaders.remove(&material.shader) {
        Some(known) => known,
        None => read_shader(reader, &material.shader).map_err(Arc::<str>::from),
    };
    let baked = match &shader {
        Ok(shader) => Ok(bake_material(reader, &material, &shader.shader, caches)),
        Err(error) => Err(format!("Halo 4 material shader not read: {error}")),
    };
    caches.h4.shaders.insert(material.shader.clone(), shader);
    let baked = baked?;
    let mut submit = H4Submit::new(baked.clone(), ENTRY_WATER, ENTRY_WATER, None);
    let values = submit.baked_values();
    let mut textures: Vec<Gen3Texture> = Vec::new();
    for texture in &baked.textures {
        let Some((read, count)) = baked_texture(reader, texture, &wanted, &textures, Frames::Indexed) else {
            continue;
        };
        if let Some(function) = texture.frame_index_function
            && count > 1
        {
            submit.add_frames(read.uniform.clone(), function, count);
        }
        textures.push(read);
    }
    let mut values = values;
    blam_sim::render_methods::render_method_types::insert_lod_biases(&mut values, &textures);
    let lit = Arc::new(Gen3Pass { fullscreen: false, vertex: String::new(), pixel: String::new(), uniforms: Vec::new(), textures: wanted });
    Ok(Gen3Material {
        dialect: Gen3MaterialDialect::Halo4(Arc::new(submit)),
        albedo: None,
        lit,
        fringe: None,
        screen_maps: Vec::new(),
        decal: false,
        decal_modulates_specular: false,
        after_lighting: false,
        sort_layer: baked.sort_layer,
        prt: [None, None, None],
        camo: None,
        shadow_generate: None,
        dynamic_light: None,
        blend: h4_blend(baked.alpha_blend_mode),
        values,
        textures,
        change_colors: Vec::new(),
        animations: Vec::new(),
        shield: None,
        decorator: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_shader_definitions_halo4::{H4Shaders, H4Vertex};
    use crate::render::views::render_player_view_halo4::{STATIC_LIGHTING, TRANSPARENT, build_shadow_policy_material, shadow_policy_entry};
    use crate::render_methods::render_method_submit::{MaterialPasses, VertexKind};
    use crate::render_methods::render_method_submit_halo4::{ALBEDO, H4Material, SPOTLIGHT, h4_entries};
    use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
    use blam_tags::game::GameId;

    #[test]
    fn rescue_vertex_lit_foliage_feeds_the_packed_albedo_composite() {
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(GameId::Halo4) else {
            eprintln!("no Halo 4 kit, skipped");
            return;
        };
        let host = crate::host::test_host();
        let reader = crate::host::loader_for(&host, &source, true);
        let mut caches = crate::host::resolve_caches(&source);
        let mut shaders = H4Shaders::new(&host, &source);
        // jungle_tree_whispfern_b_move_000 uses this material and is a
        // prefab reference in Rescue's 00_peak_a and 01_trail_b/c BSPs.
        let path = r"environments\shared\materials\jungle\jungle_plant_whispfern_wind";
        let tag = reader.load(path, "material", *b"mat ").expect("Rescue's foliage");
        let authored = Material::from_tag(&tag);
        assert!(authored.shader.ends_with("srf_foliage_vertex"));
        assert!(!shaders.has_technique(&authored.shader, "static_per_vertex"));
        assert!(!shaders.has_technique(&authored.shader, "single_pass_per_vertex"));
        let gen3 = resolve_h4_read_material(&reader, &tag, &authored, &mut caches).gen3.expect("albedo-only foliage resolves");
        assert!(gen3.draws_albedo_only(), "the material bake requests packed albedo");
        assert!(gen3.textures.iter().any(|map| map.uniform == "color_mapTexture"));
        assert!(gen3.shadow_generate.is_none(), "the shadow pass refuses it");
        // A cluster's or an object's part draws the same pass, uncomposited.
        for (vertex, kind) in [(H4Vertex::World, VertexKind::World), (H4Vertex::Skinned, VertexKind::Skinned)] {
            let material = H4Material::packed_albedo(&mut shaders, &authored.shader, gen3.clone(), vertex).expect("the packed albedo pass translates");
            assert!(material.pass(ALBEDO, kind).is_some_and(|pass| pass.state.depth_write));
            assert_eq!(material.stencil_reference(ALBEDO), None, "{vertex:?}: the albedo stage's own");
        }
        assert_eq!(h4_entries(&gen3, &mut |_| true), Ok(vec![(ALBEDO, "albedo")]), "the object view's entries");
        let material = H4Material::packed_albedo(&mut shaders, &authored.shader, gen3, H4Vertex::Rigid)
            .expect("the packed albedo pass translates on instances");
        let pass = material.pass(ALBEDO, VertexKind::Rigid).expect("packed albedo pass");
        assert!(pass.state.depth_write);
        let stencil = pass.state.stencil.state();
        assert_eq!(stencil.write_mask, 0xF0);
        assert_eq!(material.stencil_reference(ALBEDO), Some(0xAF));
        assert!(pass.interface.unwrap().textures.iter().any(|map| map.name.starts_with("vs_bsp_lightprobe_data")));
        assert!(material.pass(STATIC_LIGHTING, VertexKind::Rigid).is_none());
        assert!(material.pass(SPOTLIGHT, VertexKind::Rigid).is_none());

        let tag = reader.load(r"levels\multi\z11_valhalla\materials\tree_valhalla_leaves", "material", *b"mat ").expect("Valhalla's foliage");
        let ordinary = resolve_h4_material(&reader, &tag, &mut caches).gen3.expect("Valhalla foliage resolves");
        assert!(!ordinary.draws_albedo_only());
        assert!(ordinary.albedo.is_some(), "ordinary alpha-tested foliage keeps its deferred route");
    }

    #[test]
    fn shadow_policy_resolution_keeps_a_material_with_no_preview_or_policy_pass() {
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(GameId::Halo4) else {
            eprintln!("no Halo 4 kit, skipped");
            return;
        };
        let host = crate::host::test_host();
        let reader = crate::host::loader_for(&host, &source, true);
        let mut caches = crate::host::resolve_caches(&source);
        let mut shaders = H4Shaders::new(&host, &source);
        let tag = reader.load(r"levels\multi\z11_valhalla\materials\tree_valhalla_leaves", "material", *b"mat ").expect("material tag");
        // Use a real screen-only effect as the shader of a blended material
        // in memory: it has neither an ordinary object pass nor a policy pass.
        let mut material = Material {
            shader: r"shaders\material_shaders\explicit_shaders\lighting\forge_lightmap_postprocess".into(),
            alpha_blend_mode: AlphaBlendMode::AlphaBlend,
            ..Material::from_tag(&tag)
        };
        // Forge lightmap postprocess uses unnamed techniques with a pass
        // called `screen`, not a technique called `screen`.
        let program = shaders.program(&material.shader).expect("the forge lightmap postprocess shader parses");
        assert!(
            program.techniques.first().is_some_and(|technique| technique.passes.iter().any(|(pass, _)| &**pass == "screen")),
            "forge lightmap postprocess's first technique has a screen pass"
        );
        for policy in [TransparentShadowPolicy::RenderAsDecal, TransparentShadowPolicy::RenderWithMaterial] {
            material.transparent_shadow_policy = policy;
            let ordinary = resolve_h4_read_material(&reader, &tag, &material, &mut caches);
            assert!(ordinary.gen3.is_none());
            assert!(ordinary.error.as_deref().is_some_and(|error| error.contains("no object pass compiled")));
            let (entry, technique, _) = shadow_policy_entry(policy, Halo4Entry::StaticProbe).expect("policy entry");
            for (include_opaque_no_fog, vertex, kind) in [(false, H4Vertex::Rigid, VertexKind::Rigid), (true, H4Vertex::Skinned, VertexKind::Skinned)] {
                let resolve = resolve_h4_shadow_policy_material(&reader, &tag, &material, &mut caches, include_opaque_no_fog);
                let gen3 = resolve.gen3.expect("the queued part keeps baked material data");
                assert_eq!(gen3.blend, AlphaBlendMode::AlphaBlend);
                let mut missing = None;
                let queued = build_shadow_policy_material(&mut shaders, &material.shader, gen3, (entry, technique), vertex, |why| missing = Some(why)).expect("entry can remain queued");
                assert!(missing.is_some(), "the selected policy technique is missing");
                assert!(queued.pass(entry, kind).is_none());
                assert!(queued.pass(TRANSPARENT, kind).is_none(), "no fallback to sorted transparency");
            }
        }
        material.alpha_blend_mode = AlphaBlendMode::Opaque;
        assert!(resolve_h4_shadow_policy_material(&reader, &tag, &material, &mut caches, true).gen3.is_none(), "ordinary opaque material");
        material.alpha_blend_mode = AlphaBlendMode::AlphaBlend;
        material.transparent_shadow_policy = TransparentShadowPolicy::None;
        assert!(resolve_h4_shadow_policy_material(&reader, &tag, &material, &mut caches, true).gen3.is_none(), "ordinary sorted material");
    }
}
