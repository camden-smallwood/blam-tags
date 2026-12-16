//! Halo CE's shaders resolved to the textures and passes the preview draws.

use blam_sim::render::pass_animation_halo1::CeNumeric;
use crate::render_methods::render_method_submit_halo1::ce_camo_pass;
use crate::render_methods::render_method_submit_halo1::ce_model_passes;
use crate::render_methods::render_method_submit_halo1::ce_transparent_passes;
use crate::render_methods::render_method_submit_halo1::read_ce_camo_settings;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_method_submit_dx9::Dx9TextureSource;
use crate::render_methods::render_method_submit::ResolvedMaterial;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use blam_sim::bitmaps::bitmap_images::decode_game_image;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_tags::TagFile;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::bitmap::SamplerKind;
use blam_sim::render::render_method_resolve_halo1::{halo1_bitmap_count, halo1_image_index, resolve_halo1_slots};
#[cfg(test)]
use blam_sim::render::render_method_resolve_halo1::ModelShaderScales;
use std::collections::HashMap;

/// What a resolve keeps of Halo CE's across a model's materials.
#[derive(Default)]
pub struct CeResolveCaches {
    /// The camouflage, read once.
    pub camo: Option<Result<crate::render_methods::render_method_submit_halo1::CeCamoSettings, String>>,
    /// How many images a bitmap holds.
    pub image_counts: HashMap<String, usize>,
    /// The kit's model shader as GLSL, or why it could not be read, read
    /// once. `None` until asked for.
    pub model_common:
        Option<Result<crate::render_methods::render_method_submit_halo1::CeModelCommon, String>>,
    /// The kit's pass shaders, each file and defines translated once.
    pub translated: crate::render_methods::render_method_submit_halo1::CeTranslated,
}
use std::sync::Arc;

/// Halo CE model shading, as `ShaderModel()` in the kit's `fx/model_common.h`
/// does it and `rasterizer_model_draw_{model,environment}_shader_pp` (CE
/// Anniversary X360) feed it.
///
/// - `shader_model` (1,633 of the 2,419 parts haloce_mcc's gbxmodels draw):
///   base, multipurpose and detail maps; the detail map tiles at
///   `(detail map scale, detail map scale · detail map v-scale)` over the base
///   coordinates, which `map u/v-scale` scales; its `detail function` and
///   `detail mask` combine it; alpha test on the base map's alpha unless the
///   shader is `not alpha-tested` or an `alpha-blended decal`.
/// - `shader_environment` on a model (148 parts) draws through the same
///   function with no mask: base map, primary detail map at its scale by the
///   `detail map function`, and — only when `alpha-tested` — the bump map bound
///   in the multipurpose slot, whose alpha is the test. Its bump is never
///   shaded on a model: bump is lightmap-only in CE.
///
/// Both clip at alpha 0x7F, as the preview's alpha slot already does. The
/// transparent families are effects drawn blended; the preview draws opaque,
/// so they stay untextured rather than turning into solid quads.
pub fn resolve_ce_shader(
    reader: &TagLoader,
    shader: &TagFile,
    group: [u8; 4],
    permutation: usize,
    caches: &mut ResolveCaches,
) -> ResolvedMaterial {
    let root = shader.root();
    let flags = crate::render_methods::render_method_submit_halo1::ShaderFlags::of(root);
    let mut textures: ResolvedMaterial =
        resolve_halo1_slots(reader, root, group, permutation, &mut caches.ce.image_counts, &mut caches.bitmaps).into();
    let mut common = caches.ce.model_common.take();
    let mut bitmap = |path: &str, kind: SamplerKind| {
        let image = halo1_image_index(reader, path, permutation, &mut caches.ce.image_counts);
        cached_dx9_image(reader, &mut caches.dx9_images, path, kind, image)
    };
    // Without the kit's shader source the material draws as with Game
    // Shaders off: no texture animation, nothing reading its functions. Said
    // in the preview's footer, or it just looks as it would anyway.
    let mut source_error = None;
    textures.dx9_layers[Dx9Layer::Lightmap as usize] =
        ce_model_passes(reader, root, group, &flags, &mut common, &mut bitmap)
            .unwrap_or_else(|error| {
                source_error = Some(error);
                Vec::new()
            });
    let mut layer_errors = Vec::new();
    let transparent = ce_transparent_passes(
        reader,
        root,
        group,
        &mut bitmap,
        &mut caches.ce.translated,
        &mut layer_errors,
    )
        .unwrap_or_else(|error| {
            source_error.get_or_insert(error);
            Vec::new()
        });
    // An extra layer left out still draws the rest, so it is said in the
    // footer rather than failing the material.
    layer_errors.dedup();
    if source_error.is_none() && !layer_errors.is_empty() {
        source_error = Some(format!("extra layers left out: {}", layer_errors.join("; ")));
    }
    textures.game_shaders_error.clone_from(&source_error);
    if matches!(&group, b"soso" | b"senv") {
        let settings = caches
            .ce
            .camo
            .get_or_insert_with(|| read_ce_camo_settings(reader));
        match settings {
            Ok(settings) => {
                let two_sided = flags.has("two-sided");
                textures.dx9_layers[Dx9Layer::ActiveCamo as usize] =
                    vec![ce_camo_pass(settings, two_sided, &mut bitmap)];
            }
            // Active Camo then draws the plain model; the footer says why,
            // unless the shader's own passes already did.
            Err(error) => {
                textures.game_shaders_error.get_or_insert_with(|| error.clone());
            }
        }
    }
    textures.dx9_layers[Dx9Layer::Transparent as usize] =
        expand_ce_digits(reader, transparent, permutation, caches);
    caches.ce.model_common = common;
    if !textures.dx9_layers[Dx9Layer::Transparent as usize].is_empty() {
        // Its passes are the game's shaders, which draw with Game Shaders on.
        if textures.slots.iter().all(Option::is_none) {
            textures.bare_without_passes =
                Some("a transparent shader, drawn only by its passes, without Game Shaders".to_owned());
        }
        return textures;
    }
    if !matches!(&group, b"soso" | b"senv") {
        let mut failed = ResolvedMaterial::failed(match &source_error {
            Some(error) => format!("a Halo CE transparent shader not translated: {error}"),
            None => "a Halo CE transparent shader the preview does not draw yet".to_owned(),
        });
        failed.game_shaders_error = source_error;
        return failed;
    }
    if textures.slots.iter().all(Option::is_none) {
        textures.error = Some("the shader names no base or detail map".to_owned());
    }
    textures
}

/// Split each numeric pass into one per digit its bitmap holds.
pub fn expand_ce_digits(
    reader: &TagLoader,
    passes: Vec<Dx9DrawPass>,
    place: usize,
    caches: &mut ResolveCaches,
) -> Vec<Dx9DrawPass> {
    let mut expanded = Vec::with_capacity(passes.len());
    for pass in passes {
        let Some(numeric) = CeNumeric::of(pass.numeric.as_ref()).cloned() else {
            expanded.push(pass);
            continue;
        };
        // A bitmap with no images makes no digit passes.
        let count = halo1_bitmap_count(reader, &numeric.map, &mut caches.ce.image_counts);
        for digit in 0..count {
            let image = cached_dx9_image(
                reader,
                &mut caches.dx9_images,
                &numeric.map,
                SamplerKind::Texture2D,
                digit,
            );
            let mut pass = pass.clone();
            if let Some(first) = pass.textures.first_mut() {
                first.source = Dx9TextureSource::Image(image);
            }
            pass.numeric = Some(Arc::new(CeNumeric {
                count,
                digit,
                place,
                ..numeric.clone()
            }));
            expanded.push(pass);
        }
    }
    expanded
}

/// Image `index` of the bitmap at `path`, decoded in `kind`'s shape once into
/// `images`.
fn cached_dx9_image(
    reader: &TagLoader,
    images: &mut HashMap<(String, SamplerKind, usize), Option<Arc<Image>>>,
    path: &str,
    kind: SamplerKind,
    index: usize,
) -> Option<Arc<Image>> {
    images
        .entry((path.to_owned(), kind, index))
        .or_insert_with(|| decode_game_image(reader, path, kind, index))
        .clone()
}

