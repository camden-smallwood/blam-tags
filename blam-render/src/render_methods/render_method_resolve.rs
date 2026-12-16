//! A model's materials resolved to what draws them: each material described
//! by the simulation
//! ([`blam_sim::render_methods::material_resolve::resolve::describe_material`]:
//! its shader read through the load's loader, its texture slots bound and
//! decoded), then the passes its game draws it with compiled
//! ([`ResolvedMaterial`]); then an object's overlay and damage passes shared
//! among its materials, with the shadow passes every lit material draws
//! through.
//!
//! The host's default ([`crate::host::RenderHost::resolve_model_textures`]),
//! so a load with no host (the engine's own tests) resolves as the app does.

use std::sync::Arc;

use blam_sim::models::models::RenderModelMaterial;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::material_resolve::resolve::{MaterialDescription, OwnShader, describe_material};
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;

use crate::host::RenderLoader as _;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use crate::render_methods::render_method_submit::{ResolvedMaterial, prepare_gen3_material};
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;

/// Every material of one model resolved through `reader`, sharing `caches`
/// (a level resolving many models decodes each bitmap and reads the kit's
/// names once).
pub fn resolve_model_textures_with(reader: &TagLoader, caches: &mut ResolveCaches, materials: &[RenderModelMaterial]) -> Vec<ResolvedMaterial> {
    let mut textures: Vec<ResolvedMaterial> = materials.iter().map(|material| guarded_resolve(reader, material, caches)).collect();
    finish_materials(materials, &mut textures);
    textures
}

/// [`resolve_one_material`], guarded.
///
/// It used to exist for one reason, stated here until recently: blam-tags' enum
/// resolver panicked on a schema name it had no variant for, and a custom kit's
/// recompiled shader tags carry those. That is closed in the engine: an unknown
/// value reads as `EnumRead::Unknown` instead, and the shader editor's own guards went with
/// it. This one stays, for a different reason: a resolve walks a whole material —
/// bitmaps, attached features, template chains — and one bad tag should cost its
/// own textures, not the batch. The worker would catch the panic anyway; catching
/// it here is what keeps the other materials on screen and names the one that
/// failed.
///
/// What a deep reader left out of this material (`TagLoader::note`, such as
/// a camo pass that could not be rewritten) joins its error, so the panel
/// names the material it belongs to.
pub fn guarded_resolve(reader: &TagLoader, material: &RenderModelMaterial, caches: &mut ResolveCaches) -> ResolvedMaterial {
    let mut textures = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| resolve_one_material(reader, material, caches)))
        .unwrap_or_else(|panic| {
            // Any reader can crash here, not only on names this build does
            // not know (a bad register in a material shader did), so the
            // panic itself is what the note gives.
            ResolvedMaterial::failed(format!("reading this shader crashed: {}", panic_detail(panic.as_ref())))
        });
    let notes = reader.take_notes();
    if !notes.is_empty() {
        let mut error = textures.error.take().into_iter().chain(notes).collect::<Vec<_>>();
        error.dedup();
        textures.error = Some(error.join("; "));
    }
    textures
}

/// A caught panic's message, or "no message".
pub fn panic_detail(panic: &(dyn std::any::Any + Send)) -> &str {
    panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&'static str>().copied()).unwrap_or("no message")
}

/// What follows every material's resolve: each keeps its own DX9 passes,
/// then an object's overlay and damage passes are shared among its
/// materials, with the preview's shadow passes.
pub fn finish_materials(materials: &[RenderModelMaterial], textures: &mut [ResolvedMaterial]) {
    for texture in textures.iter_mut() {
        texture.own_dx9_layers = texture.dx9_layers.clone();
    }
    crate::render_methods::render_method_submit_dx9::finish_dx9_layers(&materials[..textures.len().min(materials.len())], textures, &shadow_passes());
}

/// Every lit dx9 material's and gen3 material's shadow passes: dx9's own,
/// then Halo 2's gel mask and Halo 3's shadow apply, which draw through the
/// same machinery.
pub fn shadow_passes() -> Vec<(Dx9Layer, Dx9DrawPass)> {
    let mut passes = crate::render::render_lightmap_shadows_dx9::dx9_shadow_passes().to_vec();
    passes.push(crate::render::render_lights_halo2::gel_mask_pass());
    passes.push(crate::render::render_lightmap_shadows::shadow_apply_pass());
    passes
}

fn resolve_one_material(reader: &TagLoader, material: &RenderModelMaterial, caches: &mut ResolveCaches) -> ResolvedMaterial {
    let source = reader.source().clone();
    match describe_material(crate::host::host(), reader, &source, material, &mut caches.description) {
        MaterialDescription::Failed(textures) => (*textures).into(),
        MaterialDescription::Own { shader, group, kind } => resolve_own_shader(reader, &shader, group, kind, material, caches),
        MaterialDescription::RenderMethod { shader, mut description } => {
            let mut textures = ResolvedMaterial::from(std::mem::take(&mut description.textures));
            let values = description.values();
            // `Game::of` calls every tag after Halo 2 `Halo3`, Reach's included.
            if reader.game_shaders() && blam_tags::game::Game::of(&shader) == blam_tags::game::Game::Halo3 {
                match prepare_gen3_material(reader, &values, caches) {
                    Ok(material) => textures.gen3 = Some(Arc::new(material)),
                    Err(error) => {
                        // The general shader still draws it, so it only goes untextured
                        // when there is nothing else to show.
                        if textures.slots.iter().all(Option::is_none) {
                            textures.error = Some(format!("Halo 3 shader not translated: {error}"));
                        }
                        textures.game_shaders_error = Some(error);
                    }
                }
            }
            textures
        }
    }
}

/// A material whose game resolves its own shaders (`kind`, the
/// simulation's [`OwnShader::of`]): a decorator set's or a detail object
/// collection's, Halo 4's materials, Halo CE's shaders and Halo 2's `shad`.
pub fn resolve_own_shader(
    reader: &TagLoader,
    shader: &TagFile,
    group: [u8; 4],
    kind: OwnShader,
    material: &RenderModelMaterial,
    caches: &mut ResolveCaches,
) -> ResolvedMaterial {
    match kind {
        OwnShader::DecoratorSet => crate::decorators::decorator_passes::resolve_decorator_material(reader, shader, caches),
        OwnShader::DetailObjectCollection => {
            crate::structures::structure_detail_objects_halo1::resolve_detail_object_material(reader, shader, caches)
        }
        OwnShader::Halo4Material => crate::render_methods::render_method_submit_halo4::resolve_h4_material(reader, shader, caches),
        OwnShader::Halo1Shader => crate::render_methods::render_method_submit_halo1::resolve::resolve_ce_shader(
            reader,
            shader,
            group,
            material.ce.permutation,
            caches,
        ),
        OwnShader::Halo2Shader => {
            let mut textures =
                crate::render_methods::render_method_submit_halo2::prepare::resolve_h2_shader(reader, shader, caches, material.h2.decorator);
            // `decorator_tex` alpha-tests its base map at 128, and the decal
            // templates blend by its alpha: a decorator cuts out on it.
            if material.h2.decorator.is_some() {
                textures.alpha_test_from_base();
            }
            textures
        }
    }
}
