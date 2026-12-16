//! A model's materials resolved to what draws them: each material's shader
//! read through the load's loader, its texture slots bound and decoded, and
//! the passes its game draws it with compiled ([`ResolvedMaterial`]); then
//! an object's overlay and damage passes shared among its materials, with
//! the shadow passes every lit material draws through.
//!
//! The host's default ([`crate::host::RenderHost::resolve_model_textures`]),
//! so a load with no host (the engine's own tests) resolves as the app does.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::models::models::RenderModelMaterial;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::material_resolve::binding::Values;
use blam_sim::render_methods::render_method_types::{reference_shader, shader_version_update};
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use blam_tags::render_method::{RenderMethod, RenderMethodDefinition, RenderMethodOption, ResolvedRenderMethod};
use blam_tags::tag_file_backends::TagSource;

use crate::host::RenderLoader as _;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use crate::render_methods::render_method_submit::{ResolvedMaterial, prepare_gen3_material};
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;

/// The group a decorator set's material resolves by (its own shader read
/// from the set).
const DECORATOR_SET_GROUP: [u8; 4] = blam_sim::decorators::decorator_set_patch::DECORATOR_SET_GROUP;
/// The group a Halo CE detail object collection's material resolves by.
const DETAIL_OBJECT_COLLECTION_GROUP: [u8; 4] = blam_sim::decorators::decorator_set_patch::DETAIL_OBJECT_COLLECTION_GROUP;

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

/// The extension `material`'s shader reference resolves with: the kit's own
/// name for its group, else the cross-game table's.
pub fn material_extension(material: &RenderModelMaterial, caches: &ResolveCaches) -> Option<String> {
    caches
        .kit_names
        .as_ref()
        .and_then(|names| names.name_for(material.shader_group))
        .map(str::to_owned)
        .or_else(|| blam_tags::paths::group_tag_to_extension(material.shader_group).map(str::to_owned))
}

fn resolve_one_material(reader: &TagLoader, material: &RenderModelMaterial, caches: &mut ResolveCaches) -> ResolvedMaterial {
    if material.shader_path.is_empty() {
        return ResolvedMaterial::failed("no shader assigned");
    }
    let Some(extension) = material_extension(material, caches) else {
        return ResolvedMaterial::failed(format!("unknown shader group {:?}", material.shader_group.to_be_bytes()));
    };
    let group = material.shader_group.to_be_bytes();
    let shader = match reader.load(&material.shader_path, &extension, group) {
        Ok(tag) => tag,
        Err(error) => {
            return ResolvedMaterial::failed(error.to_string());
        }
    };
    if let Some(textures) = resolve_own_shader(reader, &shader, group, material, caches) {
        return textures;
    }
    let Ok(mut render_method) = RenderMethod::from_tag(&shader) else {
        // Halo CE and Halo 2 shaders are not render methods at all; they carry
        // their bitmaps as fixed schema fields instead. Naming that is more use
        // than "failed to parse".
        return ResolvedMaterial::failed("not a render-method shader (Halo 3 and Reach only)");
    };

    // The render-method definition is the *better* route — it lets the walker
    // apply option defaults for values the shader does not author itself, and
    // the detail maps' tiling is exactly such a value. It is not required
    // though: a definition that will not parse still leaves every explicitly
    // authored bitmap working, which is nearly all of them.
    let definition = cached_render_method_definition(reader.source(), &render_method.definition_path, &mut caches.definitions);
    if let Some(definition) = &definition
        && reader.rules().reference_shaders
    {
        shader_version_update(&mut render_method, definition);
        let reference = reference_shader(reader, &render_method, &material.shader_path, definition, &mut caches.references);
        render_method.apply_reference_shader(definition, reference.as_deref());
    }
    let resolved = definition.map(|definition| {
        ResolvedRenderMethod::resolve(&render_method, &definition, |option_path| {
            // The engine's resolver takes owned options; this runs once per
            // texture resolve on a worker, not per frame.
            cached_render_method_option(reader.source(), option_path, &mut caches.options).map(|option| (*option).clone())
        })
    });

    let values = Values {
        resolved: resolved.as_ref(),
        method: &render_method,
        sort_layer: shader
            .root()
            .descend("render_method")
            .map_or(blam_sim::render::render_quads::GlobalSortLayer::Normal, blam_sim::effects::particles::gen3_sort_layer),
    };
    let mut textures = ResolvedMaterial::from(blam_sim::render_methods::material_resolve::resolve::render_method_slots(
        reader,
        &values,
        material.shader_group.to_be_bytes(),
        &mut caches.bitmaps,
    ));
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

/// A material whose game resolves its own shaders: a decorator set's or a
/// detail object collection's, Halo 4's materials, Halo CE's shaders and
/// Halo 2's `shad`. None for a render method, which the shared path
/// resolves.
pub fn resolve_own_shader(
    reader: &TagLoader,
    shader: &TagFile,
    group: [u8; 4],
    material: &RenderModelMaterial,
    caches: &mut ResolveCaches,
) -> Option<ResolvedMaterial> {
    if group == DECORATOR_SET_GROUP {
        return Some(crate::decorators::decorator_passes::resolve_decorator_material(reader, shader, caches));
    }
    if group == DETAIL_OBJECT_COLLECTION_GROUP {
        return Some(crate::structures::structure_detail_objects_halo1::resolve_detail_object_material(reader, shader, caches));
    }
    if group == *b"mat " {
        return Some(crate::render_methods::render_method_submit_halo4::resolve_h4_material(reader, shader, caches));
    }
    match blam_tags::game::Game::of(shader) {
        blam_tags::game::Game::Halo1 => Some(crate::render_methods::render_method_submit_halo1::resolve::resolve_ce_shader(
            reader,
            shader,
            group,
            material.ce.permutation,
            caches,
        )),
        blam_tags::game::Game::Halo2 if group == *b"shad" => {
            let mut textures =
                crate::render_methods::render_method_submit_halo2::prepare::resolve_h2_shader(reader, shader, caches, material.h2.decorator);
            // `decorator_tex` alpha-tests its base map at 128, and the decal
            // templates blend by its alpha: a decorator cuts out on it.
            if material.h2.decorator.is_some() {
                textures.alpha_test_from_base();
            }
            Some(textures)
        }
        _ => None,
    }
}

/// The render method definition `reference` names, read as the host's export
/// reads it ([`crate::host::RenderHost::read_tag`]) and parsed once per
/// `cache`; one that cannot be read or parsed is `None`, the raw-field
/// fallback.
pub fn cached_render_method_definition(
    source: &TagSource,
    reference: &str,
    cache: &mut HashMap<String, Option<Arc<RenderMethodDefinition>>>,
) -> Option<Arc<RenderMethodDefinition>> {
    // A definition that cannot be read degrades to `None`, which is the
    // raw-field fallback. It no longer needs a panic to get there: an
    // `rmop`/`rmdf` from a custom kit naming an option this build has no
    // variant for used to be caught here, because blam-tags' enum resolver
    // panicked on the name (engine E01c-02); the resolver returns `None`
    // and the reader defaults now.
    cached_render_method_tag(source, reference, "render_method_definition", *b"rmdf", cache, |tag| {
        RenderMethodDefinition::from_tag(tag).ok()
    })
}

/// [`cached_render_method_definition`] for a render method option.
pub fn cached_render_method_option(
    source: &TagSource,
    reference: &str,
    cache: &mut HashMap<String, Option<Arc<RenderMethodOption>>>,
) -> Option<Arc<RenderMethodOption>> {
    // As for the definition above: an rmop naming an option this build has
    // no variant for reads with that field defaulted, so "section omitted"
    // comes from `ok()`, not from a caught panic.
    cached_render_method_tag(source, reference, "render_method_option", *b"rmop", cache, |tag| RenderMethodOption::from_tag(tag).ok())
}

/// The tag `reference` names in `group`, parsed once by `parse` and cached
/// under `"{fourcc}:{reference}"`; a tag that cannot be read or parsed is
/// cached as `None`.
fn cached_render_method_tag<T>(
    source: &TagSource,
    reference: &str,
    group: &str,
    fourcc: [u8; 4],
    cache: &mut HashMap<String, Option<Arc<T>>>,
    parse: impl FnOnce(&TagFile) -> Option<T>,
) -> Option<Arc<T>> {
    if reference.is_empty() {
        return None;
    }
    let key = format!("{}:{reference}", String::from_utf8_lossy(&fourcc));
    if let Some(cached) = cache.get(&key) {
        return cached.clone();
    }
    let parsed = crate::host::host().read_tag(source, reference, group, fourcc).ok().and_then(|tag| parse(&tag).map(Arc::new));
    cache.insert(key, parsed.clone());
    parsed
}
