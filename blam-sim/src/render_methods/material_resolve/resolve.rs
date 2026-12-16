//! A model's materials described ([`describe_material`]): each material's
//! shader read through the load's loader, and either named as a shader its
//! game resolves its own way ([`OwnShader`]) or, for a render method, its
//! definition, reference shader and resolved options read and its slot maps
//! bound and decoded ([`render_method_slots`]: what a Halo 3, ODST or Reach
//! material draws with when its own passes are not compiled). The passes a
//! renderer compiles from a description are not here.

use std::collections::HashMap;
use std::sync::Arc;

use super::binding::{BitmapCache, Values, cached_bitmap, slot_binding};
use super::slots::SLOT_PARAMETERS;
use super::textures::MaterialTextures;
use crate::models::models::RenderModelMaterial;
use crate::render_methods::render_method_types::{reference_shader, shader_version_update};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_reads::TagReads;
use blam_tags::TagFile;
use blam_tags::render_method::{
    GlobalRenderMethodFlags, RenderMethod, RenderMethodDefinition, RenderMethodOption, ResolvedRenderMethod,
};
use blam_tags::tag_file_backends::TagSource;

/// The slot maps `values`' render method binds (through its resolved
/// definition when that read, its own parameters when not), decoded once
/// into `bitmaps`, with its shield flags; `group` is the shader's tag group.
pub fn render_method_slots(
    loader: &TagLoader,
    values: &Values<'_>,
    group: [u8; 4],
    bitmaps: &mut BitmapCache,
) -> MaterialTextures {
    let flags = &values.method.flags;
    let mut textures = MaterialTextures {
        used_shader_parameters_only: values.resolved.is_none(),
        shield_only: flags.contains(GlobalRenderMethodFlags::OnlyRenderForShields),
        never_shield: flags.contains(GlobalRenderMethodFlags::NeverRenderForShields),
        ..Default::default()
    };
    for (slot, parameter) in SLOT_PARAMETERS {
        let Some(binding) = slot_binding(values, parameter) else {
            continue;
        };
        textures.set(slot, cached_bitmap(loader, &binding, bitmaps));
    }
    // Foliage is the one family whose base alpha IS coverage: leaves are
    // authored as cutouts in the base map and the shader often names no
    // `alpha_test_map` at all. Everywhere else a base map's alpha carries a
    // mask (usually specular), which is why this stays scoped to `rmfl`
    // instead of becoming a general fallback.
    if group == *b"rmfl" {
        textures.alpha_test_from_base();
    }
    textures
}

/// The caches one model's material descriptions share (a level describing
/// many models decodes each bitmap and reads the kit's names once): render
/// method definitions, options and reference shaders by path, decoded
/// bitmaps, and the kit's own group names.
#[derive(Default)]
pub struct DescriptionCaches {
    pub definitions: HashMap<String, Option<Arc<RenderMethodDefinition>>>,
    pub options: HashMap<String, Option<Arc<RenderMethodOption>>>,
    /// Reach's reference shaders by path; Spartan armor shares a few.
    pub references: HashMap<String, Option<Arc<RenderMethod>>>,
    /// Decoded bitmaps by `(path, image index)`. Shared maps are common —
    /// masterchief's visor variants all reach for the same detail map.
    pub bitmaps: BitmapCache,
    /// The kit's own group → extension names. The cross-game table answers
    /// with the H3+ meaning on a collision, and Halo CE's
    /// `shader_transparent_meter` (`smet`) is Halo 4's `structure_meta` there.
    pub kit_names: Option<blam_tags::text::TagNameIndex>,
    /// Halo 2's shader templates' parameter defaults, by template path.
    /// 1,637 shaders share a few dozen templates; `tex_bump` alone serves 296.
    pub h2_templates: HashMap<String, Option<Arc<crate::render_methods::render_method_definitions_halo2::template::H2TemplateDefaults>>>,
}

impl DescriptionCaches {
    /// Empty caches with `source`'s kit's own group names.
    pub fn for_source(source: &TagSource) -> Self {
        Self {
            kit_names: source
                .definitions_root()
                .zip(source.game())
                .and_then(|(definitions_root, game)| blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions_root, game).ok()),
            ..Default::default()
        }
    }
}

/// A material whose game describes its own shader, which a renderer
/// resolves its own way; a render method is described here instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnShader {
    /// A decorator set's material: its own texture.
    DecoratorSet,
    /// A Halo CE detail object collection's sprite plate.
    DetailObjectCollection,
    /// Halo 4's `material`.
    Halo4Material,
    /// A Halo CE shader.
    Halo1Shader,
    /// Halo 2's `shader`.
    Halo2Shader,
}

impl OwnShader {
    /// The kind of `shader` (of `group`) when its game resolves it its own
    /// way; `None` for a render method.
    pub fn of(shader: &TagFile, group: [u8; 4]) -> Option<Self> {
        if group == crate::decorators::decorator_set_patch::DECORATOR_SET_GROUP {
            return Some(Self::DecoratorSet);
        }
        if group == crate::decorators::decorator_set_patch::DETAIL_OBJECT_COLLECTION_GROUP {
            return Some(Self::DetailObjectCollection);
        }
        if group == *b"mat " {
            return Some(Self::Halo4Material);
        }
        match blam_tags::game::Game::of(shader) {
            blam_tags::game::Game::Halo1 => Some(Self::Halo1Shader),
            blam_tags::game::Game::Halo2 if group == *b"shad" => Some(Self::Halo2Shader),
            _ => None,
        }
    }
}

/// A render method described: the method (its definition's version update
/// and reference shader applied), its resolved options, its sort layer and
/// the slot maps it binds.
pub struct RenderMethodDescription {
    pub method: RenderMethod,
    pub resolved: Option<ResolvedRenderMethod>,
    pub sort_layer: crate::render::render_quads::GlobalSortLayer,
    pub textures: MaterialTextures,
}

impl RenderMethodDescription {
    /// What a renderer's passes read of the method.
    pub fn values(&self) -> Values<'_> {
        Values { resolved: self.resolved.as_ref(), method: &self.method, sort_layer: self.sort_layer }
    }
}

/// One material described ([`describe_material`]).
pub enum MaterialDescription {
    /// Nothing to draw it with, and why.
    Failed(Box<MaterialTextures>),
    /// A shader its game resolves its own way.
    Own { shader: Arc<TagFile>, group: [u8; 4], kind: OwnShader },
    /// A render method.
    RenderMethod { shader: Arc<TagFile>, description: Box<RenderMethodDescription> },
}

/// `material`'s shader read through `loader` and described: why it cannot
/// be, a shader its game resolves its own way, or a render method with its
/// definition (read through `reads` from `source`, parsed once per
/// `caches`), its reference shader, its resolved options and its slot maps.
pub fn describe_material<T: TagReads + ?Sized>(
    reads: &T,
    loader: &TagLoader,
    source: &TagSource,
    material: &RenderModelMaterial,
    caches: &mut DescriptionCaches,
) -> MaterialDescription {
    if material.shader_path.is_empty() {
        return MaterialDescription::Failed(Box::new(MaterialTextures::failed("no shader assigned")));
    }
    let Some(extension) = material_extension(material, caches) else {
        return MaterialDescription::Failed(Box::new(MaterialTextures::failed(format!(
            "unknown shader group {:?}",
            material.shader_group.to_be_bytes()
        ))));
    };
    let group = material.shader_group.to_be_bytes();
    let shader = match loader.load(&material.shader_path, &extension, group) {
        Ok(tag) => tag,
        Err(error) => return MaterialDescription::Failed(Box::new(MaterialTextures::failed(error.to_string()))),
    };
    if let Some(kind) = OwnShader::of(&shader, group) {
        return MaterialDescription::Own { shader, group, kind };
    }
    let Ok(mut render_method) = RenderMethod::from_tag(&shader) else {
        // Halo CE and Halo 2 shaders are not render methods at all; they carry
        // their bitmaps as fixed schema fields instead. Naming that is more use
        // than "failed to parse".
        return MaterialDescription::Failed(Box::new(MaterialTextures::failed("not a render-method shader (Halo 3 and Reach only)")));
    };

    // The render-method definition is the *better* route — it lets the walker
    // apply option defaults for values the shader does not author itself, and
    // the detail maps' tiling is exactly such a value. It is not required
    // though: a definition that will not parse still leaves every explicitly
    // authored bitmap working, which is nearly all of them.
    let definition = cached_render_method_definition(reads, source, &render_method.definition_path, &mut caches.definitions);
    if let Some(definition) = &definition
        && loader.rules().reference_shaders
    {
        shader_version_update(&mut render_method, definition);
        let reference = reference_shader(loader, &render_method, &material.shader_path, definition, &mut caches.references);
        render_method.apply_reference_shader(definition, reference.as_deref());
    }
    let resolved = definition.map(|definition| {
        ResolvedRenderMethod::resolve(&render_method, &definition, |option_path| {
            // The engine's resolver takes owned options; this runs once per
            // texture resolve on a worker, not per frame.
            cached_render_method_option(reads, source, option_path, &mut caches.options).map(|option| (*option).clone())
        })
    });
    let sort_layer = shader
        .root()
        .descend("render_method")
        .map_or(crate::render::render_quads::GlobalSortLayer::Normal, crate::effects::particles::gen3_sort_layer);
    let mut description =
        RenderMethodDescription { method: render_method, resolved, sort_layer, textures: MaterialTextures::default() };
    description.textures = render_method_slots(loader, &description.values(), group, &mut caches.bitmaps);
    MaterialDescription::RenderMethod { shader, description: Box::new(description) }
}

/// The extension `material`'s shader reference resolves with: the kit's own
/// name for its group, else the cross-game table's.
pub fn material_extension(material: &RenderModelMaterial, caches: &DescriptionCaches) -> Option<String> {
    caches
        .kit_names
        .as_ref()
        .and_then(|names| names.name_for(material.shader_group))
        .map(str::to_owned)
        .or_else(|| blam_tags::paths::group_tag_to_extension(material.shader_group).map(str::to_owned))
}

/// The render method definition `reference` names, read through `reads`
/// (as the host's export reads it) and parsed once per `cache`; one that
/// cannot be read or parsed is `None`, the raw-field fallback.
pub fn cached_render_method_definition<T: TagReads + ?Sized>(
    reads: &T,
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
    cached_render_method_tag(reads, source, reference, "render_method_definition", *b"rmdf", cache, |tag| {
        RenderMethodDefinition::from_tag(tag).ok()
    })
}

/// [`cached_render_method_definition`] for a render method option.
pub fn cached_render_method_option<T: TagReads + ?Sized>(
    reads: &T,
    source: &TagSource,
    reference: &str,
    cache: &mut HashMap<String, Option<Arc<RenderMethodOption>>>,
) -> Option<Arc<RenderMethodOption>> {
    // As for the definition above: an rmop naming an option this build has
    // no variant for reads with that field defaulted, so "section omitted"
    // comes from `ok()`, not from a caught panic.
    cached_render_method_tag(reads, source, reference, "render_method_option", *b"rmop", cache, |tag| {
        RenderMethodOption::from_tag(tag).ok()
    })
}

/// The tag `reference` names in `group`, parsed once by `parse` and cached
/// under `"{fourcc}:{reference}"`; a tag that cannot be read or parsed is
/// cached as `None`.
fn cached_render_method_tag<T: TagReads + ?Sized, P>(
    reads: &T,
    source: &TagSource,
    reference: &str,
    group: &str,
    fourcc: [u8; 4],
    cache: &mut HashMap<String, Option<Arc<P>>>,
    parse: impl FnOnce(&TagFile) -> Option<P>,
) -> Option<Arc<P>> {
    if reference.is_empty() {
        return None;
    }
    let key = format!("{}:{reference}", String::from_utf8_lossy(&fourcc));
    if let Some(cached) = cache.get(&key) {
        return cached.clone();
    }
    let parsed = reads.read_tag(source, reference, group, fourcc).ok().and_then(|tag| parse(&tag).map(Arc::new));
    cache.insert(key, parsed.clone());
    parsed
}
