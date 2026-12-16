//! A Halo 2 `shader` described: its template's defaults, its `parameters`
//! by name, the slot maps it binds, and what decides which of its layers
//! draw (its specular type, its active camo and that camo's bump map). The
//! passes a renderer prepares from it are not here (blam-render's
//! `render_method_submit_halo2::prepare`).

use std::collections::HashMap;
use std::sync::Arc;

use super::binding::{SlotBitmap, cached_bitmap};
use super::resolve::DescriptionCaches;
use super::slots::SLOT_PARAMETERS;
use super::textures::{DetailComposition, DetailFunction, MaterialTextures};
use crate::render_methods::render_method_definitions_halo2::template::{
    H2TemplateDefaults, cached_h2_template, h2_bitmap_scale, h2_shader_parameters,
};
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagStruct;

/// The parameter naming the bump map the active camo layer reads.
const ACTIVE_CAMO_BUMP_MAP: &str = "active_camo_bump_map";

/// A shader's template, read once per `templates`, and its `parameters` by
/// name: what its passes are prepared from.
pub struct H2ShaderTemplate<'a> {
    /// The template's defaults, where it names one that reads.
    pub template: Option<Arc<H2TemplateDefaults>>,
    /// The shader's `parameters`, by name.
    pub parameters: HashMap<String, TagStruct<'a>>,
}

impl<'a> H2ShaderTemplate<'a> {
    /// `root`'s template (through `templates`) and parameters.
    pub fn read(
        reader: &TagLoader,
        root: TagStruct<'a>,
        templates: &mut HashMap<String, Option<Arc<H2TemplateDefaults>>>,
    ) -> Self {
        let template = root
            .read_tag_ref_path("template")
            .filter(|path| !path.is_empty())
            .and_then(|path| cached_h2_template(reader, &path, templates));
        Self { template, parameters: h2_shader_parameters(root) }
    }

    /// The bitmap a parameter names, else its template's default; none
    /// where neither names one.
    pub fn bitmap(&self, name: &str) -> Option<String> {
        self.parameters
            .get(name)
            .and_then(|parameter| parameter.read_tag_ref_path("bitmap"))
            .filter(|path| !path.is_empty())
            .or_else(|| {
                let defaults = self.template.as_ref()?.parameters.get(name)?;
                Some(defaults.default_bitmap.clone()).filter(|path| !path.is_empty())
            })
    }
}

/// A Halo 2 `shader` as its passes are prepared from it.
pub struct H2ShaderDescription<'a> {
    /// Its template and parameters.
    pub source: H2ShaderTemplate<'a>,
    /// The slot maps it binds, with its detail composition and alpha test.
    pub textures: MaterialTextures,
    /// Whether it has a specular type: the game skips the specular pass
    /// for a shader with none.
    pub has_specular: bool,
    /// Its active camo, unless flagged `no active camo`: the bump map the
    /// camo layer reads, where the shader or its template names one.
    pub active_camo: Option<Option<String>>,
    /// The template's path as the shader stores it.
    pub template_path: String,
}

/// Halo 2's `shader` names its bitmaps in a `parameters` block, by the same
/// names Halo 3's render methods use (`base_map` 1,161 of the 1,637 shaders
/// halo2_mcc render_models use, `bump_map` 917, `detail_map` 528). What a
/// shader leaves out, its template's `categories[]/parameters[]` defaults:
/// `gray_50_percent` for `base_map`, `default_detail` at scale 16 for
/// `detail_map`, as the game does.
pub fn describe_h2_shader<'a>(
    reader: &TagLoader,
    root: TagStruct<'a>,
    caches: &mut DescriptionCaches,
) -> H2ShaderDescription<'a> {
    let source = H2ShaderTemplate::read(reader, root, &mut caches.h2_templates);
    let template = &source.template;
    let mut textures = MaterialTextures {
        // Halo 2 combines on the stored values, as every pre-sRGB engine did.
        detail: DetailComposition {
            function: DetailFunction::BiasedMultiply,
            ..Default::default()
        },
        ..Default::default()
    };
    for (slot, name) in SLOT_PARAMETERS {
        let authored = source.parameters.get(name);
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
        textures.set(slot, cached_bitmap(reader, &binding, &mut caches.bitmaps));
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
    let has_specular = !root
        .field("specular type")
        .is_some_and(|field| field.enum_is("none"));
    let active_camo = (!has_flag(root, "flags", "no active camo")).then(|| source.bitmap(ACTIVE_CAMO_BUMP_MAP));
    H2ShaderDescription {
        source,
        textures,
        has_specular,
        active_camo,
        template_path: root.read_tag_ref_path("template").unwrap_or_default(),
    }
}
