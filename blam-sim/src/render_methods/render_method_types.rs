//! A gen3 material as a description (Ares `render_methods/render_method_types.h`,
//! `c_render_method_shader`): its uniform values and textures, the dialect it
//! is lit in with what only Halo 4's carry, the lod-bias values a Reach
//! material keeps, and the shield impact settings an object's materials read.
//! The passes a renderer binds them to are the renderer's.

use std::sync::Arc;

use blam_tags::render_method::dialect::RenderMethodDialect;
use crate::bitmaps::bitmap_images::{Image, ImageTexels, Sampler};
use crate::tag_files::extension::Extension;
use crate::tag_files::tag_loader::TagLoader;
use crate::bitmaps::bitmap_images::{Gen3Bitmap, read_gen3_bitmap};
use blam_tags::TagStruct;
use blam_tags::bitmap::SamplerKind;
use blam_tags::render_method::{ParameterSource, RenderMethod, RenderMethodDefinition, ResolvedRenderMethod, ResolvedValue};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Gen3Value {
    Floats([f32; 4]),
    Integer(i32),
    /// A `float4[n]` uniform, as Halo 4's `ps_material_shader_transforms`.
    FloatArray(Vec<[f32; 4]>),
}

#[derive(Debug)]
pub struct Gen3Texture {
    pub uniform: String,
    pub image: Arc<Image>,
    pub texels: ImageTexels,
    /// The levels past `image`, as the bitmap stores them (none for one
    /// built without mips); `None` to generate them.
    pub mips: Option<Arc<[Image]>>,
    /// What the tag asks of the sampler; none for the engine's own textures.
    pub sampler: Option<Sampler>,
    /// The bitmap's other images, in order with `image` standing at its index,
    /// for a `FrameIndex` animation to choose among. Empty without one.
    pub frames: Vec<Arc<Image>>,
    /// The sampler's LOD bias (`<uniform>_lod_bias`); [`crate::bitmaps::bitmap_images::LodBias::NONE`] but
    /// for Halo 4, H2AMP and Reach materials.
    pub lod_bias: crate::bitmaps::bitmap_images::LodBias,
}

impl Gen3Texture {
    /// One of the engine's own textures: `image` as it is, linear, its mips
    /// generated, no sampler asked for and no frames.
    #[cfg(any(test, feature = "test-support"))]
    pub fn plain(uniform: impl Into<String>, image: Arc<Image>) -> Self {
        Self::sampled(uniform, image, ImageTexels::Linear, None, None)
    }

    /// A texture without frames to choose among.
    pub fn sampled(
        uniform: impl Into<String>,
        image: Arc<Image>,
        texels: ImageTexels,
        mips: Option<Arc<[Image]>>,
        sampler: Option<Sampler>,
    ) -> Self {
        Self {
            uniform: uniform.into(),
            image,
            texels,
            mips,
            sampler,
            frames: Vec::new(),
            lod_bias: crate::bitmaps::bitmap_images::LodBias::NONE,
        }
    }
}

/// A material's dialect, with what only Halo 4's carry: its per-draw
/// functions and hologram rig, as the game's own extension.
#[derive(Debug)]
pub enum Gen3MaterialDialect {
    Halo3,
    Reach,
    Halo4(Arc<dyn Gen3MaterialExtension>),
}

/// What a game's materials carry past the shared ones, as the shared
/// pipeline reads it. [`Extension`] reads it back as the game's own type, on
/// the `dyn` value rather than the `Arc` that holds it.
pub trait Gen3MaterialExtension: Extension {
    /// Whether it changes on the clock alone.
    fn moves(&self) -> bool;
    /// Every object function its own draws read.
    fn inputs(&self) -> Vec<&str>;
    /// Every object function what draws after it reads.
    fn after_inputs(&self) -> Vec<&str>;
}

impl From<RenderMethodDialect> for Gen3MaterialDialect {
    fn from(dialect: RenderMethodDialect) -> Self {
        match dialect {
            RenderMethodDialect::Halo3 => Self::Halo3,
            RenderMethodDialect::Reach => Self::Reach,
        }
    }
}

/// The sampler a pass reads the scene behind it through.
pub const SCENE_LDR_TEXTURE: &str = "GlobalTexture_scene_ldr_texture";

/// Uniform values by name. Ordered only so the loader's snapshot prints them
/// the same every run; everything here looks them up.
pub type Gen3Values = std::collections::BTreeMap<String, Gen3Value>;

/// The block member a translated pixel stage reads a texture's sampler LOD
/// bias from: `<texture>_lod_bias` (`TranslateOptions::lod_bias`).
pub const LOD_BIAS_SUFFIX: &str = "_lod_bias";

/// Where a Reach material keeps a texture's LOD bias mode in its values:
/// `<uniform>_lod_bias#mode` → `(mode, by height)`, which no block member is
/// named, so only the bias writers read it (they take it at the view's
/// height, [`LodBias::at`](crate::bitmaps::bitmap_images::LodBias::at)).
const LOD_BIAS_MODE: &str = "#mode";

/// Keep `bias` for the texture `uniform` in `values` ([`LOD_BIAS_MODE`]).
pub fn keep_lod_bias(values: &mut Gen3Values, uniform: &str, bias: crate::bitmaps::bitmap_images::LodBias) {
    values.insert(format!("{uniform}{LOD_BIAS_SUFFIX}{LOD_BIAS_MODE}"), Gen3Value::Floats([f32::from(bias.mode), f32::from(u8::from(bias.by_height)), 0.0, 0.0]));
}

/// The bias kept for the block member `member` (`<uniform>_lod_bias`).
pub fn kept_lod_bias(values: &Gen3Values, member: &str) -> Option<crate::bitmaps::bitmap_images::LodBias> {
    match values.get(&format!("{member}{LOD_BIAS_MODE}"))? {
        Gen3Value::Floats([mode, by_height, ..]) => Some(crate::bitmaps::bitmap_images::LodBias { mode: *mode as u8, by_height: *by_height != 0.0 }),
        _ => None,
    }
}

/// Every bias kept in `values`, by texture uniform.
pub fn kept_lod_biases(values: &Gen3Values) -> Vec<(String, crate::bitmaps::bitmap_images::LodBias)> {
    values
        .keys()
        .filter_map(|key| {
            let member = key.strip_suffix(LOD_BIAS_MODE)?;
            let uniform = member.strip_suffix(LOD_BIAS_SUFFIX)?;
            Some((uniform.to_owned(), kept_lod_bias(values, member)?))
        })
        .collect()
}

/// `values` with each texture's `<uniform>_lod_bias` (its
/// [`Gen3Texture::lod_bias`] at no height: Halo 4 and H2AMP biases do not
/// follow the window), for a material whose passes take
/// `TranslateOptions::lod_bias` and whose writers read its values by name.
pub fn insert_lod_biases(values: &mut Gen3Values, textures: &[Gen3Texture]) {
    for texture in textures {
        values.insert(format!("{}{LOD_BIAS_SUFFIX}", texture.uniform), Gen3Value::Floats([texture.lod_bias.at(0), 0.0, 0.0, 0.0]));
    }
}

/// The settings `shield_impact.hlsl` runs on.
#[derive(Debug)]
pub struct Gen3Shield {
    pub settings: Arc<Gen3ShieldSettings>,
}

/// What one Halo 3 or ODST object's render info gives its shield impact
/// (Ares `visibility_render_objects.cpp` 485-509, `render_objects.cpp`
/// 790-793, 919-922, 1848): whether it is a unit (`_object_mask_unit`:
/// biped, vehicle or giant), whose shield readings alone are kept, whether its
/// own model sets `has shield impact effect`, and its model's `shield impact
/// parameter override`, if any.
#[derive(Debug, Clone, Default)]
pub struct Gen3ObjectShield {
    pub object: u8,
    pub unit: bool,
    pub impact_effect: bool,
    pub settings: Option<Arc<Gen3ShieldSettings>>,
    /// Its bounding sphere, which the shield impact reads as `bound_sphere`;
    /// none for what is no object tag (a `.model` opened alone).
    pub bound: Option<Gen3BoundSphere>,
}

/// An object's bounding sphere at rest, as
/// `object_compute_bounding_sphere_recursive` (halo3.dll 0x1807E47B0; Ares
/// `objects/objects.cpp` 9663-9713) makes it: the definition's `bounding
/// offset` through node 0's matrix, and its `bounding radius` (the preview's
/// objects are unscaled). `center` is in the preview's rest space, carried by
/// `node`, which the pose moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gen3BoundSphere {
    pub center: [f32; 3],
    pub node: usize,
    pub radius: f32,
}

impl Gen3BoundSphere {
    /// `object`'s sphere, its node 0 placed by `frame` (the object's own
    /// rest space for the opened object, where attaching puts it for an
    /// attached one).
    pub fn read(
        object: &blam_tags::TagFile,
        frame: &dyn Fn(
            &crate::models::render_model_markers::RenderModelPreviewMarker,
        ) -> (crate::objects::object_markers::MarkerFrame, usize),
    ) -> Option<Self> {
        let fields = crate::tag_files::tag_fields::object_struct(object)?;
        let offset = fields.read_point3d("bounding offset");
        let origin = crate::models::render_model_markers::RenderModelPreviewMarker {
            name: String::new(),
            node_index: 0,
            position: [offset.x, offset.y, offset.z],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            scale: 1.0,
            only_under: None,
        };
        let (place, node) = frame(&origin);
        Some(Self {
            center: place.position,
            node,
            radius: fields.read_real("bounding radius").unwrap_or(0.0),
        })
    }
}

impl Gen3ObjectShield {
    /// `object`'s, from its tag and its `.model`: `group` is the object
    /// tag's group, `override_settings` its model's override as read.
    pub fn read(
        object: u8,
        group: [u8; 4],
        model: Option<blam_tags::TagStruct<'_>>,
        override_settings: Option<Arc<Gen3ShieldSettings>>,
        bound: Option<Gen3BoundSphere>,
    ) -> Self {
        Self {
            object,
            unit: matches!(&group, b"bipd" | b"vehi" | b"gint"),
            impact_effect: model.is_some_and(|model| {
                crate::tag_files::tag_fields::has_flag(
                    model,
                    "flags",
                    "has shield impact effect",
                )
            }),
            settings: override_settings,
            bound,
        }
    }
}

/// A `shield_impact` tag, as constants and its two noise maps by uniform suffix.
#[derive(Debug)]
pub struct Gen3ShieldSettings {
    pub procedural: bool,
    pub values: Gen3Values,
    pub textures: Vec<Gen3Texture>,
}

/// A gen3 render method definition read by `loader`'s game's dialect
/// (`render_method_definition` laid out as its tool lays it).
pub fn read_gen3_definition(loader: &TagLoader, path: &str) -> Option<blam_tags::render_method::RenderMethodDefinition> {
    let tag = loader.load(path, "render_method_definition", *b"rmdf").ok()?;
    blam_tags::render_method::RenderMethodDefinition::read(tag.root(), path, loader.rules().render_method_dialect)
}

/// `c_render_method_shader::version_update`, which Reach runs on every
/// `shader` it loads: older tags' options and parameters as the game draws
/// them. Old Spartan helmets keep a `misc` option that would otherwise turn
/// every map on them by a radian.
pub fn shader_version_update(
    method: &mut RenderMethod,
    definition: &RenderMethodDefinition,
) {
    if method.class == blam_tags::render_method::RenderMethodClass::Shader {
        method.version_update(definition);
    }
    // Reach's load postprocess (`sub_140B32C00` → `sub_140B33B60(method,
    // 1)`, MCC Reach Sapien) then splits `specular_color_by_angle` into
    // the tints and steepness the pixel shader reads (REACH-MISSING:
    // forge_halo's far sea took the option defaults, white and mid grey,
    // and glared).
    method.specular_color_by_angle_to_components(definition);
}

/// The template a Reach shader names as its `reference`, which Reach's tool
/// (`postprocess_as_child`, 0x141166270) lays under it before the bake. A
/// shader naming itself has none, as tool refuses it.
pub fn reference_shader(
    loader: &TagLoader,
    method: &RenderMethod,
    own_path: &str,
    definition: &RenderMethodDefinition,
    cache: &mut HashMap<String, Option<Arc<RenderMethod>>>,
) -> Option<Arc<RenderMethod>> {
    let (group, path) = method.reference.as_ref()?;
    if path.eq_ignore_ascii_case(own_path) {
        return None;
    }
    cache
        .entry(path.to_ascii_lowercase())
        .or_insert_with(|| {
            let extension = blam_tags::paths::group_tag_to_extension(*group)?;
            let tag = loader.load(path, extension, group.to_be_bytes()).ok()?;
            let mut reference = RenderMethod::from_tag(&tag).ok()?;
            shader_version_update(&mut reference, definition);
            Some(Arc::new(reference))
        })
        .clone()
}

/// A render method held inside another tag, resolved as the bake would.
pub fn resolve_embedded_method(
    loader: &TagLoader,
    shader: TagStruct<'_>,
) -> Option<ResolvedRenderMethod> {
    let mut method = RenderMethod::from_struct(&shader).ok()?;
    let definition = loader.render_method_definition(&method.definition_path)?;
    if loader.rules().reference_shaders {
        // The same definition brings a reference shader up the same way, so
        // the load keeps what each definition's methods read.
        let mut cache = loader.embedded_reference_shaders(&method.definition_path);
        let reference = reference_shader(loader, &method, "", &definition, &mut cache);
        drop(cache);
        method.apply_reference_shader(&definition, reference.as_deref());
    }
    let resolved = ResolvedRenderMethod::resolve(&method, &definition, |option_path| {
        loader
            .render_method_option(option_path)
            .map(|option| (*option).clone())
    });
    Some(resolved)
}

/// A map of a resolved method, with the sampler the bake gave it: the option's
/// default wherever the shader's `bitmap flags` claim no field of it.
pub fn read_resolved_map(
    loader: &TagLoader,
    resolved: &ResolvedRenderMethod,
    name: &str,
) -> Option<(Gen3Bitmap, Sampler)> {
    let ParameterSource::Inline(ResolvedValue::Bitmap(binding)) = &resolved.find(name)?.source
    else {
        return None;
    };
    let bitmap = read_gen3_bitmap(
        loader,
        &binding.bitmap_path,
        binding.bitmap_index,
        SamplerKind::Texture2D,
    )?;
    let sampler = Sampler {
        address: [binding.address_mode_x, binding.address_mode_y],
        filter: binding.filter_mode,
        mips: [None; 2],
    }
    .sampled_by(loader.game());
    Some((bitmap, sampler))
}

