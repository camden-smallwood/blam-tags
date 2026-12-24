//! Halo 2's structure draw list: every cluster and instance part with its
//! shader's render layers, lightmap mode and image, the per-layer state
//! sort, and the transparent sort (MCC `halo2_tag_test.exe`,
//! `render\render_submit.cpp`, `render\render_primitive.cpp`,
//! `rasterizer\rasterizer_transparent_geometry.cpp`). No Ares counterpart.
//!
//! - A part draws when its `type` is neither 0 (not drawn) nor 5 (lightmap
//!   only) (M `0x5DA040`). Its shader is `sbsp.materials[part.material]`.
//! - `render_submit_visible_section_part` (M `0x6BD5D0`): the shader's
//!   template gives the render layers of its passes
//!   ([`Halo2Shader::available_layers`]; the tag's `layer` enum → render
//!   layer by `shader_template_layer_to_render_layer` M `0x6C4020`, 2-h2
//!   §12); any layer other than 15 puts one primitive on list 0 with all its
//!   layers; layer 15 makes a sorted transparent node instead.
//! - `render_layer_draw` (M `0x6CF780`, comparator `rendered_geometry_compare`
//!   M `0x6CFEC0`): one entry per primitive and pass of the layer, sorted by
//!   pass implementation, shader, geometry kind, vertex classification;
//!   depth is the z-buffer's.
//! - Lightmap mode (`render_visible_section_get_lightmap_mode` M `0x6C2830`):
//!   with lightmaps, every cluster 0 (per-pixel), an instance 0 for its
//!   per-pixel policies, 1 for per-vertex with a bucket; everything else, and
//!   everything without lightmaps, 3 (default lighting). Layer 3's
//!   implementation is the mode ([`H2LightmapMode::layer`]).
//! - Transparent nodes (M `0x934300`, comparator M `0x9336F0`; MCC Sapien
//!   `0xA70520`, `0xA6F910`): sort layer from the shader's flags (`water` +
//!   `sort first` 0, `water` 1, `sort first` 2, else 3); `z = −dot(center −
//!   camera, forward)` less an object part's `sort order` offset (Sapien
//!   `0x82C500`: part `position` for clusters, the instance's world center
//!   for instances, a skinning matrix's origin for objects); an optional
//!   plane from `sbsp.transparent planes` by (cluster or instance
//!   definition, part × 2 + is instance), an instance's placed by it;
//!   [`transparent_order`] sorts them.
//!
//! `[inferred]`: other layers' implementation (`rasterizer_shader_get_
//! implementation_index` not read) is 0.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::RealPlane3d;
use blam_tags::render_model::{GeometryPartType, RenderMeshPart};
use blam_tags::{TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_method_definitions_halo2::Halo2Shader;
use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapRecordKind};
use crate::scenario::scenario_zone_state::LoadedBsp;
use crate::structures::structures::StructureBspModel;
use crate::tag_files::Tags;

/// The number of render layers (`k_number_of_render_layers`).
pub const RENDER_LAYERS: usize = 25;
/// Render layer 3, `lightmap (indirect)`.
pub const LAYER_LIGHTMAP: u8 = 3;
/// Render layer 15, `transparent`.
pub const LAYER_TRANSPARENT: u8 = 15;
/// The transparent list's last sort layer: a shader's with neither `water`
/// nor `sort first`, and that of every node no shader makes (the particles,
/// light volumes and hologram groups: MCC Sapien `0x7D0FA0`, `0x820F70`,
/// `0x81FF80`).
pub const LAST_SORT_LAYER: u8 = 3;
/// How many nodes the transparent list holds (M `0x934300`): those after
/// them do not draw.
pub const TRANSPARENT_NODES: usize = 1024;

/// `shader_template_layer_to_render_layer` (M `0x6C4020`, 2-h2 §12), by the
/// tag enum's option name.
pub fn render_layer_of(tag_layer: &str) -> Option<u8> {
    Some(match tag_layer.to_ascii_lowercase().as_str() {
        "texaccum" => 1,
        "environment map" => 8,
        "self-illumination" => 7,
        "overlay" => 2,
        "transparent" => 15,
        "lightmap (indirect)" => 3,
        "diffuse" => 12,
        "specular" => 13,
        "shadow generate" => 10,
        "shadow apply" => 11,
        "bloom" => 17,
        "fog" => 16,
        "sh prt" => 5,
        "active camo" => 18,
        "water edge blend" => 6,
        "decal" => 20,
        "active camo stencil modulate" => 19,
        "hologram" => 21,
        "light albedo" => 14,
        _ => return None,
    })
}

/// A shader the structure draws: what its material names, and the finished
/// shader, which is the engine's `shaders\invalid` where that one is not there.
#[derive(Debug, Clone)]
pub struct Halo2LevelShader {
    pub tag: TagReference,
    pub shader: Arc<Halo2Shader>,
}

/// The transparent sort layer a shader's flags give its parts (M `0x6BD3F0`).
pub fn shader_sort_layer(shader: TagStruct<'_>) -> u8 {
    match (shader.has_flag("flags", "water"), shader.has_flag("flags", "sort first")) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => LAST_SORT_LAYER,
    }
}

/// Whose section a part belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    Cluster(u16),
    Instance(u16),
}

/// One drawable part of the structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionPartDraw {
    pub kind: SectionKind,
    /// The mesh in [`LoadedBsp::geometry`], and which of its one piece's
    /// parts.
    pub mesh: u16,
    pub part: u16,
    pub material: u16,
    /// An index into the list [`section_part_draws`] adds to; `None` for a part
    /// whose shader could not be made, which draws nothing.
    pub shader: Option<u32>,
    /// 0 per-pixel, 1 per-vertex, 3 default lighting.
    pub lightmap_mode: u8,
    /// `cluster/instance render info[i].bitmap index`; `None` binds
    /// `rasterizer\default_2d`.
    pub lightmap_image: Option<u16>,
    /// `instance bucket refs[i]`: bucket, first section offset.
    pub bucket: Option<(u16, u16)>,
    /// 0 world (clusters), 1 rigid (instances).
    pub classification: u8,
    /// The transparent sort center, in the mesh's space (a cluster's is the
    /// world's; an instance places its own, MCC Sapien `0x5C4710`).
    pub center: [f32; 3],
    /// The `transparent planes` plane, in the mesh's space.
    pub transparent_plane: Option<RealPlane3d>,
}

/// `transparent planes`: `(section, part field) → plane`.
pub fn read_transparent_planes(root: &TagStruct<'_>) -> HashMap<(i16, i16), RealPlane3d> {
    root.field("transparent planes")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| ((e.read_int_any("section index").unwrap_or(-1) as i16, e.read_int_any("part index").unwrap_or(-1) as i16), e.read_plane3d("plane")))
                .collect()
        })
        .unwrap_or_default()
}

/// Every drawable part of one BSP, clusters first then instances, each in
/// part order. A shader is made once and goes to the end of `shaders`; one
/// that an earlier BSP of the level put there is taken again.
pub fn section_part_draws(tags: &Tags, bsp: &LoadedBsp, shaders: &mut Vec<Halo2LevelShader>, planes: &HashMap<(i16, i16), RealPlane3d>) -> Vec<SectionPartDraw> {
    let mut by_material: HashMap<u16, Option<u32>> = HashMap::new();
    let mut shader = |material: u16| {
        *by_material.entry(material).or_insert_with(|| {
            let tag = bsp.structure.materials.get(usize::from(material)).filter(|tag| !tag.path.is_empty())?;
            level_shader(tags, tag, shaders)
        })
    };
    let parts = |mesh: u16| {
        let piece = bsp.geometry.mesh(usize::from(mesh))?.pieces.first()?;
        Some((&*piece.parts, &*piece.part_numbers))
    };
    part_draws(&bsp.structure, bsp.lightmap.as_deref(), planes, parts, &mut shader)
}

/// The place of the shader `tag` in `shaders`, where it is put on first use.
/// What could not be made is noted by [`surface_shader`].
fn level_shader(tags: &Tags, tag: &TagReference, shaders: &mut Vec<Halo2LevelShader>) -> Option<u32> {
    if let Some(at) = shaders.iter().position(|known| known.tag.path.eq_ignore_ascii_case(&tag.path)) {
        return Some(at as u32);
    }
    match surface_shader(tags, Some(TagReferenceAt { group: tag.group?, name: &tag.path })) {
        SurfaceShader::Halo2(shader) => {
            shaders.push(Halo2LevelShader { tag: tag.clone(), shader });
            Some(shaders.len() as u32 - 1)
        }
        SurfaceShader::Method(_) | SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Failed { .. } => None,
    }
}

/// [`section_part_draws`] over what it reads of the tags: `parts` gives a
/// mesh's drawn parts and their numbers in the tag, `shader` a material's place
/// in the level's list.
fn part_draws<'a>(
    structure: &StructureBspModel,
    lightmap: Option<&LightmapBsp>,
    planes: &HashMap<(i16, i16), RealPlane3d>,
    parts: impl Fn(u16) -> Option<(&'a [RenderMeshPart], &'a [u16])>,
    shader: &mut dyn FnMut(u16) -> Option<u32>,
) -> Vec<SectionPartDraw> {
    let mut out = Vec::new();
    let image = |index: Option<i16>| index.and_then(|index| u16::try_from(index).ok());
    // `definition`: an instance's, with its bounding sphere's center.
    let mut add = |kind: SectionKind, mesh: u16, lightmap_mode: u8, lightmap_image: Option<u16>, bucket: Option<(u16, u16)>, definition: Option<(u16, [f32; 3])>| {
        let Some((parts, numbers)) = parts(mesh) else { return };
        let section = match kind {
            SectionKind::Cluster(cluster) => cluster,
            SectionKind::Instance(instance) => definition.map_or(instance, |(index, _)| index),
        };
        for (at, (part, number)) in parts.iter().zip(numbers).enumerate() {
            if matches!(part.part_type, GeometryPartType::OpaqueNotDrawn | GeometryPartType::LightmapOnly) {
                continue;
            }
            // Every part of an instance sorts from the instance's center.
            let center = match definition {
                Some((_, center)) => center,
                None => part.sort_position.as_ref().map_or([0.0; 3], |s| [s.position.x, s.position.y, s.position.z]),
            };
            let plane = i16::try_from(*number).ok().and_then(|number| number.checked_mul(2)).map(|part| (section as i16, part | i16::from(definition.is_some())));
            out.push(SectionPartDraw {
                kind,
                mesh,
                part: at as u16,
                material: part.material_index,
                shader: shader(part.material_index),
                lightmap_mode,
                lightmap_image,
                bucket,
                classification: u8::from(matches!(kind, SectionKind::Instance(_))),
                center,
                transparent_plane: plane.and_then(|plane| planes.get(&plane)).copied(),
            });
        }
    };
    for (at, cluster) in structure.clusters.iter().enumerate() {
        let Some(mesh) = cluster.mesh else { continue };
        let record = lightmap.and_then(|lightmap| lightmap.clusters.get(at)).filter(|record| record.kind == LightmapRecordKind::PerPixel);
        let (mode, page) = match record {
            Some(record) => (0, image(record.bitmap_index)),
            None => (3, None),
        };
        add(SectionKind::Cluster(at as u16), mesh, mode, page, None, None);
    }
    for (at, instance) in structure.instances.iter().enumerate() {
        let Some((index, definition)) = instance.definition.and_then(|index| Some((index, structure.definitions.get(usize::from(index))?))) else { continue };
        let Some(mesh) = definition.mesh else { continue };
        let record = lightmap.and_then(|lightmap| lightmap.instances.get(at));
        let (mode, page, bucket) = match record.map(|record| record.kind) {
            Some(LightmapRecordKind::PerPixel) => (0, image(record.and_then(|record| record.bitmap_index)), None),
            Some(LightmapRecordKind::PerVertex) => (1, None, record.and_then(|record| record.bucket)),
            _ => (3, None, None),
        };
        // The instance's center (+60) is its definition's bounding sphere
        // center through its transform.
        let center = definition.bounding_sphere_center;
        add(SectionKind::Instance(at as u16), mesh, mode, page, bucket, Some((index, [center.x, center.y, center.z])));
    }
    out
}

/// The pass implementation a draw uses in `layer`: the lightmap mode in
/// layer 3, else 0 `[inferred]`.
pub fn implementation(draw: &SectionPartDraw, layer: u8) -> u8 {
    if layer == LAYER_LIGHTMAP { draw.lightmap_mode } else { 0 }
}

/// One entry of a layer's sorted list: a draw and its pass's place in the
/// template ([`Dx9Pass::place`]).
///
/// [`Dx9Pass::place`]: crate::render_methods::render_method_definitions_halo2::Dx9Pass::place
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerEntry {
    pub draw: u32,
    pub pass: u16,
}

/// `render_layer_draw`'s list for `layer` over the draws `visible` keeps
/// (opaque primitives only: transparent nodes draw in
/// [`transparent_order`]), sorted by pass and implementation, shader,
/// geometry kind (cluster before instance), classification; ties keep
/// submission order. At the highest detail.
pub fn layer_list(draws: &[SectionPartDraw], shaders: &[Halo2LevelShader], layer: u8, visible: &dyn Fn(&SectionPartDraw) -> bool) -> Vec<LayerEntry> {
    let mut entries: Vec<(LayerEntry, String, u8, u32, u8, u8)> = Vec::new();
    for (at, draw) in draws.iter().enumerate() {
        if !visible(draw) {
            continue;
        }
        let Some((index, shader)) = draw.shader.and_then(|index| Some((index, &shaders.get(index as usize)?.shader))) else { continue };
        if !shader.opaque_layers() {
            continue;
        }
        // Layer 3 is one of four here, by the draw's lightmap mode.
        let drawn = if layer == LAYER_LIGHTMAP {
            Some(H2LightmapMode::from_mode(draw.lightmap_mode).layer())
        } else {
            Dx9Layer::ALL.into_iter().find(|drawn| render_layer_of(drawn.tag_name()) == Some(layer))
        };
        let Some((drawn, level)) = drawn.zip(shader.levels.first()) else { continue };
        for pass in &level.layers[drawn as usize] {
            let kind = u8::from(matches!(draw.kind, SectionKind::Instance(_)));
            let entry = LayerEntry { draw: at as u32, pass: pass.place };
            entries.push((entry, pass.path.to_ascii_lowercase(), implementation(draw, layer), index, kind, draw.classification));
        }
    }
    entries.sort_by(|a, b| (&a.1, a.2, a.3, a.4, a.5).cmp(&(&b.1, b.2, b.3, b.4, b.5)));
    entries.into_iter().map(|entry| entry.0).collect()
}

/// A node of the transparent list, as its sort reads it: one part, its
/// passes together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransparentNode {
    /// [`shader_sort_layer`], or [`LAST_SORT_LAYER`].
    pub layer: u8,
    /// `−dot(center − camera, forward)` less the part's offset: smaller is
    /// farther.
    pub z: f32,
    /// World space, as the plane is.
    pub center: [f32; 3],
    pub plane: Option<RealPlane3d>,
}

impl TransparentNode {
    /// Whether it draws after `other` (M `0x9336F0`, MCC Sapien `0xA6F910`).
    /// Its own plane decides where it has one: after what lies across the
    /// plane from the camera. Then `other`'s plane: after it on the camera's
    /// side. This is no order over the list (two nodes can each draw after
    /// the other), so [`sort_nodes`] takes the game's own steps.
    fn draws_after(&self, other: &Self, camera: [f32; 3]) -> bool {
        let in_front = |plane: &RealPlane3d, point: [f32; 3]| plane.d <= plane.i * point[0] + plane.j * point[1] + plane.k * point[2];
        if self.layer != other.layer {
            return self.layer > other.layer;
        }
        if let Some(plane) = &self.plane {
            return in_front(plane, camera) != in_front(plane, other.center);
        }
        if let Some(plane) = &other.plane {
            return in_front(plane, camera) == in_front(plane, self.center);
        }
        self.z > other.z
    }
}

/// The game's sort of the list (MCC Sapien `0x5F9A80`): a quicksort on the
/// middle entry, and a selection sort at eight entries or fewer. It is not
/// stable, and nodes with planes come out by the steps it takes.
fn sort_nodes(list: &mut [usize], after: impl Fn(usize, usize) -> bool) {
    let mut ranges = Vec::new();
    if let Some(last) = list.len().checked_sub(1) {
        ranges.push((0, last));
    }
    while let Some((lo, hi)) = ranges.pop() {
        if hi - lo < 8 {
            for end in (lo + 1..=hi).rev() {
                let mut latest = lo;
                for at in lo + 1..=end {
                    if after(list[at], list[latest]) {
                        latest = at;
                    }
                }
                list.swap(latest, end);
            }
            continue;
        }
        list.swap(lo + (hi - lo).div_ceil(2), lo);
        let (mut up, mut down) = (lo, hi + 1);
        loop {
            up += 1;
            while up <= hi && !after(list[up], list[lo]) {
                up += 1;
            }
            down -= 1;
            while down > lo && !after(list[lo], list[down]) {
                down -= 1;
            }
            if down < up {
                break;
            }
            list.swap(up, down);
        }
        list.swap(lo, down);
        if lo + 1 < down {
            ranges.push((lo, down - 1));
        }
        if up < hi {
            ranges.push((up, hi));
        }
    }
}

/// The order the transparent `nodes` draw in, seen from `camera`: indices
/// into them, given in submission order.
pub fn transparent_order(nodes: &[TransparentNode], camera: [f32; 3]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..nodes.len().min(TRANSPARENT_NODES)).collect();
    sort_nodes(&mut order, |a, b| nodes[a].draws_after(&nodes[b], camera));
    order
}

/// A part's lightmap mode: render layer 3's implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2LightmapMode {
    PerPixel,
    PerVertex,
    /// An object's own lighting record (`lightmap_dynamic_*`).
    Dynamic,
    /// No lightmap: the structure's NULL record, or the fallback.
    Default,
}

impl H2LightmapMode {
    /// From the engine's mode number (`SectionPartDraw::lightmap_mode`).
    pub fn from_mode(mode: u8) -> Self {
        match mode {
            0 => Self::PerPixel,
            1 => Self::PerVertex,
            2 => Self::Dynamic,
            _ => Self::Default,
        }
    }

    /// The implementation it draws on layer 3.
    pub fn implementation(self) -> usize {
        match self {
            Self::PerPixel => 0,
            Self::PerVertex => 1,
            Self::Dynamic => 2,
            Self::Default => 3,
        }
    }

    /// The layer of a [`Halo2Shader`] that holds that implementation.
    pub fn layer(self) -> Dx9Layer {
        match self {
            Self::PerPixel => Dx9Layer::LightmapPerPixel,
            Self::PerVertex => Dx9Layer::LightmapPerVertex,
            Self::Dynamic => Dx9Layer::ObjectLightmap,
            Self::Default => Dx9Layer::Lightmap,
        }
    }
}

/// What a resolve is for: which layers it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2LevelUse {
    /// A cluster's or an instance's part: the opaque layers and the
    /// transparent one. [`Dx9Layer::Lightmap`] stands for the lightmap layer
    /// of the part's own mode ([`H2LightmapMode::layer`]).
    Structure,
    /// An object: the lightmap layer at `Dx9Layer::ObjectLightmap`.
    Object,
    /// A sky's part: render layer 15 alone (1-h2-level §4.3).
    Sky,
    /// A model's `hologram shader` laid over every section of an object in
    /// a hologram group: its template layer `hologram` alone,
    /// which only `render_hologram_group` draws (render layer 21).
    Hologram,
    /// A part a dynamic light reaches (`rasterizer_render_light` M
    /// `0x6B9840`): render layer 12 (`lightaccum diffuse`, template layer
    /// `diffuse`) of the light's `diffuse contrast` (0 default, 1 high, 2
    /// low, 3 very low), at a sphere light's implementation. Layer 13
    /// (specular) is never drawn for a sphere outside a cinematic
    /// (`rasterizer_light_begin` M `0x947870` zeroes its color). Layer 14
    /// (`lightaccum albedo`, template layer `light albedo`, into the
    /// texaccum target) comes first.
    Light { contrast: u8 },
}

impl H2LevelUse {
    /// The layers drawn, in `render_scene`'s order. The opaque flush
    /// (MCC Sapien `0x82E860`) draws render layer 20 (`decal`) between the
    /// environment map and self-illumination.
    pub fn layers(self) -> &'static [Dx9Layer] {
        match self {
            Self::Structure => &[
                Dx9Layer::Texaccum,
                Dx9Layer::LightAlbedo,
                Dx9Layer::Lightmap,
                Dx9Layer::Environment,
                Dx9Layer::Decal,
                Dx9Layer::SelfIllumination,
                Dx9Layer::Overlay,
                Dx9Layer::Bloom,
                Dx9Layer::Transparent,
            ],
            // `sh prt` (render layer 5) after the lightmap: a model with
            // `PRT info` draws its PRT template layer there
            // (`rasterizer_visible_section_render` M `0x949950` →
            // `prt_setup_draw` M `0x6CC030`).
            Self::Object => &[
                Dx9Layer::Texaccum,
                Dx9Layer::LightAlbedo,
                Dx9Layer::ObjectLightmap,
                Dx9Layer::Prt,
                Dx9Layer::Environment,
                Dx9Layer::Decal,
                Dx9Layer::SelfIllumination,
                Dx9Layer::Overlay,
                Dx9Layer::Bloom,
                Dx9Layer::Transparent,
            ],
            Self::Sky => &[Dx9Layer::Transparent],
            // `render_hologram_group`'s last layer (render layer 21).
            Self::Hologram => &[Dx9Layer::Hologram],
            Self::Light { contrast } => match contrast {
                1 => &[Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuseHigh],
                2 => &[Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuseLow],
                3 => &[Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuseVeryLow],
                _ => &[Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuse],
            },
        }
    }
}

/// Whether `vertex_shader` (a pass's reference) is a world lightmap stage,
/// and which: per-vertex or per-pixel.
pub fn world_lightmap_kind(vertex_shader: &str) -> Option<(bool, String)> {
    let leaf = vertex_shader.rsplit(['\\', '/']).next()?.to_ascii_lowercase();
    if let Some(rest) = leaf.strip_prefix("lightmap_perpixel") {
        return Some((false, format!("lightmap_dynamic{rest}")));
    }
    leaf.strip_prefix("lightmap_pervertex").map(|rest| (true, format!("lightmap_dynamic{rest}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_methods::render_method_definitions_halo2::{Dx9Pass, H2ShaderLighting, Halo2ShaderLevel};
    use blam_tags::{StoreId, TagFile, TagKey, TagName};

    fn draw(kind: SectionKind, shader: u32, center: [f32; 3]) -> SectionPartDraw {
        SectionPartDraw {
            kind,
            mesh: 0,
            part: 0,
            material: 0,
            shader: Some(shader),
            lightmap_mode: 0,
            lightmap_image: None,
            bucket: None,
            classification: u8::from(matches!(kind, SectionKind::Instance(_))),
            center,
            transparent_plane: None,
        }
    }

    /// A shader whose template draws `pass` in each of `layers`, in that order.
    fn shader(layers: &[(&str, Dx9Layer)], pass: &str) -> Halo2LevelShader {
        let mut level = Halo2ShaderLevel { max_pixels: f32::INFINITY, layers: std::array::from_fn(|_| Box::default()), available_layers: 0 };
        let mut available_layers = 0;
        for (place, (name, layer)) in layers.iter().enumerate() {
            available_layers |= 1 << render_layer_of(name).unwrap();
            level.layers[*layer as usize] = [Dx9Pass { path: pass.to_owned(), place: place as u16, ..Dx9Pass::default() }].into();
        }
        level.available_layers = available_layers;
        let store = StoreId::of(std::path::Path::new("test"), None, None);
        let shader = Halo2Shader {
            template: TagKey { store, group: u32::from_be_bytes(*b"stem"), name: TagName::new("template") },
            lighting: H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 },
            levels: [level].into(),
            flags: 0,
            group: u32::from_be_bytes(*b"shad"),
            sort_layer: LAST_SORT_LAYER,
            available_layers,
            missing: Box::default(),
        };
        Halo2LevelShader { tag: TagReference::default(), shader: Arc::new(shader) }
    }

    #[test]
    fn layer_table_maps_the_tag_enum() {
        assert_eq!(render_layer_of("texaccum"), Some(1));
        assert_eq!(render_layer_of("lightmap (indirect)"), Some(3));
        assert_eq!(render_layer_of("transparent"), Some(15));
        assert_eq!(render_layer_of("water edge blend"), Some(6));
        assert_eq!(render_layer_of("unknown"), None);
    }

    #[test]
    fn layer_list_sorts_by_pass_then_shader_then_kind() {
        let texaccum = ("texaccum", Dx9Layer::Texaccum);
        let lightmap = ("lightmap (indirect)", Dx9Layer::LightmapPerPixel);
        let transparent = ("transparent", Dx9Layer::Transparent);
        let shaders = [shader(&[texaccum, lightmap], "b"), shader(&[lightmap], "a"), shader(&[transparent], "t")];
        let draws = vec![
            draw(SectionKind::Instance(0), 0, [0.0; 3]),
            draw(SectionKind::Cluster(0), 0, [0.0; 3]),
            draw(SectionKind::Cluster(1), 1, [0.0; 3]),
            draw(SectionKind::Cluster(2), 2, [0.0; 3]),
        ];
        let l3 = layer_list(&draws, &shaders, 3, &|_| true);
        // Pass "a" first, then pass "b" with the cluster before the instance;
        // the transparent-only shader is not on list 0.
        assert_eq!(l3.iter().map(|e| e.draw).collect::<Vec<_>>(), vec![2, 1, 0]);
        let l1 = layer_list(&draws, &shaders, 1, &|_| true);
        assert_eq!(l1.iter().map(|e| e.draw).collect::<Vec<_>>(), vec![1, 0]);
        assert_eq!((l3[1].pass, l1[0].pass), (1, 0), "the pass's place in the template");
        // Without lightmaps the same parts draw the fourth implementation,
        // which these shaders don't have.
        let unlit: Vec<_> = draws.iter().map(|draw| SectionPartDraw { lightmap_mode: 3, ..*draw }).collect();
        assert!(layer_list(&unlit, &shaders, 3, &|_| true).is_empty());
    }

    #[test]
    fn a_lightmap_mode_picks_its_implementations_layer() {
        for mode in [H2LightmapMode::PerPixel, H2LightmapMode::PerVertex, H2LightmapMode::Dynamic, H2LightmapMode::Default] {
            assert_eq!(mode.layer().implementation(), mode.implementation(), "{mode:?}");
            assert_eq!(render_layer_of(mode.layer().tag_name()), Some(LAYER_LIGHTMAP), "{mode:?}");
        }
    }

    /// A node `x` ahead of a camera at the origin looking along x.
    fn node(layer: u8, x: f32, plane: Option<RealPlane3d>) -> TransparentNode {
        TransparentNode { layer, z: -x, center: [x, 0.0, 0.0], plane }
    }

    /// The plane `x = d`, facing away from the origin.
    fn at_x(d: f32) -> Option<RealPlane3d> {
        Some(RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d })
    }

    #[test]
    fn a_shaders_flags_give_its_sort_layer() {
        let cases: [(&[&str], u8); 4] = [(&["water", "sort first"], 0), (&["water"], 1), (&["sort first"], 2), (&[], LAST_SORT_LAYER)];
        for (flags, layer) in cases {
            let mut tag = TagFile::new(blam_tags::test_kits::definition("halo2_mcc/shader.json")).unwrap();
            for flag in flags {
                tag.root_mut().field_mut("flags").unwrap().flag_mut(flag).unwrap().set(true).unwrap();
            }
            assert_eq!(shader_sort_layer(tag.root()), layer, "{flags:?}");
        }
    }

    #[test]
    fn transparent_nodes_sort_by_layer_then_far_first() {
        let water = 1;
        let nodes = [node(LAST_SORT_LAYER, 5.0, None), node(LAST_SORT_LAYER, 20.0, None), node(water, 1.0, None)];
        // Water first, then the far node, then the near one.
        assert_eq!(transparent_order(&nodes, [0.0; 3]), [2, 1, 0]);
    }

    /// A pane's plane orders it against what lies on either side, whatever
    /// the centers' depths say.
    #[test]
    fn a_transparent_nodes_plane_decides_before_its_depth() {
        let layer = LAST_SORT_LAYER;
        // A wide pane at x = 10 whose center lies deeper than the node
        // behind it.
        let pane = TransparentNode { z: -30.0, center: [10.0, 28.0, 0.0], ..node(layer, 10.0, at_x(10.0)) };
        let (behind, before) = (node(layer, 20.0, None), node(layer, 5.0, None));
        assert!(pane.draws_after(&behind, [0.0; 3]) && !behind.draws_after(&pane, [0.0; 3]));
        assert!(before.draws_after(&pane, [0.0; 3]) && !pane.draws_after(&before, [0.0; 3]));
        assert_eq!(transparent_order(&[before, pane, behind], [0.0; 3]), [2, 1, 0]);
        // Control: by depth alone the pane, taken to lie deeper, comes first.
        let flat = TransparentNode { plane: None, ..pane };
        assert_eq!(transparent_order(&[before, flat, behind], [0.0; 3]), [1, 2, 0]);
        // From the other side the order turns round.
        assert!(before.draws_after(&pane, [40.0, 0.0, 0.0]) != before.draws_after(&pane, [0.0; 3]));
        // A sort layer decides before any plane.
        assert!(!pane.draws_after(&TransparentNode { layer: layer + 1, ..behind }, [0.0; 3]));
    }

    /// Of two nodes with planes, the one asked about goes by its own.
    #[test]
    fn a_nodes_own_plane_decides_before_the_others() {
        let a = node(LAST_SORT_LAYER, 6.0, at_x(5.0));
        let b = node(LAST_SORT_LAYER, 3.0, at_x(4.0));
        // `b` lies on the camera's side of `a`'s plane: `a` is not after it.
        assert!(!a.draws_after(&b, [0.0; 3]));
        // `a` lies across `b`'s plane from the camera: `b` is after it.
        assert!(b.draws_after(&a, [0.0; 3]));
        // Each on the camera's side of the other's plane: neither is after
        // the other.
        let c = node(LAST_SORT_LAYER, 3.0, at_x(9.0));
        assert!(!a.draws_after(&c, [0.0; 3]) && !c.draws_after(&a, [0.0; 3]));
    }

    /// Equal nodes come out as the game's selection sort leaves them, its
    /// quicksort takes over past eight, and the list ends at its capacity.
    #[test]
    fn the_transparent_sort_takes_the_games_steps() {
        let equal = |count: usize| transparent_order(&vec![node(LAST_SORT_LAYER, 4.0, None); count], [0.0; 3]);
        assert!(equal(0).is_empty());
        assert_eq!(equal(2), [1, 0]);
        assert_eq!(equal(3), [1, 2, 0]);
        for count in [8, 9, 40, 200] {
            // Depths in a shuffled order, none twice.
            let nodes: Vec<TransparentNode> = (0..count).map(|at| node(LAST_SORT_LAYER, ((at * 7919) % 1009) as f32, None)).collect();
            let order = transparent_order(&nodes, [0.0; 3]);
            assert_eq!(order.len(), count);
            assert!(order.windows(2).all(|pair| nodes[pair[0]].z < nodes[pair[1]].z), "{count}: {order:?}");
        }
        assert_eq!(equal(TRANSPARENT_NODES + 10).len(), TRANSPARENT_NODES);
    }

    /// `transparent planes` names an instance's by its definition, and every
    /// part of an instance sorts from the instance's center; a cluster's
    /// parts have centers of their own.
    #[test]
    fn section_parts_take_their_planes_and_centers() {
        use crate::structures::structures::{InstanceDefinitionInfo, InstanceInfo, StructureClusterInfo};
        use blam_tags::game::GameId;
        use blam_tags::math::RealPoint3d;
        use blam_tags::render_model::SortingPosition;

        let part = |x: f32, part_type| RenderMeshPart {
            material_index: 0,
            index_start: 0,
            index_count: 3,
            part_type,
            sort_position: Some(SortingPosition {
                plane: RealPlane3d::default(),
                position: RealPoint3d { x, y: 0.0, z: 0.0 },
                radius: 0.0,
                node_indices: [0; 4],
                node_weights: [0.0; 3],
            }),
            flags: Default::default(),
        };
        let drawn = GeometryPartType::OpaqueNonShadowing;
        let tag = TagFile::new(blam_tags::test_kits::definition("halo3_mcc/scenario_structure_bsp.json")).unwrap();
        let mut structure = StructureBspModel::read(&tag, GameId::Halo3).unwrap();
        structure.clusters = vec![StructureClusterInfo { mesh: Some(0), ..Default::default() }];
        structure.definitions = vec![
            InstanceDefinitionInfo::default(),
            InstanceDefinitionInfo { mesh: Some(1), bounding_sphere_center: RealPoint3d { x: 0.0, y: 7.0, z: 0.0 }, ..Default::default() },
        ];
        structure.instances = vec![InstanceInfo { definition: Some(1), ..Default::default() }];
        let meshes = [
            vec![part(1.0, drawn), part(9.0, GeometryPartType::LightmapOnly), part(2.0, drawn)],
            vec![part(3.0, drawn), part(4.0, drawn)],
        ];
        let numbers: [u16; 3] = [0, 1, 2];
        let parts = |mesh: u16| Some((meshes.get(usize::from(mesh))?.as_slice(), numbers.as_slice()));
        let plane = |d: f32| RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d };
        // Cluster 0's part 2, then definition 1's part 0; the last names
        // definition 0, not instance 0.
        let planes = HashMap::from([((0, 4), plane(20.0)), ((1, 1), plane(11.0)), ((0, 1), plane(99.0))]);
        let draws = part_draws(&structure, None, &planes, parts, &mut |_| None);
        let sorts: Vec<_> = draws.iter().map(|draw| (draw.part, draw.center, draw.transparent_plane.map(|plane| plane.d))).collect();
        assert_eq!(sorts, [
            (0, [1.0, 0.0, 0.0], None),
            (2, [2.0, 0.0, 0.0], Some(20.0)),
            (0, [0.0, 7.0, 0.0], Some(11.0)),
            (1, [0.0, 7.0, 0.0], None),
        ]);
    }
}
