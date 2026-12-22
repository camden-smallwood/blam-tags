//! Halo 2's structure draw list: every cluster and instance part with its
//! shader's render layers, lightmap mode and image, the per-layer state
//! sort, and the transparent sort (MCC `halo2_tag_test.exe`,
//! `render\render_submit.cpp`, `render\render_primitive.cpp`,
//! `rasterizer\rasterizer_transparent_geometry.cpp`). No Ares counterpart.
//! Package H2-E.
//!
//! - A part draws when its `type` is neither 0 (not drawn) nor 5 (lightmap
//!   only) (M `0x5DA040`). Its shader is `sbsp.materials[part.material]`.
//! - `render_submit_visible_section_part` (M `0x6BD5D0`): the shader's
//!   template, level of detail 0, gives the render layers of its passes
//!   (the tag's `layer` enum → render layer by `shader_template_layer_to_
//!   render_layer` M `0x6C4020`, 2-h2 §12); any layer other than 15 puts one
//!   primitive on list 0 with all its layers; layer 15 makes a sorted
//!   transparent node instead.
//! - `render_layer_draw` (M `0x6CF780`, comparator `rendered_geometry_compare`
//!   M `0x6CFEC0`): one entry per primitive and pass of the layer, sorted by
//!   pass implementation, shader, geometry kind, vertex classification;
//!   depth is the z-buffer's.
//! - Lightmap mode (`render_visible_section_get_lightmap_mode` M `0x6C2830`):
//!   with lightmaps, every cluster 0 (per-pixel), an instance 0 for its
//!   per-pixel policies, 1 for per-vertex with a bucket; everything else, and
//!   everything without lightmaps, 3 (default lighting). Layer 3's
//!   implementation is the mode.
//! - Transparent nodes (M `0x934300`, comparator M `0x9336F0`; MCC Sapien
//!   `0xA70520`, `0xA6F910`): sort layer from the shader's flags (`water` +
//!   `sort first` 0, `water` 1, `sort first` 2, else 3); `z = −dot(centre −
//!   camera, forward)` less an object part's `sort order` offset (Sapien
//!   `0x82C500`: part `position` for clusters, the instance's world centre
//!   for instances, a skinning matrix's origin for objects); an optional
//!   plane from `sbsp.transparent planes` by (cluster or instance
//!   definition, part × 2 + is instance), an instance's placed by it;
//!   [`transparent_order`] sorts them.
//!
//! `[inferred]`: other layers' implementation (`rasterizer_shader_get_
//! implementation_index` not read) is 0.

use std::collections::HashMap;

use blam_tags::math::RealPlane3d;
use blam_tags::render_model::GeometryPartType;
use blam_tags::{TagFile, TagStruct};

use crate::render::pass_animation_dx9::animation_function;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::scenario::scenario_lightmap::LightmapRecordKind;
use crate::scenario::scenario_zone_state::LoadedBsp;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use crate::tag_files::tag_fields::has_flag;
use blam_tags_definitions::runtime::TagReference;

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

/// A shader as the draw list reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2ShaderInfo {
    pub tag: TagReference,
    pub template: Option<TagReference>,
    /// Template level of detail 0's passes: `(render layer, pass)`.
    pub passes: Vec<(u8, Option<TagReference>)>,
    /// Bit `n` set for each render layer a pass draws in.
    pub available_layers: u32,
}

/// The transparent sort layer a shader's flags give its parts (M `0x6BD3F0`).
pub fn shader_sort_layer(shader: TagStruct<'_>) -> u8 {
    match (has_flag(shader, "flags", "water"), has_flag(shader, "flags", "sort first")) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => LAST_SORT_LAYER,
    }
}

impl Halo2ShaderInfo {
    /// Whether it goes on list 0 (any layer but transparent).
    pub fn opaque_layers(&self) -> bool {
        self.available_layers & !(1 << LAYER_TRANSPARENT) != 0
    }

    pub fn transparent(&self) -> bool {
        self.available_layers & (1 << LAYER_TRANSPARENT) != 0
    }
}

/// The template's level-of-detail 0 passes.
pub fn template_passes(root: &TagStruct<'_>) -> Vec<(u8, Option<TagReference>)> {
    let Some(lod) = root.field("LODs").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return Vec::new() };
    lod.field("pass")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().filter_map(|p| Some((render_layer_of(&p.read_enum_name("layer")?)?, tag_ref_field(&p, "pass")))).collect())
        .unwrap_or_default()
}

/// Each shader and template read once.
#[derive(Debug, Default)]
pub struct Halo2ShaderCache {
    pub shaders: Vec<Halo2ShaderInfo>,
    by_path: HashMap<String, Option<u32>>,
    templates: HashMap<String, Vec<(u8, Option<TagReference>)>>,
    pub warnings: Vec<String>,
}

impl Halo2ShaderCache {
    /// The index of `shader` in [`Self::shaders`], reading it (and its
    /// template) on first use; `None` when it will not read.
    pub fn get(&mut self, p: &BackendTags, shader: &TagReference) -> Option<u32> {
        let key = shader.path.to_ascii_lowercase();
        if let Some(&i) = self.by_path.get(&key) {
            return i;
        }
        let i = match p.read_reference_shared(shader) {
            Ok(t) => {
                let info = self.read(p, shader, &t);
                self.shaders.push(info);
                Some(self.shaders.len() as u32 - 1)
            }
            Err(e) => {
                self.warnings.push(format!("shader {}: {e}", shader.path));
                None
            }
        };
        self.by_path.insert(key, i);
        i
    }

    fn read(&mut self, p: &BackendTags, r: &TagReference, t: &TagFile) -> Halo2ShaderInfo {
        let root = t.root();
        let template = tag_ref_field(&root, "template");
        let passes = match &template {
            Some(tr) => {
                let key = tr.path.to_ascii_lowercase();
                if let Some(v) = self.templates.get(&key) {
                    v.clone()
                } else {
                    let v = match p.read_reference_shared(tr) {
                        Ok(tt) => template_passes(&tt.root()),
                        Err(e) => {
                            self.warnings.push(format!("shader template {}: {e}", tr.path));
                            Vec::new()
                        }
                    };
                    self.templates.insert(key, v.clone());
                    v
                }
            }
            None => Vec::new(),
        };
        let available_layers = passes.iter().fold(0u32, |m, (l, _)| m | (1 << l));
        Halo2ShaderInfo {
            tag: r.clone(),
            template,
            passes,
            available_layers,
        }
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
    /// The mesh in [`LoadedBsp::geometry`] and its part.
    pub mesh: u16,
    pub part: u16,
    pub material: u16,
    /// An index into [`Halo2ShaderCache::shaders`].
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
    /// The transparent sort centre, in the mesh's space (a cluster's is the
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
/// part order.
pub fn section_part_draws(p: &BackendTags, bsp: &LoadedBsp, shaders: &mut Halo2ShaderCache, planes: &HashMap<(i16, i16), RealPlane3d>) -> Vec<SectionPartDraw> {
    let mut out = Vec::new();
    let lightmap = bsp.lightmap.as_ref();
    let image = |v: Option<i16>| v.and_then(|i| u16::try_from(i).ok());
    // `definition`: an instance's, with its bounding sphere's centre.
    let mut add = |p: &BackendTags, kind: SectionKind, mesh_index: u16, mode: u8, lightmap_image: Option<u16>, bucket: Option<(u16, u16)>, definition: Option<(u16, [f32; 3])>, out: &mut Vec<SectionPartDraw>| {
        let Some(mesh) = bsp.geometry.meshes.get(usize::from(mesh_index)) else { return };
        let section = match kind {
            SectionKind::Cluster(cluster) => cluster,
            SectionKind::Instance(instance) => definition.map_or(instance, |(index, _)| index),
        };
        for (pi, part) in mesh.parts.iter().enumerate() {
            if matches!(part.part_type, GeometryPartType::OpaqueNotDrawn | GeometryPartType::LightmapOnly) {
                continue;
            }
            let shader = bsp.structure.materials.get(usize::from(part.material_index)).filter(|r| !r.path.is_empty()).and_then(|r| shaders.get(p, r));
            // Every part of an instance sorts from the instance's centre.
            let center = match definition {
                Some((_, center)) => center,
                None => part.sort_position.as_ref().map_or([0.0; 3], |s| [s.position.x, s.position.y, s.position.z]),
            };
            out.push(SectionPartDraw {
                kind,
                mesh: mesh_index,
                part: pi as u16,
                material: part.material_index,
                shader,
                lightmap_mode: mode,
                lightmap_image,
                bucket,
                classification: u8::from(matches!(kind, SectionKind::Instance(_))),
                center,
                transparent_plane: planes.get(&(section as i16, pi as i16 * 2 + i16::from(definition.is_some()))).copied(),
            });
        }
    };
    for (ci, c) in bsp.structure.clusters.iter().enumerate() {
        let Some(mesh) = c.mesh else { continue };
        let record = lightmap.and_then(|l| l.clusters.get(ci));
        let available = record.is_some_and(|r| r.kind == LightmapRecordKind::PerPixel);
        let mode = if available { 0 } else { 3 };
        let img = if available { image(record.and_then(|r| r.bitmap_index)) } else { None };
        add(p, SectionKind::Cluster(ci as u16), mesh, mode, img, None, None, &mut out);
    }
    for (ii, inst) in bsp.structure.instances.iter().enumerate() {
        let Some((index, definition)) = inst.definition.and_then(|d| Some((d, bsp.structure.definitions.get(usize::from(d))?))) else { continue };
        let Some(mesh) = definition.mesh else { continue };
        let record = lightmap.and_then(|l| l.instances.get(ii));
        let (mode, img, bucket) = match record.map(|r| r.kind) {
            Some(LightmapRecordKind::PerPixel) => (0, image(record.and_then(|r| r.bitmap_index)), None),
            Some(LightmapRecordKind::PerVertex) => (1, None, record.and_then(|r| r.bucket)),
            _ => (3, None, None),
        };
        // The instance's centre (+60) is its definition's bounding sphere
        // centre through its transform.
        let center = definition.bounding_sphere_center;
        add(p, SectionKind::Instance(ii as u16), mesh, mode, img, bucket, Some((index, [center.x, center.y, center.z])), &mut out);
    }
    out
}

/// The pass implementation a draw uses in `layer`: the lightmap mode in
/// layer 3, else 0 `[inferred]`.
pub fn implementation(draw: &SectionPartDraw, layer: u8) -> u8 {
    if layer == LAYER_LIGHTMAP { draw.lightmap_mode } else { 0 }
}

/// One entry of a layer's sorted list: a draw and its pass within the
/// shader's passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerEntry {
    pub draw: u32,
    pub pass: u16,
}

/// `render_layer_draw`'s list for `layer` over the draws `visible` keeps
/// (opaque primitives only: transparent nodes draw in
/// [`transparent_order`]), sorted by pass and implementation, shader,
/// geometry kind (cluster before instance), classification; ties keep
/// submission order.
pub fn layer_list(draws: &[SectionPartDraw], shaders: &[Halo2ShaderInfo], layer: u8, visible: &dyn Fn(&SectionPartDraw) -> bool) -> Vec<LayerEntry> {
    let mut entries: Vec<(LayerEntry, String, u8, u32, u8, u8)> = Vec::new();
    for (di, d) in draws.iter().enumerate() {
        if !visible(d) {
            continue;
        }
        let Some(s) = d.shader.and_then(|s| shaders.get(s as usize)) else { continue };
        if !s.opaque_layers() {
            continue;
        }
        for (pi, (l, pass)) in s.passes.iter().enumerate() {
            if *l != layer {
                continue;
            }
            let pass_key = pass.as_ref().map(|r| r.path.to_ascii_lowercase()).unwrap_or_default();
            let kind = u8::from(matches!(d.kind, SectionKind::Instance(_)));
            entries.push((LayerEntry { draw: di as u32, pass: pi as u16 }, pass_key, implementation(d, layer), d.shader.unwrap_or(u32::MAX), kind, d.classification));
        }
    }
    entries.sort_by(|a, b| (&a.1, a.2, a.3, a.4, a.5).cmp(&(&b.1, b.2, b.3, b.4, b.5)));
    entries.into_iter().map(|e| e.0).collect()
}

/// A node of the transparent list, as its sort reads it: one part, its
/// passes together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransparentNode {
    /// [`shader_sort_layer`], or [`LAST_SORT_LAYER`].
    pub layer: u8,
    /// `−dot(centre − camera, forward)` less the part's offset: smaller is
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

// A level shader's resolve as the structure draw asks it (from Baboon's
// h2/shader/level_resolve): which layers a use draws, layer 3's
// implementation by lightmap mode, the template's shadow layers, a
// parameter's tiling and which world lightmap stage a pass names.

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
}

/// What a resolve is for: which layers it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2LevelUse {
    /// A cluster's or an instance's part: the opaque layers with the
    /// lightmap layer at `Dx9Layer::Lightmap`, and the transparent layer.
    Structure,
    /// An object: the lightmap layer at `Dx9Layer::ObjectLightmap`.
    Object,
    /// A sky's part: render layer 15 alone (1-h2-level §4.3).
    Sky,
    /// A model's `hologram shader` laid over every section of an object in
    /// a hologram group (H2-HOLO): its template layer `hologram` alone,
    /// which only `render_hologram_group` draws (render layer 21).
    Hologram,
    /// A part a dynamic light reaches (W9d, `rasterizer_render_light` M
    /// `0x6B9840`): render layer 12 (`lightaccum diffuse`, template layer
    /// `diffuse`) of the light's `diffuse contrast` (0 default, 1 high, 2
    /// low, 3 very low), at a sphere light's implementation. Layer 13
    /// (specular) is never drawn for a sphere outside a cinematic
    /// (`rasterizer_light_begin` M `0x947870` zeroes its colour). Layer 14
    /// (`lightaccum albedo`, template layer `light albedo`, into the
    /// texaccum target) comes first (G-H2).
    Light { contrast: u8 },
}

impl H2LevelUse {
    /// The layers drawn, in `render_scene`'s order.
    pub fn layers(self) -> &'static [Dx9Layer] {
        match self {
            Self::Structure => &[
                Dx9Layer::Texaccum,
                Dx9Layer::LightAlbedo,
                Dx9Layer::Lightmap,
                Dx9Layer::Environment,
                Dx9Layer::SelfIllumination,
                Dx9Layer::Overlay,
                Dx9Layer::Bloom,
                Dx9Layer::Transparent,
            ],
            // `sh prt` (render layer 5) after the lightmap: a model with
            // `PRT info` draws its PRT template layer there
            // (`rasterizer_visible_section_render` M `0x949950` →
            // `prt_setup_draw` M `0x6CC030`; F16 H2-MAT).
            Self::Object => &[
                Dx9Layer::Texaccum,
                Dx9Layer::LightAlbedo,
                Dx9Layer::ObjectLightmap,
                Dx9Layer::Prt,
                Dx9Layer::Environment,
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

/// Which of the lightmap shadows' layers a shader's template draws
/// (G-H2b): template layer `shadow generate` (render layer 10, through
/// `shadow_generate`) and `shadow apply` (render layer 11, through
/// `shadow_apply_combined`). Read off the template's `LODs[0]` pass list;
/// the level draws their passes through its own stages
/// (`next::games::halo2::shadows`), so no pass is resolved here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct H2ShadowLayers {
    pub generate: bool,
    pub apply: bool,
}

/// Each parameter's tiling: the shader's animation over the template's
/// default (`h2_bitmap_scale`'s rule in `resolve.rs`).
pub struct BitmapScales {
    /// The shader's own per-axis values, by parameter name.
    pub authored: HashMap<String, [Option<f32>; 2]>,
    /// The template's `bitmap scale`, by parameter name.
    pub defaults: HashMap<String, f32>,
}

impl BitmapScales {
    pub fn read(shader: TagStruct<'_>, template: Option<TagStruct<'_>>) -> Self {
        let mut authored = HashMap::new();
        if let Some(block) = shader.field("parameters").and_then(|f| f.as_block()) {
            for parameter in block.iter() {
                let Some(name) = parameter.read_string_id("name") else { continue };
                if authored.contains_key(&name) {
                    continue;
                }
                // Only what the template's parameter lets the compiler
                // apply (`passes::template_takes_animation`); without a
                // template, everything the shader authors.
                let takes = |property: &str| template.is_none_or(|t| crate::render_methods::render_method_definitions_halo2::passes::template_takes_animation(crate::render_methods::render_method_definitions_halo2::passes::template_parameter(t, &name), property));
                if let Some(axes) = scale_animation(&parameter, takes) {
                    authored.insert(name, axes);
                }
            }
        }
        let mut defaults = HashMap::new();
        if let Some(categories) = template.and_then(|t| t.field("categories")).and_then(|f| f.as_block()) {
            for category in categories.iter() {
                let Some(block) = category.field("parameters").and_then(|f| f.as_block()) else { continue };
                for parameter in block.iter() {
                    if let Some(name) = parameter.read_string_id("name") {
                        defaults.entry(name).or_insert_with(|| parameter.read_real("bitmap scale").unwrap_or(0.0));
                    }
                }
            }
        }
        Self { authored, defaults }
    }

    pub fn scale(&self, name: &str) -> [f32; 2] {
        let positive = |scale: f32| (scale.is_finite() && scale > 0.0).then_some(scale);
        let inherited = self.defaults.get(name).copied().and_then(positive).unwrap_or(1.0);
        match self.authored.get(name) {
            Some([x, y]) => [x.and_then(positive).unwrap_or(inherited), y.and_then(positive).unwrap_or(inherited)],
            None => [inherited, inherited],
        }
    }
}

/// A parameter's own tiling per axis from its animation properties, each
/// function at rest (`h2_scale_animation`'s rule), of the property types
/// `takes` lets through.
pub fn scale_animation(parameter: &TagStruct<'_>, takes: impl Fn(&str) -> bool) -> Option<[Option<f32>; 2]> {
    let block = parameter.field("animation properties")?.as_block()?;
    let value_of = |kind: &str| {
        if !takes(kind) {
            return None;
        }
        (0..block.len())
            .filter_map(|index| block.element(index))
            .find(|property| property.read_enum_option("type").as_deref() == Some(kind))
            .and_then(|property| Some(animation_function(&property)?.evaluate(0.0, 0.0)))
            .filter(|value| value.is_finite())
    };
    let uniform = value_of("bitmap scale uniform");
    let axes = [value_of("bitmap scale x").or(uniform), value_of("bitmap scale y").or(uniform)];
    axes.iter().any(Option::is_some).then_some(axes)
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

    fn shader(layers: &[u8], pass: &str) -> Halo2ShaderInfo {
        Halo2ShaderInfo {
            passes: layers.iter().map(|&l| (l, Some(TagReference { group: Some(u32::from_be_bytes(*b"spas")), path: pass.into() }))).collect(),
            available_layers: layers.iter().fold(0, |m, &l| m | (1 << l)),
            ..Halo2ShaderInfo::default()
        }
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
        let shaders = vec![shader(&[1, 3], "b"), shader(&[3], "a"), shader(&[15], "t")];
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
    /// the centres' depths say.
    #[test]
    fn a_transparent_nodes_plane_decides_before_its_depth() {
        let layer = LAST_SORT_LAYER;
        // A wide pane at x = 10 whose centre lies deeper than the node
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
    /// part of an instance sorts from the instance's centre; a cluster's
    /// parts have centres of their own.
    #[test]
    fn section_parts_take_their_planes_and_centers() {
        use crate::geometry::geometry_definitions::{LevelGeometry, LevelMesh};
        use crate::structures::structures::{InstanceDefinitionInfo, InstanceInfo, StructureClusterInfo, structure_bsp_read};
        use blam_tags::game::GameId;
        use blam_tags::math::RealPoint3d;
        use blam_tags::render_model::{RenderMesh, RenderMeshPart, SortingPosition};

        let part = |x: f32| RenderMeshPart {
            material_index: 0,
            index_start: 0,
            index_count: 3,
            part_type: GeometryPartType::OpaqueNonShadowing,
            sort_position: Some(SortingPosition {
                plane: RealPlane3d::default(),
                position: RealPoint3d { x, y: 0.0, z: 0.0 },
                radius: 0.0,
                node_indices: [0; 4],
                node_weights: [0.0; 3],
            }),
            flags: Default::default(),
        };
        let mesh = |parts| LevelMesh { mesh: RenderMesh { parts, ..RenderMesh::default() }, ..LevelMesh::default() };
        let tag = TagFile::new(blam_tags::test_kits::definitions_root().join("halo3_mcc/scenario_structure_bsp.json")).unwrap();
        let mut structure = structure_bsp_read(&tag, GameId::Halo3).unwrap();
        structure.clusters = vec![StructureClusterInfo { mesh: Some(0), ..Default::default() }];
        structure.definitions = vec![
            InstanceDefinitionInfo::default(),
            InstanceDefinitionInfo { mesh: Some(1), bounding_sphere_center: RealPoint3d { x: 0.0, y: 7.0, z: 0.0 }, ..Default::default() },
        ];
        structure.instances = vec![InstanceInfo { definition: Some(1), ..Default::default() }];
        let bsp = LoadedBsp {
            index: 0,
            structure,
            geometry: LevelGeometry { meshes: vec![mesh(vec![part(1.0), part(2.0)]), mesh(vec![part(3.0), part(4.0)])], ..Default::default() },
            lightmap: None,
            prefabs: None,
            instance_groups: None,
        };
        let plane = |d: f32| RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d };
        // Cluster 0's part 1, then definition 1's part 0; the last names
        // definition 0, not instance 0.
        let planes = HashMap::from([((0, 2), plane(20.0)), ((1, 1), plane(11.0)), ((0, 1), plane(99.0))]);
        let draws = section_part_draws(&BackendTags::documents_only(GameId::Halo2), &bsp, &mut Halo2ShaderCache::default(), &planes);
        let sorts: Vec<_> = draws.iter().map(|draw| (draw.center, draw.transparent_plane.map(|plane| plane.d))).collect();
        assert_eq!(sorts, [
            ([1.0, 0.0, 0.0], None),
            ([2.0, 0.0, 0.0], Some(20.0)),
            ([0.0, 7.0, 0.0], Some(11.0)),
            ([0.0, 7.0, 0.0], None),
        ]);
    }
}
