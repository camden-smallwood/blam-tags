//! Halo 4 objects on the GPU (Ares `render/render_objects.cpp`): meshes, active camo, shield impacts and imposters.
//!
//! A Halo 4 level's placed objects and sky on the wgpu renderer: B-7's
//! placement (`halo3::objects::halo3_level_objects`, which reads object and
//! model definitions by field name) meshed with Halo 4's materials
//! ([`H4Material`] on the skinned vertex, the level frame's entries), each
//! object lit by H4-A's sample of its ultimate parent
//! (`halo4_object_lighting`, `setup_object_lighting_for_pass`: 2-h4 §2), the
//! sky, never sampled, by its render state's template sample: the default
//! lobes ([`H4PassLight::sky`]).
//!
//! [`H4ObjectMeshes`] is R-B's `ReachObjectMeshes` for Halo 4: a render
//! model loaded as the object preview loads it, the parts its region mask
//! draws made one skinned mesh in object space, split by part through node
//! maps past 69 nodes.
//!
//! What an object draw reads ([`H4ObjectLighting`], by
//! `InstanceLighting::Probe`): `ps_model_vmf_lighting` = the sample's lobes,
//! the sample BSP's baked sun and `ps_boolean_using_floating_sun`,
//! `ps_bsp_lightmap_scale_constants.y` = the objects' 0.3, and
//! `ps_model_sh_lighting[8]` as `SetLightmapSHConstants` packs the sample's
//! SH (X 0x82A7EEB0, M 0x1408C38F0: H4-A's `halo4_pack_sh_constants`); the
//! sky's SH is the cleared sample's packing. An analytic (`stli`)
//! light the sample names is not drawn (`ps_boolean_using_analytic_light` 0).

pub mod active_camo;
pub mod imposters;
pub mod shield_impact;

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use blam_sim::render::render_objects_static_lighting_halo4::{Halo4ObjectLight, halo4_pack_sh_constants};
use blam_sim::scenario::scenario_lightmap_halo4::{DEFAULT_LIGHTING, Halo4Vmf, MINIMUM_DIRECT_UNDER_SHADOW};

use crate::render::views::render_player_view_halo4::{ALBEDO, ALBEDO_AS_DECAL, SHADOWED_TRANSPARENT};
use crate::render::views::render_player_view_halo4::SHADOW_MASK_TARGET;
use crate::render::views::render_player_view_halo4::STATIC_LIGHTING;
use crate::render::views::render_player_view_halo4::TRANSPARENT;
use crate::render::views::render_player_view_halo4::build_shadow_policy_material;
use crate::render::views::render_player_view_halo4::shadow_policy_entry;
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
use blam_tags::material::TransparentShadowPolicy;
use crate::render_methods::render_method_submit_halo4::H4_DYNAMIC_CUBEMAP;
use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::render_methods::render_method_submit_halo4::H4Material;
use crate::render_methods::render_method_submit_halo4::h4_skinned_layout;
use crate::render_methods::render_method_submit_halo4::resolve_h4_shadow_policy_material;
use crate::cubemaps::cubemap::CubemapSource;
use crate::cubemaps::cubemap::cubemap_sampler;
use blam_sim::cubemaps::cubemap::CubemapChoice;
use blam_sim::cubemaps::cubemap_reach::{ReachClusterCubemaps, ReachCubemapSample, halo4_object_cubemap_sample};
use crate::render::views::render_player_view::LevelSource;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::tag_files::BackendTags;
use crate::render::views::object_view_halo4::H4VertexExtra;
use crate::render::views::object_view_halo4::h4_skinned_vertices_with;
use crate::render::views::object_view_halo4::h4_vertex_extra;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Shaders;
use crate::rasterizer::rasterizer_shader_definitions_halo4::H4Vertex;
use blam_sim::models::models::LoadedRenderModel;
use blam_sim::models::models::{RenderModelLayer, RenderModelMaterial};
use blam_tags::render_method::AlphaBlendMode;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING as H4_DEFAULT_VMF;
use crate::render::lighting_interface_halo4::h4_frame_value;
use blam_sim::tag_files::tag_loader::TagLoader as TagLoader;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::DepthConvention;
use crate::render::render_objects::Halo3LevelObjects;
use blam_sim::objects::object_definitions::Halo3ObjectModel;
use crate::render_methods::render_method_submit_reach::NodeMaps;
use crate::render::views::object_view_reach::split_by_node_maps;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_instance::{Instance, PickId};
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_objects::{MeshSortNodes, RegionMask};
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use blam_tags::tag_file_backends::TagSource;

/// `vs_model_skinning_matrices` slots when no pass reads them (`[70][3]`).
const DEFAULT_NODE_SLOTS: usize = 70;

/// The GL preview's cleared probe (`h4::lighting::default_sh`): zero rows,
/// `[7] = (0, 0, −1, 1)`.
const DEFAULT_SH: [[f32; 4]; 8] = [[0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, -1.0, 1.0]];

/// One object's light as its passes read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4PassLight {
    /// `ps_model_vmf_lighting` (`ps_lighting_constants[0..4]`).
    pub vmf: Halo4Vmf,
    /// `ps_model_sh_lighting[8]`.
    pub sh: [[f32; 4]; 8],
    /// The sample BSP's baked sun: direction and intensity.
    pub sun: Option<([f32; 3], [f32; 3])>,
    pub minimum_direct: f32,
}

impl H4PassLight {
    /// The GL preview's light with no level: the default lobes, the cleared
    /// probe (`[7] = (0, 0, −1, 1)`), no sun.
    pub const DEFAULT: Self = Self { vmf: H4_DEFAULT_VMF, sh: DEFAULT_SH, sun: None, minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW };

    /// The sky's. A sky is never sampled (`object_update_cached_render_
    /// lighting` returns for type-6 objects with flag bit 2 at +0x470, 2-h4
    /// §2.2), so it keeps the sample its render state was made with:
    /// `object_get_cached_render_state` (M 0x1408A7B37) → M 0x1408A2180
    /// copies the template `unk_14512CBE0` into the state's sample, and the
    /// static initialiser M 0x140038900 builds that template with
    /// `s_lightmap_sample::clear` then M 0x1408E6BD0, which ends in
    /// `SetDefaultLighting`'s values. `setup_object_lighting_for_pass` sends
    /// those lobes (sample + 0x20): the default lighting, not the cleared
    /// sample's zero colour. H2AMP is the same (A 0x1400387C0, A 0x140893FA0,
    /// A 0x1408E4350). The SH stays the cleared packing. A sky material that
    /// reads the lobes (H2AMP's `water_io_relic` on ca_relic's sky) drew
    /// black under the cleared ones; self-illuminated ones never read them.
    pub fn sky() -> Self {
        Self { vmf: DEFAULT_LIGHTING, sh: halo4_pack_sh_constants(&[[0.0; 9]; 3], None, 0.0), sun: None, minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW }
    }

    /// H4-A's light of one object.
    pub fn of(light: &Halo4ObjectLight) -> Self {
        Self { vmf: light.vmf, sh: light.sh_constants(), sun: light.sun, minimum_direct: light.minimum_direct }
    }
}

/// Per placed object (by [`Halo3LevelObjects::objects`](blam_sim::objects::object_placement::LevelObjects::objects) index, each
/// object's `light`), the light of its ultimate parent's creation
/// (`object_lights` by `Level::objects` index); the default where H4-A has
/// none.
pub fn level_object_lights(objects: &Halo3LevelObjects, object_lights: &[Halo4ObjectLight]) -> Vec<H4PassLight> {
    objects
        .objects
        .iter()
        .map(|object| {
            let root = objects.objects.get(object.root as usize).map_or(object.created, |root| root.created);
            object_lights.get(root as usize).map_or(H4PassLight::DEFAULT, H4PassLight::of)
        })
        .collect()
}

/// The [`H4LevelGlobals`] of a level's objects and sky: each draw's light
/// by its instance's `InstanceLighting::Probe` index.
pub struct H4ObjectLighting {
    pub lights: Vec<H4PassLight>,
    pub sharpen_falloff: Option<MaterialTexture>,
    /// Per placed object, by the same index as `lights`: its change colours
    /// and how many it has ([`level_object_change_colors`]).
    pub change_colors: Vec<([[f32; 3]; 4], u8)>,
    /// What each object's dynamic-cubemap samplers bind.
    pub dynamic_cubemaps: H4DynamicCubemaps,
}

/// `MaterialSubmitDynamicCubemap` (H4 360 `0x83B05378`, H4 MCC
/// `0x1408CA520`, H2AMP Sapien `0x140C259C0`). Both dynamic-environment
/// externs bind the selected cube image of the active BSP's `bsp specific
/// cubemap`. An invalid selection leaves the earlier material binding alone.
/// The index is an image record in the bitmap, not a texture array slice.
#[derive(Debug, Clone, Default)]
pub struct H4DynamicCubemaps {
    images: HashMap<(u8, u16), Arc<MaterialTexture>>,
}

impl H4DynamicCubemaps {
    /// Check image types and bounds once for the level. `pixel_bytes`
    /// borrows the data; the cache still uploads it on demand.
    pub fn load(level: &Level, source: &LevelSource, provider: &BackendTags) -> (Self, Vec<String>) {
        let mut cubes = Self::default();
        let mut warnings = Vec::new();
        for bsp in &level.bsps {
            let Some(r) = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.cubemap_bitmaps.as_ref()) else { continue };
            let tag = match provider.read_reference_shared(r) {
                Ok(tag) => tag,
                Err(e) => {
                    warnings.push(format!("{}: {e}", r.path));
                    continue;
                }
            };
            let bitmap = match blam_tags::bitmap::Bitmap::new(&tag) {
                Ok(bitmap) => bitmap,
                Err(e) => {
                    warnings.push(format!("{}: {e}", r.path));
                    continue;
                }
            };
            for i in 0..bitmap.len() {
                let Some(image) = bitmap.image(i).filter(|image| image.is_cube()) else { continue };
                if image.width() != image.height() || image.width() == 0 {
                    warnings.push(format!("{} image {i}: invalid cube face {}×{}", r.path, image.width(), image.height()));
                    continue;
                }
                if let Err(error) = image.pixel_bytes() {
                    warnings.push(format!("{} image {i}: {error}", r.path));
                    continue;
                }
                if let Ok(index) = u16::try_from(i) {
                    cubes.insert(source, bsp.index, &r.path, index);
                }
            }
        }
        (cubes, warnings)
    }

    fn insert(&mut self, source: &LevelSource, bsp: u8, path: &str, index: u16) {
        let choice = CubemapChoice::Bitmap { path: path.to_owned(), image: u32::from(index) };
        self.images.insert((bsp, index), Arc::new(MaterialTexture {
            key: crate::cubemaps::cubemap::cubemap_texture_key(&source.tags_root, &choice),
            sampler: cubemap_sampler(),
            source: Arc::new(CubemapSource { tags_root: source.tags_root.clone(), game: source.game, definitions_root: source.definitions_root.clone(), choice }),
        }));
    }

    /// A structure draw supplies its own signed index; NONE stays absent.
    pub(crate) fn structure(&self, bsp: u8, index: Option<u16>) -> Option<Arc<MaterialTexture>> {
        self.images.get(&(bsp, index?)).cloned()
    }

    /// Objects use the cluster's nearest sample. Only this lookup supplies
    /// image 0 for an empty list (H4 MCC `0x1408A9620`).
    pub fn texture(&self, instance: Option<&Instance>) -> Option<MaterialTexture> {
        let instance = instance?;
        let (bsp, _) = instance.cluster?;
        self.images.get(&(bsp, instance.cubemap.unwrap_or(0))).map(|t| (**t).clone())
    }
}

/// The cluster lists captured at BSP connect and each object's original
/// choice. Structure instances keep their own signed indices. Object draws
/// use the bounding-sphere centre (H4 0x1408A7D10, H2AMP 0x1408A4C00).
#[derive(Default)]
pub(crate) struct H4ObjectReflections {
    lists: HashMap<u8, Arc<ReachClusterCubemaps>>,
    initial: HashMap<PickId, ObjectReflection>,
}

#[derive(Clone, Copy)]
struct ObjectReflection {
    centre: [f32; 3],
    location: Option<(u8, u16)>,
    choice: Option<ReachCubemapSample>,
}

impl H4ObjectReflections {
    pub(crate) fn place(assembly: &blam_sim::scenario::scenario_level_assembly_halo4::Halo4LevelAssembly, objects: &mut Halo3LevelObjects) -> Self {
        use blam_sim::cubemaps::cubemap::ObjectCubemap;
        let mut out = Self::default();
        for bsp in &assembly.bsps {
            out.lists.insert(bsp.index, Arc::clone(&bsp.cubemaps));
        }
        for (index, object) in objects.list.objects.iter_mut().enumerate() {
            let state = out.search(object.sphere.center, object.cluster, None);
            if let (Some((bsp, cluster)), Some(sample)) = (object.cluster, state.choice) {
                let entry = &out.lists[&bsp].clusters[usize::from(cluster)][usize::from(sample.cluster_cubemap)];
                object.cubemap = Some(ObjectCubemap {
                    bsp, cluster, bitmap_index: sample.bitmap_index, scenario_cubemap: entry.scenario_cubemap_index,
                });
            }
            if object.model.is_some() {
                out.initial.insert(PickId::object(index as u32), state);
            }
        }
        out
    }

    fn search(&self, centre: [f32; 3], location: Option<(u8, u16)>, old: Option<ObjectReflection>) -> ObjectReflection {
        // No leaf leaves the previous sample untouched. A valid location
        // with an empty list takes that BSP's image zero instead.
        if location.is_none() && let Some(previous) = old {
            return ObjectReflection { centre, ..previous };
        }
        let choice = location.and_then(|(bsp, cluster)| {
            let previous = old.filter(|s| s.location == location).and_then(|s| s.choice);
            let point = blam_sim::structures::cluster_partitions::engine_point(centre);
            halo4_object_cubemap_sample(self.lists.get(&bsp)?, point, cluster, previous)
        });
        ObjectReflection { centre, location, choice }
    }
}

/// A preview's edited object samples. Kept with the scene they describe,
/// so a drag can be cancelled without mutating the loaded or committed state.
#[derive(Clone, Default)]
pub struct H4ReflectionEdits {
    level: Option<u64>,
    samples: HashMap<PickId, ObjectReflection>,
}

impl H4ReflectionEdits {
    /// Recompute once per moved object, sharing its selection across its
    /// meshes. Every document patch is relative to the original scene; a
    /// still-displaced object that did not move again keeps its last choice.
    pub fn for_scene(loaded: &crate::main::main_game::LoadedLevel, scene: &mut Scene, touched: &[u32], previous: Option<&Self>) -> Self {
        use crate::render::render_instance::DrawableTags;
        let Some(part) = &loaded.scene.halo4 else { return Self::default() };
        let previous = previous.filter(|p| p.level == Some(loaded.id));
        let samples = &part.object_reflections;
        let mut out = Self { level: Some(loaded.id), samples: HashMap::new() };
        let centres: HashMap<_, _> = scene.objects.iter().map(|o| (o.pick, o.sphere.center)).collect();
        for &index in touched {
            let Some(instance) = scene.instances.get_mut(index as usize) else { continue };
            if !instance.tags.intersects(DrawableTags::OBJECT) { continue; }
            let Some(&centre) = centres.get(&instance.pick) else { continue };
            let Some(&original) = samples.initial.get(&instance.pick) else { continue };
            let state = out.samples.entry(instance.pick).or_insert_with(|| {
                let old = previous.and_then(|p| p.samples.get(&instance.pick)).copied().unwrap_or(original);
                if old.centre == centre {
                    return old;
                }
                let location = blam_sim::cubemaps::cubemap::cluster_at(&loaded.level, centre);
                samples.search(centre, location, Some(old))
            });
            instance.cluster = state.location;
            instance.cubemap = state.choice.map(|s| s.bitmap_index);
        }
        out
    }
}

/// Per placed object (by [`Halo3LevelObjects::objects`](blam_sim::objects::object_placement::LevelObjects::objects) index, as
/// [`level_object_lights`]): its change colours as B-7 resolves them, and its
/// definition's change colour count (at most 4).
///
/// For example, ca_relic's spawn points (`objects\multi\spawning\*.scenery`)
/// have one change colour. Its only weighted initial permutation is blue,
/// which their `srf_constant_change_color` materials read as primary_cc:
/// Sapien draws them blue.
pub fn level_object_change_colors(objects: &Halo3LevelObjects) -> Vec<([[f32; 3]; 4], u8)> {
    (0..objects.objects.len())
        .map(|index| {
            let count = objects.definition_of(index).map_or(0, |definition| definition.change_colors.len().min(4) as u8);
            (objects.objects[index].change_colors, count)
        })
        .collect()
}

impl H4ObjectLighting {
    fn light(&self, instance: Option<&Instance>) -> H4PassLight {
        match instance.map(|instance| instance.lighting) {
            Some(InstanceLighting::Probe(index)) => self.lights.get(index as usize).copied().unwrap_or(H4PassLight::DEFAULT),
            _ => H4PassLight::DEFAULT,
        }
    }
}

impl H4LevelGlobals for H4ObjectLighting {
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
        let _ = view;
        let light = self.light(instance);
        let floats = |value: [f32; 4]| Some(Gen3Value::Floats(value));
        match name {
            "ps_lighting_constants" => Some(Gen3Value::FloatArray(light.vmf.to_vec())),
            "ps_model_sh_lighting" => Some(Gen3Value::FloatArray(light.sh.to_vec())),
            "ps_floating_shadow_light_direction" => light.sun.and_then(|(d, _)| floats([d[0], d[1], d[2], 0.0])),
            "ps_floating_shadow_light_intensity" => light.sun.and_then(|(_, i)| floats([i[0], i[1], i[2], 0.0])),
            "ps_boolean_using_floating_sun" => Some(Gen3Value::Integer(i32::from(light.sun.is_some()))),
            "ps_boolean_using_analytic_light" | "ps_boolean_using_analytic_light_gobo" | "ps_boolean_using_static_lightmap_only" => Some(Gen3Value::Integer(0)),
            "ps_bsp_lightmap_scale_constants" => floats([1.0, light.minimum_direct, 0.0, 0.0]),
            "ps_debug_ambient_intensity" => floats([0.0; 4]),
            _ => h4_frame_value(name),
        }
    }

    /// By the engine's names: the translated interface names the
    /// `texture_sampler_2d` pair's texture `<name>_texture`, as
    /// `H4LevelLighting` reads it. Matched whole, the sharpen falloff (the
    /// pass's `ps_lightmap_sharpen_falloff_texture`) bound the solid stand-in
    /// on every object (F18).
    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        match name.strip_suffix("_texture").unwrap_or(name) {
            "ps_view_shadow_mask" => Some(MaterialTexture::frame(SHADOW_MASK_TARGET, SamplerState::point_clamp())),
            "ps_lightmap_sharpen_falloff" => self.sharpen_falloff.clone(),
            H4_DYNAMIC_CUBEMAP => self.dynamic_cubemaps.texture(instance),
            _ => None,
        }
    }

    fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
        match instance.map(|instance| instance.lighting) {
            Some(InstanceLighting::Probe(index)) => self.change_colors.get(index as usize).copied(),
            _ => None,
        }
    }
}

/// One built material: its scene id, whether its parts blend, the material.
type Built = (MaterialId, PartKind, Arc<H4Material>);

/// The level entries an object material draws: `albedo` then
/// `static_probe` (opaque; `select_mesh_entry_point_for_pass` with the
/// object's probe), `single_pass_single_probe` among the transparents
/// (blended), the GL preview's choices where those are missing. An opaque
/// material drawn among the transparents (`among_transparents`:
/// `H4Submit::draws_opaque_among_transparents`, ZAN-FOG) takes the blended
/// choice: `render_object_mesh_parts` hands its parts to the transparency
/// list alone.
///
/// What `render_object_mesh_parts` hands that list goes through
/// `c_object_renderer::add_transparent_mesh_part` (X360 `0x83B211B0`, H2AMP
/// tag_test M `0x1408F1B90`), which reads the material's `policy`
/// (`GetTransparentPolicy`): `render as decal (cheap)` and `render with
/// material (expensive)` queue the part on the shadowed transparents
/// (`AddShadowedElement`) as `render_transparent_object_mesh_part` (X
/// `0x83B22278`, M `0x1408F4870`), which draws flag 8 as pass 21 and flag 7
/// as pass 20: entry 24 (`single_pass_as_decal`, [`ALBEDO_AS_DECAL`]) and,
/// on the object's probe, entry 33 (`single_pass_shadowed_no_fog_single_probe`,
/// [`SHADOWED_TRANSPARENT`]), as [`shadow_policy_entry`] chooses for a probe.
/// A part flagged `transparent should output depth for DoF` stays on the
/// sorted list whatever the policy: its caller passes
/// [`TransparentShadowPolicy::None`]. The game forces `none` too during a
/// cinematic for a lightable transparent (`cinematic_in_progress`), which a
/// level view never is.
///
/// [`ALBEDO_AS_DECAL`]: crate::render_methods::render_method_submit_halo4::ALBEDO_AS_DECAL
/// [`SHADOWED_TRANSPARENT`]: crate::render_methods::render_method_submit_halo4::SHADOWED_TRANSPARENT
pub fn object_level_entries(blend: AlphaBlendMode, among_transparents: bool, policy: TransparentShadowPolicy, has: &mut dyn FnMut(&str) -> bool) -> Vec<(EntryName, &'static str)> {
    if blend == AlphaBlendMode::Opaque && !among_transparents {
        let mut wanted = Vec::new();
        if has("albedo") && has("static_probe") {
            wanted.push((ALBEDO, "albedo"));
            wanted.push((STATIC_LIGHTING, "static_probe"));
        } else {
            wanted.push((STATIC_LIGHTING, "single_pass_single_probe"));
        }
        wanted
    } else if let Some((entry, technique, _)) = shadow_policy_entry(policy, Halo4Entry::StaticProbe) {
        vec![(entry, technique)]
    } else if has("single_pass_single_probe") {
        vec![(TRANSPARENT, "single_pass_single_probe")]
    } else {
        vec![(TRANSPARENT, "albedo")]
    }
}

/// Halo 4's object meshes (see the module doc). Call [`Self::finish`] after
/// the last build.
pub struct H4ObjectMeshes<'a> {
    source: &'a TagSource,
    shaders: &'a mut H4Shaders,
    names: Option<Rc<blam_tags::text::TagNameIndex>>,
    models: HashMap<String, Option<Arc<LoadedRenderModel>>>,
    materials: HashMap<String, Option<Built>>,
    /// Per material (by shader path) a part flagged `transparent should
    /// output depth for DoF` draws with: its twin on the sorted list where
    /// its `Transparent Shadow Policy` would move it off
    /// ([`object_level_entries`]), else its own build.
    dof_sorted: HashMap<String, Option<Built>>,
    maps: NodeMaps,
    pub notes: Vec<String>,
    /// Opaque materials also build the forward spots' `midnight_spotlight`
    /// entry ([`crate::render_methods::render_method_submit_halo4::SPOTLIGHT`]): set when the level has
    /// forward spots (`crate::render::render_lights_halo4::forward`).
    pub spotlight: bool,
    resolve_reader: TagLoader,
    resolve_caches: crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
    /// Whether each material (by shader path) takes a shield
    /// (`gen3::shield::draws_shield`), for [`Self::shield_source`].
    takes_shield: HashMap<String, bool>,
    /// The nodes the unposed meshes' parts sort by.
    sort_nodes: MeshSortNodes,
}

impl<'a> H4ObjectMeshes<'a> {
    pub fn new(host: &crate::host::Host, source: &'a TagSource, shaders: &'a mut H4Shaders) -> Self {
        Self {
            source,
            shaders,
            names: None,
            models: HashMap::new(),
            materials: HashMap::new(),
            dof_sorted: HashMap::new(),
            maps: NodeMaps::new(),
            notes: Vec::new(),
            spotlight: false,
            resolve_reader: crate::host::loader_for(host, source, true),
            resolve_caches: crate::host::resolve_caches(source),
            takes_shield: HashMap::new(),
            sort_nodes: MeshSortNodes::default(),
        }
    }

    /// The nodes the unposed meshes' parts sort by, for the level's turning
    /// devices ([`crate::render::render_objects::sort_turning_devices`]).
    pub(crate) fn sort_nodes(&self) -> &MeshSortNodes {
        &self.sort_nodes
    }

    /// `model` under `regions` into `scene`: its mesh and any material not
    /// yet built, with its node frame (identity: object space).
    pub fn build(&mut self, scene: &mut Scene, model: &Halo3ObjectModel, regions: &RegionMask) -> Vec<(MeshId, [f32; 12])> {
        self.build_posed(scene, model, regions, None)
    }

    /// [`Self::build`] with the vertices posed by `pose` (skinning rows,
    /// object space; `halo3::objects::pose_preview_vertices`).
    pub fn build_posed(&mut self, scene: &mut Scene, model: &Halo3ObjectModel, regions: &RegionMask, pose: Option<&[[f32; 4]]>) -> Vec<(MeshId, [f32; 12])> {
        match self.try_build(scene, model, regions, pose) {
            Ok(meshes) => meshes,
            Err(why) => {
                self.notes.push(format!("{}: {why}", model.render_model));
                Vec::new()
            }
        }
    }

    /// Every material built takes the split meshes' node maps and `lighting`.
    pub fn finish(&self, lighting: &Arc<dyn H4LevelGlobals>) {
        let maps = Arc::new(self.maps.clone());
        for (_, _, material) in self.materials.values().chain(self.dof_sorted.values()).flatten() {
            material.set_node_maps(Some(Arc::clone(&maps)));
            material.set_level(Arc::clone(lighting));
        }
    }

    /// Every material built poses the level's turning devices per draw.
    pub fn set_device_animations(&self, devices: &crate::render::render_objects::DeviceAnimations) {
        for (_, _, material) in self.materials.values().chain(self.dof_sorted.values()).flatten() {
            material.set_device_animations(Arc::clone(devices));
        }
    }

    /// Every material built reads the level's objects' function values
    /// (`H4Material::set_level_objects`).
    pub fn set_level_objects(&self, objects: &Arc<[crate::render_methods::render_method_submit::Halo3LevelObjectState]>) {
        for (_, _, material) in self.materials.values().chain(self.dof_sorted.values()).flatten() {
            material.set_level_objects(Arc::clone(objects));
        }
    }

    /// Every material built moves the camera-attached sky instances of
    /// `follow` with the camera.
    pub fn set_sky_follow(&self, follow: &Arc<crate::render_methods::render_method_submit_reach::SkyFollow>) {
        for (_, _, material) in self.materials.values().chain(self.dof_sorted.values()).flatten() {
            material.set_sky_follow(Arc::clone(follow));
        }
    }

    /// Materials built (and those that failed).
    pub fn counts(&self) -> (usize, usize) {
        let built = self.materials.values().filter(|m| m.is_some()).count();
        (built, self.materials.len() - built)
    }

    fn model(&mut self, path: &str) -> Result<Arc<LoadedRenderModel>, String> {
        if let Some(known) = self.models.get(path) {
            return known.clone().ok_or_else(|| "did not load (noted at its first build)".to_owned());
        }
        let loaded = self.load_model(path);
        self.models.insert(path.to_owned(), loaded.as_ref().ok().cloned());
        loaded
    }

    fn load_model(&mut self, path: &str) -> Result<Arc<LoadedRenderModel>, String> {
        // A placed object's cloth, as a model of its own (`effects::cloth`).
        if let Some((group, object)) = crate::objects::cloth::cloth_object_of(path) {
            return crate::objects::cloth::load_cloth_preview(crate::host::RenderLoader::host(&self.resolve_reader), self.source, blam_sim::game::game_rules::halo4_engine_game(self.source.game()), group, object).map(Arc::new);
        }
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions, blam_sim::game::game_rules::halo4_engine_game(self.source.game())).map_err(|error| error.to_string())?;
            self.names = Some(Rc::new(names));
        }
        let names = self.names.clone().expect("loaded above");
        // The load's one parse of it, as its other readers see it.
        let tag = crate::host::RenderLoader::host(&self.resolve_reader).read_shared_tag(self.source, path, "render_model", *b"mode")?;
        let key = format!("{path}.render_model");
        let entry = blam_tags::tag_file_backends::TagEntry {
            display_path: key.clone(),
            group_tag: u32::from_be_bytes(*b"mode"),
            group_name: Some(blam_tags::tag_file_backends::intern_group_name("render_model")),
            location: blam_tags::tag_file_backends::TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
            key,
        };
        let settings = blam_sim::tag_files::object_load::ObjectLoadSettings { game_shaders: true, ..Default::default() };
        let data = crate::host::RenderLoader::host(&self.resolve_reader).load_object(&tag, &entry, &names, self.source, &settings)?;
        Ok(data.object().model.clone())
    }

    /// Builds what `wanted` (material index, and whether the batch's part is
    /// flagged `transparent should output depth for DoF`) needs and is not
    /// built yet: each material, and a DoF part's sorted twin
    /// ([`Self::dof_sorted`]).
    fn build_materials(&mut self, scene: &mut Scene, preview: &LoadedRenderModel, wanted: &[(usize, bool)]) {
        let mut fresh: Vec<usize> = Vec::new();
        for &(index, dof) in wanted {
            let Some(material) = preview.materials.get(index) else { continue };
            let path = &material.shader_path;
            let needed = !self.materials.contains_key(path) || (dof && !self.dof_sorted.contains_key(path));
            if needed && !fresh.iter().any(|&known| preview.materials[known].shader_path == *path) {
                fresh.push(index);
            }
        }
        if fresh.is_empty() {
            return;
        }
        let dof_paths: Vec<&str> = wanted.iter().filter(|(_, dof)| *dof).filter_map(|&(index, _)| preview.materials.get(index)).map(|material| material.shader_path.as_str()).collect();
        let subset: Vec<RenderModelMaterial> = fresh.iter().map(|&index| preview.materials[index].clone()).collect();
        let textures = crate::host::RenderLoader::host(&self.resolve_reader).resolve_model_textures(&self.resolve_reader, &mut self.resolve_caches, &subset);
        for (material, resolved) in subset.iter().zip(&textures) {
            let takes = resolved.gen3.as_ref().is_some_and(|gen3| blam_sim::render::render_shield_reach::draws_shield(resolved.shield_only, resolved.never_shield, gen3.decal));
            self.takes_shield.insert(material.shader_path.clone(), takes);
            let path = &material.shader_path;
            let has_preview_pass = resolved.gen3.is_some();
            let unavailable = || resolved.error.clone().unwrap_or_else(|| "no Halo 4 material".to_owned());
            let read = self.resolve_reader.load(path, "material", *b"mat ")
                .map_err(|error| if has_preview_pass { error.to_string() } else { unavailable() })
                .and_then(|tag| {
                    let read = blam_tags::material::Material::from_tag(&tag);
                    let gen3 = resolved.gen3.clone().or_else(|| {
                        resolve_h4_shadow_policy_material(&self.resolve_reader, &tag, &read, &mut self.resolve_caches, true).gen3
                    }).ok_or_else(unavailable)?;
                    Ok((gen3, read))
                });
            let dof = dof_paths.contains(&path.as_str());
            let (gen3, read) = match read {
                Ok(read) => read,
                Err(why) => {
                    self.notes.push(format!("{path}: {why}"));
                    self.materials.entry(path.clone()).or_insert(None);
                    if dof {
                        self.dof_sorted.entry(path.clone()).or_insert(None);
                    }
                    continue;
                }
            };
            let policy = read.transparent_shadow_policy;
            if !self.materials.contains_key(path) {
                let built = self.build_material(scene, path, &gen3, &read.shader, policy);
                self.materials.insert(path.clone(), built);
            }
            if dof && !self.dof_sorted.contains_key(path) {
                // The policy is read only on the way to the transparency
                // list: an opaque material's parts never reach it.
                let among_transparents = gen3.blend != AlphaBlendMode::Opaque || gen3.h4().is_some_and(|submit| submit.draws_opaque_among_transparents());
                let twin = if !has_preview_pass {
                    // A DoF part does not enter the policy queue; its ordinary
                    // material resolve failed, so it still has nothing to draw.
                    None
                } else if policy != TransparentShadowPolicy::None && among_transparents {
                    self.build_material(scene, path, &gen3, &read.shader, TransparentShadowPolicy::None)
                } else {
                    self.materials.get(path).cloned().flatten()
                };
                self.dof_sorted.insert(path.clone(), twin);
            }
        }
    }

    /// One material of `shader` with `gen3` under `policy` ([`object_level_entries`]), added to `scene`.
    fn build_material(&mut self, scene: &mut Scene, path: &str, gen3: &Arc<crate::render_methods::render_method_submit::Gen3Material>, shader: &str, policy: TransparentShadowPolicy) -> Option<Built> {
        let shaders = &mut *self.shaders;
        let among_transparents = gen3.h4().is_some_and(|submit| submit.draws_opaque_among_transparents());
        // A single-pass material's part draws in the albedo pass alone, and
        // an object's is not stamped for the single-pass composite
        // (`part_stencil_reference`): nothing lights it.
        let albedo_only = gen3.draws_albedo_only();
        let mut wanted = if albedo_only {
            vec![(ALBEDO, "albedo")]
        } else {
            object_level_entries(gen3.blend, among_transparents, policy, &mut |technique| shaders.has_technique(shader, technique))
        };
        let kind = match wanted.first().map(|&(entry, _)| entry) {
            Some(ALBEDO_AS_DECAL) => PartKind::TransparentAsDecal,
            Some(SHADOWED_TRANSPARENT) => PartKind::ShadowedTransparent,
            Some(TRANSPARENT) => PartKind::Transparent,
            _ => PartKind::Opaque,
        };
        if self.spotlight && gen3.blend == AlphaBlendMode::Opaque && !among_transparents && !albedo_only && shaders.has_technique(shader, "midnight_spotlight") {
            wanted.push((crate::render_methods::render_method_submit_halo4::SPOTLIGHT, "midnight_spotlight"));
        }
        let made = match wanted.as_slice() {
            [entry @ (ALBEDO_AS_DECAL | SHADOWED_TRANSPARENT, technique)] => {
                build_shadow_policy_material(shaders, shader, gen3.clone(), *entry, H4Vertex::Skinned, |why| {
                    self.notes.push(format!("{path} {technique}: {why}"));
                })
            }
            // The shader's own alpha-tested shadow pass, where it has one.
            _ => H4Material::with_entries(shaders, shader, gen3.clone(), &wanted, &[H4Vertex::Skinned], DepthConvention::Direct, false)
                .map(|made| made.with_shadow_generate(shaders, shader, DepthConvention::Direct)),
        };
        match made {
            Ok(made) => {
                let made = Arc::new(made);
                scene.materials.push(MaterialEntry { passes: made.clone() });
                Some((MaterialId(scene.materials.len() as u32 - 1), kind, made))
            }
            Err(why) => {
                self.notes.push(format!("{path}: {why}"));
                None
            }
        }
    }

    /// The shaders its materials translate through, which a level object's
    /// shield pass shares.
    pub fn shaders(&mut self) -> &mut H4Shaders {
        &mut *self.shaders
    }

    /// The shield's source on `model` under `regions` (posed by `pose`), as
    /// Reach's (`reach::objects::ReachObjectMeshes::shield_source`): the
    /// render parts the region mask draws whose material takes a shield
    /// (`draws_shield`: only for shields, or not refusing them and no
    /// decal). Builds the materials it has not seen.
    pub fn shield_source(
        &mut self,
        scene: &mut Scene,
        model: &Halo3ObjectModel,
        regions: &RegionMask,
        pose: Option<&[[f32; 4]]>,
    ) -> Result<crate::render::render_objects_reach::ShieldSource, String> {
        let preview = self.model(&model.render_model)?;
        let drawn = |region: &str, permutation: &str| {
            let Some(at) = model.regions.iter().position(|(name, _)| name.eq_ignore_ascii_case(region)) else {
                return false;
            };
            let chosen = match regions.permutations.get(at) {
                Some(Some(index)) => usize::from(*index),
                Some(None) => return false,
                None => 0,
            };
            model.regions[at].1.get(chosen).is_some_and(|name| name.eq_ignore_ascii_case(permutation))
        };
        let batches: Vec<_> =
            preview.batches.iter().filter(|batch| matches!(batch.layer, RenderModelLayer::Render) && drawn(&batch.region_name, &batch.permutation_name)).collect();
        let wanted: Vec<(usize, bool)> = batches.iter().map(|batch| (usize::from(batch.material_index), false)).collect();
        self.build_materials(scene, &preview, &wanted);
        let parts = batches
            .iter()
            .filter(|batch| preview.materials.get(usize::from(batch.material_index)).is_some_and(|material| self.takes_shield.get(&material.shader_path).copied().unwrap_or(false)))
            .map(|batch| (batch.index_start, batch.index_count))
            .collect();
        let vertices = match pose {
            Some(rows) => crate::render::render_objects::pose_preview_vertices(&preview.vertices, rows),
            None => preview.vertices.clone(),
        };
        let (min, max) = match pose {
            Some(_) => crate::render::render_objects::preview_vertex_bounds(&vertices, (preview.bounds_min, preview.bounds_max)),
            None => (preview.bounds_min, preview.bounds_max),
        };
        Ok(crate::render::render_objects_reach::ShieldSource { vertices, indices: preview.indices.clone(), parts, bounds: Aabb { min, max } })
    }

    fn try_build(&mut self, scene: &mut Scene, model: &Halo3ObjectModel, regions: &RegionMask, pose: Option<&[[f32; 4]]>) -> Result<Vec<(MeshId, [f32; 12])>, String> {
        let preview = self.model(&model.render_model)?;
        let posed = pose.map(|rows| crate::render::render_objects::pose_preview_vertices(&preview.vertices, rows));
        let source_vertices = posed.as_deref().unwrap_or(&preview.vertices);
        let (bounds_min, bounds_max) = match &posed {
            Some(posed) => crate::render::render_objects::preview_vertex_bounds(posed, (preview.bounds_min, preview.bounds_max)),
            None => (preview.bounds_min, preview.bounds_max),
        };
        // A region at its chosen permutation (the first where the mask says
        // nothing of it), none where it says none (B-5's rule).
        let drawn = |region: &str, permutation: &str| {
            let Some(at) = model.regions.iter().position(|(name, _)| name.eq_ignore_ascii_case(region)) else {
                return false;
            };
            let chosen = match regions.permutations.get(at) {
                Some(Some(index)) => usize::from(*index),
                Some(None) => return false,
                None => 0,
            };
            model.regions[at].1.get(chosen).is_some_and(|name| name.eq_ignore_ascii_case(permutation))
        };
        let batches: Vec<_> = preview
            .batches
            .iter()
            .enumerate()
            .filter(|(_, batch)| matches!(batch.layer, RenderModelLayer::Render) && drawn(&batch.region_name, &batch.permutation_name))
            .map(|(index, batch)| (batch, preview.dof_depth_batches.contains(&index)))
            .collect();
        let wanted: Vec<(usize, bool)> = batches.iter().map(|&(batch, dof)| (usize::from(batch.material_index), dof)).collect();
        self.build_materials(scene, &preview, &wanted);
        let mut parts = Vec::new();
        // The node each part's sort point follows.
        let mut nodes = Vec::new();
        let mut slots = DEFAULT_NODE_SLOTS;
        for (batch, dof) in batches {
            let Some(material) = preview.materials.get(usize::from(batch.material_index)) else { continue };
            let built = if dof { &self.dof_sorted } else { &self.materials };
            let Some(Some((id, kind, made))) = built.get(&material.shader_path) else { continue };
            if let Some(read) = made.node_slots() {
                slots = slots.min(read);
            }
            parts.push(MeshPart {
                index_start: batch.index_start,
                index_count: batch.index_count,
                material: *id,
                kind: *kind,
                sort: batch.sort_position.map(|place| SortPoint::of_batch(place, pose)),
            });
            nodes.push(batch.sort_position.map_or(0, |place| place.node));
        }
        if parts.is_empty() {
            return Ok(Vec::new());
        }
        let spare = slots.saturating_sub(1);
        let mesh = MeshId(scene.meshes.len() as u32);
        let past = source_vertices.iter().any(|v| v.node_indices.iter().zip(v.node_weights).any(|(index, weight)| weight > 0.0 && index.max(0.0) as usize >= spare));
        let (vertices, indices, parts) = if past {
            let split = split_by_node_maps(source_vertices, &preview.indices, parts, spare)?;
            for (part, map) in split.maps.into_iter().enumerate() {
                self.maps.insert((mesh.0, part as u32), map);
            }
            // Position w: the raw vertex colour's red; TEXCOORD5: the raw
            // second UV (`h4_vertex_extra`).
            let extra = |i: usize| split.origins.get(i).map_or(H4VertexExtra::NONE, |&o| h4_vertex_extra(&preview, o as usize));
            (h4_skinned_vertices_with(&split.vertices, &extra, spare)?, split.indices, split.parts)
        } else {
            (h4_skinned_vertices_with(source_vertices, &|i| h4_vertex_extra(&preview, i), spare)?, preview.indices.clone(), parts)
        };
        if pose.is_none() {
            self.sort_nodes.record(mesh, &parts, nodes);
        }
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: h4_skinned_layout(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts,
                streams: Vec::new(),
                bounds: Aabb { min: bounds_min, max: bounds_max },
            },
        });
        Ok(vec![(mesh, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_instance::{DrawableTags, PickId};
    use crate::render::render_mesh::MeshId;

    fn instance(lighting: InstanceLighting) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting,
            cubemap: None,
            fade: Default::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::object(0),
        }
    }

    /// A draw reads its probe's light: the lobes, row 7, the sun and its
    /// flag, the objects' 0.3; an instance with no probe (and a probe past
    /// the table) reads the GL preview's default (the control: a lit object
    /// differs from it), the sky its template's default lobes.
    #[test]
    fn object_draws_read_their_probe() {
        // A probe whose SH is only a DC term: rows 0–2's w carry fC0·c0.
        let mut sh = [[0.0f32; 9]; 3];
        sh[0][0] = 1.0;
        let packed = halo4_pack_sh_constants(&sh, Some([0.0, 0.0, 1.0]), 0.5);
        let lit = H4PassLight { vmf: [[0.5; 4]; 4], sh: packed, sun: Some(([0.0, 0.0, -1.0], [2.0, 2.0, 2.0])), minimum_direct: 0.3 };
        let lighting = H4ObjectLighting { lights: vec![lit, H4PassLight::sky()], sharpen_falloff: None, change_colors: Vec::new(), dynamic_cubemaps: H4DynamicCubemaps::default() };
        let view = View::default();
        let (a, sky, none, past) = (instance(InstanceLighting::Probe(0)), instance(InstanceLighting::Probe(1)), instance(InstanceLighting::None), instance(InstanceLighting::Probe(9)));
        assert_eq!(lighting.global("ps_lighting_constants", &view, Some(&a)), Some(Gen3Value::FloatArray(vec![[0.5; 4]; 4])));
        assert_eq!(lighting.global("ps_boolean_using_floating_sun", &view, Some(&a)), Some(Gen3Value::Integer(1)));
        assert_eq!(lighting.global("ps_floating_shadow_light_intensity", &view, Some(&a)), Some(Gen3Value::Floats([2.0, 2.0, 2.0, 0.0])));
        assert_eq!(lighting.global("ps_bsp_lightmap_scale_constants", &view, Some(&a)), Some(Gen3Value::Floats([1.0, 0.3, 0.0, 0.0])));
        let Some(Gen3Value::FloatArray(rows)) = lighting.global("ps_model_sh_lighting", &view, Some(&a)) else { panic!("sh rows") };
        assert_eq!(rows, packed.to_vec());
        assert!(rows[0][3] > 0.0 && rows[1][3] == 0.0, "red's DC term only");
        assert_eq!(rows[7], [0.0, 0.0, -1.0, 1.0], "−normal, confidence below 1");
        // The control: the default probe's rows are the cleared ones, not the sample's.
        assert_eq!(lighting.global("ps_model_sh_lighting", &view, Some(&none)), Some(Gen3Value::FloatArray(DEFAULT_SH.to_vec())));
        assert_eq!(lighting.global("ps_lighting_constants", &view, Some(&sky)), Some(Gen3Value::FloatArray(DEFAULT_LIGHTING.to_vec())));
        assert_ne!(DEFAULT_LIGHTING, blam_sim::scenario::scenario_lightmap_halo4::CLEARED_VMF, "control: the template's lobes are not the cleared sample's");
        for unlit in [&none, &past] {
            assert_eq!(lighting.global("ps_lighting_constants", &view, Some(unlit)), Some(Gen3Value::FloatArray(H4_DEFAULT_VMF.to_vec())));
            assert_eq!(lighting.global("ps_boolean_using_floating_sun", &view, Some(unlit)), Some(Gen3Value::Integer(0)));
        }
        assert_ne!(lighting.global("ps_lighting_constants", &view, Some(&a)), lighting.global("ps_lighting_constants", &view, Some(&none)));
        assert!(lighting.texture("ps_view_shadow_mask", Some(&a)).is_some_and(|t| t.frame_target() == Some(SHADOW_MASK_TARGET)));
    }

    /// A placed object's draw reads its own change colours and count.
    /// The control is a draw with no object (no probe) and one past the
    /// table: both stay unanswered, so `draw_values` keeps white and a count of 0.
    #[test]
    fn object_draws_read_their_change_colors() {
        let blue = [[0.095, 0.216, 0.527], [1.0; 3], [1.0; 3], [1.0; 3]];
        let lighting = H4ObjectLighting { lights: vec![H4PassLight::DEFAULT], sharpen_falloff: None, change_colors: vec![(blue, 1)], dynamic_cubemaps: H4DynamicCubemaps::default() };
        let (a, none, past) = (instance(InstanceLighting::Probe(0)), instance(InstanceLighting::None), instance(InstanceLighting::Probe(9)));
        assert_eq!(lighting.object_change_colors(Some(&a)), Some((blue, 1)));
        assert_eq!(lighting.object_change_colors(Some(&none)), None);
        assert_eq!(lighting.object_change_colors(Some(&past)), None);
        assert_eq!(lighting.object_change_colors(None), None);
    }

    /// The pass's `ps_lightmap_sharpen_falloff_texture` binds the
    /// rasterizer's falloff bitmap (F18: matched whole it fell to the solid
    /// stand-in); the mask answers by either spelling. The control: a name
    /// the objects bind nothing for stays unanswered.
    #[test]
    fn object_textures_answer_the_translated_names() {
        let falloff = MaterialTexture::frame(SHADOW_MASK_TARGET, SamplerState::point_clamp());
        let lighting = H4ObjectLighting { lights: Vec::new(), sharpen_falloff: Some(falloff.clone()), change_colors: Vec::new(), dynamic_cubemaps: H4DynamicCubemaps::default() };
        let a = instance(InstanceLighting::Probe(0));
        assert_eq!(lighting.texture("ps_lightmap_sharpen_falloff_texture", Some(&a)).map(|t| t.key), Some(falloff.key));
        assert!(lighting.texture("ps_view_shadow_mask_texture", Some(&a)).is_some_and(|t| t.frame_target() == Some(SHADOW_MASK_TARGET)));
        assert!(lighting.texture("ps_bsp_lightprobe_hdr_color_texture", Some(&a)).is_none());
    }

    /// An object binds image `cubemap` (0 without a sample) of its cluster's
    /// BSP's `bsp specific cubemap`. The controls: no cluster, a BSP without
    /// a cubemap, and an index past the bitmap's images bind nothing.
    #[test]
    fn objects_bind_their_bsps_cubemap() {
        let source = LevelSource { host: crate::host::test_host(), tags_root: "/h2a/tags".into(), game: blam_tags::game::GameId::Halo2Amp, definitions_root: "/defs".into(), kit_root: None };
        let path = "levels\\sway\\ca_relic\\textures\\ca_relic_cubemap";
        let mut cubemaps = H4DynamicCubemaps::default();
        cubemaps.insert(&source, 0, path, 0);
        let at = |cluster: Option<(u8, u16)>, cubemap: Option<u16>| Instance { cluster, cubemap, ..instance(InstanceLighting::Probe(0)) };
        let bound = cubemaps.texture(Some(&at(Some((0, 1)), None))).expect("the BSP's cube");
        assert_eq!(bound.key, crate::cubemaps::cubemap::cubemap_texture_key(&source.tags_root, &CubemapChoice::Bitmap { path: path.into(), image: 0 }));
        assert_eq!(bound.sampler, cubemap_sampler());
        assert!(cubemaps.texture(Some(&at(None, None))).is_none(), "control: no cluster");
        assert!(cubemaps.texture(Some(&at(Some((1, 0)), None))).is_none(), "control: a BSP without a cubemap");
        assert!(cubemaps.texture(Some(&at(Some((0, 1)), Some(1)))).is_none(), "control: past the bitmap's one image");
        assert!(cubemaps.texture(None).is_none());
        assert!(cubemaps.structure(0, None).is_none(), "an empty cluster list is NONE");
        assert_eq!(cubemaps.structure(0, Some(0)).unwrap().key, bound.key);
        cubemaps.insert(&source, 2, "levels\\second", 1);
        assert!(cubemaps.structure(2, Some(0)).is_none(), "never borrow another BSP's image");
        assert_eq!(cubemaps.structure(2, Some(1)).unwrap().key.image, 1);
        let lighting = H4ObjectLighting { lights: Vec::new(), sharpen_falloff: None, change_colors: Vec::new(), dynamic_cubemaps: cubemaps };
        assert_eq!(lighting.texture(H4_DYNAMIC_CUBEMAP, Some(&at(Some((0, 1)), None))).map(|t| t.key), Some(bound.key));
    }

    /// Opaque materials draw albedo + `static_probe` in the level, blended
    /// ones the single-pass probe; a shader without `static_probe` takes the
    /// single pass (the control: with it, it does not).
    #[test]
    fn object_entries_follow_the_level_passes() {
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, false, TransparentShadowPolicy::None, &mut |_| true), vec![(ALBEDO, "albedo"), (STATIC_LIGHTING, "static_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, false, TransparentShadowPolicy::None, &mut |t| t != "static_probe"), vec![(STATIC_LIGHTING, "single_pass_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::AlphaBlend, false, TransparentShadowPolicy::None, &mut |_| true), vec![(TRANSPARENT, "single_pass_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::Additive, false, TransparentShadowPolicy::None, &mut |_| false), vec![(TRANSPARENT, "albedo")]);
    }

    /// ZAN-FOG: an opaque material that disables the atmosphere fog (the
    /// H2AMP ca_zanzibar sky background and ocean) draws once among the
    /// transparents through its single pass, with no albedo or lighting
    /// pass (MCC capture: one `DrawIndexed(783, 7656)` for the ocean, in
    /// "transparents > sky", after the screen fog). The control: the same
    /// material without the flag keeps albedo + `static_probe`.
    #[test]
    fn an_opaque_no_fog_material_draws_once_among_the_transparents() {
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, true, TransparentShadowPolicy::None, &mut |_| true), vec![(TRANSPARENT, "single_pass_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, false, TransparentShadowPolicy::None, &mut |_| true), vec![(ALBEDO, "albedo"), (STATIC_LIGHTING, "static_probe")]);
    }

    /// `add_transparent_mesh_part` (X360 `0x83B211B0`, H2AMP M `0x1408F1B90`)
    /// reads the material's `Transparent Shadow Policy`: a blended object
    /// part of `render as decal (cheap)` draws `single_pass_as_decal` into the
    /// albedo, one of `render with material (expensive)` its probe's
    /// `single_pass_shadowed_no_fog_single_probe` among the shadowed
    /// transparents (pass 20 → entry 33), neither among the sorted ones. Its
    /// opaque-no-fog parts reach the same list, so they read it too. The
    /// controls: `none` keeps the sorted single pass; an opaque material
    /// never reaches the list; a shader without the technique still queues
    /// the policy entry instead of requesting a sorted single pass.
    #[test]
    fn object_transparents_follow_their_shadow_policy() {
        let decal = TransparentShadowPolicy::RenderAsDecal;
        let material = TransparentShadowPolicy::RenderWithMaterial;
        assert_eq!(object_level_entries(AlphaBlendMode::AlphaBlend, false, decal, &mut |_| true), vec![(ALBEDO_AS_DECAL, "single_pass_as_decal")]);
        assert_eq!(object_level_entries(AlphaBlendMode::AlphaBlend, false, material, &mut |_| true), vec![(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, true, material, &mut |_| true), vec![(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::AlphaBlend, false, TransparentShadowPolicy::None, &mut |_| true), vec![(TRANSPARENT, "single_pass_single_probe")]);
        assert_eq!(object_level_entries(AlphaBlendMode::Opaque, false, material, &mut |_| true), vec![(ALBEDO, "albedo"), (STATIC_LIGHTING, "static_probe")]);
        assert_eq!(
            object_level_entries(AlphaBlendMode::AlphaBlend, false, material, &mut |t| t != "single_pass_shadowed_no_fog_single_probe"),
            vec![(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_single_probe")]
        );
    }
}
