//! A Halo CE level's placed objects and skies on the wgpu renderer: each
//! object's gbxmodel loaded as the object preview loads it, its shaders
//! resolved by the GL preview's CE resolve into dx9 passes
//! ([`CePassMaterial`]), one mesh per model shared by every object of it,
//! placed by the placement's matrix and lit by CE-E's object lighting
//! (`Halo1LevelAssembly::object_lights`, `lights_prepare_for_object_static`
//! MCC `0x7FAEE0`); and each sky's model, drawn first, at the camera.
//!
//! The game:
//! - Objects (pass 3, `render_objects` MCC `0x830B60`) draw their opaque
//!   parts with depth written; their transparent parts queue into the
//!   shared transparent sort (1-ce §1.2, §8.2). A lit model stage takes the
//!   object's `render_lighting`: ambient, two distant lights (c21–c25 of
//!   `model.vsh`, the GL preview's rows 4–7; [`CeLighting`]).
//! - The sky (pass 1, `render_sky` MCC `0x831FC0`, 1-ce §4.3): the camera
//!   cluster's sky when it has a model; its node orientations the default
//!   ones with the sky's `animations` overlays applied on the scene clock
//!   (`sky_animation`, G-CE2); placed at `camera + (p −
//!   camera) / 1024`; drawn immediately in part order with the depth test
//!   off (geometry flag bit 3) and each pass's own blend, white lighting.
//!
//! Region permutations follow the placement's `desired permutation`
//! ([`ce_region_permutation`], `object_choose_random_region_permutations`
//! MCC `0x8068A0`, 2-ce §1.4): a region takes its permutation named
//! `-<variant>`, else one with no number; where the game draws at random
//! (no variant, or several candidates, on the global seed) the first
//! candidate is taken. The objects' fog constants come from the level view
//! per draw (3-ce §A.2.5).
//!
//! W10b: each object's functions run on the scene clock
//! (`object_compute_function_values`, the GL preview's `CeObjectFunctions`,
//! inputs at rest with a device's power and position as the scenario places
//! it, 57 ticks a datum apart); its `modifier shader` draws over every part
//! as the GL preview's hologram layer does (`render_object_list`); its
//! dynamic `light` attachments are placed at their markers
//! (`dynamic_lights`) and the two that reach it light it (c15–c20); a
//! shadow caster gets a mirror mesh for its shadow map (`shadows`). G-CE3:
//! its lights with a `lens flare` (dynamic or not) submit a flare at every
//! instance of their marker (`level_flare::ce_object_light_flares`).
//!
//! P3-F1: each object is built by [`ce_build_level_object`], alone or in
//! the level's loop (the same call), from a placement and its creation
//! passed in, so an edit rebuilds one object from the document's
//! placement; [`CeObjectLighting`] resamples one object's lighting with
//! the engine's per-object rule, and [`ce_apply_object_build`] patches the
//! level's object tables.
//!
//! Not here (noted): the bind pose for objects (no animation), a pass's
//! `numeric` show test at the object's outputs (taken at
//! rest, outputs 0, when the shared mesh is built).

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use blam_sim::objects::object_placement::CreatedObject;
use blam_sim::scenario::scenario::Placement;
use blam_sim::objects::object_attachments_halo1::Halo1ShadowMatrix;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1LevelAssembly, halo1_camera_cluster};
use blam_sim::scenario::scenario_zone_state::Level;

use blam_sim::objects::lights_halo1::dynamic_light::{CeDynamicLight, CeLightLooks, ce_object_lights, ce_object_point_lights};
use blam_sim::objects::lights_halo1::level_flare::{CeLightFlare, ce_object_light_flares};
use blam_sim::objects::object_definitions_halo1::{DefinitionFacts, ce_region_permutation, change_colors, definition_facts, function_state};
use blam_sim::render::render_objects_static_lighting_halo1::{Halo1LightingBsp, Halo1ObjectLight, halo1_definition_flags_read, halo1_object_light_at};
use blam_sim::render::render_sky_halo1::{CeSkyAnimation, SkyAnimationRead, animation_weights, scenery_draw, scenery_permutation};
use crate::render::render_picking::skinned_vertex_position;
use blam_tags::math::RealPoint3d;
use crate::render::render_lightmap_shadows_halo1::CasterInput;
use crate::render::render_lightmap_shadows_halo1::CeShadowMapMaterial;
use crate::render::render_lightmap_shadows_halo1::shadow_map_source;
use blam_sim::render::render_objects_static_lighting_halo1::object_may_cast_shadow;
use blam_sim::objects::object_markers_halo1::CeMarker;
use blam_sim::objects::object_markers_halo1::CeObjectMarkers;
use blam_sim::models::models::RenderModelMaterial;

use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render_methods::render_method_submit_halo1::materials::CeLighting;
use crate::render_methods::render_method_submit_halo1::materials::CeObjectValues;
use crate::render_methods::render_method_submit_halo1::materials::CePassMaterial;
use crate::render_methods::render_method_submit_halo1::materials::DECAL;
use crate::render_methods::render_method_submit_halo1::materials::OPAQUE;
use crate::render_methods::render_method_submit_halo1::materials::TRANSPARENT;
use crate::render_methods::render_method_submit_halo1::materials::complex_fog;
use crate::rasterizer::dx9::compile_vertex_shaders::Dx9VertexStage;
use crate::render::views::object_view_halo1::object_vertices;
use crate::render_methods::render_method_submit_halo1::plain_fallback::CePlainFallback;
use crate::render_methods::render_method_submit_halo1::plain_fallback::DRAWN_PLAINLY;
use crate::render_methods::render_method_submit_halo1::plain_fallback::fallback_map;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::render_methods::material_resolve::slots::TextureSlot;
use blam_sim::models::models::LoadedRenderModel;
use blam_sim::models::models::RenderModelLayer;
use blam_sim::render::render_transparents_dx9::sort_points;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::render_methods::render_method_submit_dx9::Dx9Fragment;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::host::RenderLoader as _;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use blam_sim::objects::object_placement::placement_transform;
use crate::rasterizer::rasterizer_states::CompareKey;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use blam_tags::tag_file_backends::TagSource;

/// The pick kind of a sky's instances (objects are `PickId::object`).
pub const SKY_PICK_KIND: u8 = 7;

/// What a model's materials became: its preview material index → the
/// scene materials of its passes, in pass order, each with its part kind.
type BuiltMaterials = HashMap<usize, Vec<(MaterialId, PartKind)>>;

/// A gbxmodel as the object preview loads it, and its records.
struct LoadedModel {
    preview: Arc<LoadedRenderModel>,
    vertices: Arc<[u8]>,
    indices: Arc<[u32]>,
}

/// (model, sky, variant, modifier shader): what one object mesh is built from.
type MeshKey = (String, bool, Option<i32>, Option<String>);

/// The objects and skies of a level, built.
#[derive(Default)]
pub struct CeLevelObjects {
    /// Scene instances of the objects, in order.
    pub instances: std::ops::Range<u32>,
    /// Objects placed (with at least one part drawn).
    pub placed: usize,
    /// Distinct models meshed.
    pub models: usize,
    pub materials: Vec<Arc<CePassMaterial>>,
    /// Per level object (`Level::objects` order): what its draws read.
    pub values: Arc<Vec<Arc<CeObjectValues>>>,
    /// Per scenario sky with a model that built: its index and its scene
    /// instances.
    pub skies: Vec<(u16, Vec<u32>)>,
    /// The skies whose `animations` the game applies: index and overlays.
    pub sky_animations: Vec<(u16, Arc<CeSkyAnimation>)>,
    /// The placed objects' dynamic lights, in the world.
    pub lights: Vec<Arc<CeDynamicLight>>,
    /// The lens flares the placed objects' lights submit, one per marker
    /// instance (`level_flare::ce_object_light_flares`; G-CE3), which
    /// `flares::ce_place_flares` takes.
    pub light_flares: Vec<CeLightFlare>,
    /// The shadow casters' inputs (`shadows::ce_place_shadows` places them).
    pub casters: Vec<CasterInput>,
    /// Objects drawn with a `modifier shader` over them.
    pub modified: usize,
    /// Per level object: its bounding sphere `(centre, radius)`
    /// (`halo1_object_sphere`), which the lights and the shadows read.
    pub spheres: Vec<([f32; 3], f32)>,
    pub notes: Vec<String>,
}

/// Loads, resolves and meshes the level's models once each.
pub struct CeObjectBuilder<'a> {
    source: &'a TagSource,
    names: Option<Rc<blam_tags::text::TagNameIndex>>,
    reader: TagLoader,
    caches: ResolveCaches,
    models: HashMap<String, Option<Rc<LoadedModel>>>,
    /// (model, sky, variant, modifier shader) → its mesh, or nothing when no
    /// part built.
    meshes: HashMap<MeshKey, Option<MeshId>>,
    /// (model, variant) → its shadow mirror (`shader_model` parts' map pass).
    shadow_meshes: HashMap<(String, Option<i32>), Option<MeshId>>,
    /// The mirrors' map passes by material, for an animated caster's posed
    /// copies ([`Self::posed_shadow_mesh`]).
    shadow_materials: HashMap<MaterialId, Arc<CeShadowMapMaterial>>,
    shadow_source: Option<Arc<str>>,
    pub materials: Vec<Arc<CePassMaterial>>,
    /// The level's view fog: object passes built with it take their fog
    /// constants per draw.
    pub fog: Option<Arc<CeLevelView>>,
    /// Units' integrated lights switched on (the function inputs
    /// `integrated light toggle` and `integrated light power` 1, a light
    /// turned on with a full charge); off by default (their resting
    /// inputs, at which the kit's flashlights and headlights are black), as
    /// a level starts.
    pub integrated_lights_on: bool,
    pub notes: Vec<String>,
}

impl<'a> CeObjectBuilder<'a> {
    /// [`Self::in_kit`] for a kit laid out by default.
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(host: &crate::host::Host, source: &'a TagSource) -> Self {
        Self::in_kit(host, source, None)
    }

    /// A builder reading `source`, for a kit whose root folder is `kit_root`
    /// (`None`: the tags folder's parent), where Game Shaders find Halo CE's
    /// shader source.
    pub fn in_kit(host: &crate::host::Host, source: &'a TagSource, kit_root: Option<std::path::PathBuf>) -> Self {
        Self {
            source,
            names: None,
            reader: {
                let mut reader = crate::host::loader_for(host, source, true);
                crate::host::set_kit_root(&mut reader, kit_root);
                reader
            },
            caches: crate::host::resolve_caches(source),
            models: HashMap::new(),
            meshes: HashMap::new(),
            shadow_meshes: HashMap::new(),
            shadow_materials: HashMap::new(),
            shadow_source: None,
            materials: Vec::new(),
            fog: None,
            integrated_lights_on: false,
            notes: Vec::new(),
        }
    }

    fn model(&mut self, path: &str) -> Option<Rc<LoadedModel>> {
        if let Some(known) = self.models.get(path) {
            return known.clone();
        }
        let loaded = match self.load_model(path) {
            Ok(loaded) => Some(Rc::new(loaded)),
            Err(why) => {
                self.notes.push(format!("{path}: {why}"));
                None
            }
        };
        self.models.insert(path.to_owned(), loaded.clone());
        loaded
    }

    fn load_model(&mut self, path: &str) -> Result<LoadedModel, String> {
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions, blam_tags::game::GameId::HaloCe).map_err(|error| error.to_string())?;
            self.names = Some(Rc::new(names));
        }
        let names = self.names.clone().expect("loaded above");
        let tag = crate::host::RenderLoader::host(&self.reader).read_tag(self.source, path, "gbxmodel", *b"mod2").map_err(|error| error.to_string())?;
        let key = format!("{path}.gbxmodel");
        let entry = blam_tags::tag_file_backends::TagEntry {
            display_path: key.clone(),
            group_tag: u32::from_be_bytes(*b"mod2"),
            group_name: Some(blam_tags::tag_file_backends::intern_group_name("gbxmodel")),
            location: blam_tags::tag_file_backends::TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
            key,
        };
        let settings = blam_sim::tag_files::object_load::ObjectLoadSettings { game_shaders: true, kit_root: self.reader.kit_root(), ..Default::default() };
        let data = crate::host::RenderLoader::host(&self.reader).load_object(&tag, &entry, &names, self.source, &settings)?;
        let model = &data.object().model;
        let vertices = object_vertices(&model.vertices)?;
        Ok(LoadedModel { vertices: Arc::from(vertices), indices: Arc::from(model.indices.as_slice()), preview: model.clone() })
    }

    /// The scene materials of `preview`'s materials the drawn batches name:
    /// each pass of the opaque layer (`Dx9Layer::Lightmap`: the object path
    /// with the engine's lighting; blended passes as decals) and of the
    /// transparent layer. A sky's every pass draws in the sky stage, its
    /// depth test off.
    fn build_materials(&mut self, scene: &mut Scene, preview: &LoadedRenderModel, wanted: &[usize], sky: bool, modifier: Option<&RenderModelMaterial>) -> BuiltMaterials {
        let indices: Vec<usize> = wanted.iter().copied().filter(|&index| index < preview.materials.len()).collect();
        let mut subset: Vec<_> = indices.iter().map(|&index| preview.materials[index].clone()).collect();
        // The object's `modifier shader`, last: the resolve's finish hands its
        // transparent passes to every material's hologram layer
        // (`share_object_layers`), drawn over each part.
        subset.extend(modifier.cloned());
        let resolved = crate::host::RenderLoader::host(&self.reader).resolve_model_textures(&self.reader, &mut self.caches, &subset);
        let layout = skinned_layout().id();
        let outputs = [0.0f32; 4];
        let shows = |pass: &&Dx9DrawPass| pass.numeric.as_ref().is_none_or(|numeric| numeric.shows(&outputs));
        let mut built = BuiltMaterials::new();
        for ((&index, material), textures) in indices.iter().zip(&subset).zip(&resolved) {
            if material.overlays_object() {
                self.notes.push(format!("{}: a modifier shader, not drawn", material.shader_path));
                continue;
            }
            let opaque = textures.dx9_layers[Dx9Layer::Lightmap as usize].iter().filter(shows).map(|pass| {
                let entry = if sky { TRANSPARENT } else if pass.blend.is_some() { DECAL } else { OPAQUE };
                (pass, entry, PartKind::Opaque)
            });
            let transparent = textures.dx9_layers[Dx9Layer::Transparent as usize].iter().filter(shows).map(|pass| (pass, TRANSPARENT, PartKind::Transparent));
            let overlay = textures.dx9_layers[Dx9Layer::Hologram as usize].iter().filter(|_| !sky).filter(shows).map(|pass| (pass, TRANSPARENT, PartKind::Transparent));
            let mut made = Vec::new();
            let mut failed = None;
            for (pass, entry, kind) in opaque.chain(transparent).chain(overlay) {
                let mut pass = pass.clone();
                if !sky
                    && self.fog.is_some()
                    && pass.stage == Dx9VertexStage::CeModel
                    && let Some(text) = complex_fog(&pass.fragment)
                {
                    pass.fragment = Dx9Fragment::from(text);
                }
                match CePassMaterial::new(pass, entry, layout, false) {
                    Ok(material) => {
                        if let Some(fog) = self.fog.as_ref().filter(|_| !sky) {
                            material.set_fog(Arc::clone(fog));
                        }
                        let material = if sky {
                            // Geometry flag bit 3: no depth test, no write.
                            material.with_state(|state| {
                                state.depth_compare = CompareKey::new(wgpu::CompareFunction::Always);
                                state.depth_write = false;
                            })
                        } else {
                            material
                        };
                        made.push((material, kind));
                    }
                    Err(why) => {
                        failed = Some(why);
                        break;
                    }
                }
            }
            // A material whose passes could not be made (one failed, or Game
            // Shaders could not translate its shader at all) is drawn
            // plainly rather than not at all (issue 18).
            let untranslated = textures.dx9_layers.iter().all(Vec::is_empty).then(|| textures.game_shaders_error.clone()).flatten();
            if let Some(why) = failed.or(untranslated) {
                self.notes.push(format!("{}: {why}{DRAWN_PLAINLY}", material.shader_path));
                // Its resolved base map, else the shader's first map (a sky's
                // generic shader has no base slot).
                let base = textures.slots[TextureSlot::Base as usize].as_ref().map(|image| Arc::new(Image::Flat(image.clone()))).or_else(|| {
                    let path = fallback_map(&self.reader, material.shader_group.to_be_bytes(), &material.shader_path)?;
                    blam_sim::bitmaps::bitmap_images::decode_game_image(&self.reader, &path, blam_tags::bitmap::SamplerKind::Texture2D, 0)
                });
                let entry = if sky { TRANSPARENT } else { OPAQUE };
                let mut fallback = CePlainFallback::new(entry, layout, base.as_ref());
                if sky {
                    // As the sky's own passes: no depth test, no write.
                    fallback = fallback.with_state(|state| {
                        state.depth_compare = CompareKey::new(wgpu::CompareFunction::Always);
                        state.depth_write = false;
                    });
                }
                let id = MaterialId(scene.materials.len() as u32);
                scene.materials.push(MaterialEntry { passes: Arc::new(fallback) });
                built.insert(index, vec![(id, PartKind::Opaque)]);
                continue;
            }
            if made.is_empty() {
                continue;
            }
            let ids = made
                .into_iter()
                .map(|(material, kind)| {
                    let id = MaterialId(scene.materials.len() as u32);
                    let material = Arc::new(material);
                    scene.materials.push(MaterialEntry { passes: material.clone() });
                    self.materials.push(material);
                    (id, kind)
                })
                .collect();
            built.insert(index, ids);
        }
        built
    }

    /// `path`'s mesh (once per model and sky flag): the batches of each
    /// region's first permutation, a part per pass, transparent parts
    /// sorting from their batch's point.
    pub fn mesh(&mut self, scene: &mut Scene, path: &str, sky: bool) -> Option<MeshId> {
        self.mesh_of_variant(scene, path, sky, None, None)
    }

    /// [`Self::mesh`] with each region at the permutation `variant` (the
    /// placement's `desired permutation`) picks, and the object's `modifier
    /// shader` (group, path) drawn over every part.
    pub fn mesh_of_variant(&mut self, scene: &mut Scene, path: &str, sky: bool, variant: Option<i32>, modifier: Option<&(u32, String)>) -> Option<MeshId> {
        let key = (path.to_owned(), sky, variant.filter(|v| *v > 0), modifier.map(|(_, path)| path.to_ascii_lowercase()));
        if let Some(known) = self.meshes.get(&key) {
            return *known;
        }
        let overlay = modifier.map(|(group, shader)| RenderModelMaterial {
            shader_path: shader.clone(),
            shader_group: *group,
            ce: blam_sim::render::render_method_resolve_halo1::CeMaterialLook { overlay: true, permutation: 0 },
            ..RenderModelMaterial::default()
        });
        let made = self.make_mesh(scene, path, sky, key.2, overlay.as_ref());
        self.meshes.insert(key, made);
        made
    }

    /// The reader every model and shader is read through.
    #[cfg(any(test, feature = "test-support"))]
    pub fn reader(&self) -> &TagLoader {
        &self.reader
    }

    /// `path`'s model's nodes as the object preview loads them (the order
    /// its vertices' node indices name).
    pub fn nodes(&mut self, path: &str) -> Option<Vec<blam_sim::models::render_model_markers::RenderModelPreviewNode>> {
        Some(self.model(path)?.preview.nodes.clone())
    }

    /// The markers of `path`'s model under its first permutations
    /// (`object_get_marker_by_name`), its origin where a name finds none.
    pub fn markers(&mut self, path: &str) -> Option<CeObjectMarkers> {
        let loaded = self.model(path)?;
        let preview = &*loaded.preview;
        let picks = blam_sim::models::models::selection_of(preview, None);
        Some(CeObjectMarkers::of_markers(&preview.markers, &preview.regions, &picks, CeMarker::ORIGIN))
    }

    /// `path`'s shadow mirror (once per model and variant): its drawn
    /// batches' `shader_model` parts, each through its shader's map pass
    /// (`rasterizer_environment_shadow_model_draw` MCC `0x85D370`: base map
    /// alpha-tested at 127 unless `not alpha-tested`, culled unless
    /// `two-sided`, the maps' `map u-scale`/`v-scale` as the shader's
    /// postprocess leaves them, `ce::shaders::map_scale`).
    pub fn shadow_mesh(&mut self, scene: &mut Scene, path: &str, variant: Option<i32>) -> Option<MeshId> {
        let key = (path.to_owned(), variant.filter(|v| *v > 0));
        if let Some(known) = self.shadow_meshes.get(&key) {
            return *known;
        }
        let made = self.make_shadow_mesh(scene, path, key.1);
        self.shadow_meshes.insert(key, made);
        made
    }

    /// [`Self::shadow_mesh`] for one animated caster: the same vertices and
    /// parts (no new GPU buffers: the mesh cache keys on the data), each part
    /// on its own copy of the map pass skinned by `animation`.
    pub fn posed_shadow_mesh(&mut self, scene: &mut Scene, path: &str, variant: Option<i32>, animation: &Arc<CeSkyAnimation>) -> Option<MeshId> {
        let still = self.shadow_mesh(scene, path, variant)?;
        let mut desc = scene.meshes[still.0 as usize].desc.clone();
        for part in &mut desc.parts {
            let plain = self.shadow_materials.get(&part.material)?;
            let id = MaterialId(scene.materials.len() as u32);
            scene.materials.push(MaterialEntry { passes: Arc::new(plain.posed(Arc::clone(animation))) });
            part.material = id;
        }
        let id = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry { desc });
        Some(id)
    }

    fn make_shadow_mesh(&mut self, scene: &mut Scene, path: &str, variant: Option<i32>) -> Option<MeshId> {
        use blam_sim::tag_files::tag_fields::has_flag_in_any;
        let loaded = self.model(path)?;
        let preview = &*loaded.preview;
        let source = Arc::clone(self.shadow_source.get_or_insert_with(|| Arc::from(shadow_map_source())));
        let mut by_material: HashMap<usize, Option<MaterialId>> = HashMap::new();
        let mut parts = Vec::new();
        for batch in preview.batches.iter().filter(|batch| batch.layer == RenderModelLayer::Render) {
            let drawn = match preview.regions.iter().find(|r| r.name.eq_ignore_ascii_case(&batch.region_name)) {
                Some(r) => ce_region_permutation(&r.permutations, variant).is_some_and(|chosen| chosen.eq_ignore_ascii_case(&batch.permutation_name)),
                None => true,
            };
            if !drawn {
                continue;
            }
            let index = usize::from(batch.material_index);
            let material = *by_material.entry(index).or_insert_with(|| {
                let shader = preview.materials.get(index)?;
                if shader.shader_group != u32::from_be_bytes(*b"soso") || shader.shader_path.is_empty() {
                    return None;
                }
                let tag = self.reader.load(&shader.shader_path, "shader_model", *b"soso").ok()?;
                let root = tag.root();
                let raw = |name: &str| root.read_real(name).unwrap_or(0.0);
                let base = root
                    .read_tag_ref_path("base map")
                    .filter(|p| !p.is_empty())
                    .and_then(|p| blam_sim::bitmaps::bitmap_images::decode_image(&self.reader, &p, blam_tags::bitmap::SamplerKind::Texture2D, 0))
                    .map(Arc::new);
                let made = Arc::new(CeShadowMapMaterial::new(
                    &source,
                    base,
                    blam_sim::render::render_method_resolve_halo1::map_scale(raw("map u-scale"), raw("map v-scale")),
                    !has_flag_in_any(root, "flags", "not alpha-tested"),
                    has_flag_in_any(root, "flags", "two-sided"),
                ));
                let id = MaterialId(scene.materials.len() as u32);
                scene.materials.push(MaterialEntry { passes: made.clone() });
                self.shadow_materials.insert(id, made);
                Some(id)
            });
            if let Some(material) = material {
                parts.push(MeshPart { index_start: batch.index_start, index_count: batch.index_count, material, kind: PartKind::Opaque, sort: None });
            }
        }
        if parts.is_empty() {
            return None;
        }
        let id = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: skinned_layout(),
                vertices: Arc::clone(&loaded.vertices),
                indices: Arc::clone(&loaded.indices),
                parts,
                streams: Vec::new(),
                bounds: Aabb { min: preview.bounds_min, max: preview.bounds_max },
            },
        });
        Some(id)
    }

    fn make_mesh(&mut self, scene: &mut Scene, path: &str, sky: bool, variant: Option<i32>, modifier: Option<&RenderModelMaterial>) -> Option<MeshId> {
        let loaded = self.model(path)?;
        let preview = &*loaded.preview;
        let drawn = |region: &str, permutation: &str| match preview.regions.iter().find(|r| r.name.eq_ignore_ascii_case(region)) {
            Some(r) => ce_region_permutation(&r.permutations, variant).is_some_and(|chosen| chosen.eq_ignore_ascii_case(permutation)),
            None => true,
        };
        let batches: Vec<(usize, &blam_sim::models::models::RenderModelBatch)> = preview
            .batches
            .iter()
            .enumerate()
            .filter(|(_, batch)| batch.layer == RenderModelLayer::Render && drawn(&batch.region_name, &batch.permutation_name))
            .collect();
        let mut wanted: Vec<usize> = batches.iter().map(|(_, batch)| usize::from(batch.material_index)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let built = self.build_materials(scene, preview, &wanted, sky, modifier);
        let points = sort_points(preview);
        let mut parts = Vec::new();
        for (batch_index, batch) in batches {
            let Some(materials) = built.get(&usize::from(batch.material_index)) else { continue };
            let point = match batch.sort_position {
                Some(sort) => sort.point,
                None => points.get(batch_index).map_or([0.0; 3], |(point, _)| *point),
            };
            for &(material, kind) in materials {
                parts.push(MeshPart {
                    index_start: batch.index_start,
                    index_count: batch.index_count,
                    material,
                    kind,
                    sort: (kind == PartKind::Transparent && !sky).then_some(SortPoint { position: point, farther: 0.0, plane: None }),
                });
            }
        }
        if parts.is_empty() {
            return None;
        }
        let id = MeshId(scene.meshes.len() as u32);
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: skinned_layout(),
                vertices: Arc::clone(&loaded.vertices),
                indices: Arc::clone(&loaded.indices),
                parts,
                streams: Vec::new(),
                bounds: Aabb { min: preview.bounds_min, max: preview.bounds_max },
            },
        });
        Some(id)
    }
}

/// Definition facts and light looks read once each: shared by every
/// object of one build (a patch's fresh caches read the same tags again,
/// with the same result).
#[derive(Default)]
pub struct CeObjectCaches {
    facts_of: HashMap<String, Option<Rc<DefinitionFacts>>>,
    looks: CeLightLooks,
    /// Per (model, animation graph): the scenery loop, decoded once
    /// ([`CeSkyAnimation::read_scenery`] at offset 0), `None` when it applies
    /// nothing.
    scenery_animations: HashMap<(String, String, usize), Option<Arc<CeSkyAnimation>>>,
    /// Per graph: each animation's (`weight`, `next animation`).
    animation_weights: HashMap<String, Vec<(f32, i16)>>,
    /// Per (mesh, graph, animation): the mesh with its bounds over every
    /// frame of the loop ([`posed_mesh`]).
    posed_meshes: HashMap<(MeshId, String, usize), MeshId>,
}

/// Object `index`'s looping animation, a scenery of `model` whose definition
/// names `graph`: the permutation of animation 0 it runs
/// ([`scenery_permutation`] at the stand-in draw [`scenery_draw`]), decoded
/// once per (model, graph, animation), at the object's clock offset.
fn scenery_animation(builder: &mut CeObjectBuilder<'_>, caches: &mut CeObjectCaches, model: &str, graph: &str, index: usize, notes: &mut Vec<String>) -> Option<Arc<CeSkyAnimation>> {
    let key = graph.to_ascii_lowercase();
    if !caches.animation_weights.contains_key(&key) {
        let weights = builder.reader.load(graph, "model_animations", *b"antr").map(|antr| animation_weights(&antr)).unwrap_or_default();
        caches.animation_weights.insert(key.clone(), weights);
    }
    let Some(chosen) = scenery_permutation(&caches.animation_weights[&key], scenery_draw(index as u64)) else {
        notes.push(format!("{model}: animation graph {graph}: no permutation of animation 0 chosen"));
        return None;
    };
    let shared = caches
        .scenery_animations
        .entry((model.to_ascii_lowercase(), key, chosen))
        .or_insert_with(|| {
            let nodes = builder.nodes(model)?;
            match CeSkyAnimation::read_scenery(&builder.reader, model, graph, &nodes, 0, chosen) {
                Ok(SkyAnimationRead::Animated(animation)) => Some(Arc::from(animation)),
                Ok(SkyAnimationRead::Still(why)) => {
                    notes.push(format!("{model}: its animation graph {graph} loops nothing ({why})"));
                    None
                }
                Err(why) => {
                    notes.push(format!("{model}: animation graph {graph}: {why}"));
                    None
                }
            }
        })
        .clone()?;
    shared.with_offset(index as u64).map(Arc::new)
}

/// `mesh` for an object posed by `animation`: a copy (the same vertex and
/// index data, so no new GPU buffers) whose bounds hold every frame of the
/// loop, so the partition and the cull, which read the mesh's sphere, keep
/// the object wherever the loop takes it. Made once per (mesh, graph,
/// animation).
fn posed_mesh(scene: &mut Scene, caches: &mut CeObjectCaches, mesh: MeshId, graph: &str, animation: &CeSkyAnimation) -> MeshId {
    let key = (mesh, graph.to_ascii_lowercase(), animation.animation_index());
    if let Some(&known) = caches.posed_meshes.get(&key) {
        return known;
    }
    let mut desc = scene.meshes[mesh.0 as usize].desc.clone();
    let used: std::collections::BTreeSet<usize> = desc
        .parts
        .iter()
        .flat_map(|part| {
            let start = part.index_start as usize;
            desc.indices.get(start..(start + part.index_count as usize).min(desc.indices.len())).unwrap_or(&[]).iter().map(|&i| i as usize)
        })
        .collect();
    let frames = animation.every_frame_bones();
    let mut bounds = desc.bounds;
    for bones in &frames {
        bounds = bounds.union(Aabb::from_points(used.iter().map(|&i| skinned_vertex_position(&desc, i, bones))));
    }
    desc.bounds = bounds;
    let id = MeshId(scene.meshes.len() as u32);
    scene.meshes.push(MeshEntry { desc });
    caches.posed_meshes.insert(key, id);
    id
}

/// What the level build makes for one level object
/// ([`ce_build_level_object`]): its instance (not yet in the scene), its
/// values, sphere, dynamic lights, light flares and shadow caster.
pub struct CeObjectBuild {
    /// Its `Level::objects` index (`PickId::object(index)`).
    pub index: usize,
    /// Its instance; `None` when nothing draws (no definition, no model,
    /// or no part built). Its value counts either way.
    pub instance: Option<Instance>,
    /// What its draws read. `points` (the two dynamic lights reaching it)
    /// are left empty: they depend on every object's lights
    /// ([`ce_object_point_lights`] over the level's).
    pub value: CeObjectValues,
    /// Its bounding sphere as CE-E read it (`halo1_object_sphere`).
    pub sphere: ([f32; 3], f32),
    /// Its dynamic lights, at its markers.
    pub lights: Vec<CeDynamicLight>,
    /// Its lights' lens flares, one per marker instance.
    pub light_flares: Vec<CeLightFlare>,
    /// Its shadow caster (its mirror mesh already in the scene).
    pub caster: Option<CasterInput>,
    /// Drawn under a `modifier shader`.
    pub modified: bool,
}

/// One level object, `level.objects[index]`, built alone exactly as
/// [`ce_place_level_objects`] builds it in the level (that loop calls
/// this): its model's mesh and materials appended to `scene` through
/// `builder` (one mesh per model, variant and modifier shader, shared
/// with every object of it this builder built), its instance returned,
/// not pushed: a [`DrawableTags::OBJECT`] instance of the cluster its
/// origin lies in, picked as `PickId::object(index)`. `placement` and
/// `object` are what it is built from: the level's own
/// (`level.scenario.placements[object.placement]`, `level.objects[index]`)
/// in a level build, the document's placement and its creation after an
/// edit (nothing else of them is read from `level`). `light` is its
/// object-lighting record: the assembly's (`object_lights[index]`) in a
/// level build, a fresh [`CeObjectLighting::sample`] after an edit.
/// `scene.bounds` is left to the caller.
#[allow(clippy::too_many_arguments)]
pub fn ce_build_level_object(
    level: &Level,
    assembly: &Halo1LevelAssembly,
    index: usize,
    placement: Option<&Placement>,
    object: &CreatedObject,
    light: Option<&Halo1ObjectLight>,
    builder: &mut CeObjectBuilder<'_>,
    provider: &mut blam_sim::tag_files::BackendTags,
    caches: &mut CeObjectCaches,
    scene: &mut Scene,
    notes: &mut Vec<String>,
) -> CeObjectBuild {
    let lighting = light.map(|light| CeLighting::of(&light.lighting));
    let change = placement.map_or([[1.0; 3]; 4], change_colors);
    // The object's sphere as CE-E read it (the definition's bounding
    // offset and radius: the placement carries none in Halo CE).
    let sphere = light.map_or(([0.0; 3], 0.0), |light| light.sphere);
    let facts = placement.and_then(|p| p.definition.as_ref()).and_then(|definition| {
        caches
            .facts_of
            .entry(format!("{}.{}", definition.path.to_ascii_lowercase(), blam_sim::tag_files::reference_group_name(definition)))
            .or_insert_with(|| match provider.read_reference(definition) {
                Ok(tag) => Some(Rc::new(definition_facts(&tag))),
                Err(error) => {
                    notes.push(format!("{}: {error:?}", definition.path));
                    None
                }
            })
            .clone()
    });
    let functions = facts.as_ref().zip(placement).and_then(|(facts, placement)| function_state(facts, level, placement, object, index, builder.integrated_lights_on));
    let mut out = CeObjectBuild {
        index,
        instance: None,
        value: CeObjectValues { lighting, change_colors: change, object_functions: functions.clone(), ..CeObjectValues::default() },
        sphere,
        lights: Vec::new(),
        light_flares: Vec::new(),
        caster: None,
        modified: false,
    };
    let (Some(placement), Some(facts)) = (placement, facts) else { return out };
    let Some(model) = facts.model.clone() else { return out };
    let variant = placement.variant.as_deref().and_then(|v| v.trim().parse::<i32>().ok());
    let Some(mesh) = builder.mesh_of_variant(scene, &model, false, variant, facts.modifier.as_ref()) else { return out };
    out.modified = facts.modifier.is_some();
    // Scenery with an animation graph loops a permutation of its animation
    // 0 on the level clock (`scenery_new`, `sky_animation` module doc),
    // offset by the object's index as its functions' clock is.
    let mut mesh = mesh;
    let mut posed_light = None;
    if placement.kind == blam_sim::objects::object_placement::ObjectType::Scenery
        && let Some(graph) = facts.animation_graph.as_ref()
        && let Some(animation) = scenery_animation(builder, caches, &model, graph, index, notes)
    {
        mesh = posed_mesh(scene, caches, mesh, graph, &animation);
        // The bounding centre follows node 0 (`object_compute_node_matrices`);
        // the static lighting is sampled once, when the object first takes a
        // render-state slot (`object_render_state_refresh` MCC `0x82F860`):
        // here at the level's start.
        let shift = animation.root_shift(facts.bounding_offset, 0.0);
        if shift.iter().any(|v| v.abs() > 1e-4)
            && let Some(definition) = placement.definition.as_ref()
        {
            let mut warnings = Vec::new();
            let mut flags = halo1_definition_flags_read(provider, definition, &mut warnings);
            notes.extend(warnings);
            flags.bounds = flags.bounds.map(|(p, r)| (RealPoint3d { x: p.x + shift[0], y: p.y + shift[1], z: p.z + shift[2] }, r));
            let samplers: Vec<&Halo1LightingBsp> = assembly.bsps.iter().map(|b| &b.lighting).collect();
            let posed = halo1_object_light_at(level, &samplers, &HashMap::from([(definition.path.to_ascii_lowercase(), flags)]), placement, object);
            out.value.lighting = Some(CeLighting::of(&posed.lighting));
            out.sphere = posed.sphere;
            posed_light = Some(posed);
        }
        out.value.animation = Some(animation);
    }
    let light = posed_light.as_ref().or(light);
    let sphere = out.sphere;
    let transform = placement_transform(placement);
    let origin = [transform[9], transform[10], transform[11]];
    let cluster = halo1_camera_cluster(level, origin).map(|c| (c.bsp, c.cluster));
    out.instance = Some(Instance {
        mesh,
        transform,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster,
        tags: DrawableTags::OBJECT,
        pick: PickId::object(index as u32),
    });
    // Its dynamic lights, at its markers, and its lights' lens flares; none
    // for a placement the game creates only by script (`runs_at_rest`:
    // its attachments start when `object_create` makes it).
    if facts.attachments.iter().any(|a| a.tag.group == Some(u32::from_be_bytes(*b"ligh")))
        && blam_sim::effects::effect_scenery::runs_at_rest(blam_tags::game::GameId::HaloCe, placement)
        && let Some(markers) = builder.markers(&model)
    {
        out.lights = ce_object_lights(index, &facts.attachments, assembly, &markers, &transform, change, functions.as_ref(), &builder.reader, &mut caches.looks);
        out.light_flares = ce_object_light_flares(index, &facts.attachments, assembly, &markers, &transform, change, functions.as_ref(), &builder.reader, &mut caches.looks);
    }
    // A shadow caster's mirror for its map. A placed object has no parent,
    // and is hidden only when its definition has no model (`object_new`).
    if let Some(light) = light.filter(|l| object_may_cast_shadow(l.casts_shadow, facts.model.is_none(), false))
        && sphere.1 > 0.0
        && let Some(mirror_mesh) = match out.value.animation.as_ref() {
            Some(animation) => builder.posed_shadow_mesh(scene, &model, variant, animation),
            None => builder.shadow_mesh(scene, &model, variant),
        }
    {
        out.caster = Some(CasterInput {
            object: index,
            matrix: Halo1ShadowMatrix::new(sphere.0, sphere.1, light.lighting.shadow_vector),
            shadow_color: light.lighting.shadow_color,
            mirror_mesh,
            placement: transform,
        });
    }
    out
}

/// What a patch of one object hands back beyond its own instance
/// ([`ce_apply_object_build`]). The level build moves its casters and
/// light flares out of [`CeLevelObjects`] into the shadow and flare layers
/// (`ce_compose`), so the rebuilt object's are returned here for the
/// caller to swap into those layers (by `object` / `light.object` ==
/// the index).
pub struct CeObjectChanges {
    /// Its dynamic lights changed (position, axes or definition, or their
    /// count): every object's `points` were re-worked, and the light and
    /// specular receivers need re-placing.
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub lights: bool,
    /// Its shadow caster now (its mirror mesh in the scene); `None` when it
    /// casts none.
    #[allow(dead_code)]
    pub caster: Option<CasterInput>,
    /// Its lights' lens flares now.
    #[allow(dead_code)]
    pub light_flares: Vec<CeLightFlare>,
}

/// The level's object tables after one object was rebuilt alone
/// (`build`, from [`ce_build_level_object`]): its value and sphere
/// replaced, its dynamic lights swapped in [`CeLevelObjects::lights`];
/// its own `points` worked over the level's lights, and every other
/// object's re-worked when its lights changed; `new_materials` (the patch
/// builder's) added; the new value table handed to every object material.
/// The caller replaces the instance and re-places what the returned
/// changes name. The old materials see the new table only once it is
/// swappable (notes-p3-f1.md, lead line 3).
pub fn ce_apply_object_build(objects: &mut CeLevelObjects, build: CeObjectBuild, new_materials: &[Arc<CePassMaterial>]) -> CeObjectChanges {
    let index = build.index;
    let old: Vec<&Arc<CeDynamicLight>> = objects.lights.iter().filter(|l| l.object == index).collect();
    let same = old.len() == build.lights.len()
        && old.iter().zip(&build.lights).all(|(a, b)| a.position == b.position && a.forward == b.forward && a.up == b.up && a.definition == b.definition);
    if !same {
        objects.lights.retain(|l| l.object != index);
        objects.lights.extend(build.lights.into_iter().map(Arc::new));
    }
    if let Some(sphere) = objects.spheres.get_mut(index) {
        *sphere = build.sphere;
    }
    let lights: Vec<CeDynamicLight> = objects.lights.iter().map(|l| (**l).clone()).collect();
    let mut values: Vec<Arc<CeObjectValues>> = objects.values.iter().cloned().collect();
    for (other, slot) in values.iter_mut().enumerate() {
        if other != index && same {
            continue;
        }
        let (center, reach) = objects.spheres.get(other).copied().unwrap_or(([0.0; 3], 0.0));
        let points = ce_object_point_lights(&lights, other, center, reach, 0.0);
        if other == index {
            let mut value = build.value.clone();
            value.points = points;
            *slot = Arc::new(value);
        } else if points != slot.points {
            let mut value = (**slot).clone();
            value.points = points;
            *slot = Arc::new(value);
        }
    }
    objects.materials.extend(new_materials.iter().cloned());
    let values = Arc::new(values);
    for material in &objects.materials {
        material.set_objects(Arc::clone(&values));
    }
    objects.values = values;
    CeObjectChanges { lights: !same, caster: build.caster, light_flares: build.light_flares }
}

/// `level`'s objects and skies into `scene` (module doc): each object
/// through [`ce_build_level_object`] with its assembly lighting, its
/// instance pushed, its values in the returned table (which every built
/// material reads: lighting, change colours, functions, the two dynamic
/// lights that reach them); their dynamic lights and shadow casters
/// gathered; each sky with a model as [`DrawableTags::SKY`] instances in
/// no cluster, drawn by the view's sky stage.
pub fn ce_place_level_objects(
    level: &Level,
    assembly: &Halo1LevelAssembly,
    builder: &mut CeObjectBuilder<'_>,
    provider: &mut blam_sim::tag_files::BackendTags,
    scene: &mut Scene,
) -> CeLevelObjects {
    let mut out = CeLevelObjects::default();
    let first = scene.instances.len() as u32;
    let mut values = Vec::with_capacity(level.objects.len());
    let mut caches = CeObjectCaches::default();
    let mut lights: Vec<CeDynamicLight> = Vec::new();
    let mut spheres: Vec<([f32; 3], f32)> = Vec::with_capacity(level.objects.len());
    for (index, object) in level.objects.iter().enumerate() {
        let placement = level.scenario.placements.get(object.placement as usize);
        let built = ce_build_level_object(level, assembly, index, placement, object, assembly.object_lights.get(index), builder, provider, &mut caches, scene, &mut out.notes);
        spheres.push(built.sphere);
        values.push(built.value);
        let Some(instance) = built.instance else { continue };
        out.modified += usize::from(built.modified);
        let bounds = scene.meshes[instance.mesh.0 as usize].desc.bounds;
        scene.bounds = scene.bounds.union(bounds.transformed(&instance.transform));
        scene.instances.push(instance);
        out.placed += 1;
        lights.extend(built.lights);
        out.light_flares.extend(built.light_flares);
        out.casters.extend(built.caster);
    }
    out.instances = first..scene.instances.len() as u32;
    // The two dynamic lights reaching each object, at rest (time 0): the
    // objects stand still, so the game's choice holds.
    for (index, value) in values.iter_mut().enumerate() {
        let (center, reach) = spheres[index];
        value.points = ce_object_point_lights(&lights, index, center, reach, 0.0);
    }
    out.lights = lights.into_iter().map(Arc::new).collect();
    out.spheres = spheres;
    let values = Arc::new(values.into_iter().map(Arc::new).collect::<Vec<_>>());
    for material in &builder.materials {
        material.set_objects(Arc::clone(&values));
    }
    out.values = values;

    // Skies, after the objects' materials took the table (a sky's values
    // are its own).
    for (sky_index, sky) in assembly.skies.iter().enumerate() {
        let Some(sky) = sky.as_ref() else { continue };
        let Some(model) = sky.model.as_ref() else { continue };
        let first_material = builder.materials.len();
        let Some(mesh) = builder.mesh(scene, &model.path, true) else { continue };
        // Its animations (`render_sky`): the overlays the game applies, on
        // this sky's own materials (a model another sky built first keeps
        // that sky's).
        let animation = match (&sky.animation_graph, sky.animations.is_empty()) {
            (Some(graph), false) => match builder.nodes(&model.path).map(|nodes| CeSkyAnimation::read(&builder.reader, &model.path, &graph.path, &sky.animations, &nodes)) {
                Some(Ok(SkyAnimationRead::Animated(animation))) => Some(Arc::from(animation)),
                Some(Ok(SkyAnimationRead::Still(why))) => {
                    out.notes.push(format!("{}: its animations apply nothing ({why})", sky.tag.path));
                    None
                }
                Some(Err(why)) => {
                    out.notes.push(format!("{}: animation graph {}: {why}", sky.tag.path, graph.path));
                    None
                }
                None => None,
            },
            _ => None,
        };
        for material in &builder.materials[first_material..] {
            material.set_object(CeObjectValues { sky: true, animation: animation.clone(), ..CeObjectValues::default() });
        }
        if let Some(animation) = animation {
            if builder.materials.len() == first_material {
                out.notes.push(format!("{}: its model's materials were built for another sky first: drawn with that sky's pose", sky.tag.path));
            }
            out.sky_animations.push((sky_index as u16, animation));
        }
        let instance = scene.instances.len() as u32;
        scene.instances.push(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::SKY,
            pick: PickId::new(SKY_PICK_KIND, sky_index as u32),
        });
        out.skies.push((sky_index as u16, vec![instance]));
    }
    out.models = builder.meshes.values().filter(|mesh| mesh.is_some()).count();
    out.materials.clone_from(&builder.materials);
    out.notes.append(&mut builder.notes);
    out
}


