//! A Reach level's placed objects on the wgpu renderer: B-7's placement
//! (`halo3::objects::halo3_level_objects`, which reads the object and model
//! definitions by field name, as Reach's carry them) meshed and shaded with
//! Reach's own materials ([`ReachMaterial`]), each object lit by R-E's
//! sample of its ultimate parent (`blam_sim::render::render_objects_static_lighting_reach`, MCC
//! `object_update_cached_render_lighting`).
//!
//! [`ReachObjectMeshes`] is B-5's `Halo3ObjectMeshes` for Reach: a render
//! model loaded as the object preview loads it (the GL preview's material
//! resolve), the parts its region mask draws made one skinned mesh in
//! object space. A model with more nodes than `Nodes` holds is split by
//! part, each part skinned through its own node map
//! (`object_frame::split_by_node_maps`), as the game skins a mesh.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use blam_sim::render::render_objects_static_lighting_reach::ReachObjectLighting;
use blam_tags::render_method::RenderMethod;

use crate::render_methods::render_method_submit_reach::NodeMaps;
use crate::render_methods::render_method_submit_reach::ReachMaterial;
use crate::render_methods::render_method_submit_reach::reach_skinned_layout;
use crate::render::views::object_view_reach::reach_skinned_vertices;
use crate::render::views::object_view_reach::split_by_node_maps;
use crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders;
use blam_sim::models::models::LoadedRenderModel;
use blam_sim::models::models::{RenderModelLayer, RenderModelMaterial, RenderModelVertex};
use blam_sim::tag_files::tag_loader::TagReader;
use blam_sim::render::render_view::DepthConvention;
use blam_sim::objects::object_definitions::Halo3ObjectModel;
use blam_sim::math::bounds::Aabb;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_objects::RegionMask;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use blam_tags::tag_file_backends::TagSource;
pub(crate) use crate::render::views::object_view::names_past;
pub(crate) use crate::render::views::object_view::IDENTITY_FRAME;

/// Reach's `Nodes` slots when no pass reads them (`float4 Nodes[70][3]`).
const DEFAULT_NODE_SLOTS: usize = 70;


/// A render model as the object preview loads it.
struct LoadedModel {
    preview: Arc<LoadedRenderModel>,
}

/// One built material: its scene id, whether its parts blend, the material.
type Built = (MaterialId, bool, Arc<ReachMaterial>);

/// Reach's `ObjectMeshes` (see the module doc). Call [`Self::finish`] after
/// the last build: it hands every material the node maps and lights.
pub struct ReachObjectMeshes<'a> {
    source: &'a TagSource,
    shaders: &'a mut ReachShaders,
    depth: DepthConvention,
    names: Option<Rc<blam_tags::text::TagNameIndex>>,
    models: HashMap<String, Option<Rc<LoadedModel>>>,
    materials: HashMap<String, Option<Built>>,
    /// Each split mesh part's node map, by (scene mesh, part).
    maps: NodeMaps,
    /// Whether a part of each built shader takes a shield (`draws_shield`
    /// of its render method's flags), by shader path.
    takes_shield: HashMap<String, bool>,
    pub notes: Vec<String>,
    resolve_reader: TagReader,
    resolve_caches: crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
}

impl<'a> ReachObjectMeshes<'a> {
    pub fn new(source: &'a TagSource, shaders: &'a mut ReachShaders, depth: DepthConvention) -> Self {
        Self {
            source,
            shaders,
            depth,
            names: None,
            models: HashMap::new(),
            materials: HashMap::new(),
            maps: NodeMaps::new(),
            takes_shield: HashMap::new(),
            notes: Vec::new(),
            resolve_reader: TagReader::with_game_shaders(source, true),
            resolve_caches: blam_sim::render_methods::material_resolve::resolve::resolve_caches(source),
        }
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

    /// Every material built takes the split meshes' node maps, `lights`
    /// (by `InstanceLighting::Probe` index) and the level's `cubemaps`.
    pub fn finish(&self, lights: &Arc<[ReachObjectLighting]>, cubemaps: Option<&Arc<crate::render_methods::render_method_submit_reach::ReachCubemapTable>>) {
        let maps = Arc::new(self.maps.clone());
        for (_, _, material) in self.materials.values().flatten() {
            material.set_node_maps(Some(Arc::clone(&maps)));
            material.set_lights(Arc::clone(lights));
            material.set_cubemaps(cubemaps.cloned());
        }
    }

    /// Every material built so far, with its scene id.
    pub fn material_ids(&self) -> Vec<(MaterialId, Arc<ReachMaterial>)> {
        self.materials.values().flatten().map(|(id, _, material)| (*id, Arc::clone(material))).collect()
    }

    /// Every material built so far.
    pub fn materials(&self) -> Vec<Arc<ReachMaterial>> {
        self.materials.values().flatten().map(|(_, _, material)| Arc::clone(material)).collect()
    }

    fn model(&mut self, path: &str) -> Result<Rc<LoadedModel>, String> {
        if let Some(known) = self.models.get(path) {
            return known.clone().ok_or_else(|| "did not load (noted at its first build)".to_owned());
        }
        let loaded = self.load_model(path);
        self.models.insert(path.to_owned(), loaded.as_ref().ok().cloned());
        loaded
    }

    fn load_model(&mut self, path: &str) -> Result<Rc<LoadedModel>, String> {
        // STAGE7-SEAM: Baboon's `core::format::TagNameIndexExt` and `app::export::load_referenced_tag_from_source`
        // (a loose kit's referenced tag, read with the game's names) are the host's.
        use crate::core::format::TagNameIndexExt as _;
        // A placed object's cloth, as a model of its own (`effects::cloth`).
        if let Some((group, object)) = crate::objects::cloth::cloth_object_of(path) {
            let preview = crate::objects::cloth::load_cloth_preview(self.source, blam_tags::game::GameId::HaloReach, group, object)?;
            return Ok(Rc::new(LoadedModel { preview: Arc::new(preview) }));
        }
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = blam_tags::text::TagNameIndex::load_game(definitions, blam_tags::game::GameId::HaloReach).map_err(|error| error.to_string())?;
            self.names = Some(Rc::new(names));
        }
        let names = self.names.clone().expect("loaded above");
        let tag = crate::app::export::load_referenced_tag_from_source(self.source, path, "render_model", *b"mode").map_err(|error| error.to_string())?;
        let key = format!("{path}.render_model");
        let entry = blam_tags::tag_file_backends::TagEntry {
            display_path: key.clone(),
            group_tag: u32::from_be_bytes(*b"mode"),
            group_name: Some(blam_tags::tag_file_backends::intern_group_name("render_model")),
            location: blam_tags::tag_file_backends::TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
            key,
        };
        let settings = blam_sim::tag_files::object_load::PreviewLoadSettings { game_shaders: true, ..Default::default() };
        let data = blam_sim::tag_files::object_load::load_model_preview(&tag, &entry, &names, Some(self.source), &settings)?;
        Ok(Rc::new(LoadedModel { preview: data.object.model }))
    }

    fn build_materials(&mut self, scene: &mut Scene, preview: &LoadedRenderModel, wanted: &[usize]) {
        let mut fresh: Vec<usize> = Vec::new();
        for &index in wanted {
            let Some(material) = preview.materials.get(index) else { continue };
            let path = &material.shader_path;
            if !self.materials.contains_key(path) && !fresh.iter().any(|&known| preview.materials[known].shader_path == *path) {
                fresh.push(index);
            }
        }
        if fresh.is_empty() {
            return;
        }
        let subset: Vec<RenderModelMaterial> = fresh.iter().map(|&index| preview.materials[index].clone()).collect();
        let textures = blam_sim::render_methods::material_resolve::resolve::resolve_model_textures_with(&self.resolve_reader, &mut self.resolve_caches, &subset);
        let reader = TagReader::new(self.source);
        // Each method read once, then the passes `ReachMaterial::new` asks
        // for translated ahead on several threads (LOAD-PERF F).
        let methods: Vec<Result<RenderMethod, String>> = subset.iter().map(|material| read_method(&reader, material)).collect();
        self.prewarm(&methods, &textures);
        for ((material, resolved), method) in subset.iter().zip(&textures).zip(methods) {
            let takes = resolved.gen3.as_ref().is_some_and(|gen3| blam_sim::render::render_shield_reach::draws_shield(resolved.shield_only, resolved.never_shield, gen3.decal));
            self.takes_shield.insert(material.shader_path.clone(), takes);
            let (shaders, depth) = (&mut *self.shaders, self.depth);
            let made = resolved
                .gen3
                .clone()
                .ok_or_else(|| "no gen3 shader".to_owned())
                .and_then(|gen3| {
                    method.and_then(|method| {
                        let dynamic = blam_sim::tag_files::tag_loader::reach_dynamic_cubemaps(&reader, &method);
                        ReachMaterial::new(shaders, &method, gen3, depth, false).map(|made| made.with_dynamic_cubemaps(dynamic))
                    })
                });
            let built = match made {
                Ok(made) => {
                    let made = Arc::new(made);
                    let blended = made.blended();
                    scene.materials.push(MaterialEntry { passes: made.clone() });
                    Some((MaterialId(scene.materials.len() as u32 - 1), blended, made))
                }
                Err(why) => {
                    self.notes.push(format!("{}: {why}", material.shader_path));
                    None
                }
            };
            self.materials.insert(material.shader_path.clone(), built);
        }
    }

    /// The passes [`ReachMaterial::new`] will ask for each of `methods`
    /// (with its resolve in `textures`), translated ahead into the load's
    /// memo (LOAD-PERF F): its entries on the skinned vertex, with its
    /// sampler states. Changes nothing it gets; outside a load's memo,
    /// nothing runs.
    fn prewarm(&mut self, methods: &[Result<RenderMethod, String>], textures: &[crate::render_methods::render_method_submit::ResolvedMaterial]) {
        use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
        if blam_shade::hlsl::program_memo::current().is_none() {
            return;
        }
        let mut passes = Vec::new();
        for (method, resolved) in methods.iter().zip(textures) {
            let (Ok(method), Some(gen3)) = (method, resolved.gen3.as_ref()) else { continue };
            let Some(definition) = self.shaders.definition(&method.definition_path) else { continue };
            let wanted = if definition.is_decal() {
                crate::render_methods::render_method_submit_reach::decal_entries(&definition.entry_points, gen3.after_lighting)
            } else {
                crate::render_methods::render_method_submit_reach::reach_entries(&definition.entry_points, gen3.blend)
            };
            let options: Vec<usize> = method.options.iter().map(|option| (*option).max(0) as usize).collect();
            let groups = crate::render_methods::render_method_submit::sampler_groups(gen3);
            let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
            let vertex = crate::render_methods::render_method_submit_reach::ReachVertexSpec::skinned().vertex;
            for (_, entry) in wanted.unwrap_or_default() {
                passes.extend(Halo3Shaders::prewarm_pass(&definition, &options, entry, vertex, &states));
            }
        }
        blam_shade::shader_compiler::shader_prewarm_gen3::prewarm_passes(self.source, &passes);
    }

    fn try_build(&mut self, scene: &mut Scene, model: &Halo3ObjectModel, regions: &RegionMask, pose: Option<&[[f32; 4]]>) -> Result<Vec<(MeshId, [f32; 12])>, String> {
        let loaded = self.model(&model.render_model)?;
        let preview = &*loaded.preview;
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
            .filter(|batch| matches!(batch.layer, RenderModelLayer::Render) && drawn(&batch.region_name, &batch.permutation_name))
            .collect();
        let wanted: Vec<usize> = batches.iter().map(|batch| usize::from(batch.material_index)).collect();
        self.build_materials(scene, preview, &wanted);
        let mut parts = Vec::new();
        let mut slots = DEFAULT_NODE_SLOTS;
        for batch in batches {
            let Some(material) = preview.materials.get(usize::from(batch.material_index)) else { continue };
            let Some(Some((id, blended, made))) = self.materials.get(&material.shader_path) else { continue };
            if let Some(read) = made.node_slots() {
                slots = slots.min(read);
            }
            parts.push(MeshPart {
                index_start: batch.index_start,
                index_count: batch.index_count,
                material: *id,
                kind: if *blended { PartKind::Transparent } else { PartKind::Opaque },
                sort: batch.sort_position.map(|place| SortPoint { position: place.point, farther: 0.0, plane: None }),
            });
        }
        if parts.is_empty() {
            return Ok(Vec::new());
        }
        let spare = slots.saturating_sub(1);
        let mesh = MeshId(scene.meshes.len() as u32);
        let (vertices, indices, parts) = if names_past(source_vertices, spare) {
            let split = split_by_node_maps(source_vertices, &preview.indices, parts, spare)?;
            for (part, map) in split.maps.into_iter().enumerate() {
                self.maps.insert((mesh.0, part as u32), map);
            }
            (reach_skinned_vertices(&split.vertices, spare)?, split.indices, split.parts)
        } else {
            (reach_skinned_vertices(source_vertices, spare)?, preview.indices.clone(), parts)
        };
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: reach_skinned_layout(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts,
                streams: Vec::new(),
                bounds: Aabb { min: bounds_min, max: bounds_max },
            },
        });
        Ok(vec![(mesh, IDENTITY_FRAME)])
    }
}

/// What a level object's shield draws over (`s_render_shield_parts`): its
/// model's vertices (posed as its mesh is) and indices, and the parts its
/// region mask draws whose material takes the shield.
pub struct ShieldSource {
    pub vertices: Vec<RenderModelVertex>,
    pub indices: Vec<u32>,
    /// Index ranges (start, count) of the parts that take the shield.
    pub parts: Vec<(u32, u32)>,
    pub bounds: Aabb,
}

impl ReachObjectMeshes<'_> {
    /// The shaders and depth convention its materials translate through,
    /// which a level object's shield pass shares.
    pub fn shaders(&mut self) -> (&mut ReachShaders, DepthConvention) {
        (&mut *self.shaders, self.depth)
    }

    /// The shield's source on `model` under `regions` (posed by `pose`): the
    /// render parts [`Self::build_posed`] draws, and the shield-only parts
    /// it leaves out, whose shader takes a shield (`draws_shield`: only
    /// for shields, or not refusing them and no decal). Builds the
    /// materials it has not seen.
    pub fn shield_source(&mut self, scene: &mut Scene, model: &Halo3ObjectModel, regions: &RegionMask, pose: Option<&[[f32; 4]]>) -> Result<ShieldSource, String> {
        let loaded = self.model(&model.render_model)?;
        let preview = &*loaded.preview;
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
        let batches: Vec<_> = preview.batches.iter().filter(|batch| matches!(batch.layer, RenderModelLayer::Render) && drawn(&batch.region_name, &batch.permutation_name)).collect();
        let wanted: Vec<usize> = batches.iter().map(|batch| usize::from(batch.material_index)).collect();
        self.build_materials(scene, preview, &wanted);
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
        Ok(ShieldSource { vertices, indices: preview.indices.clone(), parts, bounds: Aabb { min, max } })
    }
}

/// `material`'s render method as the GL preview translates it.
fn read_method(reader: &TagReader, material: &RenderModelMaterial) -> Result<RenderMethod, String> {
    let extension = blam_tags::paths::group_tag_to_extension(material.shader_group).ok_or_else(|| format!("no extension for group {:08x}", material.shader_group))?;
    blam_sim::tag_files::tag_loader::reach_read_method(reader, &material.shader_path, extension, material.shader_group)
}

#[cfg(test)]
mod tests {
    /// F17 R-MAT: the weather sun scale (`s_rain_parameters` +0x114,
    /// `dim_point_light`) is 1 on the levels the user tested: forge_halo has
    /// no weather palette and m10's entry 0 is off (its rain is scripted).
    /// Control: an accumulated `1 − dim` of 0.5 at weight 1 normalizes to 0.5.
    #[test]
    fn the_tested_levels_have_no_weather_sun_scale() {
        use blam_sim::effects::rain_reach::{RainParameters, reach_weather_load_path};
        let tags = blam_tags::test_kits::game_kit_tags(blam_tags::game::GameId::HaloReach).unwrap_or_default();
        for scenario in ["levels\\multi\\forge_halo\\forge_halo", "levels\\solo\\m10\\m10"] {
            let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
            if !file.exists() {
                blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
                return;
            }
            let provider = blam_sim::tag_files::BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, &tags, &blam_tags::test_kits::definitions_root());
            let weather = reach_weather_load_path(&provider, scenario, &mut Vec::new());
            assert_eq!(weather.sample([0.0, 0.0, 0.0]).dim_point_light, 1.0, "{scenario}");
        }
        let mut wet = RainParameters { dim_point_light: 0.5, weight: 1.0, ..RainParameters::default() };
        wet.normalize();
        assert_eq!(wet.dim_point_light, 0.5, "control");
    }
}

pub mod shield_impact;
