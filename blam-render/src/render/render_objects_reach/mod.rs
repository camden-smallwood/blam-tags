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
use blam_sim::models::models::DetailCull;
use blam_sim::models::models::{RenderModelLayer, RenderModelMaterial, RenderModelVertex};
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::render::render_view::DepthConvention;
use blam_sim::objects::object_definitions::Halo3ObjectModel;
use blam_tags::math::real_math::Aabb;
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
    /// The meshes built of parts flagged `draw cull distance medium` or
    /// `close`, by scene mesh: [`apply_detail_culls`] fades their
    /// instances by the detail rule.
    culls: HashMap<u32, DetailCull>,
    /// The meshes built of instance placements, by scene mesh:
    /// [`apply_detail_culls`] fades their instances by the instance alpha.
    instance_meshes: std::collections::HashSet<u32>,
    /// The nodes the unposed meshes' parts sort by.
    sort_nodes: MeshSortNodes,
    pub notes: Vec<String>,
    resolve_reader: TagLoader,
    resolve_caches: crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
}

impl<'a> ReachObjectMeshes<'a> {
    pub fn new(host: &crate::host::Host, source: &'a TagSource, shaders: &'a mut ReachShaders, depth: DepthConvention) -> Self {
        Self {
            source,
            shaders,
            depth,
            names: None,
            models: HashMap::new(),
            materials: HashMap::new(),
            maps: NodeMaps::new(),
            takes_shield: HashMap::new(),
            culls: HashMap::new(),
            instance_meshes: std::collections::HashSet::new(),
            sort_nodes: MeshSortNodes::default(),
            notes: Vec::new(),
            resolve_reader: crate::host::loader_for(host, source, true),
            resolve_caches: crate::host::resolve_caches(source),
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
        // A placed object's cloth, as a model of its own (`effects::cloth`).
        if let Some((group, object)) = crate::objects::cloth::cloth_object_of(path) {
            let preview = crate::objects::cloth::load_cloth_preview(crate::host::RenderLoader::host(&self.resolve_reader), self.source, blam_tags::game::GameId::HaloReach, group, object)?;
            return Ok(Rc::new(LoadedModel { preview: Arc::new(preview) }));
        }
        let root = self.source.loose_root().ok_or("only a loose kit's objects are read")?;
        if self.names.is_none() {
            let definitions = self.source.definitions_root().ok_or("the source names no definitions")?;
            let names = blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions, blam_tags::game::GameId::HaloReach).map_err(|error| error.to_string())?;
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
        Ok(Rc::new(LoadedModel { preview: data.object().model.clone() }))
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
        let textures = crate::host::RenderLoader::host(&self.resolve_reader).resolve_model_textures(&self.resolve_reader, &mut self.resolve_caches, &subset);
        let reader = crate::host::loader(crate::host::RenderLoader::host(&self.resolve_reader), self.source);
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
        crate::rasterizer::rasterizer_shader_definitions_gen3::prewarm_passes(crate::host::RenderLoader::host(&self.resolve_reader), self.source, &passes);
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
        // Its instance placements (`instances_batch`: no region of their
        // own): those the variant chose that a drawn permutation's
        // `instance mask` allows (`RenderModelInstances::visible`).
        let shown: Vec<(&str, &str)> = model
            .regions
            .iter()
            .enumerate()
            .filter_map(|(at, (region, permutations))| {
                let chosen = match regions.permutations.get(at) {
                    Some(Some(index)) => usize::from(*index),
                    Some(None) => return None,
                    None => 0,
                };
                Some((region.as_str(), permutations.get(chosen)?.as_str()))
            })
            .collect();
        let placements = preview.instances.visible(regions.instances, shown.iter().copied());
        let placement_of = |index: usize| preview.instances.batches.get(&index).copied();
        let batches: Vec<_> = preview
            .batches
            .iter()
            .enumerate()
            .filter(|(index, batch)| {
                matches!(batch.layer, RenderModelLayer::Render)
                    && match placement_of(*index) {
                        Some(placement) => blam_sim::models::models::RenderModelInstances::has(placements, placement),
                        None => drawn(&batch.region_name, &batch.permutation_name),
                    }
            })
            .collect();
        let wanted: Vec<usize> = batches.iter().map(|(_, batch)| usize::from(batch.material_index)).collect();
        self.build_materials(scene, preview, &wanted);
        // The parts, grouped by the detail alphas that cull them (none
        // first), the instance placements apart: each group a mesh of its
        // own, so its instance fades by its own rule ([`apply_detail_culls`]).
        // Each part goes with the node its sort point follows.
        let mut groups: Vec<(PartFade, Vec<(MeshPart, usize)>)> = vec![(PartFade::Model(None), Vec::new())];
        let mut slots = DEFAULT_NODE_SLOTS;
        for (index, batch) in batches {
            let Some(material) = preview.materials.get(usize::from(batch.material_index)) else { continue };
            let Some(Some((id, blended, made))) = self.materials.get(&material.shader_path) else { continue };
            if let Some(read) = made.node_slots() {
                slots = slots.min(read);
            }
            let part = MeshPart {
                index_start: batch.index_start,
                index_count: batch.index_count,
                material: *id,
                kind: if *blended { PartKind::Transparent } else { PartKind::Opaque },
                sort: batch.sort_position.map(|place| SortPoint::of_batch(place, pose)),
            };
            let node = batch.sort_position.map_or(0, |place| place.node);
            let fade = if placement_of(index).is_some() { PartFade::Instances } else { PartFade::Model(preview.detail_culls.get(&index).copied()) };
            match groups.iter_mut().find(|(c, _)| *c == fade) {
                Some((_, parts)) => parts.push((part, node)),
                None => groups.push((fade, vec![(part, node)])),
            }
        }
        let mut out = Vec::new();
        for (fade, parts) in groups {
            if parts.is_empty() {
                continue;
            }
            let (parts, nodes): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
            let mesh = self.push_mesh(scene, source_vertices, &preview.indices, parts, slots, (bounds_min, bounds_max))?;
            if pose.is_none() {
                self.sort_nodes.record(mesh, &scene.meshes[mesh.0 as usize].desc.parts, nodes);
            }
            match fade {
                PartFade::Model(Some(cull)) => {
                    self.culls.insert(mesh.0, cull);
                }
                PartFade::Model(None) => {}
                PartFade::Instances => {
                    self.instance_meshes.insert(mesh.0);
                }
            }
            out.push((mesh, IDENTITY_FRAME));
        }
        Ok(out)
    }

    /// `parts` over `source_vertices` and `indices` as one scene mesh, split
    /// by node map past `slots − 1` nodes.
    fn push_mesh(&mut self, scene: &mut Scene, source_vertices: &[RenderModelVertex], indices: &[u32], parts: Vec<MeshPart>, slots: usize, (bounds_min, bounds_max): ([f32; 3], [f32; 3])) -> Result<MeshId, String> {
        let spare = slots.saturating_sub(1);
        let mesh = MeshId(scene.meshes.len() as u32);
        let (vertices, indices, parts) = if names_past(source_vertices, spare) {
            let split = split_by_node_maps(source_vertices, indices, parts, spare)?;
            for (part, map) in split.maps.into_iter().enumerate() {
                self.maps.insert((mesh.0, part as u32), map);
            }
            (reach_skinned_vertices(&split.vertices, spare)?, split.indices, split.parts)
        } else {
            (reach_skinned_vertices(source_vertices, spare)?, indices.to_vec(), parts)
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
        Ok(mesh)
    }

    /// The detail-culled meshes built so far: scene mesh → the flags.
    pub fn detail_culls(&self) -> &HashMap<u32, DetailCull> {
        &self.culls
    }

    /// The meshes of instance placements built so far, by scene mesh.
    pub fn instance_meshes(&self) -> &std::collections::HashSet<u32> {
        &self.instance_meshes
    }

    /// The nodes the unposed meshes' parts sort by, for the level's turning
    /// devices ([`crate::render::render_objects::sort_turning_devices`]).
    pub(crate) fn sort_nodes(&self) -> &MeshSortNodes {
        &self.sort_nodes
    }
}

/// Which alpha a group of a model's parts draws at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartFade {
    /// The model's, culled by the detail alphas of these flags.
    Model(Option<DetailCull>),
    /// The instance placements' (`sub_18024B84C`'s instance byte).
    Instances,
}

/// The detail-culled parts' fade (`culls`, [`ReachObjectMeshes::detail_culls`])
/// and the instance placements' (`instance_meshes`,
/// [`ReachObjectMeshes::instance_meshes`]) on the objects' instances
/// `instances` of `scene` (as `halo3_place_object_meshes` placed them from
/// `objects`): Reach's object renderer leaves a part flagged `draw cull
/// distance medium` or `close` out once the object's midrange or close
/// detail alpha stores 0 (`FadeRange::of_object_part`); the rest keep the
/// object's fade. Its instance placements draw at the instance alpha
/// (`FadeRange::of_object_instances`). Returns how many instances it
/// changed.
pub fn apply_detail_culls(scene: &mut Scene, objects: &crate::render::render_objects::Halo3LevelObjects, instances: std::ops::Range<u32>, culls: &HashMap<u32, DetailCull>, instance_meshes: &std::collections::HashSet<u32>) -> usize {
    use blam_sim::visibility::visibility_collection::FadeRange;
    let mut changed = 0;
    for index in instances {
        let Some(instance) = scene.instances.get_mut(index as usize) else { continue };
        let cull = culls.get(&instance.mesh.0).copied();
        let placements = instance_meshes.contains(&instance.mesh.0);
        if cull.is_none() && !placements {
            continue;
        }
        let crate::render::render_picking::Picked::Object(object) = instance.pick.decode() else { continue };
        let Some(object) = objects.objects.get(object as usize) else { continue };
        instance.fade = if placements { FadeRange::of_object_instances(object.fade) } else { FadeRange::of_object_part(object.fade, cull) };
        changed += 1;
    }
    changed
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
fn read_method(reader: &TagLoader, material: &RenderModelMaterial) -> Result<RenderMethod, String> {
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
            let provider = blam_sim::tag_files::BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, &tags, blam_tags::test_kits::definitions_root());
            let weather = reach_weather_load_path(&provider, scenario, &mut Vec::new());
            assert_eq!(weather.sample([0.0, 0.0, 0.0]).dim_point_light, 1.0, "{scenario}");
        }
        let mut wet = RainParameters { dim_point_light: 0.5, weight: 1.0, ..RainParameters::default() };
        wet.normalize();
        assert_eq!(wet.dim_point_light, 0.5, "control");
    }

    /// With the Reach kit: a placed marine (its render model's instance
    /// placements are its gear; its default variant's instance group
    /// chooses some) draws the chosen placements its permutations allow as
    /// a mesh of their own at the instance alpha (`sub_18024B84C`'s
    /// instance byte, `sub_18029A960`'s gate): `min(model, ramp(d, instance
    /// disappear, 0.7, 4))`, so the gear goes at the instance distance while
    /// the body stays; with the imposter's hand-over the gear goes with the
    /// model. Control: the body's parts keep the model's fade.
    #[test]
    fn kit_marine_gear_fades_at_the_instance_distance() {
        use blam_sim::objects::object_placement::ObjectType;
        use blam_sim::render::render_objects::ObjectFade;
        use blam_sim::render::render_objects_reach::{ReachFadeThrottle, ReachImposterPolicy, ReachImposterSwap, ReachLodView, REACH_OBJECT_FADE_MODIFIER, reach_compute_lod_and_alpha};
        use blam_sim::render::render_view::DepthConvention;
        use blam_sim::visibility::visibility_collection::{FadeRange, collection_lod_scale};
        use crate::render::render_objects::halo3_place_object_meshes;
        use crate::render::render_scene::Scene;
        let path = "objects\\characters\\marine\\marine";
        let placing = crate::render::render_objects_reach::shield_impact::level::tests::kit_objects_placing(
            blam_tags::game::GameId::HaloReach,
            "levels\\multi\\35_island\\35_island",
            &[(ObjectType::Biped, "biped", path)],
        );
        let Some((objects, source, added)) = placing else { return };
        let object = added[0];
        let chosen = objects.chosen_instances(object);
        let lod = objects.definition_of(object).and_then(|d| d.reach_lod).expect("a Reach model");
        eprintln!("NOTE marine: variant {:?}, chosen {chosen:#x}, {lod:?}", objects.objects[object].variant);
        assert_ne!(chosen, 0, "the variant's instance group chooses gear");
        let ObjectFade::Reach { center, radius, begin, disappear, instance, .. } = objects.objects[object].fade else { panic!("a Reach fade") };
        assert_eq!(instance, lod.instance_disappear);
        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut scene = Scene::default();
        let mut builder = super::ReachObjectMeshes::new(&crate::host::test_host(), &source, &mut shaders, DepthConvention::Direct);
        let placed = {
            let mut build = |s: &mut Scene, m: &_, r: &_, pose: Option<&[[f32; 4]]>| builder.build_posed(s, m, r, pose);
            halo3_place_object_meshes(&mut scene, &objects, &mut build)
        };
        super::apply_detail_culls(&mut scene, &objects, placed.instances.clone(), builder.detail_culls(), builder.instance_meshes());
        let pick = objects.instances[objects.instance(object).expect("drawn") as usize].pick;
        let mine: Vec<u32> = placed.instances.filter(|&i| scene.instances[i as usize].pick == pick).collect();
        let gear: Vec<u32> = mine.iter().copied().filter(|&i| builder.instance_meshes().contains(&scene.instances[i as usize].mesh.0)).collect();
        let body: Vec<u32> = mine.iter().copied().filter(|&i| !builder.instance_meshes().contains(&scene.instances[i as usize].mesh.0) && !builder.detail_culls().contains_key(&scene.instances[i as usize].mesh.0)).collect();
        assert!(!gear.is_empty() && !body.is_empty(), "gear {gear:?} body {body:?}");
        let view_at = |lod: f32| {
            let camera = |x: f32| blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x, y: center[1], z: center[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
            let k = collection_lod_scale(&camera(0.0));
            camera(center[0] - radius - lod / k)
        };
        let alpha = |i: u32, lod: f32| {
            let sphere = crate::render::render_visibility::instance_sphere(&scene, i).expect("a sphere");
            scene.instances[i as usize].fade.alpha(&view_at(lod), &sphere)
        };
        // MCC's alphas, the model unhanded (no imposter loaded here).
        let game = |d: f32| {
            let own = blam_sim::render::render_objects_reach::ReachModelLod { begin: begin / REACH_OBJECT_FADE_MODIFIER, disappear: disappear / REACH_OBJECT_FADE_MODIFIER, policy: ReachImposterPolicy::Never, ..lod };
            reach_compute_lod_and_alpha(&own, &ReachFadeThrottle::MCC, &ReachLodView { distance: d, camo: 0.0, shadow_scale: 1.0, ticks_since_death: None })
        };
        assert!(instance + 1.0 < begin, "the gear goes before the body fades");
        for d in [instance - 5.0, instance - 1.0, instance + 0.5, begin - 1.0] {
            let expected = game(d);
            eprintln!("NOTE d {d}: {expected:?}");
            for &i in &gear {
                assert!((alpha(i, d) - expected.instance).abs() < 1e-3, "gear at {d}: {} vs {}", alpha(i, d), expected.instance);
            }
            for &i in &body {
                assert!((alpha(i, d) - expected.model).abs() < 1e-3, "control: the body at {d}");
            }
        }
        assert_eq!(alpha(gear[0], instance + 0.5), 0.0, "past the instance distance the gear is gone");
        assert!(alpha(body[0], instance + 0.5) > 0.0, "the body stays");
        // With the imposter's hand-over the gear goes with the model.
        let far = lod.imposter_render * REACH_OBJECT_FADE_MODIFIER;
        let mut fade = objects.objects[object].fade;
        if let ObjectFade::Reach { imposter, .. } = &mut fade {
            *imposter = ReachImposterSwap::Past { far };
        }
        let handed = FadeRange::of_object_instances(fade);
        let sphere = crate::render::render_visibility::instance_sphere(&scene, gear[0]).expect("a sphere");
        if far + 0.5 < instance {
            assert_eq!(handed.alpha(&view_at(far + 0.5), &sphere), 0.0, "the model handed over takes its gear");
        }
        assert!(handed.alpha(&view_at(far - 2.0), &sphere) > 0.0);
    }

    /// With the Reach kit: a placed marine across its fade distances is
    /// drawn whole or not at all, as MCC draws objects (no stipple: the
    /// fade byte 255 on every object draw, `sub_1802993E8`; the model and
    /// instance bytes only gate, `sub_18029A960`). Stepping its LOD distance
    /// through the gear's instance ramp and the body's begin-to-disappear
    /// ramp, the culled set holds each of its instances at 1 exactly when
    /// the game's byte (`(int)(alpha·255)`) is not 0, and the stipple puts
    /// none of them in a faded level. Control: across those ramps the
    /// game's alphas lie strictly between 0 and 1, where the level a
    /// stipple would have drawn them at is below whole.
    #[test]
    fn kit_marine_draws_whole_or_not_at_all_across_its_fade() {
        use blam_sim::objects::object_placement::ObjectType;
        use blam_sim::render::render_objects::ObjectFade;
        use blam_sim::render::render_objects_reach::{ReachFadeThrottle, ReachImposterPolicy, ReachLodView, REACH_OBJECT_FADE_MODIFIER, reach_compute_lod_and_alpha, reach_lod_byte};
        use blam_sim::render::render_view::DepthConvention;
        use blam_sim::visibility::visibility_collection::collection_lod_scale;
        use crate::rasterizer::rasterizer_stipple_reach::{StippleSets, fade_byte, fade_level};
        use crate::render::render_objects::halo3_place_object_meshes;
        use crate::render::render_scene::Scene;
        let placing = crate::render::render_objects_reach::shield_impact::level::tests::kit_objects_placing(
            blam_tags::game::GameId::HaloReach,
            "levels\\multi\\35_island\\35_island",
            &[(ObjectType::Biped, "biped", "objects\\characters\\marine\\marine")],
        );
        let Some((objects, source, added)) = placing else { return };
        let object = added[0];
        let lod = objects.definition_of(object).and_then(|d| d.reach_lod).expect("a Reach model");
        let ObjectFade::Reach { center, radius, begin, disappear, instance, .. } = objects.objects[object].fade else { panic!("a Reach fade") };
        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut scene = Scene::default();
        let mut builder = super::ReachObjectMeshes::new(&crate::host::test_host(), &source, &mut shaders, DepthConvention::Direct);
        let placed = {
            let mut build = |s: &mut Scene, m: &_, r: &_, pose: Option<&[[f32; 4]]>| builder.build_posed(s, m, r, pose);
            halo3_place_object_meshes(&mut scene, &objects, &mut build)
        };
        super::apply_detail_culls(&mut scene, &objects, placed.instances.clone(), builder.detail_culls(), builder.instance_meshes());
        let pick = objects.instances[objects.instance(object).expect("drawn") as usize].pick;
        let mine: Vec<u32> = placed.instances.filter(|&i| scene.instances[i as usize].pick == pick).collect();
        let gear: Vec<u32> = mine.iter().copied().filter(|&i| builder.instance_meshes().contains(&scene.instances[i as usize].mesh.0)).collect();
        let body: Vec<u32> = mine.iter().copied().filter(|&i| !builder.instance_meshes().contains(&scene.instances[i as usize].mesh.0) && !builder.detail_culls().contains_key(&scene.instances[i as usize].mesh.0)).collect();
        assert!(!gear.is_empty() && !body.is_empty(), "gear {gear:?} body {body:?}");
        let view_at = |lod: f32| {
            let camera = |x: f32| blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x, y: center[1], z: center[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
            let k = collection_lod_scale(&camera(0.0));
            camera(center[0] - radius - lod / k)
        };
        let game = |d: f32| {
            let own = blam_sim::render::render_objects_reach::ReachModelLod { begin: begin / REACH_OBJECT_FADE_MODIFIER, disappear: disappear / REACH_OBJECT_FADE_MODIFIER, policy: ReachImposterPolicy::Never, ..lod };
            reach_compute_lod_and_alpha(&own, &ReachFadeThrottle::MCC, &ReachLodView { distance: d, camo: 0.0, shadow_scale: 1.0, ticks_since_death: None })
        };
        // Through the gear's ramp (it ends at `instance`, 4 wu wide at most)
        // and the body's, to just past each end.
        let steps = 400;
        let mut fractional = 0;
        let (mut drawn, mut cut) = (0, 0);
        let ranges = [(instance - 5.0, instance + 0.5), (begin - 1.0, disappear + 0.5)];
        for (from, to) in ranges {
            for k in 0..=steps {
                let d = from + (to - from) * k as f32 / steps as f32;
                let alphas = game(d);
                let visible = crate::render::render_visibility::cull(&scene, &view_at(d), None);
                let held = |i: u32| visible.instances.iter().find(|(at, _)| *at == i).map(|(_, alpha)| *alpha);
                for (group, alpha) in [(&gear, alphas.instance), (&body, alphas.model)] {
                    if alpha > 0.0 && alpha < 1.0 {
                        fractional += 1;
                        assert!(fade_level(fade_byte(alpha)) < 4, "control: a stipple would have faded it at {d} ({alpha})");
                    }
                    for &i in group.iter() {
                        if reach_lod_byte(alpha) != 0 {
                            drawn += 1;
                            assert_eq!(held(i), Some(1.0), "drawn whole at {d} (the game's alpha {alpha})");
                        } else {
                            cut += 1;
                            assert_eq!(held(i), None, "not drawn at {d} (the game's alpha {alpha})");
                        }
                    }
                }
                let sets = StippleSets::split(&visible);
                assert!(sets.faded.iter().all(|(_, set)| set.instances.iter().all(|(i, _)| !mine.contains(i))), "none of the marine's draws is stippled at {d}");
            }
        }
        eprintln!("NOTE marine: {fractional} fractional alphas, {drawn} draws whole, {cut} cut");
        assert!(fractional > 100 && drawn > 0 && cut > 0);
        // The cut itself: a byte of 1 draws, an alpha under 1/255 does not.
        let at_alpha = |alpha: f32| disappear - alpha * (disappear - begin);
        for (alpha, wanted) in [(1.5 / 255.0, Some(1.0)), (0.5 / 255.0, None)] {
            let d = at_alpha(alpha);
            let visible = crate::render::render_visibility::cull(&scene, &view_at(d), None);
            assert_eq!(visible.instances.iter().find(|(at, _)| *at == body[0]).map(|(_, a)| *a), wanted, "the body at alpha {alpha}");
        }
    }

    /// With the Reach kit: a placed `generator_x_large` (a machine whose
    /// render model flags parts `draw cull distance medium` and `close`,
    /// its model's detail distances all unset, so `model_postprocess_lod`'s
    /// defaults: midrange 0.25 and close 0.08 of the imposter render
    /// distance) draws its parts as meshes of their own per cull, and
    /// across each detail distance the flagged parts drop out while the
    /// rest keep the object's fade: inside the close distance every part
    /// draws, past it the close parts are gone, past the midrange the
    /// medium ones. Control: the unflagged parts' alpha is the object's
    /// LOD fade throughout, and the flagged ones take that same alpha
    /// where they draw.
    #[test]
    fn kit_generator_parts_drop_out_at_their_detail_distances() {
        use blam_sim::objects::object_placement::ObjectType;
        use blam_sim::render::render_objects::ObjectFade;
        use blam_sim::render::render_view::DepthConvention;
        use blam_sim::visibility::visibility_collection::{FadeRange, collection_lod_scale};
        use crate::render::render_objects::halo3_place_object_meshes;
        use crate::render::render_scene::Scene;
        let path = "objects\\props\\human\\unsc\\generator_x_large\\generator_x_large";
        let placing = crate::render::render_objects_reach::shield_impact::level::tests::kit_objects_placing(
            blam_tags::game::GameId::HaloReach,
            "levels\\multi\\35_island\\35_island",
            &[(ObjectType::Machine, "device_machine", path)],
        );
        let Some((objects, source, added)) = placing else { return };
        assert_eq!(added.len(), 1, "the placed generator is created");
        let object = added[0];
        let ObjectFade::Reach { center, radius, begin, disappear, midrange, close, .. } = objects.objects[object].fade else {
            panic!("a Reach fade: {:?}", objects.objects[object].fade);
        };
        eprintln!("NOTE generator: begin {begin} disappear {disappear} midrange {midrange} close {close} radius {radius}");
        assert!(close < midrange && midrange < begin, "the defaults' order");
        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut scene = Scene::default();
        let mut builder = super::ReachObjectMeshes::new(&crate::host::test_host(), &source, &mut shaders, DepthConvention::Direct);
        let placed = {
            let mut build = |s: &mut Scene, m: &_, r: &_, pose: Option<&[[f32; 4]]>| builder.build_posed(s, m, r, pose);
            halo3_place_object_meshes(&mut scene, &objects, &mut build)
        };
        let changed = super::apply_detail_culls(&mut scene, &objects, placed.instances.clone(), builder.detail_culls(), builder.instance_meshes());
        let pick = objects.instances[objects.instance(object).expect("drawn") as usize].pick;
        let mine: Vec<u32> = placed.instances.filter(|&i| scene.instances[i as usize].pick == pick).collect();
        let cull_of = |i: u32| builder.detail_culls().get(&scene.instances[i as usize].mesh.0).copied();
        let plain: Vec<u32> = mine.iter().copied().filter(|&i| cull_of(i).is_none()).collect();
        let medium: Vec<u32> = mine.iter().copied().filter(|&i| cull_of(i).is_some_and(|c| c.medium && !c.close)).collect();
        let closer: Vec<u32> = mine.iter().copied().filter(|&i| cull_of(i).is_some_and(|c| c.close && !c.medium)).collect();
        assert!(!plain.is_empty() && !medium.is_empty() && !closer.is_empty(), "plain {plain:?} medium {medium:?} close {closer:?}");
        assert!(changed >= medium.len() + closer.len());
        // A view down +x from a point `lod` LOD units from the root sphere.
        let view_at = |lod: f32| {
            let probe = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
            let k = collection_lod_scale(&probe);
            let x = center[0] - radius - lod / k;
            blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x, y: center[1], z: center[2] }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360])
        };
        let alpha = |i: u32, lod: f32| {
            let instance = &scene.instances[i as usize];
            let sphere = crate::render::render_visibility::instance_sphere(&scene, i).expect("a sphere");
            instance.fade.alpha(&view_at(lod), &sphere)
        };
        let object_alpha = |lod: f32| FadeRange::of_object(objects.objects[object].fade).alpha(&view_at(lod), &objects.objects[object].sphere);
        for (lod, close_draws, medium_draws) in [(close - 1.5, true, true), (close + 0.5, false, true), (midrange - 1.5, false, true), (midrange + 0.5, false, false), (begin + 0.5 * (disappear - begin), false, false)] {
            let whole = object_alpha(lod);
            assert!(whole > 0.0, "the object still draws at {lod}");
            for &i in &plain {
                assert!((alpha(i, lod) - whole).abs() < 1e-4, "control: a plain part at {lod}");
            }
            for &i in &closer {
                assert_eq!(alpha(i, lod) > 0.0, close_draws, "a close part at {lod}");
                if close_draws {
                    assert!((alpha(i, lod) - whole).abs() < 1e-4);
                }
            }
            for &i in &medium {
                assert_eq!(alpha(i, lod) > 0.0, medium_draws, "a medium part at {lod}");
            }
        }
    }
}

pub mod imposters;
pub mod shield_impact;
