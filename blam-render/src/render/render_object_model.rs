//! Object models: how the render model of an object becomes meshes of a scene,
//! for every game, for a level and for the preview of one object.
//!
//! A render model is built once ([`ModelMeshes`]), whatever draws it. Its
//! meshes hold no pose, no variant, no color and no level of detail: what one
//! object shows is a list of parts ([`ModelMeshes::choose`]), its pose and
//! colors are in its row. So ten thousand trees are one mesh, and an object
//! that turns, changes its variant or loses a region makes none.
//!
//! [`ObjectModelBuilder`] does all that is alike in the games. What differs is a
//! rule set ([`ModelRules`]): which materials a part needs and how one is made.
//! Three things a builder must get right, whichever game it is:
//!
//! - A mesh that uses more nodes than the shader's table of matrices holds comes
//!   as several pieces, and each becomes a mesh of its own. None is left out.
//! - A part whose shader cannot be made draws with the game's stand-in. Only a
//!   part that the game itself skips is missing.
//! - Workers read and pack in any order. Meshes and materials get their numbers
//!   afterwards, in the order of the models, their meshes and their parts.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::animations::facial_animation::FacialMeshes;
use blam_sim::models::models::{BatchOutline, InstancedRenderMesh, LoadedRenderModel, ModelVariant, RenderModelBatch};
use blam_sim::objects::object_definitions::{ModelRegion, ObjectDefinition, ObjectModel};
use blam_sim::render_methods::surface_shader::{SurfaceShader, geometry_shader};
use blam_sim::scenario::par_map::par_map;
use blam_sim::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecord};
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::compose;
use blam_tags::material::TransparentShadowPolicy;
use blam_tags::math::real_math::{Aabb, basis_apply};
use blam_tags::render_geometry::{
    GeometryMesh, GeometryMeshFlags, GeometryMeshes, GeometryParams, GeometryPiece, IndexFormat, LevelVertexLayout, MeshFault,
    MeshLighting, MeshPlan, MeshReader, MeshVertexType, MeshWriter, RenderGeometry, TexcoordRounding, Transfer, VertexIn,
    VertexRange, VertexStream, build_render_geometry,
};
use blam_tags::render_model::{GeometryPartType, MeshPartFlags, RenderMeshPart, RenderModel, RenderModelFlags};
use blam_tags::{TagKey, TagLoadError, TagReferenceAt};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::SceneBase;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{CePartLink, MeshDesc, MeshId, MeshPart, PartKind, SortPoint, StreamDesc};
use crate::render::render_objects_halo2::SceneryBucket;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_surface_library::{SurfaceKey, SurfaceLibrary};
use crate::render_methods::material_build::{MaterialBuild, guarded_material, shader_name};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

/// Puts the reusable pieces of a standalone mesh into the scene. Each piece
/// keeps its native buffers; its placements differ only in their transforms.
/// The caller still places the ordinary batches (collision, portals, and
/// uninstanced geometry) through its regular preview path.
pub(crate) fn place_instanced_preview(
    sink: &mut SceneSink,
    model: &LoadedRenderModel,
    root: Option<ObjectIndex>,
    transform: &[f32; 12],
    mut material: impl FnMut(&mut SceneSink, &InstancedRenderMesh, &MeshDesc, &RenderModelBatch) -> Option<(MaterialId, PartKind)>,
) {
    for source in &model.instanced_meshes {
        if source.placements.is_empty() {
            continue;
        }
        let streams = source.streams.iter().map(|(kind, data)| StreamDesc::of(*kind, Some(data.clone()))).collect();
        let mut mesh = MeshDesc::new(VertexLayout::of(source.layout), source.vertices.clone(), source.indices.clone(), Vec::new(), source.bounds)
            .with_streams(streams);
        let mut parts = Vec::new();
        for batch in &source.batches {
            let group = if batch.outline == BatchOutline::Lines { 2 } else { 3 };
            let count = batch.index_count.min(source.indices.count.saturating_sub(batch.index_start)) / group * group;
            if count == 0 {
                continue;
            }
            let Some((material, kind)) = material(sink, source, &mesh, batch) else { continue };
            parts.push(MeshPart {
                kind,
                sort: batch.sort_position.map(|position| SortPoint::of_batch(position, None)),
                ..MeshPart::new(batch.index_start, count, material)
            });
        }
        if parts.is_empty() {
            continue;
        }
        mesh.parts = parts;
        let mesh = sink.mesh(mesh);
        for placement in source.placements.iter() {
            let slot = sink.base.instance + sink.scene.instances.len() as u32;
            sink.instance(Instance {
                mesh,
                transform: compose(transform, &placement.transform),
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: DrawableTags::OBJECT,
                pick: root.map_or_else(|| PickId::instance(slot), |index| PickId::object(index.0)),
                // This row already includes the root transform. Attaching the
                // root's object row would replace it with that object's pose.
                object: None,
                parts: PartChoice::All,
                layer: Layer::Objects,
            });
        }
    }
}

/// One render model in a scene: every mesh once, for all variants, levels of
/// detail and objects.
#[derive(Debug, Clone)]
pub struct ModelMeshes {
    pub model: TagKey,
    pub order: RegionOrder,
    pub meshes: Vec<ModelMesh>,
    /// Object space, default pose, every part that was made. A box of size 0 at
    /// the origin for a model that draws nothing.
    pub bounds: Aabb,
    /// What the vertices, indices and streams of the meshes take.
    pub bytes: u64,
}

/// What an object says of its render model that the model itself does not, part
/// of what a built model is found by. The few that differ in it get meshes of
/// their own over the same vertices.
///
/// The order of the see-through parts by region is two rules, not one:
/// `farther` belongs to the variant, `place` to the model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegionOrder {
    /// By region, into [`SortPoint::farther`]. Halo 2: `(option - 5) x 0.001` of
    /// the variant's `sort order`, `no sorting` 0 (0x82C500). Halo 3 and later:
    /// the region's index x 0.1 (0x140BB056D). Empty: 0 for all.
    pub farther: Arc<[f32]>,
    /// By region, into [`MeshPart::sort_region`]: the place in the model's block
    /// `region sort`, from 1; 0 is not listed. ODST, Reach, Halo 4, Halo 2
    /// Anniversary. Empty: the model has no such block.
    pub place: Arc<[u8]>,
    /// The faces that the object's animations can move. Halo 4, Halo 2
    /// Anniversary.
    pub faces: Option<FacialMeshes>,
}

impl RegionOrder {
    pub fn of(tags: &Tags, game: GameId, definition: &ObjectDefinition, variant: Option<&ModelVariant>) -> Self {
        let regions: &[ModelRegion] = match &definition.model {
            Some(model) => &model.regions,
            None => &[],
        };
        // An object plays the clips of its own graph and of that graph's
        // parents, and no others.
        let faces = match game {
            GameId::Halo4 | GameId::Halo2Amp => ObjectClips::new(tags).chain(definition).and_then(|chain| chain.facial_meshes()),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        Self { faces, ..Self::of_regions(game, regions, &definition.region_sort, variant) }
    }

    /// The faces of `model` that can move. The far model of an object is not
    /// the one its animations were made for.
    fn faces_of(&self, model: &TagKey) -> Option<FacialMeshes> {
        self.faces.clone().filter(|faces| &faces.render == model)
    }

    fn of_regions(game: GameId, regions: &[ModelRegion], region_sort: &[String], variant: Option<&ModelVariant>) -> Self {
        let farther: Arc<[f32]> = match game {
            GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Arc::default(),
            GameId::Halo2 => regions
                .iter()
                .map(|region| variant.and_then(|variant| variant.region(&region.name)).map_or(0.0, |region| region.sort))
                .collect(),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
                (0..regions.len()).map(|region| region as f32 * 0.1).collect()
            }
        };
        let listed = match game {
            GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => region_sort,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => &[],
        };
        let place: Arc<[u8]> = if listed.is_empty() {
            Arc::default()
        } else {
            regions.iter().map(|region| place_in(listed, &region.name)).collect()
        };
        Self { farther, place, faces: None }
    }
}

/// `region`'s place in the block `region sort`, from 1; 0 when it is not
/// listed.
fn place_in(listed: &[String], region: &str) -> u8 {
    if region.is_empty() {
        return 0;
    }
    let at = listed.iter().position(|name| name.eq_ignore_ascii_case(region));
    at.map_or(0, |at| u8::try_from(at + 1).unwrap_or(u8::MAX))
}

/// One mesh of the scene: at most [`ModelSpec::node_slots`] nodes.
/// [`MeshDesc::nodes`] lists them (slot to node of the model). A mesh that
/// follows one node lists that one, and a draw uploads one matrix.
#[derive(Debug, Clone)]
pub struct ModelMesh {
    pub mesh: MeshId,
    /// `parts[i]` describes [`MeshDesc::parts`]`[i]`.
    pub parts: Vec<ModelPart>,
}

/// What one part of a mesh belongs to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPart {
    pub region: u8,
    pub permutation: u16,
    /// A bit for each level of detail, bit 0 the finest. Halo CE has five
    /// levels, Halo 2 six; in every other game all bits are set.
    pub levels: u8,
    /// Halo 3 and later: the part draws only while this instance of the model's
    /// instance group is chosen (`ObjectDefinition::variant_instances`).
    pub instance: Option<u8>,
    pub role: PartRole,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PartRole {
    Drawn,
    /// A painted marking (a decal shader on an object): the albedo pass over the
    /// object's own stencil, never a shadow caster.
    Decal,
    /// Reach, Halo 4, Halo 2 Anniversary: a part that leaves with distance
    /// before its object does.
    Detail {
        /// Which alpha of `ObjectLod::detail` it goes by: 0.0 the mid range one
        /// (`draw cull distance medium`), 1.0 the close one (`draw cull distance
        /// close`).
        size: f32,
    },
    /// Halo 4 and Halo 2 Anniversary: the same triangles once more for the
    /// sorted depth pass. Never picked, never cast. It stands right after the
    /// part it repeats and shows only with it.
    Twin,
}

/// What an object shows now.
#[derive(Debug, Clone, Copy)]
pub struct ModelChoice<'a> {
    /// By region; `None` draws nothing, also for a region hidden by hand. A
    /// region past the end shows its first permutation.
    pub permutations: &'a [Option<u16>],
    pub instances: u128,
    pub level: u8,
}

/// Whether a choice of permutations draws this one.
fn shows(permutations: &[Option<u16>], region: u8, permutation: u16) -> bool {
    permutations.get(usize::from(region)).copied().unwrap_or(Some(0)) == Some(permutation)
}

/// Whether the mask of a permutation or a variant has this instance.
fn has_instance(mask: u128, instance: u8) -> bool {
    1u128.checked_shl(u32::from(instance)).is_some_and(|bit| mask & bit != 0)
}

/// How many instances the masks of the tags can name.
const MOST_INSTANCES: usize = 128;

impl ModelMeshes {
    /// Index into [`Self::meshes`] and the parts that show, in mesh order.
    /// Meshes that show nothing are left out; [`PartChoice::All`] when all parts
    /// show.
    pub fn choose(&self, choice: &ModelChoice<'_>) -> Vec<(u16, PartChoice)> {
        let level = 1u8 << choice.level.min(7);
        // An instance that two shown regions allow is one instance, and draws
        // once: by the region it is found in first.
        let mut drawn_by: [Option<(u8, u16)>; MOST_INSTANCES] = [None; MOST_INSTANCES];
        let mut chosen = Vec::with_capacity(self.meshes.len());
        for (index, mesh) in (0..=u16::MAX).zip(&self.meshes) {
            let mut shown = Vec::with_capacity(mesh.parts.len());
            for (at, part) in (0..=u16::MAX).zip(&mesh.parts) {
                if part.levels & level == 0 || !shows(choice.permutations, part.region, part.permutation) {
                    continue;
                }
                if let Some(instance) = part.instance {
                    let Some(by) = drawn_by.get_mut(usize::from(instance)) else { continue };
                    let here = (part.region, part.permutation);
                    if !has_instance(choice.instances, instance) || *by.get_or_insert(here) != here {
                        continue;
                    }
                }
                shown.push(at);
            }
            if shown.is_empty() {
                continue;
            }
            let parts = if shown.len() == mesh.parts.len() { PartChoice::All } else { PartChoice::Some(shown.into()) };
            chosen.push((index, parts));
        }
        chosen
    }

    /// The box around the chosen meshes in the default pose; `meshes` gives the
    /// box of one. [`Aabb::EMPTY`] when nothing is chosen.
    pub fn chosen_bounds(&self, chosen: &[(u16, PartChoice)], meshes: impl Fn(MeshId) -> Aabb) -> Aabb {
        chosen
            .iter()
            .filter(|(_, parts)| *parts != PartChoice::None)
            .filter_map(|(mesh, _)| self.meshes.get(usize::from(*mesh)))
            .map(|mesh| meshes(mesh.mesh))
            .fold(Aabb::EMPTY, Aabb::union)
    }

    /// After the driver has merged the layers.
    pub fn rebase(&mut self, at: SceneBase) {
        for mesh in &mut self.meshes {
            mesh.mesh.0 += at.mesh;
        }
    }
}

/// The numbers and switches of one game's objects.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Node matrices one draw can have: Halo CE 44, Halo 2 64 (as its vertex
    /// shaders' constants hold), Halo 3 to Halo 2 Anniversary 70.
    pub node_slots: u8,
    /// Reach, Halo 4, Halo 2 Anniversary: one slot is kept for vertices without
    /// weights, in meshes that have such vertices. No Halo 3 mesh has any.
    pub unweighted_slot: bool,
}

/// Which baked transfer data a mesh has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrtKind {
    None,
    Halo2,
    Linear,
    Quadratic,
    Ambient,
}

impl PrtKind {
    pub fn of(game: GameId, mesh: &GeometryMesh) -> Self {
        match game {
            GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::None,
            GameId::Halo2 => {
                if mesh.pieces.iter().any(|piece| piece.stream(VertexStream::Halo2Prt).is_some()) {
                    Self::Halo2
                } else {
                    Self::None
                }
            }
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => match mesh.lighting {
                MeshLighting::Probe | MeshLighting::VertexColor => Self::None,
                MeshLighting::Prt(Transfer::Ambient) => Self::Ambient,
                MeshLighting::Prt(Transfer::Linear) => Self::Linear,
                MeshLighting::Prt(Transfer::Quadratic) => Self::Quadratic,
            },
        }
    }
}

/// What differs by game when a model becomes meshes. A rule set lives as long as
/// the world, since edits build with it: it borrows nothing and holds no tag and
/// no lock.
///
/// It says nothing of vertices: layout, nodes and streams of a mesh are those
/// of its [`GeometryPiece`].
pub trait ModelRules: Send + Sync + 'static {
    fn spec(&self) -> &ModelSpec;

    /// What the part needs, in drawing order. Several requests draw the same
    /// triangles again (shaders of Halo CE and Halo 2 with more passes than one
    /// entry, Halo 4's twins). Empty: the game draws nothing there.
    ///
    /// A rule set cannot name a tag's key. Where the part has a shader and
    /// [`SurfaceKey::shader`] is `None`, the builder puts the shader's key in.
    fn requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial>;

    /// Halo 2 scenery with a placed lightmap bucket.
    fn scenery_lit_requests(&self, part: &PartRequest<'_>) -> Vec<PartMaterial> {
        self.requests(part)
    }

    /// Runs on a worker, in any order. A shader that cannot be made gives the
    /// game's own stand-in (`shaders\invalid`, the test grid), never silence.
    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey) -> Option<MaterialEntry>;

    /// The same part on a piece with model-owned AO; excluded parts may
    /// still need to declare the piece's additional UV stream.
    fn lightmapped_requests(&self, part: &PartRequest<'_>, _lightmap: &ModelAoPiece, _excluded: bool) -> Vec<PartMaterial> {
        self.requests(part)
    }

    fn lightmapped_material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, _lightmap: &ModelAoPiece) -> Option<MaterialEntry> {
        self.material(cx, key)
    }
}

/// Baked AO for one piece of an authored render-model mesh. `source_vertices`
/// maps piece-local GPU indices back to the tag's vertices after splitting.
#[derive(Clone)]
pub struct ModelAoPiece {
    pub map: Arc<LightmapBsp>,
    pub entry: Halo4Entry,
    pub offset: u32,
    pub vertex_count: u32,
    pub source_vertices: Option<Arc<[u32]>>,
    pub uv: Option<blam_tags::render_geometry::VertexRange>,
}

/// One part of a model's mesh, as a rule set is asked about it.
pub struct PartRequest<'a> {
    pub tags: &'a Tags,
    pub model: &'a ObjectModel,
    /// The material's shader or render method. `None`: the slot is empty.
    pub shader: Option<&'a TagReference>,
    /// Its index in the model's list of materials.
    pub material_index: u16,
    /// How the mesh is lit, and whether it follows one node.
    pub mesh: &'a GeometryMesh,
    /// The list the part goes on by its shader.
    pub part_kind: PartKind,
    /// Halo CE: the shader permutation of the model's material.
    pub shader_permutation: i16,
    /// Halo 4: an animation of the object can move the mesh's face, which then
    /// draws with other passes.
    pub face_moves: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PartMaterial {
    pub key: SurfaceKey,
    pub kind: PartKind,
    pub role: PartRole,
}

/// Which parts a build makes. It picks meshes: a mesh is made whole or not at
/// all.
///
/// A level asks for what its objects can show. The preview of one object asks
/// for the parts it shows, and for [`Self::All`] after the first whole picture.
/// A later call that wants more makes the missing meshes and their materials
/// only.
#[derive(Debug, Clone, PartialEq)]
pub enum WantedParts {
    All,
    Of(Vec<OwnedModelChoice>),
}

/// [`ModelChoice`] for a build, with a bit for each wanted level.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedModelChoice {
    pub permutations: Arc<[Option<u16>]>,
    pub instances: u128,
    pub levels: u8,
}

/// The one builder of object models. It holds what it built, by the model's
/// key.
pub struct ObjectModelBuilder<R: ModelRules> {
    pub rules: R,
    library: SurfaceLibrary<ModelSurfaceKey>,
    models: HashMap<ModelBuildKey, BuiltModel>,
}

/// A baked scenery copy shares its shader materials, but its vertices have an
/// extra stream from a particular BSP and lightmap record. A face that can move
/// has more passes than one that cannot.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ModelBuildKey {
    tag: TagKey,
    faces: Option<FacialMeshes>,
    scenery: Option<(blam_sim::scenario::scenario_constants::BspIndex, u16)>,
}

pub(super) type PlacedModelRequest<'a> = (&'a Arc<ObjectModel>, &'a RegionOrder, WantedParts, Option<SceneryBucket<'a>>);

impl<R: ModelRules> ObjectModelBuilder<R> {
    pub fn new(rules: R) -> Self {
        Self { rules, library: SurfaceLibrary::default(), models: HashMap::new() }
    }

    /// The meshes of each model, parallel to `models`: into `sink` the first
    /// time, later the same ids. A call that wants more of a model than there
    /// is gives a new [`ModelMeshes`] with all of it in the tag's order; the ids
    /// that exist stay.
    ///
    /// Order of new meshes: the model's mesh order. Order of parts: region,
    /// permutation, level, then the tag's part order.
    ///
    /// A model that cannot be read is noted and draws nothing, until
    /// [`Self::forget`] is told of a change. An error concerns the whole job (it
    /// was cancelled, a tag changed meanwhile, a model names no render model,
    /// which none that was read from a tag does), and nothing was added then.
    pub fn meshes(
        &mut self,
        sink: &mut SceneSink,
        cx: &MaterialBuild<'_>,
        models: &[(&Arc<ObjectModel>, &RegionOrder, WantedParts)],
    ) -> Result<Vec<Arc<ModelMeshes>>, TagLoadError> {
        let requests: Vec<_> = models.iter().map(|(model, order, parts)| (*model, *order, parts.clone(), None)).collect();
        self.placed_meshes(sink, cx, &requests)
    }

    pub(super) fn placed_meshes(
        &mut self,
        sink: &mut SceneSink,
        cx: &MaterialBuild<'_>,
        models: &[PlacedModelRequest<'_>],
    ) -> Result<Vec<Arc<ModelMeshes>>, TagLoadError> {
        let (jobs, asked) = Job::of_requests(cx.tags, models)?;
        let threads = worker_threads();
        let prepared: Vec<Prepared> =
            par_map(&jobs, threads, |job| Prepared::of(&self.rules, cx, job, self.models.get(&job.key)))
                .into_iter()
                .collect::<Result<_, _>>()?;

        let mut seen = HashSet::new();
        let missing: Vec<_> = prepared
            .iter()
            .flat_map(Prepared::surfaces)
            .filter(|(key, _)| self.library.known(key).is_none() && seen.insert(*key))
            .collect();
        let made = par_map(&missing, threads, |(key, lightmap)| {
            guarded_material(cx.tags, key.surface.shader.as_ref(), || match lightmap {
                Some(lightmap) => self.rules.lightmapped_material(cx, &key.surface, lightmap),
                None => self.rules.material(cx, &key.surface),
            })
        });
        // A reader answers a cancelled job with errors, so what was made of
        // them is not the material.
        if cx.tags.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        for ((key, _), entry) in missing.into_iter().zip(made) {
            if entry.is_none() {
                let name = shader_name(cx.tags, key.surface.shader.as_ref());
                // The note that names the file says enough.
                if !cx.tags.is_missing_a_file(&name) {
                    cx.tags.note(format!("{name}: no material could be made, its parts are not drawn"));
                }
            }
            self.library.add(sink, key, entry);
        }

        let mut answers = Vec::with_capacity(jobs.len());
        for (job, prepared) in jobs.iter().zip(prepared) {
            let built = self.models.entry(job.key.clone()).or_default();
            let wanted = built.take(prepared);
            let orders = job.orders.iter().zip(&wanted);
            let of_job: Vec<Arc<ModelMeshes>> = orders
                .map(|((order, _), wanted)| built.placed(&job.key.tag, order, wanted, &self.library, sink, &|mesh| cx.sink.mesh(mesh)))
                .collect();
            answers.push(of_job);
        }
        Ok(asked.into_iter().map(|(job, order)| Arc::clone(&answers[job][order])).collect())
    }

    pub fn known(&self, model: &TagKey, order: &RegionOrder) -> Option<&Arc<ModelMeshes>> {
        let key = ModelBuildKey { tag: model.clone(), faces: order.faces_of(model), scenery: None };
        self.models.get(&key)?.orders.iter().map(|built| &built.meshes).find(|meshes| meshes.order == *order)
    }

    /// A render model or a shader has changed: the next [`Self::meshes`] builds
    /// what was made of it again. True if anything was.
    pub fn forget(&mut self, tag: &TagKey) -> bool {
        let local_to = |key: &ModelSurfaceKey| key.scope.as_ref().is_some_and(|scope| &scope.model == tag || &scope.lightmap == tag);
        let mut had = false;
        self.models.retain(|key, model| {
            let uses_lightmap = model.list.source.lightmap.as_ref().is_some_and(|source| &source.key == tag);
            let forget = &key.tag == tag || uses_lightmap;
            had |= forget;
            !forget
        });
        had |= self.library.forget_where(|key| local_to(key) || key.surface.shader.as_ref() == Some(tag));
        for built in self.models.values_mut() {
            had |= built.forget_shader(tag);
        }
        had
    }

    /// After the driver has merged the layers.
    pub(super) fn rebase(&mut self, at: SceneBase) -> HashMap<*const ModelMeshes, Arc<ModelMeshes>> {
        self.library.rebase(at);
        let mut moved = HashMap::new();
        for order in self.models.values_mut().flat_map(|built| &mut built.orders) {
            let before = Arc::as_ptr(&order.meshes);
            Arc::make_mut(&mut order.meshes).rebase(at);
            moved.insert(before, Arc::clone(&order.meshes));
        }
        moved
    }
}

/// Threads for one call: one of the machine's stays free for the window, one
/// for the pipeline workers.
fn worker_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |threads| threads.get().saturating_sub(2).max(1))
}

/// An answer about a tag that cannot be used is a note and `None`; an error
/// that concerns the whole job ends it.
fn usable<T>(tags: &Tags, answer: Result<T, TagLoadError>) -> Result<Option<T>, TagLoadError> {
    match answer {
        Err(error @ (TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. } | TagLoadError::Cancelled)) => Err(error),
        answer => Ok(tags.noted(answer)),
    }
}

/// Everything one call wants of one model: what one worker does.
struct Job<'a> {
    key: ModelBuildKey,
    model: &'a ObjectModel,
    scenery: Option<SceneryBucket<'a>>,
    /// Each order of regions once, in the order they were asked for.
    orders: Vec<(&'a RegionOrder, Vec<&'a WantedParts>)>,
}

/// A job index and the index of the requested order within that job.
type RequestOrder = (usize, usize);

impl<'a> Job<'a> {
    /// The jobs, by first mention, and for each request its job and the place of
    /// its order in there.
    fn of_requests(
        tags: &Tags,
        models: &'a [PlacedModelRequest<'a>],
    ) -> Result<(Vec<Self>, Vec<RequestOrder>), TagLoadError> {
        let mut jobs: Vec<Self> = Vec::new();
        let mut places = HashMap::new();
        let mut asked = Vec::with_capacity(models.len());
        for (model, order, wanted, scenery) in models {
            let tag = tags.key(&model.render_model)?;
            let faces = order.faces_of(&tag);
            let key = ModelBuildKey { tag, faces, scenery: scenery.map(|bucket| (bucket.bsp, bucket.entry)) };
            let place = *places.entry(key.clone()).or_insert_with(|| {
                jobs.push(Self { key, model, scenery: *scenery, orders: Vec::new() });
                jobs.len() - 1
            });
            let orders = &mut jobs[place].orders;
            let at = orders.iter().position(|(known, _)| known == order).unwrap_or_else(|| {
                orders.push((*order, Vec::new()));
                orders.len() - 1
            });
            orders[at].1.push(wanted);
            asked.push((place, at));
        }
        Ok((jobs, asked))
    }
}

/// The number the model's placed instances have among its meshes: after all of
/// the tag's.
const PLACED_INSTANCES: u32 = u32::MAX;

/// What the builder keeps of one model.
#[derive(Default)]
struct BuiltModel {
    list: Arc<MeshList>,
    /// By mesh number, for as long as the model is here: every order of regions
    /// draws the same vertices, also after a shader has changed.
    geometry: BTreeMap<u32, MeshGeometry>,
    /// By mesh number, the meshes that were asked for. An empty list draws
    /// nothing.
    planned: BTreeMap<u32, Vec<PlannedMesh>>,
    /// Every shader that `planned` was made from.
    shaders: BTreeSet<TagKey>,
    orders: Vec<BuiltOrder>,
}

/// The model under one order of regions.
struct BuiltOrder {
    meshes: Arc<ModelMeshes>,
    /// Mesh number and piece of each of `meshes`.
    numbers: Vec<(u32, u16)>,
    /// The mesh numbers that are in it, also those that draw nothing.
    made: BTreeSet<u32>,
}

impl BuiltModel {
    /// Takes in what a worker made, and gives the meshes each order of the job
    /// wants.
    fn take(&mut self, prepared: Prepared) -> Vec<BTreeSet<u32>> {
        let Prepared { list, geometry, planned, shaders, wanted } = prepared;
        self.list = list;
        self.geometry.extend(geometry);
        self.planned.extend(planned);
        self.shaders.extend(shaders);
        wanted
    }

    /// The model under `order`, with at least the meshes `wanted`. `upload`
    /// hears of every new mesh.
    fn placed(
        &mut self,
        model: &TagKey,
        order: &RegionOrder,
        wanted: &BTreeSet<u32>,
        library: &SurfaceLibrary<ModelSurfaceKey>,
        sink: &mut SceneSink,
        upload: &dyn Fn(&MeshDesc),
    ) -> Arc<ModelMeshes> {
        let known = self.orders.iter().position(|built| built.meshes.order == *order);
        let at = known.unwrap_or_else(|| {
            self.orders.push(BuiltOrder::empty(model, order));
            self.orders.len() - 1
        });
        let built = &mut self.orders[at];
        let missing: Vec<u32> = wanted.difference(&built.made).copied().collect();
        if !missing.is_empty() {
            built.add(&missing, &self.planned, library, sink, upload);
        }
        Arc::clone(&built.meshes)
    }

    fn forget_shader(&mut self, shader: &TagKey) -> bool {
        if !self.shaders.contains(shader) {
            return false;
        }
        self.planned.clear();
        self.shaders.clear();
        self.orders.clear();
        true
    }
}

impl BuiltOrder {
    fn empty(model: &TagKey, order: &RegionOrder) -> Self {
        let meshes = ModelMeshes {
            model: model.clone(),
            order: order.clone(),
            meshes: Vec::new(),
            bounds: Aabb::default(),
            bytes: 0,
        };
        Self { meshes: Arc::new(meshes), numbers: Vec::new(), made: BTreeSet::new() }
    }

    /// Puts the meshes `numbers` (ascending) into the scene and makes the list
    /// anew: all in the tag's order, the older ones with their ids.
    fn add(
        &mut self,
        numbers: &[u32],
        planned: &BTreeMap<u32, Vec<PlannedMesh>>,
        library: &SurfaceLibrary<ModelSurfaceKey>,
        sink: &mut SceneSink,
        upload: &dyn Fn(&MeshDesc),
    ) {
        let mut bounds = if self.numbers.is_empty() { Aabb::EMPTY } else { self.meshes.bounds };
        let mut bytes = self.meshes.bytes;
        let mut all: Vec<((u32, u16), ModelMesh)> = self.numbers.iter().copied().zip(self.meshes.meshes.iter().cloned()).collect();
        for number in numbers {
            self.made.insert(*number);
            for piece in planned.get(number).into_iter().flatten() {
                let Some((mesh, parts)) = piece.under(&self.meshes.order, library) else { continue };
                upload(&mesh);
                bounds = bounds.union(mesh.bounds);
                bytes += piece.bytes;
                all.push(((*number, piece.piece), ModelMesh { mesh: sink.mesh(mesh), parts }));
            }
        }
        all.sort_by_key(|(number, _)| *number);
        let (numbers, meshes) = all.into_iter().unzip();
        self.numbers = numbers;
        self.meshes = Arc::new(ModelMeshes {
            model: self.meshes.model.clone(),
            order: self.meshes.order.clone(),
            meshes,
            bounds: if bounds.is_empty() { Aabb::default() } else { bounds },
            bytes,
        });
    }
}

/// Packed vertices of one mesh of a model.
#[derive(Clone)]
struct MeshGeometry {
    geometry: Arc<RenderGeometry>,
    /// The mesh's index in `geometry`.
    mesh: usize,
    /// For the placed instances: by the part's number, the instance it is.
    instances: Arc<[u8]>,
}

/// One piece of a mesh, ready but for its material numbers and what an order of
/// regions adds.
struct PlannedMesh {
    geometry: Arc<RenderGeometry>,
    mesh: usize,
    piece: u16,
    parts: Vec<PlannedPart>,
    ao: Option<ModelAoPiece>,
    scenery_light: Option<VertexRange>,
    /// An animation can move it as a face.
    face_moves: bool,
    bounds: Aabb,
    bytes: u64,
}

struct PlannedPart {
    surface: ModelSurfaceKey,
    kind: PartKind,
    index_start: u32,
    index_count: u32,
    /// Object space, default pose.
    sort: Option<[f32; 3]>,
    ce_link: Option<CePartLink>,
    part: ModelPart,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ModelSurfaceKey {
    surface: SurfaceKey,
    scope: Option<ModelSurfaceScope>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ModelSurfaceScope {
    model: TagKey,
    lightmap: TagKey,
    mesh: u32,
    piece: u16,
}

impl PlannedMesh {
    /// The mesh under an order of regions. `None`: none of its parts has a
    /// material.
    fn under(&self, order: &RegionOrder, library: &SurfaceLibrary<ModelSurfaceKey>) -> Option<(MeshDesc, Vec<ModelPart>)> {
        let piece = self.geometry.mesh(self.mesh)?.pieces.get(usize::from(self.piece))?;
        let mut drawn = Vec::with_capacity(self.parts.len());
        let mut parts = Vec::with_capacity(self.parts.len());
        for planned in &self.parts {
            let region = usize::from(planned.part.region);
            let sort = planned.sort.map(|position| SortPoint {
                position,
                farther: order.farther.get(region).copied().unwrap_or(0.0),
                plane: None,
            });
            let sort_region = if sort.is_some() { order.place.get(region).copied().unwrap_or(0) } else { 0 };
            for &material in library.known(&planned.surface).into_iter().flat_map(|materials| materials.iter()) {
                drawn.push(MeshPart {
                    kind: planned.kind,
                    sort,
                    ce_link: planned.ce_link,
                    sort_region,
                    ..MeshPart::new(planned.index_start, planned.index_count, material)
                });
                parts.push(planned.part);
            }
        }
        if drawn.is_empty() {
            return None;
        }
        let mut mesh = MeshDesc::of_piece(piece, self.bounds, drawn);
        if self.face_moves {
            mesh.facial = piece.source_vertices.as_ref().map(|source| super::render_mesh::FacialGeometry {
                mesh_index: self.mesh,
                source: source.clone(),
            });
        }
        if let Some(uv) = self.ao.as_ref().and_then(|ao| ao.uv.clone()) {
            mesh.streams.push(StreamDesc::of(VertexStream::LightmapUv, Some(uv)));
        }
        if let Some(light) = &self.scenery_light {
            // PRT and baked vertex lighting name the same vertex inputs.
            mesh.streams.retain(|stream| !matches!(stream.kind, Some(VertexStream::Halo2Light | VertexStream::Halo2Prt)));
            mesh.streams.insert(0, StreamDesc::of(VertexStream::Halo2Light, Some(light.clone())));
        }
        Some((mesh, parts))
    }
}

/// What a worker makes of a job: everything but numbers.
struct Prepared {
    list: Arc<MeshList>,
    geometry: BTreeMap<u32, MeshGeometry>,
    planned: BTreeMap<u32, Vec<PlannedMesh>>,
    shaders: BTreeSet<TagKey>,
    /// For each order of the job, the meshes it wants.
    wanted: Vec<BTreeSet<u32>>,
}

impl Prepared {
    /// `held`: what the builder has of the model.
    fn of<R: ModelRules>(
        rules: &R,
        cx: &MaterialBuild<'_>,
        job: &Job<'_>,
        held: Option<&BuiltModel>,
    ) -> Result<Self, TagLoadError> {
        if cx.tags.is_cancelled() {
            return Err(TagLoadError::Cancelled);
        }
        let list = match held {
            Some(held) => Arc::clone(&held.list),
            None => Arc::new(MeshList::read(cx.tags, job)?),
        };
        let wanted: Vec<BTreeSet<u32>> = job.orders.iter().map(|(_, parts)| list.wanted(parts)).collect();
        let has = |number: &u32| held.is_some_and(|held| held.planned.contains_key(number));
        let missing: BTreeSet<u32> = wanted.iter().flatten().copied().filter(|number| !has(number)).collect();

        let held_geometry = |number: &u32| held.and_then(|held| held.geometry.get(number));
        let unread: BTreeSet<u32> = missing.iter().copied().filter(|number| held_geometry(number).is_none()).collect();
        let mut asked = job.orders.iter().flat_map(|(_, parts)| parts);
        let everything = held.is_none() && asked.any(|parts| matches!(parts, WantedParts::All));
        let geometry = read_geometry(rules.spec(), cx, &job.key.tag, &list, &unread, everything)?;

        let lightmap = if missing.is_empty() { None } else { list.source.lightmap(cx.tags)? };
        let mut planner = Planner { rules, cx, model: job.model, list: &list, scenery: job.scenery, faces: job.key.faces.as_ref(), shaders: BTreeMap::new() };
        let planned: BTreeMap<u32, Vec<PlannedMesh>> = missing
            .into_iter()
            .map(|number| {
                let of_mesh = geometry.get(&number).or_else(|| held_geometry(&number));
                let Some(of_mesh) = of_mesh else { return Ok((number, Vec::new())) };
                Ok((number, planner.mesh(number, of_mesh, &job.key.tag, lightmap.as_ref())?))
            })
            .collect::<Result<_, TagLoadError>>()?;
        // A rule set may name a shader of its own beside the part's.
        let parts = planned.values().flatten().flat_map(|mesh| &mesh.parts);
        let asked = parts.filter_map(|part| part.surface.surface.shader.clone());
        let shaders = planner.shaders.into_values().filter_map(|shader| shader.key).chain(asked).collect();
        Ok(Self { list, geometry, planned, shaders, wanted })
    }

    /// The materials it needs, in the order of its meshes and their parts.
    fn surfaces(&self) -> impl Iterator<Item = (&ModelSurfaceKey, Option<&ModelAoPiece>)> {
        self.planned.values().flatten().flat_map(|mesh| mesh.parts.iter().map(move |part| (&part.surface, mesh.ao.as_ref())))
    }
}

/// Which permutation and level draws which mesh, and what else a build asks the
/// render model tag for.
#[derive(Default)]
struct MeshList {
    source: Arc<ModelSource>,
    /// By mesh, then region, permutation and level.
    uses: Vec<MeshUse>,
}

/// A mesh of the tag, drawn by a permutation at some of its levels of detail.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MeshUse {
    mesh: u16,
    region: u8,
    permutation: u16,
    levels: u8,
}

impl MeshList {
    /// A model whose tag cannot be read is noted and has no meshes.
    fn read(tags: &Tags, job: &Job<'_>) -> Result<Self, TagLoadError> {
        let source = usable(tags, tags.runtime::<ModelSource>(&job.key.tag, &()))?;
        Ok(source.map_or_else(Self::default, |source| Self::new(&job.model.regions, source)))
    }

    fn new(regions: &[ModelRegion], source: Arc<ModelSource>) -> Self {
        let mut uses = Vec::new();
        for (region, of_region) in (0..=u8::MAX).zip(regions) {
            for (permutation, of_permutation) in (0..=u16::MAX).zip(&of_region.permutations) {
                let levels = level_meshes(&of_permutation.sections);
                // Only games without levels of detail draw a run of meshes.
                let count = if of_permutation.sections.len() > 1 { 1 } else { source.mesh_count(region, permutation) };
                for (levels, first) in levels {
                    let run = first..first.saturating_add(count);
                    uses.extend(run.map(|mesh| MeshUse { mesh, region, permutation, levels }));
                }
            }
        }
        uses.sort_by_key(|used| (used.mesh, used.region, used.permutation, used.levels.trailing_zeros()));
        Self { source, uses }
    }

    /// The numbers of the meshes that `parts` name.
    fn wanted(&self, parts: &[&WantedParts]) -> BTreeSet<u32> {
        let wants = |used: &MeshUse, wanted: &WantedParts| match wanted {
            WantedParts::All => true,
            WantedParts::Of(choices) => choices
                .iter()
                .any(|choice| used.levels & choice.levels != 0 && shows(&choice.permutations, used.region, used.permutation)),
        };
        let used = self.uses.iter().filter(|used| parts.iter().any(|wanted| wants(used, wanted)));
        let mut numbers: BTreeSet<u32> = used.map(|used| u32::from(used.mesh)).collect();

        let mut allowed = self.source.instance_masks();
        let places_instances = allowed.any(|(region, permutation, mask)| {
            parts.iter().any(|wanted| match wanted {
                WantedParts::All => true,
                WantedParts::Of(choices) => choices
                    .iter()
                    .any(|choice| mask & choice.instances != 0 && shows(&choice.permutations, region, permutation)),
            })
        });
        if places_instances {
            numbers.insert(PLACED_INSTANCES);
        }
        numbers
    }
}

/// The mesh of each level of detail as bits of [`ModelPart::levels`], each mesh
/// once. `sections` is a permutation's as stored: the coarsest level first in
/// Halo CE and Halo 2, one mesh for all levels in later games.
///
/// A level without a mesh takes the next finer one the permutation has, else the
/// next coarser, so that nothing vanishes.
fn level_meshes(sections: &[i16]) -> Vec<(u8, u16)> {
    let stored = |section: &i16| u16::try_from(*section).ok();
    let sections = &sections[..sections.len().min(8)];
    let mut meshes: Vec<(u8, u16)> = Vec::new();
    for level in 0..sections.len() {
        let slot = sections.len() - 1 - level;
        let (coarser, own_and_finer) = sections.split_at(slot);
        let Some(mesh) = own_and_finer.iter().find_map(stored).or_else(|| coarser.iter().rev().find_map(stored)) else {
            continue;
        };
        // The coarsest stands for every level beyond it too.
        let bits = if slot == 0 { u8::MAX << level } else { 1 << level };
        match meshes.iter_mut().find(|(_, known)| *known == mesh) {
            Some((levels, _)) => *levels |= bits,
            None => meshes.push((bits, mesh)),
        }
    }
    meshes
}

/// What a build asks a render model for that is neither in [`ObjectModel`] nor
/// in [`RenderGeometry`]: its materials, and the instances it places.
#[derive(Debug, Default, PartialEq)]
struct ModelSource {
    materials: Vec<SourceMaterial>,
    /// By region and permutation.
    permutations: Vec<Vec<SourcePermutation>>,
    /// At most [`MOST_INSTANCES`].
    placements: Vec<InstancePlace>,
    /// The mesh whose subparts the placements draw, one each.
    instance_mesh: Option<u16>,
    lightmap: Option<ModelLightmapSource>,
}

#[derive(Debug, PartialEq)]
struct ModelLightmapSource {
    key: TagKey,
    checksum: u32,
    excluded: Vec<Vec<bool>>,
    vertex_counts: Vec<usize>,
}

#[derive(Debug, PartialEq)]
struct SourceMaterial {
    shader: Option<TagReference>,
    /// Halo CE: the shader permutation.
    permutation: i16,
}

#[derive(Debug, PartialEq)]
struct SourcePermutation {
    /// How many meshes in a row it draws.
    meshes: u16,
    /// The instances it allows.
    instances: u128,
}

/// Where an instance stands in the model, in the default pose.
#[derive(Debug, PartialEq)]
struct InstancePlace {
    /// `None`: it draws nothing.
    node: Option<u8>,
    /// Forward, left, up.
    axes: [[f32; 3]; 3],
    scale: f32,
    position: [f32; 3],
}

impl RuntimeTag for ModelSource {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let model = RenderModel::from_tag(&tag).map_err(|error| {
            let group = cx.group_name(cx.key().group);
            let file = format!("{}.{}", cx.key().name, group.as_deref().unwrap_or("render_model"));
            TagLoadError::NotUsable { file, why: error.to_string().into() }
        })?;
        let game = cx.game();
        let root = tag.root();
        let lightmap = if matches!(game, Some(GameId::Halo4 | GameId::Halo2Amp))
            && let Some(reference) = root.reference("lightmap bsp data reference")
            && let Some(checksum) = root.read_int_any("runtime import info checksum")
            && let Some(key) = usable(cx, Tags::key(cx, reference))?
        {
            let excluded = root.elements("render geometry/meshes").iter().map(|mesh| {
                mesh.elements("parts").iter().map(|part| {
                    // "Do not include in static lightmap" (H4 0x140C7CF10,
                    // H2A 0x140C7B580).
                    part.field("part flags").and_then(|flags| flags.flag_bits()).is_none_or(|flags| flags & 0x800 != 0)
                }).collect()
            }).collect();
            let vertex_counts = root.elements("render geometry/per mesh temporary").iter().map(|mesh| {
                mesh.field("raw vertices").and_then(|field| field.as_block()).map_or(0, |block| block.len())
            }).collect();
            Some(ModelLightmapSource {
                key,
                checksum: checksum as u32,
                excluded,
                vertex_counts,
            })
        } else {
            None
        };
        // Halo CE: `shaders` runs parallel to the model's materials.
        let shaders = if game == Some(GameId::HaloCe) { tag.root().elements("shaders") } else { Vec::new() };
        let materials = model.materials.iter().enumerate().map(|(index, material)| SourceMaterial {
            shader: (!material.render_method.trim().is_empty())
                .then(|| TagReference { group: Some(material.render_method_group), path: material.render_method.clone() }),
            permutation: shaders.get(index).map_or(0, |shader| i16::try_from(shader.int("permutation")).unwrap_or(0)),
        });
        let permutations = model.regions.iter().map(|region| {
            let of_region = region.permutations.iter().map(|permutation| SourcePermutation {
                meshes: u16::try_from(permutation.mesh_count).unwrap_or(0),
                instances: permutation.instance_mask.iter().rev().fold(0u128, |mask, word| (mask << 32) | u128::from(*word)),
            });
            of_region.collect::<Vec<_>>()
        });
        let instance_mesh = model.instance_mesh_index.and_then(|mesh| u16::try_from(mesh).ok());

        // Reach reads an instance's node through the instance mesh's list of
        // nodes when the model `has node maps` (haloreach.dll 0x18029A238; the
        // tools make the way back in 0x140BA2D67): a node that is not in the
        // list has no matrix there, and the instance draws nothing.
        let mapped: Vec<i64> = match instance_mesh {
            Some(mesh) if game == Some(GameId::HaloReach) && model.flags.contains(RenderModelFlags::HasNodeMaps) => {
                let maps = tag.root().elements("render geometry/per mesh node map");
                let map = maps.get(usize::from(mesh)).map(|map| map.elements("node map"));
                map.unwrap_or_default().iter().map(|entry| entry.int("node index")).collect()
            }
            _ => Vec::new(),
        };
        let placements = model.instance_placements.iter().take(MOST_INSTANCES).map(|placement| {
            let has_matrix = mapped.is_empty() || mapped.contains(&i64::from(placement.node_index));
            InstancePlace {
                node: u8::try_from(placement.node_index).ok().filter(|_| has_matrix),
                axes: [placement.forward, placement.left, placement.up].map(|axis| [axis.i, axis.j, axis.k]),
                scale: placement.scale,
                position: [placement.position.x, placement.position.y, placement.position.z],
            }
        });
        Ok(Self {
            materials: materials.collect(),
            permutations: permutations.collect(),
            placements: placements.collect(),
            instance_mesh,
            lightmap,
        })
    }

    fn heap_bytes(&self) -> usize {
        let shaders = self.materials.iter().filter_map(|material| material.shader.as_ref());
        let paths: usize = shaders.map(|shader| shader.path.capacity()).sum();
        let permutations: usize = self.permutations.iter().map(|region| size_of_val(&**region)).sum();
        let lightmap = self.lightmap.as_ref().map_or(0, |lightmap| {
            let flags: usize = lightmap.excluded.iter().map(|parts| size_of_val(&**parts)).sum();
            size_of_val(&*lightmap.excluded) + flags + size_of_val(&*lightmap.vertex_counts)
        });
        size_of_val(&*self.materials) + paths + size_of_val(&*self.permutations) + permutations + size_of_val(&*self.placements) + lightmap
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl ModelSource {
    fn lightmap(&self, tags: &Tags) -> Result<Option<(TagKey, Arc<LightmapBsp>)>, TagLoadError> {
        let Some(source) = &self.lightmap else { return Ok(None) };
        let map = usable(tags, tags.runtime::<LightmapBsp>(&source.key, &()))?;
        let map = map.filter(|map| map.import_checksum == source.checksum && matches!(&map.kind, LightmapKind::Halo4Vmf { .. }));
        Ok(map.map(|map| (source.key.clone(), map)))
    }

    fn permutation(&self, region: u8, permutation: u16) -> Option<&SourcePermutation> {
        self.permutations.get(usize::from(region))?.get(usize::from(permutation))
    }

    fn mesh_count(&self, region: u8, permutation: u16) -> u16 {
        self.permutation(region, permutation).map_or(1, |permutation| permutation.meshes)
    }

    /// Region, permutation and mask of every permutation that allows an
    /// instance.
    fn instance_masks(&self) -> impl Iterator<Item = (u8, u16, u128)> {
        let regions = (0..=u8::MAX).zip(&self.permutations);
        let all = regions.flat_map(|(region, permutations)| {
            (0..=u16::MAX).zip(permutations).map(move |(permutation, of)| (region, permutation, of.instances))
        });
        all.filter(|(_, _, mask)| *mask != 0)
    }
}

/// Packs the meshes `unread` of a model. A number that is not in the answer has
/// no triangles, or its geometry could not be read, which is noted.
/// `everything`: all of the model is wanted and none of it is here.
fn read_geometry(
    spec: &ModelSpec,
    cx: &MaterialBuild<'_>,
    key: &TagKey,
    list: &MeshList,
    unread: &BTreeSet<u32>,
    everything: bool,
) -> Result<BTreeMap<u32, MeshGeometry>, TagLoadError> {
    let instance_mesh = list.source.instance_mesh.filter(|_| unread.contains(&PLACED_INSTANCES));
    let of_tag: BTreeSet<u16> = unread.iter().filter_map(|number| u16::try_from(*number).ok()).collect();
    let asked: BTreeSet<u16> = of_tag.iter().copied().chain(instance_mesh).collect();
    if asked.is_empty() {
        return Ok(BTreeMap::new());
    }
    let meshes = if everything { GeometryMeshes::All } else { GeometryMeshes::Of(asked.into_iter().collect()) };
    let params = GeometryParams { meshes, ..GeometryParams::model(spec.node_slots, spec.unweighted_slot) };
    let Some(geometry) = usable(cx.tags, cx.tags.runtime::<RenderGeometry>(key, &params))? else {
        return Ok(BTreeMap::new());
    };

    let mut read = BTreeMap::new();
    for mesh in of_tag {
        if geometry.mesh(usize::from(mesh)).is_some_and(|mesh| !mesh.pieces.is_empty()) {
            let of_mesh = MeshGeometry { geometry: Arc::clone(&geometry), mesh: usize::from(mesh), instances: Arc::default() };
            read.insert(u32::from(mesh), of_mesh);
        }
    }
    if let Some(mesh) = instance_mesh.and_then(|mesh| geometry.mesh(usize::from(mesh)))
        && let Some(placed) = PlacedInstances::of(&list.source, mesh)
    {
        let instances = placed.instances.iter().map(|instance| instance.number).collect();
        let packed = build_render_geometry(&placed, &GeometryParams::model(spec.node_slots, spec.unweighted_slot), 1, &|note| {
            cx.tags.note(note);
        });
        if let Some(packed) = usable(cx.tags, packed)? {
            read.insert(PLACED_INSTANCES, MeshGeometry { geometry: Arc::new(packed), mesh: 0, instances });
        }
    }
    Ok(read)
}

/// The instances a model places, as one mesh: `render_object_context_instances`
/// draws for each placement one subpart of the instance mesh, carried into the
/// model by the placement and moved by its node from then on. A mirrored one
/// winds backward.
struct PlacedInstances {
    layout: LevelVertexLayout,
    /// The node all of them follow, when they follow one.
    rigid_node: Option<i16>,
    instances: Vec<PlacedInstance>,
}

struct PlacedInstance {
    /// Its bit in the masks.
    number: u8,
    part: RenderMeshPart,
    vertices: Vec<VertexIn>,
    indices: Vec<u32>,
}

impl PlacedInstances {
    /// `None`: nothing is placed.
    fn of(source: &ModelSource, mesh: &GeometryMesh) -> Option<Self> {
        let layout = mesh.pieces.first()?.layout;
        let subparts = mesh.pieces.iter().flat_map(|piece| piece.subparts.iter().map(move |subpart| (piece, subpart)));
        let mut instances = Vec::new();
        let mut nodes = BTreeSet::new();
        for (number, (place, (piece, subpart))) in (0..=u8::MAX).zip(source.placements.iter().zip(subparts)) {
            let (Some(node), Some(part)) = (place.node, piece.parts.get(subpart.part_index as usize)) else { continue };
            let (vertices, indices) = place.carry(piece, subpart.index_start, subpart.index_count, node);
            if !indices.is_empty() {
                nodes.insert(node);
                instances.push(PlacedInstance { number, part: *part, vertices, indices });
            }
        }
        let rigid_node = if nodes.len() == 1 { nodes.first().copied().map(i16::from) } else { None };
        (!instances.is_empty()).then_some(Self { layout, rigid_node, instances })
    }
}

impl InstancePlace {
    /// The triangles of an index range of `piece` in the model, each vertex
    /// they name once.
    fn carry(&self, piece: &GeometryPiece, index_start: u32, index_count: u32, node: u8) -> (Vec<VertexIn>, Vec<u32>) {
        let view = piece.view();
        let direction = |vector: [f32; 3]| basis_apply(&self.axes, vector).map(|value| value * self.scale.signum());
        let mut numbers = HashMap::new();
        let mut vertices = Vec::new();
        let mut indices = Vec::with_capacity(index_count as usize);
        for triangle in index_start / 3..index_start.saturating_add(index_count) / 3 {
            let Some(mut corners) = piece.indices.triangle(triangle) else { break };
            if corners.iter().any(|vertex| *vertex >= view.vertex_count()) {
                continue;
            }
            if self.scale < 0.0 {
                corners.swap(1, 2);
            }
            for vertex in corners {
                let number = *numbers.entry(vertex).or_insert_with(|| {
                    let turned = basis_apply(&self.axes, view.position(vertex));
                    vertices.push(VertexIn {
                        position: std::array::from_fn(|axis| turned[axis] * self.scale + self.position[axis]),
                        normal: direction(view.normal(vertex)),
                        texcoord: view.texcoord(vertex),
                        tangent: direction(view.tangent(vertex)),
                        binormal: direction(view.binormal(vertex)),
                        alpha: 1.0,
                        nodes: [node, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                        ..VertexIn::default()
                    });
                    vertices.len() as u32 - 1
                });
                indices.push(number);
            }
        }
        (vertices, indices)
    }
}

impl MeshReader for PlacedInstances {
    fn mesh_count(&self) -> usize {
        1
    }

    fn plan(&self, _mesh: usize) -> Option<MeshPlan> {
        let mut index_start = 0;
        let parts = self.instances.iter().map(|instance| {
            let index_count = instance.indices.len() as u32;
            let part = RenderMeshPart { index_start, index_count, sort_position: None, ..instance.part };
            index_start += index_count;
            part
        });
        let parts = parts.collect();
        Some(MeshPlan {
            vertex_type: if self.rigid_node.is_some() { MeshVertexType::Rigid } else { MeshVertexType::Skinned },
            layout: self.layout,
            // The instance mesh's texcoords are already what the game packs.
            texcoord: TexcoordRounding::None,
            // Instances have no transfer data of their own.
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: self.rigid_node,
            vertices: self.instances.iter().map(|instance| instance.vertices.len() as u32).sum(),
            streams: Vec::new(),
            parts,
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, _mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let mut first = 0;
        let mut indices = Vec::new();
        for instance in &self.instances {
            for (at, vertex) in (first..).zip(&instance.vertices) {
                out.vertex(at, vertex);
            }
            indices.extend(instance.indices.iter().map(|index| first + index));
            first += instance.vertices.len() as u32;
        }
        out.indices(indices);
        Ok(())
    }
}

/// Asks the rules about the parts of one model's meshes.
struct Planner<'a, 'c, R> {
    rules: &'a R,
    cx: &'a MaterialBuild<'c>,
    model: &'a ObjectModel,
    list: &'a MeshList,
    scenery: Option<SceneryBucket<'a>>,
    faces: Option<&'a FacialMeshes>,
    /// By material index.
    shaders: BTreeMap<u16, PartShader>,
}

/// What all parts with one shader share.
#[derive(Clone)]
struct PartShader {
    key: Option<TagKey>,
    /// Its parts go on the list of the transparents.
    transparent: bool,
    policy: TransparentShadowPolicy,
}

/// Who draws a mesh: a permutation, some levels of detail, and for the placed
/// instances the ones it allows.
struct MeshPlace {
    region: u8,
    permutation: u16,
    levels: u8,
    instances: Option<u128>,
}

impl<R: ModelRules> Planner<'_, '_, R> {
    fn mesh(
        &mut self,
        number: u32,
        geometry: &MeshGeometry,
        model: &TagKey,
        lightmap: Option<&(TagKey, Arc<LightmapBsp>)>,
    ) -> Result<Vec<PlannedMesh>, TagLoadError> {
        let Some(mesh) = geometry.geometry.mesh(geometry.mesh) else { return Ok(Vec::new()) };
        let lightmap = lightmap.filter(|_| !mesh.flags.no_lightmap && number != PLACED_INSTANCES);
        let ao = match (lightmap, &self.list.source.lightmap) {
            (Some((_, map)), Some(source)) => model_ao_pieces(self.cx.tags, model, number, mesh, map, source)?,
            _ => Vec::new(),
        };
        let places = self.places(number);
        let mut planned = Vec::with_capacity(mesh.pieces.len());
        for (at, piece) in (0..=u16::MAX).zip(&mesh.pieces) {
            let ao = ao.get(usize::from(at)).and_then(Option::as_ref);
            let scenery_light = self.scenery.and_then(|scenery| scenery.stream(number, piece));
            let scope = lightmap.filter(|_| ao.is_some()).map(|(key, _)| ModelSurfaceScope {
                model: model.clone(), lightmap: key.clone(), mesh: number, piece: at,
            });
            let excluded = self.list.source.lightmap.as_ref().and_then(|source| source.excluded.get(number as usize));
            let face_moves = piece.layout == LevelVertexLayout::Halo4Skinned
                && piece.source_vertices.is_some()
                && self.faces.is_some_and(|faces| faces.contains(number as usize));
            // Every permutation that draws the piece asks for the same.
            let materials: Vec<Vec<PartMaterial>> = piece.parts.iter().zip(&piece.part_numbers).map(|(part, orig)| {
                let excluded = excluded.and_then(|flags| flags.get(usize::from(*orig))).copied().unwrap_or(true);
                self.part(mesh, part, ao, excluded, scenery_light.is_some(), face_moves)
            }).collect();
            let mut parts = Vec::new();
            for place in &places {
                for ((part, part_number), materials) in piece.parts.iter().zip(&piece.part_numbers).zip(&materials) {
                    let instance = geometry.instances.get(usize::from(*part_number)).copied();
                    if place.instances.is_some_and(|mask| !instance.is_some_and(|instance| has_instance(mask, instance))) {
                        continue;
                    }
                    parts.extend(materials.iter().map(|material| PlannedPart {
                        surface: ModelSurfaceKey { surface: material.key.clone(), scope: scope.clone() },
                        kind: material.kind,
                        index_start: part.index_start,
                        index_count: part.index_count,
                        sort: if instance.is_some() { None } else { sort_position(self.cx.game, material.kind, mesh, piece, part) },
                        ce_link: ce_part_link(self.cx.game, material.kind, place, number, *part_number, part.flags),
                        part: ModelPart {
                            region: place.region,
                            permutation: place.permutation,
                            levels: place.levels,
                            instance,
                            role: material.role,
                        },
                    }));
                }
            }
            if !parts.is_empty() {
                planned.push(PlannedMesh {
                    geometry: Arc::clone(&geometry.geometry),
                    mesh: geometry.mesh,
                    piece: at,
                    parts,
                    ao: ao.cloned(),
                    bounds: piece_bounds(mesh, piece),
                    bytes: piece_bytes(piece) + ao.and_then(|ao| ao.uv.as_ref()).map_or(0, |uv| u64::from(uv.len))
                        + scenery_light.as_ref().map_or(0, |light| u64::from(light.len)),
                    scenery_light,
                    face_moves,
                });
            }
        }
        Ok(planned)
    }

    /// By region, permutation and level.
    fn places(&self, number: u32) -> Vec<MeshPlace> {
        if number == PLACED_INSTANCES {
            let masks = self.list.source.instance_masks();
            return masks
                .map(|(region, permutation, mask)| MeshPlace { region, permutation, levels: u8::MAX, instances: Some(mask) })
                .collect();
        }
        let uses = self.list.uses.iter().filter(|used| u32::from(used.mesh) == number);
        uses.map(|used| MeshPlace {
            region: used.region,
            permutation: used.permutation,
            levels: used.levels,
            instances: None,
        })
        .collect()
    }

    /// What the rules want for a part.
    fn part(
        &mut self,
        mesh: &GeometryMesh,
        part: &RenderMeshPart,
        ao: Option<&ModelAoPiece>,
        excluded: bool,
        scenery_lit: bool,
        face_moves: bool,
    ) -> Vec<PartMaterial> {
        let game = self.cx.game;
        let list = self.list;
        let listed = list.source.materials.get(usize::from(part.material_index));
        let reference = listed.and_then(|material| material.shader.as_ref());
        if part.index_count == 0 || !part_draws(game, part.part_type, reference.is_some(), listed.is_some()) {
            return Vec::new();
        }
        let shader = self.shader(part.material_index, reference);
        let request = PartRequest {
            tags: self.cx.tags,
            model: self.model,
            shader: reference,
            material_index: part.material_index,
            mesh,
            part_kind: part_kind(shader.transparent, shader.policy, part.flags),
            shader_permutation: listed.map_or(0, |material| material.permutation),
            face_moves,
        };
        let mut materials = match ao {
            Some(ao) => self.rules.lightmapped_requests(&request, ao, excluded),
            None if scenery_lit => self.rules.scenery_lit_requests(&request),
            None => self.rules.requests(&request),
        };
        for material in &mut materials {
            if material.key.shader.is_none() {
                material.key.shader.clone_from(&shader.key);
            }
            if matches!(material.role, PartRole::Drawn | PartRole::Decal)
                && let detail @ PartRole::Detail { .. } = detail_role(game, part.flags)
            {
                material.role = detail;
            }
        }
        materials
    }

    fn shader(&mut self, material: u16, reference: Option<&TagReference>) -> PartShader {
        if let Some(known) = self.shaders.get(&material) {
            return known.clone();
        }
        let tags = self.cx.tags;
        let slot = reference.and_then(|shader| Some(TagReferenceAt { group: shader.group?, name: &shader.path }));
        let surface = geometry_shader(tags, slot);
        let policy = match &surface {
            SurfaceShader::Material(material) => material.material.transparent_shadow_policy,
            SurfaceShader::Method(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => {
                TransparentShadowPolicy::None
            }
        };
        let made = PartShader {
            key: reference.and_then(|shader| tags.noted(tags.key(shader))),
            transparent: surface.sort().transparent,
            policy,
        };
        self.shaders.insert(material, made.clone());
        made
    }
}

/// Preserve the model's lightmap vertex addresses across palette splitting.
/// An unskinned read retains the tag's indices, including the order of each
/// authored part's triangles. Each split piece consumes the next run of that
/// part's indices, in order (the geometry converter never reorders triangles).
fn source_vertex_maps(mesh: &GeometryMesh, original: &GeometryPiece) -> Option<Vec<Arc<[u32]>>> {
    let mut next: Vec<_> = original.parts.iter().map(|part| part.index_start).collect();
    let mut maps = Vec::with_capacity(mesh.pieces.len());
    for piece in &mesh.pieces {
        let mut vertices = vec![u32::MAX; piece.vertex_count as usize];
        for (part, &number) in piece.parts.iter().zip(&piece.part_numbers) {
            let source_part = original.parts.get(usize::from(number))?;
            let cursor = next.get_mut(usize::from(number))?;
            let end = cursor.checked_add(part.index_count)?;
            if end > source_part.index_start.checked_add(source_part.index_count)? {
                return None;
            }
            for (local_index, source_index) in (part.index_start..part.index_start.checked_add(part.index_count)?).zip(*cursor..end) {
                let local = piece.indices.get(local_index)?;
                let source = original.indices.get(source_index)?;
                let mapped = vertices.get_mut(local as usize)?;
                if *mapped != u32::MAX && *mapped != source {
                    return None;
                }
                *mapped = source;
            }
            *cursor = end;
        }
        maps.push(vertices.into());
    }
    Some(maps)
}

fn model_ao_pieces(
    tags: &Tags,
    model: &TagKey,
    number: u32,
    mesh: &GeometryMesh,
    map: &Arc<LightmapBsp>,
    source: &ModelLightmapSource,
) -> Result<Vec<Option<ModelAoPiece>>, TagLoadError> {
    let index = number as usize;
    if !source.excluded.get(index).is_some_and(|parts| parts.iter().any(|&excluded| !excluded)) {
        return Ok(Vec::new());
    }
    let Some(record) = map.instances.get(index) else { return Ok(Vec::new()) };
    let Some((entry, offset)) = model_ao_mode(record) else { return Ok(Vec::new()) };

    let count = source.vertex_counts.get(index).copied().unwrap_or(0);
    let identity = matches!(&*mesh.pieces, [piece] if piece.vertex_count as usize == count);
    let maps = if identity {
        Vec::new()
    } else {
        let Ok(mesh_number) = u16::try_from(number) else { return Ok(Vec::new()) };
        let params = GeometryParams { meshes: GeometryMeshes::Of(Arc::from([mesh_number])), ..GeometryParams::level() };
        let raw = usable(tags, tags.runtime::<RenderGeometry>(model, &params))?;
        let Some(original) = raw.as_ref().and_then(|raw| raw.mesh(index)).and_then(|mesh| mesh.pieces.first()) else {
            return Ok(Vec::new());
        };
        let Some(maps) = source_vertex_maps(mesh, original) else { return Ok(Vec::new()) };
        maps
    };
    let original_uv = if entry == Halo4Entry::StaticPerPixelAo {
        // The object submit binds the render model mesh's vertex buffer, not
        // the scenario-instance UV block (MCC H4 0x140C4FEA0).
        let Some(tag) = usable(tags, tags.tag(model))? else { return Ok(Vec::new()) };
        let raw = tag.root().elements("render geometry/per mesh temporary");
        let Some(raw) = raw.get(index) else { return Ok(Vec::new()) };
        let rows = raw.elements("raw vertices");
        let uv: Option<Vec<_>> = rows.iter().map(|vertex| match vertex.field("lightmap texcoord")?.value()? {
            blam_tags::TagFieldData::RealPoint2d(point) => Some(point),
            _ => None,
        }).collect();
        let Some(uv) = uv.filter(|uv| !uv.is_empty()) else { return Ok(Vec::new()) };
        Some(uv)
    } else {
        None
    };
    let pieces = mesh.pieces.iter().enumerate().map(|(piece_index, piece)| {
        let source_vertices = maps.get(piece_index).cloned();
        let uv = if let Some(uv) = &original_uv {
            let mut packed = Vec::with_capacity((piece.vertex_count as usize).saturating_mul(8));
            for local in 0..piece.vertex_count {
                let vertex = source_vertices.as_ref().map_or(local, |map| map[local as usize]);
                let [x, y] = if vertex == u32::MAX { [0.0; 2] } else {
                    let p = uv.get(vertex as usize)?;
                    [p.x, p.y]
                };
                packed.extend_from_slice(&x.to_le_bytes());
                packed.extend_from_slice(&y.to_le_bytes());
            }
            Some(packed.into())
        } else {
            None
        };
        Some(ModelAoPiece { map: Arc::clone(map), entry, offset, vertex_count: piece.vertex_count, source_vertices, uv })
    });
    Ok(pieces.collect())
}

/// An AO bit in either field qualifies the selected lighting mode. An
/// admitted vertex block takes precedence over the pixel array index
/// (MCC H4 0x140C7CF10 / 0x140C2A7F0, H2A 0x140C7B580 / 0x140C29980).
fn model_ao_mode(record: &LightmapRecord) -> Option<(Halo4Entry, u32)> {
    if record.pervertex_block != Some(1) && record.lightprobe_texture_array_index != 1 {
        return None;
    }
    if record.pervertex_block.is_some() {
        Some((Halo4Entry::StaticPerVertexAo, u32::try_from(record.pervertex_offset).ok()?))
    } else {
        Some((Halo4Entry::StaticPerPixelAo, 0))
    }
}

/// The CE queue admits either positive link byte. Only the next byte creates an edge.
fn ce_part_link(game: GameId, kind: PartKind, place: &MeshPlace, geometry: u32, part: u16, flags: MeshPartFlags) -> Option<CePartLink> {
    (game == GameId::HaloCe && kind == PartKind::Transparent && flags.ce_links.participates()).then(|| CePartLink {
        region: place.region,
        permutation: place.permutation,
        geometry,
        part,
        next: flags.ce_links.next_part(),
    })
}

/// Whether the game draws a part at all. Halo 3 (`part_is_renderable`,
/// halo3.dll 0x18069EB90) refuses what is there for the lightmapper alone and a
/// part without a shader. ODST gives an empty reference its black shader before
/// that question comes up (0x140744030), so there only a part that names no
/// material of the model goes. The other games' parts of other kinds have
/// renderers of their own, and the rule set answers for them.
fn part_draws(game: GameId, kind: GeometryPartType, has_shader: bool, listed: bool) -> bool {
    match game {
        GameId::Halo3 => !kind.is_for_lightmapper(game) && has_shader,
        GameId::Halo3Odst => !kind.is_for_lightmapper(game) && listed,
        GameId::HaloCe
        | GameId::Halo2
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => true,
    }
}

/// The list a part goes on. Halo 4 and Halo 2 Anniversary read the material's
/// `Transparent Shadow Policy` on the way to the transparents
/// (`c_object_renderer::add_transparent_mesh_part`, X360 0x83B211B0, tag_test
/// 0x1408F1B90); a part flagged `transparent should output depth for DoF` stays
/// on the sorted list whatever the policy.
fn part_kind(transparent: bool, policy: TransparentShadowPolicy, flags: MeshPartFlags) -> PartKind {
    if !transparent {
        return PartKind::Opaque;
    }
    if flags.transparent_should_output_depth_for_dof {
        return PartKind::Transparent;
    }
    match policy {
        TransparentShadowPolicy::None => PartKind::Transparent,
        TransparentShadowPolicy::RenderAsDecal => PartKind::TransparentAsDecal,
        TransparentShadowPolicy::RenderWithMaterial => PartKind::ShadowedTransparent,
    }
}

/// A part with one of the two flags is skipped in every pass once the alpha of
/// that distance is 0 (Halo 4 Sapien 0x140C7D150). With both it goes by the
/// close one, which is 0 first.
fn detail_role(game: GameId, flags: MeshPartFlags) -> PartRole {
    match game {
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            if flags.draw_cull_distance_close {
                PartRole::Detail { size: 1.0 }
            } else if flags.draw_cull_distance_medium {
                PartRole::Detail { size: 0.0 }
            } else {
                PartRole::Drawn
            }
        }
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => PartRole::Drawn,
    }
}

/// Where a part sorts among the transparents, in the default pose.
///
/// Halo CE sorts by the part's centroid. Halo 2 sorts every part of a section by
/// the origin of its node (0x82C500). Halo 3 and later take the part's stored
/// point, or the origin when it has none or its mesh sorts by region (Halo 3
/// 0x14085B620, ODST 0x1408D1D80, Reach 0x140BAE790, Halo 4 0x140C7B7B0, Halo 2
/// Anniversary 0x140C79E20).
fn sort_position(
    game: GameId,
    kind: PartKind,
    mesh: &GeometryMesh,
    piece: &GeometryPiece,
    part: &RenderMeshPart,
) -> Option<[f32; 3]> {
    let stored = part.sort_position.map(|sort| [sort.position.x, sort.position.y, sort.position.z]);
    match game {
        GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            (kind != PartKind::Opaque).then(|| stored.unwrap_or_else(|| middle(piece, part)))
        }
        GameId::Halo2 => Some([0.0; 3]),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            Some(stored.filter(|_| !mesh.flags.region_sort).unwrap_or_default())
        }
    }
}

/// The middle of a part without a stored point: that of its own corners when it
/// follows one node, else that of the whole mesh, so that skinned parts share a
/// point and keep their order among themselves.
fn middle(piece: &GeometryPiece, part: &RenderMeshPart) -> [f32; 3] {
    let view = piece.view();
    let range = part.index_start..part.index_start.saturating_add(part.index_count);
    let corners = || range.clone().map_while(move |at| piece.indices.get(at));
    let one_node = |vertex: u32| {
        let mut influences = view.influences(vertex);
        let first = influences.next().map(|(node, _)| node);
        first.filter(|_| influences.next().is_none())
    };
    let node = corners().next().and_then(one_node);
    let rigid = node.is_some() && corners().all(|vertex| one_node(vertex) == node);
    let mean = |vertices: &mut dyn Iterator<Item = u32>| {
        let mut count = 0u32;
        let sum = vertices.fold([0.0f32; 3], |sum, vertex| {
            count += 1;
            let position = view.position(vertex);
            std::array::from_fn(|axis| sum[axis] + position[axis])
        });
        sum.map(|sum| sum / count.max(1) as f32)
    };
    if rigid { mean(&mut corners()) } else { mean(&mut (0..view.vertex_count())) }
}

/// A piece's box: the mesh's own, unless the mesh was split.
fn piece_bounds(mesh: &GeometryMesh, piece: &GeometryPiece) -> Aabb {
    let bounds = if mesh.pieces.len() == 1 {
        Aabb { min: mesh.bounds[0], max: mesh.bounds[1] }
    } else {
        Aabb::from_points((0..piece.vertex_count).map(|vertex| piece.view().position(vertex)))
    };
    if bounds.is_empty() { Aabb::default() } else { bounds }
}

fn piece_bytes(piece: &GeometryPiece) -> u64 {
    let index_size = match piece.indices.format {
        IndexFormat::U16 => 2,
        IndexFormat::U32 => 4,
    };
    let streams: u64 = piece.streams.iter().map(|(_, data)| u64::from(data.len)).sum();
    u64::from(piece.vertices.len) + u64::from(piece.indices.count) * index_size + streams
}

/// Object space, default pose: what cloth, shields and picking read of a mesh
/// whose vertices are packed. Every layout of the tags' meshes begins with the
/// position.
pub fn mesh_positions(mesh: &MeshDesc) -> Arc<[[f32; 3]]> {
    let position = |vertex: &[u8]| -> [f32; 3] {
        let floats = vertex.as_chunks::<4>().0;
        std::array::from_fn(|axis| floats.get(axis).map_or(0.0, |bytes| f32::from_le_bytes(*bytes)))
    };
    let stride = (mesh.layout.stride as usize).max(size_of::<[f32; 3]>());
    mesh.vertices.bytes().chunks_exact(stride).map(position).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_surface_library::test_material;
    use blam_sim::models::models::VariantRegion;
    use blam_sim::objects::object_definitions::ModelPermutation;
    use blam_sim::render_methods::render_method_forms::MethodPlace;
    use blam_tags::StoreId;
    use blam_tags::render_model::RenderMeshSubpart;
    use std::path::Path;

    fn key(name: &str) -> TagKey {
        TagKey::kit_file(StoreId::of(Path::new("object models"), None, None), name)
    }

    fn part(region: u8, permutation: u16, levels: u8, instance: Option<u8>) -> ModelPart {
        ModelPart { region, permutation, levels, instance, role: PartRole::Drawn }
    }

    fn model(meshes: Vec<Vec<ModelPart>>) -> ModelMeshes {
        let meshes = (0..).zip(meshes).map(|(mesh, parts)| ModelMesh { mesh: MeshId(mesh), parts }).collect();
        ModelMeshes { model: key("model"), order: RegionOrder::default(), meshes, bounds: Aabb::default(), bytes: 0 }
    }

    fn some(parts: &[u16]) -> PartChoice {
        PartChoice::Some(parts.into())
    }

    #[test]
    fn a_choice_names_the_parts_of_its_permutations_and_level() {
        let model = model(vec![
            vec![part(0, 0, 0b01, None), part(0, 0, 0b10, None), part(0, 1, 0xFF, None)],
            vec![part(1, 0, 0xFF, None)],
            vec![part(1, 1, 0xFF, None)],
        ]);
        let choose = |permutations: &[Option<u16>], level| model.choose(&ModelChoice { permutations, instances: 0, level });
        assert_eq!(choose(&[Some(0), Some(0)], 0), [(0, some(&[0])), (1, PartChoice::All)]);
        assert_eq!(choose(&[Some(0), Some(1)], 1), [(0, some(&[1])), (2, PartChoice::All)]);
        assert_eq!(choose(&[Some(1), None], 0), [(0, some(&[2]))], "a region set to nothing");
        assert_eq!(choose(&[Some(1)], 0), [(0, some(&[2])), (1, PartChoice::All)], "a region nobody chose for");
        assert!(choose(&[None, None], 0).is_empty());
        let boxes = |mesh: MeshId| Aabb { min: [mesh.0 as f32; 3], max: [mesh.0 as f32 + 1.0; 3] };
        let chosen = choose(&[Some(0), Some(1)], 0);
        assert_eq!(model.chosen_bounds(&chosen, boxes), Aabb { min: [0.0; 3], max: [3.0; 3] });
        assert!(model.chosen_bounds(&[], boxes).is_empty());
    }

    /// Two regions allow instance 3; it is one object and draws once.
    #[test]
    fn an_instance_draws_while_it_is_chosen_and_only_once() {
        let model = model(vec![vec![
            part(0, 0, 0xFF, Some(3)),
            part(0, 0, 0xFF, Some(3)),
            part(0, 0, 0xFF, Some(127)),
            part(1, 0, 0xFF, Some(3)),
            part(1, 1, 0xFF, Some(3)),
        ]]);
        let choose = |permutations: &[Option<u16>], instances| model.choose(&ModelChoice { permutations, instances, level: 0 });
        assert_eq!(choose(&[Some(0), Some(0)], 1 << 3), [(0, some(&[0, 1]))]);
        assert_eq!(choose(&[None, Some(1)], 1 << 3), [(0, some(&[4]))]);
        assert_eq!(choose(&[Some(0), None], 1 << 127), [(0, some(&[2]))]);
        assert!(choose(&[Some(0), Some(0)], 0).is_empty());
    }

    #[test]
    fn a_level_without_a_mesh_takes_a_finer_one_then_a_coarser_one() {
        // Stored coarsest first; bit 0 is the finest.
        assert_eq!(level_meshes(&[4, 3, 2, 1, 0]), [(0b1, 0), (0b10, 1), (0b100, 2), (0b1000, 3), (0b1111_0000, 4)]);
        assert_eq!(level_meshes(&[-1, 7, -1, 5, -1]), [(0b0111, 5), (0b1111_1000, 7)]);
        assert_eq!(level_meshes(&[9]), [(0xFF, 9)]);
        assert!(level_meshes(&[-1, -1]).is_empty());
        assert!(level_meshes(&[]).is_empty());
    }

    #[test]
    fn regions_sort_by_the_rule_of_the_game() {
        let regions = ["hull", "glass", "Lights"].map(|name| ModelRegion { name: name.into(), permutations: Vec::new() });
        let sorted = VariantRegion { name: "glass".into(), sort: 0.002, ..VariantRegion::default() };
        let variant = ModelVariant { regions: vec![sorted], ..ModelVariant::default() };
        let listed = ["lights".to_owned(), "hull".to_owned()];
        let of = |game| RegionOrder::of_regions(game, &regions, &listed, Some(&variant));
        assert_eq!(of(GameId::HaloCe), RegionOrder::default());
        assert_eq!(*of(GameId::Halo2).farther, [0.0, 0.002, 0.0]);
        assert!(of(GameId::Halo2).place.is_empty());
        assert_eq!(*of(GameId::Halo3).farther, [0.0, 0.1, 0.2]);
        assert!(of(GameId::Halo3).place.is_empty(), "Halo 3 has no such block");
        assert_eq!(*of(GameId::Halo3Odst).place, [2, 0, 1]);
        assert!(RegionOrder::of_regions(GameId::HaloReach, &regions, &[], None).place.is_empty());
    }

    /// Meshes of one triangle each. Mesh 1 has two subparts of one part.
    struct Triangles;

    fn tag_part(index_count: u32) -> RenderMeshPart {
        RenderMeshPart {
            material_index: 0,
            index_start: 0,
            index_count,
            part_type: GeometryPartType::OpaqueShadowCasting,
            sort_position: None,
            flags: MeshPartFlags::default(),
        }
    }

    #[test]
    fn ce_queued_parts_keep_authored_numbers_for_links() {
        use blam_tags::render_model::CePartLinks;

        let place = MeshPlace { region: 1, permutation: 4, levels: 1, instances: None };
        let links = |previous, next| MeshPartFlags { ce_links: CePartLinks { previous, next }, ..MeshPartFlags::default() };
        let link = |kind, part, flags| ce_part_link(GameId::HaloCe, kind, &place, 6, part, flags);
        assert_eq!(
            link(PartKind::Transparent, 2, links(-1, 3)),
            Some(CePartLink { region: 1, permutation: 4, geometry: 6, part: 2, next: Some(3) })
        );
        assert_eq!(
            link(PartKind::Transparent, 3, links(2, -1)),
            Some(CePartLink { region: 1, permutation: 4, geometry: 6, part: 3, next: None })
        );
        assert_eq!(link(PartKind::Transparent, 1, links(-1, 0)), None);
        assert_eq!(link(PartKind::Opaque, 2, links(-1, 3)), None);
    }

    impl MeshReader for Triangles {
        fn mesh_count(&self) -> usize {
            2
        }

        fn plan(&self, mesh: usize) -> Option<MeshPlan> {
            let subpart = |at: u32| RenderMeshSubpart { part_index: 0, index_start: at * 3, index_count: 3 };
            let triangles = if mesh == 0 { 1 } else { 2 };
            Some(MeshPlan {
                vertex_type: MeshVertexType::Rigid,
                layout: LevelVertexLayout::Skinned,
                texcoord: TexcoordRounding::None,
                lighting: MeshLighting::Probe,
                flags: GeometryMeshFlags::default(),
                rigid_node: Some(0),
                vertices: 3,
                streams: Vec::new(),
                parts: vec![tag_part(triangles * 3)],
                subparts: (0..triangles).map(subpart).collect(),
                subpart_lights: Vec::new(),
                node_maps: Vec::new(),
            })
        }

        fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
            for (at, position) in (0..).zip([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) {
                let weights = [1.0, 0.0, 0.0, 0.0];
                out.vertex(at, &VertexIn { position, normal: [0.0, 0.0, 1.0], weights, ..VertexIn::default() });
            }
            out.indices([0, 1, 2].repeat(if mesh == 0 { 1 } else { 2 }));
            Ok(())
        }
    }

    fn packed(reader: &dyn MeshReader) -> Arc<RenderGeometry> {
        Arc::new(build_render_geometry(reader, &GeometryParams::model(70, false), 1, &|note| panic!("{note}")).unwrap())
    }

    #[test]
    fn model_ao_uses_the_authored_record_not_the_bsp_instance_rule() {
        let mut record = LightmapRecord { lightprobe_texture_array_index: 1, ..LightmapRecord::default() };
        assert_eq!(model_ao_mode(&record), Some((Halo4Entry::StaticPerPixelAo, 0)));
        record.pervertex_block = Some(0);
        record.pervertex_offset = 1023;
        assert_eq!(model_ao_mode(&record), Some((Halo4Entry::StaticPerVertexAo, 1023)));
        record.lightprobe_texture_array_index = -1;
        assert_eq!(model_ao_mode(&record), None);
        record.pervertex_block = Some(1);
        assert_eq!(model_ao_mode(&record), Some((Halo4Entry::StaticPerVertexAo, 1023)));
        record.pervertex_offset = -1;
        assert_eq!(model_ao_mode(&record), None);
    }

    #[test]
    fn split_ao_pieces_keep_source_indices_for_each_run_of_the_same_part() {
        let geometry = packed(&Triangles);
        let mut mesh = geometry.mesh(1).unwrap().clone();
        let mut original = mesh.pieces[0].clone();
        original.indices = blam_tags::render_geometry::IndexRange::new(&[2, 0, 1, 1, 2, 0]);
        let mut first = original.clone();
        first.parts[0].index_count = 3;
        first.indices = blam_tags::render_geometry::IndexRange::new(&[0, 1, 2]);
        let second = first.clone();
        mesh.pieces = Box::new([first, second]);
        let maps = source_vertex_maps(&mesh, &original).unwrap();
        assert_eq!(&*maps[0], &[2, 0, 1]);
        assert_eq!(&*maps[1], &[1, 2, 0]);
    }

    /// A model of two meshes with a glass part each, in region 0 and 1.
    fn built(surface: &ModelSurfaceKey) -> BuiltModel {
        let geometry = packed(&Triangles);
        let planned = (0u8..2).map(|mesh| {
            let glass = PlannedPart {
                surface: surface.clone(),
                kind: PartKind::Transparent,
                index_start: 0,
                index_count: 3,
                sort: Some([1.0, 2.0, 3.0]),
                ce_link: None,
                part: part(mesh, 0, 0xFF, None),
            };
            let planned = PlannedMesh {
                geometry: Arc::clone(&geometry),
                mesh: usize::from(mesh),
                piece: 0,
                parts: vec![glass],
                ao: None,
                scenery_light: None,
                face_moves: false,
                bounds: Aabb { min: [0.0; 3], max: [f32::from(mesh) + 1.0; 3] },
                bytes: 10,
            };
            (u32::from(mesh), vec![planned])
        });
        BuiltModel { planned: planned.collect(), ..BuiltModel::default() }
    }

    fn glass(sink: &mut SceneSink) -> (ModelSurfaceKey, SurfaceLibrary<ModelSurfaceKey>) {
        let surface = ModelSurfaceKey {
            surface: SurfaceKey { shader: Some(key("glass")), at: MethodPlace::Tag, place: 0 },
            scope: None,
        };
        let mut library = SurfaceLibrary::default();
        library.add(sink, &surface, Some(test_material::entry(1)));
        (surface, library)
    }

    #[test]
    fn objects_of_a_model_share_its_meshes_and_orders_share_its_vertices() {
        let mut sink = SceneSink::default();
        let (surface, library) = glass(&mut sink);
        let mut model = built(&surface);
        let all = BTreeSet::from([0, 1]);
        let near = RegionOrder::default();
        let far = RegionOrder { farther: Arc::new([0.0, 0.5]), place: Arc::new([0, 1]), faces: None };
        let mut place = |order| model.placed(&key("model"), order, &all, &library, &mut sink, &|_| {});
        let (first, second, other) = (place(&near), place(&near), place(&far));
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(sink.scene.meshes.len(), 4, "two for each order");
        assert_eq!(other.meshes.iter().map(|mesh| mesh.mesh).collect::<Vec<_>>(), [MeshId(2), MeshId(3)]);

        let [a, b] = [&first, &other].map(|meshes| &sink.scene.meshes[meshes.meshes[1].mesh.0 as usize].desc);
        assert_eq!(a.vertices.buffer.id(), b.vertices.buffer.id());
        assert_eq!(a.indices.buffer.id(), b.indices.buffer.id());
        assert_eq!(a.parts[0].sort, Some(SortPoint { position: [1.0, 2.0, 3.0], farther: 0.0, plane: None }));
        assert_eq!((b.parts[0].sort.map(|sort| sort.farther), b.parts[0].sort_region), (Some(0.5), 1));
        assert_eq!(*a.nodes, [0], "a rigid mesh lists its one node");
        assert_eq!((first.bounds.max, first.bytes), ([2.0; 3], 20));
    }

    /// The preview of an object shows mesh 1 first and asks for the rest later.
    #[test]
    fn a_later_call_makes_what_is_missing_and_keeps_the_ids() {
        let mut sink = SceneSink::default();
        let (surface, library) = glass(&mut sink);
        let mut model = built(&surface);
        let order = RegionOrder::default();
        let mut place = |wanted: [u32; 2]| {
            let wanted = BTreeSet::from(wanted);
            model.placed(&key("model"), &order, &wanted, &library, &mut sink, &|_| {})
        };
        let shown = place([1, 1]);
        let whole = place([0, 1]);
        assert_eq!(shown.meshes.iter().map(|mesh| mesh.mesh).collect::<Vec<_>>(), [MeshId(0)]);
        assert_eq!(whole.meshes.iter().map(|mesh| mesh.mesh).collect::<Vec<_>>(), [MeshId(1), MeshId(0)], "in the tag's order");
        assert_eq!(whole.meshes[0].parts[0].region, 0);
        assert!(Arc::ptr_eq(&whole, &place([1, 1])));

        let mut moved = (*whole).clone();
        moved.rebase(SceneBase { mesh: 10, material: 3, instance: 4 });
        assert_eq!(moved.meshes.iter().map(|mesh| mesh.mesh).collect::<Vec<_>>(), [MeshId(11), MeshId(10)]);
    }

    /// Instance 0 is mirrored, instance 1 follows no node.
    #[test]
    fn an_instance_is_carried_into_the_model_by_its_placement() {
        let place = |node, scale| InstancePlace {
            node,
            axes: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            scale,
            position: [10.0, 0.0, 0.0],
        };
        let source = ModelSource {
            placements: vec![place(Some(4), -2.0), place(None, 1.0)],
            permutations: vec![vec![SourcePermutation { meshes: 1, instances: 0b11 }]],
            instance_mesh: Some(1),
            ..ModelSource::default()
        };
        let geometry = packed(&Triangles);
        let placed = PlacedInstances::of(&source, geometry.mesh(1).unwrap()).unwrap();
        assert_eq!(placed.instances.iter().map(|instance| instance.number).collect::<Vec<_>>(), [0]);
        let packed = packed(&placed);
        let mesh = packed.mesh(0).unwrap();
        assert_eq!(mesh.rigid_node, Some(4));
        let piece = &mesh.pieces[0];
        assert_eq!(*piece.nodes, [4]);
        // The scale turns the triangle over, so its corners go the other way.
        assert_eq!(piece.view().corners(0), [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [10.0, -2.0, 0.0]]);
        assert_eq!(piece.view().normal(0), [0.0, 0.0, -1.0]);

        let list = MeshList::new(&[], Arc::new(source));
        assert_eq!(list.wanted(&[&WantedParts::All]), BTreeSet::from([PLACED_INSTANCES]));
        let first: Arc<[Option<u16>]> = Arc::new([Some(0)]);
        let choice = |instances| {
            WantedParts::Of(vec![OwnedModelChoice { permutations: Arc::clone(&first), instances, levels: 1 }])
        };
        assert_eq!(list.wanted(&[&choice(0b10)]).len(), 1);
        assert!(list.wanted(&[&choice(0b100)]).is_empty());
    }

    #[test]
    fn a_build_makes_the_meshes_that_its_choices_show() {
        let permutation = |sections: &[i16]| ModelPermutation { name: String::new(), sections: sections.to_vec() };
        let region = |permutations| ModelRegion { name: String::new(), permutations };
        let regions = [region(vec![permutation(&[5]), permutation(&[2])]), region(vec![permutation(&[-1]), permutation(&[2])])];
        let of = |meshes| SourcePermutation { meshes, instances: 0 };
        let source = ModelSource { permutations: vec![vec![of(2), of(1)], vec![of(1), of(1)]], ..ModelSource::default() };
        let list = MeshList::new(&regions, Arc::new(source));
        let use_of = |mesh, region, permutation| MeshUse { mesh, region, permutation, levels: 0xFF };
        assert_eq!(list.uses, [use_of(2, 0, 1), use_of(2, 1, 1), use_of(5, 0, 0), use_of(6, 0, 0)], "in the tag's mesh order");
        let choice = |permutations: &[Option<u16>]| OwnedModelChoice { permutations: permutations.into(), instances: 0, levels: 1 };
        let wanted = |choices: Vec<OwnedModelChoice>| list.wanted(&[&WantedParts::Of(choices)]);
        assert_eq!(wanted(vec![choice(&[Some(0), Some(0)])]), BTreeSet::from([5, 6]));
        assert_eq!(wanted(vec![choice(&[None, Some(1)]), choice(&[Some(0)])]), BTreeSet::from([2, 5, 6]));
        assert_eq!(list.wanted(&[&WantedParts::All]).len(), 3);
    }

    #[test]
    fn a_missing_shader_drops_a_part_in_halo_3_alone() {
        let kind = GeometryPartType::OpaqueShadowCasting;
        assert!(!part_draws(GameId::Halo3, kind, false, true));
        assert!(part_draws(GameId::Halo3Odst, kind, false, true), "an empty reference is black there");
        assert!(!part_draws(GameId::Halo3Odst, GeometryPartType::LightmapOnly, true, true));
        assert!(!part_draws(GameId::Halo3Odst, GeometryPartType::LightBlocker, true, true));
        assert!(part_draws(GameId::HaloReach, kind, false, true), "the rules answer");
    }
}
