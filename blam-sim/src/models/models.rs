//! A model as the load leaves it: the plain mesh of a render model with its
//! batches and materials (Ares `models/render_model_instances.h` is the
//! nearest: the instance's parts and their placements), what a `.model` says
//! of its variants, and an object opened on its own.

use std::sync::{Arc, OnceLock};

use blam_tags::game::{Game, GameId};
use blam_tags::math::real_math::Aabb;
use blam_tags::render_geometry::{GeometryPiece, IndexRange, LevelVertexLayout, RenderGeometry, VertexRange, VertexStream};
use blam_tags::{JmsFile, JmsNode, TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::animations::animation_pose_solver::read_joint_limits;
use crate::animations::clip_poses::ObjectClips;
use crate::animations::model_animations::{AnimationGraphChain, PreviewAnimationEntry};
use crate::geometry::derived_geometry::{collision_model_geometry, physics_model_geometry};
use crate::geometry::derived_geometry::collision_models::pose_collision_reports;
use crate::geometry::derived_geometry::model_overlays::owning_skeleton;
use crate::models::model_definitions_halo2::region_sort_distance;
use crate::models::render_model_markers::{RenderModelPreviewNode, RenderModelPreviewRegion};
use crate::models::render_models::{Overflow, VertexBase};
use crate::objects::object_attachments::CarriedThings;
use crate::objects::object_definitions::FarModelKind;
use crate::objects::object_placement::{LevelObjects, ObjectIndex};
use crate::render::render_error_report::{append_model_errors, has_model_errors};
use crate::tag_files::Tags;
use crate::tag_files::tag_fields::read_named_string_exact;
use crate::units::units::UnitHolds;
use crate::units::vehicle_type_human_jeep::JeepEngine;

/// A render model's instance placements: pieces the instance mesh draws one
/// subpart at a time, which a variant chooses by group rather than by region.
#[derive(Debug, Clone, Default)]
pub struct RenderModelInstances {
    /// Placement names, which instance groups match against.
    pub names: Vec<String>,
    /// Which placement each of its batches draws. Ordered maps here and
    /// below, so that every run reads the same.
    pub batches: std::collections::BTreeMap<usize, usize>,
    /// Each permutation's `instance mask`, by region and then permutation
    /// name, so a frame looks one up by borrowing the names.
    pub masks: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u128>>,
    /// Regions with no mesh of their own in any permutation.
    pub empty_regions: std::collections::BTreeSet<String>,
}

impl RenderModelInstances {
    /// `model_compute_instance_bitfield_visible`: of the placements
    /// `chosen` (the variant's instance group's), those some drawn
    /// `(region, permutation)` allows by its `instance mask`.
    pub fn visible<'a>(&self, chosen: u128, drawn: impl IntoIterator<Item = (&'a str, &'a str)>) -> u128 {
        chosen & drawn.into_iter().filter_map(|(region, permutation)| self.masks.get(region)?.get(permutation)).fold(0, |mask, permutation| mask | permutation)
    }

    /// Whether placement `index` is in `mask` (a mask holds 128; one past
    /// them is never chosen).
    pub fn has(mask: u128, index: usize) -> bool {
        u32::try_from(index).ok().and_then(|shift| mask.checked_shr(shift)).unwrap_or(0) & 1 != 0
    }
}

/// Which detail alphas cull a part (its `part flags`' `draw cull distance
/// medium` and `draw cull distance close`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DetailCull {
    pub medium: bool,
    pub close: bool,
}

impl DetailCull {
    /// A part's, from its flags; `None` when neither bit is set.
    pub fn of_part(flags: &blam_tags::render_model::MeshPartFlags) -> Option<Self> {
        let cull = DetailCull { medium: flags.draw_cull_distance_medium, close: flags.draw_cull_distance_close };
        (cull.medium || cull.close).then_some(cull)
    }
}

/// One vertex as the renderer consumes it. `#[repr(C)]` because the whole
/// buffer is uploaded as raw bytes; the renderer's attribute offsets are
/// hand-written to match this order and a test pins them.
///
/// `tangent` and `binormal` are carried rather than reconstructed: a normal map
/// needs the handedness the tag authored, and `cross(normal, tangent)` alone
/// cannot recover a mirrored UV island's sign — which is most of a Halo
/// character, since they mirror left to right to halve texture space.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderModelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 3],
    pub binormal: [f32; 3],
    /// Skeleton node influences, as floats beside the rest: the plain
    /// shader's one vertex layout is all floats, and it casts them. All
    /// zeros, weights included, on geometry that has no skeleton (collision,
    /// particles, a mesh without a tag); zero total weight draws the vertex
    /// where it is.
    pub node_indices: [f32; 4],
    pub node_weights: [f32; 4],
}

// Its layout: `repr(C)`, twenty-two `f32`s at their natural alignment, nothing
// between or after them (the size is checked below).
const _: () = assert!(std::mem::size_of::<RenderModelVertex>() == 22 * 4);

/// The shader one material draws with, as named by the render_model.
#[derive(Debug, Clone, Default)]
pub struct RenderModelMaterial {
    /// Tag-relative path, no extension — e.g.
    /// `objects\characters\masterchief\shaders\masterchief`. Empty when
    /// the tag_ref was null.
    pub shader_path: String,
    /// Group FOURCC of the shader reference (`rmsh`, `rmtr`, `shad`, ...).
    /// Decides which extension the path resolves with, and which resolver
    /// understands the tag behind it.
    pub shader_group: u32,
    /// The 1999 Halo CE tools': the material is this one of the model that
    /// `shader_path` and `shader_group` name, not a tag of its own
    /// ([`crate::render_methods::material_speartest`]).
    pub in_model: Option<u16>,
    /// Halo 2's: which shield shader it is.
    pub h2: crate::render_methods::render_method_definitions_halo2::H2MaterialLook,
    /// Which object owns it, for its function outputs and change colors: 0
    /// for the opened one, then its attached objects in order.
    pub object: u8,
    /// A collision model's material, by name (`cyborg_armor`), for a
    /// collision batch's faces; empty otherwise.
    pub surface: String,
}

#[derive(Debug, Clone, Default)]
pub struct RenderModelBatch {
    pub region_name: String,
    pub permutation_name: String,
    pub material_index: u16,
    pub index_start: u32,
    pub index_count: u32,
    /// A fixed color instead of the cycling per-material palette. Derived
    /// geometry (collision, physics) sets it so an overlay keeps one
    /// recognizable color no matter where its material lands in the list.
    pub flat_color: Option<[u8; 3]>,
    /// Which independently-toggleable model layer owns this batch. Keeping
    /// this separate from `region_name` lets collision geometry retain its
    /// real region/permutation taxonomy for variant selection.
    pub layer: RenderModelLayer,
    /// How the collision and physics pass outlines it; see [`BatchOutline`].
    pub outline: BatchOutline,
    /// Where its part sorts among the transparents, as its game says
    /// ([`crate::models::render_models::PartSort`]). `None` for geometry no
    /// render model part gave, which the sort measures itself.
    pub sort_position: Option<BatchSortPosition>,
}

/// A point a part sorts by, where its game's transparency sort takes it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BatchSortPosition {
    /// The point, in bind space.
    pub point: [f32; 3],
    /// The node whose pose carries it.
    pub node: usize,
    /// How much farther than the point the part is taken to lie: Halo 3's
    /// and later games' `region_index * 0.1`
    /// (`c_object_renderer::add_transparent_mesh_part`, Ares
    /// `render/render_objects.cpp:695`), which keeps one object's regions in
    /// a fixed order where their points meet. 0 for Halo CE, and for Halo 2,
    /// whose variant says it ([`VariantRegion::sort`]).
    pub farther: f32,
}

impl BatchSortPosition {
    /// The point where `bones` (skinning rows, three a node) pose it; as it
    /// rests with none.
    pub fn posed(&self, bones: Option<&[[f32; 4]]>) -> [f32; 3] {
        crate::render::render_view::posed_on(self.node, self.point, [0.0; 3], bones).0
    }
}

/// How a collision or physics batch is outlined, over its see-through faces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BatchOutline {
    /// Its triangles' own edges: a mesh, as collision is.
    #[default]
    Triangles,
    /// Faces alone: another batch outlines them, as a physics pill's rings.
    Hidden,
    /// Index pairs drawn as lines, never filled: the outline of `Hidden`
    /// faces.
    Lines,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RenderModelLayer {
    #[default]
    Render,
    Collision,
    Physics,
    /// A stand-in's geometry (Halo 3's and ODST's LOD render model), drawn in
    /// the render model's place while the Other menu's LOD Model is ticked.
    LodModel,
    /// An imposter's geometry (Reach, Halo 2 Anniversary), shown by its own
    /// toggle, its parts named as the render model's by position.
    Imposter,
}

#[derive(Debug, Clone)]
pub struct ModelErrorPoint {
    pub position: [f32; 3],
    pub node_indices: [i16; 4],
    pub node_weights: [f32; 4],
}

pub const MODEL_ERROR_FALLBACK_COLOR: [u8; 4] = [255, 55, 45, 255];

#[derive(Debug, Clone)]
pub struct ModelErrorPrimitive {
    /// Shared by every primitive of one report category.
    pub label: std::sync::Arc<str>,
    pub non_critical: bool,
    /// Authored debug-view color as RGBA bytes.
    pub color: [u8; 4],
    pub layer: RenderModelLayer,
    pub shape: ModelErrorShape,
}

/// A tag whose import diagnostics belong to one visual layer of a mesh-only
/// preview. The tag is opened by the report job, not held with the mesh.
#[derive(Debug, Clone)]
pub struct ModelErrorSource {
    pub tag: TagReference,
    pub layer: RenderModelLayer,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderMeshPlacement {
    /// Affine columns `[forward, left, up, origin]` relative to the opened model.
    pub transform: [f32; 12],
    /// Authored rotation, without the scale applied to positions.
    pub normal_axes: [[f32; 3]; 3],
}

/// One reusable BSP mesh. Ranges and bounds are in definition space; all of
/// its batches are drawn at each transform. Batch indices are relative to
/// `indices` and material indices refer to the owning model's `materials`.
#[derive(Debug, Clone)]
pub struct InstancedRenderMesh {
    pub layout: LevelVertexLayout,
    pub vertices: VertexRange,
    pub indices: IndexRange,
    pub streams: Box<[(VertexStream, VertexRange)]>,
    pub batches: Vec<RenderModelBatch>,
    pub bounds: Aabb,
    pub placements: Arc<[RenderMeshPlacement]>,
    /// Mesh and piece in `LoadedRenderModel::instanced_geometry`; absent for
    /// an ASS definition whose vertices were generated from the export scene.
    pub source_piece: Option<(u16, usize)>,
}

#[derive(Debug, Clone)]
pub enum ModelErrorShape {
    Point(ModelErrorPoint),
    Vector {
        point: ModelErrorPoint,
        normal: [f32; 3],
        length: f32,
    },
    Polyline(Vec<ModelErrorPoint>),
    Face(Vec<ModelErrorPoint>),
}

/// One variant of a `.model`, its parents' choices already merged in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelVariant {
    pub name: String,
    /// The regions the variant names, in the tag's order.
    pub regions: Vec<VariantRegion>,
    /// Halo 4's `muted nodes`: each, and everything under it, held at its
    /// bind pose while an animation plays.
    pub muted_nodes: Vec<String>,
}

/// What a variant says of one region.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VariantRegion {
    pub name: String,
    /// Empty: the variant names the region and leaves the choice open, as if
    /// it did not name it.
    pub choices: Vec<VariantChoice>,
    /// Halo 2's `sort order` as a distance, `(option - 5) x 0.001`; 0
    /// elsewhere. The model's `region sort` is another thing:
    /// [`ObjectDefinition::region_sort`](crate::objects::object_definitions::ObjectDefinition::region_sort).
    pub sort: f32,
}

/// One of the permutations a variant's region may take.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VariantChoice {
    /// `None`: the region draws nothing.
    pub permutation: Option<String>,
    /// Halo 2: as stored. Later games: its share of the region's sum.
    pub probability: f32,
    /// The states it may start in: permutation name and `initial
    /// probability`.
    pub states: Vec<(Option<String>, f32)>,
}

impl ModelVariant {
    /// What the variant says of the region `name`, letter case aside, as
    /// names are string ids.
    pub fn region(&self, name: &str) -> Option<&VariantRegion> {
        self.regions.iter().find(|region| region.name.eq_ignore_ascii_case(name))
    }
}

/// One roll per object, chosen when it is created and stored on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariantRoll {
    /// The likeliest entry, the earliest of equals: a definition opened
    /// alone.
    Likeliest,
    /// The game's draw from this seed: the placement's unique id mixed as
    /// `permutation_seed` does, never its index or its place, so that adding,
    /// removing or moving another object changes nothing. Halo CE has no id:
    /// the placement's index at load. The object keeps its roll through an
    /// edit; only Halo 2 rolls again at one
    /// ([`LevelObjects::roll_again`]).
    Seeded(u32),
}

impl VariantRoll {
    /// The next roll of the same object: one step of
    /// [`Random`](crate::math::random_math::Random) from the seed, so the same
    /// edits give the same looks. `Likeliest` stays.
    pub fn again(self) -> Self {
        match self {
            Self::Likeliest => Self::Likeliest,
            Self::Seeded(seed) => Self::Seeded(crate::math::random_math::lcg_step(seed)),
        }
    }
}

/// A model as one plain mesh: for export, picking, the collision and physics
/// views, Campaign Evolved and the plain look. What an object brings beside
/// it is in its
/// [`ObjectDefinition`](crate::objects::object_definitions::ObjectDefinition)
/// and [`CarriedThings`].
#[derive(Debug, Clone, Default)]
pub struct LoadedRenderModel {
    /// Halo CE's and Halo 2's levels of detail, and the one drawn.
    pub detail_levels: Option<crate::models::render_model_definitions_dx9::DetailLevels>,
    /// The game the opened tag is from: the tag's own generation for Halo CE
    /// and Halo 2, else its kit's. None for geometry no game's tag gave.
    pub game: Option<GameId>,
    /// The opened tag's engine generation, which a preview of no game is
    /// drawn by. None for geometry no tag gave.
    pub generation: Option<Game>,
    pub regions: Vec<RenderModelPreviewRegion>,
    pub vertices: Arc<[RenderModelVertex]>,
    pub indices: Arc<[u32]>,
    pub batches: Vec<RenderModelBatch>,
    /// Alongside the ordinary batches when a BSP is opened on its own.
    pub instanced_meshes: Vec<InstancedRenderMesh>,
    /// Keep the runtime form alive so other views reuse its buffers. Its
    /// pieces also provide exact source data for CPU picking and inspection.
    pub instanced_geometry: Option<Arc<RenderGeometry>>,
    /// One entry per `RenderModelBatch::material_index`, naming the
    /// shader tag that batch draws with. Kept as the raw reference rather than
    /// resolved textures: resolving reads other tags off disk, which belongs on
    /// a worker rather than in the geometry walk.
    pub materials: Vec<RenderModelMaterial>,
    pub markers: Vec<crate::models::render_model_markers::RenderModelPreviewMarker>,
    /// The render model's skeleton, for animation playback. Empty on derived
    /// previews (collision, physics, BSPs, particles), which cannot animate.
    pub nodes: Vec<crate::models::render_model_markers::RenderModelPreviewNode>,
    /// Import-tool diagnostics carried by render, collision, and physics
    /// tags. They stay separate from draw batches so the UI can paint them as
    /// an always-legible overlay and attach hover text to each primitive.
    pub errors: Vec<ModelErrorPrimitive>,
    /// Sources for the first-show report job. Composites carry the sources
    /// of all their successfully included meshes.
    pub error_sources: Vec<ModelErrorSource>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// The physics model's joint limits, which posing by hand keeps to.
    pub joint_limits: Vec<crate::animations::animation_pose_solver::JointLimit>,
    pub instances: RenderModelInstances,
    /// The batches whose part carries Reach's (and Halo 4's) `draw cull
    /// distance medium` or `close` flag, by batch index: the object
    /// renderer leaves such a part out once the object's midrange or close
    /// detail alpha's byte is 0.
    pub detail_culls: std::collections::BTreeMap<usize, DetailCull>,
    /// The batches whose part carries Halo 4's and H2AMP's `transparent
    /// should output depth for DoF` flag, by batch index: such a blended
    /// part goes to the sorted transparents whatever its material's
    /// `Transparent Shadow Policy` (`c_object_renderer::add_transparent_mesh_part`,
    /// X360 `0x83B211B0`, H2AMP tag_test `0x1408F1B90`).
    pub dof_depth_batches: std::collections::BTreeSet<usize>,
    /// A Halo 2 decorator set's or Halo CE detail object collection's
    /// placements, a vertex each beside `vertices`, for their vertex
    /// shaders; empty for anything else.
    pub decorator_stream: Vec<crate::models::render_models_dx9::DecoratorStreamVertex>,
}

impl LoadedRenderModel {
    pub fn instanced_piece(&self, mesh: &InstancedRenderMesh) -> Option<&GeometryPiece> {
        let (index, piece) = mesh.source_piece?;
        self.instanced_geometry.as_ref()?.mesh(usize::from(index))?.pieces.get(piece)
    }
}

/// An opened object, CPU side: its objects (the opened one first, then what
/// its variant and its hands hold) and what they carry. Whoever draws it makes
/// its meshes from `objects`.
#[derive(Clone)]
pub struct LoadedObject {
    pub objects: Arc<LevelObjects>,
    pub carried: Arc<CarriedThings>,
    /// The root's animation graphs; decoding is asked for later
    /// (`ObjectClips::load`).
    pub clips: ObjectClips,
    pub chain: Option<Arc<AnimationGraphChain>>,
    pub entries: Arc<[PreviewAnimationEntry]>,
    /// Units: weapons and equipment it can take, and how it holds them.
    pub holds: Option<Arc<UnitHolds>>,
    pub jeep: Option<JeepEngine>,
    /// What is drawn where no object's model says it: Campaign Evolved's
    /// Unreal mesh, a mesh without a tag, and the tags that are a mesh of
    /// their own (a particle model, an imposter, collision, physics, a BSP).
    pub mesh: Option<Arc<LoadedRenderModel>>,
    /// Standalone classic render tags draw a selected detail level as a mesh.
    /// Keep the reference for detail changes.
    pub render_mesh_source: Option<TagReference>,
    /// Collision and physics meshes: empty until [`load_helpers`] makes them.
    pub helpers: Arc<OnceLock<Arc<LoadedRenderModel>>>,
    /// Import diagnostics: empty until the separate [`load_error_reports`] job.
    pub error_reports: Arc<OnceLock<Arc<[ModelErrorPrimitive]>>>,
}

/// The collision and physics shapes of an opened object, posed as its render
/// model rests, as one mesh. Made the first time a helper is shown.
///
/// Its regions are the render model's, in their order, then the shapes' own:
/// the permutations an object draws
/// ([`LevelObject::permutations`](crate::objects::object_placement::LevelObject::permutations))
/// choose here as they do for its model.
pub fn load_helpers(loaded: &LoadedObject, tags: &Tags) -> Arc<LoadedRenderModel> {
    if let Some(helpers) = loaded.helpers.get() {
        return Arc::clone(helpers);
    }
    let built = Arc::new(helper_mesh(loaded, tags));
    // A load that was given up is not the object's mesh.
    if tags.is_cancelled() {
        return built;
    }
    Arc::clone(loaded.helpers.get_or_init(|| built))
}

/// The meshes of [`load_helpers`]. A tag that does not load or has no shapes is
/// noted, and the others are still there.
fn helper_mesh(loaded: &LoadedObject, tags: &Tags) -> LoadedRenderModel {
    let root = ObjectIndex(0);
    let definition = loaded.objects.definition_of(root);
    let model = loaded.objects.model_of(root);
    let nodes = definition.and_then(|definition| {
        let render = model.and_then(|model| tags.noted(tags.tag(&model.render_model)));
        render_bind_pose(render.as_deref(), &definition.tag, tags)
    });
    let nodes = nodes.as_deref();
    let mut layers = Vec::new();
    let mut keep = |tag: &TagReference, built: Result<LoadedRenderModel, String>| match built {
        Ok(layer) => layers.push(layer),
        Err(error) => tags.note(format!("{}: {error}", tag.path)),
    };
    if let Some(reference) = definition.and_then(|definition| definition.collision.as_ref())
        && let Some(collision) = tags.noted(tags.tag(reference))
    {
        keep(reference, collision_model_geometry(&collision, nodes));
    }
    // Halo CE's and Halo 2's `physics` (`phys`) has no shapes to draw.
    let physics = definition.and_then(|definition| definition.physics.as_ref());
    if let Some(reference) = physics.filter(|reference| reference.group == Some(u32::from_be_bytes(*b"phmo")))
        && let Some(physics) = tags.noted(tags.tag(reference))
    {
        let limits = read_joint_limits(&physics, tags.game());
        keep(reference, physics_model_geometry(&physics, nodes).map(|layer| LoadedRenderModel { joint_limits: limits, ..layer }));
    }
    let regions = match model {
        Some(model) => model.regions.iter().map(|region| RenderModelPreviewRegion {
            name: region.name.clone(),
            permutations: region.permutations.iter().map(|permutation| permutation.name.clone()).collect(),
        }).collect(),
        None => loaded.mesh.as_ref().map_or_else(Vec::new, |mesh| mesh.regions.clone()),
    };
    joined(regions, layers)
}

/// Read the opened model's import reports when the error overlay is requested.
/// The read list belongs to `tags`; run on a worker with the preview's draft
/// view. No collision or physics mesh is constructed here.
pub fn load_error_reports(loaded: &LoadedObject, tags: &Tags) -> Arc<[ModelErrorPrimitive]> {
    if let Some(reports) = loaded.error_reports.get() {
        return Arc::clone(reports);
    }
    let reports = read_error_reports(loaded, tags);
    if tags.is_cancelled() {
        return reports;
    }
    Arc::clone(loaded.error_reports.get_or_init(|| reports))
}

fn read_error_reports(loaded: &LoadedObject, tags: &Tags) -> Arc<[ModelErrorPrimitive]> {
    let root = ObjectIndex(0);
    let definition = loaded.objects.definition_of(root);
    let model = loaded.objects.model_of(root);
    let render = model.map(|model| &model.render_model);
    let render = render.and_then(|reference| tags.noted(tags.tag(reference)));
    let mut reports = LoadedRenderModel::default();
    if let Some(render) = &render {
        append_model_errors(render, &mut reports, RenderModelLayer::Render);
    }
    // Halo 3's and ODST's stand-in far away (`lod_render_model`) has import
    // reports of its own.
    let lod = definition.and_then(|definition| definition.far_model.as_ref()).filter(|far| matches!(far.kind, FarModelKind::LodRenderModel));
    if let (Some(lod), Some(model)) = (lod, model)
        && let Some(tag) = tags.noted(tags.tag(&lod.model.render_model))
    {
        let mut own = LoadedRenderModel::default();
        append_model_errors(&tag, &mut own, RenderModelLayer::LodModel);
        reports.errors.extend(stand_in_errors(own.errors, &lod.model.nodes, &model.nodes));
    }
    if let Some(definition) = definition {
        if let Some(reference) = &definition.collision
            && let Some(collision) = tags.noted(tags.tag(reference))
            && has_model_errors(&collision.root())
        {
            let nodes = render_bind_pose(render.as_deref(), &definition.tag, tags);
            append_collision_reports(&collision, &mut reports, nodes.as_deref());
        }
        if let Some(reference) = definition.physics.as_ref().filter(|reference| reference.group == Some(u32::from_be_bytes(*b"phmo")))
            && let Some(physics) = tags.noted(tags.tag(reference))
        {
            append_model_errors(&physics, &mut reports, RenderModelLayer::Physics);
        }
    }
    if let Some(mesh) = &loaded.mesh {
        reports.errors.extend(mesh.errors.iter().cloned());
        for source in &mesh.error_sources {
            let Some(tag) = tags.noted(tags.raw(&source.tag)) else { continue };
            if source.layer == RenderModelLayer::Collision && has_model_errors(&tag.root()) {
                let nodes = owning_skeleton(tags, &source.tag.path);
                append_collision_reports(&tag, &mut reports, nodes.as_deref());
            } else {
                append_model_errors(&tag, &mut reports, source.layer);
            }
        }
    }
    reports.errors.into()
}

/// A stand-in's import reports, shown with it and skinned by the model's nodes
/// of the same names as its own (`stand_in` its nodes, `model` the model's). A
/// node the model lacks is its first; -1 stays none.
fn stand_in_errors(
    mut errors: Vec<ModelErrorPrimitive>,
    stand_in: &[RenderModelPreviewNode],
    model: &[RenderModelPreviewNode],
) -> Vec<ModelErrorPrimitive> {
    let node_of: Vec<i16> = stand_in
        .iter()
        .map(|node| model.iter().position(|own| own.name.eq_ignore_ascii_case(&node.name)).and_then(|at| i16::try_from(at).ok()).unwrap_or(0))
        .collect();
    let remap = |point: &mut ModelErrorPoint| {
        for index in &mut point.node_indices {
            if let Ok(own) = usize::try_from(*index) {
                *index = node_of.get(own).copied().unwrap_or(0);
            }
        }
    };
    for error in &mut errors {
        error.layer = RenderModelLayer::LodModel;
        match &mut error.shape {
            ModelErrorShape::Point(point) | ModelErrorShape::Vector { point, .. } => remap(point),
            ModelErrorShape::Polyline(points) | ModelErrorShape::Face(points) => points.iter_mut().for_each(remap),
        }
    }
    errors
}

fn append_collision_reports(collision: &TagFile, reports: &mut LoadedRenderModel, skeleton: Option<&[JmsNode]>) {
    let first = reports.errors.len();
    append_model_errors(collision, reports, RenderModelLayer::Collision);
    if let Some(skeleton) = skeleton {
        pose_collision_reports(&mut reports.errors[first..], collision, skeleton);
    }
}

fn render_bind_pose(render: Option<&TagFile>, opened: &TagReference, tags: &Tags) -> Option<Vec<JmsNode>> {
    render.and_then(|render| blam_tags::jms::render_model_skeleton(render).ok()).or_else(|| skeleton_model_pose(opened, tags))
}

/// The rest pose of a Campaign Evolved object or `.model`, which has a
/// `skeleton model` where every other game has a render model.
fn skeleton_model_pose(opened: &TagReference, tags: &Tags) -> Option<Vec<JmsNode>> {
    let opened = tags.tag(opened).ok()?;
    let named = opened.root().holder_of("model").and_then(|object| object.reference("model")).map(|model| tags.tag(model));
    let model = match named {
        Some(model) => model.ok()?,
        None => opened,
    };
    let skeleton = tags.tag(model.root().reference("skeleton model")?).ok()?;
    JmsFile::skeleton_rest_pose(&skeleton).ok()
}

/// `layers` as one mesh over `regions`, each with its own materials. A region
/// the list has keeps its permutations: another layer's names would show as
/// choices that hide the render geometry. A layer whose vertices or materials
/// no longer fit their indices is left out.
fn joined(regions: Vec<RenderModelPreviewRegion>, layers: Vec<LoadedRenderModel>) -> LoadedRenderModel {
    let mut whole = LoadedRenderModel { regions, ..LoadedRenderModel::default() };
    let mut bounds = Aabb::EMPTY;
    let mut vertices: Vec<RenderModelVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for layer in layers {
        whole.errors.extend(layer.errors);
        whole.joint_limits.extend(layer.joint_limits);
        let base = VertexBase::of(vertices.len(), layer.vertices.len(), Overflow::RefusesAppend);
        let materials = whole.materials.len();
        // 65536 materials fit: their indices run 0..=u16::MAX.
        let (Some(base), Ok(first_index), true) =
            (base, u32::try_from(indices.len()), materials + layer.materials.len() <= usize::from(u16::MAX) + 1)
        else {
            continue;
        };
        if !layer.vertices.is_empty() {
            bounds = bounds.union(Aabb { min: layer.bounds_min, max: layer.bounds_max });
        }
        vertices.extend_from_slice(&layer.vertices);
        indices.extend(layer.indices.iter().map(|&index| base.offset(index)));
        whole.batches.extend(layer.batches.into_iter().map(|batch| RenderModelBatch {
            material_index: batch.material_index.saturating_add(materials as u16),
            index_start: batch.index_start + first_index,
            ..batch
        }));
        whole.materials.extend(layer.materials);
        for region in layer.regions {
            if !whole.regions.iter().any(|known| known.name == region.name) {
                whole.regions.push(region);
            }
        }
    }
    if !bounds.is_empty() {
        (whole.bounds_min, whole.bounds_max) = (bounds.min, bounds.max);
    }
    whole.vertices = vertices.into();
    whole.indices = indices.into();
    whole
}

/// One variant as the tag has it: each region beside its `parent variant`, an
/// index into the tag's variants (`None` for the tag's -1).
struct StoredVariant {
    name: String,
    regions: Vec<(VariantRegion, Option<usize>)>,
    muted_nodes: Vec<String>,
}

/// The choices of `region` in variant `index`, with those of its `parent
/// variant` it does not name itself, as `model_postprocess_variant_inheritance`
/// merges them. `None` when the variant does not list the region.
fn inherited_choices(stored: &[StoredVariant], index: usize, region: &str, seen: &mut Vec<usize>) -> Option<Vec<VariantChoice>> {
    let (own, parent) = stored.get(index)?.regions.iter().find(|(own, _)| own.name == region)?;
    let mut choices = own.choices.clone();
    seen.push(index);
    if let Some(parent) = *parent
        && !seen.contains(&parent)
    {
        for choice in inherited_choices(stored, parent, region, seen).unwrap_or_default() {
            if !choices.iter().any(|known| known.permutation == choice.permutation) {
                choices.push(choice);
            }
        }
    }
    Some(choices)
}

/// Divides the choices' probabilities by their sum, as the games since Halo 3
/// do when they load a `.model` (ODST 0x14063BBC0, H2A 0x1406BC390). One that
/// is negative or no number counts as 0; where all are 0 each gets the same
/// share.
fn share_probabilities(choices: &mut [VariantChoice]) {
    for choice in choices.iter_mut() {
        if !(choice.probability.is_finite() && choice.probability >= 0.0) {
            choice.probability = 0.0;
        }
    }
    let sum: f32 = choices.iter().map(|choice| choice.probability).sum();
    let equal = 1.0 / choices.len().max(1) as f32;
    for choice in choices {
        choice.probability = if sum > 0.0 { choice.probability / sum } else { equal };
    }
}

fn read_choice(permutation: &TagStruct<'_>) -> VariantChoice {
    let state = |state: &TagStruct<'_>| (read_named_string_exact(state, "permutation name"), state.real("initial probability"));
    VariantChoice {
        permutation: read_named_string_exact(permutation, "permutation name"),
        probability: permutation.real("probability"),
        states: permutation.elements("states").iter().map(state).collect(),
    }
}

fn read_variant(variant: &TagStruct<'_>, index: usize, game: Game) -> StoredVariant {
    let region = |region: &TagStruct<'_>| {
        let stored = VariantRegion {
            name: read_named_string_exact(region, "region name")?,
            choices: region.elements("permutations").iter().map(read_choice).collect(),
            // Later games have the field and sort by the model's own list.
            sort: if game == Game::Halo2 { region_sort_distance(region) } else { 0.0 },
        };
        Some((stored, region.index("parent variant")))
    };
    // Halo 4's; no earlier game has the block.
    let muted = variant.elements("muted nodes");
    let muted = muted.iter().map(|entry| entry.string_id("node name")).filter(|name| !name.is_empty());
    StoredVariant {
        name: read_named_string_exact(variant, "name").unwrap_or_else(|| unnamed_variant(index)),
        regions: variant.elements("regions").iter().filter_map(region).collect(),
        muted_nodes: muted.map(str::to_owned).collect(),
    }
}

fn unnamed_variant(index: usize) -> String {
    format!("variant {index}")
}

/// The variants of a `.model`, in the tag's order, each region with its
/// parents' choices.
pub fn read_model_variants(tag: &TagFile) -> Vec<ModelVariant> {
    let Some(variants) = tag.root().field("variants").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    let game = Game::of(tag);
    // An element that will not read keeps its place, so that every index after
    // it (a parent here, the panel's Update and Delete) stays the tag's own.
    let stored: Vec<StoredVariant> = (0..variants.len())
        .map(|index| match variants.element(index) {
            Some(variant) => read_variant(&variant, index, game),
            None => StoredVariant { name: unnamed_variant(index), regions: Vec::new(), muted_nodes: Vec::new() },
        })
        .collect();
    // Halo 2 stores the probabilities as they are and takes the first of a
    // region whose are all 0 (Sapien 0x61EF80).
    let shares = game == Game::Halo3;
    let finished = |(index, variant): (usize, &StoredVariant)| ModelVariant {
        name: variant.name.clone(),
        regions: variant
            .regions
            .iter()
            .map(|(region, _)| {
                let mut choices = inherited_choices(&stored, index, &region.name, &mut Vec::new()).unwrap_or_default();
                if shares {
                    share_probabilities(&mut choices);
                }
                VariantRegion { name: region.name.clone(), choices, sort: region.sort }
            })
            .collect(),
        muted_nodes: variant.muted_nodes.clone(),
    };
    stored.iter().enumerate().map(finished).collect()
}

/// One `instance groups` entry of a `.model`.
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceGroup {
    /// `choice` is `choose all members` (1); otherwise one member is rolled.
    choose_all: bool,
    members: Vec<InstanceGroupMember>,
    /// `total probability`: the sum of the members' valid probabilities,
    /// which [`postprocess_instance_groups`] sets as tool's
    /// `model_postprocess_instances` does.
    total_probability: f32,
}

#[derive(Debug, Clone, PartialEq)]
struct InstanceGroupMember {
    subgroup: Option<usize>,
    instances: String,
    probability: f32,
}

/// The tag's masks are left to `tool`, which matches a member's name anywhere
/// in a placement's.
fn member_mask(member: &InstanceGroupMember, placements: &[String]) -> u128 {
    if member.instances.is_empty() {
        return 0;
    }
    let matching = placements
        .iter()
        .enumerate()
        .filter(|(_, name)| name.contains(&member.instances));
    matching
        .filter(|(index, _)| *index < 128)
        .fold(0, |mask, (index, _)| mask | 1 << index)
}

/// What MCC Reach tool's `model_postprocess_instances` (`0x140B65BD0`) does to
/// the groups before the game reads them: per group in order, with a fresh
/// set, `instance_groups_fix_recursive_definitions` (`0x140B64020`) cuts every
/// subgroup link to a group already reached from that group (the set is
/// never cleared on the way back, so a group named twice keeps only its
/// first link, and a cycle ends); then a probability that is not finite or
/// is below 0 becomes 0, and `total probability` is the sum.
fn postprocess_instance_groups(groups: &mut [InstanceGroup]) {
    fn fix_recursive(groups: &mut [InstanceGroup], index: usize, reached: &mut [bool]) {
        reached[index] = true;
        for member in 0..groups[index].members.len() {
            let Some(subgroup) = groups[index].members[member].subgroup else {
                continue;
            };
            match reached.get(subgroup) {
                Some(false) => fix_recursive(groups, subgroup, reached),
                // Reached already, or past the block: NONE.
                _ => groups[index].members[member].subgroup = None,
            }
        }
    }
    for index in 0..groups.len() {
        fix_recursive(groups, index, &mut vec![false; groups.len()]);
        let group = &mut groups[index];
        group.total_probability = 0.0;
        for member in &mut group.members {
            if !(member.probability.is_finite() && member.probability >= 0.0) {
                member.probability = 0.0;
            }
            group.total_probability += member.probability;
        }
    }
}

/// The seed of the stand-in roll (`instance_group_choose`); the game's own
/// is not reproducible.
pub const INSTANCE_CHOICE_STAND_IN_SEED: u32 = 0;

/// `model_instance_group_choose_instances` (MCC haloreach.dll `sub_1801CC08C`,
/// X360 `0x8320E3A8`) for a postprocessed `group`
/// ([`postprocess_instance_groups`], which leaves no cycle): roll
/// `real_random_range(0, total probability)`, then walk the members in order,
/// subtracting each one's probability until the roll is below one, which is
/// chosen and ends the walk; `choose all members` takes every member (the
/// roll is still drawn). A chosen member adds its placements and, first, its
/// subgroup's choice.
///
/// The game rolls the *local* random seed (`get_local_random_seed_address`,
/// M `dword_182D533EC`), which `random_math_initialize` (M `sub_1800A746C`)
/// seeds from `time64 ^ rand() ^ …` (M `sub_1800A7510`) and every local draw
/// advances; so `random` here is a stand-in, seeded by the caller
/// (`ida_q5_instance_choice.md`).
fn instance_group_choose(
    groups: &[InstanceGroup],
    group: usize,
    placements: &[String],
    random: &mut crate::math::random_math::Random,
) -> u128 {
    let Some(group) = groups.get(group) else {
        return 0;
    };
    let mut roll = random.real_random_range(0.0, group.total_probability);
    let mut mask = 0;
    for member in &group.members {
        if group.choose_all || roll < member.probability {
            if let Some(subgroup) = member.subgroup {
                mask |= instance_group_choose(groups, subgroup, placements, random);
            }
            mask |= member_mask(member, placements);
            if !group.choose_all {
                return mask;
            }
        } else {
            roll -= member.probability;
        }
    }
    mask
}

/// `model_select_initial_instances` for one variant's `group`, rolled from
/// its own [`INSTANCE_CHOICE_STAND_IN_SEED`] (`[deviation: the game rolls
/// its clock-seeded local seed once per created object]`).
fn instance_group_mask(groups: &[InstanceGroup], group: usize, placements: &[String]) -> u128 {
    let mut random = crate::math::random_math::Random(INSTANCE_CHOICE_STAND_IN_SEED);
    instance_group_choose(groups, group, placements, &mut random)
}

/// What a variant's instance group chooses ([`instance_group_mask`]). With
/// none, Reach's `model_instance_group_choose_instances` (X360 0x8320E3A8,
/// MCC haloreach.dll `sub_1801CC08C`) sets every bit,
/// leaving the permutations' masks to decide
/// (`model_compute_instance_bitfield_visible`); Halo 3's
/// `model_select_initial_instances` (March 2007 X360 0x82BE8720) leaves none.
fn variant_instance_mask(
    groups: &[InstanceGroup],
    group: Option<usize>,
    placements: &[String],
    takes_all: bool,
) -> u128 {
    match group {
        Some(group) => instance_group_mask(groups, group, placements),
        None if takes_all => u128::MAX,
        None => 0,
    }
}

/// The `.model`'s `instance groups`, postprocessed as tool leaves them
/// ([`postprocess_instance_groups`]).
fn read_instance_groups(tag: &TagFile) -> Vec<InstanceGroup> {
    let root = tag.root();
    let mut groups: Vec<InstanceGroup> = root
        .elements("instance groups")
        .iter()
        .map(|group| InstanceGroup {
            choose_all: group.field("choice").is_some_and(|choice| choice.enum_is("choose all members")),
            members: group
                .elements("member list")
                .iter()
                .map(|member| InstanceGroupMember {
                    subgroup: member.index("subgroup"),
                    instances: member.string_id("instances").to_owned(),
                    probability: member.real_or("probability", 0.0),
                })
                .collect(),
            total_probability: 0.0,
        })
        .collect();
    postprocess_instance_groups(&mut groups);
    groups
}

/// What each variant chooses of `placements`, in the tag's order; a NONE
/// group takes them all where `takes_all` (`ObjectRules::none_instance_takes_all`).
pub fn read_variant_instances(
    tag: &TagFile,
    placements: &[String],
    takes_all: bool,
) -> Vec<u128> {
    let root = tag.root();
    let Some(variants) = root
        .field_path("variants")
        .and_then(|field| field.as_block())
    else {
        return Vec::new();
    };
    let groups = read_instance_groups(tag);
    (0..variants.len())
        .map(|index| {
            let group = variants.element(index).and_then(|variant| variant.index("instance group"));
            variant_instance_mask(&groups, group, placements, takes_all)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in's error points are skinned by the model's nodes of the
    /// same names, and show with the stand-in.
    #[test]
    fn a_stand_ins_error_points_bind_to_the_models_nodes_by_name() {
        let node = |name: &str| RenderModelPreviewNode { name: name.to_owned(), ..Default::default() };
        let model = [node("root"), node("hand")];
        let stand_in = [node("HAND")];
        let point = |nodes| ModelErrorPoint { position: [0.0; 3], node_indices: nodes, node_weights: [1.0, 0.0, 0.0, 0.0] };
        let error = ModelErrorPrimitive {
            label: "open edge".into(),
            non_critical: false,
            color: [255; 4],
            layer: RenderModelLayer::Render,
            shape: ModelErrorShape::Point(point([0, -1, -1, -1])),
        };
        let errors = stand_in_errors(vec![error], &stand_in, &model);
        let ModelErrorShape::Point(point) = &errors[0].shape else { panic!("a point") };
        assert_eq!(point.node_indices, [1, -1, -1, -1]);
        assert_eq!(errors[0].layer, RenderModelLayer::LodModel);
    }

    fn choice(permutation: Option<&str>, probability: f32) -> VariantChoice {
        VariantChoice { permutation: permutation.map(str::to_owned), probability, states: Vec::new() }
    }

    fn variant(region: &str, choices: Vec<VariantChoice>, parent: Option<usize>) -> StoredVariant {
        let region = VariantRegion { name: region.to_owned(), choices, sort: 0.0 };
        StoredVariant { name: String::new(), regions: vec![(region, parent)], muted_nodes: Vec::new() }
    }

    #[test]
    fn a_child_keeps_its_choices_and_gains_what_its_parent_adds() {
        let stored = [
            variant("hull", vec![choice(Some("base"), 1.0), choice(Some("rust"), 3.0)], None),
            variant("hull", vec![choice(Some("base"), 2.0)], Some(0)),
            variant("hull", Vec::new(), Some(2)),
        ];
        assert_eq!(
            inherited_choices(&stored, 1, "hull", &mut Vec::new()).unwrap(),
            vec![choice(Some("base"), 2.0), choice(Some("rust"), 3.0)],
        );
        assert!(inherited_choices(&stored, 1, "wing", &mut Vec::new()).is_none());
        assert_eq!(inherited_choices(&stored, 2, "hull", &mut Vec::new()), Some(Vec::new()), "a cycle ends");
    }

    #[test]
    fn probabilities_become_shares_of_their_sum() {
        let mut choices = [choice(Some("a"), 1.0), choice(None, 3.0), choice(Some("b"), -2.0), choice(Some("c"), f32::NAN)];
        share_probabilities(&mut choices);
        assert_eq!(choices.map(|choice| choice.probability), [0.25, 0.75, 0.0, 0.0]);
        let mut choices = [choice(Some("a"), 0.0), choice(Some("b"), 0.0)];
        share_probabilities(&mut choices);
        assert_eq!(choices.map(|choice| choice.probability), [0.5, 0.5]);
        share_probabilities(&mut []);
    }

    /// The same edits give the same looks, and a definition opened alone never
    /// rolls.
    #[test]
    fn a_roll_steps_the_game_generator() {
        let next = crate::math::random_math::lcg_step(7);
        assert_eq!(VariantRoll::Seeded(7).again(), VariantRoll::Seeded(next));
        assert_eq!(VariantRoll::Likeliest.again(), VariantRoll::Likeliest);
    }

    /// Layers keep their batches' triangles and materials when they are put
    /// together, and the render model's regions keep their permutations.
    #[test]
    fn joined_layers_keep_their_triangles_and_materials() {
        let region = |name: &str, permutation: &str| RenderModelPreviewRegion {
            name: name.to_owned(),
            permutations: vec![permutation.to_owned()],
        };
        let layer = |place: f32, surface: &str, regions: Vec<RenderModelPreviewRegion>| LoadedRenderModel {
            vertices: vec![RenderModelVertex { position: [place; 3], ..Default::default() }; 3].into(),
            indices: vec![0, 1, 2].into(),
            batches: vec![RenderModelBatch { index_count: 3, ..Default::default() }],
            materials: vec![RenderModelMaterial { surface: surface.to_owned(), ..Default::default() }],
            regions,
            bounds_min: [place; 3],
            bounds_max: [place; 3],
            ..Default::default()
        };
        let layers = vec![
            LoadedRenderModel::default(),
            layer(1.0, "armor", vec![region("hull", "__base")]),
            layer(2.0, "glass", vec![region("physics", "default")]),
        ];
        let whole = joined(vec![region("hull", "minor")], layers);
        assert_eq!(&whole.indices[..], [0, 1, 2, 3, 4, 5]);
        let batches: Vec<(u32, u16)> = whole.batches.iter().map(|batch| (batch.index_start, batch.material_index)).collect();
        assert_eq!(batches, [(0, 0), (3, 1)]);
        assert_eq!(whole.materials[1].surface, "glass");
        assert_eq!(whole.regions, [region("hull", "minor"), region("physics", "default")]);
        assert_eq!((whole.bounds_min, whole.bounds_max), ([1.0; 3], [2.0; 3]));
    }

    #[test]
    fn a_group_chooses_by_part_of_a_name_through_its_subgroups() {
        let member = |subgroup, instances: &str, probability| InstanceGroupMember {
            subgroup,
            instances: instances.to_owned(),
            probability,
        };
        let placements: Vec<_> = [
            "%shin_guard_left",
            "%shin_guard_right",
            "%hand_guard",
            "%wrist",
        ]
        .map(str::to_owned)
        .into();
        let groups = [
            InstanceGroup {
                choose_all: true,
                members: vec![member(None, "shin_guard", 0.0), member(Some(1), "", 0.0)],
                total_probability: 0.0,
            },
            InstanceGroup {
                choose_all: false,
                members: vec![
                    member(None, "wrist", 0.1),
                    member(None, "hand", 0.6),
                    member(None, "shin", 0.6),
                ],
                total_probability: 0.0,
            },
            InstanceGroup {
                choose_all: false,
                members: vec![member(None, "wrist", 0.0)],
                total_probability: 0.0,
            },
        ];
        let mut groups = groups.to_vec();
        postprocess_instance_groups(&mut groups);
        assert_eq!(instance_group_mask(&groups, 0, &placements), 0b0111);
        assert_eq!(
            instance_group_mask(&groups, 1, &placements),
            0b0100,
            "the stand-in seed rolls 0.307 of 1.3: past the wrist's 0.1, in the hand's 0.6"
        );
        assert_eq!(
            instance_group_mask(&groups, 2, &placements),
            0,
            "nothing can be rolled"
        );
        assert_eq!(instance_group_mask(&groups, 9, &placements), 0);
    }

    /// Forty groups, each naming the next three times, would be 3^40 walks
    /// if each naming were walked again; tool's postprocess keeps only each
    /// group's first link, the last group's choice still comes through, and
    /// a group naming itself ends.
    #[test]
    fn a_group_named_many_times_is_walked_once() {
        let placements: Vec<_> = ["%knife"].map(str::to_owned).into();
        let mut groups: Vec<_> = (1..40)
            .map(|next| InstanceGroup {
                choose_all: true,
                members: (0..3)
                    .map(|_| InstanceGroupMember {
                        subgroup: Some(next),
                        instances: String::new(),
                        probability: 0.0,
                    })
                    .collect(),
                total_probability: 0.0,
            })
            .collect();
        groups.push(InstanceGroup {
            choose_all: true,
            members: vec![
                InstanceGroupMember {
                    subgroup: Some(39),
                    instances: "knife".to_owned(),
                    probability: 0.0,
                },
            ],
            total_probability: 0.0,
        });
        postprocess_instance_groups(&mut groups);
        assert_eq!(instance_group_mask(&groups, 0, &placements), 0b1);
    }

    /// A Reach variant with no instance group leaves every placement to its
    /// permutations; Halo 3's takes none; one with a group takes its choice.
    #[test]
    fn a_reach_variant_without_an_instance_group_allows_every_instance() {
        let placements: Vec<_> = ["%shoulder", "%knife"].map(str::to_owned).into();
        let groups = [InstanceGroup {
            choose_all: true,
            members: vec![InstanceGroupMember {
                subgroup: None,
                instances: "knife".to_owned(),
                probability: 0.0,
            }],
            total_probability: 0.0,
        }];
        assert_eq!(
            variant_instance_mask(&groups, None, &placements, true),
            u128::MAX
        );
        assert_eq!(
            variant_instance_mask(&groups, None, &placements, false),
            0,
            "Halo 3 chooses none"
        );
        assert_eq!(
            variant_instance_mask(&groups, Some(0), &placements, true),
            0b10
        );
        assert_eq!(
            variant_instance_mask(&groups, Some(0), &placements, false),
            0b10
        );
    }

    /// The roll is `real_random_range(0, total)` (high 16 bits times the
    /// `f32` nearest 1/65535): over every high-16 value the members of a
    /// `choose one` group are chosen in proportion to their probabilities,
    /// and only the roll of exactly the total falls past them all.
    #[test]
    fn a_choose_one_group_is_chosen_in_proportion_to_its_probabilities() {
        let placements: Vec<_> = ["%a", "%b", "%c"].map(str::to_owned).into();
        let member = |instances: &str, probability| InstanceGroupMember {
            subgroup: None,
            instances: instances.to_owned(),
            probability,
        };
        let mut groups = vec![InstanceGroup {
            choose_all: false,
            members: vec![member("a", 1.0), member("b", 2.0), member("c", 1.0)],
            total_probability: 0.0,
        }];
        postprocess_instance_groups(&mut groups);
        assert_eq!(groups[0].total_probability, 4.0);
        // The state before one whose high 16 bits are `high`: the step
        // inverted with the multiplier's inverse modulo 2^32.
        let inverse = (0..5).fold(1_664_525u32, |inverse, _| {
            inverse.wrapping_mul(2u32.wrapping_sub(1_664_525u32.wrapping_mul(inverse)))
        });
        assert_eq!(inverse.wrapping_mul(1_664_525), 1);
        let mut counts = [0usize; 4];
        for high in 0..=u16::MAX {
            let state = (u32::from(high) << 16).wrapping_sub(1_013_904_223).wrapping_mul(inverse);
            let mut random = crate::math::random_math::Random(state);
            let mask = instance_group_choose(&groups, 0, &placements, &mut random);
            counts[match mask {
                0b001 => 0,
                0b010 => 1,
                0b100 => 2,
                _ => 3,
            }] += 1;
        }
        assert_eq!(counts, [16_384, 32_768, 16_383, 1]);
    }

    /// Tool's postprocess: a group reached twice from one root keeps its
    /// first link, a cycle is cut, a negative or non-finite probability is 0,
    /// and the total is the sum of what is left.
    #[test]
    fn the_postprocess_cuts_repeated_links_and_invalid_probabilities() {
        let member = |subgroup, probability| InstanceGroupMember {
            subgroup,
            instances: String::new(),
            probability,
        };
        let group = |members| InstanceGroup {
            choose_all: true,
            members,
            total_probability: 9.0,
        };
        let mut groups = vec![
            group(vec![member(Some(1), 1.0), member(Some(2), -1.0)]),
            group(vec![member(Some(2), f32::NAN)]),
            group(vec![member(Some(0), 0.5), member(Some(7), 0.25)]),
        ];
        postprocess_instance_groups(&mut groups);
        let links: Vec<Vec<Option<usize>>> = groups
            .iter()
            .map(|group| group.members.iter().map(|member| member.subgroup).collect())
            .collect();
        assert_eq!(links, [vec![Some(1), None], vec![Some(2)], vec![None, None]]);
        let totals: Vec<f32> = groups.iter().map(|group| group.total_probability).collect();
        assert_eq!(totals, [1.0, 0.0, 0.75]);
    }

    /// Kit (Halo 3 brute; Reach's kit has no `choose one` group a variant
    /// uses, and Halo 3's `model_instance_group_choose_instances`, MCC
    /// halo3.dll `sub_180247D50`, is Reach's): the `jumppack` variant's
    /// group 16 takes all of the knee armor, the jump pack and one roll of
    /// group 4's three shin guards. Over many seeds each guard is rolled; the
    /// stand-in seed's second draw, 0.279 · 0.9, is below the first's 0.3.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "read the unmodified kit model as the test reference")]
    fn kit_h3_brute_jumppack_rolls_one_shin_guard() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H3EK") else { return };
        let brute = |extension: &str| {
            TagFile::read(tags.join(format!("objects/characters/brute/brute.{extension}"))).expect("the brute reads")
        };
        let (model, render) = (brute("model"), brute("render_model"));
        let placements: Vec<String> = render
            .root()
            .elements("instance placements")
            .iter()
            .map(|placement| placement.string_id("name").to_owned())
            .collect();
        let bit = |name: &str| 1u128 << placements.iter().position(|found| found == name).expect(name);
        let always = ["%knee_armor_minor_right", "%knee_armor_minor_left", "%jumppack_brace_left", "%jumppack_brace_right", "%jumppack_rear_flaps_left", "%jumppack_rear_flaps_right"]
            .map(bit)
            .into_iter()
            .fold(0, |mask, bit| mask | bit);
        let guards = ["%shin_guard_minor_left", "%shin_guard_minor_right"].map(bit);
        // `shin_guard_minor` (the third member) names both guards.
        let both = guards[0] | guards[1];
        let variants = read_variant_instances(&model, &placements, false);
        assert_eq!(variants[2], always | guards[0], "the stand-in roll takes the first member");
        let groups = read_instance_groups(&model);
        let mut seen = [false; 3];
        for seed in 0..256 {
            let mask = instance_group_choose(&groups, 16, &placements, &mut crate::math::random_math::Random(seed));
            assert_eq!(mask & !both, always, "seed {seed}");
            let rolled = mask & both;
            let member = [guards[0], guards[1], both].iter().position(|&choice| choice == rolled).expect("one member");
            seen[member] = true;
        }
        assert_eq!(seen, [true; 3]);
    }

    /// A layer of one triangle whose batch draws with the second of its two
    /// materials.
    fn two_material_triangle() -> LoadedRenderModel {
        LoadedRenderModel {
            vertices: vec![RenderModelVertex::default(); 3].into(),
            indices: vec![0, 1, 2].into(),
            batches: vec![RenderModelBatch { index_count: 3, material_index: 1, ..Default::default() }],
            materials: vec![RenderModelMaterial::default(); 2],
            ..Default::default()
        }
    }

    fn with_materials(count: usize) -> LoadedRenderModel {
        LoadedRenderModel { materials: vec![RenderModelMaterial::default(); count], ..Default::default() }
    }

    /// A layer whose materials would take an index past 16 bits is left out,
    /// and no batch points at a clamped material.
    #[test]
    fn a_merge_whose_materials_overflow_sixteen_bits_is_refused() {
        let whole = joined(Vec::new(), vec![with_materials(usize::from(u16::MAX)), two_material_triangle()]);
        assert_eq!(whole.materials.len(), usize::from(u16::MAX), "nothing joins");
        assert!(whole.batches.is_empty() && whole.vertices.is_empty());
    }

    /// One that takes the last index a 16-bit material index holds joins,
    /// and its batch keeps its material.
    #[test]
    fn a_merge_that_just_fits_sixteen_bits_keeps_its_material() {
        let whole = joined(Vec::new(), vec![with_materials(usize::from(u16::MAX) - 1), two_material_triangle()]);
        assert_eq!(whole.batches.len(), 1);
        assert_eq!(whole.batches[0].material_index, u16::MAX);
    }

    /// A collision model the object names but that will not load is noted by
    /// name when the helpers are made, where it used to come back as no
    /// overlay at all. The kit's Warthog `.model`, alone. A job's notes are a
    /// set, and the object's load already notes every tag it misses, so the
    /// helpers are made in a job of their own.
    #[test]
    fn an_overlay_that_will_not_load_says_why() {
        use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
        use crate::tag_files::test_kits::{documents, kit};
        let Some(source) = kit(GameId::Halo3) else { return };
        let path = r"objects\vehicles\warthog\warthog";
        let Ok(model) = source.tags().raw((b"hlmt", path)) else {
            eprintln!("skipping: no {path}.model");
            return;
        };
        let model = (*model).clone();
        let kit = documents(GameId::Halo3, vec![(b"hlmt", path, model)]);
        let tags = kit.tags();
        let reference = TagReference { group: Some(u32::from_be_bytes(*b"hlmt")), path: path.to_owned() };
        let loaded = load_object(&reference, &ObjectLoadSettings::default(), &tags).unwrap_or_else(|error| panic!("{error}"));
        let helpers = kit.tags();
        load_helpers(&loaded, &helpers);
        let notes = helpers.report().notes();
        assert!(
            notes.iter().any(|note| note.contains(r"objects\vehicles\warthog\warthog.collision_model")),
            "the missing collision model is noted: {notes:?}"
        );
    }
}
