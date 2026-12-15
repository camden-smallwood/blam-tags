//! A loaded model as the renderer takes it (Ares `models/render_model_instances.h`
//! is the nearest: the instance's parts and their placements): its vertices,
//! batches and materials, instance placements, import-tool error markers and
//! resolved variants. No Ares type holds all of it; the load builds it from
//! the render model and what the object adds.

use std::collections::HashMap;

/// A render model's instance placements: pieces the instance mesh draws one
/// subpart at a time, which a variant chooses by group rather than by region.
#[derive(Debug, Clone, Default)]
pub struct RenderModelInstances {
    /// Placement names, which instance groups match against.
    pub names: Vec<String>,
    /// Which placement each of its batches draws. Ordered maps here and
    /// below only so the loader's snapshot reads the same every run.
    pub batches: std::collections::BTreeMap<usize, usize>,
    pub vertex_count: usize,
    /// Each permutation's `instance mask`, by region and then permutation
    /// name, so a frame looks one up by borrowing the names.
    pub masks: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u128>>,
    /// The placements each variant's instance group chooses.
    pub variants: Vec<u128>,
    /// Regions with no mesh of their own in any permutation.
    pub empty_regions: std::collections::BTreeSet<String>,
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
    /// Skeleton node influences, as FLOATS: GLSL 100 (the GLES fallback
    /// dialect) has no integer vertex attributes, so the indices ride as
    /// floats and the shader casts. All zeros — weights included — on
    /// geometry that has no skeleton (derived previews, particles, chimp);
    /// the shader's animated path treats zero total weight as rigid-to-bind.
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
    /// Halo CE's: an overlay, and which image of each bitmap it draws.
    pub ce: crate::render::render_method_resolve_halo1::CeMaterialLook,
    /// Halo 2's: which shield shader it is.
    pub h2: crate::render_methods::render_method_definitions_halo2::H2MaterialLook,
    /// Which object owns it, for its function outputs and change colors: 0
    /// for the opened one, then its attached objects in order.
    pub object: u8,
    /// A collision model's material, by name (`cyborg_armor`), for a
    /// collision batch's faces; empty otherwise.
    pub surface: String,
}

impl RenderModelMaterial {
    /// Whether it is drawn over the whole of its object from no batch of its
    /// own: Halo CE's `modifier shader`.
    pub fn overlays_object(&self) -> bool {
        self.ce.overlay
    }

    /// The shield layer a model's damage or hologram shader draws in, from
    /// no batch of its own: Halo 2's.
    pub fn shield_layer(&self) -> Option<crate::render::render_layers_dx9::Dx9Layer> {
        self.h2.shield
    }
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
    /// Where its part sorts among the transparents, as its game says: Halo
    /// CE's part centroid, read by the CE sort, and Halo 3's and ODST's
    /// positioning point, read by the gen3 sort. `None` where the game's own
    /// rule is not carried, and the sort measures the batch itself.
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
    /// `region_index * 0.1` (`c_object_renderer::add_transparent_mesh_part`,
    /// Ares `render/render_objects.cpp:695`), which keeps one object's
    /// regions in a fixed order where their points meet. 0 for Halo CE.
    pub farther: f32,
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

#[derive(Clone)]
/// Resolved model variant with an explicit removed-vs-inherited region boundary.
pub struct ModelVariant {
    pub name: String,
    /// Region name → the permutation this variant draws it with. A name the
    /// render model lacks draws nothing, as the game resolves it to none.
    pub regions: HashMap<String, String>,
    /// Regions the variant gives an entry naming no permutation, which is how
    /// a tag leaves one undrawn. A region in neither map is not this variant's
    /// to choose, and takes an ordinary permutation.
    pub hidden_regions: std::collections::HashSet<String>,
    /// Halo 4's `muted nodes`: each, and everything under it, held at its
    /// bind pose while an animation plays.
    pub muted_nodes: Vec<String>,
}

/// What loading a model (or any tag drawn as one) produces: its geometry,
/// materials, markers, nodes and levels of detail, and every feature its
/// object brings, read for its game. The renderer draws it; nothing in it is
/// a compiled pass.
#[derive(Debug, Clone, Default)]
pub struct LoadedRenderModel {
    /// Halo CE's and Halo 2's levels of detail, and the one drawn.
    pub detail_levels: Option<crate::models::render_model_definitions_dx9::DetailLevels>,
    /// Halo 3's and ODST's LOD render model, which the Other menu's LOD Model
    /// swaps in for the render model.
    pub lod_model: Option<crate::models::model_definitions::StandIn>,
    /// Reach's and Halo 2 Anniversary's imposter, which the Imposter toggle
    /// shows where the model is.
    pub imposter: Option<crate::models::model_definitions::StandIn>,
    /// The game the opened tag is from: the tag's own generation for Halo CE
    /// and Halo 2, else its kit's. None for geometry no game's tag gave.
    pub game: Option<blam_tags::game::GameId>,
    /// The opened tag's engine generation, which a preview of no game is
    /// drawn by. None for geometry no tag gave.
    pub generation: Option<blam_tags::game::Game>,
    pub regions: Vec<crate::models::render_model_markers::RenderModelPreviewRegion>,
    pub vertices: Vec<RenderModelVertex>,
    pub indices: Vec<u32>,
    pub batches: Vec<RenderModelBatch>,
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
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Where a held weapon pulls the unit's hands, in every game that holds
    /// weapons.
    pub weapon_ik: Vec<crate::animations::animation_ik::weapon::WeaponIk>,
    /// The physics model's joint limits, which posing by hand keeps to.
    pub joint_limits: Vec<crate::animations::animation_pose_solver::JointLimit>,
    pub particles: Vec<std::sync::Arc<crate::effects::particles::ParticleSystem>>,
    pub cloth: Vec<crate::objects::cloth::ClothAt>,
    pub instances: RenderModelInstances,
    /// Antennas, on the markers of the opened object.
    pub antennas: Vec<crate::objects::antennas::Antenna>,
    /// An opened decorator set, whose placements its batches bake.
    pub decorators: Option<std::sync::Arc<crate::decorators::decorator_tag_definitions::DecoratorSet>>,
    /// A Halo 2 decorator set's or Halo CE detail object collection's
    /// placements, a vertex each beside `vertices`, for their vertex
    /// shaders; empty for anything else.
    pub decorator_stream: Vec<crate::models::render_models_dx9::DecoratorStreamVertex>,
    /// Halo 2's own features.
    pub h2: crate::objects::object_features_halo2::H2Features,
    /// What more than one gen3 game shares.
    pub gen3: crate::objects::object_features_gen3::Gen3Features,
    /// Halo 3's and ODST's own features.
    pub h3: crate::objects::object_features::H3Features,
    /// Reach's own features.
    pub reach: crate::objects::object_features_reach::ReachFeatures,
    /// Halo 4's own features.
    pub h4: crate::objects::object_features_halo4::H4Features,
    /// Halo CE's own features. Last, as its fields were: the load gate's
    /// lines for a group read as if its fields were inline here.
    pub ce: crate::objects::object_features_halo1::CeFeatures,
}
