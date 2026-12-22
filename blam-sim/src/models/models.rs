//! A loaded model as the renderer takes it (Ares `models/render_model_instances.h`
//! is the nearest: the instance's parts and their placements): its vertices,
//! batches and materials, instance placements, import-tool error markers and
//! resolved variants. No Ares type holds all of it; the load builds it from
//! the render model and what the object adds.

use std::collections::HashMap;
use crate::tag_files::tag_fields::read_named_string_exact;
use blam_tags::{TagFile, TagStruct};
use crate::models::render_model_markers::{ModelRegionSelection, RenderModelPreviewRegion};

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
    /// a fixed order where their points meet. 0 for Halo CE, and for Halo 2
    /// until its variant is known
    /// ([`region_sort_orders`](crate::models::model_definitions_halo2::region_sort_orders)).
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

#[derive(Debug, Clone)]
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
    /// The batches whose part carries Reach's (and Halo 4's) `draw cull
    /// distance medium` or `close` flag, by batch index: the object
    /// renderer leaves such a part out once the object's midrange or close
    /// detail alpha's byte is 0
    /// ([`crate::render::render_objects_reach::reach_detail_part_draws`]).
    pub detail_culls: std::collections::BTreeMap<usize, DetailCull>,
    /// The batches whose part carries Halo 4's and H2AMP's `transparent
    /// should output depth for DoF` flag, by batch index: such a blended
    /// part goes to the sorted transparents whatever its material's
    /// `Transparent Shadow Policy` (`c_object_renderer::add_transparent_mesh_part`,
    /// X360 `0x83B211B0`, H2AMP tag_test `0x1408F1B90`).
    pub dof_depth_batches: std::collections::BTreeSet<usize>,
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

/// What loading a tag as an object produces, whatever its group: the loaded
/// model, the variants it can be drawn in and the one it starts in, and what
/// the object's own tags say of it (change colours, functions, shield), with
/// what was left out and why. No Ares type holds all of it (the nearest is
/// an object's datum beside its `render_model_instance`); the host keeps it
/// with its own state per open tag.
#[derive(Debug, Clone, Default)]
pub struct LoadedObject {
    /// The render model's path (or the tag's own, for a tag drawn as its own
    /// geometry), as shown.
    pub render_model_path: String,
    /// Shared, so a frame on another thread can keep the immutable geometry
    /// without copying dense vertex and index buffers.
    pub model: std::sync::Arc<LoadedRenderModel>,
    pub variants: Vec<ModelVariant>,
    /// The variant an object tag starts in, when it names one.
    pub default_variant: Option<String>,
    /// The object beside this model's change colours; empty otherwise.
    pub change_colors: crate::objects::object_functions::ChangeColors,
    /// Halo 2 and later: the functions of an opened object.
    pub object_functions: Option<crate::objects::object_functions::ObjectFunctions>,
    /// Halo 3 and ODST: what the object's model says of its shield, which a
    /// play of its shield effects runs.
    pub shield: Option<crate::objects::object_functions::ShieldRules>,
    /// Scenario tags only: the `structure bsps` block's references (one per
    /// element, `None` where the reference is empty). Empty for every other
    /// tag group.
    pub scenario_bsps: Vec<Option<String>>,
    /// Halo 2 and later units: what they can hold.
    pub weapons: Option<crate::units::units::UnitWeapons>,
    /// Halo 2 and later: the objects attached to this one (what a unit
    /// holds, what its variants attach).
    pub attached: Vec<crate::objects::objects::AttachedObject>,
    /// An opened Halo CE object's own: its functions, what it brings with it
    /// and what it can hold ([`load_ce_object`](crate::objects::objects_halo1::load_ce_object)).
    pub ce: crate::objects::objects_halo1::CeObjectData,
    /// What the load left out, and why: a feature whose tags would not read,
    /// a weapon that would not attach. The geometry is still there.
    pub notes: Vec<String>,
}

impl LoadedObject {
    /// `model`, loaded from `render_model_path`, in `variants`; nothing of
    /// an object's own yet.
    pub fn new(render_model_path: String, model: LoadedRenderModel, variants: Vec<ModelVariant>) -> Self {
        Self { render_model_path, model: std::sync::Arc::new(model), variants, ..Self::default() }
    }

    /// The variant shown first: the one the object is made as with no name
    /// asked for, by the game's one rule ([`choose_variant_index`] with an
    /// empty name: the object's `default model variant`, else the model's
    /// first; Ares `objects.cpp:3804`, `models.cpp:141`). A default the
    /// model lacks finds none (the Reach / Halo 4 / H2AMP retry repeats that
    /// same default); none without variants. A variant merely named
    /// `default` is not preferred: the game never looks for that name.
    pub fn default_variant_index(&self) -> Option<usize> {
        choose_variant_index(self.variants.iter().map(|v| v.name.as_str()), "", self.default_variant.as_deref().unwrap_or_default(), false)
    }
}

// Reading a model's variants and instance groups off its tags.
/// One permutation a variant's region may take. `None` names nothing, which
/// leaves the region undrawn.
#[derive(Debug, Clone, PartialEq)]
pub struct RawVariantEntry {
    pub permutation: Option<String>,
    pub probability: f32,
}

pub struct RawVariantRegion {
    pub entries: Vec<RawVariantEntry>,
    /// The `parent variant`, an index into the tag's variants; `None` for
    /// none (the tag's -1).
    pub parent: Option<usize>,
}

pub struct RawVariant {
    pub name: String,
    pub regions: Vec<(String, RawVariantRegion)>,
    pub muted_nodes: Vec<String>,
}

/// The entries of a region in variant `vi`, with those of its `parent
/// variant` it doesn't name itself, as `model_postprocess_variant_inheritance`
/// merges them. `None` when the variant doesn't list the region.
pub fn variant_region_entries(
    raw: &[RawVariant],
    vi: usize,
    region: &str,
    seen: &mut Vec<usize>,
) -> Option<Vec<RawVariantEntry>> {
    let own = raw
        .get(vi)?
        .regions
        .iter()
        .find(|(name, _)| name == region)
        .map(|(_, own)| own)?;
    let mut entries = own.entries.clone();
    seen.push(vi);
    if let Some(parent) = own.parent
        && !seen.contains(&parent)
    {
        for entry in variant_region_entries(raw, parent, region, seen).unwrap_or_default() {
            if !entries
                .iter()
                .any(|known| known.permutation == entry.permutation)
            {
                entries.push(entry);
            }
        }
    }
    Some(entries)
}

/// The game draws one of these at random by probability. A preview keeps to
/// the likeliest, the earliest of equals, so a variant always looks the same.
fn likeliest_entry(entries: &[RawVariantEntry]) -> Option<&RawVariantEntry> {
    entries
        .iter()
        .rev()
        .max_by(|a, b| a.probability.total_cmp(&b.probability))
}

/// What a permutation entry draws: a state it starts in if it has any likely
/// ones, otherwise its own permutation.
fn read_variant_entry(permutation: &TagStruct<'_>) -> RawVariantEntry {
    let state = permutation
        .field("states")
        .and_then(|field| field.as_block())
        .and_then(|states| {
            (0..states.len())
                .filter_map(|index| states.element(index))
                .map(|state| (state.read_real("initial probability").unwrap_or(0.0), state))
                .filter(|(probability, _)| *probability > 0.0)
                .rev()
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, state)| state)
        });
    RawVariantEntry {
        permutation: read_named_string_exact(
            state.as_ref().unwrap_or(permutation),
            "permutation name",
        ),
        probability: permutation.read_real("probability").unwrap_or(0.0),
    }
}

pub fn read_model_variants(
    tag: &TagFile,
) -> Vec<ModelVariant> {
    let Some(variants) = tag.root().field_path("variants").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    // Pass 1: read each variant's raw region entries (own perm + parent index).
    let mut raw: Vec<RawVariant> = Vec::with_capacity(variants.len());
    for index in 0..variants.len() {
        let name_of = || format!("variant {index}");
        // A placeholder for an element that will not read, so every index
        // after it (parents here, the panel's Update and Delete) stays the
        // tag's own.
        let Some(variant) = variants.element(index) else {
            raw.push(RawVariant {
                name: name_of(),
                regions: Vec::new(),
                muted_nodes: Vec::new(),
            });
            continue;
        };
        let name = read_named_string_exact(&variant, "name").unwrap_or_else(name_of);
        let mut regions = Vec::new();
        if let Some(region_block) = variant.field("regions").and_then(|f| f.as_block()) {
            for region_index in 0..region_block.len() {
                let Some(region) = region_block.element(region_index) else {
                    continue;
                };
                let Some(region_name) = read_named_string_exact(&region, "region name") else {
                    continue;
                };
                let entries = region
                    .field("permutations")
                    .and_then(|f| f.as_block())
                    .map(|block| {
                        (0..block.len())
                            .filter_map(|index| block.element(index))
                            .map(|entry| read_variant_entry(&entry))
                            .collect()
                    })
                    .unwrap_or_default();
                let parent = region
                    .read_int_any("parent variant")
                    .and_then(|parent| usize::try_from(parent).ok());
                regions.push((region_name, RawVariantRegion { entries, parent }));
            }
        }
        // Halo 4's; no earlier game has the block.
        let muted_nodes = variant
            .field("muted nodes")
            .and_then(|field| field.as_block())
            .map(|block| {
                (0..block.len())
                    .filter_map(|index| block.element(index))
                    .filter_map(|entry| entry.read_string_id("node name"))
                    .filter(|name| !name.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        raw.push(RawVariant {
            name,
            regions,
            muted_nodes,
        });
    }
    // Pass 2: resolve each region through the parent chain into a flat map.
    let mut out = Vec::with_capacity(raw.len());
    for vi in 0..raw.len() {
        let mut regions = HashMap::new();
        let mut hidden_regions = std::collections::HashSet::new();
        for (region_name, _) in &raw[vi].regions {
            let entries =
                variant_region_entries(&raw, vi, region_name, &mut Vec::new()).unwrap_or_default();
            // A region with no entries at all is not this variant's to choose.
            match likeliest_entry(&entries).map(|entry| entry.permutation.clone()) {
                Some(Some(permutation)) => {
                    regions.insert(region_name.clone(), permutation);
                }
                Some(None) => {
                    hidden_regions.insert(region_name.clone());
                }
                None => {}
            }
        }
        out.push(ModelVariant {
            name: raw[vi].name.clone(),
            regions,
            hidden_regions,
            muted_nodes: raw[vi].muted_nodes.clone(),
        });
    }
    out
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

/// The seed of the stand-in roll ([`instance_group_choose`]); the game's own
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
    let mut groups: Vec<InstanceGroup> =
        crate::tag_files::tag_fields::elements(root, "instance groups")
            .iter()
            .map(|group| InstanceGroup {
                choose_all: group
                    .field("choice")
                    .is_some_and(|choice| choice.enum_is("choose all members")),
                members: crate::tag_files::tag_fields::elements(*group, "member list")
                    .iter()
                    .map(|member| InstanceGroupMember {
                        subgroup: usize::try_from(member.read_int_any("subgroup").unwrap_or(-1))
                            .ok(),
                        instances: member.read_string_id("instances").unwrap_or_default(),
                        probability: member.read_real("probability").unwrap_or(0.0),
                    })
                    .collect(),
                total_probability: 0.0,
            })
            .collect();
    postprocess_instance_groups(&mut groups);
    groups
}

/// What each variant chooses of `placements`, in the tag's order; a NONE
/// group takes them all where `takes_all` (`GameRules::none_instance_takes_all`).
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
            let group = variants
                .element(index)
                .and_then(|variant| variant.read_int_any("instance group"));
            let group = group.and_then(|group| usize::try_from(group).ok());
            variant_instance_mask(&groups, group, placements, takes_all)
        })
        .collect()
}

/// The region selection `selected_variant` (`None` = base) gives
/// `preview`; an attached object's own, when it chooses its instances as it
/// joins its parent (`render_models_merge::AttachedVariant`).
pub fn selection_of(
    preview: &LoadedRenderModel,
    selected_variant: Option<&ModelVariant>,
) -> HashMap<String, ModelRegionSelection> {
    let mut selections = HashMap::new();
    for region in &preview.regions {
        let (enabled, permutation) = region_choice(preview, selected_variant, region);
        selections.insert(
            region.name.clone(),
            ModelRegionSelection {
                enabled,
                permutation: permutation.to_owned(),
            },
        );
    }
    selections
}

/// Whether `region` draws under `selected_variant`, and in which
/// permutation.
pub fn region_choice<'a>(
    preview: &LoadedRenderModel,
    selected_variant: Option<&'a ModelVariant>,
    region: &'a RenderModelPreviewRegion,
) -> (bool, &'a str) {
    let named = selected_variant.and_then(|variant| variant.regions.get(&region.name));
    let hidden =
        selected_variant.is_some_and(|variant| variant.hidden_regions.contains(&region.name));
    match named {
        Some(name) if region.permutations.contains(name) => (true, name.as_str()),
        // The game resolves a name the render model lacks to no permutation.
        Some(_) => (false, default_permutation_of(region)),
        None => {
            let empty = preview.instances.empty_regions.contains(&region.name);
            (
                !hidden && !empty && !region.permutations.is_empty(),
                default_permutation_of(region),
            )
        }
    }
}

/// The permutation a region draws by default: its first not starting with
/// `~`, else its first.
pub fn default_permutation_of(region: &RenderModelPreviewRegion) -> &str {
    region
        .permutations
        .iter()
        .find(|permutation| !permutation.starts_with('~'))
        .or(region.permutations.first())
        .map_or("", String::as_str)
}

// A model variant's child objects, `model_variant_create_children`'s list,
// attached at their markers, and the variant an object is made as.

use crate::objects::objects::{AttachedObject, AttachedTags, ObjectReader, fold_attached};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_fields::{elements, holder_of};
use crate::objects::object_markers::MarkerFrame;
use std::sync::Arc;

/// The first owner a variant's child object takes, after the two hands.
const FIRST_CHILD_OWNER: u8 = 3;

/// One entry of a variant's `objects`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VariantObject {
    parent_marker: String,
    child_marker: String,
    child_variant: String,
    group: u32,
    path: String,
}

/// Each variant's `objects`, `model_variant_create_children`'s list.
fn variant_objects(model: &TagFile) -> Vec<Vec<VariantObject>> {
    let name = |entry: TagStruct<'_>, field: &str| entry.read_string_id(field).unwrap_or_default();
    elements(model.root(), "variants")
        .iter()
        .map(|variant| {
            let read = |entry: &TagStruct<'_>| {
                let (group, path) = entry.read_tag_ref_with_group("child object")?;
                (!path.is_empty()).then(|| VariantObject {
                    parent_marker: name(*entry, "parent marker"),
                    child_marker: name(*entry, "child marker"),
                    child_variant: name(*entry, "child variant name"),
                    group,
                    path,
                })
            };
            elements(*variant, "objects")
                .iter()
                .filter_map(read)
                .collect()
        })
        .collect()
}

/// A child object's `.model`, and its variant by name, else its own default.
fn child_model<R: ObjectReader + ?Sized>(
    reader: &R,
    entry: &VariantObject,
) -> Option<(Arc<TagFile>, Arc<TagFile>, Option<ModelVariant>)> {
    let extension = blam_tags::paths::group_tag_to_extension(entry.group)?;
    let loader: &TagLoader = reader.borrow();
    let object = loader
        .load(&entry.path, extension, entry.group.to_be_bytes())
        .ok()?;
    let model = holder_of(object.root(), "model")?.read_tag_ref_path("model")?;
    let model = loader.load(&model, "model", *b"hlmt").ok()?;
    let chosen = object_variant(&object, &model, &entry.child_variant, loader.game());
    Some((object, model, chosen))
}

/// The variant of `model` an object is made as, by [`choose_variant_index`]
/// (the one rule the drawing and the sound plan share, the sound plan
/// through [`crate::objects::object_definitions::Halo3ObjectDefinition::variant_index`]):
/// `wanted`, else the object's `default model variant`; no name at all is
/// the first variant; an unknown name is none (the base: every region at
/// its default permutation) on Halo 2 and Halo 3 / ODST, and retries the
/// default on Reach, Halo 4 and H2AMP (`game`; [`unknown_variant_takes_default`]).
pub fn object_variant(
    object: &TagFile,
    model: &TagFile,
    wanted: &str,
    game: Option<blam_tags::game::GameId>,
) -> Option<ModelVariant> {
    let variants = read_model_variants(model);
    let default = crate::tag_files::tag_fields::object_default_variant(object).unwrap_or_default();
    let index = choose_variant_index(variants.iter().map(|variant| variant.name.as_str()), wanted, &default, unknown_variant_takes_default(game));
    index.and_then(|index| variants.get(index)).cloned()
}

/// Whether a variant name the model lacks retries the object's `default
/// model variant` ([`choose_variant_index`]): Reach, Halo 4 and H2AMP
/// (H4 X `object_definition_lookup_variant_index_from_name`; Reach
/// `reach_tag_test` `0x140D44CD0` / `object_choose_variant` `0x140D3F070`
/// repeat `model_find_variant_by_name` `0x140460280` with the default);
/// Halo 2 and Halo 3 / ODST leave it none (Ares
/// `object_lookup_variant_index_from_name`, `objects.cpp:3804`).
pub fn unknown_variant_takes_default(game: Option<blam_tags::game::GameId>) -> bool {
    use blam_tags::game::GameId;
    matches!(game, Some(GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp))
}

/// The model variant an object is made as, by index into `names` (the
/// model's `variants`, tag order): the game's one rule, which the drawing
/// ([`object_variant`], [`placed_variant_index`]) and the sound plan
/// ([`crate::objects::object_definitions::Halo3ObjectDefinition::variant_index`])
/// all take. `object_lookup_variant_index_from_name` (Ares
/// `objects.cpp:3804`; Halo 2 MCC Sapien `0x9C76D0`): an empty `wanted`
/// takes the object's `default model variant`; then
/// `model_find_variant_by_name` (Ares `models.cpp:141`; Halo 2 MCC Sapien
/// `0x61E300`): an empty name is the first variant, or none when the model
/// has none (`(count > 0) - 1`), any other name its variant or none. With
/// `unknown_takes_default` (Reach, Halo 4, H2AMP:
/// [`unknown_variant_takes_default`]) a non-empty name that finds none
/// repeats the search with the default (an empty default then being the
/// first variant). Letter case is ignored, as names are string ids.
pub fn choose_variant_index<'n>(
    names: impl IntoIterator<Item = &'n str>,
    wanted: &str,
    object_default: &str,
    unknown_takes_default: bool,
) -> Option<usize> {
    let names: Vec<&str> = names.into_iter().collect();
    let find = |name: &str| {
        if name.is_empty() {
            (!names.is_empty()).then_some(0)
        } else {
            names.iter().position(|n| n.eq_ignore_ascii_case(name))
        }
    };
    let name = if wanted.is_empty() { object_default } else { wanted };
    find(name).or_else(|| (unknown_takes_default && !name.is_empty()).then(|| find(object_default)).flatten())
}

/// The variant a placed object is made as, by index into `variants`, as
/// Halo 2 MCC Sapien picks it ([`choose_variant_index`] without the retry):
/// the placement's name, else the object's `default model variant`
/// (`0x9C76D0`); a name finds its variant or none ("unknown variant
/// name"), and no name at all is the first variant, or none when the model
/// has no variants (`model_find_variant`, `0x61E300`: `(count > 0) - 1`).
/// Halo 3 is the same (Ares `object_lookup_variant_index_from_name`,
/// `model_find_variant_by_name`); Reach and Halo 4 retry the object's
/// default for an unknown name, which their level objects do themselves
/// (`Halo3ObjectDefinition::variant_index`), not through this.
pub fn placed_variant_index(variants: &[ModelVariant], wanted: &str, object_default: Option<&str>) -> Option<usize> {
    choose_variant_index(variants.iter().map(|variant| variant.name.as_str()), wanted, object_default.unwrap_or_default(), false)
}

/// What a `.model`'s variants attach, such as the warthog's turret. With
/// `only` (a placed object's variant, [`placed_variant_index`]) that
/// variant's alone, as the game creates only the chosen variant's children
/// (`model_variant_create_children`; H2-HOLO: 05a's `holo_gen_static`, made
/// as `default`, gained the `texture_camera` variant's `holo_cam`). With
/// none, every one goes in once, drawn only under the variants that name it
/// (the object view's variant picker).
pub fn attach_variant_objects<R: ObjectReader + ?Sized>(
    reader: &R,
    model: &TagFile,
    variants: &mut [ModelVariant],
    preview: &mut LoadedRenderModel,
    only: Option<Option<usize>>,
) -> Vec<AttachedObject> {
    let loader: &TagLoader = reader.borrow();
    let mut per_variant = variant_objects(model);
    if let Some(chosen) = only {
        for (index, listed) in per_variant.iter_mut().enumerate() {
            if Some(index) != chosen {
                listed.clear();
            }
        }
    }
    let mut objects: Vec<VariantObject> = Vec::new();
    for entry in per_variant.iter().flatten() {
        if !objects.contains(entry) {
            objects.push(entry.clone());
        }
    }
    let mut attached_objects = Vec::new();
    let mut names: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (index, entry) in objects.iter().enumerate() {
        let Ok(owner) = u8::try_from(index + usize::from(FIRST_CHILD_OWNER)) else {
            break;
        };
        let Some((object, child_tag, chosen)) = child_model(reader, entry) else {
            continue;
        };
        let render = child_tag.root().read_tag_ref_path("render model");
        let render = render.and_then(|path| loader.load(&path, "render_model", *b"mode").ok());
        let Some(attached) =
            render.and_then(|render| crate::models::render_models::render_model_geometry(&render, loader.game()).ok())
        else {
            continue;
        };
        let parent = MarkerFrame::find(&preview.markers, &entry.parent_marker);
        let child = MarkerFrame::find(&attached.markers, &entry.child_marker);
        // Two children of one name (a tag on two markers, or two tags in
        // different folders) keep their regions and effects apart.
        let base = blam_tags::paths::name(&entry.path);
        let seen = names.entry(base.to_owned()).or_insert(0);
        *seen += 1;
        let name = if *seen == 1 {
            base.to_owned()
        } else {
            format!("{base} {seen}")
        };
        let choices: Vec<(String, String)> = attached
            .regions
            .iter()
            .map(|region| {
                let named = chosen
                    .as_ref()
                    .and_then(|variant| variant.regions.get(&region.name));
                let permutation = named
                    .cloned()
                    .or_else(|| region.permutations.first().cloned());
                (
                    format!("{name}: {}", region.name),
                    permutation.unwrap_or_default(),
                )
            })
            .collect();
        let variant = chosen.as_ref().map_or("", |variant| variant.name.as_str());
        let tags = AttachedTags {
            object: &object,
            model: &child_tag,
            variant,
            name: &name,
        };
        let folded = fold_attached(reader, tags, attached, parent, child, owner, preview);
        attached_objects.extend(folded);
        for (region, permutation) in choices {
            // With no variant chosen, no child shows.
            preview.instances.empty_regions.insert(region.clone());
            for (variant, listed) in variants.iter_mut().zip(&per_variant) {
                if listed.contains(entry) {
                    variant.regions.insert(region.clone(), permutation.clone());
                }
            }
        }
    }
    attached_objects
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `object_lookup_variant_index_from_name` → `model_find_variant_by_name`
    /// (Ares `objects.cpp:3804`, `models.cpp:141`): the one variant choice
    /// the drawing and the sound plan share.
    #[test]
    fn one_variant_choice_follows_the_game() {
        let names = ["blue", "default", "red"];
        let choose = |wanted: &str, default: &str, retry: bool| choose_variant_index(names, wanted, default, retry);
        assert_eq!(choose("red", "blue", false), Some(2), "a named variant");
        assert_eq!(choose("RED", "", false), Some(2), "names are string ids: case is ignored");
        assert_eq!(choose("", "red", false), Some(2), "no name: the object's default");
        assert_eq!(choose("", "", false), Some(0), "no name and no default: the first, not one named `default`");
        assert_eq!(choose("green", "red", false), None, "Halo 2 / Halo 3: an unknown name is none");
        assert_eq!(choose("green", "red", true), Some(2), "Reach / Halo 4 / H2AMP: an unknown name retries the default");
        assert_eq!(choose("green", "", true), Some(0), "the retry with an empty default is the first");
        assert_eq!(choose("", "purple", true), None, "an unknown default finds none, retried or not");
        assert_eq!(choose_variant_index(std::iter::empty(), "", "", true), None, "a model with no variants has none");
        assert!(unknown_variant_takes_default(Some(blam_tags::game::GameId::HaloReach)));
        assert!(unknown_variant_takes_default(Some(blam_tags::game::GameId::Halo4)));
        assert!(unknown_variant_takes_default(Some(blam_tags::game::GameId::Halo2Amp)));
        assert!(!unknown_variant_takes_default(Some(blam_tags::game::GameId::Halo2)));
        assert!(!unknown_variant_takes_default(Some(blam_tags::game::GameId::Halo3)));
        assert!(!unknown_variant_takes_default(None));
    }

    /// The placed-object picker is the shared rule without the retry.
    #[test]
    fn placed_variant_index_is_the_shared_rule() {
        let variant = |name: &str| ModelVariant { name: name.to_owned(), regions: HashMap::new(), hidden_regions: std::collections::HashSet::new(), muted_nodes: Vec::new() };
        let variants = [variant("blue"), variant("default"), variant("red")];
        assert_eq!(placed_variant_index(&variants, "", None), Some(0));
        assert_eq!(placed_variant_index(&variants, "", Some("red")), Some(2));
        assert_eq!(placed_variant_index(&variants, "green", Some("red")), None);
    }

    fn entry(permutation: Option<&str>, probability: f32) -> RawVariantEntry {
        RawVariantEntry {
            permutation: permutation.map(str::to_owned),
            probability,
        }
    }

    fn variant(region: &str, entries: Vec<RawVariantEntry>, parent: Option<usize>) -> RawVariant {
        RawVariant {
            name: String::new(),
            regions: vec![(region.to_owned(), RawVariantRegion { entries, parent })],
            muted_nodes: Vec::new(),
        }
    }

    #[test]
    fn a_child_keeps_its_entries_and_gains_what_its_parent_adds() {
        let raw = [
            variant(
                "hull",
                vec![entry(Some("base"), 1.0), entry(Some("rust"), 3.0)],
                None,
            ),
            variant("hull", vec![entry(Some("base"), 2.0)], Some(0)),
            variant("hull", Vec::new(), Some(2)),
        ];
        assert_eq!(
            variant_region_entries(&raw, 1, "hull", &mut Vec::new()).unwrap(),
            vec![entry(Some("base"), 2.0), entry(Some("rust"), 3.0)],
        );
        assert!(variant_region_entries(&raw, 1, "wing", &mut Vec::new()).is_none());
        assert_eq!(
            variant_region_entries(&raw, 2, "hull", &mut Vec::new()),
            Some(Vec::new()),
            "a cycle ends"
        );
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
    /// group 16 takes all of the knee armour, the jump pack and one roll of
    /// group 4's three shin guards. Over many seeds each guard is rolled; the
    /// stand-in seed's second draw, 0.279 · 0.9, is below the first's 0.3.
    #[test]
    fn kit_h3_brute_jumppack_rolls_one_shin_guard() {
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H3EK") else { return };
        let brute = |extension: &str| {
            TagFile::read(tags.join(format!("objects/characters/brute/brute.{extension}"))).expect("the brute reads")
        };
        let (model, render) = (brute("model"), brute("render_model"));
        let placements: Vec<String> = crate::tag_files::tag_fields::elements(render.root(), "instance placements")
            .iter()
            .map(|placement| placement.read_string_id("name").unwrap_or_default())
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

    #[test]
    fn the_likeliest_entry_wins_and_the_first_breaks_a_tie() {
        let entries = [
            entry(Some("a"), 1.0),
            entry(Some("b"), 2.0),
            entry(Some("c"), 2.0),
        ];
        assert_eq!(likeliest_entry(&entries), Some(&entries[1]));
        assert_eq!(likeliest_entry(&[]), None);
    }
}
