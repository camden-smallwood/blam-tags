//! Shadow maps, one way for all games: what can be drawn into one
//! ([`CasterSet`]), the maps of a view and what they darken ([`ShadowDraw`],
//! [`shadow_stages`]), and whether a map of an earlier frame still holds
//! ([`ShadowKeys`]).
//!
//! A game's own feature says who casts in a view, with which state its casters
//! are drawn, and gives the stage that lays a map over the picture. The maps of
//! single lights take the same casters and the same keys
//! ([`render_light_patterns`](crate::render::render_light_patterns)).

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use blam_shade::engine_constants::DRAW_WGSL;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::animations::animation_pose::WeightRule;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::render::render_lightmap_shadows::{ShadowBox, caster_box_for};
use blam_sim::render::render_view::{Mat4, View, invert};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, BoundingSphere, SphereTest, sphere_test};

use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, DepthBiasKey, PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::{location, position_layout};
use crate::rasterizer::rasterizer_wgsl::{TO_CLIP_WGSL, WORLD_AT_WGSL};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{FrameContext, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, InstanceTable, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind};
use crate::render::render_picking::Picked;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, DrawOverrides, DrawStage, OverrideValue, PassFilter, Select, StageDesc, StageParts, StageView, TargetRef, TargetSet,
};
use crate::render::render_studio::studio_light_direction;
use crate::render::render_view_features::{FeatureGame, view_exposures};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_volume_meshes::prism_mesh;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::engine_rows::{LitBy, lit_by};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId};
use crate::render_methods::shader_pass::ShaderPass;

/// A caster's depth: its material's own pass for a part with holes, else the
/// one all solid casters share.
pub const SHADOW_GENERATE: EntryName = EntryName("halo3_shadow_generate");
/// A map laid over the picture.
pub const SHADOW_APPLY: EntryName = EntryName("halo3_shadow_apply");
/// Stand-ins that are drawn into shadow maps only.
pub const SHADOW_CASTER: DrawableTags = DrawableTags::SHADOW_CASTER;
/// The boxes that shadows fall in.
pub const SHADOW_VOLUME: DrawableTags = DrawableTags::SHADOW_VOLUME;

// ----------------------------------------------------------------- the casters

/// The stand-in instances that are drawn into shadow maps: one for each
/// instance with a part that casts, tagged [`SHADOW_CASTER`] and never in a
/// camera's list. One table for all casters of a world: shadows of objects,
/// maps of single lights and what a light draws again.
///
/// A stand-in has its instance's vertices, bones and place. Its parts have the
/// numbers of the instance's own, so a choice of parts means the same for both.
#[derive(Clone, Default)]
pub struct CasterSet {
    /// Slots by object, ascending.
    by_object: Vec<Vec<u32>>,
    /// By the index of a root: which of its family cast, itself too. Only of
    /// the objects there were at the load, for whom roots never change.
    families: Vec<Vec<ObjectIndex>>,
    /// Structure and instances by where they are.
    cells: Vec<Arc<Cell>>,
}

/// Which parts of an instance cast, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CasterShape {
    /// By its place alone: all solid parts share one pass.
    Solid,
    /// By the material's own [`SHADOW_GENERATE`]: its alpha test, its sway, its
    /// skinning.
    Cutout,
}

/// The game's answer for one part. `layer`: the tags of the instance. `None`: it
/// casts nothing.
pub trait CasterRules: Send + Sync {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, layer: DrawableTags) -> Option<CasterShape>;
}

/// The kinds of instances that can cast.
const LEVEL: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);
const CASTING: DrawableTags = LEVEL.union(DrawableTags::OBJECT);
/// What is laid over or stands in for a surface that casts itself.
const NOT_CASTING: DrawableTags = DrawableTags::RIG
    .union(DrawableTags::SKY)
    .union(DrawableTags::SHIELD)
    .union(DrawableTags::IMPOSTER)
    .union(DrawableTags::DECAL)
    .union(DrawableTags::DECAL_LIT)
    .union(DrawableTags::DECAL_BUMP)
    .union(DrawableTags::WATER)
    .union(DrawableTags::DECORATOR)
    .union(DrawableTags::PATCHY_FOG)
    .union(DrawableTags::PARTICLES);

fn can_cast(tags: DrawableTags) -> bool {
    tags.intersects(CASTING) && !tags.intersects(NOT_CASTING)
}

/// The pick kind of a stand-in: its index is the instance it stands for.
const STAND_IN: u8 = 7;

/// The instance whose parts `slot` shows: the one it stands for, or itself.
fn source_of(row: &Instance, slot: u32) -> u32 {
    if row.tags.intersects(SHADOW_CASTER)
        && let Picked::Other(STAND_IN, source) = row.pick.decode()
    {
        source
    } else {
        slot
    }
}

/// Side of a cell of the caster grid, in world units.
const CELL: f32 = 20.0;

/// The casters whose middle is in one cube of the level.
#[derive(Clone)]
struct Cell {
    /// Round all of them.
    sphere: BoundingSphere,
    members: Vec<(u32, BoundingSphere)>,
}

impl CasterSet {
    /// Over the merged world, in `GameLoad::finish`: `sink.scene` holds every
    /// instance under its final number. `structure`: the level's own surfaces
    /// cast too, as they do for single lights.
    ///
    /// A second call for the same world takes over the stand-ins of the first.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: &dyn CasterRules, structure: bool) -> Self {
        Self::load_with_solids(cx, sink, rules, structure, |desc| {
            solid_caster_pass(cx.game, desc.layout_id(), is_posed(desc)).build()
        })
    }

    pub(crate) fn load_with_solids(
        cx: &LoadCx<'_>, sink: &mut SceneSink, rules: &dyn CasterRules, structure: bool,
        mut solid: impl FnMut(&MeshDesc) -> Result<Arc<ShaderPass>, String>,
    ) -> Self {
        let instances = &sink.scene.instances;
        let there: HashMap<u32, u32> =
            (0..).zip(instances).map(|(slot, row)| (source_of(row, slot), slot)).filter(|(source, slot)| source != slot).collect();
        let sources = instances.len() as u32;
        let mut made = StandIns::new(rules, &mut solid, None);
        let mut set = Self { by_object: vec![Vec::new(); cx.states.len()], families: vec![Vec::new(); cx.states.len()], cells: Vec::new() };
        let mut grid: BTreeMap<[i32; 3], Vec<(u32, BoundingSphere)>> = BTreeMap::new();
        for source in 0..sources {
            let row = &sink.scene.instances[source as usize];
            let (tags, object, mesh, transform) = (row.tags, row.object, row.mesh, row.transform);
            let of_object = tags.intersects(DrawableTags::OBJECT);
            if !can_cast(tags) || tags.intersects(SHADOW_CASTER) || (!of_object && !structure) {
                continue;
            }
            let Some(slot) = there.get(&source).copied().or_else(|| made.stand_in(sink, source)) else { continue };
            if of_object {
                if let Some(slots) = object.and_then(|object| set.by_object.get_mut(object.at())) {
                    slots.push(slot);
                }
            } else if let Some(entry) = sink.scene.meshes.get(mesh.0 as usize) {
                let sphere = entry.local_sphere().transformed(&transform);
                grid.entry(sphere.center.map(|axis| (axis / CELL).floor() as i32)).or_default().push((slot, sphere));
            }
        }
        for slots in &mut set.by_object {
            slots.sort_unstable();
        }
        for (object, row) in cx.states.objects().iter() {
            if let Some(family) = set.families.get_mut(row.root.at()) {
                family.push(object);
            }
        }
        set.cells = grid.into_values().map(Cell::of).map(Arc::new).collect();
        for why in made.notes {
            cx.note(why);
        }
        set
    }

    pub fn of_object(&self, object: ObjectIndex) -> &[u32] {
        self.by_object.get(object.at()).map_or(&[], Vec::as_slice)
    }

    /// Structure and instances that a volume of outward `planes` touches,
    /// appended by slot.
    pub fn of_structure(&self, planes: &[[f32; 4]], out: &mut Vec<u32>) {
        let first = out.len();
        for cell in &self.cells {
            match sphere_test(planes, &cell.sphere) {
                SphereTest::Outside => {}
                SphereTest::Inside => out.extend(cell.members.iter().map(|(slot, _)| *slot)),
                SphereTest::Partial => {
                    let touched = cell.members.iter().filter(|(_, sphere)| sphere_test(planes, sphere) != SphereTest::Outside);
                    out.extend(touched.map(|(slot, _)| *slot));
                }
            }
        }
        out[first..].sort_unstable();
    }

    /// The light's collection is independent of the camera's. Halo 3 builds
    /// it from the light projections before marking the camera's receivers
    /// (`0x14083E8E0`); an unlit item is still eligible to cast.
    pub(crate) fn of_redraw(&self, world: WorldRef<'_>, planes: &[[f32; 4]], only_objects: bool, out: &mut Vec<u32>) {
        if !only_objects {
            self.of_structure(planes, out);
        }
        for slots in &self.by_object {
            let Some(&first) = slots.first() else { continue };
            if world.object_of(first).is_some_and(|object| object.shown)
                && sphere_test(planes, &world.sphere(first)) != SphereTest::Outside
            {
                out.extend_from_slice(slots);
            }
        }
        out.sort_unstable();
    }

    /// Slots of an object and of everything it carries, appended by slot. An
    /// object that is not shown casts nothing.
    pub fn of_family(&self, objects: &ObjectStates, root: ObjectIndex, out: &mut Vec<u32>) {
        let first = out.len();
        self.each_member(objects, root, |object| {
            if object.at() < objects.len() && objects.row(object).shown {
                out.extend_from_slice(self.of_object(object));
            }
        });
        out[first..].sort_unstable();
    }

    pub(crate) fn family_box(&self, objects: &ObjectStates, root: ObjectIndex, direction: [f32; 3]) -> ShadowBox {
        let mut members = Vec::new();
        self.each_member(objects, root, |object| members.push(object));
        caster_box_for(objects, root, direction, members)
    }

    fn each_member(&self, objects: &ObjectStates, root: ObjectIndex, mut add: impl FnMut(ObjectIndex)) {
        let table = objects.objects();
        if table.get(root).is_some_and(|row| row.root == root) {
            let known = self.families.get(root.at()).into_iter().flatten().copied()
                .filter(|object| table.get(*object).is_some_and(|row| row.root == root));
            let later = (self.families.len()..self.by_object.len()).map(|at| ObjectIndex(at as u32));
            known.chain(later.filter(|object| table.get(*object).is_some_and(|row| row.root == root))).for_each(&mut add);
        } else {
            table.family(root).into_iter().for_each(&mut add);
        }
    }

    /// Lets go of what an edit retired, and takes the instances it added: one
    /// without a stand-in casts itself, by its material's own entry.
    pub fn edited(&mut self, table: &InstanceTable, edit: &EditReport) {
        let retired: BTreeSet<u32> = edit.retired.iter().copied().collect();
        if !retired.is_empty() {
            for slots in &mut self.by_object {
                slots.retain(|&slot| !retired.contains(&slot) && !retired.contains(&source_of(table.get(slot), slot)));
            }
            let keep = |slot| !retired.contains(&slot) && !retired.contains(&source_of(table.get(slot), slot));
            for cell in &mut self.cells {
                if cell.members.iter().any(|&(slot, _)| !keep(slot)) {
                    Arc::make_mut(cell).members.retain(|&(slot, _)| keep(slot));
                }
            }
            self.cells.retain(|cell| !cell.members.is_empty());
        }
        let added = || edit.added.clone().map(|slot| (slot, table.get(slot)));
        let stood_for: BTreeSet<u32> = added().map(|(slot, row)| (slot, source_of(row, slot))).filter(|(slot, source)| slot != source).map(|(_, source)| source).collect();
        for (slot, row) in added() {
            let casts = row.tags.intersects(SHADOW_CASTER) || (row.tags.intersects(DrawableTags::OBJECT) && can_cast(row.tags));
            if row.tags.intersects(SHADOW_CASTER) && row.tags.intersects(LEVEL) && row.object.is_none() {
                self.cells.push(Arc::new(Cell::of(vec![(slot, table.sphere(slot))])));
                continue;
            }
            let Some(object) = row.object.filter(|_| casts && !stood_for.contains(&slot)) else { continue };
            if self.by_object.len() <= object.at() {
                self.by_object.resize_with(object.at() + 1, Vec::new);
            }
            let slots = &mut self.by_object[object.at()];
            if let Err(at) = slots.binary_search(&slot) {
                slots.insert(at, slot);
            }
        }
    }

    /// For the world's numbers that moved when it was put behind others.
    pub(crate) fn rebase(&mut self, instances: u32) {
        self.by_object.iter_mut().flatten().for_each(|slot| *slot += instances);
        for cell in &mut self.cells {
            for (slot, _) in &mut Arc::make_mut(cell).members {
                *slot += instances;
            }
        }
    }
}

impl Cell {
    fn of(members: Vec<(u32, BoundingSphere)>) -> Self {
        let sphere = members
            .iter()
            .fold(Aabb::EMPTY, |bounds, (_, sphere)| {
                let BoundingSphere { center, radius } = *sphere;
                bounds.with_point(center.map(|axis| axis - radius)).with_point(center.map(|axis| axis + radius))
            })
            .sphere();
        Self { sphere, members }
    }
}

/// What makes stand-ins: over the load, or over the rows an edit adds
/// ([`EditStandIns`]).
struct StandIns<'a> {
    rules: &'a dyn CasterRules,
    solid: &'a mut dyn FnMut(&MeshDesc) -> Result<Arc<ShaderPass>, String>,
    /// The world's meshes and materials, below the sink's numbers; `None` over
    /// the load, whose sink holds them all.
    existing: Option<(&'a [MeshEntry], &'a [MaterialEntry])>,
    /// By an instance's mesh and kind. `None`: no part of it casts.
    meshes: HashMap<(MeshId, DrawableTags), Option<MeshId>>,
    /// The pass of all solid casters, by the layout of their vertices and
    /// whether they are posed. `None`: it can't be built, and that was said.
    solids: HashMap<(VertexLayoutId, bool), Option<MaterialId>>,
    /// Why a solid pass could not be built.
    notes: Vec<String>,
}

impl<'a> StandIns<'a> {
    fn new(
        rules: &'a dyn CasterRules, solid: &'a mut dyn FnMut(&MeshDesc) -> Result<Arc<ShaderPass>, String>,
        existing: Option<(&'a [MeshEntry], &'a [MaterialEntry])>,
    ) -> Self {
        Self { rules, solid, existing, meshes: HashMap::new(), solids: HashMap::new(), notes: Vec::new() }
    }

    /// Adds what stands for `source`; its slot.
    fn stand_in(&mut self, sink: &mut SceneSink, source: u32) -> Option<u32> {
        let row = sink.scene.instances.get(source as usize)?.clone();
        let stand_in = self.row_for(sink, source, &row)?;
        Some(sink.instance(stand_in))
    }

    /// The row that stands for `row`, in `source`.
    fn row_for(&mut self, sink: &mut SceneSink, source: u32, row: &Instance) -> Option<Instance> {
        let key = (row.mesh, row.tags);
        let mesh = match self.meshes.get(&key) {
            Some(known) => *known,
            None => {
                let made = self.mesh(sink, row);
                self.meshes.insert(key, made);
                made
            }
        }?;
        let kind = DrawableTags(row.tags.0 & CASTING.0);
        Some(Instance {
            mesh,
            cluster: None,
            tags: SHADOW_CASTER.union(kind),
            pick: PickId::new(STAND_IN, source),
            // A stage that names no parts of its own must not draw it.
            parts: PartChoice::None,
            ..*row
        })
    }

    /// `row`'s mesh as its casters need it: solid parts under the shared pass,
    /// parts that cast nothing without a triangle.
    fn mesh(&mut self, sink: &mut SceneSink, row: &Instance) -> Option<MeshId> {
        let (meshes, materials) = self.existing.unzip();
        let mut desc = sink.mesh_desc(row.mesh, meshes)?.clone();
        let mut both_faces = vec![false; desc.parts.len()];
        for at in 0..desc.parts.len() {
            let own = sink.material_entry(desc.parts[at].material, materials).cloned();
            let shape = own.as_ref().and_then(|material| self.rules.shape(material, &desc.parts[at], row.tags));
            let drawn_with = match shape {
                Some(CasterShape::Solid) => self.solid(sink, &desc),
                Some(CasterShape::Cutout) => Some(desc.parts[at].material),
                None => None,
            };
            both_faces[at] = drawn_with.is_some() && own.as_ref().is_some_and(shows_both_faces);
            let part = &mut desc.parts[at];
            (part.kind, part.sort) = (PartKind::Opaque, None);
            match drawn_with {
                Some(material) => part.material = material,
                None => part.index_count = 0,
            }
        }
        if desc.parts.iter().all(|part| part.index_count == 0) {
            return None;
        }
        if both_faces.contains(&true) {
            turn_too(&mut desc, &both_faces);
        }
        Some(sink.mesh(desc))
    }

    fn solid(&mut self, sink: &mut SceneSink, desc: &MeshDesc) -> Option<MaterialId> {
        let layout = desc.layout_id();
        let key = (layout, is_posed(desc));
        if let Some(known) = self.solids.get(&key) {
            return *known;
        }
        let made = match (self.solid)(desc) {
            Ok(passes) => Some(sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false })),
            Err(why) => {
                self.notes.push(format!("solid shadow casters: {why}"));
                None
            }
        };
        self.solids.insert(key, made);
        made
    }
}

/// Stand-ins for the objects an edit makes, made as [`CasterSet::load`] makes
/// them over the load: the same rules, the same shared solid pass. What the
/// world already has is taken again, so an object of a model the level loaded
/// adds no mesh and no pass; a new layout gets its one solid pass, as at the
/// load. [`CasterSet::edited`] takes the stand-ins in place of their rows.
pub(crate) struct EditStandIns<'a> {
    made: StandIns<'a>,
}

impl<'a> EditStandIns<'a> {
    /// Over the world `instances` and `assets` the edit is made from.
    /// `solid`: the game's [`solid_caster_pass`], built.
    pub(crate) fn new(
        rules: &'a dyn CasterRules, solid: &'a mut dyn FnMut(&MeshDesc) -> Result<Arc<ShaderPass>, String>,
        instances: &InstanceTable, meshes: &'a [MeshEntry], materials: &'a [MaterialEntry],
    ) -> Self {
        let mut made = StandIns::new(rules, solid, Some((meshes, materials)));
        for (_, row) in instances.iter().filter(|(_, row)| row.tags.intersects(SHADOW_CASTER)) {
            let Picked::Other(STAND_IN, source) = row.pick.decode() else { continue };
            // A retired source keeps the mesh and tags it was stood for with.
            let of = instances.get(source);
            made.meshes.insert((of.mesh, of.tags), Some(row.mesh));
            // A part the stand-in draws with another material than its
            // source's draws with the shared solid pass.
            let (Some(stand_in), Some(own)) = (meshes.get(row.mesh.0 as usize), meshes.get(of.mesh.0 as usize)) else { continue };
            let (stand_in, own) = (&stand_in.desc, &own.desc);
            let solid = stand_in.parts.iter().zip(&own.parts).find(|(drawn, own)| drawn.index_count > 0 && drawn.material != own.material);
            if let Some((drawn, _)) = solid {
                made.solids.entry((stand_in.layout_id(), is_posed(stand_in))).or_insert(Some(drawn.material));
            }
        }
        Self { made }
    }

    /// The row that stands for `row`, which the edit puts in `slot`; `None`
    /// when no part of it casts, or it is not an object's (the load gives
    /// stand-ins to objects whatever casts in the level).
    pub(crate) fn stand_in(&mut self, sink: &mut SceneSink, slot: u32, row: &Instance) -> Option<Instance> {
        if !row.tags.intersects(DrawableTags::OBJECT) || !can_cast(row.tags) || row.tags.intersects(SHADOW_CASTER) {
            return None;
        }
        self.made.row_for(sink, slot, &row.clone())
    }

    /// Why a solid pass could not be built, since the last call.
    pub(crate) fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.made.notes)
    }
}

/// The light an object's own shadow on a page falls by: the one its passes are
/// drawn by ([`lit_by`]), so with the studio's light turned it turns too.
/// `heading`: about the vertical, where the game's default light comes from;
/// `toward`: [`studio_toward`]. `None`: the studio's light is off, or it is a
/// piece of the level.
pub(crate) fn shadow_light(game: GameId, heading: f32, toward: Option<[f32; 3]>, kind: WorldKind, own: &ObjectLight) -> Option<ObjectLight> {
    match lit_by(game, heading, toward, Some(own), kind) {
        LitBy::Object(light) => Some(light),
        LitBy::Nothing | LitBy::Place => None,
    }
}

/// Toward the studio's light in this view, as the frame's rows take it
/// (`ViewFrame::studio_light`).
pub(crate) fn studio_toward(input: &ViewInput) -> Option<[f32; 3]> {
    input.studio.as_deref().and_then(|studio| studio_light_direction(studio, &input.view))
}

/// Whether the vertices follow the nodes of a model.
pub(crate) fn is_posed(desc: &MeshDesc) -> bool {
    let bones = location("BLENDINDICES0");
    let mut layouts = std::iter::once(&desc.layout).chain(desc.streams.iter().map(|stream| &stream.layout));
    !desc.nodes.is_empty() && layouts.any(|layout| layout.attributes.iter().any(|attribute| attribute.location == bones))
}

/// Whether some pass of the material puts both faces into the depth buffer.
fn shows_both_faces(material: &MaterialEntry) -> bool {
    let mut found = false;
    material.passes.passes(&mut |_, _, pass| found |= pass.state.depth_write && pass.state.cull == CullKey::NONE);
    found
}

/// Gives the parts in `both` their triangles once more, turned round. Every
/// caster is drawn with its back faces culled; a two-sided material's are not,
/// and one draw has one state.
fn turn_too(desc: &mut MeshDesc, both: &[bool]) {
    let all: Vec<u32> = desc.indices.iter().collect();
    let mut indices = Vec::with_capacity(2 * all.len());
    for (part, both) in desc.parts.iter_mut().zip(both) {
        let first = part.index_start as usize;
        let run = all.get(first..first + part.index_count as usize).unwrap_or_default();
        let start = indices.len();
        indices.extend_from_slice(run);
        if *both {
            indices.extend(run.as_chunks::<3>().0.iter().flat_map(|&[a, b, c]| [a, c, b]));
        }
        (part.index_start, part.index_count) = (start as u32, (indices.len() - start) as u32);
    }
    desc.indices = indices.into();
}

// ----------------------------------------------------- the pass of solid casters

/// The most nodes a mesh is posed by, as the games' own vertex shaders have it.
const NODES: usize = 128;
const NODE_ROWS: usize = 3 * NODES;

/// What the map of a solid caster holds in the games whose maps are pictures
/// (Halo CE `model_shadow.psh`, Halo 2 `shadow_generate_0.psh`). The others keep
/// its depth and nothing else.
fn solid_color(game: Option<GameId>) -> Option<&'static str> {
    match game {
        Some(GameId::HaloCe) => Some("1.0, 1.0, 1.0, 1.0"),
        Some(GameId::Halo2) => Some("0.0, 0.0, 0.0, 1.0"),
        Some(
            GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => None,
    }
}

/// How a vertex shares itself among its nodes, `w` for each: [`WeightRule`] as a
/// shader.
fn weights_wgsl(rule: WeightRule) -> &'static str {
    match rule {
        WeightRule::AsStored => {
            r"    let w = max(stored, vec4<f32>(0.0));
    if (w.x + w.y + w.z + w.w <= 0.0001) { return position; }"
        }
        WeightRule::FirstIsRest => "    let w = vec4<f32>(1.0 - (stored.y + stored.z + stored.w), stored.yzw);",
        WeightRule::Normalized => {
            r"    let positive = max(stored, vec4<f32>(0.0));
    let total = positive.x + positive.y + positive.z + positive.w;
    if (total <= 0.0001) { return position; }
    let w = positive / total;"
        }
    }
}

/// The caster's text: its place, posed by `rule` or as it is, and `color` where
/// the map is a picture.
fn solid_caster_wgsl(rule: Option<WeightRule>, color: Option<&str>) -> String {
    let position = location("POSITION0");
    let mut text = format!("{DRAW_WGSL}{TO_CLIP_WGSL}");
    let (inputs, placed) = match rule {
        None => (String::new(), "position"),
        Some(rule) => {
            let _ = write!(
                text,
                r"
// Three rows a node.
@group(3) @binding(3) var<uniform> caster_nodes: array<vec4<f32>, {NODE_ROWS}>;

fn at_node(index: f32, p: vec4<f32>) -> vec3<f32> {{
    let row = min(u32(max(index, 0.0) + 0.5), {last}u) * 3u;
    return vec3<f32>(dot(caster_nodes[row], p), dot(caster_nodes[row + 1u], p), dot(caster_nodes[row + 2u], p));
}}

fn posed(position: vec3<f32>, nodes: vec4<f32>, stored: vec4<f32>) -> vec3<f32> {{
{weights}
    let p = vec4<f32>(position, 1.0);
    return w.x * at_node(nodes.x, p) + w.y * at_node(nodes.y, p) + w.z * at_node(nodes.z, p) + w.w * at_node(nodes.w, p);
}}
",
                last = NODES - 1,
                weights = weights_wgsl(rule),
            );
            let inputs = format!("@location({}) nodes: vec4<f32>, @location({}) weights: vec4<f32>, ", location("BLENDINDICES0"), location("BLENDWEIGHT0"));
            (inputs, "posed(position, nodes, weights)")
        }
    };
    let _ = write!(
        text,
        r"
@vertex fn vs_caster(@location({position}) position: vec3<f32>, {inputs}@builtin(instance_index) at: u32) -> @builtin(position) vec4<f32> {{
    return to_clip(view.view_projection * vec4<f32>(world_position(instances[at], {placed}), 1.0));
}}
"
    );
    if let Some(color) = color {
        let _ = writeln!(text, "@fragment fn fs_caster() -> @location(0) vec4<f32> {{ return vec4<f32>({color}); }}");
    }
    text
}

pub(crate) fn solid_caster_pass(game: Option<GameId>, layout: VertexLayoutId, posed: bool) -> ShaderPass {
    let rule = posed.then(|| game.map_or(WeightRule::Normalized, WeightRule::of));
    let color = solid_color(game);
    let source: Arc<str> = solid_caster_wgsl(rule, color).into();
    let stage = |entry| ShaderStage::wgsl("solid shadow caster", Arc::clone(&source), entry);
    let state = PassState { write_mask: [if color.is_some() { wgpu::ColorWrites::ALL.bits() as u8 } else { 0 }, 0, 0, 0], ..PassState::depth_only() };
    let pass = ShaderPass::wgsl(stage("vs_caster"), color.map(|_| stage("fs_caster")), &[]).entry(SHADOW_GENERATE).layout(layout).state(state);
    if posed {
        pass.draw_values(&["caster_nodes"], Arc::new(|draw, slots| slots.set(0, UniformValue::Rows(&node_rows(draw)))))
    } else {
        pass
    }
}

/// The pose of a draw's object in the order of its mesh's nodes.
fn node_rows(draw: &DrawContext<'_>) -> [[f32; 4]; NODE_ROWS] {
    const REST: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let mut rows = [[0.0; 4]; NODE_ROWS];
    let pose = draw.world.object_of(draw.instance).and_then(|object| object.pose.as_deref());
    let nodes = &draw.world.mesh(draw.mesh).desc.nodes;
    for (slot, own) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let first = nodes.get(slot).filter(|node| **node != u16::MAX).map(|node| 3 * usize::from(*node));
        let placed = first.and_then(|first| pose?.get(first..first + 3));
        own.copy_from_slice(placed.unwrap_or(&REST));
    }
    rows
}

// ------------------------------------------------------------- the maps of a view

/// One map and what it darkens.
pub struct ShadowDraw {
    pub object: Option<ObjectIndex>,
    /// Which of the view's maps it has: the one it had the frame before, if the
    /// map still holds.
    pub slot: u32,
    /// The light's camera the casters are drawn with.
    pub view: View,
    /// Texels each way that the map uses, from its first corner.
    pub side: u32,
    pub bounds: ShadowBox,
    pub alpha: f32,
    pub mode: ShadowMode,
    /// Of a [`CasterSet`]. Empty: the shadow has no map.
    pub casters: Vec<u32>,
}

/// How a map is read. The numbers are the game's own (Halo 4 `0x141E05638`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShadowMode {
    /// Depths compared (Halo 3, ODST, Reach; Halo 4's modes 0 to 3).
    Compare(ShadowFilter),
    /// Halo 4's and Halo 2 Anniversary's modes 7 to 10: the mean and spread of
    /// depths, blurred. `blob`: one 3x3 blur.
    Variance { blob: bool, bounds_test: bool },
    /// Halo CE and Halo 2: a picture of the casters, blurred, drawn over the
    /// receivers' own triangles.
    Projected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShadowFilter {
    /// The texel at the place.
    Point,
    /// 3x3 texels, the outer ones by how far the place is into its texel.
    Bilinear,
    /// 2x2.
    Faster,
    /// Halo 3 / ODST's Fancy filter (4x4 point taps), or the game's own
    /// equivalent. Captures in Halo 3 and ODST.
    Fancy,
    /// Reach's `shadow apply hq` (`shadow_apply_hq.hlsl`, 8x8 point taps):
    /// its captures.
    HighQuality,
}

/// What a game's shadows give [`shadow_stages`].
pub struct ShadowPass<'a> {
    pub map: TargetId,
    pub format: wgpu::TextureFormat,
    pub generate: ShadowGenerate,
    /// Stages between a map and its apply, written against `map`.
    pub blur: &'a dyn Fn(&ShadowDraw) -> Vec<StageDesc>,
    pub apply: &'a dyn Fn(&ShadowDraw) -> StageDesc,
}

/// How casters are drawn into a map.
pub struct ShadowGenerate {
    pub entry: EntryName,
    /// In place of the state of each caster's own material; `None` keeps
    /// each material's own (Halo CE, whose casters cull by their shader).
    pub state: Option<PassState>,
    pub clear: ClearValues,
}

/// Map, blur and apply of each draw, in the order of `draws`. Every map has its
/// own copy of `pass.map`, which stays for the next frames: one that still holds
/// is not drawn again. A draw without casters gives no stage.
///
/// `keys`: as [`ShadowKeys::choose`] left them for these draws. A caller that
/// has none at hand gives an empty one; the keys are then worked out here, and
/// are the same.
pub fn shadow_stages<G: FeatureGame>(
    cx: &FrameContext<'_>,
    pass: &ShadowPass<'_>,
    draws: &[ShadowDraw],
    keys: &ShadowKeys,
    slot: G::Slot,
    out: &mut StageList<G>,
) {
    for draw in draws.iter().filter(|draw| !draw.casters.is_empty()) {
        let map = CasterMap {
            id: if pass.map == TargetId::SelfShadowMap { StageId::SelfShadowMap } else { StageId::ShadowMap },
            map: pass.map,
            format: pass.format,
            generate: &pass.generate,
            view: draw.view,
            side: draw.side,
            casters: &draw.casters,
        };
        let key = keys.of(draw.slot).unwrap_or_else(|| draw.key(cx.world));
        out.push(slot, map.stage(cx, key));
        for blur in (pass.blur)(draw) {
            out.push(slot, blur);
        }
        out.push(slot, (pass.apply)(draw));
    }
}

/// What each kept map holds, by [`ShadowDraw::slot`].
#[derive(Default)]
pub struct ShadowKeys {
    maps: Vec<Option<u64>>,
}

impl ShadowKeys {
    /// Works out what each map will hold, and gives a draw the map that holds
    /// it already; the others get those that are free.
    pub fn choose(&mut self, world: WorldRef<'_>, draws: &mut [ShadowDraw]) {
        let keys: Vec<u64> = draws.iter().map(|draw| draw.key(world)).collect();
        for (draw, slot) in draws.iter_mut().zip(self.place(&keys)) {
            draw.slot = slot;
        }
    }

    fn of(&self, slot: u32) -> Option<u64> {
        self.maps.get(slot as usize).copied().flatten()
    }

    /// The slot of each key.
    fn place(&mut self, keys: &[u64]) -> Vec<u32> {
        let before = std::mem::take(&mut self.maps);
        self.maps = vec![None; before.len().max(keys.len())];
        let mut slots = vec![None; keys.len()];
        for (key, slot) in keys.iter().zip(&mut slots) {
            *slot = (0..before.len()).find(|&at| before[at] == Some(*key) && self.maps[at].is_none());
            if let Some(at) = *slot {
                self.maps[at] = Some(*key);
            }
        }
        for (key, slot) in keys.iter().zip(&mut slots).filter(|(_, slot)| slot.is_none()) {
            *slot = self.maps.iter().position(Option::is_none);
            if let Some(at) = *slot {
                self.maps[at] = Some(*key);
            }
        }
        while self.maps.last() == Some(&None) {
            self.maps.pop();
        }
        // There are as many places as keys, so each has one.
        slots.into_iter().map(|slot| slot.unwrap_or_default() as u32).collect()
    }
}

impl ShadowDraw {
    fn key(&self, world: WorldRef<'_>) -> u64 {
        map_key(world, &self.view, self.side, self.mode, &self.casters)
    }
}

/// What the map of `casters` holds, seen from `view`: the same number, the same
/// map. It changes with the camera, with a caster's place, pose, parts and
/// materials, and with time where a caster's own shader moves it.
pub(crate) fn map_key(world: WorldRef<'_>, view: &View, side: u32, kind: impl Hash, casters: &[u32]) -> u64 {
    let mut key = DefaultHasher::new();
    (side, kind).hash(&mut key);
    for column in view.view.iter().chain(&view.projection) {
        column.map(f32::to_bits).hash(&mut key);
    }
    let mut moves = false;
    for &slot in casters {
        let row = world.instance(slot);
        let revision = |slot| world.instances.row_revision(slot);
        (slot, revision(slot), revision(source_of(row, slot))).hash(&mut key);
        if let Some(object) = row.object.filter(|object| object.at() < world.objects.len()) {
            world.objects.revision(object).hash(&mut key);
        }
        for part in world.mesh(row.mesh).desc.parts.iter().filter(|part| part.index_count > 0) {
            let passes = &world.material(part.material).passes;
            passes.revision().hash(&mut key);
            moves |= passes.facts(SHADOW_GENERATE).animates;
        }
    }
    if moves {
        world.objects.time().to_bits().hash(&mut key);
    }
    key.finish()
}

/// A map to draw.
pub(crate) struct CasterMap<'a> {
    pub id: StageId,
    pub map: TargetId,
    pub format: wgpu::TextureFormat,
    pub generate: &'a ShadowGenerate,
    pub view: View,
    pub side: u32,
    pub casters: &'a [u32],
}

impl CasterMap<'_> {
    /// `key`: [`map_key`] of the same casters.
    pub(crate) fn stage(&self, cx: &FrameContext<'_>, key: u64) -> StageDesc {
        let parts = shown_parts(cx, self.casters);
        let mut keep = DefaultHasher::new();
        (key, &parts).hash(&mut keep);
        let visible = VisibleSet::new(parts.iter().map(|(slot, _)| (*slot, 1.0)).collect(), Vec::new());
        let map = TargetRef::Frame(self.map);
        let is_depth = self.format.is_depth_stencil_format();
        StageDesc {
            targets: TargetSet { color: if is_depth { Vec::new() } else { vec![map] }, depth: is_depth.then_some(map), inputs: Vec::new() },
            clear: Some(self.generate.clear),
            view: Some(Arc::new(StageView { view: self.view, visible: Some(visible), viewport: Some([0, 0, self.side, self.side]) })),
            keep: Some(keep.finish()),
            ..StageDesc::draw(
                self.id,
                DrawStage {
                    // The list says which: stand-ins, and instances of an edit
                    // that cast themselves.
                    select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
                    entry: self.generate.entry,
                    state_override: self.generate.state.clone(),
                    parts: Some(Arc::new(StageParts(parts))),
                    ..DrawStage::default()
                },
            )
        }
    }
}

/// The parts of `casters` that are there, by slot: of an object in view what the
/// view shows of it, its far model at a distance; of one out of view what it
/// shows at rest. A sheet the editor hides casts nothing, in view or not: its
/// one switch is [`ObjectStates::sheet_shown`], read through the world's
/// sheets as the views read it.
fn shown_parts(cx: &FrameContext<'_>, casters: &[u32]) -> Vec<(u32, Arc<[u16]>)> {
    let set = &cx.visible.set;
    let sheets = &cx.world.assets.sheets;
    let in_view: HashSet<ObjectIndex> = casters
        .iter()
        .filter_map(|&slot| {
            let row = cx.world.instance(slot);
            row.object.filter(|_| set.contains(source_of(row, slot)))
        })
        .collect();
    let mut shown: Vec<(u32, Arc<[u16]>)> = casters
        .iter()
        .filter_map(|&slot| {
            let row = cx.world.instance(slot);
            let source = source_of(row, slot);
            if sheets.hides(source, cx.world.objects) {
                return None;
            }
            let listed = if row.object.is_some_and(|object| in_view.contains(&object)) {
                if !set.contains(source) {
                    return None;
                }
                set.parts_of(source)
            } else {
                None
            };
            let parts = &cx.world.mesh(row.mesh).desc.parts;
            let casts = |part: &u16| parts.get(usize::from(*part)).is_some_and(|part| part.index_count > 0);
            let list: Arc<[u16]> = match (listed, &cx.world.instance(source).parts) {
                (Some(list), _) => list.iter().copied().filter(casts).collect(),
                (None, PartChoice::Some(list)) => list.iter().copied().filter(casts).collect(),
                (None, PartChoice::All) => (0..parts.len() as u16).filter(casts).collect(),
                (None, PartChoice::None) => return None,
            };
            (!list.is_empty()).then_some((slot, list))
        })
        .collect();
    shown.sort_unstable_by_key(|(slot, _)| *slot);
    shown.dedup_by_key(|(slot, _)| *slot);
    shown
}

// -------------------------------------------------------------------- the rules

/// How the casters of a game are drawn and its maps are read.
#[derive(Debug, Clone, Copy)]
pub struct ShadowApplyRules {
    pub caster: CasterBias,
    /// Added to the depth of the place that is compared, toward the light.
    pub compare_bias: f32,
    pub angle: AngleFade,
    pub writes: ApplyTargets,
    pub inside: ApplyInside,
}

/// What keeps a caster from shading itself.
#[derive(Debug, Clone, Copy)]
pub struct CasterBias {
    /// A share of the map's whole depth, away from the light.
    pub constant: f32,
    /// Times the depth that a texel's step along the surface makes.
    pub slope: f32,
    pub cull: CullKey,
}

/// How a shadow weakens where the surface turns from the light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngleFade {
    /// By the cosine toward the light (Halo 3, ODST).
    Contrast,
    /// By 0.65 and five times the cosine (Reach, Halo 4, Halo 2 Anniversary).
    Ambient,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyTargets {
    /// Both lit targets (Halo 3, ODST).
    Lit,
    /// A mask that lit surfaces read: two channels in Reach, the least of all
    /// shadows in Halo 4 and Halo 2 Anniversary.
    Mask,
}

/// What is drawn to reach the pixels in a shadow's box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyInside {
    /// The far faces of the box, which are there with the camera inside too.
    DrawBackFaces,
    FullScreen,
}

impl CasterBias {
    /// The state casters are drawn with into a map of [`ShadowBox::camera`],
    /// where depth falls away from the light.
    pub(crate) fn state(&self) -> PassState {
        PassState { depth_write: true, cull: self.cull, bias: DepthBiasKey::new(0, -self.slope), ..PassState::default() }
    }

    /// `view`, a camera of the same kind, with every depth moved away from the
    /// light by the constant. A place that is compared keeps the depth of the
    /// box itself.
    pub(crate) fn camera(&self, view: View) -> View {
        View { projection: with_depth_moved(view.projection, -self.constant), ..view }
    }
}

/// `projection` with `by` added to every depth it gives: `z + by * w`.
pub(crate) fn with_depth_moved(mut projection: Mat4, by: f32) -> Mat4 {
    for column in &mut projection {
        column[2] += by * column[3];
    }
    projection
}

impl ShadowApplyRules {
    /// A box's state: `blend` over what is lit, no depth test (the shader reads
    /// the depth itself).
    pub(crate) fn state(&self, blend: BlendKey, write_mask: [u8; 4]) -> PassState {
        let cull = match self.inside {
            ApplyInside::DrawBackFaces => CullKey::FRONT,
            ApplyInside::FullScreen => CullKey::NONE,
        };
        PassState { cull, write_mask, ..PassState::blended(blend) }
    }

    /// The share of a shadow that the angle leaves, from `cosine`.
    pub(crate) fn angle_wgsl(&self) -> &'static str {
        match self.angle {
            AngleFade::Contrast => "clamp(cosine, 0.0, 1.0)",
            AngleFade::Ambient => "clamp(0.65 + 5.0 * cosine, 0.0, 1.0)",
            AngleFade::None => "1.0",
        }
    }
}

// ------------------------------------------------------------ boxes in the world

/// Rows of [`box_rows`]; a pass's own follow them.
pub(crate) const BOX_ROWS: usize = 8;

/// Reversed-depth comparison for the Gen3 box applies. The medium filter's
/// offsets and weights are those of `shadow_apply_faster.hlsl`.
pub(crate) fn closer_wgsl(texture: &str) -> String {
    r"
fn shadow_lit(p: vec2<f32>, depth: f32, side: f32) -> f32 {
    let texel = vec2<i32>(clamp(floor(p), vec2<f32>(0.0), vec2<f32>(side - 1.0)));
    return select(0.0, 1.0, textureLoad(SHADOW_TEXTURE, texel, 0).r <= depth);
}

fn percentage_closer(p: vec2<f32>, depth: f32, side: f32, filter_mode: u32) -> f32 {
    switch filter_mode {
        case 1u: {
            let b = fract(p);
            let x = array<f32, 3>(1.0 - b.x, 1.0, b.x);
            let y = array<f32, 3>(1.0 - b.y, 1.0, b.y);
            var sum = 0.0;
            for (var row = 0u; row < 3u; row++) {
                for (var col = 0u; col < 3u; col++) {
                    sum += x[col] * y[row] * shadow_lit(p + vec2<f32>(f32(col), f32(row)) - vec2<f32>(1.0), depth, side);
                }
            }
            return sum * 0.25;
        }
        case 2u: {
            let b = fract(p + vec2<f32>(0.5));
            let top = mix(shadow_lit(p + vec2<f32>(-0.5, -0.5), depth, side), shadow_lit(p + vec2<f32>(0.5, -0.5), depth, side), b.x);
            let bottom = mix(shadow_lit(p + vec2<f32>(-0.5, 0.5), depth, side), shadow_lit(p + vec2<f32>(0.5, 0.5), depth, side), b.x);
            return mix(top, bottom, b.y);
        }
        case 3u: {
            let b = fract(p + vec2<f32>(0.5));
            let x = array<f32, 4>(1.0 - b.x, 1.0, 1.0, b.x);
            let y = array<f32, 4>(1.0 - b.y, 1.0, 1.0, b.y);
            var sum = 0.0;
            for (var row = 0u; row < 4u; row++) {
                for (var col = 0u; col < 4u; col++) {
                    sum += x[col] * y[row] * shadow_lit(p + vec2<f32>(f32(col), f32(row)) - vec2<f32>(1.5), depth, side);
                }
            }
            return sum / 9.0;
        }
        default: {
            return shadow_lit(p, depth, side);
        }
    }
}
".replace("SHADOW_TEXTURE", texture)
}

/// The box as a stage's shader reads it.
///
/// `box_rows` 0 to 3: the inverse of the view's `view_projection`, a column a
/// row; 4: the center, w the texels the map uses each way; 5, 6, 7: forward,
/// left and up, w half the box's length along each.
pub(crate) fn box_rows(view: &View, bounds: &ShadowBox, side: u32) -> Vec<[f32; 4]> {
    let with = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
    let inverse = invert(&view.view_projection()).unwrap_or_default();
    let axes = [with(bounds.forward, bounds.extents[0]), with(bounds.left, bounds.extents[1]), with(bounds.up, bounds.extents[2])];
    inverse.into_iter().chain([with(bounds.center, side as f32)]).chain(axes).collect()
}

/// The text before a box's own fragment stage, `fs_box`. `shadow` is 16 bytes of
/// exposure at 0 and then `rows` rows at 16.
fn box_wgsl(rows: usize, fragment: &str) -> String {
    format!(
        r"{DRAW_WGSL}{TO_CLIP_WGSL}{WORLD_AT_WGSL}
struct Shadow {{
    exposure: vec4<f32>,
    box_rows: array<vec4<f32>, {rows}>,
}};
@group(3) @binding(3) var<uniform> shadow: Shadow;

@vertex fn vs_box(@location(0) corner: vec3<f32>) -> @builtin(position) vec4<f32> {{
    let forward = shadow.box_rows[5];
    let left = shadow.box_rows[6];
    let up = shadow.box_rows[7];
    let place = shadow.box_rows[4].xyz + forward.xyz * (corner.x * forward.w) + left.xyz * (corner.y * left.w) + up.xyz * (corner.z * up.w);
    return to_clip(view.view_projection * vec4<f32>(place, 1.0));
}}

// The place in the world of the pixel at `frag`, where the scene has `depth`.
fn seen_at(frag: vec2<f32>, depth: f32) -> vec3<f32> {{
    let inverse = mat4x4<f32>(shadow.box_rows[0], shadow.box_rows[1], shadow.box_rows[2], shadow.box_rows[3]);
    return world_at(inverse, frag, depth);
}}

// A place in the box's own space: -1 to 1 along forward, left and up.
fn in_box(world: vec3<f32>) -> vec3<f32> {{
    let from_center = world - shadow.box_rows[4].xyz;
    let forward = shadow.box_rows[5];
    let left = shadow.box_rows[6];
    let up = shadow.box_rows[7];
    return vec3<f32>(dot(from_center, forward.xyz) / forward.w, dot(from_center, left.xyz) / left.w, dot(from_center, up.xyz) / up.w);
}}
{fragment}"
    )
}

/// One way to draw a box, as a pass whose own textures and entry the caller
/// adds. `fragment`: the text of its `fs_box`, `None` for a pass that only
/// marks. `rows`: how many rows a draw gives it.
pub(crate) fn box_pass(label: &'static str, fragment: Option<&str>, rows: usize, textures: &'static [TextureKind]) -> ShaderPass {
    let source: Arc<str> = box_wgsl(rows, fragment.unwrap_or_default()).into();
    let vertex = ShaderStage::wgsl(label, Arc::clone(&source), "vs_box");
    let pixel = fragment.map(|_| ShaderStage::wgsl(label, Arc::clone(&source), "fs_box"));
    ShaderPass::wgsl(vertex, pixel, textures).layout(position_layout().id()).draw_values(
        &["exposure", "box_rows"],
        Arc::new(|draw, slots| {
            slots.set(0, UniformValue::Vec4(view_exposures(draw.frame).exposure));
            let given = draw.overrides.into_iter().flat_map(|overrides| &overrides.values).find(|(_, name, _)| *name == "box_rows");
            if let Some((_, _, rows)) = given {
                slots.set(1, rows.as_uniform());
            }
        }),
    )
}

/// The one mesh all boxes of a world are drawn with, once for each: a prism that
/// its shader puts in place. It has a part for each way to draw it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShadowBoxes {
    slot: u32,
}

impl ShadowBoxes {
    /// `ways`: part `n` is drawn with `ways[n]`.
    pub(crate) fn load(sink: &mut SceneSink, ways: Vec<Arc<ShaderPass>>) -> Self {
        let mut mesh = prism_mesh(MaterialId(0));
        let whole = mesh.parts.pop();
        for passes in ways {
            let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
            mesh.parts.extend(whole.clone().map(|part| MeshPart { material, ..part }));
        }
        let mesh = sink.mesh(mesh);
        let slot = sink.instance(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: Default::default(),
            cluster: None,
            tags: SHADOW_VOLUME,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::None,
            layer: Layer::Objects,
        });
        Self { slot }
    }

    /// `view` with the box as all it shows, for every box of a frame.
    pub(crate) fn seen_from(self, view: &View) -> Arc<StageView> {
        let visible = VisibleSet::new(vec![(self.slot, 1.0)], Vec::new());
        Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })
    }

    /// The box of `rows` ([`box_rows`] and the pass's own) drawn `ways`,
    /// ascending; the caller gives its targets and says what it reads.
    pub(crate) fn stage(self, view: &Arc<StageView>, ways: &[u16], rows: Vec<[f32; 4]>) -> StageDesc {
        StageDesc {
            view: Some(Arc::clone(view)),
            ..StageDesc::draw(
                StageId::ShadowApply,
                DrawStage {
                    select: Select { tags: SHADOW_VOLUME, pass: PassFilter::All },
                    entry: SHADOW_APPLY,
                    parts: Some(Arc::new(StageParts(vec![(self.slot, ways.into())]))),
                    overrides: Some(Arc::new(DrawOverrides { values: vec![(None, "box_rows", OverrideValue::Rows(rows.into()))], ..DrawOverrides::default() })),
                    ..DrawStage::default()
                },
            )
        }
    }

    pub(crate) fn rebase(&mut self, instances: u32) {
        self.slot += instances;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use blam_sim::render::render_view::mat_vec;

    /// A text only meets a compiler when a pass is made.
    pub(crate) fn assert_valid(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{error:?}\n{source}"));
    }

    pub(crate) fn assert_valid_box(rows: usize, fragment: &str) {
        assert_valid(&box_wgsl(rows, fragment));
    }

    /// On an object page the object has no light of its own: its self shadow
    /// takes the one its passes are drawn by, which turns with the studio's
    /// light, and none while that is off. A level's piece keeps its own.
    #[test]
    fn a_page_shadow_falls_away_from_the_studio_light() {
        use blam_sim::render::render_lightmap_shadows::shadow_direction;
        use blam_sim::render::render_objects_static_lighting::probe_heading;
        use blam_sim::render::render_objects_static_lighting_reach::light_heading;
        use crate::render::shadow_rules::ShadowRules;

        let none = ObjectLight::None;
        for (game, heading, rules) in [
            (GameId::Halo3, probe_heading(), ShadowRules::HALO3.object),
            (GameId::Halo3Odst, probe_heading(), ShadowRules::HALO3.object),
            (GameId::HaloReach, light_heading(), ShadowRules::REACH.object),
        ] {
            let rules = rules.expect("object shadows");
            assert!(shadow_light(game, heading, None, WorldKind::Object, &none).is_some(), "{game:?}: the studio's default");
            assert!(shadow_light(game, heading, Some([0.0; 3]), WorldKind::Object, &none).is_none(), "{game:?}: the light is off");
            assert!(shadow_light(game, heading, None, WorldKind::Level, &none).is_none(), "{game:?}: a level keeps its own");
            for toward in [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [-0.6, -0.8, 0.5]] {
                let light = shadow_light(game, heading, Some(toward), WorldKind::Object, &none).expect("a light");
                let falls = shadow_direction(&light, &rules);
                assert!(falls[0] * toward[0] + falls[1] * toward[1] < 0.0, "{game:?}: {falls:?} away from {toward:?}");
            }
        }
    }

    #[test]
    fn every_solid_caster_is_a_valid_shader() {
        for rule in [None, Some(WeightRule::AsStored), Some(WeightRule::FirstIsRest), Some(WeightRule::Normalized)] {
            for color in [None, solid_color(Some(GameId::Halo2))] {
                assert_valid(&solid_caster_wgsl(rule, color));
            }
        }
        assert_valid_box(BOX_ROWS, "");
    }

    /// A map that still holds keeps its place whoever else comes and goes; a
    /// changed one takes a place nobody needs.
    #[test]
    fn a_map_that_holds_keeps_its_place() {
        let mut keys = ShadowKeys::default();
        assert_eq!(keys.place(&[10, 20, 30]), [0, 1, 2]);
        assert_eq!(keys.place(&[20, 30]), [1, 2], "the first caster left");
        assert_eq!(keys.of(0), None);
        assert_eq!(keys.place(&[21, 30, 40]), [0, 2, 1], "20 changed, 40 is new");
        assert_eq!([0, 1, 2, 3].map(|slot| keys.of(slot)), [Some(21), Some(40), Some(30), None]);
        assert_eq!(keys.place(&[21]), [0]);
        assert_eq!(keys.maps.len(), 1);
        assert_eq!(keys.place(&[7, 7]), [0, 1], "two alike have a map each");
    }

    #[test]
    fn a_two_sided_part_has_its_triangles_both_ways() {
        let part = |start, count| MeshPart::new(start, count, MaterialId(0));
        let parts = vec![part(0, 3), part(3, 0), part(3, 3)];
        let mut desc = MeshDesc::new(position_layout(), vec![0u8; 72], vec![0u32, 1, 2, 3, 4, 5], parts, Aabb::default());
        turn_too(&mut desc, &[false, false, true]);
        assert_eq!(desc.indices.iter().collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 3, 5, 4]);
        assert_eq!(desc.parts.iter().map(|part| (part.index_start, part.index_count)).collect::<Vec<_>>(), [(0, 3), (3, 0), (3, 6)]);
    }

    /// The bias is a share of the depth range at every distance, also for a
    /// camera with perspective.
    #[test]
    fn a_moved_depth_moves_by_the_same_everywhere() {
        // w is the distance ahead.
        let projection: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.1, -1.0], [0.0, 0.0, 1.1, 0.0]];
        let moved = with_depth_moved(projection, -0.003);
        for z in [-1.0, -4.0, -9.0] {
            let [before, after] = [projection, moved].map(|m| {
                let clip = mat_vec(&m, [0.3, 0.2, z, 1.0]);
                clip[2] / clip[3]
            });
            assert!((before - after - 0.003).abs() < 1e-6, "{before} {after}");
        }
    }

    #[test]
    fn a_cell_holds_its_members() {
        let ball = |x: f32, radius| BoundingSphere { center: [x, 0.0, 0.0], radius };
        let cells = [vec![(9, ball(0.0, 1.0)), (4, ball(10.0, 2.0))], vec![(6, ball(40.0, 1.0))]];
        let set = CasterSet { cells: cells.into_iter().map(Cell::of).map(Arc::new).collect(), ..CasterSet::default() };
        // Everything with x of at most `d`.
        let below = |d: f32| {
            let mut out = vec![100];
            set.of_structure(&[[1.0, 0.0, 0.0, d]], &mut out);
            out
        };
        assert_eq!(below(5.0), [100, 9]);
        assert_eq!(below(9.0), [100, 4, 9], "by slot, behind what was there");
        assert_eq!(below(100.0), [100, 4, 6, 9]);
        assert_eq!(below(-20.0), [100]);
    }

    /// Reach's casters (the engine pair 0.002 and 1.414 that its load step puts
    /// in, `ShadowRules::REACH`) draw depth only and no color, back faces
    /// culled, the slope bias negated for the depth that falls away from the
    /// light, and the constant moving every depth away from the light.
    #[test]
    fn the_generate_state_negates_the_gl_biases() {
        let bias = crate::render::shadow_rules::ShadowRules::REACH.apply.caster;
        assert_eq!((bias.constant, bias.slope, bias.cull), (0.002, 1.414, CullKey::BACK));
        let state = bias.state();
        assert!(state.depth_write);
        assert_eq!(state.cull, CullKey::BACK);
        assert_eq!(state.write_mask, [0; 4], "no color");
        assert_eq!(state.bias, DepthBiasKey::new(0, -1.414));
        let mut projection: Mat4 = [[0.0; 4]; 4];
        for (at, column) in projection.iter_mut().enumerate() {
            column[at] = 1.0;
        }
        let moved = bias.camera(View { projection, ..View::default() });
        assert_eq!(moved.projection[3][2], -0.002, "a depth at w = 1 moves by the constant");
        assert_eq!(moved.projection[2][2], 1.0);
    }
}
