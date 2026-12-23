//! The rules of [`render_plan`](super::render_plan) that decide a picture: what
//! is drawn, in which order, and with which stencil reference.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_primitive_halo2::{LAST_SORT_LAYER, TRANSPARENT_NODES};
use blam_sim::render::render_view::{View, look_along};
use blam_sim::tag_files::test_kits::documents;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::scale_translation;
use blam_tags::math::real_math::Aabb;

use super::render_frame_ids::{StageId, TargetId};
use super::render_instance::{DrawableTags, Instance, InstanceLighting, InstanceTable, PartChoice, PickId};
use super::render_layer_filter::{Layer, LevelLayers};
use super::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind, SortPlane, SortPoint};
use super::render_plan::{FramePlan, PlannedDraw, PlannedIndices, ResolvedPasses, left_out, linked_halo1_order, plan_on, posed_point};
use super::render_stages::{
    CopyBefore, CopyWhen, DrawOrder, DrawStage, FrameDesc, Halo2TransparentGroup, PassFilter, Select, StageDesc, StageParts, StageView, StippleDraw, StippleMode, TargetRef,
    ViewIndices,
};
use super::render_visibility::{VisibleLevel, VisibleSet};
use super::render_world::{LevelAssets, WorldId, WorldKind, WorldRef};
use super::views::render_view_frame::{ExposureValue, GameView, ViewFrame};
use crate::main::load_pool::LoadPool;
use crate::effects::effect_feed::{EffectStage, EffectStageDraw};
use crate::render::render_sort::SortKey;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState, TargetSetId, VertexLayoutId};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, StencilMode};
use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialSort, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing,
    SortLayer, StorageData, VertexKind, ViewVariant, next_revision,
};

const ENTRY: EntryName = EntryName("plan test");
const OTHER_ENTRY: EntryName = EntryName("plan test, another");

/// A material that only answers, and counts how often it is asked for a pass.
struct TestMaterial {
    revision: u64,
    passes: Vec<(EntryName, PassRef)>,
    facts: EntryFacts,
    sort: MaterialSort,
    reads: Vec<TargetRef>,
    asked: AtomicUsize,
}

impl MaterialPasses for TestMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        self.passes.iter().find(|(name, _)| *name == entry).map(|(_, pass)| Arc::clone(pass))
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        self.facts
    }

    fn bind(&self, _: EntryName, _: &DrawContext<'_>, _: &mut BindingWriter<'_>) {}

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for target in &self.reads {
            visit(&MaterialTexture::frame(*target, SamplerState::point_clamp()), TextureKind::D2);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for (entry, pass) in &self.passes {
            visit(*entry, VertexKind::World, pass);
        }
    }

    fn sort(&self) -> MaterialSort {
        self.sort
    }
}

/// A pass of our own; another `shader` is another pipeline.
fn pass(state: PassState, shader: &str) -> PassRef {
    pass_over(mesh(0, PartKind::Opaque).desc.layout_id(), state, shader)
}

fn pass_over(layout: VertexLayoutId, state: PassState, shader: &str) -> PassRef {
    Arc::new(Pass {
        vertex: ShaderStage::wgsl("plan test", shader, "vs"),
        fragment: None,
        layout,
        interface: None,
        state,
        rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
    })
}

fn facts() -> EntryFacts {
    EntryFacts { sharing: Sharing::Draw, animates: false, variant: ViewVariant(0), copies_frame: None, instanced: false }
}

/// A material that draws in `state` when asked for [`ENTRY`].
fn material(state: PassState) -> TestMaterial {
    material_of(vec![(ENTRY, pass(state, ""))])
}

fn material_of(passes: Vec<(EntryName, PassRef)>) -> TestMaterial {
    TestMaterial { revision: next_revision(), passes, facts: facts(), sort: MaterialSort::default(), reads: Vec::new(), asked: AtomicUsize::new(0) }
}

fn glass() -> TestMaterial {
    material(PassState::blended(BlendKey::alpha()))
}

fn sorted(layer: SortLayer, offset: f32) -> TestMaterial {
    TestMaterial { sort: MaterialSort { layer, offset }, ..glass() }
}

/// A box of one unit about the origin, one part.
fn mesh(material: u32, kind: PartKind) -> MeshEntry {
    let part = MeshPart { kind, ..MeshPart::new(0, 36, MaterialId(material)) };
    let bounds = Aabb { min: [-0.5; 3], max: [0.5; 3] };
    MeshEntry { desc: MeshDesc::new(VertexLayout::plain(), vec![0u8; 24 * 32], vec![0u32; 36], vec![part], bounds) }
}

/// The same box with a part of 3 indices for each of `parts`.
fn mesh_of(parts: Vec<MeshPart>) -> MeshEntry {
    let mut entry = mesh(0, PartKind::Opaque);
    entry.desc.parts = parts.into_iter().zip(0..).map(|(part, at)| MeshPart { index_start: at * 3, index_count: 3, ..part }).collect();
    entry
}

fn part(material: u32, kind: PartKind) -> MeshPart {
    MeshPart { kind, ..MeshPart::new(0, 3, MaterialId(material)) }
}

fn place(mesh: u32, x: f32) -> Instance {
    Instance {
        mesh: MeshId(mesh),
        transform: scale_translation(1.0, [x, 0.0, 0.0]),
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: DrawableTags::INSTANCE,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Instances,
    }
}

fn tagged(tags: DrawableTags, mesh: u32, x: f32) -> Instance {
    Instance { tags, ..place(mesh, x) }
}

fn view(x: f32, forward: [f32; 3]) -> View {
    let position = [x, 0.0, 0.0];
    View { position, forward, view: look_along(position, forward, [0.0, 0.0, 1.0]), size: [256, 144], ..View::default() }
}

/// From the origin along +x.
fn ahead() -> View {
    view(0.0, [1.0, 0.0, 0.0])
}

fn visible(instances: impl IntoIterator<Item = (u32, f32)>) -> VisibleSet {
    let mut set = VisibleSet::default();
    set.instances.extend(instances);
    set
}

/// A small world without objects, culling or files.
struct Level {
    id: WorldId,
    assets: LevelAssets,
    instances: InstanceTable,
    objects: ObjectStates,
}

impl Level {
    fn new(game: GameId, materials: impl IntoIterator<Item = TestMaterial>, meshes: Vec<MeshEntry>, rows: Vec<Instance>) -> Self {
        Self::of(game, materials.into_iter().map(Arc::new), meshes, rows)
    }

    fn of(game: GameId, materials: impl IntoIterator<Item = Arc<TestMaterial>>, meshes: Vec<MeshEntry>, rows: Vec<Instance>) -> Self {
        let mut instances = InstanceTable::from_rows(rows);
        instances.measure(&meshes);
        let assets = LevelAssets {
            game: Some(game),
            kind: WorldKind::Level,
            meshes: Arc::new(meshes),
            materials: materials.into_iter().map(entry).collect(),
            bounds: Aabb { min: [-100.0; 3], max: [100.0; 3] },
            clusters: Arc::default(),
            visibility: None,
            piece_lights: Arc::default(),
            interpolators: Arc::default(),
            origins: Arc::default(),
            stores: None,
        };
        let tags = documents(GameId::Halo3, Vec::new()).tags();
        let objects = ObjectStates::new(Arc::new(LevelObjects::default()), &ObjectClips::new(&tags));
        Self { id: WorldId::next(), assets, instances, objects }
    }

    fn all(&self) -> VisibleSet {
        visible((0..self.instances.len() as u32).map(|slot| (slot, 1.0)))
    }

    fn frame(&self, stages: Vec<StageDesc>, set: VisibleSet) -> ViewFrame {
        ViewFrame {
            world: self.id,
            revision: 0,
            app_frame: 0,
            view: ahead(),
            clock: 0.0,
            time: 0.0,
            dt: 0.0,
            previous: None,
            exposure: ExposureValue { value: 1.0, stops: 0.0, settled: true },
            visible: Arc::new(VisibleLevel { set, clusters: Vec::new(), start: None, outside: false, overflowed: false, walk: None }),
            layers: LevelLayers::ALL_ON,
            game: GameView::Halo3(Box::default()),
            studio_light: None,
            only: None,
            stages: FrameDesc { stages, ..FrameDesc::default() },
        }
    }

    fn plan_of(&self, frame: &ViewFrame, warm: bool, passes: &mut ResolvedPasses, threads: usize) -> FramePlan {
        let world = WorldRef { assets: &self.assets, instances: &self.instances, objects: &self.objects };
        let sets = vec![TargetSetId(0); frame.stages.stages.len()];
        plan_on(world, frame, warm, &sets, passes, &LoadPool::with_threads(threads))
    }

    fn plan(&self, stages: Vec<StageDesc>, set: VisibleSet) -> FramePlan {
        self.plan_of(&self.frame(stages, set), false, &mut ResolvedPasses::new(), 1)
    }

    /// What one stage draws of everything there is.
    fn draws(&self, stage: DrawStage) -> Vec<(u32, u16)> {
        drawn(&self.plan(vec![described(stage)], self.all()), 0)
    }
}

fn entry(material: Arc<TestMaterial>) -> MaterialEntry {
    MaterialEntry { passes: material, origin: None, wants_scope_camera: false }
}

fn described(stage: DrawStage) -> StageDesc {
    StageDesc::draw(StageId::Transparents, stage)
}

fn stage(order: DrawOrder) -> DrawStage {
    DrawStage { select: Select { tags: DrawableTags::ALL, pass: PassFilter::All }, entry: ENTRY, order, ..DrawStage::default() }
}

/// The slots a draw places.
fn slots(plan: &FramePlan, draw: &PlannedDraw) -> Vec<u32> {
    plan.instances[draw.instances.start as usize..draw.instances.end as usize].iter().map(|instance| instance.slot).collect()
}

/// Slot and part of all that a stage draws, in order.
fn drawn(plan: &FramePlan, stage: usize) -> Vec<(u32, u16)> {
    plan.stages[stage].draws.iter().flat_map(|draw| slots(plan, draw).into_iter().map(|slot| (slot, draw.part))).collect()
}

fn drawn_slots(plan: &FramePlan, stage: usize) -> Vec<u32> {
    drawn(plan, stage).into_iter().map(|(slot, _)| slot).collect()
}

/// Slot, stencil reference of all that a stage draws, in order.
fn references(plan: &FramePlan, stage: usize) -> Vec<(u32, Option<u32>)> {
    plan.stages[stage].draws.iter().flat_map(|draw| slots(plan, draw).into_iter().map(|slot| (slot, draw.stencil))).collect()
}

#[test]
fn transparents_draw_by_layer_then_far_to_near() {
    let level = |instanced| {
        let of = |layer| TestMaterial { facts: EntryFacts { instanced, ..facts() }, ..sorted(layer, 0.0) };
        let mut farther = mesh(0, PartKind::Transparent);
        farther.desc.parts[0].sort = Some(SortPoint { position: [0.0; 3], farther: 100.0, plane: None });
        let meshes = vec![mesh(0, PartKind::Transparent), farther, mesh(1, PartKind::Transparent)];
        let rows = vec![place(0, 10.0), place(0, 30.0), place(1, 20.0), place(2, 5.0), place(0, 40.0)];
        Level::new(GameId::Halo3, [of(SortLayer::NORMAL), of(SortLayer::PRE)], meshes, rows)
    };
    for (instanced, sizes) in [(false, vec![1; 5]), (true, vec![1, 1, 3])] {
        let level = level(instanced);
        let plan = level.plan(vec![described(stage(DrawOrder::BackToFront))], level.all());
        assert_eq!(drawn_slots(&plan, 0), [3, 2, 4, 1, 0]);
        assert_eq!(plan.stages[0].draws.iter().map(|draw| draw.instances.len()).collect::<Vec<_>>(), sizes, "only neighbors of our own shaders merge");
    }
}

/// The controls: a placed object, and another thing of the sky (its patchy
/// fog), sort by their distance.
#[test]
fn a_sky_objects_parts_sort_behind_the_rest() {
    let sky = DrawableTags::SKY;
    for (tags, order) in [
        (sky.union(DrawableTags::OBJECT), [(0, 0), (1, 0)]),
        (DrawableTags::OBJECT, [(1, 0), (0, 0)]),
        (sky.union(DrawableTags::PATCHY_FOG), [(1, 0), (0, 0)]),
    ] {
        let level = Level::new(GameId::Halo3, [glass()], vec![mesh(0, PartKind::Transparent)], vec![tagged(tags, 0, 10.0), place(0, 50.0)]);
        let mut frame = level.frame(vec![described(stage(DrawOrder::BackToFront))], level.all());
        if tags.intersects(DrawableTags::PATCHY_FOG) {
            let inactive = level.plan_of(&frame, false, &mut ResolvedPasses::new(), 1);
            assert_eq!(drawn(&inactive, 0), [(1, 0)]);
            let GameView::Halo3(game) = &mut frame.game else { unreachable!() };
            game.patchy.sort = Some(SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: -10.0 });
        }
        let plan = level.plan_of(&frame, false, &mut ResolvedPasses::new(), 1);
        assert_eq!(drawn(&plan, 0), order, "{tags:?}");
    }
}

#[test]
fn a_sky_with_object_vertices_is_only_in_the_sky_sort_when_present() {
    for game in [GameId::Halo3, GameId::Halo3Odst] {
        let sky = tagged(DrawableTags::SKY.union(DrawableTags::OBJECT), 0, 8.0);
        let object = tagged(DrawableTags::OBJECT, 0, 4.0);
        let level = Level::new(game, [glass()], vec![mesh(0, PartKind::Transparent)], vec![sky, object]);
        let select = |id, tags| {
            let mut draw = stage(DrawOrder::BackToFront);
            draw.select.tags = tags;
            StageDesc::draw(id, draw)
        };
        let sky = select(StageId::SkyTransparents, DrawableTags::SKY);
        let scene = select(StageId::Transparents, DrawableTags::OBJECT);
        let plan = level.plan(vec![sky, scene], level.all());
        assert_eq!(drawn_slots(&plan, 0), [0]);
        assert_eq!(drawn_slots(&plan, 1), [1]);
    }
}

#[test]
fn patchy_fog_warms_only_after_its_sheets_are_available() {
    let fog = tagged(DrawableTags::SKY.union(DrawableTags::PATCHY_FOG), 0, 10.0);
    let level = Level::new(GameId::Halo2Amp, [glass()], vec![mesh(0, PartKind::Transparent)], vec![fog]);
    let sky = StageDesc::draw(StageId::SkyTransparents, stage(DrawOrder::BackToFront));
    let mut frame = level.frame(vec![sky, described(stage(DrawOrder::BackToFront))], level.all());
    frame.game = GameView::Halo4(Box::default());
    let warm = level.plan_of(&frame, true, &mut ResolvedPasses::new(), 1);
    assert!(drawn(&warm, 0).is_empty());
    assert_eq!(drawn(&warm, 1), [(0, 0)]);
}

/// 010_jungle's waterfall pool and its splash: a sheet below the eye in two
/// parts, each with its plane, and an emitter (a point) above it whose distance
/// lies between theirs. The planes put the emitter after the whole sheet, as it
/// lies on the eye's side of it; by distance alone the near part covers it.
#[test]
fn plane_parts_sort_about_their_planes_with_the_particles() {
    let order = |planes: bool, emitter: f32| {
        let point = |position, plane| {
            let mut mesh = mesh(0, PartKind::Transparent);
            mesh.desc.parts[0].sort = Some(SortPoint { position, farther: 0.0, plane });
            mesh
        };
        let sheet = |position, d| point(position, planes.then_some(SortPlane { plane: [0.0, 0.0, 1.0, d], radius: 1.0 }));
        let meshes = vec![sheet([4.0, 0.0, -2.0], -2.0), sheet([8.0, 0.0, 0.0], 0.0), point([6.0, 0.0, emitter], None)];
        let far = Instance { transform: scale_translation(1.0, [0.0, 0.0, -2.0]), ..place(1, 0.0) };
        Level::new(GameId::Halo3, [glass()], meshes, vec![place(0, 0.0), far, place(2, 0.0)]).draws(stage(DrawOrder::BackToFront))
    };
    assert_eq!(order(true, -1.0), [(1, 0), (0, 0), (2, 0)], "above the sheet: after all of it");
    assert_eq!(order(false, -1.0), [(1, 0), (2, 0), (0, 0)], "the control: by distance");
    assert_eq!(order(true, -3.0), [(2, 0), (1, 0), (0, 0)], "below the sheet: before it");
}

/// The game sorts by distance and then exchanges only the listed parts of one
/// model among their own places.
#[test]
fn a_models_region_order_moves_nothing_else() {
    let at = |x: f32, sort_region| MeshPart {
        sort: Some(SortPoint { position: [x, 0.0, 0.0], farther: 0.0, plane: None }),
        sort_region,
        ..part(0, PartKind::Transparent)
    };
    let model = mesh_of(vec![at(30.0, 2), at(15.0, 0), at(10.0, 1)]);
    let level = Level::new(GameId::HaloReach, [glass()], vec![model, mesh(0, PartKind::Transparent)], vec![place(0, 0.0), place(1, 20.0)]);
    assert_eq!(level.draws(stage(DrawOrder::BackToFront)), [(0, 2), (1, 0), (0, 1), (0, 0)]);
}

#[test]
fn a_posed_part_sorts_from_its_node() {
    let row = |x: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let pose = [row(5.0), row(9.0)].concat();
    let sorts = |game, nodes: &[u16]| posed_point(Some(game), nodes, Some(&pose), [1.0, 2.0, 3.0]);
    assert_eq!(sorts(GameId::Halo3, &[1, 0]), [10.0, 2.0, 3.0], "the mesh's first node");
    assert_eq!(sorts(GameId::Halo2, &[1, 0]), [6.0, 2.0, 3.0], "a skinned section of Halo 2: node 0");
    assert_eq!(sorts(GameId::Halo2, &[1]), [10.0, 2.0, 3.0]);
    assert_eq!(sorts(GameId::HaloCe, &[1, 0]), [1.0, 2.0, 3.0], "Halo CE: where it rests");
    assert_eq!(posed_point(Some(GameId::Halo3), &[1], None, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0], "no pose");
}

/// Passes over one surface are one node of the list, a node with a plane sorts
/// by the side things lie on, an effect's node takes the last layer, and what
/// is queued past the end is lost.
#[test]
fn halo_2s_transparents_sort_a_part_at_a_time_by_its_plane() {
    let own = || sorted(SortLayer(LAST_SORT_LAYER), 0.0);
    // The pane's plane stands at 10, its center at 15.
    let mut pane = mesh(0, PartKind::Transparent);
    pane.desc.parts[0].sort =
        Some(SortPoint { position: [5.0, 0.0, 0.0], farther: 0.0, plane: Some(SortPlane { plane: [1.0, 0.0, 0.0, 0.0], radius: 0.0 }) });
    let second = MeshPart { material: MaterialId(1), ..pane.desc.parts[0].clone() };
    pane.desc.parts.push(second);
    let meshes = || vec![pane.clone(), mesh(2, PartKind::Transparent), mesh(3, PartKind::Transparent)];
    let rows = vec![place(0, 10.0), place(1, 12.0), tagged(DrawableTags::PARTICLES, 2, 1.0)];
    let level = Level::new(GameId::Halo2, [own(), own(), own(), glass()], meshes(), rows);
    assert_eq!(level.draws(stage(DrawOrder::Halo2Transparents)), [(1, 0), (0, 0), (0, 1), (2, 0)]);
    assert_eq!(level.draws(stage(DrawOrder::BackToFront)), [(2, 0), (0, 0), (0, 1), (1, 0)], "the control: the common order");

    let rows = (0..=TRANSPARENT_NODES).map(|at| place(1, 1.0 + at as f32)).collect();
    let full = Level::new(GameId::Halo2, [own(), own(), own(), glass()], meshes(), rows).draws(stage(DrawOrder::Halo2Transparents));
    assert_eq!(full.len(), TRANSPARENT_NODES);
    assert_eq!(full[0], (TRANSPARENT_NODES as u32 - 1, 0), "the farthest of those kept");
}

/// Halo CE's waters draw in the order the game's own sort leaves them, whatever
/// their depths: the glass sorted in the same list changes it, and so does
/// whether the structure or an object brings that glass. A surface's passes
/// stay together.
#[test]
fn halo_ces_waters_sort_in_one_list_with_what_draws_after_them() {
    const WATER: u32 = 0;
    const GLASS: u32 = 1;
    const DECAL: u32 = 2;
    const BEFORE_WATER: u32 = 3;
    let structure = DrawableTags::STRUCTURE.union(DrawableTags::WATER);
    let drawn = |placed: &[(u32, DrawableTags, f32)]| {
        let slot = |entry, layer| TestMaterial {
            sort: MaterialSort { layer, offset: 0.0 },
            ..material_of(vec![(entry, pass(PassState::blended(BlendKey::alpha()), ""))])
        };
        let materials = [
            slot(ENTRY, SortLayer(1)),
            slot(ENTRY, SortLayer(1)),
            slot(OTHER_ENTRY, SortLayer::NORMAL),
            slot(EntryName("ce structure immediate"), SortLayer::NORMAL),
            slot(ENTRY, SortLayer(0)),
        ];
        let mut water = mesh(0, PartKind::Transparent);
        let second = MeshPart { material: MaterialId(1), ..water.desc.parts[0].clone() };
        water.desc.parts.push(second);
        let meshes = vec![water, mesh(2, PartKind::Transparent), mesh(3, PartKind::Transparent), mesh(4, PartKind::Transparent)];
        let rows = placed.iter().map(|&(mesh, tags, x)| tagged(tags, mesh, x)).collect();
        Level::new(GameId::HaloCe, materials, meshes, rows).draws(stage(DrawOrder::BackToFront))
    };
    let swapped = [(1, 0), (1, 1), (0, 0), (0, 1)];
    for (first, second) in [(10.0, 20.0), (20.0, 10.0)] {
        let waters = [(WATER, structure, first), (WATER, structure, second)];
        assert_eq!(drawn(&waters), swapped, "two waters alone change places");
        let with = |mesh, tags| drawn(&[waters[0], waters[1], (mesh, tags, 5.0)]);
        assert_eq!(with(GLASS, structure), swapped, "glass the structure brings is last already");
        assert_eq!(with(GLASS, DrawableTags::OBJECT), [(0, 0), (0, 1), (1, 0), (1, 1)], "an object's comes first and changes places too");
        assert_eq!(with(DECAL, DrawableTags::OBJECT), swapped, "a decal is never in the list");
        assert_eq!(with(BEFORE_WATER, structure), [(2, 0), (1, 0), (1, 1), (0, 0), (0, 1)]);
    }
}

/// Reach walks each cluster's instances and then its structure, objects before
/// all: an instance goes with the structure that follows it in the list, and
/// nothing is regrouped by pipeline.
#[test]
fn the_cluster_walk_keeps_the_order_of_the_list() {
    let structure = |material, cluster| Instance { cluster: Some((0, cluster)), ..tagged(DrawableTags::STRUCTURE, material, 0.0) };
    let instance = |material| Instance { cluster: Some((0, 5)), ..place(material, 0.0) };
    let rows = vec![
        instance(0),
        instance(1),
        instance(0),
        structure(1, 1),
        instance(0),
        structure(0, 0),
        tagged(DrawableTags::DECAL, 0, 0.0),
        tagged(DrawableTags::OBJECT, 1, 0.0),
    ];
    let materials = [material_of(vec![(ENTRY, pass(PassState::opaque(), "a"))]), material_of(vec![(ENTRY, pass(PassState::opaque(), "b"))])];
    let level = Level::new(GameId::HaloReach, materials, vec![mesh(0, PartKind::Opaque), mesh(1, PartKind::Opaque)], rows);
    let order = |order| level.draws(stage(order)).into_iter().map(|(slot, _)| slot).collect::<Vec<_>>();
    assert_eq!(order(DrawOrder::ClusterTwoPass), [7, 0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(order(DrawOrder::StateSorted), [0, 2, 4, 5, 6, 1, 3, 7], "the control");
}

/// Halo 4's two queues beside the sorted list: structure, objects, sky, each as
/// submitted, with one room for all, which a part without a pass takes up too.
#[test]
fn shadow_policy_queues_keep_the_submission_order() {
    let kind = PartKind::ShadowedTransparent;
    let mut rows: Vec<Instance> = (0..7).map(|_| tagged(DrawableTags::STRUCTURE, 0, 4.0)).collect();
    rows[0].tags = DrawableTags::OBJECT;
    rows[1].mesh = MeshId(1);
    rows[6].tags = DrawableTags::SKY;
    let without = material_of(vec![(OTHER_ENTRY, pass(PassState::opaque(), ""))]);
    let level = Level::new(GameId::Halo4, [glass(), without], vec![mesh(0, kind), mesh(1, kind)], rows);
    let queue = |slots: &[u32]| {
        let select = Select { tags: DrawableTags::ALL, pass: PassFilter::Only(kind) };
        let stage = DrawStage { select, ..stage(DrawOrder::ShadowedTransparents { capacity: 4 }) };
        drawn_slots(&level.plan(vec![described(stage)], visible(slots.iter().map(|&slot| (slot, 1.0)))), 0)
    };
    assert_eq!(queue(&[0, 1, 2, 3, 4, 5, 6]), [2, 3, 4], "the structure fills it");
    assert_eq!(queue(&[6, 0, 1, 2, 3]), [2, 3, 0], "the object takes the last place");
    assert_eq!(queue(&[6, 0, 3, 2]), [3, 2, 0, 6]);
    let select = Select { tags: DrawableTags::ALL, pass: PassFilter::Only(kind) };
    let draw = DrawStage { select, ..stage(DrawOrder::ShadowedTransparents { capacity: 4 }) };
    let frame = level.frame(vec![described(draw)], level.all());
    let warm = level.plan_of(&frame, true, &mut ResolvedPasses::new(), 1);
    assert_eq!(drawn_slots(&warm, 0), [0, 2, 3, 4, 5, 6]);
}

#[test]
fn a_shorter_vertex_binding_cannot_cover_another_mesh_at_the_same_offset() {
    let full = mesh(0, PartKind::Opaque).desc;
    let mut first = full.clone();
    assert!(super::render_plan::same_vertices(&first, &full));
    first.vertices.len /= 2;
    assert!(!super::render_plan::same_vertices(&first, &full));
}

/// Batches keep the order in which the list first needs their pipelines; inside
/// one, solid surfaces go near to far and blended ones stay as listed.
#[test]
fn state_sorting_moves_only_solid_instances_of_one_batch() {
    let order = |state: PassState| {
        let of = |shader| material_of(vec![(ENTRY, pass(state.clone(), shader))]);
        let rows = vec![place(1, 5.0), place(0, 30.0), place(1, 40.0), place(0, 10.0), place(0, 10.0)];
        let level = Level::new(GameId::Halo2, [of("a"), of("b")], vec![mesh(0, PartKind::Opaque), mesh(1, PartKind::Opaque)], rows);
        level.draws(stage(DrawOrder::StateSorted)).into_iter().map(|(slot, _)| slot).collect::<Vec<_>>()
    };
    assert_eq!(order(PassState::opaque()), [0, 2, 3, 4, 1]);
    assert_eq!(order(PassState::blended(BlendKey::alpha())), [0, 2, 1, 3, 4]);
}

#[test]
fn a_stage_with_its_own_view_orders_and_selects_by_it() {
    let level = Level::new(GameId::Halo3, [glass()], vec![mesh(0, PartKind::Transparent)], vec![place(0, 10.0), place(0, 20.0), place(0, 30.0)]);
    let order = |view: Option<StageView>| {
        let stage = StageDesc { view: view.map(Arc::new), ..described(stage(DrawOrder::BackToFront)) };
        drawn_slots(&level.plan(vec![stage], level.all()), 0)
    };
    assert_eq!(order(None), [2, 1, 0], "the frame's, from 0 along +x");
    let back = |visible| Some(StageView { view: view(40.0, [-1.0, 0.0, 0.0]), visible, viewport: None });
    assert_eq!(order(back(None)), [0, 1, 2], "its own, from 40 along -x");
    assert_eq!(order(back(Some(visible([(1, 1.0)])))), [1], "its own instances");
}

#[test]
fn selection_filters_by_tag_part_kind_entry_and_layout() {
    let foreign = pass_over(VertexLayoutId(u32::MAX), PassState::opaque(), "");
    let materials = [
        material(PassState::opaque()),
        material_of(vec![(OTHER_ENTRY, pass(PassState::opaque(), ""))]),
        material_of(vec![(ENTRY, foreign)]),
    ];
    let parts = vec![part(0, PartKind::Opaque), part(0, PartKind::Transparent), part(1, PartKind::Opaque), part(2, PartKind::Opaque)];
    let rows = vec![place(0, 1.0), tagged(DrawableTags::SKY, 0, 1.0)];
    let level = Level::new(GameId::Halo3, materials, vec![mesh_of(parts)], rows);
    let select = |tags, pass| level.draws(DrawStage { select: Select { tags, pass }, ..stage(DrawOrder::AsListed) });
    assert_eq!(select(DrawableTags::ALL, PassFilter::All), [(0, 0), (0, 1), (1, 0), (1, 1)]);
    assert_eq!(select(DrawableTags::SKY, PassFilter::Opaque), [(1, 0)]);
    assert_eq!(select(DrawableTags::INSTANCE, PassFilter::Transparent), [(0, 1)]);
}

/// The stage's part list wins over the view's, that over the instance's own.
#[test]
fn part_choices_come_from_the_nearest_list() {
    let mut rows: Vec<Instance> = (0..4).map(|_| place(0, 1.0)).collect();
    rows.iter_mut().for_each(|row| row.parts = PartChoice::Some(Arc::from([2])));
    let level = Level::new(GameId::Halo3, [material(PassState::opaque())], vec![mesh_of(vec![part(0, PartKind::Opaque); 3])], rows);
    let mut set = level.all();
    set.parts.push((1, Arc::from([1])));
    set.parts.push((2, Arc::from([1])));
    let parts = StageParts(vec![(2, Arc::from([0])), (3, Arc::from([]))]);
    let stage = DrawStage { parts: Some(Arc::new(parts)), ..stage(DrawOrder::AsListed) };
    assert_eq!(drawn(&level.plan(vec![described(stage)], set), 0), [(0, 2), (1, 1), (2, 0)]);
}

/// "Only draw selected items" leaves the structure and the sky.
#[test]
fn only_the_selected_objects_stay() {
    let object = |tags| Instance { object: Some(ObjectIndex(0)), ..tagged(tags, 0, 0.0) };
    let sky = DrawableTags::SKY.union(DrawableTags::OBJECT);
    let only: &[u32] = &[2, 5];
    assert!(!left_out(Some(only), &object(DrawableTags::OBJECT), 5));
    assert!(left_out(Some(only), &object(DrawableTags::OBJECT), 3));
    assert!(!left_out(Some(only), &object(sky), 3));
    assert!(!left_out(Some(only), &place(0, 0.0), 3));
    assert!(!left_out(None, &object(DrawableTags::OBJECT), 3));
}

/// By slot: whole, half a byte, two halves, one and a half bytes.
const FADES: [(u32, f32); 5] = [(0, 1.0), (1, 0.5 / 255.0), (2, 0.5), (3, 0.5), (4, 1.5 / 255.0)];

#[test]
fn a_draw_that_tests_its_fade_takes_its_level_and_skips_byte_zero() {
    let drawn = |state: PassState, depth_read_only| {
        let rows = (0..5).map(|_| place(0, 4.0)).collect();
        let level = Level::new(GameId::Halo3, [material(state)], vec![mesh(0, PartKind::Opaque)], rows);
        let stage = StageDesc { stencil_reference: 0x20, depth_read_only, ..described(stage(DrawOrder::StateSorted)) };
        references(&level.plan(vec![stage], visible(FADES)), 0)
    };
    let tests = PassState { stencil: StencilMode::Halo3.key(), ..PassState::opaque() };
    for read_only in [false, true] {
        assert_eq!(drawn(tests.clone(), read_only), [(0, Some(0x3F)), (2, Some(0x2F)), (3, Some(0x2F)), (4, Some(0x20))]);
    }
    assert_eq!(drawn(PassState::opaque(), false), [0, 1, 2, 3, 4].map(|slot| (slot, None)), "no other draw is dropped by its fade");
}

/// A Halo 4 or H2AMP object dissolves in every pass that draws it in mode 16; a
/// placed instance beside it draws whole unless the stage lists its byte.
#[test]
fn a_halo_4_object_draws_under_its_own_fade_byte() {
    let mut rows: Vec<Instance> = (0..5).map(|_| tagged(DrawableTags::OBJECT, 0, 4.0)).collect();
    rows.push(place(0, 4.0));
    let state = PassState { stencil: StencilMode::Halo4(16).key(), ..PassState::opaque() };
    let level = Level::new(GameId::Halo4, [material(state)], vec![mesh(0, PartKind::Opaque)], rows);
    let set = || visible(FADES.into_iter().chain([(5, 0.5)]));
    let drawn = |reference, stipple| {
        let stage = StageDesc { stencil_reference: reference, ..described(DrawStage { stipple, ..stage(DrawOrder::StateSorted) }) };
        references(&level.plan(vec![stage], set()), 0)
    };
    assert_eq!(drawn(0x0F, None), [(0, None), (2, Some(7)), (3, Some(7)), (4, Some(0)), (5, None)]);
    let listed = StippleDraw { mode: StippleMode::Halo4 { inverted: false }, bytes: Arc::from([(5, 0x30)]) };
    assert_eq!(drawn(0x2F, Some(listed)), [(0, None), (2, Some(0x27)), (3, Some(0x27)), (4, Some(0x20)), (5, Some(0x23))]);
}

/// Reach's levels are 0 to 4. A placed instance draws with its level alone, an
/// object with the stage's bits, a see-through part without a pattern.
#[test]
fn a_reach_fade_takes_the_pattern_in_place() {
    let rows = vec![place(0, 1.0), place(0, 1.0), place(0, 1.0), place(0, 1.0), tagged(DrawableTags::OBJECT, 0, 1.0)];
    let parts = vec![part(0, PartKind::Opaque), part(0, PartKind::Transparent)];
    let level = Level::new(GameId::HaloReach, [material(PassState::opaque())], vec![mesh_of(parts)], rows);
    let bytes = Arc::from([(0, 0), (1, 128), (2, 255), (4, 128)]);
    let stage = DrawStage { stipple: Some(StippleDraw { mode: StippleMode::Reach { inverted: false }, bytes }), ..stage(DrawOrder::AsListed) };
    let plan = level.plan(vec![StageDesc { stencil_reference: 0x20, ..described(stage) }], level.all());
    let pattern = StencilMode::Reach(16).key();
    let drawn: Vec<_> =
        plan.stages[0].draws.iter().map(|draw| (slots(&plan, draw)[0], draw.part, draw.stencil, draw.pass.key.state.stencil == pattern)).collect();
    let whole = |slot, part| (slot, part, None, false);
    assert_eq!(drawn, [
        (1, 0, Some(2), true),
        whole(1, 1),
        (2, 0, Some(4), true),
        whole(2, 1),
        whole(3, 0),
        whole(3, 1),
        (4, 0, Some(0x22), true),
        whole(4, 1),
    ]);
}

/// ODST: a colorless draw that covers the same pixels, then the part's own,
/// neighbors, or neither.
#[test]
fn an_odst_pair_is_two_neighbors_or_nothing() {
    let materials = [
        material_of(vec![(ENTRY, pass(PassState::opaque(), "own")), (STIPPLE, pass(PassState::default(), "stipple"))]),
        material(PassState::opaque()),
    ];
    let rows = vec![place(0, 1.0), place(0, 1.0), place(0, 1.0), place(0, 1.0), place(1, 1.0)];
    let level = Level::new(GameId::Halo3Odst, materials, vec![mesh(0, PartKind::Opaque), mesh(1, PartKind::Opaque)], rows);
    let bytes = Arc::from([(0, 100), (1, 0), (2, 255), (3, 100), (4, 100)]);
    let stage = DrawStage { stipple: Some(StippleDraw { mode: StippleMode::OdstPairs, bytes }), ..stage(DrawOrder::AsListed) };
    let plan = level.plan(vec![StageDesc { stencil_reference: 0x20, ..described(stage) }], level.all());
    assert_eq!(references(&plan, 0), [(0, Some(1)), (0, Some(0x20)), (2, None), (3, Some(1)), (3, Some(0x20))]);
    let [marks, draws, ..] = &plan.stages[0].draws[..] else { panic!("a pair") };
    assert_eq!(marks.instances, draws.instances);
    let own = PassState { stencil: StencilMode::Odst(OdstStencilMode::ObjectStipple).key(), ..PassState::opaque() };
    assert_eq!(draws.pass.key.state, own);
    let mark = StencilMode::Odst(OdstStencilMode::StipplePrePass).key();
    assert_eq!(marks.pass.key.state, PassState { stencil: mark, write_mask: [0; 4], ..own }, "only the color writes are off");
}

#[test]
fn read_only_stages_draw_without_depth_writes() {
    let level = Level::new(GameId::Halo3, [material(PassState::opaque())], vec![mesh(0, PartKind::Opaque)], vec![place(0, 1.0)]);
    let writes = |depth_read_only| {
        let stage = StageDesc { depth_read_only, ..described(stage(DrawOrder::StateSorted)) };
        level.plan(vec![stage], level.all()).stages[0].draws[0].pass.key.state.depth_write
    };
    assert!(writes(false) && !writes(true));
}

/// Halo 2 copies the picture before each ripple, before each camouflaged object
/// and once for the refraction of water.
#[test]
fn copies_go_before_the_draws_that_read_them() {
    let copies = |when| {
        let material = TestMaterial { facts: EntryFacts { copies_frame: when, ..facts() }, ..glass() };
        let mesh = mesh_of(vec![part(0, PartKind::Transparent); 2]);
        let level = Level::new(GameId::Halo2, [material], vec![mesh], vec![place(0, 1.0), place(0, 1.0)]);
        let copy = |when| CopyBefore { from: TargetRef::Hdr, to: TargetRef::Frame(TargetId::Behind), when };
        let copy_before = vec![copy(CopyWhen::EachDraw), copy(CopyWhen::EachGroup), copy(CopyWhen::Once)];
        let plan = level.plan(vec![described(DrawStage { copy_before, ..stage(DrawOrder::AsListed) })], level.all());
        plan.stages[0].draws.iter().map(|draw| draw.copy_before).collect::<Vec<_>>()
    };
    assert_eq!(copies(None), [0, 0, 0, 0]);
    assert_eq!(copies(Some(CopyWhen::EachDraw)), [0b001; 4]);
    assert_eq!(copies(Some(CopyWhen::EachGroup)), [0b010, 0, 0b010, 0]);
    assert_eq!(copies(Some(CopyWhen::Once)), [0b100, 0, 0, 0]);
}

#[test]
fn halo2_groups_split_an_ordered_list_without_restarting_once_copies() {
    let material = TestMaterial { facts: EntryFacts { copies_frame: Some(CopyWhen::Once), ..facts() }, ..glass() };
    let particle = |depth| Instance { tags: DrawableTags::PARTICLES, ..place(0, depth) };
    let level = Level::new(GameId::Halo2, [material], vec![mesh(0, PartKind::Transparent)], vec![particle(7.0), particle(2.0)]);
    let group = Halo2TransparentGroup { center: [4.0, 0.0, 0.0], stages: vec![StageDesc::clear(StageId::Hologram)] };
    let copy = CopyBefore { from: TargetRef::Ldr, to: TargetRef::Frame(TargetId::SecondCopy), when: CopyWhen::Once };
    let sorted = DrawStage { halo2_groups: Arc::from([group]), copy_before: vec![copy], ..stage(DrawOrder::Halo2Transparents) };
    let plan = level.plan(vec![described(sorted)], level.all());
    assert_eq!(drawn_slots(&plan, 0), [0, 1]);
    assert_eq!(plan.stages[0].groups, [(1, 0)]);
    assert_eq!(plan.stages[0].draws.iter().map(|draw| draw.copy_before).collect::<Vec<_>>(), [1, 0]);
}

#[test]
fn two_live_effect_ranges_on_one_instance_sort_independently_of_the_mesh() {
    let geometry = place(0, 4.0);
    let effect = Instance { parts: PartChoice::None, ..place(0, 1.0) };
    let level = Level::new(GameId::Halo3, [glass()], vec![mesh(0, PartKind::Transparent)], vec![geometry, effect]);
    let view = ahead();
    let sort = |depth| Some(SortKey::new(&view, &MaterialSort::default(), 0, [depth, 0.0, 0.0]));
    let effect = EffectStage::new(
        vec![EffectStageDraw::new(1, 0..3, sort(2.0)), EffectStageDraw::new(1, 3..6, sort(7.0)), EffectStageDraw::new(1, 6..6, sort(6.0))],
        vec![10, 11, 12, 20, 21, 22],
        StorageData::new(Arc::from([0u8; 4])),
        Arc::default(),
        &view,
    );
    let original = effect.indices.as_ptr();
    let stage = described(DrawStage { effects: vec![Arc::new(effect)], ..stage(DrawOrder::BackToFront) });
    let plan = level.plan(vec![stage], level.all());
    assert_eq!(drawn_slots(&plan, 0), [1, 0, 1]);
    assert_eq!(plan.indices.flatten(), [10, 11, 12, 20, 21, 22]);
    assert_eq!(plan.indices.parts().next().unwrap().as_ptr(), original);
    assert_eq!(plan.indices.source_bytes(), [0, 24, 0]);
    assert_eq!(plan.stages[0].draws[0].indices, PlannedIndices::Frame(3..6));
    assert_eq!(plan.stages[0].draws[2].indices, PlannedIndices::Frame(0..3));
}

#[test]
fn ce_next_link_draws_its_destination_before_the_source_at_either_encounter() {
    use super::render_mesh::CePartLink;
    use super::render_plan::Owner;
    let core = CePartLink { region: 0, permutation: 0, geometry: 0, part: 3, next: None };
    let luminous = CePartLink { part: 2, next: Some(3), ..core };
    let parts = [(1, luminous), (1, core), (2, core), (1, luminous)];
    let sorted = |order| linked_halo1_order(order, |at| Some((Owner::Object(parts[at].0), parts[at].1)));
    assert_eq!(sorted(vec![0, 2, 1, 3]), [1, 0, 3, 2]);
    assert_eq!(sorted(vec![1, 2, 0, 3]), [1, 0, 3, 2]);
    assert_eq!(sorted(vec![3, 2, 0, 1]), [1, 3, 0, 2]);
    assert_eq!(sorted(vec![0, 2]), [0, 2], "another emission's core is no partner");
    assert_eq!(sorted(vec![0, 1, 2]), [1, 0, 2], "an omitted pass remains omitted");
    let order: Vec<_> = (0..33).collect();
    let capped = linked_halo1_order(order.clone(), |at| {
        Some((Owner::Slot(0), CePartLink { part: at as u16, next: (at == 0).then_some(32), ..core }))
    });
    assert_eq!(capped, order, "the 33rd part cannot join a chain");
}

/// The runs of Halo CE's structure stand for the whole structure, one after the
/// other is one draw, and stages of one view share its index list.
#[test]
fn a_views_runs_join_into_one_draw() {
    let shared = TestMaterial { facts: EntryFacts { sharing: Sharing::Stage, ..facts() }, ..material(PassState::opaque()) };
    let rows = vec![tagged(DrawableTags::STRUCTURE, 0, 0.0)];
    let level = Level::new(GameId::HaloCe, [shared], vec![mesh_of(vec![part(0, PartKind::Opaque); 3])], rows);
    let planned = |runs: Vec<(u32, u16, Range<u32>)>| {
        let indices = Arc::new(ViewIndices { indices: (100..112).collect(), runs, revision: 0 });
        let stage = || described(DrawStage { indices: Some(Arc::clone(&indices)), ..stage(DrawOrder::StateSorted) });
        let plan = level.plan(vec![stage(), stage()], level.all());
        let ranges: Vec<Vec<_>> = plan.stages.iter().map(|stage| stage.draws.iter().map(|draw| draw.indices.clone()).collect()).collect();
        (ranges, plan.indices.flatten())
    };
    let one = |range| vec![PlannedIndices::Frame(range)];
    assert_eq!(planned(vec![(0, 0, 0..3), (0, 1, 3..6)]), (vec![one(0..6), one(0..6)], (100..112).collect::<Vec<u32>>()));
    let pieces = [100u32, 101, 102, 109, 110, 111];
    assert_eq!(planned(vec![(0, 0, 0..3), (0, 1, 4..4), (0, 2, 9..12)]), (vec![one(0..6), one(6..12)], [pieces, pieces].concat()));
}

/// What a material said stands until another takes its place.
#[test]
fn a_material_is_asked_once_until_it_changes() {
    let first = Arc::new(material(PassState::opaque()));
    let mut level = Level::of(GameId::Halo3, [Arc::clone(&first)], vec![mesh(0, PartKind::Opaque)], vec![place(0, 1.0), place(0, 2.0)]);
    let mut passes = ResolvedPasses::new();
    let mut plan = |level: &Level| {
        let frame = level.frame(vec![described(stage(DrawOrder::StateSorted))], level.all());
        level.plan_of(&frame, false, &mut passes, 1).stages[0].draws.iter().map(|draw| draw.pass.key.state.depth_write).collect::<Vec<_>>()
    };
    assert_eq!(plan(&level), [true, true]);
    assert_eq!(plan(&level), [true, true]);
    assert_eq!(first.asked.load(Ordering::Relaxed), 1);
    level.assets.materials[0] = entry(Arc::new(glass()));
    assert_eq!(plan(&level), [false, false]);
}

/// A loading frame asks for the pass of a fade before anything fades, and for
/// what draws nothing at the moment.
#[test]
fn a_loading_frame_asks_for_the_fades_too() {
    let level = Level::new(GameId::HaloReach, [material(PassState::opaque())], vec![mesh(0, PartKind::Opaque)], vec![place(0, 1.0)]);
    let stipple = Some(StippleDraw { mode: StippleMode::Reach { inverted: false }, bytes: Arc::from([(0, 0)]) });
    let frame = level.frame(vec![described(DrawStage { stipple, ..stage(DrawOrder::StateSorted) })], level.all());
    let stencils = |warm| {
        let plan = level.plan_of(&frame, warm, &mut ResolvedPasses::new(), 1);
        plan.stages[0].draws.iter().map(|draw| draw.pass.key.state.stencil).collect::<Vec<_>>()
    };
    assert_eq!(stencils(true), [PassState::opaque().stencil, StencilMode::Reach(16).key()]);
    assert!(stencils(false).is_empty());
}

#[test]
fn the_graph_learns_what_the_materials_sample() {
    let behind = TargetRef::Frame(TargetId::Behind);
    let samples = TestMaterial { reads: vec![behind, TargetRef::Depth, behind], ..glass() };
    let level = Level::new(GameId::Halo2, [samples], vec![mesh(0, PartKind::Transparent)], vec![place(0, 1.0)]);
    let nothing = DrawStage { entry: OTHER_ENTRY, ..stage(DrawOrder::AsListed) };
    let frame = level.frame(vec![described(stage(DrawOrder::AsListed)), described(nothing)], level.all());
    let planned = level.plan_of(&frame, false, &mut ResolvedPasses::new(), 1).reads(&frame.stages);
    assert_eq!(planned.reads, [vec![behind], Vec::new()]);
    assert_eq!(planned.empty, [false, true]);
}

#[test]
fn the_graph_keeps_frame_textures_supplied_by_live_overrides() {
    use super::render_stages::{DrawOverrides, TextureSlot};
    let level = Level::new(GameId::Halo4, [glass()], vec![mesh(0, PartKind::Transparent)], vec![place(0, 1.0)]);
    let target = TargetRef::Frame(TargetId::Composited);
    let mut draw = stage(DrawOrder::AsListed);
    let texture = |id| MaterialTexture::frame(id, SamplerState::point_clamp());
    draw.overrides = Some(Arc::new(DrawOverrides {
        textures: vec![(None, TextureSlot::Index(0), texture(target)), (Some(9), TextureSlot::Index(1), texture(TargetRef::Frame(TargetId::Behind)))],
        ..Default::default()
    }));
    let frame = level.frame(vec![described(draw)], level.all());
    let planned = level.plan_of(&frame, false, &mut ResolvedPasses::new(), 1).reads(&frame.stages);
    assert_eq!(planned.reads, [vec![target]]);
}

#[test]
fn a_plan_is_the_same_on_any_number_of_threads() {
    let of = |shader, layer| TestMaterial { sort: MaterialSort { layer, offset: 0.0 }, ..material_of(vec![(ENTRY, pass(PassState::opaque(), shader))]) };
    let materials = [of("a", SortLayer::NORMAL), of("b", SortLayer::PRE), of("c", SortLayer::POST)];
    let meshes = (0..3).map(|material| mesh(material, PartKind::Opaque)).collect();
    let rows = (0..5_000u32).map(|at| Instance { cluster: Some((0, (at % 90) as u16)), ..place(at % 3, (at * 37 % 101) as f32) }).collect();
    let level = Level::new(GameId::HaloReach, materials, meshes, rows);
    let orders = [DrawOrder::StateSorted, DrawOrder::BackToFront, DrawOrder::FrontToBack, DrawOrder::ClusterTwoPass, DrawOrder::AsListed];
    let frame = level.frame(orders.into_iter().map(|order| described(stage(order))).collect(), level.all());
    let planned = |threads| {
        let plan = level.plan_of(&frame, false, &mut ResolvedPasses::new(), threads);
        (0..orders.len()).map(|stage| drawn(&plan, stage)).collect::<Vec<_>>()
    };
    let alone = planned(1);
    assert!(alone.iter().all(|stage| stage.len() == 5_000));
    for threads in [2, 8] {
        assert_eq!(planned(threads), alone, "{threads} threads");
    }
}
