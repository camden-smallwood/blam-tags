//! The decals a level places on its structure, Halo 3 to Halo 2 Anniversary:
//! [`DecalLayer`], over one [`DecalRules`] a game. Their meshes are
//! `blam_sim::structures::structure_runtime_decals`', their passes
//! [`gen3_entries`](crate::render_methods::gen3_entries)'. Halo CE's are in
//! [`decals_halo1`](crate::effects::decals_halo1), Halo 2's in
//! [`decals_halo2`](crate::effects::decals_halo2), the rules of Halo 4 in
//! [`decals_halo4`](crate::effects::decals_halo4). The decals Halo: Reach's
//! effects leave are in [`decals_reach`](crate::effects::decals_reach).
//!
//! - **Order.** Decals blend over each other, so their order shows. The game
//!   walks the BSPs, the clusters of each, a cluster's decals as the scenario
//!   lists them and the decals of each system (ODST Sapien 0x140444F30). That
//!   is the order of [`PlacedDecals::meshes`], so it is the order of the
//!   instance slots. The walk through the portals gives them by visible cluster:
//!   every view sorts what it sees by slot.
//! - **Relief.** A decal that bends the light draws twice, its color and then,
//!   before the next decal, its relief (`c_decal::render`, Ares
//!   `decals.cpp:3244-3343`). Here all colors are one stage and all reliefs the
//!   next. The picture is the same: the color draws write the albedo target
//!   alone and the relief draws the normal target alone, neither reads the
//!   other's, and none writes depth or stencil. Each target gets its draws in
//!   the game's order.
//! - **Place.** The vertices of a piece are in the space of the structure
//!   instance it lies on. The shaders' `deform_world` has no matrix (`Nodes` is
//!   read by the rigid types only), so they are brought into the world here.
//! - **Fade.** `c_decal_system::get_distance_fade` (halo3.dll 0x1801C1B54): 1 up
//!   to the system's `distance fade range`, 0 at its end, measured from the point
//!   the decal hit. What is left goes into the shader's `fade`.
//! - **Sprite.** A base map with sequences shows one of its sprites, picked once
//!   for the decal (Halo 3 Sapien 0x14043B380); its corner and size are the
//!   shader's `sprite`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, embedded_shader};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_runtime_decals::{DecalMesh, DecalPass, DecalSprite, DecalSystemDefinition, DecalVertex, PlacedDecals};
use blam_sim::visibility::visibility_collection::{DistanceFade, FadeRange};
use blam_tags::TagKey;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, transform_point, transform_vector};
use blam_tags::math::real_math::Aabb;
use blam_tags::render_geometry::{
    GeometryMeshFlags, GeometryParams, LevelVertexLayout, MeshFault, MeshLighting, MeshPlan, MeshReader, MeshVertexType, MeshWriter, RenderGeometry,
    IndexRange, TexcoordRounding, VertexIn, VertexRange, build_render_geometry,
};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, FrameGame, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet,
};
use crate::render::render_structure::transform_of;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::{Halo3Game, ReachGame};
use crate::render_methods::gen3_entries::{DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY, EntrySpec, HALO3_DECAL, REACH_DECAL};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, guarded_material};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialPasses, VertexKind};

// ------------------------------------------------------------------- rules

/// What differs between the games' decals.
pub trait DecalRules: Send + Sync + 'static {
    /// The material of `system.decals[decal]`, whose shader is a struct inside
    /// the system's tag `tag`. `None`, with a note: it cannot be made, and the
    /// decal is left out.
    fn material(&self, cx: &MaterialBuild<'_>, tag: &TagKey, system: &DecalSystemDefinition, decal: u16, image: Option<u32>) -> Option<MaterialEntry>;

    /// In drawing order.
    fn stages(&self) -> &'static [DecalStage];

    /// The vertices the game's decal shaders read.
    fn layout(&self) -> LevelVertexLayout;

    fn targets(&self, stage: DecalStage) -> Vec<TargetRef> {
        match stage {
            DecalStage::Albedo | DecalStage::Bump => vec![TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)],
            DecalStage::Lit => vec![TargetRef::Hdr],
        }
    }

    /// The triangles of a piece.
    fn triangles(&self, indices: &[u16]) -> Vec<u32> {
        strip_triangles(indices)
    }

    /// Whether the system shows only while the vision mode is on.
    fn needs_vision_mode(&self, _system: &DecalSystemDefinition) -> bool {
        false
    }

    /// The game draws every decal of the level, whichever clusters the view
    /// reaches, and none fades.
    fn draws_every_decal(&self) -> bool {
        false
    }

    /// Constants the game sets for all decals and no material knows.
    fn constants(&self) -> Vec<(&'static str, OverrideValue)> {
        Vec::new()
    }
}

/// A pass over the decals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecalStage {
    /// Color into the albedo target, before the lights.
    Albedo,
    /// Relief into the normal target, right after.
    Bump,
    /// Over the lit picture.
    Lit,
}

impl DecalStage {
    fn id(self) -> StageId {
        match self {
            Self::Albedo => StageId::DecalsAlbedo,
            Self::Bump => StageId::DecalsBump,
            Self::Lit => StageId::DecalsLit,
        }
    }

    fn entry(self) -> EntryName {
        match self {
            Self::Albedo => DECAL_ALBEDO_ENTRY,
            Self::Bump => DECAL_BUMP_ENTRY,
            Self::Lit => DECAL_LIT_ENTRY,
        }
    }

    /// What the instances it draws are tagged with.
    fn tag(self) -> DrawableTags {
        match self {
            Self::Albedo => DrawableTags::DECAL,
            Self::Bump => DrawableTags::DECAL_BUMP,
            Self::Lit => DrawableTags::DECAL_LIT,
        }
    }
}

/// Halo 3 and ODST.
#[derive(Debug, Clone, Copy)]
pub struct Halo3DecalRules {
    pub odst: bool,
}

impl DecalRules for Halo3DecalRules {
    fn material(&self, cx: &MaterialBuild<'_>, tag: &TagKey, system: &DecalSystemDefinition, decal: u16, image: Option<u32>) -> Option<MaterialEntry> {
        embedded_decal(cx, tag, system, decal, image, "actual shader?", HALO3_DECAL)
    }

    fn stages(&self) -> &'static [DecalStage] {
        &[DecalStage::Albedo, DecalStage::Bump, DecalStage::Lit]
    }

    fn layout(&self) -> LevelVertexLayout {
        LevelVertexLayout::World
    }

    fn targets(&self, stage: DecalStage) -> Vec<TargetRef> {
        match stage {
            DecalStage::Albedo | DecalStage::Bump => vec![TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)],
            DecalStage::Lit => vec![TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)],
        }
    }

    /// `draws only in vision mode`: the Superintendent's glyphs and the
    /// Covenant's graffiti.
    fn needs_vision_mode(&self, system: &DecalSystemDefinition) -> bool {
        self.odst && system.flags.draws_only_in_vision_mode
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReachDecalRules;

impl DecalRules for ReachDecalRules {
    fn material(&self, cx: &MaterialBuild<'_>, tag: &TagKey, system: &DecalSystemDefinition, decal: u16, image: Option<u32>) -> Option<MaterialEntry> {
        embedded_decal(cx, tag, system, decal, image, "actual shader?", REACH_DECAL)
    }

    fn stages(&self) -> &'static [DecalStage] {
        &[DecalStage::Albedo, DecalStage::Bump, DecalStage::Lit]
    }

    fn layout(&self) -> LevelVertexLayout {
        LevelVertexLayout::ReachWorld
    }
}

/// The material of `system.decals[decal]`; `field` is the struct that holds its
/// shader.
pub(super) fn embedded_decal(
    cx: &MaterialBuild<'_>,
    tag: &TagKey,
    system: &DecalSystemDefinition,
    decal: u16,
    image: Option<u32>,
    field: &str,
    entries: &'static [EntrySpec],
) -> Option<MaterialEntry> {
    system.decals.get(usize::from(decal))?;
    let place = MethodPlace::Embedded(format!("decals[{decal}]/{field}").into());
    let shader = embedded_shader(cx.tags, tag, &place);
    if matches!(shader, SurfaceShader::Failed { .. }) {
        // Noted where it failed.
        return None;
    }
    match Gen3Material::placed_decal(cx, &shader, entries, image) {
        Ok(passes) => Some(MaterialEntry { passes, origin: Some(MaterialOrigin { shader: tag.clone(), place }), wants_scope_camera: false }),
        Err(why) => {
            cx.tags.note(format!("{}, decal {decal}: {why}", tag.name.as_str()));
            None
        }
    }
}

/// The decal system and index, plus its optional sprite image.
pub(super) type DecalKey = (u16, u16, Option<u32>);

pub(super) fn decal_key(mesh: &DecalMesh) -> DecalKey {
    (mesh.system, mesh.decal, sprite_image(&mesh.sprite))
}

/// The image a sprite lies in. `None`: the sprite has no size.
pub(super) fn sprite_image(sprite: &DecalSprite) -> Option<u32> {
    (sprite.right > sprite.left && sprite.bottom > sprite.top).then(|| u32::try_from(sprite.bitmap_index).ok()).flatten()
}

// ------------------------------------------------------------------- layer

/// All placed decals of a level.
pub struct DecalLayer<R: DecalRules> {
    rules: R,
    /// In the order of [`PlacedDecals::meshes`], which is the drawing order;
    /// their slots follow one another.
    decals: Vec<LaidDecal>,
    clusters: Vec<(ClusterReference, Vec<u32>)>,
    /// The same for the life of the level.
    overrides: Option<Arc<DrawOverrides>>,
}

/// One mesh of a decal.
#[derive(Debug, Clone, Copy, PartialEq)]
struct LaidDecal {
    slot: u32,
    tags: DrawableTags,
    /// Corner and size of its sprite; `None`: the whole map.
    sprite: Option<[f32; 4]>,
    needs_vision_mode: bool,
}

impl<R: DecalRules> DecalLayer<R> {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: R, placed: &PlacedDecals) -> Result<Self, LoadError> {
        // In the order they first appear, so that the numbers do not depend on
        // which worker is done first.
        let mut asked = HashSet::new();
        let wanted: Vec<_> = placed.meshes.iter().map(decal_key).filter(|&key| asked.insert(key)).collect();
        let materials = decal_materials(cx, sink, &rules, &wanted, |system| {
            let (tag, definition) = placed.systems.get(usize::from(system))?;
            Some((tag, definition.as_deref()?))
        })?;
        let meshes: Vec<PlacedMesh<'_>> = placed
            .meshes
            .iter()
            .enumerate()
            .filter_map(|(number, mesh)| {
                let material = materials.get(&decal_key(mesh))?;
                let tags = decal_tags(mesh.pass, material.stages)?;
                let transform = cx.level.and_then(|level| piece_transform(level, mesh)).unwrap_or(IDENTITY_TRANSFORM);
                Some(PlacedMesh { number, vertices: &mesh.vertices, indices: &mesh.indices, transform, tags, material: material.id })
            })
            .collect();
        let geometry = {
            let reader = DecalMeshes { meshes: &meshes, layout: rules.layout(), triangles: &|indices| rules.triangles(indices) };
            build_render_geometry(&reader, &GeometryParams::level(), cx.pool.threads(), &|note| cx.note(note))
                .map_err(|why| LoadError::Failed(format!("decals: {why}")))?
        };

        let mut layer = Self { rules, decals: Vec::with_capacity(meshes.len()), clusters: Vec::new(), overrides: None };
        let mut memberships = vec![Vec::new(); placed.meshes.len()];
        for (cluster, decals) in &placed.clusters {
            for &decal in decals {
                if let Some(membership) = memberships.get_mut(decal as usize) {
                    membership.push(*cluster);
                }
            }
        }
        let mut slots: Vec<Option<u32>> = vec![None; placed.meshes.len()];
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut runs: Vec<PackedRun> = Vec::new();
        for (at, one) in meshes.iter().enumerate() {
            let Some(desc) = mesh_desc(&geometry, at, one.material) else { continue };
            let Some(mesh) = placed.meshes.get(one.number) else { continue };
            let Some(system) = placed.systems.get(usize::from(mesh.system)).and_then(|(_, system)| system.as_deref()) else { continue };
            let start = indices.len() as u32;
            let base = (vertices.len() / desc.layout.stride as usize) as u32;
            vertices.extend_from_slice(desc.vertices.bytes());
            indices.extend(desc.indices.iter().map(|index| base + index));
            let count = indices.len() as u32 - start;
            let sprite = sprite_constant([mesh.sprite.left, mesh.sprite.top, mesh.sprite.right, mesh.sprite.bottom]);
            let fade = if layer.rules.draws_every_decal() { FadeRange::default() } else { distance_fade(system, mesh.center) };
            if let Some(run) = runs.last_mut().filter(|run| {
                // Keep per-placement picking and do not widen a piece into
                // a cluster where it was never filed.
                run.pick == mesh.scenario_decal && run.cluster == mesh.cluster && run.tags == one.tags
                    && run.part.material == one.material && run.sprite == sprite && run.fade == fade
                    && memberships[run.numbers[0]] == memberships[one.number]
            }) {
                run.part.index_count += count;
                run.bounds = run.bounds.union(desc.bounds);
                run.numbers.push(one.number);
            } else {
                runs.push(PackedRun {
                    numbers: vec![one.number], bounds: desc.bounds, pick: mesh.scenario_decal, cluster: mesh.cluster,
                    part: MeshPart::new(start, count, one.material), sprite, fade, tags: one.tags,
                    needs_vision_mode: layer.rules.needs_vision_mode(system),
                });
            }
        }
        let vertices = VertexRange::from(vertices);
        let indices = IndexRange::from(indices);
        let layout = crate::rasterizer::rasterizer_vertex_definitions::VertexLayout::of(layer.rules.layout());
        for run in runs {
            let desc = MeshDesc::new(layout.clone(), vertices.clone(), indices.clone(), vec![run.part], run.bounds);
            let id = sink.mesh(desc);
            let slot = sink.instance(Instance {
                mesh: id,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: run.fade,
                cluster: Some((run.cluster.bsp, run.cluster.cluster)),
                tags: run.tags,
                pick: PickId::new(pick_kind::DECAL, run.pick),
                object: None,
                parts: PartChoice::All,
                layer: Layer::Decals,
            });
            for number in run.numbers {
                slots[number] = Some(slot);
            }
            layer.decals.push(LaidDecal { slot, tags: run.tags, sprite: run.sprite, needs_vision_mode: run.needs_vision_mode });
        }
        layer.clusters = placed
            .clusters
            .iter()
            .map(|(cluster, meshes)| {
                let mut slots = meshes.iter().filter_map(|&mesh| *slots.get(mesh as usize)?).collect::<Vec<u32>>();
                slots.dedup();
                (*cluster, slots)
            })
            .filter(|(_, slots)| !slots.is_empty())
            .collect();
        layer.lay_constants();
        Ok(layer)
    }

    /// The slots of the decals each cluster lists: all whose sphere reaches it.
    /// A view sees a decal when it sees one of its clusters; the decal has no
    /// test of its own.
    pub fn clusters(&self) -> &[(ClusterReference, Vec<u32>)] {
        &self.clusters
    }

    /// What the draws set by slot, for the slots as they are now.
    fn lay_constants(&mut self) {
        let mut values: Vec<(Option<u32>, &'static str, OverrideValue)> =
            self.rules.constants().into_iter().map(|(name, value)| (None, name, value)).collect();
        values.extend(self.decals.iter().filter_map(|decal| Some((Some(decal.slot), "sprite", OverrideValue::Vec4(decal.sprite?)))));
        self.overrides = (!values.is_empty()).then(|| Arc::new(DrawOverrides { values, ..DrawOverrides::default() }));
    }

    /// The decals a view draws, in the game's order, each with its fade.
    /// `vision`: the amount of the vision mode, 0 while it is off.
    fn drawn(&self, visible: &VisibleSet, vision: f32) -> Vec<(u32, f32)> {
        if self.rules.draws_every_decal() {
            return self.decals.iter().map(|decal| (decal.slot, 1.0)).collect();
        }
        let mut drawn: Vec<(u32, f32)> = visible
            .instances
            .iter()
            .filter_map(|&(slot, fade)| {
                let decal = self.decal(slot)?;
                Some((slot, if decal.needs_vision_mode { fade * vision } else { fade }))
            })
            .filter(|(_, fade)| *fade > 0.0)
            .collect();
        drawn.sort_unstable_by_key(|(slot, _)| *slot);
        drawn
    }

    fn decal(&self, slot: u32) -> Option<&LaidDecal> {
        self.decals.get(slot.checked_sub(self.decals.first()?.slot)? as usize)
    }

    pub(super) fn push<G: FrameGame>(&self, cx: &FrameContext<'_>, vision: f32, out: &mut StageList<G>, slot: fn(DecalStage) -> G::Slot) {
        let drawn = self.drawn(&cx.visible.set, vision);
        let drawn: Vec<_> = drawn.into_iter().filter_map(|(id, fade)| Some((id, fade, self.decal(id)?.tags))).collect();
        push_decals(&self.rules, cx, &drawn, self.overrides.as_ref(), out, slot);
    }
}

/// One pass over the decals of `view`. Depth is tested and not written; the
/// reference of the stencil test is the materials'.
fn decal_stage<R: DecalRules>(rules: &R, stage: DecalStage, view: Arc<StageView>, overrides: Option<&Arc<DrawOverrides>>) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: rules.targets(stage), depth: Some(TargetRef::Depth), inputs: Vec::new() },
        view: Some(view),
        ..StageDesc::draw(
            stage.id(),
            DrawStage {
                select: Select { tags: stage.tag(), pass: PassFilter::All },
                entry: stage.entry(),
                order: DrawOrder::AsListed,
                overrides: overrides.cloned(),
                ..DrawStage::default()
            },
        )
    }
}

/// The stages of `drawn`, each a slot, its fade and its tags, in drawing order
/// and no slot twice.
pub(super) fn push_decals<R: DecalRules, G: FrameGame>(
    rules: &R,
    cx: &FrameContext<'_>,
    drawn: &[(u32, f32, DrawableTags)],
    overrides: Option<&Arc<DrawOverrides>>,
    out: &mut StageList<G>,
    slot: fn(DecalStage) -> G::Slot,
) {
    let stages = rules.stages();
    let stage_of = |stage: DecalStage, decals: Vec<(u32, f32)>| {
        let view = StageView { view: cx.input.view, visible: Some(VisibleSet::new(decals, Vec::new())), viewport: None };
        decal_stage(rules, stage, Arc::new(view), overrides)
    };
    if stages.contains(&DecalStage::Bump) {
        // Both early passes bind the same targets. Complete each relief
        // decal before the next placed decal can change its inputs.
        let mut albedo = Vec::new();
        for &(id, fade, tags) in drawn {
            if tags.intersects(DecalStage::Albedo.tag()) {
                albedo.push((id, fade));
            }
            if tags.intersects(DecalStage::Bump.tag()) {
                out.push(slot(DecalStage::Albedo), stage_of(DecalStage::Albedo, std::mem::take(&mut albedo)));
                out.push(slot(DecalStage::Albedo), stage_of(DecalStage::Bump, vec![(id, fade)]));
            }
        }
        if !albedo.is_empty() {
            out.push(slot(DecalStage::Albedo), stage_of(DecalStage::Albedo, albedo));
        }
    }
    for &stage in stages {
        if stage == DecalStage::Bump || (stage == DecalStage::Albedo && stages.contains(&DecalStage::Bump)) {
            continue;
        }
        let selected: Vec<_> = drawn.iter().filter(|(_, _, tags)| tags.intersects(stage.tag())).map(|&(id, fade, _)| (id, fade)).collect();
        if !selected.is_empty() {
            out.push(slot(stage), stage_of(stage, selected));
        }
    }
}

struct PackedRun {
    numbers: Vec<usize>,
    bounds: Aabb,
    part: MeshPart,
    pick: u32,
    cluster: ClusterReference,
    sprite: Option<[f32; 4]>,
    fade: FadeRange,
    tags: DrawableTags,
    needs_vision_mode: bool,
}

impl<R: DecalRules> LayerOutput for DecalLayer<R> {
    fn rebase(&mut self, at: SceneBase) {
        for decal in &mut self.decals {
            decal.slot += at.instance;
        }
        for slot in self.clusters.iter_mut().flat_map(|(_, slots)| slots) {
            *slot += at.instance;
        }
        self.lay_constants();
    }
}

fn halo3_slot(stage: DecalStage) -> Halo3Slot {
    match stage {
        DecalStage::Albedo => Halo3Slot::DecalsAlbedo,
        DecalStage::Bump => Halo3Slot::DecalsBump,
        DecalStage::Lit => Halo3Slot::DecalsLit,
    }
}

pub(super) fn reach_slot(stage: DecalStage) -> ReachSlot {
    match stage {
        DecalStage::Albedo => ReachSlot::DecalsAlbedo,
        DecalStage::Bump => ReachSlot::DecalsBump,
        DecalStage::Lit => ReachSlot::DecalsLit,
    }
}

/// A decal for the vision mode is skipped while the mode's amount is 0, and its
/// fade is multiplied by it otherwise (ODST Sapien 0x140444F30, the amount
/// 0x14064F4E0).
impl FrameFeature<Halo3Game> for DecalLayer<Halo3DecalRules> {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let vision = cx.game.halo3().filter(|view| view.visr.is_some()).map_or(0.0, |view| {
            let switched_on = cx.input.studio.as_ref().map_or(cx.input.layers.visr, |studio| studio.switches.visr);
            if switched_on { 1.0 } else { view.screen.sample.settings.vision().clamp(0.0, 1.0) }
        });
        self.push(cx, vision, out, halo3_slot);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.push(cx, 1.0, out, halo3_slot);
    }
}

impl FrameFeature<ReachGame> for DecalLayer<ReachDecalRules> {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        self.push(cx, 0.0, out, reach_slot);
    }
}

// ------------------------------------------------------------------- build

/// A material and the stages it has a pass for.
#[derive(Debug, Clone, Copy)]
pub(super) struct DecalMaterial {
    pub(super) id: MaterialId,
    pub(super) stages: DecalPasses,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DecalPasses {
    albedo: bool,
    bump: bool,
    lit: bool,
}

impl DecalPasses {
    fn of(material: &dyn MaterialPasses) -> Self {
        let has = |stage: DecalStage| material.pass(stage.entry(), VertexKind::World).is_some();
        Self { albedo: has(DecalStage::Albedo), bump: has(DecalStage::Bump), lit: has(DecalStage::Lit) }
    }
}

/// The materials of `wanted`, no key twice, whose systems `system` knows.
pub(super) fn decal_materials<'a, R: DecalRules>(
    cx: &LoadCx<'_>,
    sink: &mut SceneSink,
    rules: &R,
    wanted: &[DecalKey],
    system_of: impl Fn(u16) -> Option<(&'a TagReference, &'a DecalSystemDefinition)> + Sync,
) -> Result<HashMap<DecalKey, DecalMaterial>, LoadError> {
    if wanted.is_empty() {
        return Ok(HashMap::new());
    }
    let build = cx.materials()?;
    let made = cx.map(wanted, |&(system, decal, image)| {
        let Some((tag, definition)) = system_of(system) else { return Ok(None) };
        let Some(key) = cx.tags.noted(cx.tags.key(tag)) else { return Ok(None) };
        Ok(guarded_material(build.tags, Some(&key), || rules.material(build, &key, definition, decal, image)))
    })?;
    Ok(wanted
        .iter()
        .copied()
        .zip(made)
        .filter_map(|(key, entry)| {
            let entry = entry?;
            let stages = DecalPasses::of(&*entry.passes);
            Some((key, DecalMaterial { id: sink.material(entry), stages }))
        })
        .collect())
}

/// The stages a decal draws in: before the lights or over them as its
/// definition says, or where its material has a pass at all. `None`: nowhere.
pub(super) fn decal_tags(pass: DecalPass, has: DecalPasses) -> Option<DrawableTags> {
    let early = if has.bump { DrawableTags::DECAL.union(DrawableTags::DECAL_BUMP) } else { DrawableTags::DECAL };
    match pass {
        DecalPass::PostStaticLighting if has.lit => Some(DrawableTags::DECAL_LIT),
        DecalPass::PostAlbedo | DecalPass::PostStaticLighting if has.albedo => Some(early),
        DecalPass::PostAlbedo | DecalPass::PostStaticLighting => has.lit.then_some(DrawableTags::DECAL_LIT),
    }
}

/// `distance fade range` around the point the decal hit.
pub(super) fn distance_fade(system: &DecalSystemDefinition, center: [f32; 3]) -> FadeRange {
    let (begin, end) = system.distance_fade_range;
    // The two are kept apart as the definition's own step keeps them.
    FadeRange { distance: Some(DistanceFade::LinearFrom { center, begin, disappear: end.max(begin + 0.0001) }), ..FadeRange::default() }
}

/// `sprite` of a rectangle `[left, top, right, bottom]`: corner and size.
pub(super) fn sprite_constant([left, top, right, bottom]: [f32; 4]) -> Option<[f32; 4]> {
    let sprite = [left, top, right - left, bottom - top];
    // A rectangle without a size is that of a map without sprites.
    (sprite[2] != 0.0 && sprite[3] != 0.0 && sprite != [0.0, 0.0, 1.0, 1.0]).then_some(sprite)
}

/// Where the instance stands that a piece lies on. `None`: the piece lies on a
/// cluster, whose space is the world.
pub(super) fn piece_transform(level: &LoadedLevel, mesh: &DecalMesh) -> Option<[f32; 12]> {
    let instance = usize::from(mesh.instance?);
    Some(transform_of(&level.bsp(mesh.cluster.bsp)?.structure.instances.get(instance)?.transform))
}

pub(super) struct PlacedMesh<'a> {
    /// In [`PlacedDecals::meshes`].
    pub(super) number: usize,
    pub(super) vertices: &'a [DecalVertex],
    pub(super) indices: &'a [u16],
    pub(super) transform: [f32; 12],
    pub(super) tags: DrawableTags,
    pub(super) material: MaterialId,
}

/// The pieces as the packer of all level meshes reads them: they share its
/// buffers, a few for the whole level.
pub(super) struct DecalMeshes<'a> {
    pub(super) meshes: &'a [PlacedMesh<'a>],
    pub(super) layout: LevelVertexLayout,
    pub(super) triangles: &'a (dyn Fn(&[u16]) -> Vec<u32> + Sync),
}

impl MeshReader for DecalMeshes<'_> {
    fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let vertices = self.meshes.get(mesh)?.vertices.len();
        (vertices > 0).then(|| MeshPlan {
            vertex_type: MeshVertexType::World,
            layout: self.layout,
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: None,
            vertices: vertices as u32,
            streams: Vec::new(),
            parts: Vec::new(),
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let Some(PlacedMesh { vertices, indices, transform, .. }) = self.meshes.get(mesh) else { return Ok(()) };
        for (at, vertex) in (0u32..).zip(*vertices) {
            out.vertex(
                at,
                // Halo 4 reads the vertex alpha as the time the decal was made.
                // A placed one stands at 0.
                &VertexIn {
                    position: transform_point(transform, [vertex.position.x, vertex.position.y, vertex.position.z]),
                    normal: turned(transform, vertex.normal),
                    texcoord: vertex.texcoord,
                    tangent: turned(transform, vertex.tangent),
                    binormal: turned(transform, vertex.binormal),
                    ..VertexIn::default()
                },
            );
        }
        out.indices((self.triangles)(indices));
        Ok(())
    }
}

/// A unit direction under `transform`, a unit direction again.
fn turned(transform: &[f32; 12], direction: [f32; 3]) -> [f32; 3] {
    if *transform == IDENTITY_TRANSFORM {
        return direction;
    }
    let turned = transform_vector(transform, direction);
    let length = turned.iter().map(|along| along * along).sum::<f32>().sqrt();
    if length > 0.0 { turned.map(|along| along / length) } else { turned }
}

/// Mesh `at` of `geometry` as one part. `None`: it has no triangle.
pub(super) fn mesh_desc(geometry: &RenderGeometry, at: usize, material: MaterialId) -> Option<MeshDesc> {
    let mesh = geometry.mesh(at)?;
    let piece = mesh.pieces.first().filter(|piece| piece.indices.count > 0)?;
    let [min, max] = mesh.bounds;
    Some(MeshDesc::of_piece(piece, Aabb { min, max }, vec![MeshPart::new(0, piece.indices.count, material)]))
}

/// The triangles of a strip with degenerate joins: triangle `i` is
/// `(s[i], s[i+1], s[i+2])`, odd ones turned back so every triangle keeps
/// the strip's winding; a triangle naming one vertex twice is a join.
pub fn strip_triangles(strip: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(strip.len().saturating_sub(2) * 3);
    for (i, w) in strip.windows(3).enumerate() {
        let (a, b, c) = (u32::from(w[0]), u32::from(w[1]), u32::from(w[2]));
        if a == b || b == c || a == c {
            continue;
        }
        if i % 2 == 0 {
            out.extend_from_slice(&[a, b, c]);
        } else {
            out.extend_from_slice(&[b, a, c]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Meshes 0 to 4: the decals 2 and 3 are for the vision mode, 1 shows a
    /// sprite.
    fn layer(odst: bool) -> DecalLayer<Halo3DecalRules> {
        let decals = (0..5)
            .map(|slot| LaidDecal { slot, tags: DrawableTags::DECAL, sprite: (slot == 1).then_some([0.5, 0.0, 0.5, 0.5]), needs_vision_mode: matches!(slot, 2 | 3) })
            .collect();
        let clusters = vec![(ClusterReference { bsp: 0, cluster: 3 }, vec![0, 4]), (ClusterReference { bsp: 1, cluster: 0 }, vec![1, 2, 3])];
        let mut layer = DecalLayer { rules: Halo3DecalRules { odst }, decals, clusters, overrides: None };
        layer.lay_constants();
        layer
    }

    fn walked(instances: &[(u32, f32)]) -> VisibleSet {
        VisibleSet::new(instances.to_vec(), Vec::new())
    }

    /// Every number a layer keeps moves with the layers before it, the ones the
    /// sprites are filed under too.
    #[test]
    fn slots_move_with_the_layers_before() {
        let mut layer = layer(true);
        layer.rebase(SceneBase { mesh: 7, material: 3, instance: 100 });
        assert_eq!(layer.decals.iter().map(|decal| decal.slot).collect::<Vec<_>>(), [100, 101, 102, 103, 104]);
        assert_eq!(layer.clusters()[0].1, [100, 104]);
        assert_eq!(layer.clusters()[1].1, [101, 102, 103]);
        let overrides = layer.overrides.as_ref().expect("a decal has a sprite");
        assert_eq!(overrides.values, [(Some(101), "sprite", OverrideValue::Vec4([0.5, 0.0, 0.5, 0.5]))]);
        assert_eq!(layer.drawn(&walked(&[(104, 0.25), (99, 1.0), (100, 1.0), (105, 1.0)]), 0.0), [(100, 1.0), (104, 0.25)]);
    }

    /// The walk gives the decals cluster by cluster; they draw as the level
    /// lists them. What is faded out is not drawn.
    #[test]
    fn decals_draw_in_the_order_of_the_level() {
        let layer = layer(false);
        assert_eq!(layer.drawn(&walked(&[(4, 1.0), (1, 0.5), (0, 1.0)]), 0.0), [(0, 1.0), (1, 0.5), (4, 1.0)]);
        assert_eq!(layer.drawn(&walked(&[(1, 0.0), (0, 1.0)]), 0.0), [(0, 1.0)]);
        assert!(layer.drawn(&walked(&[]), 1.0).is_empty());
    }

    #[test]
    fn graffiti_shows_with_the_vision_mode_alone() {
        let layer = layer(true);
        let all = walked(&[(0, 1.0), (1, 1.0), (2, 1.0), (3, 0.5), (4, 1.0)]);
        assert_eq!(layer.drawn(&all, 0.0), [(0, 1.0), (1, 1.0), (4, 1.0)]);
        assert_eq!(layer.drawn(&all, 0.5), [(0, 1.0), (1, 1.0), (2, 0.5), (3, 0.25), (4, 1.0)]);
        let mut system = DecalSystemDefinition::default();
        system.flags.draws_only_in_vision_mode = true;
        assert!(Halo3DecalRules { odst: true }.needs_vision_mode(&system));
        assert!(!Halo3DecalRules { odst: false }.needs_vision_mode(&system));
        assert!(!Halo3DecalRules { odst: true }.needs_vision_mode(&DecalSystemDefinition::default()));
    }

    /// Degenerate joins don't reset strip parity: the next triangle starts at
    /// index 5, so its first two indices are swapped.
    #[test]
    fn a_strip_becomes_its_triangles() {
        assert_eq!(strip_triangles(&[0, 1, 2, 3]), [0, 1, 2, 2, 1, 3]);
        assert_eq!(strip_triangles(&[0, 1, 2, 2, 3, 3, 4, 5]), [0, 1, 2, 4, 3, 5]);
        assert!(strip_triangles(&[0, 1]).is_empty());
    }

    #[test]
    fn a_decal_draws_where_its_material_has_a_pass() {
        let has = |albedo, bump, lit| DecalPasses { albedo, bump, lit };
        let both = DrawableTags::DECAL.union(DrawableTags::DECAL_BUMP);
        assert_eq!(decal_tags(DecalPass::PostAlbedo, has(true, true, false)), Some(both));
        assert_eq!(decal_tags(DecalPass::PostAlbedo, has(true, false, true)), Some(DrawableTags::DECAL));
        assert_eq!(decal_tags(DecalPass::PostStaticLighting, has(true, false, true)), Some(DrawableTags::DECAL_LIT));
        assert_eq!(decal_tags(DecalPass::PostStaticLighting, has(true, false, false)), Some(DrawableTags::DECAL));
        assert_eq!(decal_tags(DecalPass::PostAlbedo, has(false, false, true)), Some(DrawableTags::DECAL_LIT));
        assert_eq!(decal_tags(DecalPass::PostAlbedo, has(false, false, false)), None);
    }

    /// Each decal stage draws what its pass tags, through its entry, into its
    /// targets, in the level's order: the albedo and the relief into the
    /// albedo and normal targets before the lights, the lit ones over the
    /// picture.
    #[test]
    fn decals_land_in_their_pass_and_cluster() {
        let layer = layer(false);
        let view = Arc::new(StageView { view: Default::default(), visible: Some(walked(&[(0, 1.0)])), viewport: None });
        for (stage, id, tags, entry) in [
            (DecalStage::Albedo, StageId::DecalsAlbedo, DrawableTags::DECAL, DECAL_ALBEDO_ENTRY),
            (DecalStage::Bump, StageId::DecalsBump, DrawableTags::DECAL_BUMP, DECAL_BUMP_ENTRY),
            (DecalStage::Lit, StageId::DecalsLit, DrawableTags::DECAL_LIT, DECAL_LIT_ENTRY),
        ] {
            let desc = decal_stage(&layer.rules, stage, Arc::clone(&view), layer.overrides.as_ref());
            assert_eq!(desc.id, id);
            assert_eq!(desc.targets.color, Halo3DecalRules { odst: false }.targets(stage), "{stage:?}");
            assert_eq!(desc.targets.depth, Some(TargetRef::Depth));
            let crate::render::render_stages::StageKind::Draw(draw) = &desc.kind else { panic!("{stage:?} draws") };
            assert_eq!((draw.select.tags, draw.entry, draw.order), (tags, entry, DrawOrder::AsListed), "{stage:?}");
        }
        let early = [TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)];
        assert_eq!(Halo3DecalRules { odst: false }.targets(DecalStage::Albedo), early);
        assert_eq!(Halo3DecalRules { odst: false }.targets(DecalStage::Bump), early);
        assert_eq!(Halo3DecalRules { odst: false }.targets(DecalStage::Lit), [TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)]);
    }

    #[test]
    fn a_sprite_is_its_corner_and_its_size() {
        assert_eq!(sprite_constant([0.25, 0.5, 0.75, 1.0]), Some([0.25, 0.5, 0.5, 0.5]));
        assert_eq!(sprite_constant([0.0, 0.0, 1.0, 1.0]), None);
        assert_eq!(sprite_constant([0.0; 4]), None);
    }

    /// The end of the fade is never at or before its start.
    #[test]
    fn a_fade_without_a_width_still_ends() {
        let system = DecalSystemDefinition { distance_fade_range: (10.0, 10.0), ..DecalSystemDefinition::default() };
        let Some(DistanceFade::LinearFrom { center, begin, disappear }) = distance_fade(&system, [1.0, 2.0, 3.0]).distance else {
            panic!("a decal fades from the point it hit");
        };
        assert_eq!((center, begin), ([1.0, 2.0, 3.0], 10.0));
        assert!(disappear > begin);
    }

    /// A piece on an instance is packed where the instance stands, with unit
    /// directions, and all pieces share one pair of buffers.
    #[test]
    fn pieces_are_packed_in_the_world() {
        use blam_tags::math::RealPoint3d;
        use blam_tags::math::matrix_math::frame;

        let vertex = |x: f32, y: f32| DecalVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            texcoord: [x, y],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            binormal: [0.0, 1.0, 0.0],
        };
        let vertices = [vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)];
        // A quarter turn about z, twice as large, 10 along x.
        let transform = frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [10.0, 0.0, 0.0], 2.0);
        let meshes = [0, 1].map(|number| PlacedMesh {
            number,
            vertices: &vertices,
            indices: &[0, 1, 2],
            transform,
            tags: DrawableTags::DECAL,
            material: MaterialId(number as u32),
        });
        let packed = |layout| {
            let reader = DecalMeshes { meshes: &meshes, layout, triangles: &strip_triangles };
            build_render_geometry(&reader, &GeometryParams::level(), 1, &|note| panic!("{note}")).expect("nothing is read")
        };
        for layout in [LevelVertexLayout::World, LevelVertexLayout::ReachWorld, LevelVertexLayout::Halo4World] {
            let geometry = packed(layout);
            let [first, second] = [0, 1].map(|at| mesh_desc(&geometry, at, meshes[at].material).expect("a triangle"));
            assert_eq!(first.vertices.buffer.id(), second.vertices.buffer.id());
            assert_eq!(first.indices.buffer.id(), second.indices.buffer.id());
            assert_eq!((first.parts[0].index_count, second.parts[0].material), (3, MaterialId(1)));
            assert_eq!(first.bounds, Aabb { min: [8.0, 0.0, 0.0], max: [10.0, 2.0, 0.0] });
        }
        assert_eq!(turned(&transform, [0.0, 0.0, 1.0]), [0.0, 0.0, 1.0], "a scale does not lengthen a direction");
    }
}
