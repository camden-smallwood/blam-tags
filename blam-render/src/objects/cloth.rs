//! The sheets that objects wear: the `cloth` tags of Halo 2 to Halo 2
//! Anniversary and Halo CE's `flag`, in a level and on an opened object.
//!
//! [`ClothWorld`] moves them; this layer
//! gives each one a mesh and an instance and hands the moved vertices on. A sheet
//! is an instance of the object that wears it, so it has that object's light,
//! cubemap, pick and cluster, is culled by its sphere and leaves with its model
//! (Halo 2 0x6732C0 drops both). Its vertices are moved in the world and drawn in
//! the space of the object, over one matrix that is the object's own.
//!
//! Without game shaders the same sheets are drawn with the plain materials
//! ([`ClothLayer::build_plain`]) and moved the same way.
//!
//! No game hides a sheet it made; the editor can, one sheet at a time
//! ([`ObjectStates::set_sheet_shown`]), and a view leaves a hidden one out
//! ([`SheetSwitches`]).
//!
//! No sheet is stepped here, so none is packed that did not move. Halo CE lets a
//! flag rest once no view has shown it for five ticks (0x732AD0, 0x732A00), Halo
//! 3 and ODST step a far sheet less often (0x1409E3BE0, 0x140A8A490): both are
//! [`ClothWorld`]'s, which knows every
//! view's eye.

use std::sync::Arc;

use blam_sim::effects::effect_world::{EffectWorld, PartKey};
use blam_sim::objects::cloth::rules::ClothSheetBasis;
use blam_sim::objects::cloth::{ClothDefinition, ClothVertex, ClothWorld};
use blam_sim::objects::object_attachments::CarriedSource;
use blam_sim::objects::object_definitions::ObjectModel;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render_methods::surface_shader::surface_shader;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, transform_point, transform_vector};
use blam_tags::math::real_math::{Aabb, cross, unit_or_unchanged};
use blam_tags::render_geometry::{
    GeometryMeshFlags, GeometryParams, LevelVertexLayout, MeshFault, MeshLighting, MeshPlan, MeshReader, MeshVertexType, MeshWriter,
    RenderGeometry, TexcoordRounding, VertexIn, build_render_geometry,
};
use blam_tags::render_model::{GeometryPartType, MeshPartFlags, RenderMeshPart};
use blam_tags::{TagLoadError, TagReferenceAt};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPoint};
use crate::render::render_object_layer::object_tags;
use crate::render::render_object_model::{ModelRules, ObjectModelBuilder, PartRequest};
use crate::render::render_plain;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_surface_library::SurfaceLibrary;
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo4Game, ReachGame};
use crate::render_methods::material_build::guarded_material;
use crate::render_methods::render_method_submit::MaterialId;

/// What gives a sheet's shader its plain material.
type SheetMaterial<'a> = dyn FnMut(&mut SceneSink, Option<TagReferenceAt<'_>>) -> (MaterialId, PartKind) + 'a;
/// A sheet cut for the plain look, with its mesh.
type PlainCut = (Arc<Cut>, MeshDesc);

/// Beside [`DrawableTags::OBJECT`], what tells a sheet from the meshes of its
/// object: an object that is placed again keeps the sheet it has.
pub const CLOTH: DrawableTags = DrawableTags(1 << 32);

/// Every sheet of a world.
pub struct ClothLayer {
    sheets: Vec<Sheet>,
}

/// One sheet on one object.
struct Sheet {
    object: ObjectIndex,
    /// Its place in the definition's `cloths`, which the editor's switch
    /// names.
    sheet: u16,
    /// Its instance.
    slot: u32,
    cut: Arc<Cut>,
    mesh: MeshId,
    /// The part of the cloth world that moves it. An edit starts the parts anew,
    /// under other keys.
    key: Option<PartKey>,
    /// The revision of the vertices in the mesh; 0: those at rest.
    seen: u64,
}

/// What all sheets of one tag share.
struct Cut {
    tag: TagReference,
    pack: SheetPack,
    basis: ClothSheetBasis,
    /// Vertices of the front side. Those of the back, where there is one, follow.
    front: usize,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

/// How a sheet's vertices are packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SheetPack {
    /// As the game's vertex shaders take an object's.
    Game(LevelVertexLayout),
    /// As the plain materials take an object's ([`render_plain::object_layout`]).
    Plain,
}

/// The bytes of one vertex in [`SheetPack::Plain`].
const PLAIN_STRIDE: usize = 88;

/// The vertices an object of the game is drawn with.
fn object_layout(game: GameId) -> LevelVertexLayout {
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            LevelVertexLayout::Skinned
        }
        GameId::HaloReach => LevelVertexLayout::ReachSkinned,
        GameId::Halo4 | GameId::Halo2Amp => LevelVertexLayout::Halo4Skinned,
    }
}

/// The frame of a vertex beside its normal and tangent, in the world. Halo 2
/// turns the whole frame over with the side and Halo 3 the binormal, whatever the
/// normal does; Reach's vertex shader takes `cross(normal, tangent)`, whose sign
/// `cloth_render_opaque` (X360 0x82C8D6A0) writes as 1.
fn binormal(basis: ClothSheetBasis, vertex: &ClothVertex, back: bool) -> [f32; 3] {
    let side = if back { -1.0 } else { 1.0 };
    match basis {
        ClothSheetBasis::TurnsOver => [0.0, 0.0, side],
        ClothSheetBasis::BinormalTurns => [0.0, side, 0.0],
        ClothSheetBasis::RestNormal => cross(vertex.normal, vertex.tangent),
    }
}

impl Cut {
    /// `vertices` as the game's vertex shaders take them. `to_object`: from their
    /// space to that of the object. `None`: they are not this sheet's.
    fn geometry(&self, vertices: &[ClothVertex], to_object: &[f32; 12]) -> Result<Option<RenderGeometry>, TagLoadError> {
        let SheetPack::Game(layout) = self.pack else { return Ok(None) };
        if vertices.is_empty() || vertices.len() != self.uvs.len() {
            return Ok(None);
        }
        let turned = |vector: [f32; 3]| unit_or_unchanged(transform_vector(to_object, vector));
        let vertices = vertices.iter().zip(&self.uvs).enumerate().map(|(at, (vertex, uv))| VertexIn {
            position: transform_point(to_object, vertex.position),
            normal: turned(vertex.normal),
            texcoord: *uv,
            tangent: turned(vertex.tangent),
            binormal: turned(binormal(self.basis, vertex, at >= self.front)),
            alpha: 1.0,
            weights: [1.0, 0.0, 0.0, 0.0],
            ..VertexIn::default()
        });
        let sheet = SheetMesh { layout, vertices: vertices.collect(), indices: &self.indices };
        build_render_geometry(&sheet, &GeometryParams::level(), 1, &|_| ()).map(Some)
    }

    /// `vertices` as the plain materials take them: place, normal, texture
    /// coordinate, tangent and binormal, then one node at full weight (the
    /// slot that no node moves). `None`: they are not this sheet's.
    fn plain_vertices(&self, vertices: &[ClothVertex], to_object: &[f32; 12]) -> Option<Vec<u8>> {
        if vertices.is_empty() || vertices.len() != self.uvs.len() {
            return None;
        }
        let turned = |vector: [f32; 3]| unit_or_unchanged(transform_vector(to_object, vector));
        let mut bytes = Vec::with_capacity(vertices.len() * PLAIN_STRIDE);
        for (at, (vertex, uv)) in vertices.iter().zip(&self.uvs).enumerate() {
            let floats = transform_point(to_object, vertex.position)
                .into_iter()
                .chain(turned(vertex.normal))
                .chain(*uv)
                .chain(turned(vertex.tangent))
                .chain(turned(binormal(self.basis, vertex, at >= self.front)))
                .chain([0.0; 4])
                .chain([1.0, 0.0, 0.0, 0.0]);
            bytes.extend(floats.flat_map(f32::to_le_bytes));
        }
        Some(bytes)
    }

    /// The vertices of a moved sheet as its mesh holds them. `None`: they are
    /// not this sheet's.
    fn packed(&self, vertices: &[ClothVertex], to_object: &[f32; 12]) -> Option<Arc<[u8]>> {
        match self.pack {
            SheetPack::Plain => self.plain_vertices(vertices, to_object).map(Arc::from),
            SheetPack::Game(_) => {
                // Nothing is read from a tag, so nothing can fail but the count.
                let geometry = self.geometry(vertices, to_object).ok()??;
                let piece = geometry.mesh(0)?.pieces.first()?;
                Some(Arc::from(piece.vertices.bytes()))
            }
        }
    }
}

/// The shader a sheet is drawn with. Halo CE's flag has a red shader for an
/// object of team 0 and a blue one for all others (`flag_render_proper`); no
/// object here has a team.
fn sheet_shader(definition: &ClothDefinition) -> Option<&TagReference> {
    match &definition.flag {
        Some(flag) => flag.shaders.iter().flatten().next(),
        None => definition.shader.as_ref(),
    }
}

/// A sheet as a mesh of one part.
struct SheetMesh<'a> {
    layout: LevelVertexLayout,
    vertices: Vec<VertexIn>,
    indices: &'a [u32],
}

impl MeshReader for SheetMesh<'_> {
    fn mesh_count(&self) -> usize {
        1
    }

    fn plan(&self, _mesh: usize) -> Option<MeshPlan> {
        Some(MeshPlan {
            vertex_type: MeshVertexType::Rigid,
            layout: self.layout,
            // No tag has these vertices, so no load step has packed them.
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: None,
            vertices: self.vertices.len() as u32,
            streams: Vec::new(),
            parts: vec![RenderMeshPart {
                material_index: 0,
                index_start: 0,
                index_count: self.indices.len() as u32,
                part_type: GeometryPartType::OpaqueShadowCasting,
                sort_position: None,
                flags: MeshPartFlags::default(),
            }],
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, _mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        for (at, vertex) in (0..).zip(&self.vertices) {
            out.vertex(at, vertex);
        }
        out.indices(self.indices.to_vec());
        Ok(())
    }
}

/// A cut on its way into the scene.
struct Tailored {
    cut: Arc<Cut>,
    geometry: RenderGeometry,
    /// Its materials: their places in the library, and the list each draws on.
    parts: Vec<(usize, PartKind)>,
}

impl Tailored {
    /// `model`: that of an object which wears it. `None`: there is nothing to
    /// draw.
    fn of<R: ModelRules>(
        cx: &LoadCx<'_>,
        rules: &R,
        library: &mut SurfaceLibrary,
        definition: &ClothDefinition,
        model: &ObjectModel,
    ) -> Result<Option<Self>, LoadError> {
        let sheet = ClothWorld::sheet(definition);
        let cut = Cut {
            tag: definition.tag.clone(),
            pack: SheetPack::Game(object_layout(cx.known_game()?)),
            basis: definition.rules.sheet_basis,
            front: definition.places.len(),
            uvs: sheet.uvs,
            indices: sheet.indices,
        };
        let Some(geometry) = cut.geometry(&sheet.vertices, &IDENTITY_TRANSFORM)? else { return Ok(None) };
        let Some(mesh) = geometry.mesh(0) else { return Ok(None) };
        let shader = sheet_shader(definition);
        let slot = shader.and_then(|shader| Some(TagReferenceAt { group: shader.group?, name: &shader.path }));
        let transparent = surface_shader(cx.tags, slot).sort().transparent;
        let wanted = rules.requests(&PartRequest {
            tags: cx.tags,
            model,
            shader,
            material_index: 0,
            mesh,
            part_kind: if transparent { PartKind::Transparent } else { PartKind::Opaque },
            shader_permutation: 0,
            face_moves: false,
        });
        let shader = shader.and_then(|shader| cx.tags.noted(cx.tags.key(shader)));
        let parts = wanted.into_iter().map(|mut material| {
            if material.key.shader.is_none() {
                material.key.shader.clone_from(&shader);
            }
            (library.request(material.key), material.kind)
        });
        let parts = parts.collect();
        Ok(Some(Self { cut: Arc::new(cut), geometry, parts }))
    }

    /// `None`: no material was made for it.
    fn mesh(&self, made: &[Arc<[MaterialId]>]) -> Option<MeshDesc> {
        let mesh = self.geometry.mesh(0)?;
        let piece = mesh.pieces.first()?;
        let mut parts = Vec::new();
        for (place, kind) in &self.parts {
            parts.extend(made.get(*place).into_iter().flat_map(|ids| ids.iter()).map(|material| MeshPart {
                kind: *kind,
                sort: (*kind != PartKind::Opaque).then(SortPoint::default),
                ..MeshPart::new(0, piece.indices.count, *material)
            }));
        }
        if parts.is_empty() {
            return None;
        }
        let bounds = Aabb { min: mesh.bounds[0], max: mesh.bounds[1] };
        // One slot that no node of the model moves.
        Some(MeshDesc::of_piece(piece, bounds, parts).with_nodes(Arc::from([u16::MAX])))
    }
}

impl ClothLayer {
    /// A mesh at rest and an instance for every sheet that the objects wear
    /// ([`LoadCx::carried`]), in that order. `None`: nobody wears any.
    pub fn build<R: ModelRules>(
        cx: &LoadCx<'_>,
        sink: &mut SceneSink,
        models: &mut ObjectModelBuilder<R>,
    ) -> Result<Option<Self>, LoadError> {
        let worn = &cx.carried.cloths;
        if worn.is_empty() {
            return Ok(None);
        }
        let rules = &models.rules;
        let materials = cx.materials()?;
        let objects = cx.states.objects();
        let without_model = ObjectModel::default();

        let mut library = SurfaceLibrary::default();
        let mut definitions: Vec<&Arc<ClothDefinition>> = Vec::new();
        let mut cuts: Vec<Option<Tailored>> = Vec::new();
        let mut cut_of = Vec::with_capacity(worn.len());
        for cloth in worn {
            let known = definitions.iter().position(|definition| Arc::ptr_eq(definition, &cloth.definition));
            cut_of.push(match known {
                Some(known) => known,
                None => {
                    let model = objects.model_of(cloth.at.object).map_or(&without_model, |model| &**model);
                    cuts.push(Tailored::of(cx, rules, &mut library, &cloth.definition, model)?);
                    definitions.push(&cloth.definition);
                    cuts.len() - 1
                }
            });
        }

        let made = library.build(cx, sink, |key| {
            guarded_material(materials.tags, key.shader.as_ref(), || rules.material(materials, key).into_iter().collect())
        })?;
        let meshes: Vec<Option<MeshDesc>> = cuts.iter().map(|cut| cut.as_ref().and_then(|cut| cut.mesh(&made))).collect();
        for (cut, mesh) in cuts.iter().zip(&meshes) {
            match (cut, mesh) {
                (Some(_), Some(mesh)) => cx.sink.mesh(mesh),
                (Some(cut), None) => cx.note(format!("{}: no material could be made, the cloth is not drawn", cut.cut.tag.path)),
                (None, _) => {}
            }
        }

        let mut sheets = Vec::with_capacity(worn.len());
        for (cloth, at) in worn.iter().zip(cut_of) {
            let (Some(cut), Some(mesh)) = (&cuts[at], &meshes[at]) else { continue };
            let object = cloth.at.object;
            let state = cx.states.row(object);
            let mesh = sink.mesh(mesh.clone());
            let slot = sink.instance(Instance {
                mesh,
                transform: state.transform,
                lighting: InstanceLighting::None,
                fade: FadeRange::default(),
                cubemap: state.cubemaps.current.map(|cubemap| cubemap.bitmap_index),
                cluster: state.cluster.map(|at| (at.bsp, at.cluster)),
                tags: object_tags(objects, object).union(CLOTH),
                pick: PickId::object(object.0),
                object: Some(object),
                parts: PartChoice::All,
                layer: Layer::Objects,
            });
            sheets.push(Sheet { object, sheet: sheet_of(cloth.source), slot, cut: Arc::clone(&cut.cut), mesh, key: None, seen: 0 });
        }
        Ok((!sheets.is_empty()).then_some(Self { sheets }))
    }

    /// The plain look's sheets: as [`Self::build`] makes them, packed for the
    /// plain materials, which `material` makes of a sheet's shader. Nothing
    /// is read but what the sheets are drawn with. `None`: nobody wears any.
    pub(crate) fn build_plain(
        cx: &LoadCx<'_>,
        sink: &mut SceneSink,
        material: &mut SheetMaterial<'_>,
    ) -> Option<Self> {
        let worn = &cx.carried.cloths;
        let objects = cx.states.objects();
        let mut cuts: Vec<(&Arc<ClothDefinition>, Option<PlainCut>)> = Vec::new();
        let mut sheets = Vec::with_capacity(worn.len());
        for cloth in worn {
            let at = match cuts.iter().position(|(definition, _)| Arc::ptr_eq(definition, &cloth.definition)) {
                Some(at) => at,
                None => {
                    cuts.push((&cloth.definition, Self::plain_cut(sink, &cloth.definition, material)));
                    cuts.len() - 1
                }
            };
            let Some((cut, mesh)) = &cuts[at].1 else { continue };
            let object = cloth.at.object;
            let state = cx.states.row(object);
            let mesh = sink.mesh(mesh.clone());
            let slot = sink.instance(Instance {
                mesh,
                transform: state.transform,
                lighting: InstanceLighting::None,
                fade: FadeRange::default(),
                cubemap: None,
                cluster: state.cluster.map(|at| (at.bsp, at.cluster)),
                tags: object_tags(objects, object).union(CLOTH),
                pick: PickId::object(object.0),
                object: objects.get(object).map(|_| object),
                parts: PartChoice::All,
                layer: Layer::Objects,
            });
            sheets.push(Sheet { object, sheet: sheet_of(cloth.source), slot, cut: Arc::clone(cut), mesh, key: None, seen: 0 });
        }
        (!sheets.is_empty()).then_some(Self { sheets })
    }

    /// A sheet of `definition` at rest, in the plain look.
    fn plain_cut(
        sink: &mut SceneSink,
        definition: &ClothDefinition,
        material: &mut SheetMaterial<'_>,
    ) -> Option<(Arc<Cut>, MeshDesc)> {
        let sheet = ClothWorld::sheet(definition);
        let cut = Cut {
            tag: definition.tag.clone(),
            pack: SheetPack::Plain,
            basis: definition.rules.sheet_basis,
            front: definition.places.len(),
            uvs: sheet.uvs,
            indices: sheet.indices,
        };
        let vertices = cut.plain_vertices(&sheet.vertices, &IDENTITY_TRANSFORM)?;
        if cut.indices.is_empty() {
            return None;
        }
        let shader = sheet_shader(definition);
        let slot = shader.and_then(|shader| Some(TagReferenceAt { group: shader.group?, name: &shader.path }));
        let (id, kind) = material(sink, slot);
        let part = MeshPart { kind, sort: (kind != PartKind::Opaque).then(SortPoint::default), ..MeshPart::new(0, cut.indices.len() as u32, id) };
        let bounds = Aabb::from_points(sheet.vertices.iter().map(|vertex| vertex.position));
        let mesh = MeshDesc::new(render_plain::object_layout(), vertices, cut.indices.clone(), vec![part], bounds)
            // One slot that no node of the model moves.
            .with_nodes(Arc::from([u16::MAX]));
        Some((Arc::new(cut), mesh))
    }

    /// Which instances are which sheets, for a view to leave out those the
    /// editor hides.
    pub(crate) fn switches(&self) -> SheetSwitches {
        let mut rows: Vec<(u32, ObjectIndex, u16)> = self.sheets.iter().map(|sheet| (sheet.slot, sheet.object, sheet.sheet)).collect();
        rows.sort_unstable_by_key(|(slot, _, _)| *slot);
        SheetSwitches { rows }
    }

    /// Hands on the vertices of the sheets that have moved.
    pub(crate) fn follow(&mut self, world: WorldRef<'_>, sim: &mut SimWorld) {
        let SimWorld { dynamic, effects, .. } = sim;
        for (sheet, key) in self.running(effects) {
            if sheet.key != Some(key) {
                sheet.key = Some(key);
                sheet.seen = 0;
            }
            let Some((revision, vertices)) = effects.cloths.moved(key, sheet.seen) else { continue };
            sheet.seen = revision;
            let to_object = affine_inverse(&world.objects.row(sheet.object).transform);
            if let Some(bytes) = sheet.cut.packed(vertices, &to_object) {
                dynamic.set(sheet.mesh, bytes, None);
            }
        }
    }

    /// The sheets that are being moved, each with its part. An object that wears
    /// one cloth twice has its sheets in the order of the parts.
    fn running(&mut self, effects: &EffectWorld) -> Vec<(&mut Sheet, PartKey)> {
        let mut keys: Vec<Option<PartKey>> = vec![None; self.sheets.len()];
        for part in effects.cloths.parts() {
            let Some(object) = part.now.object else { continue };
            let worn = |(sheet, key): (&Sheet, &Option<PartKey>)| key.is_none() && sheet.object == object && sheet.cut.tag == part.definition.tag;
            if let Some(at) = self.sheets.iter().zip(&keys).position(worn) {
                keys[at] = Some(part.key);
            }
        }
        self.sheets.iter_mut().zip(keys).filter_map(|(sheet, key)| Some((sheet, key?))).collect()
    }
}

impl LayerOutput for ClothLayer {
    /// After the driver has merged the layers.
    fn rebase(&mut self, at: SceneBase) {
        for sheet in &mut self.sheets {
            sheet.mesh.0 += at.mesh;
            sheet.slot += at.instance;
        }
    }

    fn sheets(&self) -> Option<SheetSwitches> {
        Some(self.switches())
    }
}

/// The place in its definition's `cloths` of a sheet that `source` hung.
fn sheet_of(source: CarriedSource) -> u16 {
    match source {
        CarriedSource::Widget { index } => index,
        CarriedSource::Attachment { .. } | CarriedSource::Effect(_) | CarriedSource::Particle { .. } => u16::MAX,
    }
}

/// Which instance is which sheet of which object: what a view and the shadow
/// pass ask to leave out the sheets the editor hides
/// ([`ObjectStates::sheet_shown`]). Kept in the world's assets
/// (`LevelAssets::sheets`), where both reach it, since the layer itself goes to
/// the frame's features.
#[derive(Debug, Clone, Default)]
pub struct SheetSwitches {
    /// By slot, ascending.
    rows: Vec<(u32, ObjectIndex, u16)>,
}

impl SheetSwitches {
    /// Whether the instance at `slot` is a sheet that the editor hides.
    pub(crate) fn hides(&self, slot: u32, states: &ObjectStates) -> bool {
        let Ok(at) = self.rows.binary_search_by_key(&slot, |(own, _, _)| *own) else { return false };
        let (_, object, sheet) = self.rows[at];
        !states.sheet_shown(object, sheet)
    }

    /// Leaves out of `instances` the sheets the editor hides.
    pub(crate) fn leave_out(&self, instances: &mut Vec<(u32, f32)>, states: &ObjectStates) {
        if !self.rows.is_empty() {
            instances.retain(|(slot, _)| !self.hides(*slot, states));
        }
    }

    /// Takes in the rows of another layer, rebased already.
    pub(crate) fn extend(&mut self, other: &SheetSwitches) {
        self.rows.extend_from_slice(&other.rows);
        self.rows.sort_unstable_by_key(|(slot, _, _)| *slot);
    }
}

macro_rules! cloth_feature {
    ($($game:ty),+) => {$(
        impl FrameFeature<$game> for ClothLayer {
            fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
                self.follow(cx.world, sim);
            }

            /// The stages of the objects draw the sheets.
            fn stages(&self, _cx: &FrameContext<'_>, _out: &mut StageList<$game>) {}
        }
    )+};
}

cloth_feature!(Halo1Game, Halo2Game, Halo3Game, ReachGame, Halo4Game);

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(layout: LevelVertexLayout, basis: ClothSheetBasis) -> Cut {
        Cut { tag: TagReference::default(), pack: SheetPack::Game(layout), basis, front: 2, uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], indices: vec![0, 1, 2] }
    }

    fn sheet(places: [[f32; 3]; 3]) -> [ClothVertex; 3] {
        places.map(|position| ClothVertex { position, normal: [0.0, 1.0, 0.0], tangent: [1.0, 0.0, 0.0] })
    }

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|axis| (a[axis] - b[axis]).abs() < 1e-3)
    }

    /// The cloth world moves a sheet in the world; its instance has the
    /// transform of its object. Applied to what is packed, that gives the world's
    /// vertices again, in every game's layout.
    #[test]
    fn a_moved_sheet_is_packed_in_the_space_of_its_object() {
        // Twice the size, a quarter turn about z, then away from the origin.
        let object = [0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 30.0, 40.0, 50.0];
        let places = [[31.0, 40.0, 50.0], [30.0, 42.0, 50.0], [30.0, 40.0, 57.0]];
        let to_object = affine_inverse(&object);
        for layout in [LevelVertexLayout::Skinned, LevelVertexLayout::ReachSkinned, LevelVertexLayout::Halo4Skinned] {
            let geometry = cut(layout, ClothSheetBasis::RestNormal).geometry(&sheet(places), &to_object);
            let geometry = geometry.expect("no tag is read").expect("the sheet has as many vertices as the cut");
            let mesh = geometry.mesh(0).expect("one mesh");
            assert_eq!(mesh.pieces.len(), 1);
            assert_eq!(mesh.pieces[0].indices.iter().collect::<Vec<_>>(), [0, 1, 2]);
            let view = mesh.pieces[0].view();
            for (at, place) in (0..).zip(places) {
                assert!(near(transform_point(&object, view.position(at)), place), "{layout:?} {at}: {:?}", view.position(at));
                // A unit vector stays one, whatever the size of the object.
                assert!(near(view.normal(at), [1.0, 0.0, 0.0]), "{layout:?} {at}: {:?}", view.normal(at));
                assert!(near(view.tangent(at), [0.0, -1.0, 0.0]), "{layout:?} {at}: {:?}", view.tangent(at));
            }
        }
    }

    /// A view leaves out the instance of a sheet the editor hides, and only
    /// that one; rebased, the switches follow their instances.
    #[test]
    fn a_hidden_sheet_is_left_out_of_the_view() {
        use blam_sim::animations::clip_poses::ObjectClips;
        use blam_sim::objects::object_placement::{LevelObjects, test_placed_object};
        use blam_sim::tag_files::test_kits;
        use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
        let objects = LevelObjects {
            game: GameId::HaloReach,
            objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)],
            ..LevelObjects::default()
        };
        let tags = test_kits::documents(GameId::HaloReach, Vec::new()).tags();
        let mut states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
        let object = ObjectIndex(0);
        let switches = SheetSwitches { rows: vec![(13, object, 0), (15, object, 1)] };
        let shown = |switches: &SheetSwitches, states: &ObjectStates| {
            let mut instances = vec![(2, 1.0), (13, 1.0), (15, 1.0)];
            switches.leave_out(&mut instances, states);
            instances.into_iter().map(|(slot, _)| slot).collect::<Vec<u32>>()
        };
        assert_eq!(shown(&switches, &states), [2, 13, 15]);
        states.set_sheet_shown(object, 1, false);
        assert_eq!(shown(&switches, &states), [2, 13], "the second sheet alone is left out");
        assert!(!switches.hides(2, &states), "what is no sheet stays");
        states.set_sheet_shown(object, 1, true);
        assert_eq!(shown(&switches, &states), [2, 13, 15]);
    }

    /// The merge gathers every look's sheets into the world's assets, where the
    /// views and the shadow pass read the one switch: a sheet hidden there is
    /// what `hides` names, with game shaders or without.
    #[test]
    fn a_loaded_worlds_sheets_are_in_its_assets() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::test_kits;

        use crate::main::load_pool::{Cancel, LoadPool};
        use crate::main::preview_load::{LoadOptions, LoadServices, ObjectRequest, PreviewLoad};

        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tag = kit.tags().key((b"weap", r"objects\weapons\multiplayer\flag\flag")).expect("flag");
        for game_shaders in [false, true] {
            let services = LoadServices {
                kit: kit.clone(),
                shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
                sink: None,
                cancel: Cancel::default(),
                progress: Arc::default(),
                pool: LoadPool::single(),
            };
            let options = LoadOptions { game_shaders, ..LoadOptions::default() };
            let loaded = PreviewLoad::new(services)
                .object(ObjectRequest { tag: tag.clone(), settings: Default::default(), decorators: Default::default(), options, foreign: None })
                .expect("the flag loads");
            let world = &loaded.world;
            let (slot, row) = world.instances.iter().find(|(_, row)| row.tags.intersects(CLOTH)).expect("the flag's sheet");
            let rows = &world.assets.sheets.rows;
            let &(_, object, sheet) = rows.iter().find(|(own, _, _)| *own == slot).expect("the world knows the sheet");
            assert_eq!(row.object, Some(object));
            let mut states = ObjectStates::clone(&world.objects);
            assert!(!world.assets.sheets.hides(slot, &states), "game shaders {game_shaders}");
            states.set_sheet_shown(object, sheet, false);
            assert!(world.assets.sheets.hides(slot, &states), "game shaders {game_shaders}: the hidden sheet is named");
        }
    }

    /// A plain sheet packs every vertex in the plain object layout: place,
    /// normal and texture coordinate first, one full weight on the slot no
    /// node moves.
    #[test]
    fn a_plain_sheet_packs_the_plain_object_layout() {
        let cut = Cut { pack: SheetPack::Plain, ..cut(LevelVertexLayout::Skinned, ClothSheetBasis::RestNormal) };
        assert_eq!(render_plain::object_layout().stride as usize, PLAIN_STRIDE);
        let places = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let bytes = cut.plain_vertices(&sheet(places), &IDENTITY_TRANSFORM).expect("as many vertices as the cut");
        assert_eq!(bytes.len(), 3 * PLAIN_STRIDE);
        let float = |at: usize| f32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap());
        let second = PLAIN_STRIDE / 4;
        assert_eq!([float(second), float(second + 1), float(second + 2)], places[1]);
        assert_eq!([float(second + 6), float(second + 7)], [1.0, 0.0], "its texture coordinate");
        assert_eq!([float(second + 18), float(second + 19)], [1.0, 0.0], "one full weight");
        assert!(cut.plain_vertices(&sheet(places)[..2], &IDENTITY_TRANSFORM).is_none());
        assert!(cut.geometry(&sheet(places), &IDENTITY_TRANSFORM).is_ok_and(|geometry| geometry.is_none()), "no game layout");
    }

    #[test]
    fn vertices_of_another_sheet_are_refused() {
        let cut = cut(LevelVertexLayout::Skinned, ClothSheetBasis::RestNormal);
        let packed = cut.geometry(&sheet([[0.0; 3]; 3])[..2], &IDENTITY_TRANSFORM);
        assert!(matches!(packed, Ok(None)));
    }

    #[test]
    fn each_game_turns_the_back_side_its_own_way() {
        let vertex = ClothVertex { position: [0.0; 3], normal: [0.0, 1.0, 0.0], tangent: [1.0, 0.0, 0.0] };
        let sides = |basis| [false, true].map(|back| binormal(basis, &vertex, back));
        assert_eq!(sides(ClothSheetBasis::TurnsOver), [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
        assert_eq!(sides(ClothSheetBasis::BinormalTurns), [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]);
        assert_eq!(sides(ClothSheetBasis::RestNormal), [[0.0, 0.0, -1.0]; 2]);
    }
}
