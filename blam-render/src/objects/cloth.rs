//! The sheets that objects wear: the `cloth` tags of Halo 2 to Halo 2
//! Anniversary and Halo CE's `flag`, in a level and on an opened object.
//!
//! [`ClothWorld`](blam_sim::objects::cloth::ClothWorld) moves them; this layer
//! gives each one a mesh and an instance and hands the moved vertices on. A sheet
//! is an instance of the object that wears it, so it has that object's light,
//! cubemap, pick and cluster, is culled by its sphere and leaves with its model
//! (Halo 2 0x6732C0 drops both). Its vertices are moved in the world and drawn in
//! the space of the object, over one matrix that is the object's own.
//!
//! No sheet is stepped here, so none is packed that did not move. Halo CE lets a
//! flag rest once no view has shown it for five ticks (0x732AD0, 0x732A00), Halo
//! 3 and ODST step a far sheet less often (0x1409E3BE0, 0x140A8A490): both are
//! [`ClothWorld`](blam_sim::objects::cloth::ClothWorld)'s, which knows every
//! view's eye.

use std::sync::Arc;

use blam_sim::effects::effect_world::{EffectWorld, PartKey};
use blam_sim::objects::cloth::rules::ClothSheetBasis;
use blam_sim::objects::cloth::{ClothDefinition, ClothVertex, ClothWorld};
use blam_sim::objects::object_definitions::ObjectModel;
use blam_sim::objects::object_placement::ObjectIndex;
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

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPoint};
use crate::render::render_object_model::{ModelRules, ObjectModelBuilder, PartRequest};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_surface_library::SurfaceLibrary;
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo4Game, ReachGame};
use crate::render_methods::render_method_submit::MaterialId;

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
    layout: LevelVertexLayout,
    basis: ClothSheetBasis,
    /// Vertices of the front side. Those of the back, where there is one, follow.
    front: usize,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

/// The vertices an object of the game is drawn with.
fn object_layout(game: GameId) -> LevelVertexLayout {
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 => {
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
        let sheet = SheetMesh { layout: self.layout, vertices: vertices.collect(), indices: &self.indices };
        build_render_geometry(&sheet, &GeometryParams::level(), 1, &|_| ()).map(Some)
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
            layout: object_layout(cx.known_game()?),
            basis: definition.rules.sheet_basis,
            front: definition.places.len(),
            uvs: sheet.uvs,
            indices: sheet.indices,
        };
        let Some(geometry) = cut.geometry(&sheet.vertices, &IDENTITY_TRANSFORM)? else { return Ok(None) };
        let Some(mesh) = geometry.mesh(0) else { return Ok(None) };
        // Halo CE's flag has a red shader for an object of team 0 and a blue one
        // for all others (`flag_render_proper`). No object here has a team.
        let shader = match &definition.flag {
            Some(flag) => flag.shaders.iter().flatten().next(),
            None => definition.shader.as_ref(),
        };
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

        let made = library.build(cx, sink, |key| rules.material(materials, key).into_iter().collect())?;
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
            sink.instance(Instance {
                mesh,
                transform: state.transform,
                lighting: InstanceLighting::None,
                fade: FadeRange::default(),
                cubemap: objects.get(object).and_then(|row| row.cubemap).map(|cubemap| cubemap.bitmap_index),
                cluster: state.cluster.map(|at| (at.bsp, at.cluster)),
                tags: DrawableTags::OBJECT.union(CLOTH),
                pick: PickId::object(object.0),
                object: Some(object),
                parts: PartChoice::All,
                layer: Layer::Objects,
            });
            sheets.push(Sheet { object, cut: Arc::clone(&cut.cut), mesh, key: None, seen: 0 });
        }
        Ok((!sheets.is_empty()).then_some(Self { sheets }))
    }

    /// After the driver has merged the layers.
    pub(crate) fn rebase(&mut self, at: SceneBase) {
        for sheet in &mut self.sheets {
            sheet.mesh.0 += at.mesh;
        }
    }

    /// Hands on the vertices of the sheets that have moved.
    fn follow(&mut self, world: WorldRef<'_>, sim: &mut SimWorld) {
        let SimWorld { dynamic, effects, .. } = sim;
        for (sheet, key) in self.running(effects) {
            if sheet.key != Some(key) {
                sheet.key = Some(key);
                sheet.seen = 0;
            }
            let Some((revision, vertices)) = effects.cloths.moved(key, sheet.seen) else { continue };
            sheet.seen = revision;
            let to_object = affine_inverse(&world.objects.row(sheet.object).transform);
            // Nothing is read from a tag, so nothing can fail but the count.
            let Ok(Some(geometry)) = sheet.cut.geometry(vertices, &to_object) else { continue };
            if let Some(piece) = geometry.mesh(0).and_then(|mesh| mesh.pieces.first()) {
                dynamic.set(sheet.mesh, Arc::from(piece.vertices.bytes()), None);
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
        Cut { tag: TagReference::default(), layout, basis, front: 2, uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], indices: vec![0, 1, 2] }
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
