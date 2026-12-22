//! The copies a Halo 2 level's dynamic lights and lightmap shadows draw: a
//! light's receivers, a shadow's silhouette and its receivers. Each is a
//! drawable of the level over again, in its place, its parts drawn by the
//! pass their shaders have for it. The level build and a live edit
//! (`followers`) place them through the same [`CopyPlacer`].

use blam_sim::objects::lights_halo2::light_reaches;
use blam_sim::render::render_lightmap_shadows_halo2::Halo2ShadowCaster;

use super::*;
use crate::main::main_game::LoadedLevel;
use crate::render::render_light_suppression_halo2::H2LightLevel;
use crate::render::render_lightmap_shadows_halo2::{H2ShadowApplies, H2ShadowCaster, SHADOW_MIRROR, SHADOW_RECEIVER, box_meets, copy_mesh_over};
use crate::render::render_lights_halo2::LIGHT_RECEIVER;

/// A part as a copy draws it: its shader, its first index and how many.
pub(super) type DrawnPart = (String, u32, u32);

/// Each mesh's copy for a pass, made once; none for a mesh with no such
/// pass.
pub(super) type CopyMeshes = HashMap<(MeshId, CopyPass), Option<MeshId>>;

/// A structure copy or an object that lights and shadows can reach.
#[derive(Debug, Clone)]
pub(super) struct H2Surface {
    pub(super) instance: u32,
    pub(super) mesh: MeshId,
    /// The object's index in the level's list; none for structure.
    pub(super) object: Option<usize>,
    /// Its parts on list 0.
    pub(super) parts: Arc<[DrawnPart]>,
    /// Drawn in a hologram group, which no dynamic light lights
    /// ([`ModelLightData`]).
    pub(super) in_hologram_group: bool,
}

impl H2Surface {
    /// What `record`'s object draws; none for one with no model.
    pub(super) fn of_object(record: &H2ObjectRecord) -> Option<Self> {
        let (instance, mesh) = record.drawn?;
        Some(Self { instance, mesh, object: Some(record.object), parts: Arc::clone(&record.light.batches), in_hologram_group: record.light.in_hologram_group })
    }

    /// Its object, as an edit names it.
    pub(super) fn owner(&self) -> Option<u32> {
        self.object.and_then(|object| u32::try_from(object).ok())
    }

    /// The lightmap mode a light's passes over it are read for.
    fn mode(&self) -> H2LightmapMode {
        if self.object.is_some() { H2LightmapMode::Dynamic } else { H2LightmapMode::Default }
    }
}

/// What a level's copies are made from, and the meshes and materials made so
/// far.
#[derive(Default)]
pub(super) struct SurfaceCopies {
    /// The structure's surfaces, then the objects'.
    pub(super) surfaces: Vec<H2Surface>,
    pub(super) meshes: CopyMeshes,
    pub(super) materials: CopyMaterials,
}

/// What a copy is drawn for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CopyPass {
    /// A light of this `diffuse contrast`.
    Light { contrast: u8 },
    /// A shadow's silhouette.
    ShadowCaster,
    ShadowReceiver,
}

impl CopyPass {
    fn tags(self) -> DrawableTags {
        match self {
            Self::Light { .. } => LIGHT_RECEIVER,
            Self::ShadowCaster => SHADOW_MIRROR,
            Self::ShadowReceiver => SHADOW_RECEIVER,
        }
    }
}

/// The lightmap shadows' materials.
pub(super) struct H2ShadowPasses {
    pub(super) generate: Arc<dyn MaterialPasses>,
    pub(super) applies: H2ShadowApplies,
}

/// The materials a part's copy draws, one after the other.
type PartMaterials = Arc<[Arc<dyn MaterialPasses>]>;

/// The materials copies draw, by the shader of the part copied, each built
/// once, whichever scene draws it.
#[derive(Default)]
pub(super) struct CopyMaterials {
    built: HashMap<(String, CopyPass, H2LightmapMode), PartMaterials>,
    /// None in a level whose objects cast no shadow.
    pub(super) shadows: Option<H2ShadowPasses>,
}

impl CopyMaterials {
    /// What a copy for `pass` of a part of `path`'s shader draws.
    fn over(&mut self, path: &str, pass: CopyPass, mode: H2LightmapMode, builder: &mut CopyBuilder<'_>, notes: &mut Vec<String>) -> PartMaterials {
        let key = (path.to_ascii_lowercase(), pass, mode);
        if let Some(known) = self.built.get(&key) {
            return Arc::clone(known);
        }
        let materials = builder.materials(notes);
        let built = match pass {
            CopyPass::Light { contrast } => materials.light_passes(path, contrast, mode, notes),
            CopyPass::ShadowCaster | CopyPass::ShadowReceiver => {
                let layers = materials.resolver.shadow_layers(path);
                match &mut self.shadows {
                    Some(shadows) if pass == CopyPass::ShadowCaster && layers.generate => vec![Arc::clone(&shadows.generate)],
                    Some(shadows) if pass == CopyPass::ShadowReceiver && layers.apply => vec![shadows.applies.over(materials.resolver.depth_bias(path))],
                    _ => Vec::new(),
                }
            }
        };
        let built = PartMaterials::from(built);
        self.built.insert(key, Arc::clone(&built));
        built
    }
}

/// Builds what [`CopyMaterials`] does not hold yet.
pub(super) enum CopyBuilder<'a> {
    /// The level build's own.
    Level(&'a mut Materials),
    /// One made when an edit first needs it: most edits reach only shaders
    /// the level already copied.
    Edit { level: &'a LoadedLevel, part: &'a Halo2Part, made: Option<Box<Materials>> },
    /// A test's materials are all built.
    #[cfg(test)]
    Built,
}

impl CopyBuilder<'_> {
    fn materials(&mut self, notes: &mut Vec<String>) -> &mut Materials {
        match self {
            Self::Level(materials) => materials,
            Self::Edit { level, part, made } => made.get_or_insert_with(|| {
                let mut materials = Materials::new(&level.source.host, &level.source.tag_source(), Arc::clone(&part.instances), Some(*part));
                materials.read_light_falloff(notes);
                Box::new(materials)
            }),
            #[cfg(test)]
            Self::Built => panic!("a shader the test did not build"),
        }
    }
}

/// What a receiver of `light` draws by, at the level its view gives it.
pub(super) fn receiver_data(light: &H2DynamicLight, level: Option<Arc<H2LightLevel>>) -> H2InstanceData {
    H2InstanceData { light: Some(light.draw_light()), effect_light: light.effect.clone(), light_level: level, ..H2InstanceData::default() }
}

/// `passes`' place in `materials`, at their end the first time.
fn material_id(materials: &mut Vec<MaterialEntry>, passes: &Arc<dyn MaterialPasses>) -> MaterialId {
    let known = materials.iter().rposition(|entry| Arc::ptr_eq(&entry.passes, passes));
    let at = known.unwrap_or_else(|| {
        materials.push(MaterialEntry { passes: Arc::clone(passes) });
        materials.len() - 1
    });
    MaterialId(at as u32)
}

/// Places copies at the end of a scene. They are tagged for the rig, which
/// no cull keeps: the light and shadow stages name their own.
pub(super) struct CopyPlacer<'a> {
    pub(super) scene: &'a mut Scene,
    pub(super) meshes: &'a mut CopyMeshes,
    pub(super) materials: &'a mut CopyMaterials,
    pub(super) builder: CopyBuilder<'a>,
    pub(super) notes: &'a mut Vec<String>,
}

impl CopyPlacer<'_> {
    /// `surface`'s mesh as `pass` draws it.
    fn mesh(&mut self, surface: &H2Surface, pass: CopyPass) -> Option<MeshId> {
        let key = (surface.mesh, pass);
        if let Some(&known) = self.meshes.get(&key) {
            return known;
        }
        let mut ranges = Vec::new();
        for (path, start, count) in surface.parts.iter() {
            for passes in self.materials.over(path, pass, surface.mode(), &mut self.builder, self.notes).iter() {
                ranges.push((*start, *count, material_id(&mut self.scene.materials, passes)));
            }
        }
        let built = copy_mesh_over(&self.scene.meshes[surface.mesh.0 as usize].desc, &ranges).map(|desc| {
            self.scene.meshes.push(MeshEntry { desc });
            MeshId(self.scene.meshes.len() as u32 - 1)
        });
        self.meshes.insert(key, built);
        built
    }

    /// `surface` over again for `pass`, where it is now: the copy's
    /// instance.
    fn place(&mut self, surface: &H2Surface, pass: CopyPass) -> Option<u32> {
        let mesh = self.mesh(surface, pass)?;
        let copy = Instance { mesh, tags: pass.tags(), ..self.scene.instances[surface.instance as usize].clone() };
        self.scene.instances.push(copy);
        Some(self.scene.instances.len() as u32 - 1)
    }

    /// `surface`'s bounds where it is now.
    fn placed_bounds(&self, surface: &H2Surface) -> Aabb {
        self.scene.meshes[surface.mesh.0 as usize].desc.bounds.transformed(&self.scene.instances[surface.instance as usize].transform)
    }

    /// The receivers of `light`, the level's `index`th: those of `surfaces`
    /// its sphere meets.
    pub(super) fn light_receivers<'s>(&mut self, index: usize, light: &H2DynamicLight, surfaces: impl IntoIterator<Item = &'s H2Surface>) -> Vec<H2LightReceiver> {
        let pass = CopyPass::Light { contrast: light.definition.diffuse_contrast };
        let mut out = Vec::new();
        for surface in surfaces {
            if surface.in_hologram_group || surface.object.is_some_and(|object| light.ignores_object(object)) {
                continue;
            }
            let bounds = self.scene.meshes[surface.mesh.0 as usize].desc.bounds;
            if !light_reaches(light.position, light.shine.radius, &bounds, &self.scene.instances[surface.instance as usize].transform) {
                continue;
            }
            let Some(instance) = self.place(surface, pass) else { continue };
            let copy = &self.scene.instances[instance as usize];
            let sphere = self.scene.meshes[copy.mesh.0 as usize].local_sphere().transformed(&copy.transform);
            out.push(H2LightReceiver { instance, source: surface.instance, light: index, sphere, fade: copy.fade });
        }
        out
    }

    /// The copies `caster`'s shadow falls on: those of `surfaces` its box
    /// meets, but never its own object (`lightmap_non_self_shadowing`).
    pub(super) fn shadow_receivers<'s>(&mut self, caster: &Halo2ShadowCaster, surfaces: impl IntoIterator<Item = &'s H2Surface>) -> Vec<u32> {
        let mut out = Vec::new();
        for surface in surfaces {
            if surface.object != Some(caster.object) && box_meets(&caster.light, &self.placed_bounds(surface)) {
                out.extend(self.place(surface, CopyPass::ShadowReceiver));
            }
        }
        out
    }

    /// The shadow of `caster`, drawn by `own`, over `surfaces`; none where
    /// nothing of it casts, or nothing takes it.
    pub(super) fn shadow<'s>(&mut self, caster: Halo2ShadowCaster, own: &H2Surface, surfaces: impl IntoIterator<Item = &'s H2Surface>) -> Option<H2ShadowCaster> {
        self.mesh(own, CopyPass::ShadowCaster)?;
        let receivers = self.shadow_receivers(&caster, surfaces);
        if receivers.is_empty() {
            return None;
        }
        let mirror = self.place(own, CopyPass::ShadowCaster)?;
        Some(H2ShadowCaster { caster, mirror, receivers })
    }
}

/// Copies over the unit boxes of objects, for tests here and in
/// `followers`: every shader's materials are built, so no kit is read.
#[cfg(test)]
pub(super) mod test_support {
    use super::*;
    use crate::render::render_lightmap_shadows_halo2::H2ShadowGenerateMaterial;

    pub(in super::super) const SHADER: &str = "a\\plain";

    /// The materials of `SHADER`, over structure and objects.
    pub(in super::super) fn materials() -> CopyMaterials {
        let mut out = CopyMaterials::default();
        for pass in [CopyPass::Light { contrast: 0 }, CopyPass::ShadowCaster, CopyPass::ShadowReceiver] {
            let material: Arc<dyn MaterialPasses> = Arc::new(H2ShadowGenerateMaterial::new(Arc::default()));
            for mode in [H2LightmapMode::Default, H2LightmapMode::Dynamic] {
                out.built.insert((SHADER.to_owned(), pass, mode), Arc::from(vec![Arc::clone(&material)]));
            }
        }
        out
    }

    /// Unit boxes centered at each of `at`, one mesh between them, each
    /// with the object it draws.
    pub(in super::super) fn surfaces(at: &[([f32; 3], Option<usize>)]) -> (Scene, Vec<H2Surface>) {
        let mut scene = Scene::default();
        scene.meshes.push(MeshEntry {
            desc: MeshDesc {
                layout: h2_level_layout(),
                vertices: Arc::from(Vec::<u8>::new()),
                indices: Arc::from(vec![0, 1, 2]),
                parts: Vec::new(),
                streams: Vec::new(),
                bounds: Aabb { min: [-0.5; 3], max: [0.5; 3] },
            },
        });
        let parts: Arc<[DrawnPart]> = Arc::from(vec![(SHADER.to_owned(), 0, 3)]);
        let surfaces = (0u32..)
            .zip(at)
            .map(|(instance, &(center, object))| {
                scene.instances.push(Instance {
                    mesh: MeshId(0),
                    transform: blam_tags::math::matrix_math::translation(center),
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: None,
                    tags: DrawableTags::OBJECT,
                    pick: object.map_or(PickId::NONE, |object| PickId::object(object as u32)),
                });
                H2Surface { instance, mesh: MeshId(0), object, parts: Arc::clone(&parts), in_hologram_group: false }
            })
            .collect();
        (scene, surfaces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy is its surface's own place and indices with the pass's tags
    /// and material; the surfaces of one mesh share the copy's, and a scene
    /// that already has the material gets no second.
    #[test]
    fn a_copy_shares_its_surfaces_mesh_and_place() {
        let (mut scene, surfaces) = test_support::surfaces(&[([0.0; 3], None), ([4.0, 0.0, 0.0], Some(7))]);
        let (mut meshes, mut materials, mut notes) = (CopyMeshes::new(), test_support::materials(), Vec::new());
        let mut placer = CopyPlacer { scene: &mut scene, meshes: &mut meshes, materials: &mut materials, builder: CopyBuilder::Built, notes: &mut notes };
        let copies: Vec<u32> = surfaces.iter().filter_map(|surface| placer.place(surface, CopyPass::ShadowReceiver)).collect();
        // The mesh made again draws the material the scene has.
        placer.meshes.clear();
        let again = placer.place(&surfaces[1], CopyPass::ShadowReceiver).expect("a copy");
        assert_eq!(copies, [2, 3]);
        let copy = &scene.instances[3];
        assert_eq!((copy.transform, copy.pick, copy.tags), (scene.instances[1].transform, PickId::object(7), SHADOW_RECEIVER));
        assert_eq!((scene.instances[2].mesh, copy.mesh), (MeshId(1), MeshId(1)));
        assert_eq!((scene.instances[again as usize].mesh, scene.meshes.len(), scene.materials.len()), (MeshId(2), 3, 1));
        let (source, drawn) = (&scene.meshes[0].desc, &scene.meshes[1].desc);
        assert!(Arc::ptr_eq(&source.vertices, &drawn.vertices) && Arc::ptr_eq(&source.indices, &drawn.indices));
        assert_eq!(drawn.parts.iter().map(|part| (part.index_start, part.index_count, part.material)).collect::<Vec<_>>(), [(0, 3, MaterialId(0))]);
    }
}
