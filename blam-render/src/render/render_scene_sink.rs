//! Where every builder puts what it makes: [`SceneSink`] takes meshes,
//! materials and instances and gives back the number each of them has.
//!
//! What a number means depends on who asked for it:
//!
//! - A layer of a load builds with a base of 0. Its numbers count within the
//!   layer until the driver has merged the layers, and then the layer's own
//!   output moves them ([`LayerOutput::rebase`]).
//! - An edit builds with the base of the world it will join, so its numbers
//!   are final at once.
//! - After the merge ([`SceneSink::over`]) the sink holds the whole world, so
//!   every number read and given is final.
//!
//! A builder keeps the numbers it was given. It never looks in the sink's scene
//! for what an earlier call made: in an edit that is not there.

use crate::main::preview_load::{LayerOutput, LoadError, SceneBase, ScenePart};
use crate::render::render_instance::Instance;
use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId};
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

/// A scene under construction, and what the world it will join already has.
#[derive(Default)]
pub struct SceneSink {
    /// What was made so far. Its box is the builder's to set: the sink does not
    /// know which instances count for it.
    pub scene: Scene,
    /// Added to every number the sink gives.
    pub base: SceneBase,
}

impl SceneSink {
    pub fn new(base: SceneBase) -> Self {
        Self { scene: Scene::default(), base }
    }

    pub fn mesh(&mut self, mesh: MeshDesc) -> MeshId {
        let id = MeshId(self.base.mesh + self.scene.meshes.len() as u32);
        self.scene.meshes.push(MeshEntry { desc: mesh });
        id
    }

    pub fn material(&mut self, material: MaterialEntry) -> MaterialId {
        let id = MaterialId(self.base.material + self.scene.materials.len() as u32);
        self.scene.materials.push(material);
        id
    }

    /// The instance's slot.
    pub fn instance(&mut self, row: Instance) -> u32 {
        let slot = self.base.instance + self.scene.instances.len() as u32;
        self.scene.instances.push(row);
        slot
    }

    pub(crate) fn mesh_desc<'a>(&'a self, id: MeshId, existing: Option<&'a [MeshEntry]>) -> Option<&'a MeshDesc> {
        let entry = match id.0.checked_sub(self.base.mesh) {
            Some(at) => self.scene.meshes.get(at as usize),
            None => existing?.get(id.0 as usize),
        };
        entry.map(|entry| &entry.desc)
    }

    pub(crate) fn material_entry<'a>(&'a self, id: MaterialId, existing: Option<&'a [MaterialEntry]>) -> Option<&'a MaterialEntry> {
        match id.0.checked_sub(self.base.material) {
            Some(at) => self.scene.materials.get(at as usize),
            None => existing?.get(id.0 as usize),
        }
    }

    /// Into what a layer's build returns. `output`: what the layer keeps that
    /// names meshes, materials or instances.
    pub fn into_part(self, output: Option<Box<dyn LayerOutput>>) -> ScenePart {
        ScenePart { scene: self.scene, output }
    }

    /// Runs `f` with a sink over a merged scene, for what draws the meshes of
    /// other layers again: every number read and given is final. The scene is
    /// back in `scene` afterwards, with what was added, also when `f` fails.
    pub fn over<T>(
        scene: &mut Scene,
        f: impl FnOnce(&mut SceneSink) -> Result<T, LoadError>,
    ) -> Result<T, LoadError> {
        let mut sink = Self { scene: std::mem::take(scene), base: SceneBase::default() };
        let result = f(&mut sink);
        *scene = sink.scene;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
    use blam_tags::math::real_math::Aabb;

    fn mesh() -> MeshDesc {
        MeshDesc::new(position_layout(), vec![0u8; 36], vec![0u32, 1, 2], Vec::new(), Aabb::default())
    }

    #[test]
    fn numbers_count_on_from_the_base() {
        let mut sink = SceneSink::new(SceneBase { mesh: 7, material: 3, instance: 5 });
        assert_eq!(sink.mesh(mesh()), MeshId(7));
        assert_eq!(sink.mesh(mesh()), MeshId(8));
        assert_eq!(sink.scene.meshes.len(), 2);
    }

    /// A failure in the middle must not lose the world the other layers built.
    #[test]
    fn a_merged_scene_comes_back_after_a_failure() {
        let mut layers = SceneSink::default();
        layers.mesh(mesh());
        let mut scene = layers.into_part(None).scene;
        let result: Result<(), _> = SceneSink::over(&mut scene, |sink| {
            assert_eq!(sink.mesh(mesh()), MeshId(1));
            Err(LoadError::Cancelled)
        });
        assert!(matches!(result, Err(LoadError::Cancelled)));
        assert_eq!(scene.meshes.len(), 2);
        let added = SceneSink::over(&mut scene, |sink| Ok(sink.mesh(mesh())));
        assert!(matches!(added, Ok(MeshId(2))));
    }
}
