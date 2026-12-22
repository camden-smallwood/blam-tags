//! What a frame draws: meshes, their instances, objects, materials and
//! constant sets, as plain data. Owned by B-2.


use blam_sim::render::render_view::posed_on;
use blam_tags::math::real_math::Aabb;
use std::sync::{Arc, RwLock};
use crate::rasterizer::rasterizer_constants::ConstantSets;
use crate::render::render_instance::Instance;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_objects::ObjectInstance;

/// A frame's whole scene.
#[derive(Default)]
pub struct Scene {
    pub meshes: Vec<MeshEntry>,
    pub instances: Vec<Instance>,
    pub objects: Vec<ObjectInstance>,
    pub materials: Vec<MaterialEntry>,
    pub constants: ConstantSets,
    pub bounds: Aabb,
    /// Per-instance motion and posed sort points, by index. Each frame's
    /// record takes the motion's transform at the view's time in place of
    /// the instance's own, and an instance whose motion has none then is not
    /// drawn (PROJ: a projectile's lens flare). Empty for most scenes.
    pub moving: std::collections::HashMap<u32, std::sync::Arc<dyn InstanceMotion>>,
}

/// Where an instance that moves with the clock is ([`Scene::moving`]).
pub trait InstanceMotion: Send + Sync {
    /// Its transform at `time` (the scene's view time), or none while it
    /// is not there.
    fn transform_at(&self, time: f32) -> Option<[f32; 12]>;

    /// Whether it places the instance. One that only poses sort points does
    /// not: the instance stays where its own transform puts it, and
    /// [`Self::transform_at`] is not asked.
    fn places_instance(&self) -> bool {
        true
    }

    /// The part's sort point in instance space at `time`, before placement.
    fn pose_sort_point(&self, _part: usize, point: [f32; 3], _time: f32) -> [f32; 3] {
        point
    }
}

/// An instance's motion carried by an edit that moved what it belongs to:
/// `by` after the motion's own transform.
pub struct MovedMotion {
    pub motion: Arc<dyn InstanceMotion>,
    pub by: [f32; 12],
}

impl InstanceMotion for MovedMotion {
    fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
        self.motion.transform_at(time).map(|transform| blam_tags::math::matrix_math::compose(&self.by, &transform))
    }

    fn places_instance(&self) -> bool {
        self.motion.places_instance()
    }

    fn pose_sort_point(&self, part: usize, point: [f32; 3], time: f32) -> [f32; 3] {
        self.motion.pose_sort_point(part, point, time)
    }
}

/// An object preview's sort points follow the frame's pose while the
/// instance stays put. The mesh keeps its rest points and part order.
pub(crate) struct ObjectSortPose {
    nodes: Vec<Option<usize>>,
    bones: RwLock<Option<Arc<Vec<[f32; 4]>>>>,
}

impl ObjectSortPose {
    pub(crate) fn new(nodes: Vec<Option<usize>>, bones: Option<Arc<Vec<[f32; 4]>>>) -> Option<Arc<Self>> {
        nodes.iter().any(Option::is_some).then(|| Arc::new(Self { nodes, bones: RwLock::new(bones) }))
    }

    pub(crate) fn bake(&self, bones: Option<Arc<Vec<[f32; 4]>>>) {
        *self.bones.write().unwrap_or_else(std::sync::PoisonError::into_inner) = bones;
    }
}

impl InstanceMotion for ObjectSortPose {
    fn transform_at(&self, _time: f32) -> Option<[f32; 12]> {
        Some(blam_tags::math::matrix_math::IDENTITY_TRANSFORM)
    }

    fn places_instance(&self) -> bool {
        false
    }

    fn pose_sort_point(&self, part: usize, point: [f32; 3], _time: f32) -> [f32; 3] {
        let Some(&Some(node)) = self.nodes.get(part) else { return point };
        let bones = self.bones.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        posed_on(node, point, [0.0; 3], bones.as_ref().map(|rows| rows.as_slice())).0
    }
}

/// The skinning rows (three a node) of an object at a scene time.
type RowsAt = Box<dyn Fn(f32) -> Arc<Vec<[f32; 4]>> + Send + Sync>;

/// The sort points of a level object whose nodes move with the clock while
/// its instance stays put (a turning gear, a looping scenery): its mesh
/// holds the default pose, and each draw poses it.
pub(crate) struct ClockSortPose {
    /// By part, the node that carries its point.
    nodes: Arc<[usize]>,
    rows_at: RowsAt,
}

impl ClockSortPose {
    pub(crate) fn new(nodes: Arc<[usize]>, rows_at: impl Fn(f32) -> Arc<Vec<[f32; 4]>> + Send + Sync + 'static) -> Self {
        Self { nodes, rows_at: Box::new(rows_at) }
    }
}

impl InstanceMotion for ClockSortPose {
    fn transform_at(&self, _time: f32) -> Option<[f32; 12]> {
        Some(blam_tags::math::matrix_math::IDENTITY_TRANSFORM)
    }

    fn places_instance(&self) -> bool {
        false
    }

    fn pose_sort_point(&self, part: usize, point: [f32; 3], time: f32) -> [f32; 3] {
        let Some(&node) = self.nodes.get(part) else { return point };
        posed_on(node, point, [0.0; 3], Some((self.rows_at)(time).as_slice())).0
    }
}

impl Scene {
    /// Have the parts of an object preview's instance `index` sort where
    /// `bones` pose their nodes (`nodes`, by part) until the next
    /// [`ObjectSortPose::bake`]; none where no part follows a node.
    pub(crate) fn pose_sort_points(&mut self, index: u32, nodes: Vec<Option<usize>>, bones: Option<Arc<Vec<[f32; 4]>>>) -> Option<Arc<ObjectSortPose>> {
        let pose = ObjectSortPose::new(nodes, bones)?;
        self.moving.insert(index, pose.clone());
        Some(pose)
    }

    /// The motion that places instance `index`, if one does.
    pub(crate) fn motion_of(&self, index: u32) -> Option<&Arc<dyn InstanceMotion>> {
        self.moving.get(&index).filter(|motion| motion.places_instance())
    }

    /// Carry the motion that places instance `index`, if one does, along
    /// with an edit's move `by` of what it belongs to.
    pub fn carry_motion(&mut self, index: u32, by: &[f32; 12]) {
        if let Some(motion) = self.moving.get_mut(&index).filter(|motion| motion.places_instance()) {
            *motion = Arc::new(MovedMotion { motion: Arc::clone(motion), by: *by });
        }
    }

    /// Set instance `index` to `transform` and its mesh's material to
    /// `material`: a pass of its own (a shadow's box, a light's volume)
    /// whose material holds where it is. The material keeps its slot.
    pub fn set_volume(&mut self, index: u32, transform: [f32; 12], material: MaterialEntry) {
        let Some(instance) = self.instances.get_mut(index as usize) else { return };
        instance.transform = transform;
        let slot = self.meshes.get(instance.mesh.0 as usize).and_then(|mesh| mesh.desc.parts.first()).map(|part| part.material.0 as usize);
        if let Some(entry) = slot.and_then(|slot| self.materials.get_mut(slot)) {
            *entry = material;
        }
    }

    /// Instance `index` as it stands this frame: a moving one
    /// ([`Self::moving`]) with the transform its motion gives now, else
    /// itself; none for one missing, or whose motion has it nowhere now.
    /// What per-draw code reads instead of the instance's own transform.
    pub fn instance_now(&self, index: u32) -> Option<std::borrow::Cow<'_, Instance>> {
        let instance = self.instances.get(index as usize)?;
        match self.motion_of(index) {
            Some(motion) => Some(std::borrow::Cow::Owned(Instance { transform: motion.transform_at(self.constants.view.time)?, ..instance.clone() })),
            None => Some(std::borrow::Cow::Borrowed(instance)),
        }
    }

    /// Instance `index`'s transform this frame: its motion's at the view's
    /// time where it moves ([`Self::moving`]), else its own; none for one
    /// missing, or whose motion has it nowhere now.
    pub fn placed(&self, index: u32) -> Option<[f32; 12]> {
        let instance = self.instances.get(index as usize)?;
        match self.motion_of(index) {
            Some(motion) => motion.transform_at(self.constants.view.time),
            None => Some(instance.transform),
        }
    }

    /// Those of `instances` that bring a material (as their tags, vertex
    /// layout and part kind draw it) no earlier one did: what a frame that
    /// only asks for resources needs of a long list. `own` is whatever else
    /// of an instance picks what its draws bind (a lightmap page).
    pub(crate) fn one_per_material<K: Eq + std::hash::Hash + Clone>(&self, instances: impl IntoIterator<Item = u32>, own: impl Fn(u32) -> K) -> Vec<u32> {
        let mut seen = std::collections::HashSet::new();
        instances
            .into_iter()
            .filter(|&index| {
                let Some(instance) = self.instances.get(index as usize) else { return false };
                let Some(mesh) = self.meshes.get(instance.mesh.0 as usize) else { return false };
                let (layout, picks) = (mesh.desc.layout_id(), own(index));
                let mut added = false;
                for part in &mesh.desc.parts {
                    added |= seen.insert((instance.tags, layout, part.kind, part.material.0, picks.clone()));
                }
                added
            })
            .collect()
    }
}
