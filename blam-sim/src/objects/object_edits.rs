//! Object moves and absolute state edits.

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::math::matrix_math::{compose, max_axis_scale, transform_point, transform_vector};
use blam_tags::math::real_math::BoundingSphere;

use crate::cubemaps::cubemap::ObjectCubemaps;
use crate::devices::devices::DeviceRest;
use crate::objects::object_placement::LevelObject;
use crate::objects::object_states::ObjectLight;
use crate::objects::placed_state::PlacedState;
use crate::structures::structure_bsp_constants::ClusterReference;

/// A world transform from where an object was to where an edit put it
/// (`T(new) ∘ T(old)⁻¹`, so it carries a change of scale too).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectMove(pub [f32; 12]);

impl ObjectMove {
    /// How much the edit grew the object.
    pub fn scale(&self) -> f32 {
        max_axis_scale(&self.0)
    }

    pub fn point(&self, point: [f32; 3]) -> [f32; 3] {
        transform_point(&self.0, point)
    }

    /// `vector` turned with the object, its length kept: a light's or a
    /// flare's axis, and a light's reach, which its tag gives and no
    /// object's scale changes.
    pub fn direction(&self, vector: [f32; 3]) -> [f32; 3] {
        let scale = self.scale();
        if scale <= 0.0 {
            return vector;
        }
        transform_vector(&self.0, vector).map(|v| v / scale)
    }

    /// A sphere round part of the object, grown with it.
    pub fn sphere(&self, sphere: &BoundingSphere) -> BoundingSphere {
        BoundingSphere { center: self.point(sphere.center), radius: sphere.radius * self.scale() }
    }

    /// The object's own part placed by `transform`, after the edit.
    pub fn transform(&self, transform: &[f32; 12]) -> [f32; 12] {
        compose(&self.0, transform)
    }
}

/// What an edit did to one object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObjectEdit {
    Moved(ObjectMove),
    /// The object the level loaded is not there: the edit took it away, or
    /// built another in its place, whose own tables hold what hangs from it.
    Gone,
}

/// The edited objects of a level by their index in its object list
/// (`Level::objects` in Halo CE and Halo 2,
/// [`LevelObjects::objects`](crate::objects::object_placement::LevelObjects::objects)
/// in later games).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectEdits(HashMap<u32, ObjectEdit>);

impl ObjectEdits {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn insert(&mut self, object: u32, edit: ObjectEdit) {
        self.0.insert(object, edit);
    }

    /// What happened to `owner` (a light or flare of no object has none).
    pub fn of(&self, owner: Option<u32>) -> Option<ObjectEdit> {
        self.0.get(&owner?).copied()
    }

    /// The move of `owner`, if it only moved.
    pub fn moved(&self, owner: Option<u32>) -> Option<ObjectMove> {
        match self.of(owner)? {
            ObjectEdit::Moved(by) => Some(by),
            ObjectEdit::Gone => None,
        }
    }

    pub fn gone(&self, owner: Option<u32>) -> bool {
        self.of(owner) == Some(ObjectEdit::Gone)
    }

    /// Every edited object, in index order.
    pub fn objects(&self) -> Vec<u32> {
        let mut objects: Vec<u32> = self.0.keys().copied().collect();
        objects.sort_unstable();
        objects
    }

    /// These edits, then `later` ones made over them.
    #[must_use]
    pub fn then(&self, later: &ObjectEdits) -> ObjectEdits {
        let mut out = self.clone();
        for (&object, &edit) in &later.0 {
            let both = match (self.0.get(&object), edit) {
                (Some(ObjectEdit::Gone), _) => ObjectEdit::Gone,
                (Some(ObjectEdit::Moved(first)), ObjectEdit::Moved(then)) => ObjectEdit::Moved(ObjectMove(compose(&then.0, &first.0))),
                _ => edit,
            };
            out.0.insert(object, both);
        }
        out
    }
}

/// Absolute changes to an object row; omitted columns are preserved.
#[derive(Debug, Clone, Default)]
pub struct ObjectStateEdit {
    pub transform: Option<[f32; 12]>,
    pub permutations: Option<Arc<[Option<u16>]>>,
    pub change_colors: Option<[[f32; 3]; 4]>,
    pub placed: Option<PlacedState>,
    pub device: Option<Option<DeviceRest>>,
    pub light: Option<ObjectLight>,
    pub shown: Option<bool>,
    pub cluster: Option<Option<ClusterReference>>,
    pub cubemaps: Option<ObjectCubemaps>,
    /// New placement data from the worker; resets the rest pose and functions.
    pub object: Option<Box<LevelObject>>,
}
