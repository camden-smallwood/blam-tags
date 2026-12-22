//! What a level editor did to objects the level was loaded with, and the
//! tables that hang from an object following it (no Ares counterpart).
//!
//! The games place an object's lights, lens flares and shadow from the
//! object each tick (`attachments_update`, `lights_update`), so moving an
//! object moves them. The preview places them once, at the load, so an edit
//! hands each table the object's move instead: [`ObjectEdits`] says where
//! every edited object went, and a table's `edited` copy has what hangs from
//! those objects there. The loaded tables stay as they are, so an undo shows
//! the level as it loaded.

use std::collections::HashMap;
use std::sync::{PoisonError, RwLock};

use blam_tags::math::matrix_math::{compose, max_axis_scale, transform_point, transform_vector};
use blam_tags::math::real_math::{BoundingSphere, minus};

use crate::objects::lights::{Halo3Light, Halo3Lights};
use crate::objects::object_lights_halo4::H4LitLight;
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
use crate::render::render_lens_flares_reach::{FlareRide, LightFlare, ListedLight};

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
/// (`Level::objects` in Halo CE and Halo 2, [`LevelObjects::objects`] after
/// them).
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

/// The edit a part of an object is drawn with, for a part whose materials
/// read it anew each draw: the part keeps the place it was built at, and
/// the view says what its object's edit makes of that.
#[derive(Debug, Default)]
pub struct ShownEdit(RwLock<Option<ObjectEdit>>);

impl Clone for ShownEdit {
    fn clone(&self) -> Self {
        Self(RwLock::new(self.get()))
    }
}

impl ShownEdit {
    pub fn get(&self) -> Option<ObjectEdit> {
        *self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn set(&self, edit: Option<ObjectEdit>) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = edit;
    }
}

impl LevelObjects {
    /// The root objects whose family holds an edited object, once each, in
    /// index order: a caster's box and an object's stored location take in
    /// what is attached to it.
    pub fn edited_roots(&self, edits: &ObjectEdits) -> Vec<u32> {
        let mut roots: Vec<u32> = edits.objects().into_iter().filter_map(|index| self.objects.get(index as usize)).map(|object| object.root).collect();
        roots.sort_unstable();
        roots.dedup();
        roots
    }

    /// How far `edits` move what object `index` fades from: its own sphere
    /// where the game measures that ([`Self::own_fades`]), else its root
    /// object's, which a child moved alone leaves in place.
    pub fn fade_move(&self, index: u32, edits: &ObjectEdits) -> Option<ObjectMove> {
        let object = self.objects.get(index as usize)?;
        edits.moved(Some(if self.own_fades { index } else { object.root }))
    }

    /// Move the edited objects of this list; one that is gone casts no
    /// shadow (nothing else reads a placed list's object without its
    /// instances, which the edit retired).
    pub fn follow(&mut self, edits: &ObjectEdits) {
        for index in edits.objects() {
            let fade = self.fade_move(index, edits);
            let Some(object) = self.objects.get_mut(index as usize) else { continue };
            match edits.of(Some(index)) {
                Some(ObjectEdit::Moved(by)) => {
                    object.transform = by.transform(&object.transform);
                    object.sphere = by.sphere(&object.sphere);
                    if let Some(fade) = fade {
                        object.fade = object.fade.moved(&fade.0);
                    }
                }
                Some(ObjectEdit::Gone) => object.casts_shadow = false,
                None => {}
            }
        }
    }
}

impl Halo3Light {
    /// This light after its object's move.
    pub fn moved(&self, by: &ObjectMove) -> Halo3Light {
        let reach = by.direction(minus(self.target, self.position));
        let position = by.point(self.position);
        Halo3Light {
            position,
            forward: by.direction(self.forward),
            up: by.direction(self.up),
            target: std::array::from_fn(|k| position[k] + reach[k]),
            ..self.clone()
        }
    }
}

impl Halo3Lights {
    /// These lights with the edited objects' own following them, and which
    /// those are (for [`Self::reconnect`]). A light keeps its index (its
    /// volume and its flare name it); one whose object is gone is of colour
    /// 0, which the engine leaves inactive (`light_update_active_status`).
    /// The view's fades are shared.
    pub fn edited(&self, edits: &ObjectEdits) -> (Halo3Lights, Vec<u32>) {
        let mut out = self.clone();
        let mut changed = Vec::new();
        for (index, light) in out.lights.iter_mut().enumerate() {
            match edits.of(light.source.owner_object()) {
                Some(ObjectEdit::Moved(by)) => *light = light.moved(&by),
                Some(ObjectEdit::Gone) => light.tint = Some([0.0; 3]),
                None => continue,
            }
            changed.push(index as u32);
        }
        (out, changed)
    }

    /// Add `lights` at the end, their tags too; where they are now.
    pub fn append(&mut self, lights: &Halo3Lights) -> std::ops::Range<u32> {
        let first_tag = self.tags.len() as u32;
        let first = self.lights.len() as u32;
        self.tags.extend(lights.tags.iter().cloned());
        self.lights.extend(lights.lights.iter().map(|light| Halo3Light { tag: first_tag + light.tag, ..light.clone() }));
        first..self.lights.len() as u32
    }
}

impl H4LitLight {
    /// This light after its object's move. Its reach and cone are its tag's.
    pub fn moved(&self, by: &ObjectMove) -> H4LitLight {
        H4LitLight { position: by.point(self.position), forward: by.direction(self.forward), up: by.direction(self.up), ..self.clone() }
    }
}

impl FlareSource {
    /// This flare after its object's move.
    pub fn moved(&self, by: &ObjectMove) -> FlareSource {
        FlareSource { position: by.point(self.position), forward: by.direction(self.forward), ..self.clone() }
    }
}

impl FlareRide {
    /// What a flare rides after its object's move: where its light is
    /// faded from or listed by. The light's reach is its tag's.
    pub fn moved(&self, by: &ObjectMove) -> FlareRide {
        match *self {
            FlareRide::Light(light) => FlareRide::Light(LightFlare { origin: by.point(light.origin), ..light }),
            FlareRide::ObjectLight(listed) => {
                let sphere = BoundingSphere { center: by.point(listed.sphere.center), radius: listed.sphere.radius };
                FlareRide::ObjectLight(ListedLight { sphere, ..listed })
            }
        }
    }
}

impl Halo3Flares {
    /// These flares with a moved object's own following it (a light's
    /// through its light in `lights`). A flare keeps its index; one whose
    /// object is gone stays, for whoever draws it to leave out by its owner.
    pub fn edited(&self, edits: &ObjectEdits, lights: &Halo3Lights) -> Halo3Flares {
        let mut out = self.clone();
        for source in &mut out.sources {
            if let Some(by) = edits.moved(source.owner.owner_object(lights)) {
                *source = source.moved(&by);
            }
        }
        out
    }

    /// Add `flares` at the end, their tags too. A light's flare names its
    /// light past `first_light`, where the lights it was read with went.
    pub fn append(&mut self, flares: &Halo3Flares, first_light: u32) {
        let first_tag = self.tags.len() as u32;
        self.tags.extend(flares.tags.iter().cloned());
        self.sources.extend(flares.sources.iter().map(|source| FlareSource {
            owner: match source.owner {
                FlareOwner::Light(light) => FlareOwner::Light(first_light + light),
                other => other,
            },
            tag: first_tag + source.tag,
            ..source.clone()
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::lights::{LightGeometry, LightSource};
    use blam_tags::math::matrix_math::translation;

    /// A quarter turn about +z round the origin, twice the size, then 10
    /// along +x.
    fn quarter() -> ObjectMove {
        ObjectMove([0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0])
    }

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    #[test]
    fn a_move_carries_points_and_turns_directions_at_their_length() {
        let by = quarter();
        assert!(near(by.point([1.0, 0.0, 3.0]), [10.0, 2.0, 6.0]));
        assert!(near(by.direction([5.0, 0.0, 0.0]), [0.0, 5.0, 0.0]), "a reach is the tag's, not the object's scale");
        let sphere = by.sphere(&BoundingSphere { center: [1.0, 0.0, 0.0], radius: 0.5 });
        assert!(near(sphere.center, [10.0, 2.0, 0.0]) && (sphere.radius - 1.0).abs() < 1e-6);
    }

    /// A drag over an edit adds up; what is gone stays gone.
    #[test]
    fn edits_made_over_edits_add_up() {
        let edits = |entries: &[(u32, ObjectEdit)]| {
            let mut edits = ObjectEdits::default();
            entries.iter().for_each(|&(object, edit)| edits.insert(object, edit));
            edits
        };
        let step = ObjectMove(translation([1.0, 0.0, 0.0]));
        let first = edits(&[(0, ObjectEdit::Moved(quarter())), (1, ObjectEdit::Gone), (2, ObjectEdit::Moved(step))]);
        let both = first.then(&edits(&[(0, ObjectEdit::Moved(step)), (1, ObjectEdit::Moved(step)), (3, ObjectEdit::Moved(step)), (2, ObjectEdit::Gone)]));
        let by = both.moved(Some(0)).expect("moved twice");
        assert!(near(by.point([1.0, 0.0, 0.0]), [11.0, 2.0, 0.0]), "the turn, then the step");
        assert_eq!((both.of(Some(1)), both.of(Some(2)), both.of(Some(3))), (Some(ObjectEdit::Gone), Some(ObjectEdit::Gone), Some(ObjectEdit::Moved(step))));
        assert_eq!(first.then(&ObjectEdits::default()), first);
    }

    /// A Halo 3 or ODST object fades from its root object's sphere: a child
    /// moved alone leaves that in place, and one moved with its root takes
    /// the root's move, not its own. From Reach on each fades from its own
    /// sphere, so its fade goes where it goes.
    #[test]
    fn a_followed_objects_fade_goes_with_what_its_game_measures() {
        use crate::objects::object_placement::test_placed_object;
        use crate::render::render_objects::{ObjectFade, object_fade, object_fades_from_itself};
        use blam_tags::game::GameId;

        let (root, child) = ([1.0, 2.0, 3.0], [4.0, 2.0, 3.0]);
        let step = |by: [f32; 3]| ObjectEdit::Moved(ObjectMove(translation(by)));
        for (game, own) in [(GameId::Halo3, false), (GameId::Halo3Odst, false), (GameId::HaloReach, true), (GameId::Halo4, true), (GameId::Halo2Amp, true)] {
            assert_eq!(object_fades_from_itself(game), own, "{game:?}");
            // Only Reach's definitions ask for its LOD distance rule.
            let fade = |center| object_fade((40.0, 50.0), game == GameId::HaloReach, game, &BoundingSphere { center, radius: 2.0 });
            let mut objects = vec![test_placed_object(0, "", translation(root)), test_placed_object(0, "", translation(child))];
            let measured = |its: [f32; 3], roots: [f32; 3]| fade(if own { its } else { roots });
            objects[0].fade = fade(root);
            objects[1].fade = measured(child, root);
            objects[1].parent = Some(0);
            let loaded = LevelObjects { objects, own_fades: own, ..Default::default() };
            let after = |moves: &[(u32, [f32; 3])]| -> Vec<([f32; 3], ObjectFade)> {
                let mut edits = ObjectEdits::default();
                moves.iter().for_each(|&(object, by)| edits.insert(object, step(by)));
                let mut followed = loaded.clone();
                followed.follow(&edits);
                followed.objects.iter().map(|object| (object.sphere.center, object.fade)).collect()
            };
            assert_eq!(after(&[]), [(root, fade(root)), (child, measured(child, root))], "{game:?}: as loaded");
            let lifted = [4.0, 2.0, 8.0];
            assert_eq!(after(&[(1, [0.0, 0.0, 5.0])]), [(root, fade(root)), (lifted, measured(lifted, root))], "{game:?}: the child alone");
            let raised = [1.0, 2.0, 13.0];
            assert_eq!(after(&[(0, [0.0, 0.0, 10.0]), (1, [0.0, 0.0, 5.0])]), [(raised, fade(raised)), (lifted, measured(lifted, raised))], "{game:?}: both");
        }
    }

    fn light(source: LightSource) -> Halo3Light {
        Halo3Light {
            source,
            tag: 0,
            position: [1.0, 0.0, 0.0],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            target: [4.0, 0.0, 0.0],
            geometry: LightGeometry { frustum: true, radius: 3.0, near_width: 0.1, height_scale: 1.0, field_of_view: 1.0, falloff: 3.0, cutoff: 3.0 },
            cinematic_only: false,
            tint: None,
            effect: None,
            scale: None,
        }
    }

    /// Lights and flares of a moved object go with it at their own reach,
    /// those of a gone one give nothing, and nothing else changes. Every
    /// entry keeps its index.
    #[test]
    fn lights_and_flares_follow_their_own_object_alone() {
        let lights = Halo3Lights {
            lights: vec![
                light(LightSource::Object { object: 0, attachment: 0 }),
                light(LightSource::Effect { object: 1, attachment: 0 }),
                light(LightSource::Object { object: 2, attachment: 0 }),
                light(LightSource::Scenario(0)),
            ],
            ..Halo3Lights::default()
        };
        let mut edits = ObjectEdits::default();
        edits.insert(0, ObjectEdit::Moved(quarter()));
        edits.insert(1, ObjectEdit::Gone);
        let (mut edited, changed) = lights.edited(&edits);
        assert_eq!((edited.lights.len(), changed), (4, vec![0, 1]));
        assert!(near(edited.lights[0].position, [10.0, 2.0, 0.0]) && near(edited.lights[0].target, [10.0, 5.0, 0.0]));
        assert!(near(edited.lights[0].forward, [0.0, 1.0, 0.0]) && near(edited.lights[0].up, [0.0, 0.0, 1.0]));
        assert_eq!(edited.lights[1].tint, Some([0.0; 3]), "a gone object's light is of colour 0");
        for still in [2, 3] {
            assert_eq!((edited.lights[still].position, edited.lights[still].tint), ([1.0, 0.0, 0.0], None), "control: light {still}");
        }
        let flare = |owner| FlareSource { owner, tag: 0, position: [1.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], tint: [1.0; 3], scale: 1.0, sky_follow: None, live: None, functions: None };
        let flares = Halo3Flares {
            sources: vec![
                flare(FlareOwner::Light(0)),
                flare(FlareOwner::Object { object: 0, attachment: 1 }),
                flare(FlareOwner::Light(1)),
                flare(FlareOwner::Effect { object: 2, attachment: 0, part: 0 }),
                flare(FlareOwner::Light(3)),
                flare(FlareOwner::Sky { sky: 0, attachment: 0 }),
            ],
            ..Halo3Flares::default()
        };
        let mut moved = flares.edited(&edits, &lights);
        for with_object in [0, 1] {
            assert!(near(moved.sources[with_object].position, [10.0, 2.0, 0.0]) && near(moved.sources[with_object].forward, [0.0, 1.0, 0.0]));
        }
        assert!([3, 4, 5].iter().all(|&still| moved.sources[still] == flares.sources[still]), "control");
        assert_eq!(flares.edited(&ObjectEdits::default(), &lights), flares, "no edit, no change");
        // The gone object built again: its light and that light's flare go
        // after the loaded ones, and still name each other.
        let built = Halo3Lights { lights: vec![light(LightSource::Object { object: 1, attachment: 0 })], ..Halo3Lights::default() };
        assert_eq!(edited.append(&built), 4..5);
        moved.append(&Halo3Flares { sources: vec![flare(FlareOwner::Light(0))], ..Halo3Flares::default() }, 4);
        assert_eq!(moved.sources[6].owner, FlareOwner::Light(4));
        assert_eq!(moved.sources[6].owner.owner_object(&edited), Some(1));
    }
}
