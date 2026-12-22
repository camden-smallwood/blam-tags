//! The objects kept out of a level's view: the types the editor hides and
//! the placements it deleted.
//!
//! No game has this state. To its renderer a hidden object was never
//! created, so everything that reads the object list (casters, lights,
//! flares, imposters) skips a hidden owner before it fills its own limits.

use std::collections::HashSet;
use std::sync::{Arc, PoisonError, RwLock};

use crate::objects::lights::{Halo3Lights, LightSource};
use crate::render::render_lens_flares::FlareOwner;

/// One level's hidden objects, by their index in its object list
/// (`Level::objects` in Halo CE and Halo 2, `LevelObjects::objects` after
/// them). Every consumer of the level's view holds a clone, and clones share
/// the set, so one [`Self::set`] reaches all of them.
#[derive(Debug, Clone, Default)]
pub struct HiddenObjects {
    listed: SharedSet,
    /// The same objects by `Level::objects` index, which effects keep their
    /// object by in every game.
    created: SharedSet,
}

type SharedSet = Arc<RwLock<Arc<HashSet<u32>>>>;

fn replace(held: &SharedSet, objects: HashSet<u32>) {
    *held.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(objects);
}

fn read(held: &SharedSet) -> Arc<HashSet<u32>> {
    Arc::clone(&held.read().unwrap_or_else(PoisonError::into_inner))
}

impl HiddenObjects {
    /// Replace the set, for this handle and every clone of it.
    pub fn set(&self, objects: HashSet<u32>) {
        replace(&self.listed, objects);
    }

    /// [`Self::set`] for the same objects by `Level::objects` index.
    pub fn set_created(&self, created: HashSet<u32>) {
        replace(&self.created, created);
    }

    /// The set now, for a loop over many owners.
    pub fn current(&self) -> Arc<HashSet<u32>> {
        read(&self.listed)
    }

    /// [`Self::current`] by `Level::objects` index.
    pub fn current_created(&self) -> Arc<HashSet<u32>> {
        read(&self.created)
    }

    pub fn hides(&self, object: u32) -> bool {
        self.listed.read().unwrap_or_else(PoisonError::into_inner).contains(&object)
    }

    /// [`Self::hides`] for the object indices Halo CE's and Halo 2's lists
    /// use; an index no list reaches (a light with no object) is not hidden.
    pub fn hides_index(&self, object: usize) -> bool {
        u32::try_from(object).is_ok_and(|object| self.hides(object))
    }
}

impl LightSource {
    /// The object the light goes with; a scenario's or a BSP marker's
    /// light has none.
    pub fn owner_object(self) -> Option<u32> {
        match self {
            LightSource::Object { object, .. } | LightSource::Effect { object, .. } => Some(object),
            LightSource::Scenario(_) | LightSource::Marker { .. } => None,
        }
    }
}

impl FlareOwner {
    /// The object the flare goes with, a light's flare through its light in
    /// `lights`. A sky's flare and a scenario light's have none.
    pub fn owner_object(self, lights: &Halo3Lights) -> Option<u32> {
        match self {
            FlareOwner::Light(light) => lights.lights.get(light as usize)?.source.owner_object(),
            FlareOwner::Object { object, .. }
            | FlareOwner::ObjectLight { object, .. }
            | FlareOwner::Effect { object, .. }
            | FlareOwner::Projectile { object, .. } => Some(object),
            FlareOwner::Sky { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clone_reads_the_set_its_level_published() {
        let level = HiddenObjects::default();
        let consumer = level.clone();
        assert!(!consumer.hides(3));
        level.set(HashSet::from([3]));
        assert!(consumer.hides(3) && !consumer.hides(4));
        assert_eq!(consumer.current().len(), 1);
        level.set(HashSet::new());
        assert!(!consumer.hides(3), "shown again");
        level.set_created(HashSet::from([5]));
        assert_eq!(*consumer.current_created(), HashSet::from([5]));
        assert!(!consumer.hides(5), "the two indices stay apart");
    }

    #[test]
    fn a_light_or_flare_names_the_object_it_goes_with() {
        let lights = Halo3Lights::default();
        assert_eq!(LightSource::Object { object: 7, attachment: 1 }.owner_object(), Some(7));
        assert_eq!(LightSource::Effect { object: 8, attachment: 0 }.owner_object(), Some(8));
        assert_eq!(LightSource::Scenario(7).owner_object(), None);
        assert_eq!(LightSource::Marker { bsp: 0, marker: 7 }.owner_object(), None);
        for owner in [
            FlareOwner::Object { object: 7, attachment: 0 },
            FlareOwner::ObjectLight { object: 7, light: 0 },
            FlareOwner::Effect { object: 7, attachment: 0, part: 0 },
            FlareOwner::Projectile { object: 7, part: 0, slot: 0 },
        ] {
            assert_eq!(owner.owner_object(&lights), Some(7), "{owner:?}");
        }
        assert_eq!(FlareOwner::Sky { sky: 7, attachment: 0 }.owner_object(&lights), None);
        assert_eq!(FlareOwner::Light(7).owner_object(&lights), None, "a light the level has not");
    }
}
