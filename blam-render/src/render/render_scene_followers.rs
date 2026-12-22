//! What hangs from a level's objects beyond their own instances: their
//! lights, lens flares and shadows, and the lists that say which of the
//! level's lights and mirrors reach them.
//!
//! The games place these from the object every tick, so they need no edit of
//! their own. The preview places them once, at the load. A live edit
//! (`render_scene_patch`) therefore makes a copy of the game's tables with
//! the edited objects' own parts where the edit put them ([`Followers`]),
//! and the view shows the copy in place of the loaded tables, which never
//! change ([`EditSlot`]): dropping the edit shows the level as it loaded.

use std::sync::{Arc, PoisonError, RwLock};

use blam_sim::objects::object_edits::ObjectEdits;

use crate::main::main_game::LoadedLevel;
use crate::render::render_scene::Scene;
use crate::render::render_structure::LevelScene;
use crate::render::views::render_player_view::{LevelRig, RigRebuild};
use crate::render::views::render_player_view_halo1::followers::{CeFollowers, CeRebuild};
use crate::render::views::render_player_view_halo2::followers::{H2Followers, H2Rebuild};
use crate::render::views::render_player_view_halo4::followers::H4Followers;
use crate::render::views::render_player_view_reach::ReachLighting;

/// Where a loaded table keeps the copy an edit shows in its place.
pub struct EditSlot<T>(RwLock<Option<Arc<T>>>);

impl<T> Default for EditSlot<T> {
    fn default() -> Self {
        Self(RwLock::new(None))
    }
}

impl<T> std::fmt::Debug for EditSlot<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("EditSlot").field(&self.get().is_some()).finish()
    }
}

impl<T> EditSlot<T> {
    /// Show `edited` from now on, or the loaded table again.
    pub fn set(&self, edited: Option<Arc<T>>) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = edited;
    }

    pub fn get(&self) -> Option<Arc<T>> {
        self.0.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The copy shown, else `loaded`.
    pub fn or(&self, loaded: &Arc<T>) -> Arc<T> {
        self.get().unwrap_or_else(|| Arc::clone(loaded))
    }
}

/// The objects an edit built again, as their game's builder hands them over:
/// what hangs from them now.
#[derive(Default)]
pub enum Rebuilt {
    #[default]
    None,
    HaloCe(Box<CeRebuild>),
    Halo2(Box<H2Rebuild>),
    Halo3(Box<RigRebuild>),
}

/// One state of a level's tables, by its game's kind.
#[derive(Clone)]
pub enum Followers {
    HaloCe(Arc<CeFollowers>),
    Halo2(Arc<H2Followers>),
    /// Halo 3 and ODST.
    Halo3(Arc<LevelRig>),
    Reach(Arc<ReachLighting>),
    /// Halo 4 and H2AMP.
    Halo4(Arc<H4Followers>),
}

impl Followers {
    /// `scene`'s as loaded; none for a scene without its game's frame.
    pub fn loaded(scene: &LevelScene) -> Option<Self> {
        if let Some(ce) = &scene.ce {
            return Some(Self::HaloCe(Arc::new(CeFollowers::loaded(ce))));
        }
        if let Some(halo2) = &scene.halo2 {
            return Some(Self::Halo2(Arc::new(H2Followers::loaded(halo2))));
        }
        if let Some(halo3) = &scene.halo3 {
            return halo3.rig.clone().map(Self::Halo3);
        }
        if let Some(reach) = &scene.reach {
            return reach.lighting.clone().map(Self::Reach);
        }
        scene.halo4.as_ref().map(|halo4| Self::Halo4(Arc::new(H4Followers::loaded(halo4))))
    }

    /// These after `edits`, with `rebuilt` in place of the objects built
    /// again (gone, in `edits`). `scene` is the edited scene, whose objects'
    /// own instances already are where the edit put them; what it holds of
    /// the tables is set to match, and new parts go at its end.
    #[must_use]
    pub fn edited(&self, loaded: &LoadedLevel, scene: &mut Scene, edits: &ObjectEdits, rebuilt: Rebuilt) -> Self {
        match self {
            Self::HaloCe(ce) => {
                let rebuilt = if let Rebuilt::HaloCe(rebuilt) = rebuilt { Some(*rebuilt) } else { None };
                Self::HaloCe(Arc::new(ce.edited(loaded, scene, edits, rebuilt)))
            }
            Self::Halo2(halo2) => {
                let rebuilt = if let Rebuilt::Halo2(rebuilt) = rebuilt { Some(*rebuilt) } else { None };
                Self::Halo2(Arc::new(halo2.edited(loaded, scene, edits, rebuilt)))
            }
            Self::Halo3(rig) => {
                let rebuilt = if let Rebuilt::Halo3(rebuilt) = &rebuilt { Some(&**rebuilt) } else { None };
                Self::Halo3(Arc::new(rig.edited(&loaded.level, scene, edits, rebuilt)))
            }
            // Reach and Halo 4 build no object alone: their rebuilds reload.
            Self::Reach(lighting) => Self::Reach(Arc::new(lighting.edited(&loaded.level, scene, edits))),
            Self::Halo4(halo4) => Self::Halo4(Arc::new(halo4.edited(&loaded.level, scene, edits))),
        }
    }

    /// Have `scene`'s frames read `shown`, or its loaded tables again.
    pub fn show(scene: &LevelScene, shown: Option<&Self>) {
        if let Some(ce) = &scene.ce {
            ce.show_followers(shown.and_then(|shown| if let Self::HaloCe(ce) = shown { Some(Arc::clone(ce)) } else { None }));
        }
        if let Some(halo2) = &scene.halo2 {
            halo2.show_followers(shown.and_then(|shown| if let Self::Halo2(halo2) = shown { Some(Arc::clone(halo2)) } else { None }));
        }
        if let Some(rig) = scene.halo3.as_ref().and_then(|halo3| halo3.rig.as_ref()) {
            rig.shown.set(shown.and_then(|shown| if let Self::Halo3(rig) = shown { Some(Arc::clone(rig)) } else { None }));
        }
        if let Some(lighting) = scene.reach.as_ref().and_then(|reach| reach.lighting.as_ref()) {
            lighting.shown.set(shown.and_then(|shown| if let Self::Reach(lighting) = shown { Some(Arc::clone(lighting)) } else { None }));
        }
        if let Some(halo4) = &scene.halo4 {
            halo4.edited.set(shown.and_then(|shown| if let Self::Halo4(halo4) = shown { Some(Arc::clone(halo4)) } else { None }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_shows_an_edit_until_it_is_dropped() {
        let loaded = Arc::new(1);
        let slot = EditSlot::default();
        assert_eq!(*slot.or(&loaded), 1);
        slot.set(Some(Arc::new(2)));
        assert_eq!((*slot.or(&loaded), slot.get().as_deref()), (2, Some(&2)));
        slot.set(None);
        assert!(Arc::ptr_eq(&slot.or(&loaded), &loaded), "the loaded table itself again");
    }
}
