//! The skies of a level among its objects: which objects belong to a sky, how
//! their instances are marked, which of them a view shows, and how far behind
//! everything else their see-through parts sort.
//!
//! - **An object.** Every sky of the scenario that names a scenery is made an
//!   object at load, at the origin and at scale 1 (Ares
//!   `scenario/scenario_sky.cpp`, `create_sky_object`). What the scenario hangs
//!   on it (Construct's waterfalls) is drawn with it and not with the level's
//!   objects ([`sky_children`]).
//! - **One a view.** The game lists a sky only in the clusters it is attached
//!   to and draws the first one that the walk meets (`skies[0]`, MCC Halo 3
//!   0x180252100, 0x1802B193C;
//!   [`visible_sky`](blam_sim::scenario::scenario_sky::visible_sky)). The
//!   `visible sky` of a cluster plays no part in it.
//! - **Whole.** It is neither culled nor faded: the camera's collection takes it
//!   with alpha 255 and a radius of 999999 (`expand_sky_object`). It stands in no
//!   cluster, so no walk finds it.
//! - **Its place in the frame.** After the objects and the structure in the
//!   opaque passes, and in a sort of its own at the start of the transparents
//!   (`submit_and_render_sky`, Ares `render/render_player_view.cpp`).

use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin};
use blam_sim::scenario::scenario_sky::sky_children;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_tags::game::GameId;

use crate::render::render_instance::DrawableTags;
use crate::render::render_visibility::VisibleSet;

/// What the instances of a sky are marked with. Halo 3 and ODST draw a sky with
/// the stages of the objects, and its rigid vertices as an object's; every other
/// game has stages of its own for it, which the stages of the objects leave out.
pub(in crate::render) fn sky_tags(game: GameId) -> DrawableTags {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => DrawableTags::SKY.union(DrawableTags::OBJECT),
        GameId::HaloCe
        | GameId::Halo2
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => DrawableTags::SKY,
    }
}

/// The skies of the level that are objects, by index in the scenario, each with
/// its object and what hangs from it in the order of the objects.
pub(in crate::render) fn skies_of(level: &Level, objects: &LevelObjects) -> Vec<(u16, Vec<ObjectIndex>)> {
    let mut skies: Vec<(u16, Vec<ObjectIndex>)> = Vec::new();
    let mut add = |sky: u16, object: ObjectIndex| match skies.binary_search_by_key(&sky, |(sky, _)| *sky) {
        Ok(at) => skies[at].1.push(object),
        Err(at) => skies.insert(at, (sky, vec![object])),
    };
    for (object, row) in objects.iter() {
        if let Some(ObjectOrigin::Sky { index }) = objects.get(row.root).map(|root| root.origin) {
            add(u16::from(index), object);
        }
    }
    for (object, sky) in sky_children(level, objects) {
        add(sky, ObjectIndex(object));
    }
    for (_, objects) in &mut skies {
        objects.sort_unstable();
        objects.dedup();
    }
    skies
}

/// Leaves of `skies`, each with its slots, only `sky` in `visible`: whole, after
/// everything else, in the order of its slots, whether a walk found it or not.
/// `None` leaves none. Other drawables marked as sky (fog) are no sky objects and
/// stay.
pub(in crate::render) fn keep_visible_sky(visible: &mut VisibleSet, skies: &[(u16, Vec<u32>)], sky: Option<u16>) {
    if skies.is_empty() {
        return;
    }
    let mut of_a_sky: Vec<u32> = skies.iter().flat_map(|(_, slots)| slots).copied().collect();
    of_a_sky.sort_unstable();
    let shown = skies.iter().filter(|(index, _)| Some(*index) == sky).flat_map(|(_, slots)| slots);
    // A set remembers which slots it holds, so a changed one is a new one.
    let set = std::mem::take(visible);
    let others = set.instances.into_iter().filter(|(slot, _)| of_a_sky.binary_search(slot).is_err());
    visible.instances = others.chain(shown.map(|slot| (*slot, 1.0))).collect();
    visible.parts = set.parts;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The view shows the instances of its own sky alone, whole and whether the
    /// walk found them or not; everything else stays (structure, fog marked as
    /// sky), as does a level without sky objects.
    #[test]
    fn the_view_keeps_only_its_visible_sky() {
        let skies = [(0, vec![2, 3]), (1, vec![5, 6])];
        let kept = |walked: &[(u32, f32)], skies: &[(u16, Vec<u32>)], sky: Option<u16>| {
            let mut visible = VisibleSet::new(walked.to_vec(), Vec::new());
            keep_visible_sky(&mut visible, skies, sky);
            visible.instances
        };
        let all = [(0, 0.5), (1, 1.0), (2, 0.5), (3, 1.0), (4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)];
        let others = [(0, 0.5), (1, 1.0), (4, 1.0), (7, 1.0)];
        let with = |sky: [(u32, f32); 2]| [&others[..], &sky[..]].concat();
        assert_eq!(kept(&all, &skies, Some(0)), with([(2, 1.0), (3, 1.0)]));
        assert_eq!(kept(&others, &skies, Some(1)), with([(5, 1.0), (6, 1.0)]));
        assert_eq!(kept(&all, &skies, None), others, "no sky in view");
        assert_eq!(kept(&all, &[], None), all, "no sky objects");
    }
}
