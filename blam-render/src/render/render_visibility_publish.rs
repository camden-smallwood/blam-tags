//! The last step of a level's visible set, shared by every game: after the
//! walk, the live edits and the hidden object types, the set that is left
//! goes to everything that reads the level's view ([`publish_visible`]).
//!
//! The draws read the set they are handed. The rest of a game's frame
//! (shadow casters, mirrors, fog splits, lights, flares and their bloom,
//! imposters) keeps its own lists from the level's load and from the walk,
//! so it is told here: a game's hidden objects through its
//! [`HiddenObjects`], and its view state through its own frame setters.
//!
//! The view's layers come after it: they filter the set and the frame's
//! stages themselves (`render_layer_filter`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::objects::object_placement::{LevelObjects, ObjectType};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario::Placement;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::visibility::hidden_objects::HiddenObjects;

use crate::render::render_instance::PickId;
use crate::render::render_picking::Picked;
use crate::render::render_picking_placements::level_object_placements;
use crate::render::render_scene::Scene;
use crate::render::render_structure::LevelScene;
use crate::render::render_visibility::{VisibleLevel, VisibleSet};

/// What live edits made of a loaded level's scene: by instance index in the
/// scene they draw, which keeps every loaded instance in its place.
#[derive(Debug, Clone, Default)]
pub struct SceneEdits {
    /// Instances moved in place or added past the loaded ones.
    pub touched: Vec<u32>,
    /// Loaded instances that others replaced, or whose object is gone.
    pub retired: Vec<u32>,
    /// The clusters listing each touched instance (BSP, cluster), empty for
    /// one outside them all; one not located yet (a drag's) has no entry.
    pub clusters: HashMap<u32, Vec<(u8, u16)>>,
    /// Placements deleted, by index in the scenario's list.
    pub deleted: Vec<u32>,
}

/// The scene a view draws, and what the editor keeps out of it.
#[derive(Clone, Copy)]
pub struct ShownScene<'a> {
    /// The loaded scene, or a live edit's copy of it.
    pub scene: &'a Scene,
    pub edits: &'a SceneEdits,
    /// The object types hidden.
    pub hidden: &'a [ObjectType],
}

/// Take the hidden and deleted objects out of `visible`, then hand what is
/// left to every consumer of `loaded`'s view. The walk ends with it for the
/// loaded scene alone ([`visible_level`](crate::render::render_visibility::visible_level)),
/// so each walk starts from nothing hidden; an editor calls it again once
/// `visible` has its live edits.
pub fn publish_visible(level: &Level, loaded: &LevelScene, shown: ShownScene<'_>, visible: &mut VisibleLevel, view: View, all_clusters: bool) {
    let hidden = hidden_handle(loaded).cloned().unwrap_or_default();
    set_hidden(&hidden, level, loaded, shown.hidden, &shown.edits.deleted);
    drop_objects(shown.scene, &hidden, &mut visible.visible);
    // The area screen effects of the objects left, into the view's camera
    // effects. Reach samples its own as its frame is made.
    if let Some(halo3) = &loaded.halo3 {
        halo3.frame.sample_screen_effects(&halo3.state, &view);
    }
    if let Some(halo4) = &loaded.halo4 {
        halo4.set_view_exposure();
    }
    if let Some(ce) = &loaded.ce {
        ce.set_shown(shown.scene, shown.edits, &visible.visible);
    }
    if let Some(halo2) = &loaded.halo2 {
        halo2.set_shown(view, shown.scene, shown.edits, visible, all_clusters);
    }
    // Reach and ODST split opaque passes into lists of their own.
    if let Some(reach) = &loaded.reach {
        reach.set_frame_visible(&visible.visible);
    }
    if let Some(odst) = loaded.halo3.as_ref().and_then(|halo3| halo3.odst.as_ref()) {
        odst.set_frame_visible(&visible.visible);
    }
}

/// The object list `PickId::object` indexes from Halo 3 on; Halo CE and
/// Halo 2 pick by `Level::objects`.
fn level_objects(loaded: &LevelScene) -> Option<&LevelObjects> {
    if let Some(halo3) = &loaded.halo3 {
        return halo3.rig.as_ref().map(|rig| &rig.objects.list);
    }
    if let Some(reach) = &loaded.reach {
        return Some(&reach.objects.list);
    }
    loaded.halo4.as_ref().map(|halo4| &halo4.objects.list)
}

/// The hidden objects every consumer of `loaded` reads; none for a level
/// without its game's frame.
fn hidden_handle(loaded: &LevelScene) -> Option<&HiddenObjects> {
    if let Some(ce) = &loaded.ce {
        return Some(&ce.objects.hidden);
    }
    if let Some(halo2) = &loaded.halo2 {
        return Some(&halo2.hidden);
    }
    level_objects(loaded).map(|objects| &objects.hidden)
}

/// Hide the objects of a type in `types`, or whose placement is in
/// `deleted`, by both of their indices.
fn set_hidden(hidden: &HiddenObjects, level: &Level, loaded: &LevelScene, types: &[ObjectType], deleted: &[u32]) {
    let (mut listed, mut created) = (HashSet::new(), HashSet::new());
    if !types.is_empty() || !deleted.is_empty() {
        let among = |made_by: &[Option<u32>]| hidden_among(made_by, &level.scenario.placements, types, deleted);
        listed = among(&level_object_placements(level, loaded));
        created = among(&level.objects.iter().map(|object| Some(object.placement)).collect::<Vec<_>>());
    }
    hidden.set(listed);
    hidden.set_created(created);
}

/// The hidden objects by what a pick names of them: the object itself, or
/// an effect of it.
struct HiddenPicks {
    objects: Arc<HashSet<u32>>,
    created: Arc<HashSet<u32>>,
}

impl HiddenPicks {
    fn of(hidden: &HiddenObjects) -> Self {
        Self { objects: hidden.current(), created: hidden.current_created() }
    }

    fn is_empty(&self) -> bool {
        self.objects.is_empty() && self.created.is_empty()
    }

    fn holds(&self, pick: PickId) -> bool {
        match pick.decode() {
            Picked::Object(object) => self.objects.contains(&object),
            Picked::Effect(created) => self.created.contains(&created),
            _ => false,
        }
    }
}

/// `made_by`: the placement each object came with.
fn hidden_among(made_by: &[Option<u32>], placements: &[Placement], hidden: &[ObjectType], deleted: &[u32]) -> HashSet<u32> {
    let gone = |placement: u32| deleted.contains(&placement) || placements.get(placement as usize).is_some_and(|placement| hidden.contains(&placement.kind));
    (0u32..).zip(made_by).filter(|(_, placement)| placement.is_some_and(gone)).map(|(object, _)| object).collect()
}

/// `visible` without the instances of the objects in `hidden`, and those of
/// their effects.
fn drop_objects(scene: &Scene, hidden: &HiddenObjects, visible: &mut VisibleSet) {
    let hidden = HiddenPicks::of(hidden);
    if hidden.is_empty() {
        return;
    }
    visible.instances.retain(|&(index, _)| scene.instances.get(index as usize).is_none_or(|instance| !hidden.holds(instance.pick)));
}

/// A list a game's frame keeps for itself, holding something of object 0
/// and of object 1: each file with one gives it to the table test below.
#[cfg(test)]
pub(crate) struct HidingProbe {
    pub name: &'static str,
    /// The objects of the two that it draws, given the published set.
    pub drawn: DrawnOf,
}

#[cfg(test)]
type DrawnOf = Box<dyn Fn(&VisibleSet) -> Vec<u32>>;

#[cfg(test)]
impl HidingProbe {
    pub fn new(name: &'static str, drawn: impl Fn(&VisibleSet) -> Vec<u32> + 'static) -> Self {
        Self { name, drawn: Box::new(drawn) }
    }
}

/// The instances a stage draws in place of an object's own (shadow mirrors,
/// a light's duplicates) or apart from the frame's visible set (the effects
/// of a stage with its own), each by the object or effect it stands for, so
/// the stage can leave out a hidden object's.
#[derive(Debug, Clone, Default)]
pub struct ObjectStandIns {
    owners: HashMap<u32, PickId>,
    hidden: HiddenObjects,
}

impl ObjectStandIns {
    /// Read the level's hidden objects from `hidden` from now on.
    pub fn follow(&mut self, hidden: &HiddenObjects) {
        self.hidden = hidden.clone();
    }

    /// `instance` stands for what `original` picks; one that is no object's
    /// (structure) always shows.
    pub fn stand_in(&mut self, instance: u32, original: PickId) {
        if matches!(original.decode(), Picked::Object(_) | Picked::Effect(_)) {
            self.owners.insert(instance, original);
        }
    }

    /// Drop from `instances` those standing for an object `edits` touched:
    /// where it was is no longer what the stage draws.
    pub fn drop_edited(&self, edits: &ObjectEdits, instances: &mut Vec<u32>) {
        let object = |instance: &u32| match self.owners.get(instance)?.decode() {
            Picked::Object(object) => Some(object),
            _ => None,
        };
        instances.retain(|instance| edits.of(object(instance)).is_none());
    }

    /// Whether any object is hidden at all.
    pub fn hides_any(&self) -> bool {
        !HiddenPicks::of(&self.hidden).is_empty()
    }

    /// Those of `instances` whose object shows, at full strength.
    pub fn shown(&self, instances: &[u32]) -> Vec<(u32, f32)> {
        let hidden = HiddenPicks::of(&self.hidden);
        instances
            .iter()
            .filter(|instance| hidden.is_empty() || self.owners.get(instance).is_none_or(|&pick| !hidden.holds(pick)))
            .map(|&instance| (instance, 1.0))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::effects::{decals_halo1, effects, light_volumes_halo2};
    use crate::render::render_picking_placements::tests::placement;
    use crate::render::views::render_player_view_halo2::tests::object_scene;
    use crate::render::views::{render_player_view_halo1, render_player_view_halo2};
    use crate::render::{
        render_lens_flares_halo4, render_lightmap_shadows, render_lightmap_shadows_halo2, render_lightmap_shadows_halo4, render_lightmap_shadows_reach,
        render_lights_halo1, render_lights_halo4, render_lights_reach, render_objects_halo4, render_objects_reach,
    };
    use blam_sim::effects::effects::EffectTimes;
    use blam_sim::effects::screen_effect::{Gen3ScreenDefinition, Gen3ScreenEffectAt, Gen3ScreenSettings, Halo3LevelScreen, LevelScreenPlacement};
    use blam_sim::effects::screen_effect_halo4::H4LevelScreen;
    use blam_sim::objects::object_edits::ObjectEdit;
    use blam_sim::render::render_view::PartFollow;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    /// The effects of objects 0 and 1 that `game` draws with its visible
    /// set, by what makes them: each object's instance in `scene`, then any
    /// that are of no object. Halo CE's draw in a stage of their own.
    fn effect_draws(game: GameId, scene: &mut Scene) -> Vec<(&'static str, Vec<u32>)> {
        let mut draws = Vec::new();
        if game != GameId::HaloCe {
            draws.push(("particles", effects::tests::particles_of_objects(scene)));
        }
        if game == GameId::Halo2 {
            draws.push(("light volumes, liquids and antennas", light_volumes_halo2::tests::sprites_of_objects(scene)));
        }
        draws
    }

    /// A stage with a visible set of its own, over the particles of objects
    /// 0 and 1.
    fn stage_probe(name: &'static str, hidden: &HiddenObjects) -> HidingProbe {
        let mut scene = Scene::default();
        let draws = effects::tests::particles_of_objects(&mut scene);
        let mut stand_ins = ObjectStandIns::default();
        stand_ins.follow(hidden);
        for &draw in &draws {
            stand_ins.stand_in(draw, scene.instances[draw as usize].pick);
        }
        HidingProbe::new(name, move |_| {
            let shown = stand_ins.shown(&draws);
            let shows = |draw: &u32| shown.iter().any(|(instance, _)| instance == draw);
            assert!(draws[2..].iter().all(shows), "an effect of no object stays");
            (0u32..).zip(&draws[..2]).filter(|(_, draw)| shows(draw)).map(|(object, _)| object).collect()
        })
    }

    /// What objects 0 and 1 do to the whole picture: 0 boosts its exposure,
    /// 1 takes its color.
    fn screen_settings() -> [Gen3ScreenSettings; 2] {
        [Gen3ScreenSettings { exposure_boost: 1.0, ..Default::default() }, Gen3ScreenSettings { desaturate: 1.0, ..Default::default() }]
    }

    /// Which of [`screen_settings`] `sampled` holds.
    fn screened(sampled: &Gen3ScreenSettings) -> Vec<u32> {
        [sampled.exposure_boost, sampled.desaturate].iter().zip(0..).filter(|(strength, _)| **strength > 0.0).map(|(_, object)| object).collect()
    }

    /// The area screen effects of Halo 3, ODST and Reach.
    fn screen_probe(hidden: &HiddenObjects) -> HidingProbe {
        let placed = |object, settings| {
            let definition = Gen3ScreenDefinition {
                settings,
                radius: 1.0,
                delay: 0.0,
                strict_delay: false,
                lifetime: 0.0,
                outside_radius: false,
                no_camera_falloffs: false,
                distance_falloff: None,
                time_falloff: None,
                angle_falloff: None,
                object_falloff: None,
                predates_object_falloff: false,
                shader: None,
            };
            let effect = Gen3ScreenEffectAt {
                object: 0,
                node: 0,
                position: [0.0; 3],
                follow: PartFollow::Turned,
                scale_by: String::new(),
                times: Arc::new(EffectTimes::lasting()),
                event: 0,
                remade: false,
                definitions: Arc::new(vec![definition]),
            };
            LevelScreenPlacement { object: Some(object), ..LevelScreenPlacement::new(&[effect], &IDENTITY_TRANSFORM, None) }
        };
        let [boost, gray] = screen_settings();
        let mut screen = Halo3LevelScreen::new(vec![placed(0, boost), placed(1, gray)], None).expect("two are placed");
        screen.follow(hidden);
        HidingProbe::new("screen effects", move |_| screened(&screen.sample(&View::default(), 1.0)))
    }

    /// The lists `game`'s frame keeps for itself, reading `hidden`. Ripples
    /// have a test of their own beside their ring (blam-sim).
    fn probes(game: GameId, hidden: &HiddenObjects) -> Vec<HidingProbe> {
        let halo3_rig = || render_lightmap_shadows::tests_shadows::hiding_probes(hidden);
        match game {
            GameId::HaloCe => {
                let scene = object_scene(&[0, 1]);
                let mut probes = render_lights_halo1::admission::tests::hiding_probes(hidden);
                probes.push(render_player_view_halo1::mirror_hiding_probe(hidden));
                probes.push(HidingProbe::new("object shadows", move |visible| {
                    render_player_view_halo1::rendered_objects(&scene, visible).into_iter().collect()
                }));
                probes.push(stage_probe("effect scenery", hidden));
                probes.push(decals_halo1::live::tests::hiding_probe(hidden));
                probes
            }
            GameId::Halo2 => {
                let mut probes = render_player_view_halo2::tests::hiding_probes(hidden);
                probes.push(render_lightmap_shadows_halo2::tests::hiding_probe());
                probes
            }
            GameId::Halo3 | GameId::Halo3Odst => {
                let mut probes = halo3_rig();
                probes.push(stage_probe("distortions", hidden));
                probes.push(screen_probe(hidden));
                probes
            }
            GameId::HaloReach => {
                let mut probes = render_lights_reach::light_hiding_probes(hidden);
                probes.push(screen_probe(hidden));
                probes.push(render_lightmap_shadows_reach::tests::hiding_probe(hidden));
                probes.push(render_objects_reach::imposters::tests::hiding_probe(hidden));
                // Its flares draw through Halo 3's rig, holding nothing else.
                probes.extend(halo3_rig().into_iter().filter(|probe| probe.name == "lens flares"));
                probes
            }
            GameId::Halo4 | GameId::Halo2Amp => {
                let mut probes = render_lens_flares_halo4::hiding_probes(hidden);
                let [boost, gray] = screen_settings();
                let screen = H4LevelScreen::on_objects(&[(0, boost), (1, gray)], hidden);
                probes.extend([
                    HidingProbe::new("screen effects", move |_| screened(&screen.sample(&View::default()))),
                    render_lights_halo4::screen::tests::hiding_probe(hidden),
                    render_lights_halo4::shadows::tests::hiding_probe(hidden),
                    render_lights_halo4::forward::tests::hiding_probe(hidden),
                    render_lightmap_shadows_halo4::tests::hiding_probe(hidden),
                    render_objects_halo4::imposters::tests::hiding_probe(hidden),
                ]);
                probes
            }
            GameId::CampaignEvolved | GameId::Halo5 => unreachable!("no level view"),
        }
    }

    /// Object 0 is a crate, object 1 a vehicle. Hiding a type takes its
    /// object and the object's effects out of the draws and of every list
    /// the frame keeps, and leaves the other's; showing it again brings them
    /// back.
    #[test]
    fn hiding_an_object_type_reaches_every_consumer_of_every_game() {
        let placements = [ObjectType::Crate, ObjectType::Vehicle].map(|kind| placement(kind, 0, [0.0; 3]));
        let scene = object_scene(&[0, 1]);
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let handle = HiddenObjects::default();
            let probes = probes(game, &handle);
            assert!(!probes.is_empty(), "{game:?}");
            let mut effect_scene = Scene::default();
            let effects = effect_draws(game, &mut effect_scene);
            let steps: [(&[ObjectType], &[u32]); 4] = [(&[], &[0, 1]), (&[ObjectType::Crate], &[1]), (&[ObjectType::Vehicle], &[0]), (&[], &[0, 1])];
            for (types, left) in steps {
                let hidden = hidden_among(&[Some(0), Some(1)], &placements, types, &[]);
                handle.set(hidden.clone());
                handle.set_created(hidden);
                let drawn = |scene: &Scene, instances: &[u32]| {
                    let mut visible = VisibleSet { instances: instances.iter().map(|&index| (index, 1.0)).collect(), objects: Vec::new() };
                    drop_objects(scene, &handle, &mut visible);
                    visible
                };
                let visible = drawn(&scene, &[0, 1]);
                let left = left.iter().copied().collect::<BTreeSet<u32>>();
                assert_eq!(visible.instances.iter().map(|&(index, _)| index).collect::<BTreeSet<_>>(), left, "{game:?}'s draws with {types:?} hidden");
                for (kind, draws) in &effects {
                    let expected: Vec<(u32, f32)> = (0u32..).zip(draws).filter(|(object, _)| *object > 1 || left.contains(object)).map(|(_, &draw)| (draw, 1.0)).collect();
                    assert_eq!(drawn(&effect_scene, draws).instances, expected, "{game:?}'s {kind} with {types:?} hidden");
                }
                for probe in &probes {
                    assert_eq!((probe.drawn)(&visible).into_iter().collect::<BTreeSet<_>>(), left, "{game:?}'s {} with {types:?} hidden", probe.name);
                }
            }
        }
    }

    /// A deleted placement's objects hide whatever their type, all of them;
    /// an object no placement made (a sky's) never hides.
    #[test]
    fn a_deleted_placement_hides_what_it_made() {
        let placements = [ObjectType::Crate, ObjectType::Crate, ObjectType::Vehicle].map(|kind| placement(kind, 0, [0.0; 3]));
        let made_by = [Some(0), Some(1), Some(1), None, Some(2)];
        assert_eq!(hidden_among(&made_by, &placements, &[], &[1]), HashSet::from([1, 2]));
        assert_eq!(hidden_among(&made_by, &placements, &[ObjectType::Vehicle], &[0]), HashSet::from([0, 4]));
        assert_eq!(hidden_among(&made_by, &placements, &[ObjectType::Biped], &[]), HashSet::new());
    }

    /// An object's stand-in goes with it, by hiding and by an edit of it;
    /// structure's stays. An effect names its object by the other index, so
    /// neither index takes the other's.
    #[test]
    fn a_stand_in_goes_with_its_object() {
        let hidden = HiddenObjects::default();
        let mut stand_ins = ObjectStandIns::default();
        stand_ins.follow(&hidden);
        for (instance, original) in [(10, PickId::object(3)), (11, PickId::object(4)), (12, PickId::NONE), (13, PickId::effect(3)), (14, PickId::effect(4))] {
            stand_ins.stand_in(instance, original);
        }
        let all = [10, 11, 12, 13, 14];
        let shown = || stand_ins.shown(&all).into_iter().map(|(instance, _)| instance).collect::<Vec<_>>();
        assert!(!stand_ins.hides_any());
        assert_eq!(shown(), all);
        hidden.set(HashSet::from([3]));
        assert!(stand_ins.hides_any());
        assert_eq!(shown(), [11, 12, 13, 14]);
        hidden.set_created(HashSet::from([4]));
        assert_eq!(shown(), [11, 12, 13]);
        hidden.set(HashSet::new());
        assert!(stand_ins.hides_any());
        assert_eq!(shown(), [10, 11, 12, 13]);

        let mut edits = ObjectEdits::default();
        edits.insert(4, ObjectEdit::Gone);
        let mut left = all.to_vec();
        stand_ins.drop_edited(&edits, &mut left);
        assert_eq!(left, [10, 12, 13, 14]);
    }
}
