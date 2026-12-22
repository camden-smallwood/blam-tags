//! Which of a level's dynamic lights a Halo 2 view draws, and how strongly
//! (MCC Sapien addresses).
//!
//! `render_lights` (`0x815DC0`) takes the lights the camera collected
//! (`0x8136B0`) that their distance has not faded out (`0x9F7580`), hands
//! them to the view's tracker ([`blam_sim::render::render_light_suppression_halo2`])
//! and draws those it leaves above 0.07.
//! `rasterizer_light_begin` (`0xAA5B40`) then scales the diffuse color by the
//! distance fade and by the tracker's strength. That strength is itself the
//! fade once it has settled, so the light goes by the square of it.
//!
//! An effect's light only counts while the effect has it lit. Its frustum
//! lights are not placed, so they take no place here.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::objects::light_locations::LightPartition;
use blam_sim::objects::lights_halo2::{H2DynamicLight, H2LevelEffectLight};
use blam_sim::objects::object_attachments_halo2::{Halo2FlareLight, light_flags};
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::render::render_light_suppression_halo2::{
    Halo2SuppressionCandidate, Halo2SuppressionLimit, Halo2WindowSuppression, halo2_projected_size_in,
};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::Level;

use crate::render::render_visibility::{VisibilityRegionView, collect_lights};

/// What `0x8136B0` hands the tracker's limit.
const LIGHT_LIMIT: Halo2SuppressionLimit = Halo2SuppressionLimit { kept: 3, step: 0.01 };

/// `render_lights` draws a light the tracker leaves above this.
const LEAST_STRENGTH: f32 = 0.07;

/// How much of a light its view draws this frame, which the light's
/// receivers read as they draw.
#[derive(Debug)]
pub struct H2LightLevel(AtomicU32);

impl Default for H2LightLevel {
    fn default() -> Self {
        Self(AtomicU32::new(1f32.to_bits()))
    }
}

impl H2LightLevel {
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    pub(crate) fn set(&self, level: f32) {
        self.0.store(level.to_bits(), Ordering::Relaxed);
    }
}

/// What a view chooses a light by.
#[derive(Debug, Clone)]
struct ChosenLight {
    collected: Halo2FlareLight,
    parent: Option<usize>,
    on_weapon: bool,
    framerate_killer: bool,
    effect: Option<Arc<H2LevelEffectLight>>,
    level: Arc<H2LightLevel>,
}

impl ChosenLight {
    fn of(level: &Level, light: &H2DynamicLight) -> Self {
        // No placement names a parent, so its object is its own ultimate one.
        let parent = light.source.parent();
        let placed = parent.and_then(|object| level.scenario.placements.get(level.objects.get(object)?.placement as usize));
        Self {
            collected: light.collected,
            parent,
            on_weapon: placed.is_some_and(|placed| placed.kind == ObjectType::Weapon),
            framerate_killer: light.definition.has(light_flags::FRAMERATE_KILLER),
            effect: light.effect.clone(),
            level: Arc::default(),
        }
    }

    /// Whether there is a light to collect at `time`.
    fn exists(&self, time: f32) -> bool {
        self.effect.as_ref().is_none_or(|effect| effect.draw_light(time).is_some())
    }
}

/// A level's dynamic lights, by their place in its list, and the view's
/// tracker of them.
#[derive(Debug, Default)]
pub struct H2LightSuppression {
    lights: Vec<ChosenLight>,
    /// The clusters listing each light.
    listed: LightPartition,
    /// The view's, whichever of the level's edits it shows.
    window: Arc<Mutex<Halo2WindowSuppression>>,
}

impl H2LightSuppression {
    pub fn of_level(level: &Level, lights: &[H2DynamicLight]) -> Self {
        Self {
            lights: lights.iter().map(|light| ChosenLight::of(level, light)).collect(),
            listed: LightPartition::of_level(level, lights.iter().map(|light| Some(light.collected.search))),
            window: Arc::default(),
        }
    }

    /// These after an edit left the level `lights`: those of `changed`, by
    /// index, moved, added past the last, or gone (`false`: no view collects
    /// it again). Every other light keeps its place, its receivers' level and
    /// the strength the view's tracker has it at.
    #[must_use]
    pub fn edited(&self, level: &Level, lights: &[H2DynamicLight], changed: &[(usize, bool)]) -> Self {
        let chosen = self.chosen_after(changed.iter().filter_map(|&(index, _)| Some((index, ChosenLight::of(level, lights.get(index)?)))));
        // A level loaded with no light has no lists to add to.
        let listed = if self.lights.is_empty() {
            LightPartition::of_level(level, chosen.iter().map(|light| Some(light.collected.search)))
        } else {
            let relisted = changed.iter().map(|&(index, exists)| (index as u32, lights.get(index).filter(|_| exists).map(|light| light.collected.search)));
            self.listed.relisted_in(level, relisted)
        };
        Self { lights: chosen, listed, window: Arc::clone(&self.window) }
    }

    /// The lights with each of `changed` in its place, or past the last. One
    /// that has a place keeps the level its receivers read.
    fn chosen_after(&self, changed: impl IntoIterator<Item = (usize, ChosenLight)>) -> Vec<ChosenLight> {
        let mut chosen = self.lights.clone();
        for (index, light) in changed {
            match chosen.get_mut(index) {
                Some(known) => *known = ChosenLight { level: Arc::clone(&known.level), ..light },
                None => chosen.push(light),
            }
        }
        chosen
    }

    /// The level light `light`'s receivers draw it at.
    pub fn level(&self, light: usize) -> Option<Arc<H2LightLevel>> {
        self.lights.get(light).map(|light| Arc::clone(&light.level))
    }

    /// Collect from the clusters a walk reached; `None` with every cluster
    /// shown or no walk, when the whole view stands for them.
    pub fn collect(&self, region: Option<&VisibilityRegionView>) {
        collect_lights(&self.listed, region);
    }

    /// This frame's moment on the view's clock: `dt` 0 is a still.
    pub fn set_moment(&self, time: f32, dt: f32) {
        self.window.lock().unwrap_or_else(PoisonError::into_inner).set_moment(time, dt);
    }

    /// Run the view's tracker for this frame and set each light's level,
    /// which is returned too: 0 for one that does not draw. `hidden`: the
    /// lights whose object is hidden, by the same index.
    pub fn frame(&self, view: &View, hidden: &[bool]) -> Vec<f32> {
        let mut window = self.window.lock().unwrap_or_else(PoisonError::into_inner);
        let time = window.time();
        let eye = view.position;
        let considered = self.listed.considered(view);
        let order: Vec<usize> = match self.listed.collected() {
            Some(walked) => walked.iter().map(|&light| light as usize).collect(),
            None => (0..self.lights.len()).filter(|&light| considered(light)).collect(),
        };
        let candidates: Vec<Halo2SuppressionCandidate> = order
            .into_iter()
            .filter(|&key| !hidden.get(key).copied().unwrap_or(false))
            .filter_map(|key| {
                let light = self.lights.get(key)?;
                let bounds = light.collected.search.bounds;
                (light.collected.reaches(eye) && light.exists(time)).then(|| Halo2SuppressionCandidate {
                    key,
                    alpha: light.collected.fade(eye),
                    size: halo2_projected_size_in(view, bounds.center, bounds.radius),
                    parent: light.parent,
                    on_weapon: light.on_weapon,
                    framerate_killer: light.framerate_killer,
                })
            })
            .collect();
        let mut levels = vec![0.0; self.lights.len()];
        for (key, strength) in window.frame(&candidates, LIGHT_LIMIT).strengths() {
            if strength > LEAST_STRENGTH {
                levels[key] = strength * self.lights[key].collected.fade(eye);
            }
        }
        for (light, &level) in self.lights.iter().zip(&levels) {
            light.level.set(level);
        }
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::objects::object_attachments_halo2::Halo2LightDefinition;
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};
    use blam_sim::structures::structure_bsp_constants::ClusterReference;

    use crate::render::render_visibility::RegionCluster;

    /// Looking down +x from the origin.
    fn view() -> View {
        let forward = [1.0, 0.0, 0.0];
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.05),
            size: [64, 64],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    /// A light on nothing at `x` that reaches 1 and begins to fade 5 past
    /// that.
    fn light(x: f32) -> ChosenLight {
        let definition = Halo2LightDefinition { size: [1.0; 2], radius: 1.0, fade_begins: 5.0, ..Halo2LightDefinition::default() };
        ChosenLight {
            collected: definition.flare_light([x, 0.0, 0.0], [1.0, 0.0, 0.0], None, None).expect("a light"),
            parent: None,
            on_weapon: false,
            framerate_killer: false,
            effect: None,
            level: Arc::default(),
        }
    }

    /// [`light`] on object `object`.
    fn on(x: f32, object: usize) -> ChosenLight {
        ChosenLight { parent: Some(object), ..light(x) }
    }

    /// `lights`, in cluster 0 up to x = 6 and cluster 1 past it.
    fn of(lights: Vec<ChosenLight>) -> H2LightSuppression {
        let located = lights
            .iter()
            .map(|light| {
                let bounds = light.collected.search.bounds;
                Some((ClusterReference { bsp: 0, cluster: u16::from(bounds.center[0] >= 6.0) }, bounds))
            })
            .collect();
        H2LightSuppression { lights, listed: LightPartition::new(located, &|start, _| vec![start]), ..H2LightSuppression::default() }
    }

    fn assert_levels(levels: &[f32], want: &[f32]) {
        assert!(levels.len() == want.len() && levels.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{levels:?}, not {want:?}");
    }

    /// Half faded a light draws a quarter: once for its distance and once
    /// for the strength the tracker settles at, which is that same fade. It
    /// stops drawing where that falls to 0.07, and once it has faded out it
    /// is not collected, so that it no longer keeps its object's other light
    /// out. Its receivers read what the frame says.
    #[test]
    fn a_light_fades_twice_over_with_its_distance() {
        // The fade begins 6 away and is over at 16.
        for (x, want) in [(5.0, 1.0), (11.0, 0.25), (15.2, 0.08 * 0.08), (15.4, 0.0), (16.1, 0.0)] {
            let lights = of(vec![light(x)]);
            let receivers = lights.level(0).expect("placed");
            assert_eq!(receivers.get(), 1.0, "no frame yet");
            assert_levels(&lights.frame(&view(), &[]), &[want]);
            assert_levels(&[receivers.get()], &[want]);
        }
        for (x, other) in [(15.4, 0.0), (16.1, 1.0)] {
            assert_levels(&of(vec![on(x, 4), on(2.0, 4)]).frame(&view(), &[]), &[0.0, other]);
        }
    }

    /// A light seen close and backed away from keeps the strength it had, so
    /// it fades but once until it is lost.
    #[test]
    fn a_light_backed_away_from_keeps_its_strength() {
        let lights = of(vec![light(5.0)]);
        lights.set_moment(1.0, 0.1);
        assert_levels(&lights.frame(&view(), &[]), &[1.0]);
        let back = View { position: [-6.0, 0.0, 0.0], ..view() };
        lights.set_moment(1.1, 0.1);
        lights.collect(Some(&region(&[0])));
        assert_levels(&lights.frame(&back, &[]), &[0.5]);
        assert_levels(&of(vec![light(5.0)]).frame(&back, &[]), &[0.25]);
    }

    /// An edit moves a light and adds one: the moved light's receivers still
    /// read what the frame says of it, and the loaded lights keep theirs.
    #[test]
    fn an_edited_lights_receivers_read_it_where_it_went() {
        let loaded = of(vec![light(11.0), light(3.0)]);
        let receivers = [0, 1].map(|index| loaded.level(index).expect("placed"));
        let edited = of(loaded.chosen_after([(0, light(5.0)), (2, light(15.4))]));
        assert_levels(&edited.frame(&view(), &[]), &[1.0, 1.0, 0.0]);
        assert_levels(&receivers.each_ref().map(|level| level.get()), &[1.0, 1.0]);
        assert_levels(&loaded.frame(&view(), &[]), &[0.25, 1.0]);
        assert_levels(&receivers.each_ref().map(|level| level.get()), &[0.25, 1.0]);
    }

    fn region(clusters: &[u16]) -> VisibilityRegionView {
        VisibilityRegionView { clusters: clusters.iter().map(|&cluster| RegionCluster { cluster: (0, cluster), ..RegionCluster::default() }).collect() }
    }

    /// The three largest on screen draw. A hidden object's light leaves its
    /// place to the next, and so does one in a cluster the walk missed.
    #[test]
    fn a_view_draws_its_three_largest_lights() {
        let lights = || of([2.0, 3.0, 4.0, 5.0].map(light).into());
        assert_levels(&lights().frame(&view(), &[false; 4]), &[1.0, 1.0, 1.0, 0.0]);
        assert_levels(&lights().frame(&view(), &[true, false, false, false]), &[0.0, 1.0, 1.0, 1.0]);
        let split = of(vec![light(2.0), light(6.0), light(5.0)]);
        split.collect(Some(&region(&[0])));
        assert_levels(&split.frame(&view(), &[]), &[1.0, 0.0, 1.0]);
        split.collect(None);
        assert_levels(&split.frame(&view(), &[]), &[1.0; 3]);
    }

    /// Two lights hung on one object: the first collected draws. The control:
    /// lights hung on nothing all draw.
    #[test]
    fn an_object_lights_with_one_of_its_lights() {
        assert_levels(&of(vec![on(3.0, 4), on(2.0, 4), light(4.0)]).frame(&view(), &[]), &[1.0, 0.0, 1.0]);
        assert_levels(&of(vec![light(3.0), light(2.0), light(4.0)]).frame(&view(), &[]), &[1.0; 3]);
    }
}
