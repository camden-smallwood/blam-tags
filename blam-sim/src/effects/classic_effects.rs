//! What Halo CE's effects show in a running world: the particles their events
//! let go, the particle systems (`pctl`) that parts and attachments make, and
//! the sprites of the objects' widgets. One world holds them for the whole
//! level, because the game has one pool of each for all of it, and hands them
//! out as one kind of sprite ([`CeSprite`]).
//!
//! What these effects ask for in decals is passed to the effect world.
//!
//! The game steps the two kinds by different clocks. Effects and their
//! particles go by the tick, 30 a second, and are drawn between their last two
//! ticks (update 0x5E5910; drawn 0x673AF0, the share of the tick 0x673B27);
//! `game_frame` (0x4BDE90) leaves them alone in a frame that owes no tick
//! (0x4BDF15). Particle systems go by the rendered frame (0x5C6B60).

use crate::bitmaps::bitmap_group_halo1::CeSecondaryMap;
use crate::effects::effect_rules::EffectRules;
use crate::effects::effect_world::{DecalRequest, PartKey, WorldStep};
use crate::effects::effects::definition::{EffectPartKind, EffectTrigger};
use crate::effects::effects::started::{EffectHost, StartedEffects};
use crate::effects::effects_halo1::sim::EffectParticles;
use crate::effects::particle_systems_halo1::CeParticleSystemDefinition;
use crate::effects::particle_systems_halo1::sim::ParticleSystems;
use crate::effects::sort_bias::SortBias;
use crate::effects::surroundings::Surroundings;
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_time_halo1::{PRE_ROLL, STEP};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_attachments::{Carried, Scales};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin};
use crate::objects::widgets_halo1::{CeWidgets, WidgetDefinition};
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_view::{Mat4, View, ViewFrame, mat_vec, view_frame_of};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::tag_options_halo1::{CeOption, FadeMode};
use blam_tags::{TagStruct, game::GameId};
use blam_tags_definitions::runtime::TagReference;
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// How a sprite of Halo CE's `effect` shader is drawn: what the shader fields
/// of its tag say. Equal looks are the same `Arc`.
#[derive(Debug, Clone, PartialEq)]
pub struct CeSpriteLook {
    pub bitmap: TagReference,
    pub blend: FramebufferBlend,
    pub nonlinear_tint: bool,
    /// The picture ends at its edge; else it goes on from the other side.
    pub clamp: bool,
    /// `map flags`' `unfiltered`.
    pub point_sampled: bool,
    pub fades: FadeMode,
    pub sort: SortBias,
    /// The shader's second `bitmap`.
    pub secondary: Option<CeSecondaryMap>,
}

impl CeSpriteLook {
    /// The one `Arc` of all looks equal to this, for as long as anybody holds
    /// it: draws are cut where the look changes, and two tags with the same
    /// shader fields need no cut between them.
    pub(crate) fn shared(self) -> Arc<Self> {
        static LOOKS: Mutex<Vec<Weak<CeSpriteLook>>> = Mutex::new(Vec::new());
        let mut looks = LOOKS.lock().unwrap_or_else(PoisonError::into_inner);
        looks.retain(|known| known.strong_count() > 0);
        if let Some(known) = looks.iter().filter_map(Weak::upgrade).find(|known| **known == self) {
            return known;
        }
        let look = Arc::new(self);
        looks.push(Arc::downgrade(&look));
        look
    }

    /// The shader fields of `holder`, a `particle` or a state of a
    /// `particle_system`, for sprites of `bitmap`.
    pub(crate) fn read(holder: TagStruct<'_>, bitmap: TagReference, secondary: Option<Arc<CeSecondaryMap>>) -> Arc<Self> {
        Self {
            bitmap,
            blend: FramebufferBlend::read(holder),
            nonlinear_tint: holder.has_flag("shader flags", "nonlinear tint"),
            clamp: false,
            point_sampled: holder.has_flag("map flags", "unfiltered"),
            fades: FadeMode::read(holder, "framebuffer fade mode").unwrap_or_default(),
            sort: if holder.has_flag("shader flags", "sort bias") { SortBias::CE_NEARER } else { SortBias::default() },
            secondary: secondary.map(Arc::unwrap_or_clone),
        }
        .shared()
    }
}

/// One sprite, laid out for a view.
#[derive(Debug, Clone, PartialEq)]
pub struct CeSprite {
    /// Place, u and v: left bottom, right bottom, left top, right top.
    pub corners: [[f32; 5]; 4],
    /// Red, green, blue, alpha.
    pub color: [f32; 4],
    pub normal: [f32; 3],
    /// The middle of all sprites of its draw, which are sorted together.
    pub center: [f32; 3],
    /// Image of the look's bitmap.
    pub image: u16,
    pub look: Arc<CeSpriteLook>,
    /// One draw's sprites have one key and stand together in the list.
    pub key: PartKey,
    pub cluster: Option<ClusterReference>,
    /// On what only its holder sees from the eyes.
    pub first_person: bool,
}

/// Pixels across a sphere of `radius` around `center` in `view`, measured
/// along `right`; infinite behind the eye.
pub fn screen_diameter(view: &View, center: [f32; 3], right: [f32; 3], radius: f32) -> f32 {
    let mut screen = Screen::of(view);
    screen.frame.right = right;
    screen.diameter(center, radius)
}

/// A view as sprites ask it, worked out once for all of them.
#[derive(Debug)]
pub(crate) struct Screen {
    pub frame: ViewFrame,
    to_clip: Mat4,
    /// Pixels.
    half_width: f32,
}

impl Screen {
    pub fn of(view: &View) -> Self {
        Self { frame: view_frame_of(view), to_clip: view.view_projection(), half_width: view.size[0].max(1) as f32 * 0.5 }
    }

    /// See [`screen_diameter`].
    pub fn diameter(&self, center: [f32; 3], radius: f32) -> f32 {
        let clip = |[x, y, z]: [f32; 3]| mat_vec(&self.to_clip, [x, y, z, 1.0]);
        let middle = clip(center);
        let side = clip(std::array::from_fn(|axis| center[axis] + self.frame.right[axis] * radius));
        if middle[3] <= 1e-6 || side[3] <= 1e-6 {
            return f32::INFINITY;
        }
        ((side[0] / side[3] - middle[0] / middle[3]).abs() * self.half_width * 2.0).max(0.0)
    }

    /// World units a pixel covers at `center`.
    pub fn pixel(&self, center: [f32; 3]) -> f32 {
        2.0 / self.diameter(center, 1.0).max(1e-4)
    }
}

/// Which of an object's two streams of random numbers something draws from.
/// What stands on no object shares one pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct StreamKey {
    pub object: Option<ObjectIndex>,
    /// Of an effect marked `must be deterministic`.
    pub deterministic: bool,
}

/// The streams that are in use ([`CeRandom::for_object`]).
#[derive(Debug, Default)]
pub(crate) struct Streams(BTreeMap<StreamKey, CeRandom>);

impl Streams {
    pub fn of(&mut self, key: StreamKey, objects: &LevelObjects) -> &mut CeRandom {
        self.0.entry(key).or_insert_with(|| {
            // An object the scenario places keeps its numbers when another one
            // is added or deleted.
            let origin = key.object.and_then(|object| objects.get(object)).map(|object| object.origin);
            let number = match origin {
                Some(ObjectOrigin::Placed { placement, .. }) => placement,
                Some(
                    ObjectOrigin::VariantChild { .. }
                    | ObjectOrigin::Held { .. }
                    | ObjectOrigin::Sky { .. }
                    | ObjectOrigin::Made
                    | ObjectOrigin::Opened,
                )
                | None => key.object.map_or(u32::MAX, |object| 0x8000_0000 | object.0),
            };
            CeRandom::for_object(number, key.deterministic)
        })
    }
}

/// Halo CE's particles, particle systems, glows, light volumes and lightning,
/// and what Halo CE's effects ask for in decals.
#[derive(Default)]
pub struct ClassicEffectWorld {
    effects: EffectParticles,
    systems: ParticleSystems,
    widgets: CeWidgets,
    streams: Streams,
    decals: Vec<DecalRequest>,
    active_clusters: ActiveClusters,
    /// The ticks of the effects.
    ticks: SimClock,
    /// The rendered frames.
    frames: SimClock,
}

/// The level's activation mask, shared by all views. A preview has no mask.
#[derive(Default)]
pub(crate) struct ActiveClusters(Option<HashSet<ClusterReference>>);

impl ActiveClusters {
    pub(crate) fn admits(&self, cluster: Option<ClusterReference>) -> bool {
        self.0.as_ref().is_none_or(|active| cluster.is_some_and(|cluster| active.contains(&cluster)))
    }

    pub(crate) fn admits_point(&self, around: &dyn Surroundings, point: [f32; 3]) -> bool {
        self.0.is_none() || self.admits(around.cluster(point))
    }
}

impl ClassicEffectWorld {
    /// `systems` and `widgets`: what the objects carry themselves.
    pub(crate) fn new(systems: Vec<Carried<CeParticleSystemDefinition>>, widgets: Vec<Carried<WidgetDefinition>>) -> Self {
        Self { systems: ParticleSystems::new(systems), widgets: CeWidgets::new(widgets), ..Self::default() }
    }

    /// What the objects of `family` carry ends, and what they carry now starts.
    /// Particles already let go into the world live on.
    pub(crate) fn replace(
        &mut self,
        family: &[ObjectIndex],
        systems: Vec<Carried<CeParticleSystemDefinition>>,
        widgets: Vec<Carried<WidgetDefinition>>,
    ) {
        self.effects.leave(family);
        self.systems.replace(family, systems);
        self.widgets.replace(family, widgets);
    }

    /// Set the union of the views' active clusters for this level. An empty
    /// set means no cluster is active; an opened preview leaves the mask unset.
    pub fn set_active_clusters(&mut self, clusters: &[ClusterReference]) {
        let active = self.active_clusters.0.get_or_insert_with(HashSet::new);
        active.clear();
        active.extend(clusters.iter().copied());
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let time = cx.moment.time;
        if cx.states.objects().game != GameId::HaloCe || !time.is_finite() {
            return;
        }
        let Self { effects, systems, widgets, streams, decals, active_clusters, ticks, frames } = self;
        let policy = &EffectRules::HALO1.step;
        let anew = frames.last().is_none_or(|last| time < last);
        if anew {
            (*ticks, *streams) = (SimClock::default(), Streams::default());
            effects.clear();
            systems.restart();
            decals.clear();
        }
        let before = ticks.last().unwrap_or(time - f64::from(PRE_ROLL));
        effects.follow(cx, before);
        systems.follow(cx, active_clusters);
        ticks.advance(time, 0, policy, PRE_ROLL, &mut || {}, &mut |now, dt| {
            effects.tick(cx, now, streams, systems, decals, active_clusters);
            if anew {
                systems.step(cx, now, dt, streams, active_clusters);
            }
        });
        if anew {
            // What is left of the pre-roll beyond its last tick.
            let left = (time - ticks.last().unwrap_or(time)) as f32;
            if left > 0.0 {
                systems.step(cx, time, left, streams, active_clusters);
            }
        }
        frames.advance(time, 0, &StepPolicy::PerFrame, 0.0, &mut || {}, &mut |now, dt| systems.step(cx, now, dt, streams, active_clusters));
        // How far the frame is into the next tick.
        let share = ticks.last().map_or(1.0, |last| (time - last) / f64::from(STEP)).clamp(0.0, 1.0);
        effects.show(cx, share as f32, active_clusters);
        widgets.step(cx);
    }

    /// The decals asked for since the last call.
    pub(crate) fn take_decals(&mut self) -> Vec<DecalRequest> {
        std::mem::take(&mut self.decals)
    }

    /// Starts what the effects that particles made in the last step play
    /// besides sprites and decals: their lights, sounds and trails, which
    /// belong to other worlds. After [`Self::step`].
    pub(crate) fn start_effects(&mut self, started: &mut StartedEffects) {
        const UNSCALED: Scales = Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE };
        for made in self.effects.take_made() {
            let others = made.definition.events.iter().flat_map(|event| &event.parts).any(|part| match &part.kind {
                EffectPartKind::CeSystem(_) | EffectPartKind::Decal(_) | EffectPartKind::Other(_) => false,
                EffectPartKind::Particles(_)
                | EffectPartKind::Trail(_)
                | EffectPartKind::Volume(_)
                | EffectPartKind::Tracer(_)
                | EffectPartKind::Light(_)
                | EffectPartKind::CheapLight(_)
                | EffectPartKind::Flare(_)
                | EffectPartKind::CheapEmitter(_)
                | EffectPartKind::Ripple(_)
                | EffectPartKind::ScreenEffect(_)
                | EffectPartKind::Liquid(_)
                | EffectPartKind::Shield(_)
                | EffectPartKind::Camo(_)
                | EffectPartKind::Projectile(_)
                | EffectPartKind::Effect(_)
                | EffectPartKind::Sound(_)
                | EffectPartKind::Object(_) => true,
            });
            if others {
                let host = EffectHost::World { frame: made.frame, cluster: made.cluster };
                let run = started.play(&made.definition.tag, host, EffectTrigger::Named, UNSCALED, made.at);
                self.effects.leave_out(run);
            }
        }
    }

    /// Whether a view that stands still shows anything of them that changes.
    pub fn moves(&self) -> bool {
        self.effects.moves() || self.systems.moves() || self.widgets.moves()
    }

    /// How many particles effects have let go and are alive, of at most 1,024
    /// a level: a full pool refuses new ones, and none of the old goes for them
    /// (0x5E4C30, 0x4CFDA0).
    pub fn particles(&self) -> usize {
        self.effects.count()
    }

    /// The sprites of particles and particle systems, put after what `out`
    /// holds. The sprites of one draw stand together.
    pub fn quads(&self, view: &View, out: &mut Vec<CeSprite>) {
        let screen = Screen::of(view);
        self.effects.sprites(&screen, out);
        self.systems.sprites(&screen, out);
    }

    /// The sprites of the objects' glows, light volumes and lightning, put
    /// after what `out` holds. The sprites of one draw stand together.
    pub fn widget_quads(&self, view: &View, out: &mut Vec<CeSprite>) {
        self.widgets.quads(view, out);
    }
}

/// The middle of the corners of `sprites`, given to each as what they are
/// sorted by.
pub(crate) fn sort_together(sprites: &mut [CeSprite]) {
    let count = (sprites.len() * 4).max(1) as f32;
    let mut sum = [0.0f32; 3];
    for corner in sprites.iter().flat_map(|sprite| &sprite.corners) {
        for axis in 0..3 {
            sum[axis] += corner[axis];
        }
    }
    let center = sum.map(|axis| axis / count);
    for sprite in sprites {
        sprite.center = center;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_view::{look_along, reversed_projection};

    fn view() -> View {
        View {
            view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.01, None),
            size: [200, 200],
            forward: [1.0, 0.0, 0.0],
            ..View::default()
        }
    }

    /// At a right angle's field of view the picture is twice as wide as it is
    /// far: a sphere a unit wide two units away takes a quarter of it.
    #[test]
    fn a_sphere_shrinks_with_its_distance_and_fills_the_view_behind_the_eye() {
        let view = view();
        let right = view_frame_of(&view).right;
        let near = screen_diameter(&view, [2.0, 0.0, 0.0], right, 0.5);
        assert!((near - 50.0).abs() < 0.01, "{near}");
        let far = screen_diameter(&view, [4.0, 0.0, 0.0], right, 0.5);
        assert!((far - 25.0).abs() < 0.01, "{far}");
        assert_eq!(screen_diameter(&view, [-2.0, 0.0, 0.0], right, 0.5), f32::INFINITY);
    }

    /// Equal looks are one `Arc`, others are not, and a look nobody holds is
    /// forgotten.
    #[test]
    fn equal_looks_are_one() {
        let look = |point_sampled: bool| CeSpriteLook {
            bitmap: TagReference { group: None, path: "a look of this test".to_owned() },
            blend: FramebufferBlend::Add,
            nonlinear_tint: false,
            clamp: false,
            point_sampled,
            fades: FadeMode::None,
            sort: SortBias::default(),
            secondary: None,
        };
        let first = look(true).shared();
        assert!(Arc::ptr_eq(&first, &look(true).shared()));
        assert!(!Arc::ptr_eq(&first, &look(false).shared()));
    }

    #[test]
    fn a_level_only_admits_particles_in_its_active_clusters() {
        let mut world = ClassicEffectWorld::default();
        let active = ClusterReference { bsp: 0, cluster: 1 };
        let inactive = ClusterReference { bsp: 0, cluster: 2 };
        assert!(world.active_clusters.admits(None), "an opened effect has no cluster");
        world.set_active_clusters(&[active]);
        assert!(world.active_clusters.admits(Some(active)));
        assert!(!world.active_clusters.admits(Some(inactive)));
        assert!(!world.active_clusters.admits(None));
        world.set_active_clusters(&[]);
        assert!(!world.active_clusters.admits(Some(active)), "the previous frame's activation does not persist");
    }
}
