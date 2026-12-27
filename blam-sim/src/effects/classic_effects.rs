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
use crate::effects::effect_world::{DecalRequest, PartKey, PartLocation, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::started::{EffectHost, StartedEffects};
use crate::effects::effects_halo1::read::CeParticleDefinition;
use crate::effects::effects_halo1::sim::EffectParticles;
use crate::effects::particle_systems_halo1::CeParticleSystemDefinition;
use crate::effects::particle_systems_halo1::read::CeParticleState;
use crate::effects::particle_systems_halo1::sim::ParticleSystems;
use crate::effects::sort_bias::SortBias;
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_time_halo1::{PRE_ROLL, STEP};
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_attachments::Carried;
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

/// The shader a sprite is built for, and what its group writes into it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteShader {
    /// Tells the shaders of one frame apart: the `particle` or the particle
    /// state that holds the shader's fields.
    address: usize,
    /// How far a `zsprite` map may move the sprite toward the eye, in world
    /// units, before the shader's own `zsprite radius scale`.
    pub radius: f32,
    /// An effect particle's: it is built with every other one of its tag.
    by_tag: bool,
}

impl SpriteShader {
    /// Whether it is an effect particle's, which dies when no view has drawn
    /// it for some frames. Particle systems' don't.
    #[cfg(any(test, feature = "test-support"))]
    pub fn dies_unseen(&self) -> bool {
        self.by_tag
    }

    /// Of an effect particle with `radius`.
    pub(crate) fn of_particle(definition: &CeParticleDefinition, radius: f32) -> Self {
        Self { address: std::ptr::from_ref(definition).addr(), radius, by_tag: true }
    }

    /// Of a particle system's draw with the fields of `state`.
    pub(crate) fn of_state(state: &CeParticleState, radius: f32) -> Self {
        Self { address: std::ptr::from_ref(state).addr(), radius, by_tag: false }
    }
}

/// Builds the groups of `sprites`, which are all of [`ClassicEffectWorld::quads`]
/// that a view shows, as the game does (Halo CE Sapien):
///
/// - The groups are those of [`CeSprite::same_group`].
/// - A group sorts from the mean of its sprites' own places: `build_sprite`
///   adds each place and counts it (0x672CBF to 0x672D01), and
///   `build_sprites_end` divides (0x672330) and submits every image of the
///   group with that one point (0x672517). A sprite that `big` leaves out
///   keeps its place in the sum but not in the count (0x672D55).
/// - A group has no zsprite radius of its own. It writes one into its shader
///   (+98h) as it is submitted: the mean of its particles' radii (0x6743A9 to
///   0x674528), or the current state's for a particle system, also where it
///   draws with the next state's shader (0x5C7F63, 0x5C8109). All groups draw
///   after the last is submitted (0x5063CA, the shader read at 0x754CE3), so
///   the last group of a shader decides for all of them.
pub fn settle_groups(view: &View, sprites: &mut Vec<CeSprite>, big: &mut BigSprites) {
    let mut radii: Vec<(usize, f32)> = Vec::new();
    let mut rest = std::mem::take(sprites).into_iter().peekable();
    while let Some(first) = rest.next() {
        let start = sprites.len();
        let shader = first.shader;
        let (mut places, mut radius, mut built) = ([0.0f32; 3], 0.0, 0.0);
        let mut next = Some(first);
        while let Some(sprite) = next {
            next = rest.next_if(|other| sprite.same_group(other));
            for axis in 0..3 {
                places[axis] += sprite.center[axis];
            }
            radius += sprite.shader.map_or(0.0, |shader| shader.radius);
            built += 1.0;
            if big.draws(view, &sprite) {
                sprites.push(sprite);
            }
        }
        if let Some(shader) = shader {
            let radius = radius / built;
            match radii.iter_mut().find(|(address, _)| *address == shader.address) {
                Some((_, written)) => *written = radius,
                None => radii.push((shader.address, radius)),
            }
        }
        let group = &mut sprites[start..];
        let center = places.map(|axis| axis / group.len().max(1) as f32);
        // One submit an image.
        group.sort_by_key(|sprite| sprite.image);
        for sprite in group {
            sprite.center = center;
        }
    }
    for shader in sprites.iter_mut().filter_map(|sprite| sprite.shader.as_mut()) {
        if let Some((_, written)) = radii.iter().find(|(address, _)| *address == shader.address) {
            shader.radius = *written;
        }
    }
}

/// One sprite, laid out for a view.
#[derive(Debug, Clone, PartialEq)]
pub struct CeSprite {
    /// Place, u and v: left bottom, right bottom, left top, right top.
    pub corners: [[f32; 5]; 4],
    /// Red, green, blue, alpha.
    pub color: [f32; 4],
    /// Of the two right corners, where that is another.
    pub right_color: Option<[f32; 4]>,
    pub normal: [f32; 3],
    /// What it is sorted from: a widget's point, else its own place until
    /// [`settle_groups`] gives it its group's.
    pub center: [f32; 3],
    /// Image of the look's bitmap.
    pub image: u16,
    pub look: Arc<CeSpriteLook>,
    /// The part, the draw of a particle system or the widget it is of.
    pub key: PartKey,
    pub cluster: Option<ClusterReference>,
    /// The object it goes with: its effect's, its system's or its widget's.
    pub object: Option<ObjectIndex>,
    /// On what only its holder sees from the eyes.
    pub first_person: bool,
    /// None for a widget's.
    pub shader: Option<SpriteShader>,
}

impl CeSprite {
    /// Whether the game builds both in one group: effect particles of one
    /// `particle` tag in one cluster, whatever effect let them go
    /// (`render_particles`: sorted at 0x673CB2 by tag and cluster, cut where
    /// either changes, 0x673CD4 to 0x673CEE); of a particle system, one draw
    /// of one particle (`particle_system_render` 0x5C7750); of widgets, one
    /// widget.
    pub fn same_group(&self, other: &Self) -> bool {
        match (self.shader, other.shader) {
            (Some(own), Some(others)) if own.by_tag && others.by_tag => own.address == others.address && self.cluster == other.cluster,
            _ => self.key == other.key,
        }
    }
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

    /// The diameter by which `render_particles` (0x673AF0) and what follows it
    /// leave a particle out: over the distance along the view whichever way it
    /// lies, 0.1 at least. So one behind the eye is measured like one in front.
    pub fn particle_diameter(&self, center: [f32; 3], radius: f32) -> f32 {
        let clip = |[x, y, z]: [f32; 3]| mat_vec(&self.to_clip, [x, y, z, 1.0]);
        let middle = clip(center);
        let side = clip(std::array::from_fn(|axis| center[axis] + self.frame.right[axis] * radius));
        (side[0] - middle[0]).abs() * self.half_width * 2.0 / middle[3].abs().max(0.1)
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
    /// What the views draw, by which a particle no eye saw is counted.
    drawn_clusters: ActiveClusters,
    /// The ticks of the effects.
    ticks: SimClock,
    /// The rendered frames.
    frames: SimClock,
}

/// The level's activation mask, shared by all views.
#[derive(Debug, Clone, Default)]
pub(crate) enum ActiveClusters {
    /// A preview has no mask, and nothing is outside its map.
    #[default]
    Unmasked,
    /// Every cluster of a level, for a view that shows them all.
    Every,
    Listed(HashSet<ClusterReference>),
}

impl ActiveClusters {
    pub(crate) fn set(&mut self, clusters: &[ClusterReference]) {
        if let Self::Listed(held) = self {
            held.clear();
            held.extend(clusters.iter().copied());
        } else {
            *self = Self::Listed(clusters.iter().copied().collect());
        }
    }

    /// `None`: every cluster of the level.
    pub(crate) fn set_level(&mut self, clusters: Option<&[ClusterReference]>) {
        match clusters {
            Some(clusters) => self.set(clusters),
            None => *self = Self::Every,
        }
    }

    /// No mask: every cluster is active.
    pub(crate) fn clear(&mut self) {
        *self = Self::Unmasked;
    }

    pub(crate) fn admits_all(&self) -> bool {
        matches!(self, Self::Unmasked)
    }

    pub(crate) fn admits(&self, cluster: Option<ClusterReference>) -> bool {
        match self {
            Self::Unmasked => true,
            Self::Every => cluster.is_some(),
            Self::Listed(active) => cluster.is_some_and(|cluster| active.contains(&cluster)),
        }
    }

    /// Whether an effect that stands at `location` is awake; one whose place
    /// nobody can look up is.
    pub(crate) fn admits_location(&self, location: PartLocation) -> bool {
        match location {
            PartLocation::Unknown => true,
            PartLocation::Outside => self.admits(None),
            PartLocation::Cluster(cluster) => self.admits(Some(cluster)),
        }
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

    /// What `family` hangs on itself is now `systems` and `widgets`: it draws
    /// other permutations. What its effects let go of lives on.
    pub(crate) fn rehang(
        &mut self,
        family: &[ObjectIndex],
        systems: Vec<Carried<CeParticleSystemDefinition>>,
        widgets: Vec<Carried<WidgetDefinition>>,
    ) {
        self.systems.replace(family, systems);
        self.widgets.replace(family, widgets);
    }

    /// Set the union of the views' active clusters for this level; `None`
    /// where a view shows every cluster. An empty set means no cluster is
    /// active; an opened preview leaves the mask unset.
    pub fn set_active_clusters(&mut self, clusters: Option<&[ClusterReference]>) {
        self.active_clusters.set_level(clusters);
    }

    /// Set the union of the clusters the views draw (0x673AF0); `None` where
    /// one draws them all.
    pub fn set_drawn_clusters(&mut self, clusters: Option<&[ClusterReference]>) {
        self.drawn_clusters.set_level(clusters);
    }

    /// Whether `cluster` is active, and whether it is drawn.
    #[cfg(any(test, feature = "test-support"))]
    pub fn masks(&self, cluster: ClusterReference) -> [bool; 2] {
        [&self.active_clusters, &self.drawn_clusters].map(|clusters| clusters.admits(Some(cluster)))
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let time = cx.moment.time;
        if !time.is_finite() {
            return;
        }
        match cx.states.objects().game {
            GameId::HaloCe => {}
            GameId::HaloCeSpeartest => {
                self.widgets.step(cx);
                return;
            }
            _ => return,
        }
        let Self { effects, systems, widgets, streams, decals, active_clusters, drawn_clusters, ticks, frames } = self;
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
        effects.show(cx, share as f32, drawn_clusters);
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
                let run = started.play_particle(&made.definition.tag, host, made.impact, made.at);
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
    /// holds, in the order the game builds them: those of one group
    /// ([`CeSprite::same_group`]) stand together. [`settle_groups`] makes the
    /// groups of those a view shows.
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

    /// Whether `sprite` of [`Self::widget_quads`] is a glow's, which
    /// [`BigSprites`] counts; light volumes and lightning are not built as
    /// sprites (`build_sprite`'s callers).
    pub fn is_glow(&self, sprite: &CeSprite) -> bool {
        self.widgets.is_glow(sprite.key)
    }
}

/// The big sprites one view has been given: `build_sprite` (Halo CE Sapien
/// 0x672620) counts each sprite that covers more than half of the view
/// (0x672D1D) and leaves out every one after the eleventh (0x672D3F to
/// 0x672D55). Its place stays in what its draw sorts by (0x672CC0). A render
/// window starts from none (0x505895, 0x5058AB).
#[derive(Debug, Default)]
pub struct BigSprites(u32);

impl BigSprites {
    /// How many big sprites a view draws.
    const MOST: u32 = 11;
    /// The share of the view a big sprite covers more than (0x9DF874).
    const BIG: f32 = 0.5;

    /// Counts `sprite`; whether it is drawn. To be asked in the order the game
    /// builds them: the objects' glows (0x505A95), the particles (0x5062DD),
    /// then the particle systems (0x506389).
    pub fn draws(&mut self, view: &View, sprite: &CeSprite) -> bool {
        if screen_share(view, &sprite.corners) <= Self::BIG {
            return true;
        }
        self.0 += 1;
        self.0 <= Self::MOST
    }
}

/// The share of `view` that the box around `corners`, along the camera's own
/// axes, covers (0x5419C0): none behind the eye, all of it where the box
/// reaches past the eye.
fn screen_share(view: &View, corners: &[[f32; 5]; 4]) -> f32 {
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &[x, y, z, ..] in corners {
        let at = mat_vec(&view.view, [x, y, z, 1.0]);
        for axis in 0..3 {
            low[axis] = low[axis].min(at[axis]);
            high[axis] = high[axis].max(at[axis]);
        }
    }
    // The camera looks along -z.
    if low[2] >= 0.0 {
        return 0.0;
    }
    if high[2] >= 0.0 {
        return 1.0;
    }
    let side = |axis: usize| {
        let on_screen = |at: f32, z: f32| -(at * view.projection[axis][axis] + z * view.projection[2][axis]) / z;
        let least = on_screen(low[axis], low[2]).min(on_screen(low[axis], high[2])).max(-1.0);
        let most = on_screen(high[axis], low[2]).max(on_screen(high[axis], high[2])).min(1.0);
        most - least
    };
    (side(0) * side(1) * 0.25).max(0.0)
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
        // A particle behind the eye is as big as one in front.
        let screen = Screen::of(&view);
        for place in [2.0, -2.0] {
            let size = screen.particle_diameter([place, 0.0, 0.0], 0.5);
            assert!((size - 50.0).abs() < 0.01, "{size}");
        }
        assert!((screen.particle_diameter([0.0; 3], 0.5) - 1000.0).abs() < 0.1, "no nearer than 0.1");
    }

    /// Halo CE Sapien 0x672D1D to 0x672D55: a view draws eleven sprites that
    /// cover more than half of it and no further one. Control: smaller ones
    /// are neither counted nor left out.
    #[test]
    fn a_view_draws_eleven_big_sprites() {
        let look = CeSpriteLook {
            bitmap: TagReference { group: None, path: "a look of the big sprite test".to_owned() },
            blend: FramebufferBlend::Add,
            nonlinear_tint: false,
            clamp: false,
            point_sampled: false,
            fades: FadeMode::None,
            sort: SortBias::default(),
            secondary: None,
        }
        .shared();
        let sprite = |half: f32| CeSprite {
            corners: [[2.0, half, -half, 0.0, 1.0], [2.0, -half, -half, 1.0, 1.0], [2.0, half, half, 0.0, 0.0], [2.0, -half, half, 1.0, 0.0]],
            color: [1.0; 4],
            right_color: None,
            normal: [-1.0, 0.0, 0.0],
            center: [2.0, 0.0, 0.0],
            image: 0,
            look: Arc::clone(&look),
            key: PartKey { run: 7, slot: 0 },
            cluster: None,
            object: None,
            first_person: false,
            shader: None,
        };
        let view = view();
        let (small, big) = (sprite(1.0), sprite(1.6));
        assert!((screen_share(&view, &small.corners) - 0.25).abs() < 1e-4, "half the width and half the height");
        assert!((screen_share(&view, &big.corners) - 0.64).abs() < 1e-4);
        assert_eq!(screen_share(&view, &big.corners.map(|[x, y, z, u, v]| [-x, y, z, u, v])), 0.0, "behind the eye");
        let mut seen = BigSprites::default();
        assert!((0..20).all(|_| seen.draws(&view, &small)), "small ones are not counted");
        assert_eq!((0..20).filter(|_| seen.draws(&view, &big)).count(), 11);
        assert!(seen.draws(&view, &small), "a small one still shows");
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
        world.set_active_clusters(Some(&[active]));
        assert!(world.active_clusters.admits(Some(active)));
        assert!(!world.active_clusters.admits(Some(inactive)));
        assert!(!world.active_clusters.admits(None));
        world.set_active_clusters(Some(&[]));
        assert!(!world.active_clusters.admits(Some(active)), "the previous frame's activation does not persist");
        // With all clusters shown nothing in the level is hidden, and outside
        // the map is still outside.
        world.set_active_clusters(None);
        assert!(world.active_clusters.admits(Some(active)) && world.active_clusters.admits(Some(inactive)));
        assert!(!world.active_clusters.admits(None));
    }

    /// A sprite two wide and two high, standing on z 0 at `x`.
    fn sprite_at(x: f32) -> CeSprite {
        let look = CeSpriteLook {
            bitmap: TagReference { group: None, path: "a look of the sprite tests".to_owned() },
            blend: FramebufferBlend::AlphaBlend,
            nonlinear_tint: false,
            clamp: false,
            point_sampled: false,
            fades: FadeMode::None,
            sort: SortBias::default(),
            secondary: None,
        };
        CeSprite {
            corners: [[x, -1.0, 0.0, 0.0, 0.0], [x, 1.0, 0.0, 1.0, 0.0], [x, -1.0, 2.0, 0.0, 1.0], [x, 1.0, 2.0, 1.0, 1.0]],
            color: [1.0; 4],
            right_color: None,
            normal: [-1.0, 0.0, 0.0],
            center: [0.0; 3],
            image: 0,
            look: look.shared(),
            key: PartKey { run: 7, slot: 0 },
            cluster: None,
            object: None,
            first_person: false,
            shader: None,
        }
    }

    /// A group sorts from the mean of its sprites' places, not of their
    /// corners. One that is too big to be drawn is out of the count alone.
    #[test]
    fn a_group_sorts_from_the_mean_of_its_places() {
        let at = |x: f32, slot| CeSprite { center: [x, 0.0, 0.0], key: PartKey { run: 7, slot }, ..sprite_at(x) };
        let settled = |mut sprites: Vec<CeSprite>, mut big: BigSprites| {
            settle_groups(&view(), &mut sprites, &mut big);
            sprites.iter().map(|sprite| sprite.center[0]).collect::<Vec<_>>()
        };
        assert_eq!(settled(vec![at(4.0, 0), at(8.0, 0), at(9.0, 1)], BigSprites::default()), [6.0, 6.0, 9.0]);
        // Four units wide and high a unit away takes the whole view.
        let corners = [[1.0, -2.0, -2.0, 0.0, 0.0], [1.0, 2.0, -2.0, 1.0, 0.0], [1.0, -2.0, 2.0, 0.0, 1.0], [1.0, 2.0, 2.0, 1.0, 1.0]];
        let large = CeSprite { corners, ..at(1.0, 0) };
        assert_eq!(settled(vec![large, at(8.0, 0)], BigSprites(BigSprites::MOST)), [9.0]);
        assert!(settled(Vec::new(), BigSprites::default()).is_empty());
    }

    /// Every sprite of a shader draws with the radius that the shader's last
    /// group wrote: of effect particles their mean in the last cluster, of a
    /// particle state the last draw's.
    #[test]
    fn a_shaders_last_group_gives_all_its_zsprites_their_radius() {
        let built = |address, radius, by_tag, cluster, slot| CeSprite {
            cluster: Some(ClusterReference { bsp: 0, cluster }),
            key: PartKey { run: 7, slot },
            shader: Some(SpriteShader { address, radius, by_tag }),
            ..sprite_at(8.0)
        };
        let mut seen = vec![
            built(1, 10.0, true, 1, 0),
            built(1, 2.0, true, 3, 1),
            built(1, 4.0, true, 3, 2),
            built(2, 7.0, false, 9, 3),
            built(2, 5.0, false, 4, 4),
        ];
        settle_groups(&view(), &mut seen, &mut BigSprites::default());
        let radii: Vec<_> = seen.iter().filter_map(|sprite| Some(sprite.shader?.radius)).collect();
        assert_eq!(radii, [3.0, 3.0, 3.0, 5.0, 5.0]);
    }
}
