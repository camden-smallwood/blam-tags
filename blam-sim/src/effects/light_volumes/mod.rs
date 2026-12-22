//! Halo 3's light volumes: a row of camera-facing profiles along a direction.
//! The game works these out on the card every frame, but nothing in one
//! depends on the last, so they are worked out here a frame at a time.
//! Halo 4 draws them through their material from each profile's packed
//! state (`h4_light_volume_pass`), which is worked out here the same way.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, clamped_unit, cross, length};

use crate::effects::effect_world::{CarriedNow, PartKey, RunningPart, WorldStep};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effects::started::{EffectHost, PartAt};
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedThings, Scales};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_view::{View, view_frame_of};
use crate::structures::structure_bsp_constants::ClusterReference;

use self::light_volume_definitions::ProfileCache;
use self::light_volume_definitions_reach::lod_amount;

pub mod light_volume_properties;
pub use light_volume_properties::*;
pub mod light_volume_definitions;
pub mod light_volume_definitions_reach;
pub mod light_volumes_halo4;
pub use light_volume_definitions::*;
pub use light_volumes_halo4::{H4ProfileState, VolumeFrame};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeQuad {
    pub corners: [([f32; 3], [f32; 2]); 4],
    pub color: [f32; 4],
    pub image: u16,
}

/// Sampled at the world step so several views can use the same marker and scales.
#[derive(Clone, Copy)]
pub(super) struct VolumeLocation {
    object: Option<ObjectIndex>,
    frame: [f32; 12],
    functions: [(FunctionName, f32); 2],
    change_color: Option<[f32; 3]>,
    scales: [FunctionValue; 2],
    time: f64,
    age: f32,
    made_by_effect: bool,
    pub(super) cluster: Option<ClusterReference>,
}

impl VolumeLocation {
    fn new(now: CarriedNow<'_>, names: Scales, cluster: Option<ClusterReference>) -> Self {
        let CarriedNow { object, frame, functions, change_color, scales, time, age, made_by_effect } = now;
        let functions = [names.primary, names.secondary].map(|name| (name, functions.get(name).or_zero()));
        Self { object, frame, functions, change_color, scales, time, age, made_by_effect, cluster }
    }

    pub(super) fn attached<D>(carried: &Carried<D>, cx: &WorldStep<'_>) -> Option<Self> {
        let row = cx.states.row(carried.at.object);
        row.shown.then(|| Self::new(cx.states.now(carried), carried.scales, row.cluster))
    }

    pub(super) fn event(part: &PartAt<'_>, cx: &WorldStep<'_>) -> Self {
        let mut now = cx.started.now(part, cx.states);
        now.frame = part.left.unwrap_or(now.frame);
        let cluster = match &part.run.host {
            EffectHost::Object(at) => {
                now.object = Some(at.object);
                cx.states.row(at.object).cluster
            }
            EffectHost::World { cluster, .. } => *cluster,
            EffectHost::Flight { .. } => None,
        }.or_else(|| cx.around.cluster([now.frame[9], now.frame[10], now.frame[11]]));
        Self::new(now, part.run.scales, cluster)
    }

    pub(super) fn now(&self) -> CarriedNow<'_> {
        let &Self { object, frame, ref functions, change_color, scales, time, age, made_by_effect, cluster: _ } = self;
        CarriedNow { object, frame, functions: FunctionsAt::fixed(functions), change_color, scales, time, age, made_by_effect }
    }

    pub(super) fn set_time(&mut self, time: f64) {
        self.time = time;
    }

    pub(super) fn part<'a, D>(&'a self, key: PartKey, definition: &'a Arc<D>, radius: f32) -> RunningPart<'a, D> {
        RunningPart { key, definition, now: self.now(), cluster: self.cluster, bounds: BoundingSphere { center: origin(&self.frame), radius } }
    }
}

pub(super) fn origin(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

pub(super) fn attachment_key(object: ObjectIndex, slot: u32) -> PartKey {
    PartKey { run: 0x8000_0000 | object.0, slot }
}

struct VolumeRun {
    definition: Arc<LightVolumeDefinition>,
    location: VolumeLocation,
    seeds: [f32; SEEDS],
    progress: Option<f32>,
    radius: f32,
    touched: bool,
}

#[derive(Default)]
pub struct VolumeWorld {
    attached: Vec<Carried<LightVolumeDefinition>>,
    runs: BTreeMap<PartKey, VolumeRun>,
}

impl VolumeWorld {
    pub(crate) fn new(carried: &CarriedThings) -> Self {
        Self { attached: carried.volumes.clone(), ..Self::default() }
    }

    pub(crate) fn replace_objects(&mut self, family: &[ObjectIndex], carried: &CarriedThings) {
        self.attached.retain(|item| !family.contains(&item.at.object));
        self.attached.extend(carried.volumes.iter().filter(|item| family.contains(&item.at.object)).cloned());
        self.runs.retain(|_, run| run.location.object.is_none_or(|object| !family.contains(&object)));
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        for run in self.runs.values_mut() {
            run.touched = false;
        }
        let mut slots = BTreeMap::<ObjectIndex, u32>::new();
        for item in &self.attached {
            for definition in LightVolumeDefinition::elements(&item.definition) {
                let slot = slots.entry(item.at.object).or_default();
                let key = attachment_key(item.at.object, *slot);
                *slot += 1;
                if let Some(location) = VolumeLocation::attached(item, cx) {
                    Self::update(&mut self.runs, key, definition, location, None);
                }
            }
        }
        for part in cx.started.parts() {
            let EffectPartKind::Volume(definition) = &part.part.kind else { continue };
            let Some(progress) = part.age(cx.moment.time) else { continue };
            let mut location = VolumeLocation::event(&part, cx);
            let progress = if let LightVolumeDefinition::Halo2(_) = &**definition {
                if location.scales[0].or_zero() <= 0.0 { continue; }
                // Halo 2's 0x515280 uses the A and B scales only where the
                // part flags ask, and leaves short events at full tint.
                for (scale, selected) in location.scales.iter_mut().zip(part.part.type_specific) {
                    if !selected { *scale = FunctionValue::ON; }
                }
                let fades = part.run.times.duration(part.event).is_some_and(|seconds| seconds > 0.033_433_337);
                if fades { progress } else { 0.0 }
            } else {
                progress
            };
            for (slot, definition) in (0..).zip(LightVolumeDefinition::elements(definition)) {
                let key = PartKey { slot: part.key.slot | (slot << 28), ..part.key };
                Self::update(&mut self.runs, key, definition, location, Some(progress));
            }
        }
        self.runs.retain(|_, run| run.touched);
    }

    fn update(runs: &mut BTreeMap<PartKey, VolumeRun>, key: PartKey, definition: &Arc<LightVolumeDefinition>, location: VolumeLocation, progress: Option<f32>) {
        let run = runs.entry(key).or_insert_with(|| VolumeRun {
            definition: Arc::clone(definition), location,
            seeds: volume_seeds(Random::seeded(&[key.run, key.slot])),
            progress, radius: 0.0, touched: true,
        });
        // ODST 0x140775F40 stores the evaluated length at +24; the
        // submission at 0x140776A50 uses that field as the sphere radius.
        run.radius = match &**definition {
            LightVolumeDefinition::Later(volume) if volume.game == GameId::Halo3Odst =>
                volume.length.scalar(&volume_state(&location.now(), progress, run.seeds)).max(0.0),
            LightVolumeDefinition::Halo2(_) | LightVolumeDefinition::Later(_) => 0.0,
        };
        (run.location, run.progress, run.touched) = (location, progress, true);
    }

    pub fn moves(&self) -> bool {
        self.runs.values().any(|run| run.progress.is_some() || match &*run.definition {
            LightVolumeDefinition::Halo2(_) => false,
            LightVolumeDefinition::Later(volume) => volume.animates(),
        })
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, LightVolumeDefinition>> {
        self.runs.iter().map(|(&key, run)| run.location.part(key, &run.definition, run.radius))
    }

    pub fn quads(&self, key: PartKey, view: &View, stops: f32, out: &mut Vec<VolumeQuad>) {
        let Some(run) = self.runs.get(&key) else { return };
        let now = run.location.now();
        match &*run.definition {
            LightVolumeDefinition::Halo2(volume) => volume.quads(&now, run.progress, &view_frame_of(view), out),
            LightVolumeDefinition::Later(volume) => volume.quads(&now, run.progress, run.seeds, view, stops, out),
        }
    }

    pub fn frame(&self, key: PartKey, view: &View) -> Option<VolumeFrame> {
        let run = self.runs.get(&key)?;
        let LightVolumeDefinition::Later(volume) = &*run.definition else { return None };
        volume.frame(&run.location.now(), run.progress, run.seeds, view)
    }
}

fn volume_state(now: &CarriedNow<'_>, progress: Option<f32>, seeds: [f32; SEEDS]) -> Gen3VolumeState {
    let [effect_a, effect_b] = now.scales.map(FunctionValue::or_zero);
    Gen3VolumeState {
        game_time: game_time_input(TimeWrap::Fraction, now.time),
        age: progress.unwrap_or(0.0),
        seeds,
        effect_a,
        effect_b,
        ..Gen3VolumeState::default()
    }
}

/// What a volume's frame lays out before its profiles.
pub struct VolumeLayout {
    pub state: Gen3VolumeState,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub count: i32,
    /// `length × density`, whole or not.
    pub profiles: f32,
    /// `1 / density`.
    pub distance: f32,
    pub offset: f32,
    pub side_length: f32,
}

/// `c_light_volume_gpu::render`'s count, and the two sizes the shaders get.
pub fn profile_layout(length: f32, density: f32) -> (i32, f32, f32) {
    if length <= 0.0 || density <= 0.0 {
        return (0, 0.0, 0.0);
    }
    let count = length * density;
    ((count as i32).min(MOST_PROFILES), count, 1.0 / density)
}

/// `light_volume_update`'s place along the row. A row of one sits at its start.
pub fn percentile(index: i32, profiles: f32) -> f32 {
    if profiles > 1.0 {
        index as f32 / (profiles - 1.0)
    } else {
        0.0
    }
}

/// What `light_volume.fx` divides alpha by to hold a volume's brightness at
/// any angle. Head on the spacing vanishes, and every profile stacks.
pub fn overdraw(profiles: f32, profile_length: f32, spacing: f32) -> f32 {
    if spacing > 0.0 {
        profiles.min(profile_length / spacing)
    } else {
        profiles
    }
    .max(1e-6)
}

impl Gen3VolumeDefinition {
    /// What `c_light_volume_gpu::render` works out once a frame, or none
    /// while it draws nothing.
    fn layout(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        seeds: [f32; SEEDS],
        view: &View,
    ) -> Option<VolumeLayout> {
        let mut state = volume_state(now, progress, seeds);
        if state.effect_a <= 0.0 { return None; }
        let origin = origin(&now.frame);
        let direction = [now.frame[0], now.frame[1], now.frame[2]];
        if self.own_terms {
            // `c_light_volume_gpu::render` (Reach: the 360's 0x826B80B8, MCC
            // sub_140887B70; Halo 4: MCC 0x1408ECFD0): by the eye's whole
            // distance from the location, nothing at no amount, and the
            // amount is state 6.
            let from_eye = std::array::from_fn(|axis| origin[axis] - view.position[axis]);
            let amount = lod_amount(self.lod.as_ref(), length(from_eye));
            if amount <= 0.0 {
                return None;
            }
            state.lod = amount;
        }
        let length = self.length.scalar(&state);
        let density = self.density.scalar(&state);
        let (count, profiles, distance) = profile_layout(length, density);
        Some(VolumeLayout {
            state,
            origin,
            direction: clamped_unit(direction),
            count,
            profiles,
            distance,
            offset: self.offset.scalar(&state),
            side_length: self.profile_length.scalar(&state),
        })
    }

    /// Each profile's quad this frame, nearest the marker first, at the area
    /// screen effects' exposure `stops`.
    fn quads(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        seeds: [f32; SEEDS],
        view: &View,
        stops: f32,
        quads: &mut Vec<VolumeQuad>,
    ) {
        let Some(VolumeLayout {
            mut state,
            origin,
            direction,
            count,
            profiles,
            distance,
            offset,
            side_length,
        }) = self.layout(now, progress, seeds, view)
        else {
            return;
        };
        // A baked volume draws `max profile count` rows, spaced and overdrawn
        // by the live settings; that it draws none where they make none was
        // not traced.
        let baked = self.precompiled.as_deref().filter(|_| count > 0);
        let count = baked.map_or(count, |rows| rows.len() as i32);
        let exposure = self.exposure(stops);
        let mut cache = ProfileCache::default();
        for index in 0..count {
            state.percentile = percentile(index, profiles);
            let along = offset + distance * index as f32;
            let place: [f32; 3] =
                std::array::from_fn(|axis| origin[axis] + direction[axis] * along);
            let row = baked.map(|rows| rows[index as usize]);
            let (color, thickness) = match row {
                Some(([r, g, b], thickness)) => ([r, g, b, 1.0], thickness),
                None => {
                    let profile = self.profile(index, &state, &mut cache);
                    let [r, g, b] = profile.color.map(|channel| channel.clamp(0.0, 1.0) * profile.intensity);
                    ([r, g, b, profile.alpha.clamp(0.0, 1.0) * profile.intensity], profile.thickness)
                }
            };
            let to_profile = clamped_unit(std::array::from_fn(|axis| place[axis] - view.position[axis]));
            let sine = length(cross(direction, to_profile)).min(1.0);
            let drawn_length = thickness + (side_length - thickness) * sine;
            let up = clamped_unit(cross(to_profile, direction));
            let across = cross(to_profile, up);
            let corner = |u: f32, v: f32| {
                let (x, y) = ((u - 0.5) * drawn_length, (v - 0.5) * thickness);
                let [a, b, c] =
                    std::array::from_fn(|axis| place[axis] + across[axis] * x + up[axis] * y);
                ([a, b, c], [u, v])
            };
            let ratio = self.brightness_ratio + (1.0 - self.brightness_ratio) * sine;
            let overdrawn = overdraw(profiles, drawn_length, distance * sine);
            let [red, green, blue, alpha] = color;
            quads.push(VolumeQuad {
                corners: [
                    corner(0.0, 0.0),
                    corner(1.0, 0.0),
                    corner(0.0, 1.0),
                    corner(1.0, 1.0),
                ],
                color: [red * exposure, green * exposure, blue * exposure, alpha * ratio / overdrawn],
                image: 0,
            });
        }
    }
}

