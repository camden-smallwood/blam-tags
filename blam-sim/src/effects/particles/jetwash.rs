//! The `jetwash` emission shape of Reach, Halo 4 and Halo 2 Anniversary: what
//! an engine's or a muzzle's blast throws up from the surface it blows on. Each
//! particle is made where a ray from around the emitter meets that surface.
//!
//! The three Sapiens do the same but for what a ray meets
//! ([`Surroundings::jetwash_hit`]):
//!
//! | | Reach | Halo 4 | Halo 2 Anniversary |
//! |---|---|---|---|
//! | surface ahead | 0x140A6C040 | 0x140B4CC10 | 0x140B55AE0 |
//! | a particle's ray | 0x140A6C300 | 0x140B4CF00 | 0x140B55DD0 |
//! | place and heading | 0x140A6C000 | 0x140B4CBD0 | 0x140B55AA0 |
//! | simulation inputs | 0x140A6C2E0 | 0x140B4CEE0 | 0x140B55DB0 |
//!
//! The later two blow nothing in split screen (0x1406480F0, 0x140645FE0),
//! which the preview is not.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::real_math::{dot, length, minus, plus_scaled, scaled};

use crate::effects::particles::sim::Frame;
use crate::effects::surroundings::Surroundings;
use crate::math::random_math::Random;
use crate::objects::object_placement::{LevelObjects, ObjectIndex};

/// An element of an object's `jetwash` block. No function of the shape reads its
/// `maximum traces` in any of the games.
#[derive(Debug, Clone, PartialEq)]
pub struct JetwashDefinition {
    /// The marker of the effect location that blows it.
    pub marker: String,
    /// How far around the emitter's forward a ray starts at most.
    pub radius: f32,
    /// How far the blast reaches.
    pub reach: f32,
    /// How far a ray is turned around the emitter's forward, in radians.
    pub yaw: [f32; 2],
    /// How far a ray leans outward, in radians.
    pub pitch: [f32; 2],
    /// How far before the surface a particle is made.
    pub offset: f32,
}

impl JetwashDefinition {
    pub(crate) fn read_all(object: &TagStruct<'_>) -> Vec<Arc<Self>> {
        let read = |row: &TagStruct<'_>| {
            Arc::new(Self {
                marker: row.string_id("marker name").to_owned(),
                radius: row.real("radius"),
                reach: row.real("maximum emission length"),
                yaw: row.bounds("trace yaw angle"),
                pitch: row.bounds("trace pitch angle"),
                offset: row.real("particle offset"),
            })
        };
        object.elements("jetwash").iter().map(read).collect()
    }
}

/// What a location's emitters blow with, and the object that carries it.
#[derive(Debug, Clone)]
pub(super) struct Jetwash {
    pub object: ObjectIndex,
    pub definition: Arc<JetwashDefinition>,
}

/// How a jetwash starts a particle, in its emitter's space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct JetwashBirth {
    pub place: [f32; 3],
    /// Along the surface, of no unit length.
    pub heading: [f32; 3],
    /// `particle simulation a` and `b`: how much of the reach the blast took
    /// to the surface, and the ray's first random number.
    pub simulation: [f32; 2],
}

impl Jetwash {
    /// The first row of `object`'s definition with the effect location's own
    /// `marker`.
    pub fn find(objects: &LevelObjects, object: ObjectIndex, marker: &str) -> Option<Self> {
        let definition = objects.definition_of(object)?.jetwash.iter().find(|row| row.marker == marker)?;
        Some(Self { object, definition: Arc::clone(definition) })
    }

    /// Whether an emitter at `frame` has a surface ahead within its reach.
    /// Without one its pulse adds nothing to what it owes
    /// (`c_particle_emitter::pulse`: Reach 0x140967510, Halo 4 0x140A5E890,
    /// Halo 2 Anniversary 0x140A5D170).
    pub fn blows(&self, around: &dyn Surroundings, (origin, [forward, ..]): Frame) -> bool {
        around.jetwash_hit(origin, scaled(forward, self.definition.reach), self.object).is_some()
    }

    /// A ray that meets nothing makes no particle, but has drawn
    /// its two numbers from the system's stream, `random`.
    pub fn birth(&self, around: &dyn Surroundings, (origin, axes): Frame, random: &mut Random) -> Option<JetwashBirth> {
        let JetwashDefinition { radius, reach, yaw, pitch, offset, .. } = *self.definition;
        if reach <= 0.0 {
            return None;
        }
        // One number says both how far out the ray starts and how far it leans.
        let (first, second) = (random.next(), random.next());
        let between = |[least, most]: [f32; 2], share: f32| least + (most - least) * share;
        let [forward, left, up] = axes;
        let (sin, cos) = between(yaw, second).sin_cos();
        let outward = plus_scaled(scaled(up, cos), left, -sin);
        let (sin, cos) = between(pitch, first).sin_cos();
        let along = plus_scaled(scaled(forward, cos), outward, sin);
        let across = plus_scaled(scaled(outward, cos), forward, -sin);

        let hit = around.jetwash_hit(plus_scaled(origin, outward, radius * first), scaled(along, reach), self.object)?;
        let way = minus(hit.point, origin);
        let kept = if offset > 0.0 { 1.0 - offset / reach } else { 1.0 };
        let local = |vector: [f32; 3]| axes.map(|axis| dot(axis, vector));
        Some(JetwashBirth {
            place: local(scaled(way, kept)),
            heading: local(plus_scaled(across, hit.normal, -dot(across, hit.normal))),
            simulation: [length(way) / reach, first],
        })
    }
}

#[cfg(test)]
impl Jetwash {
    /// A blast that reaches 4 units, starts up to 0.5 out and leans 0.2 to 0.4
    /// radians, all the way round.
    pub fn for_test() -> Self {
        let definition = JetwashDefinition {
            marker: "fx_jetwash".to_owned(),
            radius: 0.5,
            reach: 4.0,
            yaw: [0.0, std::f32::consts::TAU],
            pitch: [0.2, 0.4],
            offset: 0.4,
        };
        Self { object: ObjectIndex(0), definition: Arc::new(definition) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surroundings::GridSurroundings;
    use blam_tags::math::real_math::{basis_apply, plus};

    /// Looking straight down from 2 units over a floor at 0.
    const DOWN: Frame = ([3.0, 1.0, 2.0], [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
    const FLOOR: GridSurroundings = GridSurroundings { floor: 0.0 };

    #[test]
    fn a_jetwash_blows_only_on_a_surface_within_its_reach() {
        let jetwash = Jetwash::for_test();
        let (_, axes) = DOWN;
        assert!(jetwash.blows(&FLOOR, DOWN));
        assert!(!jetwash.blows(&FLOOR, ([0.0, 0.0, 4.5], axes)), "too high");
        let [forward, left, up] = axes;
        assert!(!jetwash.blows(&FLOOR, ([0.0, 0.0, 2.0], [scaled(forward, -1.0), left, scaled(up, -1.0)])), "looking up");
    }

    /// Straight down, a ray leans outward by its pitch from where it starts:
    /// both by the first number, the way round by the second. The particle
    /// flees outward along the floor.
    #[test]
    fn a_particle_starts_where_its_ray_meets_the_floor_and_flees_along_it() {
        let jetwash = Jetwash::for_test();
        let (origin, axes) = DOWN;
        let mut random = Random(77);
        for _ in 0..32 {
            let mut expected = random;
            let (first, second) = (expected.next(), expected.next());
            let birth = jetwash.birth(&FLOOR, DOWN, &mut random).expect("the floor is near");
            assert_eq!(random, expected, "two numbers drawn");

            let out = 0.5 * first + 2.0 * (0.2 + 0.2 * first).tan();
            let (sin, cos) = (std::f32::consts::TAU * second).sin_cos();
            // Around down, from the emitter's up (x) to the other way from its left (y).
            let away = [cos, -sin, 0.0];
            let way = [away[0] * out, away[1] * out, -2.0];
            let place = plus(origin, basis_apply(&axes, birth.place));
            let near = |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-4);
            assert!(near(place, plus_scaled(origin, way, 0.9)), "a tenth of the reach short of it: {place:?}");
            let heading = basis_apply(&axes, birth.heading);
            let speed = length(heading);
            assert!(heading[2].abs() < 1e-5 && near(scaled(heading, speed.recip()), away), "{heading:?} along {away:?}");
            assert!((birth.simulation[0] - length(way) / 4.0).abs() < 1e-5);
            assert_eq!(birth.simulation[1], first);
        }
    }

    #[test]
    fn a_ray_that_meets_nothing_makes_no_particle_and_spends_two_numbers() {
        let mut random = Random(5);
        let mut expected = random;
        expected.skip(2);
        assert_eq!(Jetwash::for_test().birth(&GridSurroundings { floor: -50.0 }, DOWN, &mut random), None);
        assert_eq!(random, expected);
    }

    #[test]
    fn the_games_from_reach_on_run_the_shape() {
        use crate::effects::particles::rules::ParticleRules;
        let runs = [ParticleRules::PLAIN, ParticleRules::HALO2, ParticleRules::HALO3, ParticleRules::ODST, ParticleRules::REACH, ParticleRules::HALO4, ParticleRules::H2A];
        assert_eq!(runs.map(|rules| rules.jetwash), [false, false, false, false, true, true, true]);
    }

    /// With `BLAM_TEST_HREK`: the falcon's jet wash is a jetwash that reads what
    /// the blast gives a particle, and the falcon has the element for its marker.
    #[test]
    fn kit_reach_falcon_blows_its_jet_wash() {
        use crate::effects::particles::emitter::EmissionShape;
        use crate::effects::particles::system::ParticleSystemDefinition;
        use crate::objects::object_definitions::ObjectDefinition;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;

        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let effect = tags.tag((b"effe", r"objects\vehicles\human\falcon\fx\running\jet_wash")).expect("the jet wash");
        let marker = effect.root().elements("locations")[0].string_id("marker name").to_owned();
        let event = effect.root().elements("events")[0];
        let systems = event.elements("particle systems");
        // The other one is `disabled for debugging`, which loading takes out.
        assert_eq!(systems.len(), 1);
        for system in systems {
            let system = ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("the system reads");
            let [emitter] = &system.emitters[..] else { panic!("{} emitters", system.emitters.len()) };
            assert_eq!(emitter.shape, EmissionShape::Jetwash);
            let properties = [&emitter.speed, &emitter.size, &emitter.scale, &emitter.tint, &emitter.alpha];
            let read = properties.iter().fold(0, |bits, property| bits | property.used_states());
            assert_ne!(read & (1 << 18 | 1 << 19), 0, "{read:#x}");
        }
        let falcon = tags.runtime::<ObjectDefinition>((b"vehi", r"objects\vehicles\human\falcon\falcon"), &()).expect("the falcon");
        let row = falcon.jetwash.iter().find(|row| row.marker == marker).expect("the marker's element");
        assert_eq!((row.radius, row.reach, row.offset), (0.5, 5.0, 0.2));
        assert_eq!((row.yaw, row.pitch), ([std::f32::consts::FRAC_PI_3, 5.235_987_7], [0.174_532_92, 0.436_332_32]));
    }

    /// With `BLAM_TEST_H4EK` and `BLAM_TEST_H2AEK`: each vehicle carries an
    /// effect of jetwashes and has the element for its marker.
    #[test]
    fn kit_later_vehicles_have_the_element_of_their_jetwash() {
        use crate::effects::particles::emitter::EmissionShape;
        use crate::effects::particles::system::ParticleSystemDefinition;
        use crate::objects::object_definitions::ObjectDefinition;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;

        let cases = [
            (GameId::Halo4, r"objects\vehicles\covenant\storm_lich\storm_lich", r"objects\vehicles\covenant\storm_lich\fx\running\jet_wash", (10.0, 20.0, 0.2)),
            (GameId::Halo4, r"objects\vehicles\human\storm_pelican\storm_pelican", r"objects\vehicles\human\storm_pelican\fx\running\dust_pelican_jetwash", (1.0, 5.0, 0.2)),
            (GameId::Halo2Amp, r"objects\vehicles\h2a_hornet\h2a_hornet", r"objects\vehicles\h2a_hornet\fx\dust_hornet_jetwash", (1.0, 5.0, 0.0)),
        ];
        for (game, vehicle, effect, expected) in cases {
            let Some(kit) = kit(game) else { continue };
            let tags = kit.tags();
            let effect = tags.tag((b"effe", effect)).expect("the effect");
            let marker = effect.root().elements("locations")[0].string_id("marker name").to_owned();
            let event = effect.root().elements("events")[0];
            let systems = event.elements("particle systems");
            assert!(!systems.is_empty());
            for system in systems {
                let system = ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("the system reads");
                assert!(!system.emitters.is_empty() && system.emitters.iter().all(|emitter| emitter.shape == EmissionShape::Jetwash), "{vehicle}");
            }
            let vehicle = tags.runtime::<ObjectDefinition>((b"vehi", vehicle), &()).expect("the vehicle");
            let row = vehicle.jetwash.iter().find(|row| row.marker == marker).expect("the marker's element");
            assert_eq!((row.radius, row.reach, row.offset), expected);
        }
    }
}
