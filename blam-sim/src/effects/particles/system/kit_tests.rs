//! What a system and its emitters read from the kits' tags: the radius they are
//! tested against the view with, the size scale, the draw order, and when they
//! die with their effect.

use super::*;
use crate::effects::particles::emitter::worked_radius;
use crate::effects::particles::property::ParticleState;
use crate::effects::particles::rules::{EmitterRadius, FrictionParameter};
use crate::tag_files::test_kits::kit;
use blam_tags::{TagFieldData, TagFile};

/// With `BLAM_TEST_H3EK`: riverworld's man cannon stores no bounding radius
/// (an older layout: `runtime m_bounding_radius` 0), and MCC Sapien's
/// `effect_postprocess` works each emitter's out at load
/// (`calc_bounding_radius`, halo3_sapien 0x1406CC880) from the tag's
/// functions: system 0 (`antigrav_light`) 0.4 + 0.5 · √2/2 · 1 + 4 · 0.3;
/// system 1 (`wispy_smoke`, its scale a one-segment curve whose get_max is 2)
/// 0.35 + 0.35 · √2/2 · 2 + 4 · 0.65; system 2 (`spark_ember`, a
/// self-acceleration of 1) 0.4 + 0.0075 · √2/2 + 0.5² · 1 + 5 · 0.5; system 3
/// 0.35 + 0.3 · √2/2 + 4 · 0.5. Control: the stored estimate reads 0.
#[test]
fn kit_halo3_man_cannon_emitters_take_the_postprocess_bounding_radius() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let effect = tags.tag((b"effe", r"levels\multi\riverworld\fx\man_cannon\man_cannon")).expect("the man cannon");
    let event = effect.root().elements("events")[0];
    let systems = event.elements("particle systems");
    assert_eq!(systems.len(), 4, "antigrav_light, wispy_smoke, spark_ember, distortion_shimmer");
    let quad = std::f32::consts::FRAC_1_SQRT_2;
    let expected = [
        0.4 + 0.5 * quad + 4.0 * 0.3,
        0.35 + 0.35 * quad * 2.0 + 4.0 * 0.65,
        0.4 + 0.0075 * quad + 0.25 + 5.0 * 0.5,
        0.35 + 0.3 * quad + 4.0 * 0.5,
    ];
    for (index, (system, expected)) in systems.iter().zip(expected).enumerate() {
        let stored = system.elements("emitters")[0].real_or("runtime m_bounding_radius", -1.0);
        assert_eq!(stored, 0.0, "control: system {index}'s tag stores no radius");
        let read = ParticleSystemDefinition::read(*system, event, 1.0, &tags).expect("the system reads");
        let radius = read.emitters[0].bounding_radius;
        assert!((radius - expected).abs() < 1e-4, "system {index}: {radius} against {expected}");
    }
}

/// With `BLAM_TEST_H3EK`: a particle model's radius is its `compression
/// info[0]` position bounds' largest magnitude (shield_sphere's bounds are
/// ±0.77688..0.77714, the largest |z min| 0.77713674); a quad's (the man
/// cannon's `antigrav_light`, no model) √2/2.
#[test]
fn kit_halo3_particle_model_radius_is_its_largest_position_bound() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let radius = |path: &str| particle_radius(&tags.runtime::<ParticleLook>((b"prt3", path), &()).expect(path));
    let model = radius(r"fx\particles\models\mesh_fx\shield_sphere");
    assert!((model - 0.777_136_74).abs() < 1e-6, "shield_sphere: {model}");
    assert_eq!(radius(r"fx\particles\energy\antigrav_light"), std::f32::consts::FRAC_1_SQRT_2, "control: a quad");
}

/// With `BLAM_TEST_H3EK`: Halo 3's `c_particle_system::create` (halo3.dll
/// 0x180222434, `& 0x1001`) makes a `particles freeze when offscreen` system
/// die when orphaned. salvation's holo trails' first system sets that flag
/// alone. Control: riverworld's waterfall spray (old layout: `cinematics`,
/// `expensive visibility`) does not die.
#[test]
fn kit_halo3_freeze_when_offscreen_dies_when_orphaned() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let read = |path: &str, index: usize| {
        let effect = tags.tag((b"effe", path)).expect(path);
        let event = effect.root().elements("events")[0];
        let system = event.elements("particle systems")[index];
        let flags = (any_flag(system, "flags", &[FREEZE_WHEN_OFFSCREEN]), any_flag(system, "flags", &DIE_WITH_EFFECT));
        let read = ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("the system reads");
        (flags.0, flags.1, read.die_with_effect)
    };
    let trails = r"levels\multi\salvation\fx\guardian_holo_trails\guadian_holo_trails";
    assert_eq!(read(trails, 0), (true, false, true), "freeze alone dies when orphaned");
    let spray = r"levels\multi\riverworld\fx\waterfall\waterfall_base";
    assert_eq!(read(spray, 1), (false, false, false), "control: an unflagged system");
}

/// With `BLAM_TEST_H3EK`: an event's own `particles die when effect ends`
/// makes each of its systems die when orphaned
/// (`event_create_particle_systems`). Both of the bubble shield's events set
/// it; control: those of their systems whose own flags do not, read without
/// their event, live on.
#[test]
fn kit_halo3_event_flag_makes_its_systems_die_when_orphaned() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let effect = tags.tag((b"effe", r"objects\equipment\bubbleshield\fx\active")).expect("the bubble shield");
    let deepest = tags.rules().effects.deepest;
    let mut checked = 0;
    for event in effect.root().elements("events") {
        assert!(any_flag(event, "flags", &EVENT_DIE_WITH_EFFECT), "the bubble shield's events set it");
        for system in event.elements("particle systems") {
            if any_flag(system, "flags", &DIE_WITH_EFFECT) || any_flag(system, "flags", &[FREEZE_WHEN_OFFSCREEN]) {
                continue;
            }
            let Some(with_event) = ParticleSystemDefinition::read(system, event, 1.0, &tags) else { continue };
            let alone = ParticleSystemDefinition::read_at(&tags, system, None, 1.0, ChildPlay::LASTING, deepest).expect("the system reads");
            assert!(!alone.die_with_effect, "control: the system's own flags leave it");
            assert!(with_event.die_with_effect, "the event's flag makes it die when orphaned");
            checked += 1;
        }
    }
    assert!(checked > 0, "the bubble shield's flagged events have systems");
}

/// m70's first smelter: stored systems 0 and 1 `disabled for debugging`, 3
/// and 4 `render in spawn order`, 2 and 5 neither. The load deletes the
/// disabled two (Reach's `s_effect_scrubber`, `EffectRules::scrubs_disabled`),
/// so the effect as read has four: the embers, two spawn-order smokes, the
/// last smoke.
const SMELTER: &str = r"levels\solo\m70\fx\smelters\smelter01_base_01";

/// With `BLAM_TEST_HREK`: a Reach system draws its particles newest first
/// unless `render in spawn order` (`c_particle_emitter_gpu::render`, the
/// 360's 0x826C79C8). The smelter's spawn-order smoke draws oldest first, its
/// embers and its last smoke newest first.
#[test]
fn kit_reach_systems_draw_newest_first_unless_in_spawn_order() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let raw = tags.raw((b"effe", SMELTER)).expect(SMELTER);
    let stored = raw.root().elements("events")[0].elements("particle systems");
    assert_eq!(stored.len(), 6);
    assert!(stored[..2].iter().all(|system| any_flag(*system, "flags", &["disabled for debugging"])), "the first two are disabled");
    let effect = tags.tag((b"effe", SMELTER)).expect(SMELTER);
    let event = effect.root().elements("events")[0];
    let systems = event.elements("particle systems");
    assert_eq!(systems.len(), 4, "the load deletes the disabled two");
    let order: Vec<(bool, bool)> = systems
        .iter()
        .map(|system| {
            let read = ParticleSystemDefinition::read(*system, event, 1.0, &tags).expect("the system reads");
            (any_flag(*system, "flags", &["render in spawn order"]), read.newest_first)
        })
        .collect();
    assert_eq!(order, vec![(false, true), (true, false), (true, false), (false, true)]);
}

/// With `BLAM_TEST_HREK`: Reach's `c_particle_system::create` (the 360's
/// 0x82ECE4D0) makes a `particles freeze when offscreen` system die when
/// orphaned. 30_settlement's waterfall grate: stored systems 0 and 2 freeze
/// alone and die when orphaned (stored system 1 is `disabled for debugging`,
/// and the load deletes it, so they are the effect's 0 and 1). Their near
/// fade: system 0's range of 0 is taken as 1e-4 by Reach's postprocess, so
/// it fades over a hair; system 2's 3 is one over 3. Control: the smelter's
/// embers, flagged neither way, live on.
#[test]
fn kit_reach_freeze_when_offscreen_dies_when_orphaned() {
    let Some(kit) = kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let read = |path: &str, index: usize| {
        let effect = tags.tag((b"effe", path)).expect(path);
        let event = effect.root().elements("events")[0];
        let system = event.elements("particle systems")[index];
        let read = ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("the system reads");
        ((any_flag(system, "flags", &[FREEZE_WHEN_OFFSCREEN]), any_flag(system, "flags", &DIE_WITH_EFFECT), read.die_with_effect), read.near_range)
    };
    let grate = r"levels\multi\30_settlement\fx\waterfalls\mul_30_waterfall_grate";
    let stored = tags.raw((b"effe", grate)).expect(grate).root().elements("events")[0].elements("particle systems").len();
    assert_eq!(stored, 3, "the grate stores three systems");
    let (first, nothing) = read(grate, 0);
    let (last, three) = read(grate, 1);
    assert_eq!((first, last), ((true, false, true), (true, false, true)));
    assert_eq!(nothing, POSTPROCESS_EPSILON.recip(), "a near fade range of 0 fades over a hair");
    assert_eq!(three, 1.0 / 3.0);
    assert_eq!(read(SMELTER, 0).0, (false, false, false), "the control: the embers live on");
}

/// With `BLAM_TEST_H3EK`: Halo 3's near fade range is taken as it stands, so
/// the bubble shield's second event's systems with a range of 0 have none
/// (one over 0). The control: a range of 0.5 is 2.
#[test]
fn kit_halo3_near_fade_of_nothing_stays_nothing() {
    let Some(kit) = kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let effect = tags.tag((b"effe", r"objects\equipment\bubbleshield\fx\active")).expect("the bubble shield");
    let event = effect.root().elements("events")[1];
    let systems = event.elements("particle systems");
    let near = |index: usize| ParticleSystemDefinition::read(systems[index], event, 1.0, &tags).expect("the system reads").near_range;
    assert!(near(3).is_infinite(), "Halo 3's as it was");
    assert_eq!(near(0), 2.0, "the control: 0.5");
}

/// `effect_postprocess` (an effect's `global size scale`) and the system's
/// postprocess (its `size scale`) take a value under 1e-4 as 1; the rest
/// stand.
#[test]
fn a_size_scale_under_the_epsilon_counts_as_one() {
    let scaled = |value: f32| {
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo4_mcc/effect.json")).expect("an effect");
        tag.root_mut().field_mut("global size scale").expect("the field").set(TagFieldData::Real(value)).expect("a real");
        size_scale(tag.root(), "global size scale")
    };
    assert_eq!(scaled(0.0), 1.0);
    assert_eq!(scaled(0.000_05), 1.0);
    assert_eq!(scaled(0.25), 0.25);
    assert_eq!(scaled(3.0), 3.0);
}

/// With `BLAM_TEST_H4EK`: z11_valhalla's launch pad effect
/// (`valhalla_launchpad_energy_rt`, `global size scale` 0.25) hands its first
/// stream system `GetSizeScale` = 0.25 × 1: the update's size factor is scale
/// y 2.6 × 0.25, and a new particle's place is scaled by 0.25
/// (`spawn_particle`, X 0x82A74FC8). The control: the same system read with no
/// share of the effect's sizes 2.6 and spawns unscaled. Its radius is
/// the tag's override of 2, unscaled (Halo 4 Sapien 0x1406B5E34); without one
/// it would be `calc_bounding_radius`'s (X 0x83823978) 0.25 × (√2/2 · 0.25 × 3
/// × 1 × 2.6 plus 8 × 1e-4). With `BLAM_TEST_H3EK`, a Halo 3
/// effect (no such field: riverworld's man cannon) has a share of 1.
#[test]
fn kit_halo4_systems_take_their_effects_global_size_scale() {
    let Some(kit) = kit(GameId::Halo4) else { return };
    let tags = kit.tags();
    let path = r"levels\firefight\ff92_valhalla\fx\energy\valhalla_launchpad_energy_rt";
    let effect = tags.tag((b"effe", path)).expect(path);
    let share = size_scale(effect.root(), "global size scale");
    assert_eq!(share, 0.25, "the launch pads' global size scale");
    let event = effect.root().elements("events")[0];
    let system = event.elements("particle systems")[0];
    let read = |share: f32| ParticleSystemDefinition::read(system, event, share, &tags).expect("the system reads");
    let terms = |read: &ParticleSystemDefinition| {
        let terms = read.emitters[0].update_terms.as_ref().expect("Halo 4's update terms");
        (terms.size_and_aspect(&ParticleState::default())[0], terms.spawn_scale())
    };
    let shared = read(share);
    let (size, spawn) = terms(&shared);
    assert!((size - 2.6 * 0.25).abs() < 1e-5, "size factor {size}");
    assert_eq!(spawn, 0.25);
    let (size, spawn) = terms(&read(1.0));
    assert!((size - 2.6).abs() < 1e-5, "the control: no share, size factor {size}");
    assert_eq!(spawn, 1.0, "the control: no share, an unscaled spawn");
    assert_eq!(shared.emitters[0].bounding_radius, 2.0, "the tag's override, unscaled");
    let scales = EmitterScales { effect: share, system: share, particle: std::f32::consts::FRAC_1_SQRT_2 };
    let radius = worked_radius(system.elements("emitters")[0], &shared.emitters[0], scales, EmitterRadius::Scaled, FrictionParameter::ById);
    assert!((radius - 0.25 * (std::f32::consts::FRAC_1_SQRT_2 * 0.25 * 3.0 * 2.6 + 8.0e-4)).abs() < 1e-3, "{radius}");
    if let Some(h3) = crate::tag_files::test_kits::kit(GameId::Halo3) {
        let tags = h3.tags();
        let effect = tags.tag((b"effe", r"levels\multi\riverworld\fx\man_cannon\man_cannon")).expect("the man cannon");
        assert_eq!(size_scale(effect.root(), "global size scale"), 1.0, "a layout without the field: a share of 1");
    }
}
