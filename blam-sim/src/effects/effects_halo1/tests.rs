//! Tests of Halo CE's effects (moved from Baboon's ce/effects/tests).

// The imports the module these tests were written in had.
#[allow(unused_imports)]
use crate::math::random_math_halo1::CeRandom;
#[allow(unused_imports)]
use blam_tags::math::color_math::rgb_colors_interpolate;
#[allow(unused_imports)]
use blam_tags::math::color_math::RgbInterpolation;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::elements;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::function_slot_of;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::has_flag;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_images::Image;
#[allow(unused_imports)]
use crate::physics::point_physics::PointPhysics;
#[allow(unused_imports)]
use crate::render::render_view::ViewFrame;
#[allow(unused_imports)]
use crate::render::render_view::posed_on;
#[allow(unused_imports)]
use crate::objects::lights_halo1::CeEffectLightDef;
#[allow(unused_imports)]
use crate::objects::lights_halo1::CeLight;
#[allow(unused_imports)]
use crate::objects::lights_halo1::read_effect_light;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::CePctlDef;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::CePctlQuad;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::CeRunningSystem;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::MOST_SYSTEM_PARTICLES;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::UnattachedStart;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::new_unattached;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::read_pctl_def;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::unattached_quads;
#[allow(unused_imports)]
use crate::effects::particle_systems_halo1::update_unattached;
#[allow(unused_imports)]
use crate::render::render_blend_halo1::FramebufferBlend;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::CeSecondaryDraw;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::CeSecondaryMap;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::CeSpriteFrame;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::CeSpriteSheet;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::read_secondary_map;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_group_halo1::read_sprite_sheet;
#[allow(unused_imports)]
use crate::game::game_time_halo1::CeTicks;
#[allow(unused_imports)]
use crate::game::game_time_halo1::PRE_ROLL;
#[allow(unused_imports)]
use crate::game::game_time_halo1::STEP;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::argb;
#[allow(unused_imports)]
use blam_tags::math::real_math::perpendicular;
#[allow(unused_imports)]
use blam_tags::math::real_math::cross;
#[allow(unused_imports)]
use blam_tags::math::real_math::dot;
#[allow(unused_imports)]
use blam_tags::math::real_math::unit_or_unchanged;
#[allow(unused_imports)]
use crate::effects::effects_halo1::read::*;
#[allow(unused_imports)]
use crate::effects::effects_halo1::place::*;
#[allow(unused_imports)]
use crate::effects::effects_halo1::events::*;
#[allow(unused_imports)]
use crate::effects::effects_halo1::sim::*;
#[allow(unused_imports)]
use crate::effects::effects_halo1::draw::sprite_basis as ce_sprite_basis;
#[allow(unused_imports)]
use crate::effects::effects_halo1::draw::*;

use crate::tag_files::tag_options_halo1::ParticleOrientation;

/// `effect_update`'s byte: truncated, then its low eight bits.
#[test]
fn an_event_particle_count_wraps_as_the_byte_it_is_kept_in() {
    assert_eq!(event_particle_count(12.9), 12.0);
    assert_eq!(event_particle_count(255.5), 255.0);
    assert_eq!(
        event_particle_count(256.0),
        0.0,
        "past a byte it comes round"
    );
    assert_eq!(event_particle_count(300.0), 44.0);
}

/// `effects_update` runs per 30 Hz tick however the frames fall: a 120
/// fps frame owes a quarter of one, and the tick lands on the fourth.
#[test]
fn effects_tick_at_30_whatever_the_frame_rate() {
    let inputs = |_| CeObjectInputs {
        outputs: [0.0; 4],
        active: [false; 4],
        change_colors: [[0.0; 3]; 4],
    };
    let mut field = CeParticleField::default();
    field.advance(&[], &CeEventPlays::default(), inputs, CeAdvanceTo { bones: None, ground: 0.0, time: 10.0, load: 0 }, 0);
    let settled = field.tick;
    let mut ticks = Vec::new();
    for frame in 1..=8 {
        field.advance(
            &[],
            &CeEventPlays::default(),
            inputs,
            CeAdvanceTo {
                bones: None,
                ground: 0.0,
                time: 10.0 + frame as f32 / 120.0,
                load: 0,
            },
            0,
        );
        ticks.push(field.tick - settled);
    }
    assert_eq!(ticks, [0, 0, 0, 1, 1, 1, 1, 2]);
}

#[test]
fn a_sprite_turns_as_build_sprite_compute_basis_turns_it() {
    let view = ViewFrame {
        eye: [0.0; 3],
        forward: [1.0, 0.0, 0.0],
        right: [0.0, -1.0, 0.0],
        up: [0.0, 0.0, 1.0],
    };
    // Parallel: across along the way it goes, up square to it and the eye.
    let (across, up) = sprite_basis(ParticleOrientation::ParallelToDirection, [0.0, 2.0, 0.0], [1.0, 0.0, 0.0], &view);
    assert_eq!(across, [0.0, 1.0, 0.0]);
    assert_eq!(up, [0.0, 0.0, 1.0]);
    // Perpendicular, falling: square to world left, not to the eye.
    let (across, up) = sprite_basis(ParticleOrientation::PerpendicularToDirection, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], &view);
    assert_eq!(across, [1.0, 0.0, 0.0]);
    assert!(dot(up, across).abs() < 1e-6 && dot(up, [0.0, 0.0, 1.0]).abs() < 1e-6);
    // Perpendicular, level: square to world up.
    let (across, _) = sprite_basis(ParticleOrientation::PerpendicularToDirection, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], &view);
    assert_eq!(across, [0.0, -1.0, 0.0]);
}

#[test]
fn an_event_lets_go_its_particles_along_its_distribution() {
    use Distribution::*;
    assert_eq!(integral(Start, 0.0), 1.0);
    assert_eq!(integral(End, 0.5), 0.0);
    assert_eq!(integral(End, 1.0), 1.0);
    assert_eq!(integral(Constant, 0.25), 0.25);
    assert_eq!(integral(Buildup, 0.5), 0.25);
    assert_eq!(integral(Falloff, 0.5), 0.75);
    assert_eq!(integral(BuildupAndFalloff, 0.5), 0.5);
    assert_eq!(integral(Constant, -1.0), 0.0);
}
/// The effects a step reads are the object's own and then the spawned ones,
/// numbered as one list. Reading them in place must number them exactly as
/// the joined copy did.
#[test]
fn spawned_effects_are_numbered_after_the_objects_own_without_a_copy() {
    let own = [10, 11, 12];
    let spawned = [20, 21];
    let list = crate::effects::effects_halo1::sim::Chained::new(&own, &spawned);
    let joined: Vec<i32> = own.iter().chain(&spawned).copied().collect();
    for (index, want) in joined.iter().enumerate() {
        assert_eq!(list.get(index), Some(want));
    }
    assert_eq!(list.get(joined.len()), None);
    assert_eq!(list.iter().copied().collect::<Vec<_>>(), joined);
    let none: [i32; 0] = [];
    assert_eq!(crate::effects::effects_halo1::sim::Chained::new(&none, &spawned).get(1), Some(&21));
}

/// A particle's effect carries its velocity per tick; what it makes inherits
/// it per second, systems and particles alike.
#[test]
fn a_spawned_effect_hands_on_its_velocity_per_second() {
    let spawn = crate::effects::effects_halo1::place::CeSpawn {
        scales: [1.0; 2],
        color: [1.0; 3],
        velocity: [0.1, 0.0, -0.2],
    };
    let [x, y, z] = spawn.velocity_per_second();
    assert!((x - 3.0).abs() < 1e-4 && y == 0.0 && (z + 6.0).abs() < 1e-4);
}
/// CE-FX-AUDIT: `create in` per location (`sub_526210`, `sub_525640` with
/// `scenario_location_underwater`): air only is made out of the water,
/// water only in it, any anywhere, space only never. Control: with no
/// water sampler (an object preview) air only is made and water only is
/// not.
#[test]
fn create_in_follows_the_water_at_the_location() {
    let below = |point: [f32; 3]| point[2] < 0.0;
    // The object's own location is dry whatever the point: its cluster's fog is no water.
    let water = CeWater { underwater: std::sync::Arc::new(below), located: std::sync::Arc::new(|_| false), current: std::sync::Arc::new(below) };
    let (wet, dry) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    assert!(!CreateIn::AirOnly.allows(Some(&water), wet, true) && CreateIn::AirOnly.allows(Some(&water), dry, true));
    assert!(CreateIn::WaterOnly.allows(Some(&water), wet, true) && !CreateIn::WaterOnly.allows(Some(&water), dry, true));
    assert!(CreateIn::Any.allows(Some(&water), wet, true) && CreateIn::Any.allows(Some(&water), dry, true));
    assert!(!CreateIn::SpaceOnly.allows(Some(&water), dry, true));
    assert!(CreateIn::AirOnly.allows(None, wet, true) && !CreateIn::WaterOnly.allows(None, wet, true), "control: a preview has no water");
    // An effect the object holds asks with the object's location: the
    // same wet point is not under water there (a spawned one, above, is).
    assert!(CreateIn::AirOnly.allows(Some(&water), wet, false) && !CreateIn::WaterOnly.allows(Some(&water), wet, false), "the object's location decides");
}
