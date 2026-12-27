use crate::bitmaps::bitmap_group_halo1::{CeSpriteFrame, CeSpriteSheet};
use crate::effects::classic_effects::{BigSprites, CeSpriteLook, Screen, StreamKey, settle_groups};
use crate::effects::effect_rules::EffectRules;
use crate::effects::effect_world::PartKey;
use crate::effects::effects::definition::{CreateIn, PartConditions, PartRun};
use crate::effects::effects_halo1::draw::sprite_basis;
use crate::effects::effects_halo1::events::{Distribution, event_particle_count, integral};
use crate::effects::effects_halo1::particle::{CeParticle, Pose};
use crate::effects::effects_halo1::read::CeParticleDefinition;
use crate::effects::effects_halo1::sim::{MOST_PARTICLES, ParticlePool};
use crate::game::game_clock::SimClock;
use crate::physics::point_physics::Medium;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_view::{View, ViewFrame, look_along, reversed_projection};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::tag_options_halo1::{FadeMode, ParticleOrientation};
use blam_tags::math::real_math::dot;
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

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
    let mut clock = SimClock::default();
    let policy = &EffectRules::HALO1.step;
    clock.advance(10.0, 0, policy, 0.0, &mut || {}, &mut |_, _| {});
    let mut count = 0;
    let mut counts = Vec::new();
    for frame in 1..=8 {
        clock.advance(10.0 + f64::from(frame) / 120.0, 0, policy, 0.0, &mut || {}, &mut |_, _| count += 1);
        counts.push(count);
    }
    assert_eq!(counts, [0, 0, 0, 1, 1, 1, 1, 2]);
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
#[test]
fn effect_creation_conditions_use_the_location_medium() {
    let air = PartRun::OUTSIDE;
    let water = PartRun { medium: Medium::Water, ..air };
    let runs = |create_in, at| PartConditions { create_in, ..PartConditions::default() }.runs(at);
    assert!(runs(CreateIn::AirOnly, &air));
    assert!(!runs(CreateIn::AirOnly, &water));
    assert!(runs(CreateIn::WaterOnly, &water));
    assert!(!runs(CreateIn::WaterOnly, &air));
    assert!(runs(CreateIn::Any, &air) && runs(CreateIn::Any, &water));
    assert!(!runs(CreateIn::SpaceOnly, &air) && !runs(CreateIn::SpaceOnly, &water));
}

/// A `particle` of one sprite, a unit wide and high.
pub(super) fn definition() -> Arc<CeParticleDefinition> {
    let tag = TagReference { group: None, path: String::new() };
    let frame = CeSpriteFrame { rect: [0.0, 1.0, 0.0, 1.0], registration: [0.5, 0.5], image: 0 };
    let sheet = CeSpriteSheet { bitmap: tag.clone(), sizes: vec![[1.0; 2]], sequences: vec![vec![frame]], image_widths: vec![1.0], by_height: false };
    Arc::new(CeParticleDefinition {
        tag: tag.clone(),
        flags: Default::default(),
        physics: None,
        lifespan: [1.0; 2],
        fade_in: 0.0,
        fade_out: 0.0,
        minimum_size: 0.0,
        radius_animation: [1.0; 2],
        animation_rate: [0.0; 2],
        contact_deterioration: 0.0,
        fade_end_size: 0.0,
        first_sequence: 0,
        sequence_counts: [0, 1, 0],
        orientation: ParticleOrientation::default(),
        sprite_scale: 1.0,
        sheet: Arc::new(sheet),
        look: Arc::new(CeSpriteLook {
            bitmap: tag,
            blend: FramebufferBlend::Add,
            nonlinear_tint: false,
            clamp: false,
            point_sampled: false,
            fades: FadeMode::None,
            sort: Default::default(),
            secondary: None,
        }),
        collision_effect: None,
        death_effect: None,
    })
}

fn particle(definition: &Arc<CeParticleDefinition>, key: PartKey, place: [f32; 3]) -> CeParticle {
    let pose = Pose { place, direction: [1.0, 0.0, 0.0], rotation: 0.0 };
    CeParticle {
        definition: Arc::clone(definition),
        key,
        stream: StreamKey { object: None, deterministic: false },
        depth: 0,
        ride: None,
        frame: [0.0; 12],
        pose,
        before: pose,
        velocity: [0.0; 3],
        age: 0.0,
        lifespan: 1.0,
        frame_time: 0.0,
        frame_span: 1.0,
        sequence: 0,
        sprite: 0,
        phase: 2,
        angular_velocity: 0.0,
        radius: 1.0,
        color: [1.0; 4],
        flags: 0,
        undrawn: 0,
        cluster: None,
    }
}

#[test]
fn the_level_pool_refuses_a_new_particle_without_replacing_an_old_one() {
    let definition = definition();
    let mut pool = ParticlePool::default();
    for slot in 0..=MOST_PARTICLES {
        pool.add(particle(&definition, PartKey { run: (slot % 2) as u32, slot: slot as u32 }, [0.0; 3]));
    }
    assert_eq!(pool.count(), MOST_PARTICLES);
    assert!(pool.is_full());
    assert!(pool.0.iter().enumerate().all(|(slot, particle)| particle.key.slot as usize == slot));
}

/// Two effects that let go of one `particle` in one cluster are one group
/// (Halo CE Sapien 0x673CD4 to 0x673CEE): their sprites sort from one point,
/// the mean of all their places (0x672330), and take one radius. Controls: the
/// same particle in another cluster, and another particle in the same one.
#[test]
fn two_effects_of_one_particle_sort_together() {
    let (one, other) = (definition(), definition());
    let mut pool = ParticlePool::default();
    let mut add = |definition, run, x, radius, cluster| {
        let cluster = Some(ClusterReference { bsp: 0, cluster });
        pool.add(CeParticle { radius, cluster, ..particle(definition, PartKey { run, slot: 0 }, [x, 0.0, 0.0]) });
    };
    // In turns, as the two effects run at once.
    add(&one, 1, 8.0, 1.0, 5);
    add(&other, 1, 30.0, 0.5, 5);
    add(&one, 2, 10.0, 2.0, 5);
    add(&one, 1, 12.0, 3.0, 5);
    add(&one, 2, 20.0, 7.0, 2);
    add(&one, 2, 14.0, 2.0, 5);

    let view = View {
        view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.01, None),
        size: [200, 200],
        forward: [1.0, 0.0, 0.0],
        ..View::default()
    };
    let mut sprites = Vec::new();
    pool.sprites(&Screen::of(&view), 1.0, &mut sprites);
    settle_groups(&view, &mut sprites, &mut BigSprites::default());
    let mut settled: Vec<_> = sprites
        .iter()
        .map(|sprite| (sprite.center[0], sprite.shader.map(|shader| shader.radius), sprite.key.run))
        .collect();
    settled.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    let expected = [
        (11.0, Some(2.0), 1),
        (11.0, Some(2.0), 1),
        (11.0, Some(2.0), 2),
        (11.0, Some(2.0), 2),
        (20.0, Some(2.0), 2),
        (30.0, Some(0.5), 1),
    ];
    assert_eq!(settled, expected);
}
