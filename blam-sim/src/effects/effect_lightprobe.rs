//! An effect's lightprobe (`effect_lightprobe.cpp`) in Reach, Halo 4 and Halo
//! 2 Anniversary: the one light sample a running effect lights its parts by.
//!
//! `effect_lightprobe_create_from_effect_definition` (Reach Sapien
//! 0x14092AD90, Halo 4 0x1409B7B70) gives an effect one only where its
//! definition samples the lightmap or the diffuse map, which
//! `s_effect_scrubber::build_flags` (the 360's Reach 0x83082A30, Halo 4
//! 0x831F47A8) works out from its parts: a lit or lightmap-tinted particle, a
//! cheap particle emitter that `requires_lighting_sample`, a contrail (Reach)
//! or tracer (Halo 4) tinted from the lightmap. Beams ask for none, and
//! Reach's beam draw reads none (the 360's `c_beam_gpu::render` 0x826AF810).
//!
//! `effect_lightprobe_update_from_effect` (Reach Sapien 0x14092B380, Halo 4
//! 0x1409B84A0) copies the cached lighting of the effect's object, unless the
//! effect is `force use own lightprobe` or the object has none; else it
//! samples where the effect is ([`Surroundings::light`]). A probe asked for
//! with none reads the game's default sample (Reach 0x14092AFB0).

use blam_tags::game::GameId;

use crate::effects::effects::started::{EffectHost, StartedEffect};
use crate::effects::surroundings::Surroundings;
use crate::geometry::geometry_sampling_halo4::Halo4Sample;
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::{ObjectLight, ObjectStates};
use crate::render::render_exposure::{
    ProbeParticleLight, effect_lighting_constants, effect_probe_color, effect_probe_intensity, pack_probe_lighting, probe_of_lighting,
    probe_particle_light,
};

/// What an effect's lightprobe holds, as its parts read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectLight {
    /// The particle shaders' ten lighting constants: Reach's packed probe
    /// ([`pack_probe_lighting`]), Halo 4's four vectors
    /// ([`effect_lighting_constants`]) over six zero rows.
    pub lighting: [[f32; 4]; 10],
    /// `s_lightmap_sample::get_intensity(…, true)` (Reach Sapien 0x140B7A440,
    /// Halo 4 0x140C52360, Halo 2 Anniversary 0x140C52FC0).
    pub intensity: f32,
    /// Halo 4 and Halo 2 Anniversary: the colour `intensity` weighs
    /// ([`effect_probe_color`]), what `effect_lightprobe_get_lightmap_tint_rgbe`
    /// (Halo 4 Sapien 0x1409B7EA0) encodes for a tracer. `None` in Reach,
    /// whose contrails take their tint from `lighting`.
    pub color: Option<[f32; 3]>,
}

/// The games whose effects have a lightprobe, by the sample they keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeKind {
    Reach,
    /// Halo 4 and Halo 2 Anniversary.
    Halo4,
}

fn probe_kind(game: GameId) -> Option<ProbeKind> {
    match game {
        GameId::HaloReach => Some(ProbeKind::Reach),
        GameId::Halo4 | GameId::Halo2Amp => Some(ProbeKind::Halo4),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

impl EffectLight {
    /// The game's default sample; none in a game without effect lightprobes.
    pub fn default_of(game: GameId) -> Option<Self> {
        Some(match probe_kind(game)? {
            ProbeKind::Reach => Self::reach(&probe_particle_light()),
            ProbeKind::Halo4 => Self::halo4(None),
        })
    }

    fn reach(light: &ProbeParticleLight) -> Self {
        Self { lighting: pack_probe_lighting(light), intensity: light.intensity(), color: None }
    }

    fn halo4(sample: Option<&Halo4Sample>) -> Self {
        let mut lighting = [[0.0; 4]; 10];
        lighting[..4].copy_from_slice(&effect_lighting_constants(sample));
        Self { lighting, intensity: effect_probe_intensity(sample), color: Some(effect_probe_color(sample)) }
    }
}

/// The light of `run`'s lightprobe, `at` where the run is (module doc). `run`
/// none: a part no effect started, whose probe is none, so the default
/// sample. None in a game without effect lightprobes.
pub fn effect_light(states: &ObjectStates, around: &dyn Surroundings, run: Option<&StartedEffect>, at: [f32; 3]) -> Option<EffectLight> {
    let game = states.objects().game;
    let kind = probe_kind(game)?;
    let Some(run) = run else { return EffectLight::default_of(game) };
    let object = match &run.host {
        EffectHost::Object(marker) => Some(marker.object),
        EffectHost::World { .. } | EffectHost::Flight { .. } => None,
    };
    // Reach 0x14092B4C5 and Halo 4 0x1409B863F: bit 7 of the effect's flags,
    // `force use own lightprobe`, keeps the object's lighting out.
    let adopted = object
        .filter(|object| !run.definition.flags.force_own_lightprobe && object.at() < states.len())
        .and_then(|object| match (kind, &states.row(object).light) {
            (ProbeKind::Reach, ObjectLight::Reach(light)) => {
                let (direction, color) = light.analytical.unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
                Some(EffectLight::reach(&ProbeParticleLight::of_sample(&light.terms, direction, color)))
            }
            (ProbeKind::Halo4, ObjectLight::Halo4(light)) => Some(EffectLight::halo4(light.sample.as_ref())),
            (
                ProbeKind::Reach | ProbeKind::Halo4,
                ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Halo3(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_),
            ) => None,
        });
    Some(adopted.unwrap_or_else(|| {
        // Halo 4 Sapien 0x1409B8622 (Halo 2 Anniversary 0x1409B6C02): bit 11,
        // `lightprobe only sample airprobes`, samples the air probes alone.
        let light = if run.definition.flags.airprobes_only { around.air_light(at) } else { around.light(at) };
        match kind {
            // An unmarked probe (an object page's surroundings) reads as the
            // default sample.
            ProbeKind::Reach => EffectLight::reach(&probe_of_lighting(&light.probe)),
            ProbeKind::Halo4 => match light.intensity {
                Some(intensity) => EffectLight { lighting: light.probe, intensity, color: light.color },
                None => EffectLight::halo4(None),
            },
        }
    }))
}

/// `effect_lightprobe_get_lightmap_tint`, as `initial_color.rgb * exp2(a)`
/// comes out: the probe's constant term, with a brightness of at most 2.
pub fn lightmap_tint(lighting: &[[f32; 4]; 10]) -> [f32; 3] {
    let scale = (4.0 * std::f32::consts::PI).sqrt().recip();
    let tint: [f32; 3] = std::array::from_fn(|channel| lighting[0][channel] * scale);
    let brightest = tint[0].max(tint[1]).max(tint[2]).max(f32::EPSILON);
    let exponent = brightest.log2().clamp(0.0, 1.0);
    tint.map(|channel| (channel * 2f32.powf(-exponent)).clamp(0.0, 1.0) * 2f32.powf(exponent))
}

/// Halo 3 and ODST: the lightmap tint of the lightprobe of the effect a
/// contrail belongs to (`effect_lightprobe_get_lightmap_tint`, Halo 3 Sapien
/// 0x1404F7A20, ODST 0x14055F510), `at` where it is now.
///
/// Halo 3 Sapien 0x1404FC300: an effect on an object copies the object's
/// lighting at every update, unless it is `force use own lightprobe` (0x1404FC43E).
/// One on no object samples where it is once and keeps that (0x1404FC408 to
/// 0x1404FC428): `kept` holds it.
pub(crate) fn halo3_effect_tint(
    states: &ObjectStates,
    around: &dyn Surroundings,
    run: Option<&StartedEffect>,
    object: Option<ObjectIndex>,
    at: [f32; 3],
    kept: &mut Option<[f32; 3]>,
) -> [f32; 3] {
    let sampled = || lightmap_tint(&around.light(at).probe);
    let Some(object) = object.filter(|object| object.at() < states.len()) else {
        return *kept.get_or_insert_with(sampled);
    };
    match &states.row(object).light {
        ObjectLight::Halo3(light) if !run.is_some_and(|run| run.definition.flags.force_own_lightprobe) => lightmap_tint(&light.constants),
        ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Halo3(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => sampled(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_tags_definitions::runtime::TagReference;

    use super::*;
    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::definition::{EffectDefinition, EffectFlags, EffectTrigger};
    use crate::effects::effects::started::RunId;
    use crate::effects::effects::times::EffectTimes;
    use crate::effects::surroundings::{SurfaceHit, SurfaceTest, SurroundingLight, WindUse};
    use crate::objects::light_locations::{LightListing, LightSearch};
    use crate::objects::object_attachments::Scales;
    use crate::objects::object_definitions::AttachmentPolicy;
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_markers::{Follow, MarkerAt};
    use crate::objects::object_placement::{LevelObjects, ObjectIndex, test_placed_object};
    use crate::physics::point_physics::Medium;
    use crate::render::render_objects_static_lighting::studio_light;
    use crate::structures::structure_bsp_constants::ClusterReference;
    use crate::tag_files::test_kits::documents;

    /// Open air whose every point is lit by `light`.
    #[derive(Debug)]
    struct LitAir(SurroundingLight);

    impl Surroundings for LitAir {
        fn first_hit(&self, _: [f32; 3], _: [f32; 3], _: &SurfaceTest) -> Option<SurfaceHit> {
            None
        }
        fn medium(&self, _: [f32; 3]) -> Medium {
            Medium::Air
        }
        fn current(&self, _: [f32; 3]) -> [f32; 3] {
            [0.0; 3]
        }
        fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
            [0.0; 3]
        }
        fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
            None
        }
        fn light(&self, _: [f32; 3]) -> SurroundingLight {
            self.0
        }
        fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
            false
        }
        fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
            None
        }
    }

    /// The probe's constant term over `sqrt(4π)`, brought down to a brightness
    /// of at most 2.
    #[test]
    fn a_lightmap_tint_is_the_probes_constant_and_keeps_only_two_stops() {
        let scale = (4.0 * std::f32::consts::PI).sqrt();
        let mut lighting = [[0.0; 4]; 10];
        lighting[0] = [0.5 * scale, 0.25 * scale, 0.0, 0.0];
        let tint = lightmap_tint(&lighting);
        assert!((tint[0] - 0.5).abs() < 1e-5 && (tint[1] - 0.25).abs() < 1e-5, "{tint:?}");
        lighting[0] = [16.0 * scale, 8.0 * scale, 0.0, 0.0];
        let tint = lightmap_tint(&lighting);
        assert!((tint[0] - 2.0).abs() < 1e-5, "{tint:?}");
    }

    /// Reach's default sample with its colors a quarter: a dim place.
    fn dim_reach() -> ProbeParticleLight {
        let mut terms = crate::render::render_exposure::DEFAULT_DUAL_VMF;
        for row in [1, 3] {
            for value in &mut terms[row][..3] {
                *value *= 0.25;
            }
        }
        ProbeParticleLight::of_sample(&terms, [0.0, 0.0, 1.0], [0.0; 3])
    }

    fn states(game: GameId) -> ObjectStates {
        let kit = documents(game, Vec::new());
        let objects = LevelObjects { game, objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], ..LevelObjects::default() };
        ObjectStates::new(Arc::new(objects), &ObjectClips::new(&kit.tags()))
    }

    fn run(game: GameId, host: EffectHost, force_own_lightprobe: bool) -> StartedEffect {
        run_with(game, host, EffectFlags { force_own_lightprobe, ..EffectFlags::default() })
    }

    fn run_with(game: GameId, host: EffectHost, flags: EffectFlags) -> StartedEffect {
        let definition = Arc::new(EffectDefinition {
            tag: TagReference { group: None, path: String::new() },
            game,
            flags,
            death_delay: [0.0; 2],
            loop_start: None,
            always_visible_distance: 0.0,
            size_scale: 1.0,
            locations: Vec::new(),
            events: Vec::new(),
        });
        StartedEffect {
            id: RunId(0),
            times: EffectTimes::of(&definition, 0),
            definition,
            host,
            owner: None,
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            policy: AttachmentPolicy::default(),
            trigger: EffectTrigger::Named,
            began: 0.0,
            ended: None,
            first_pass: true,
            placed: None,
        }
    }

    fn on_object() -> EffectHost {
        EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node })
    }

    fn in_the_world() -> EffectHost {
        EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: None }
    }

    /// Halo 3 (Sapien 0x1404FC300): a contrail's effect on an object reads the
    /// object's lighting, `force use own lightprobe` the place, and an effect
    /// on no object keeps its first sample as it moves on.
    #[test]
    fn a_halo_3_contrail_is_tinted_by_its_effects_lightprobe() {
        let probe = |value: f32| {
            let mut probe = [[0.0; 4]; 10];
            probe[0] = [value, value, value, 0.0];
            probe
        };
        let air = |value: f32| LitAir(SurroundingLight { diffuse: [0.0; 3], ambient: [0.0; 3], probe: probe(value), intensity: None, color: None });
        let mut states = states(GameId::Halo3);
        let ObjectLight::Halo3(studio) = studio_light(GameId::Halo3, 0.0) else { panic!("Halo 3's studio light") };
        let mut dark = *studio;
        dark.constants = probe(0.5);
        states.set_light(ObjectIndex(0), ObjectLight::Halo3(Arc::new(dark)));
        let (first, later) = (air(1.0), air(2.0));
        let tint = |around: &LitAir, own: bool, object: Option<ObjectIndex>, kept: &mut Option<[f32; 3]>| {
            halo3_effect_tint(&states, around, Some(&run(GameId::Halo3, on_object(), own)), object, [0.0; 3], kept)
        };
        let mut kept = None;
        assert_eq!(tint(&first, false, Some(ObjectIndex(0)), &mut kept), lightmap_tint(&probe(0.5)));
        assert_eq!(tint(&first, true, Some(ObjectIndex(0)), &mut kept), lightmap_tint(&probe(1.0)));
        assert_eq!(tint(&later, true, Some(ObjectIndex(0)), &mut kept), lightmap_tint(&probe(2.0)), "on an object it samples anew");
        assert_eq!(tint(&first, false, None, &mut kept), lightmap_tint(&probe(1.0)));
        assert_eq!(tint(&later, false, None, &mut kept), lightmap_tint(&probe(1.0)), "on none it keeps the first");
        assert_ne!(lightmap_tint(&probe(1.0)), lightmap_tint(&probe(2.0)), "control");
    }

    /// Reach (Sapien 0x14092B380): an effect on an object takes the object's
    /// cached lighting; `force use own lightprobe` and an effect on no object
    /// sample where they are. Control: a part no effect started reads the
    /// default sample, and Halo 3 has no effect lightprobe.
    #[test]
    fn a_reach_effect_takes_its_objects_light_else_its_own_sample() {
        let mut states = states(GameId::HaloReach);
        let ObjectLight::Reach(studio) = studio_light(GameId::HaloReach, 0.0) else { panic!("Reach's studio light") };
        let mut dark = *studio;
        for row in [1, 3] {
            for value in &mut dark.terms[row][..3] {
                *value *= 0.1;
            }
        }
        dark.analytical = dark.analytical.map(|(toward, color)| (toward, color.map(|value| value * 0.1)));
        states.set_light(ObjectIndex(0), ObjectLight::Reach(Arc::new(dark)));
        let dim = dim_reach();
        let around = LitAir(SurroundingLight { diffuse: [0.0; 3], ambient: dim.ambient, probe: pack_probe_lighting(&dim), intensity: Some(dim.intensity()), color: None });
        let light = |host: EffectHost, own: bool| effect_light(&states, &around, Some(&run(GameId::HaloReach, host, own)), [0.0; 3]).expect("Reach has one").intensity;
        let default = probe_particle_light().intensity();
        let adopted = light(on_object(), false);
        assert!(adopted < default * 0.2, "the object's dark lighting: {adopted} of {default}");
        assert_eq!(light(on_object(), true), dim.intensity(), "force use own lightprobe");
        assert_eq!(light(in_the_world(), false), dim.intensity(), "an effect on no object");
        assert_eq!(effect_light(&states, &around, None, [0.0; 3]).map(|light| light.intensity), Some(default));
        assert_eq!(effect_light(&self::states(GameId::Halo3), &around, None, [0.0; 3]), None);
    }

    /// Halo 4 and Halo 2 Anniversary (Sapien 0x1409B84A0): an effect at a
    /// level flag has no object and samples at the flag, by
    /// `get_intensity` (0x140C52360). Control: surroundings with no sample of
    /// their own read as the default sample.
    #[test]
    fn a_halo_4_effect_at_a_flag_takes_the_flags_sample() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let states = states(game);
            let around = LitAir(SurroundingLight { diffuse: [0.0; 3], ambient: [0.0; 3], probe: [[0.0; 4]; 10], intensity: Some(0.125), color: None });
            let at_flag = effect_light(&states, &around, Some(&run(game, in_the_world(), false)), [0.0; 3]).expect("a probe");
            assert_eq!(at_flag.intensity, 0.125);
            let unsampled = LitAir(SurroundingLight { intensity: None, ..around.0 });
            let default = effect_light(&states, &unsampled, Some(&run(game, in_the_world(), false)), [0.0; 3]).expect("a probe");
            assert_eq!(default.intensity, effect_probe_intensity(None));
        }
    }

    /// Lit one way by the lightmap and another by the air probes alone.
    #[derive(Debug)]
    struct AirAndLightmap {
        lightmap: SurroundingLight,
        air: SurroundingLight,
    }

    impl Surroundings for AirAndLightmap {
        fn first_hit(&self, _: [f32; 3], _: [f32; 3], _: &SurfaceTest) -> Option<SurfaceHit> {
            None
        }
        fn medium(&self, _: [f32; 3]) -> Medium {
            Medium::Air
        }
        fn current(&self, _: [f32; 3]) -> [f32; 3] {
            [0.0; 3]
        }
        fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
            [0.0; 3]
        }
        fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
            None
        }
        fn light(&self, _: [f32; 3]) -> SurroundingLight {
            self.lightmap
        }
        fn air_light(&self, _: [f32; 3]) -> SurroundingLight {
            self.air
        }
        fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
            false
        }
        fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
            None
        }
    }

    /// Halo 4 Sapien 0x1409B8622 (Halo 2 Anniversary 0x1409B6C02): an
    /// effect that is `lightprobe only sample airprobes` samples the air
    /// probes alone where it samples its own light. Control: without the
    /// flag the lightmap's sample.
    #[test]
    fn an_effect_that_only_samples_airprobes_never_reads_the_lightmap() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let states = states(game);
            let lit = |intensity| SurroundingLight { diffuse: [0.0; 3], ambient: [0.0; 3], probe: [[0.0; 4]; 10], intensity: Some(intensity), color: None };
            let around = AirAndLightmap { lightmap: lit(0.5), air: lit(0.125) };
            let light = |flags: EffectFlags| {
                effect_light(&states, &around, Some(&run_with(game, in_the_world(), flags)), [0.0; 3]).expect("a probe").intensity
            };
            assert_eq!(light(EffectFlags { airprobes_only: true, force_own_lightprobe: true, ..EffectFlags::default() }), 0.125);
            assert_eq!(light(EffectFlags::default()), 0.5, "control: the lightmap");
        }
    }
}
