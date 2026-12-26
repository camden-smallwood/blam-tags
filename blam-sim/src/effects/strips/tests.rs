//! What a beam's and a contrail's looks make of the tag, and the helpers the
//! strip tests share.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{OpenTags, TagFieldData, TagFile};

use super::load::{
    BEAM_SCROLL_PERIOD, CONTRAIL_SCROLL_PERIOD, ContrailDefinition, StripDefinition, StripLook, StripProperty, StripShape,
};
use crate::effects::particles::shader::SpriteShader;
use crate::effects::sort_bias::SortBias;
use crate::effects::trail_world::TrailDefinition;
use crate::tag_files::Tags;
use crate::tag_files::test_kits::{self, open_document};

pub(super) fn constant(value: f32) -> StripProperty {
    StripProperty::fixed(value).unwrap()
}

/// A contrail of constants, at `rate` profiles a second, each living
/// `lifespan` seconds.
pub(super) fn contrail(rate: f32, lifespan: f32) -> ContrailDefinition {
    ContrailDefinition {
        emission_rate: constant(rate),
        lifespan: constant(lifespan),
        acceleration: constant(0.0),
        size: constant(1.0),
        offset: constant(0.0),
        rotation: constant(0.0),
        color: constant(1.0),
        alpha: constant(1.0),
        secondary_alpha: constant(1.0),
        black_point: constant(0.0),
        palette: constant(0.0),
        intensity: constant(1.0),
        tint_from_lightmap: false,
        opacity_from_a: false,
        random_u: false,
        random_v: false,
    }
}

/// Halo 3's look of a ribbon, with `origin_fade`.
pub(super) fn look(origin_fade: Option<[f32; 2]>) -> StripLook {
    StripLook {
        shape: StripShape::Ribbon,
        double_sided: true,
        tiling: [1.0; 2],
        scroll: [0.0; 2],
        origin_fade,
        edge_fade: None,
        angle_fade: None,
        sort: SortBias::default(),
        own_terms: false,
        shader: Arc::new(SpriteShader::blank()),
    }
}

/// Reach's.
pub(super) fn reach_look(origin_fade: Option<[f32; 2]>) -> StripLook {
    StripLook { own_terms: true, ..look(origin_fade) }
}

/// Reach's beams scroll on a minute's clock and its contrails on 131
/// seconds' (`0x830000` 1/65536 seconds); Halo 3's run on.
#[test]
fn reach_strips_scroll_on_a_clock_that_wraps() {
    assert_eq!(CONTRAIL_SCROLL_PERIOD, 131.0);
    assert_eq!(reach_look(None).scroll_time(BEAM_SCROLL_PERIOD, 61.5), 1.5);
    assert_eq!(reach_look(None).scroll_time(CONTRAIL_SCROLL_PERIOD, 132.0), 1.0);
    assert_eq!(look(None).scroll_time(BEAM_SCROLL_PERIOD, 61.5), 61.5, "Halo 3's runs on");
}

/// Every strip of the tag `path` of `group`, as the load step leaves them.
fn strips_of(tags: &Tags, group: [u8; 4], path: &str) -> Vec<StripDefinition> {
    let group = &group;
    let first = tags.runtime::<TrailDefinition>((group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    TrailDefinition::elements(&first)
        .map(|trail| match &**trail {
            TrailDefinition::Strip(strip) => strip.clone(),
            TrailDefinition::Classic(_) | TrailDefinition::Halo2Beam(_) => panic!("{path}: not a strip"),
        })
        .collect()
}

/// The load step's origin fade: Reach's beams fade with a range alone
/// (`cex_beaver_creek`'s `laser_emitter`, range 20 and no cutoff); its
/// contrails, and Halo 3's beams, want a cutoff (a Halo 3 beam with a range
/// of 1 and no cutoff, and Reach's `missile_trail` with its cutoff taken
/// away); a cutoff alone is a step (`frigate_ejecta`, cutoff 1 and no range).
#[test]
fn reach_beams_fade_with_a_range_or_a_cutoff_and_contrails_with_a_cutoff() {
    let open = OpenTags::default();
    if let Some(kit) = test_kits::kit_in(GameId::HaloReach, &open) {
        let tags = kit.tags();
        let laser = strips_of(&tags, *b"beam", r"levels\dlc\cex_beaver_creek\fx\laser_emitter");
        assert_eq!(laser[0].look.origin_fade, Some([0.05, 0.0]), "a range and no cutoff");
        let ejecta = strips_of(&tags, *b"cntl", r"cinematics\035lc_blackship_reveal\fx\020\frigate_ejecta");
        assert_eq!(ejecta[0].look.origin_fade, Some([f32::INFINITY, 1.0]), "a cutoff alone is a step");
        let trail = r"cinematics\050lb_reunited\fx\missile_trail";
        assert_eq!(strips_of(&tags, *b"cntl", trail)[0].look.origin_fade, Some([0.5, 0.5]), "range 2, cutoff 0.5");
        let mut uncut = TagFile::clone(&tags.raw((b"cntl", trail)).unwrap().tag);
        uncut.root_mut().field_path_mut("contrails[0]/origin fade cutoff").unwrap().set(TagFieldData::Real(0.0)).unwrap();
        open_document(&kit, &open, *b"cntl", trail, uncut);
        assert_eq!(strips_of(&kit.tags(), *b"cntl", trail)[0].look.origin_fade, None, "a contrail's range alone does nothing");
    }
    if let Some(kit) = test_kits::kit(GameId::Halo3) {
        let firing = strips_of(&kit.tags(), *b"beam", r"fx\cinematics\120lb_johnson\04\shot_3\firing");
        assert_eq!(firing.len(), 2);
        assert_eq!(firing[1].look.origin_fade, None, "Halo 3's beam with a range of 1 and no cutoff");
    }
}

/// With `BLAM_TEST_HREK`: the focus rifle's beams read Reach's own terms, and
/// its pulse's angle fade (20 and 45 degrees) in radians; a contrail's sort bias
/// of 3 steps is 0.15.
#[test]
fn kit_reach_focus_rifle_beams_take_an_angle_fade() {
    let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let beams = strips_of(&tags, *b"beam", r"objects\weapons\rifle\focus_rifle\fx\projectile_3p");
    assert_eq!(beams.len(), 4);
    assert!(beams.iter().all(|beam| beam.look.own_terms));
    let [range, begin] = beams[3].look.angle_fade.expect("the pulse's angle fade");
    assert!((range - 20f32.to_radians()).abs() < 1e-6 && (begin - 45f32.to_radians()).abs() < 1e-6);
    assert!(beams[0].look.angle_fade.is_none());
    let trail = strips_of(&tags, *b"cntl", r"cinematics\050lb_reunited\fx\missile_trail");
    assert!((trail[0].look.sort.offset() - 0.15).abs() < 1e-6, "3 steps of 0.05: {:?}", trail[0].look.sort);
}

/// With `BLAM_TEST_H3EK`: Halo 3's beams have no sort bias and no angle fade.
#[test]
fn kit_halo_3_beams_keep_their_own_look() {
    let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
    let beams = strips_of(&kit.tags(), *b"beam", r"objects\equipment\autoturret\fx\projectile");
    assert!(!beams.is_empty());
    for beam in &beams {
        assert!(!beam.look.own_terms && beam.look.angle_fade.is_none());
        assert_eq!(beam.look.sort, SortBias::default());
    }
}
