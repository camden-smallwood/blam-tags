//! Antenna link layout, the Halo 3 curve, Reach's sprite width and the sprite
//! trim each game takes.

use super::*;
use crate::objects::object_attachments::{CarriedSource, Scales};
use crate::objects::object_definitions::AttachmentPolicy;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::{Follow, MarkerAt};

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
}

#[test]
fn a_link_keeps_its_offset_along_plus_z() {
    assert!(close(aimed([0.1, 0.2, 0.3], [0.0, 0.0, 2.0]), [0.1, 0.2, 0.3]));
}

#[test]
fn a_link_pointed_straight_down_turns_about_the_games_fallback_axis() {
    assert!(close(aimed([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]));
    assert!(close(aimed([0.0, 1.0, 0.0], [0.0, 0.0, -1.0]), [0.0, 1.0, 0.0]));
}

fn curve_points(curve: &AntennaCurve, origin: [f32; 3], end: [f32; 3], at: &[f32]) -> Vec<[f32; 3]> {
    let mut points = Vec::new();
    curve.points(origin, [0.0, 0.0, 1.0], end, at.iter().copied(), &mut points);
    points
}

#[test]
fn a_halo_3_antenna_rests_along_its_marker_with_links_as_the_curve_spaces_them() {
    let curve = AntennaCurve { total_length: 0.25, point_of_bend: 0.1, starting_bend: 0.3, ending_bend: 0.2 };
    let end = curve.rest([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let points = curve_points(&curve, [1.0, 0.0, 0.0], end, &[0.05, 0.11, 1.0]);
    assert_eq!(points[0], [1.0, 0.0, 0.0]);
    assert!(points.iter().all(|point| point[0] == 1.0 && point[1] == 0.0));
    assert!((points[3][2] - 0.25).abs() < 1e-6);
    // Faster off the marker than a straight line through the tag's `t`.
    assert!((points[1][2] - 0.05 * 0.25).abs() > 0.001, "{points:?}");
    assert!((points[1][2] - 0.015243).abs() < 0.00001, "{points:?}");
}

const CURVE: AntennaCurve = AntennaCurve { total_length: 0.4, point_of_bend: 0.1, starting_bend: 0.3, ending_bend: 0.2 };

/// The Reach warthog's antenna, sequence 0's sprite on each of two vertices;
/// `None` is a sprite without pixels, as the build leaves it.
fn reach_antenna(widths: [Option<f32>; 2]) -> AntennaDefinition {
    let vertex = |hermite_t: f32, width: Option<f32>| AntennaVertex {
        image: 0,
        strength: 0.0,
        offset: [0.0; 3],
        color: [0.102, 0.102, 0.102, 1.0],
        rect: if width.is_some() { [0.46875, 0.921875, 0.4375, 0.625] } else { [0.0; 4] },
        registration: if width.is_some() { [0.03125, 0.09375] } else { [0.0; 2] },
        scale: 0.0,
        covered: if width.is_some() { 49.5 / 128.0 } else { 0.0 },
        hermite_t,
        width,
    };
    AntennaDefinition {
        tag: TagReference::default(),
        marker: String::new(),
        bitmap: None,
        vertices: vec![vertex(0.5, widths[0]), vertex(1.0, widths[1])],
        curve: Some(CURVE),
        spring: Some(AntennaSpring { strength: 0.1, length: 0.4, physics: None }),
        fade_pixels: 100.0,
        shader: None,
        classic: false, speartest: None,
        chained: false,
        total_length: 0.4,
        constants: PhysicsConstants::of(GameId::HaloReach),
    }
}

/// Links that move on their own, as Halo 2's.
pub(super) fn halo2_antenna() -> AntennaDefinition {
    let mut antenna = reach_antenna([None, None]);
    for vertex in &mut antenna.vertices {
        vertex.offset = [0.0, 0.0, 0.2];
    }
    antenna.curve = None;
    antenna.chained = true;
    antenna.constants = PhysicsConstants::of(GameId::Halo2);
    antenna
}

/// The same links with Halo 3's sizing: no `texel to world width scale`.
fn halo3_antenna() -> AntennaDefinition {
    let mut antenna = reach_antenna([Some(1.0); 2]);
    for vertex in &mut antenna.vertices {
        vertex.width = None;
    }
    antenna.spring = None;
    antenna.constants = PhysicsConstants::of(GameId::Halo3);
    antenna
}

/// Looking at the antenna from +X, a little above.
const SIDE_VIEW: ViewFrame = ViewFrame {
    eye: [2.0, 0.0, 0.2],
    forward: [-1.0, 0.0, 0.0],
    right: [0.0, -1.0, 0.0],
    up: [0.0, 0.0, 1.0],
};

fn quads(antenna: &AntennaDefinition, tip: Option<[f32; 3]>) -> Vec<VolumeQuad> {
    let curve = antenna.curve.unwrap();
    let end = tip.unwrap_or_else(|| curve.rest([0.0; 3], [0.0, 0.0, 1.0]));
    let at: Vec<f32> = antenna.vertices.iter().map(|vertex| vertex.hermite_t).collect();
    let points = curve_points(&curve, [0.0; 3], end, &at);
    let mut out = Vec::new();
    antenna.quads(&points, &SIDE_VIEW, &mut out);
    out
}

fn between(a: ([f32; 3], [f32; 2]), b: ([f32; 3], [f32; 2])) -> [f32; 3] {
    minus(a.0, b.0)
}

/// Reach's sprite is as wide as its `texel to world width scale` times the
/// bitmap's width, across the ray from the eye, added; Halo 3's is as wide
/// as the link's length scales it, across the view's forward, taken away.
#[test]
fn a_reach_antenna_is_as_wide_as_its_texel_scale_across_the_eyes_ray() {
    let width = 0.0006 * 128.0;
    let reach = reach_antenna([Some(width); 2]);
    let quads_reach = quads(&reach, None);
    assert_eq!(quads_reach.len(), 2);
    let [right_top, right_bottom, left_top, left_bottom] = quads_reach[1].corners;
    let across = between(right_top, right_bottom);
    assert!((vector_length(across) - (0.625 - 0.4375) * width).abs() < 1e-6, "{across:?}");
    assert!(across[1] > 0.0 && across[0].abs() < 1e-6, "top toward +Y, cross(start - eye, link): {across:?}");
    assert_eq!(between(left_top, left_bottom), across);
    assert_eq!(quads_reach[1].color, [0.102, 0.102, 0.102, 1.0], "the tag's color as it is");
    // Along the link from p(0.5) to the tip, its length over the pixels.
    let ends = curve_points(&CURVE, [0.0; 3], CURVE.rest([0.0; 3], [0.0, 0.0, 1.0]), &[0.5, 1.0]);
    let link = vector_length(minus(ends[2], ends[1]));
    let along = between(right_top, left_top);
    assert!((vector_length(along) - (0.921875 - 0.46875) * link * 128.0 / 49.5).abs() < 1e-5, "{along:?}");

    let halo3 = quads(&halo3_antenna(), None);
    let [_, right_bottom, _, right_top] = halo3[1].corners;
    let h3_across = between(right_top, right_bottom);
    assert!((vector_length(h3_across) - (0.625 - 0.4375) * link * 128.0 / 49.5).abs() < 1e-5, "{h3_across:?}");
    assert!(h3_across[1] < 0.0, "Halo 3 takes its side away: {h3_across:?}");
}

/// The curve runs to where the spring has the far end, and a sprite with no
/// pixels is left out while the next still starts where it ended.
#[test]
fn a_reach_antenna_bends_to_its_tip_and_skips_a_sprite_without_pixels() {
    let tip = [0.1, 0.0, 0.387];
    let points = curve_points(&CURVE, [0.0; 3], tip, &[0.5, 1.0]);
    assert_eq!(points[2], tip);
    let width = 0.0006 * 128.0;
    let resting = quads(&reach_antenna([Some(width); 2]), None);
    let sprung = quads(&reach_antenna([Some(width); 2]), Some(tip));
    assert_ne!(resting[1].corners, sprung[1].corners);
    let skipped = quads(&reach_antenna([None, Some(width)]), None);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].corners, resting[1].corners);
}

pub(super) fn carried(definition: Arc<AntennaDefinition>, object: u32) -> Carried<AntennaDefinition> {
    Carried {
        definition,
        at: MarkerAt { object: ObjectIndex(object), marker: None, node: 0, local: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], follow: Follow::Node },
        scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
        change_color: None,
        source: CarriedSource::Widget { index: 0 },
        policy: AttachmentPolicy::default(),
    }
}

fn shown_run(definition: AntennaDefinition) -> AntennaRun {
    let mut posed = PosedWidget::new(carried(Arc::new(definition), 0));
    posed.shown = true;
    AntennaRun { posed, chain: Default::default(), tip: None, sleep: Default::default(), points: Vec::new() }
}

#[test]
fn a_spring_antenna_keeps_the_view_drawing_and_a_stiff_one_does_not() {
    let mut world = AntennaWorld::default();
    world.runs.insert(PartKey { run: 0, slot: 0 }, shown_run(reach_antenna([None, None])));
    assert!(world.moves());
    let mut stiff = AntennaWorld::default();
    stiff.runs.insert(PartKey { run: 0, slot: 0 }, shown_run(halo3_antenna()));
    assert!(!stiff.moves());
}

/// With `BLAM_TEST_HREK`: the warthog antenna's sprite is 128 texels wide,
/// and Reach takes half a pixel off its 58 where the others take one.
#[test]
fn kit_reach_takes_half_a_pixel_off_an_antenna_sprite() {
    let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let bitmap = tags
        .runtime::<BitmapHeader>((b"bitm", r"objects\vehicles\human\warthog\bitmaps\antenna"), &())
        .unwrap();
    let reach = antenna_sprite(&bitmap, 0, antenna_reach::REACH_ANTENNA_TRIM, PastEnd::Last).unwrap();
    assert_eq!(reach.width, 128.0);
    assert!((reach.covered * reach.width - 49.5).abs() < 1e-4, "{reach:?}");
    let others = antenna_sprite(&bitmap, 0, ANTENNA_TRIM, PastEnd::Last).unwrap();
    assert!((others.covered * others.width - 49.0).abs() < 1e-4, "{others:?}");
}

/// With `BLAM_TEST_HCEEK`: an antenna takes its sequence's first sprite and
/// takes the stored spacing (4) off both sides and one pixel more.
#[test]
fn ce_antenna_takes_its_sequences_first_sprite_less_spacing() {
    let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let icons = tags
        .runtime::<BitmapHeader>((b"bitm", r"ui\hud\bitmaps\combined\hud_msg_icons"), &())
        .unwrap();
    let second_page = antenna_sprite(&icons, 7, ANTENNA_TRIM, PastEnd::Wrap).unwrap();
    assert_eq!(second_page.index, 1);
    assert_eq!(second_page.width, 512.0);
    assert_eq!(second_page.rect, [0.0, 0.738_281_25, 0.0, 0.324_218_75]);
    assert_eq!(second_page.registration, [0.369_140_63, 0.212_890_63]);
    assert_eq!(second_page.covered, (378.0 - 8.0 - 1.0) / 512.0);
    let narrow = antenna_sprite(&icons, 3, ANTENNA_TRIM, PastEnd::Wrap).unwrap();
    assert_eq!(narrow.index, 0);
    assert_eq!(narrow.covered, (93.0 - 8.0 - 1.0) / 512.0);
    assert!(antenna_sprite(&icons, 25, ANTENNA_TRIM, PastEnd::Wrap).is_none());
}
