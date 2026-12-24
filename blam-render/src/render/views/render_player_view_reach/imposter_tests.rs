//! Sword Slayer's instance imposters as the game draws them past their
//! transition distance (ports of the old `sword_slayer_*_imposter_hdr_and_mask`
//! probes): the level is opened with its throttles' instance lod modifier so
//! small that every instance stands in for itself ([`WorldShot::level_far`]),
//! and at the old cameras of an atlas card and of a polygon the shadow mask's
//! pass (explicit 144, `shadow_single_pass_apply`; Sapien `0x140B7233F`) leaves
//! in the HDR the imposter's albedo times `(mask.r + mask.a) / 2`. Without the
//! Reach kit or a GPU every test skips.

use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;

use crate::harness::world_shot::WorldShot;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_stages::{ClearValues, StageDesc, TargetRef, TargetSet};
use crate::render::views::render_view_frame::{ViewFrame, ViewInput};

const SWORD_SLAYER: &str = r"levels\multi\20_sword_slayer\20_sword_slayer";
const SIZE: [u32; 2] = [384, 216];

/// The throttle's factor on every transition distance: far below any camera
/// of the level.
const FAR: f32 = 0.001;

/// Pixels the imposters must cover for a check to count.
const LEAST_COVERED: usize = 500;

/// Before `0x140B7233F` writes the HDR the albedo is sRGB bytes and the mask
/// bytes; the HDR is half floats or, packed, six bits of mantissa.
fn near(found: f32, wanted: f32) -> bool {
    (found - wanted).abs() <= 0.03 * wanted.abs() + 0.004
}

fn camera([x, y, z]: [f32; 3], yaw: f32, pitch: f32) -> FlyingCamera {
    FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..FlyingCamera::default() }
}

/// The frame up to the shadow mask's pass onto the single pass, and nothing
/// after it: the HDR is what that pass left. The picture, which every frame
/// must leave written and which the stages taken out would have drawn, is
/// cleared last. The light meter's target goes with the meter's stage, as a
/// still leaves it out (`main::screenshot::for_still`): a frame that declares
/// it must leave it written, and a frame that fails its graph draws nothing.
fn up_to_the_mask(frame: &mut ViewFrame) {
    let at = frame.stages.stages.iter().position(|stage| stage.id == StageId::SinglePassMask).expect("the single pass mask");
    frame.stages.stages.truncate(at + 1);
    frame.stages.targets.retain(|target| target.id != TargetId::Exposure);
    frame.stages.stages.push(StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], ..TargetSet::default() },
        clear: Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() }),
        ..StageDesc::clear(StageId::Clear)
    });
}

/// The pixels whose albedo the instance imposters' stage changes.
fn covered(shot: &mut WorldShot, input: &ViewInput) -> (Vec<usize>, Vec<f32>) {
    let albedo = shot.target_changed(input, TargetId::Albedo, up_to_the_mask);
    let bare = shot.target_changed(input, TargetId::Albedo, |frame| {
        up_to_the_mask(frame);
        frame.stages.stages.retain(|stage| stage.id != StageId::Imposters);
    });
    let pixels = (SIZE[0] * SIZE[1]) as usize;
    let channels = albedo.len() / pixels;
    let changed: Vec<usize> = (0..pixels)
        .filter(|&pixel| (0..channels).any(|at| (albedo[pixel * channels + at] - bare[pixel * channels + at]).abs() > 1.0 / 512.0))
        .collect();
    (changed, albedo)
}

fn check(name: &str, eye: FlyingCamera) {
    let Some(mut shot) = WorldShot::level_far(GameId::HaloReach, SWORD_SLAYER, Some(BspSelection::ZoneSet(0)), FAR) else { return };
    let input = shot.input(eye.view(&CameraRules::REACH, SIZE));
    assert!(shot.frame(&input).stages.stages.iter().any(|stage| stage.id == StageId::Imposters), "{name}: the imposters draw");
    let (imposters, albedo) = covered(&mut shot, &input);
    assert!(imposters.len() >= LEAST_COVERED, "{name}: the imposters cover {} pixels", imposters.len());
    let mask = shot.target_changed(&input, TargetId::ShadowMask, up_to_the_mask);
    let drawn = shot.draw_changed(&input, up_to_the_mask);
    assert!(drawn.stats.errors.is_empty(), "{name}: the frame up to the mask draws: {:?}", drawn.stats.errors);
    let hdr = drawn.hdr.expect("Reach draws to an HDR target");
    let pixels = (SIZE[0] * SIZE[1]) as usize;
    let (albedo_channels, mask_channels, hdr_channels) = (albedo.len() / pixels, mask.len() / pixels, hdr.len() / pixels);
    assert_eq!((albedo_channels, mask_channels), (4, 4), "{name}: RGBA albedo and mask");
    let mut wrong = Vec::new();
    for &pixel in &imposters {
        let shade = (mask[pixel * 4] + mask[pixel * 4 + 3]) / 2.0;
        for channel in 0..3 {
            let wanted = albedo[pixel * 4 + channel] * shade;
            let found = hdr[pixel * hdr_channels + channel];
            if !near(found, wanted) {
                wrong.push((pixel, channel, found, wanted));
            }
        }
    }
    assert!(wrong.is_empty(), "{name}: {} of {} pixels are not albedo x (r + a) / 2, first {:?}", wrong.len(), imposters.len(), &wrong[..wrong.len().min(8)]);

    // The control: from the same camera, the level as the kit has it draws
    // the instances there, and its imposters cover less.
    let Some(mut near_shot) = WorldShot::level(GameId::HaloReach, SWORD_SLAYER, Some(BspSelection::ZoneSet(0))) else { return };
    let input = near_shot.input(eye.view(&CameraRules::REACH, SIZE));
    let (unforced, _) = covered(&mut near_shot, &input);
    assert!(unforced.len() < imposters.len(), "{name}: forced {} pixels, as the kit has it {}", imposters.len(), unforced.len());
}

/// The old card probe's camera, on BSP 0's placement 266.
#[test]
fn sword_slayer_card_imposters_take_the_shadow_mask() {
    check("card", camera([-123.59895, 47.514202, 26.433512], -1.5708796, -6.843_239_3e-9));
}

/// The old polygon probe's camera, on BSP 0's placement 1631. The pitch stays
/// just below the pole, where the view's basis would turn over.
#[test]
fn sword_slayer_polygon_imposters_take_the_shadow_mask() {
    check("polygon", camera([-128.52466, 45.030823, 23.738752], 0.0, std::f32::consts::FRAC_PI_2.next_down()));
}
