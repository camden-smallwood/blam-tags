use super::*;
use crate::harness::world_shot::WorldShot;
use crate::render::render_stages::StageKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_tags::game::GameId;

#[test]
fn the_screen_fog_variants_follow_the_sample_and_its_bias() {
    let mut constants = Halo4ScreenFogConstants { fog_type: -1, ..Default::default() };
    assert_eq!(fog_entries(&constants, false), None);
    constants.fog_type = 5;
    assert_eq!(fog_entries(&constants, false), Some((TABLE_ENTRIES[1], APPLY_ENTRIES[1])));
    assert_eq!(fog_entries(&constants, true), Some((TABLE_ENTRIES[3], APPLY_ENTRIES[1])));
    constants.fog_type = 0;
    assert_eq!(fog_entries(&constants, true), Some((TABLE_ENTRIES[2], APPLY_ENTRIES[0])));

    let mut view = FlyingCamera::default().view(&CameraRules::HALO4, [32, 32]);
    // Projection bounds are (2,2); at bias -15 the ray's view depth is 5.
    view.projection = [[0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0625, -1.0], [0.0, 0.0, 1.5625, 0.0]];
    let fog = H4ScreenFog { row: 7 };
    let gated = fog.apply_stage(&view, APPLY_ENTRIES[0], -15.0);
    assert_eq!(gated.targets.depth, Some(TargetRef::Depth));
    assert!(gated.depth_read_only);
    let StageKind::Draw(draw) = gated.kind else { panic!("fog draw") };
    let values = &draw.overrides.as_ref().expect("screen fog constants").values;
    assert!(values.contains(&(None, "vs_near_fog_projected_depth", OverrideValue::Vec4([0.25; 4]))));
    let inverse = values.iter().find_map(|(_, name, value)| match (*name, value) {
        ("ps_view_transform_inverse", OverrideValue::Matrix(rows)) => Some(rows),
        _ => None,
    }).expect("inverse view-projection");
    let world = [1.0, 2.0, 3.0, 1.0];
    let clip = mat_vec(&view.view_projection(), world);
    // The translated shader transposes the uniform, then multiplies by clip.
    for (row, expected) in inverse.as_chunks::<4>().0.iter().zip(world) {
        let actual = row.iter().zip(clip).map(|(a, b)| a * b).sum::<f32>();
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
    assert_eq!(fog.apply_stage(&view, APPLY_ENTRIES[0], 15.0).targets.depth, None);
}

#[test]
fn halo4_screen_fog_resolves_after_another_pane_is_prepared() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla", None) else { return };
    let camera = shot.opening_camera();
    let first = shot.input(camera.view(&CameraRules::HALO4, [96, 64]));
    let mut second_camera = camera;
    second_camera.look(0.45, 0.1);
    let second = shot.input(second_camera.view(&CameraRules::HALO4, [73, 91]));
    let packet = shot.frame(&first);
    let second = shot.frame(&second);

    let fog = |frame: &crate::render::views::render_view_frame::ViewFrame| {
        let stage = frame.stages.stages.iter().find(|stage| stage.id == StageId::ScreenFog).expect("Valhalla screen fog");
        let StageKind::Draw(draw) = &stage.kind else { panic!("screen fog draw") };
        Arc::clone(draw.overrides.as_ref().expect("view-local fog constants"))
    };
    assert_ne!(fog(&packet).values, fog(&second).values);
    let picture = shot.draw(&first);
    assert!(picture.stats.errors.is_empty(), "{:?}", picture.stats.errors);
    assert_eq!(fog(&packet).values, fog(&picture.frame).values);
}
