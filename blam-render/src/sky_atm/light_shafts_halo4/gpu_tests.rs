use super::*;
use crate::harness::world_shot::WorldShot;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;

#[test]
fn the_shaft_ramp_uses_the_same_finite_projection_as_the_scene() {
    for rules in [CameraRules::HALO4, CameraRules::H2A] {
        let camera = FlyingCamera::default();
        let view = camera.view(&rules, [73, 91]);
        let far = rules.far.expect("finite game camera");
        assert!((depth_ahead(&view, rules.near) - 1.0).abs() < 1e-6);
        assert!(depth_ahead(&view, far).abs() < 1e-8);
        let depth = depth_ahead(&view, 512.0);
        let [a, b, c, d] = view.depth_to_distance();
        assert!(((a + depth * b) / (c + depth * d) - 512.0).abs() < 0.001);
        let uv = sun_uv(&view, view.forward).expect("straight ahead");
        assert!(uv.into_iter().all(|axis| (axis - 0.5).abs() < 1e-6));
        assert_eq!(sun_uv(&view, view.forward.map(|axis| -axis)), None);
    }
}

#[test]
fn zanzibar_shafts_run_only_in_the_view_that_faces_the_sun() {
    let Some(mut shot) = WorldShot::level(GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar", None) else { return };
    let mut camera = FlyingCamera {
        position: blam_tags::math::RealPoint3d { x: -16.26, y: -4.86, z: 6.37 },
        ..shot.opening_camera()
    };
    // The fog light, as seen by the outdoor camera on Zanzibar.
    let eye = [-16.26, -4.86, 6.37];
    let sun = [-0.629, 0.698, 0.342];
    let size = [97, 65];
    camera.face(std::array::from_fn(|i| eye[i] + sun[i]), CameraRules::H2A.pitch_limit);
    let toward = shot.input(camera.view(&CameraRules::H2A, size));
    let lit = shot.frame(&toward);
    assert!(lit.game.halo4().is_some_and(|view| view.shafts.is_some()));
    camera.face(std::array::from_fn(|i| eye[i] - sun[i]), CameraRules::H2A.pitch_limit);
    let away = shot.input(camera.view(&CameraRules::H2A, size));
    let dark = shot.frame(&away);
    assert!(dark.game.halo4().is_some_and(|view| view.shafts.is_none()));
    let ids = [StageId::LightShaftsExtract, StageId::LightShaftsDown, StageId::LightShaftsMarch];
    assert_eq!(lit.stages.stages.iter().filter_map(|stage| ids.contains(&stage.id).then_some(stage.id)).collect::<Vec<_>>(), ids);
    assert!(dark.stages.stages.iter().all(|stage| !ids.contains(&stage.id)));
    let adds_shafts = |frame: &crate::render::views::render_view_frame::ViewFrame| {
        frame.stages.stages.iter().any(|stage| stage.id == StageId::BloomAdd && stage.reads.iter().any(|(target, _)| *target == RESULT))
    };
    assert!(adds_shafts(&lit));
    assert!(!adds_shafts(&dark));
    let mut hidden = shot.input(toward.view);
    hidden.layers.set(Layer::Fog, false);
    assert!(shot.frame(&hidden).stages.stages.iter().all(|stage| !ids.contains(&stage.id)));
    hidden.layers.set(Layer::Fog, true);
    hidden.layers.set(Layer::Flares, false);
    let no_flares = shot.frame(&hidden);
    assert!(no_flares.stages.stages.iter().all(|stage| !ids.contains(&stage.id)));
    assert!(!adds_shafts(&no_flares));

    let pixels = shot.target(&toward, TargetId::LightShafts);
    let [w, h] = TargetSize::Divided(4).at(size);
    assert_eq!(pixels.len(), (w * h * 4) as usize);
    assert!(pixels.iter().all(|value| (0.0..=1.0).contains(value)));
    assert!(pixels.as_chunks::<4>().0.iter().any(|rgba| rgba[..3].iter().any(|value| *value > 0.0)));
}
