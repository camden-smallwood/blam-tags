use std::sync::{Arc, OnceLock};

use blam_sim::objects::object_functions::names::FunctionsAt;
use blam_sim::render::parameter_animation::{AnimationOwner, Dx9AnimationKind, Dx9RowForm};
use blam_tags::TagFunction;
use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};

use super::*;

const LEVEL: AnimationOwner<'static> = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };

fn animation(kind: Dx9AnimationKind, period: f32, value: f32) -> Dx9Animation {
    let function = H2Function::new_constant(value);
    Dx9Animation {
        kind,
        period,
        held_input: None,
        range_input: None,
        function: Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).unwrap()),
        moves: OnceLock::new(),
    }
}

#[test]
fn a_texture_transform_moves_scales_and_turns_as_the_game_builds_it() {
    let row = |form, animations| {
        let mut rows = [[0.0; 4]; DX9_TEXTURE_ROWS];
        Dx9AnimatedRow { register: 1, form, scale: [2.0, 4.0, 8.0], animations }.apply(&mut rows, 0.0, LEVEL);
        rows[1]
    };
    let moved = vec![animation(Dx9AnimationKind::TranslationX, 0.0, 0.25), animation(Dx9AnimationKind::TranslationY, 0.0, 0.5)];
    // 0x6D8B60 leaves a translation unscaled.
    assert_eq!(row(Dx9RowForm::SimpleXform, moved.clone()), [2.0, 4.0, 0.25, 0.5]);
    assert_eq!(row(Dx9RowForm::Row1, moved.clone()), [2.0, 0.0, 0.0, 0.25]);
    assert_eq!(row(Dx9RowForm::Row2, moved), [0.0, 4.0, 0.0, 0.5]);

    let deep = vec![animation(Dx9AnimationKind::TranslationZ, 0.0, 0.5)];
    assert_eq!(row(Dx9RowForm::Row3, deep), [0.0, 0.0, 8.0, 0.5]);
    let even = vec![animation(Dx9AnimationKind::ScaleUniform, 0.0, 3.0)];
    assert_eq!(row(Dx9RowForm::Row3, even), [0.0, 0.0, 3.0, 0.0], "uniform scale reaches z");

    let turned = row(Dx9RowForm::Row1, vec![animation(Dx9AnimationKind::Rotation, 0.0, std::f32::consts::FRAC_PI_2)]);
    // A quarter turn about the middle of the map keeps the middle in place.
    assert!(turned[0].abs() < 1e-6, "{turned:?}");
    assert!((turned[1] + 2.0).abs() < 1e-6, "{turned:?}");
    assert!((turned[3] - 2.0).abs() < 1e-6, "{turned:?}");
}

#[test]
fn only_a_non_constant_function_moves() {
    assert!(!animation(Dx9AnimationKind::Value, 1.0, 0.5).moves());
    // A ramp moves: as a transform at once, as a value by more than a step
    // of the frame over its period.
    let mut identity = H2Function::new(FunctionType::Identity);
    identity.set_clamp_range(0.0, 1.0).unwrap();
    let ramp = Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &identity.to_bytes()).unwrap());
    let ramping = |kind| Dx9Animation { function: Arc::clone(&ramp), ..animation(kind, 1.0, 0.0) };
    assert!(ramping(Dx9AnimationKind::Rotation).moves());
    assert!(ramping(Dx9AnimationKind::Value).moves());
    // Asked again, the kept answer stands, and a clone keeps it.
    let value = ramping(Dx9AnimationKind::Value);
    assert!(value.moves() && value.moves());
    let cloned = value.clone();
    assert_eq!(cloned.moves.get(), value.moves.get());
    assert_eq!(cloned.moves.get(), Some(&true));
}

/// Water on a plane is `perpendicular` seen from straight above and `parallel`
/// seen along it; water without one keeps white.
#[test]
fn a_waters_tint_follows_how_squarely_it_is_seen() {
    let tint = CeWaterTint { perpendicular: [1.0, 0.5, 0.0], parallel: [0.0, 0.5, 1.0] };
    let up = [0.0, 0.0, 1.0];
    assert_eq!(tint.constant(up, [0.0, 0.0, -1.0]), [1.0, 0.5, 0.0, 0.0]);
    assert_eq!(tint.constant(up, [1.0, 0.0, 0.0]), [0.0, 0.5, 1.0, 0.0]);
    assert_eq!(tint.constant(up, [0.0, 0.0, 1.0]), [0.0, 0.5, 1.0, 0.0], "from below, as seen along it");
    assert_eq!(tint.constant([0.0; 3], [0.0, 0.0, -1.0]), [1.0, 1.0, 1.0, 0.0]);
}
