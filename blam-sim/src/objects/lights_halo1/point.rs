//! The two point lights a model of Halo CE takes, as the register rows its
//! stages read.

use crate::objects::lights_halo1::dynamic_light::CeLitLight;
use crate::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;

/// `lights_prepare_for_object_dynamic` (MCC tag_test `0x7FADA0`) for the object
/// whose bounding sphere is at `center` of radius `reach`: two of the lights
/// that reach it, scored by `find_point_lights_for_object_in_cluster`
/// (`0x7F94E0`); unused rows are 0. Chosen anew each frame.
///
/// `lights` are the ones of the object's cluster that are on, in the order the
/// game finds them, without its own of a tag that says `don't light own object`.
/// The game never sorts, so the rows come out in the order of the slots, not
/// the strongest first.
pub fn point_light_rows<'a>(lights: impl IntoIterator<Item = &'a CeLitLight>, center: [f32; 3], reach: f32) -> [[f32; 4]; CE_POINT_LIGHT_ROWS] {
    let mut slots = [None; 2];
    for light in lights {
        if let Some(score) = light.score(center, reach) {
            keep_light(&mut slots, light, score);
        }
    }
    let mut rows = [[0.0; 4]; CE_POINT_LIGHT_ROWS];
    for (place, (light, _)) in rows.as_chunks_mut::<3>().0.iter_mut().zip(slots.into_iter().flatten()) {
        *place = light.point_rows();
    }
    rows
}

/// The game's two-slot keep (`0x7F94E0`): the first two fill the slots as they
/// are found; a later one takes the place of the lowest scored, the first of
/// two alike, only when it scores strictly higher. So an earlier light keeps its
/// slot on a tie.
fn keep_light<T>(slots: &mut [Option<(T, f32)>; 2], light: T, score: f32) {
    let lowest = match &*slots {
        [None, _] => 0,
        [_, None] => 1,
        [Some((_, first)), Some((_, second))] => {
            let lowest = usize::from(second < first);
            if score > [*first, *second][lowest] {
                lowest
            } else {
                return;
            }
        }
    };
    slots[lowest] = Some((light, score));
}

#[cfg(test)]
mod tests {
    use super::keep_light;

    fn kept(scores: &[f32]) -> Vec<usize> {
        let mut slots = [None; 2];
        for (index, &score) in scores.iter().enumerate() {
            keep_light(&mut slots, index, score);
        }
        slots.into_iter().flatten().map(|(index, _)| index).collect()
    }

    #[test]
    fn slots_keep_the_order_found_not_strength() {
        // The stronger second light stays in slot 1.
        assert_eq!(kept(&[0.2, 0.9]), [0, 1]);
    }

    #[test]
    fn a_stronger_light_replaces_the_first_lowest_slot() {
        assert_eq!(kept(&[0.5, 0.3, 0.4]), [0, 2]);
        assert_eq!(kept(&[0.3, 0.3, 0.4]), [2, 1]);
    }

    #[test]
    fn a_tie_keeps_the_earlier_light() {
        assert_eq!(kept(&[0.5, 0.3, 0.3]), [0, 1]);
    }

    #[test]
    fn a_negative_score_still_competes() {
        assert_eq!(kept(&[-0.2]), [0]);
        assert_eq!(kept(&[-0.2, -0.5, -0.1]), [0, 2]);
    }

    /// The lights are chosen anew for each object every frame, from where the
    /// lamp is: brought from beside objects 0 and 1 to object 2, it lights
    /// object 2 and no longer the other two. Object 3 is out of its way
    /// throughout.
    #[test]
    fn a_moved_lamp_lights_what_it_was_brought_to() {
        use super::point_light_rows;
        use crate::objects::lights_halo1::dynamic_light::CeLitLight;

        let lamp = |position: [f32; 3]| CeLitLight {
            position,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            radius: 3.0,
            color: [1.0; 3],
            gel: None,
            gel_frame: 0.0,
            angles: [std::f32::consts::PI; 2],
        };
        let objects = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [20.0, 0.0, 0.0], [50.0, 0.0, 0.0]];
        let lit = |lamp: &CeLitLight| objects.map(|center| {
            let rows = point_light_rows([lamp], center, 1.0);
            let first = rows[0];
            assert!(rows[3..].iter().all(|row| *row == [0.0; 4]), "one lamp fills one slot");
            first[3] > 0.0 && first[..3] == lamp.position
        });
        assert_eq!(lit(&lamp([0.0; 3])), [true, true, false, false]);
        assert_eq!(lit(&lamp([18.0, 0.0, 0.0])), [false, false, true, false]);
    }
}
