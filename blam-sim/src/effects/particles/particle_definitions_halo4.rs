//! What Halo 4's `c_particle_definition::postprocess` derives from a
//! particle tag and its bitmap, before any draw: the runtime appearance bits
//! it adds over the tag's, the sprite placement `postprocess_frame_animation`
//! builds and the custom-vertex sets from the bitmap's tight bounds. The
//! material half (which needs the material's compiled pass) is blam-render's
//! `gpu_particle::particle_block_halo4`. See `docs/h4-preview-research/particles.md`.

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapDefinition;

use crate::effects::particles::{MOST_FRAMES, plate_aspect, sprite_corner, sprite_frame};
use crate::tag_files::tag_fields::{elements, has_flag};

/// The runtime appearance bits `c_particle_definition::postprocess` (X360
/// 0x831F0A18) adds over the tag's (`particles.md` §2.4).
pub const LIGHTMAP_LIT: u32 = 0x8000;
pub const DEPTH_FADE: u32 = 0x10000;
pub const DISTORTION: u32 = 0x20000;
pub const PARTICLE_MODEL: u32 = 0x80000;
pub const OPAQUE: u32 = 0x100000;
pub const SPHERE_WARP: u32 = 0x200000;
pub const NEW_SCHOOL_FRAMES: u32 = 0x400000;
/// Main flag 0x40: the particle has no attachments.
pub const NO_ATTACHMENTS: u32 = 0x40;
/// Animation flag 4: the sprite sequence is not animated.
pub const STATIC_FRAME: u32 = 4;

/// The default corners of every custom-vertex set.
pub const UNIT_QUAD: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

/// What `postprocess_frame_animation` builds: the quad's placement, the
/// frames the vertex shader picks among, and whether they animate.
#[derive(Debug, Clone, PartialEq)]
pub struct SpritePlacement {
    pub offset_and_scale: [f32; 4],
    pub sprites: Vec<[f32; 4]>,
    pub animated: bool,
}

/// `round_half_away` of `k · f`, kept within the sequence.
fn sprite_index(count: usize, one_shot: bool, start: f32) -> usize {
    let k = if one_shot {
        count.saturating_sub(1)
    } else {
        count
    };
    if k == 0 {
        return 0;
    }
    ((k as f32 * start).round() as i64).rem_euclid(count as i64) as usize
}

pub fn sprite_placement(
    plate: Option<&BitmapDefinition>,
    first: usize,
    start: f32,
    one_shot: bool,
    changes: bool,
    center_offset: [f32; 2],
) -> SpritePlacement {
    let sequence = plate.and_then(|plate| {
        plate
            .sequences
            .get(first % plate.sequences.len().max(1))
    });
    let animated = changes && sequence.is_some_and(|sequence| sequence.sprites.len() > 1);
    let (mut rect, mut registration) = ([0.0, 1.0, 0.0, 1.0], [0.5, 0.5]);
    if let Some(sequence) = sequence
        && !sequence.sprites.is_empty()
    {
        let sprite = &sequence.sprites[sprite_index(sequence.sprites.len(), one_shot, start)];
        rect = sprite.rect();
        registration = sprite.registration_point;
    }
    let [x0, x1, y0, y1] = rect;
    // The frame list: the manual sequences first, at `first + 1`.
    let mut sprites: Vec<[f32; 4]> = plate
        .and_then(|plate| plate.gpu_frame_sequence(first))
        .map_or(&[][..], |sequence| &sequence.sprites)
        .iter()
        .take(MOST_FRAMES)
        .map(sprite_frame)
        .collect();
    if sprites.is_empty() {
        sprites.push([x0, y0, x1 - x0, y1 - y0]);
    }
    SpritePlacement {
        offset_and_scale: sprite_corner(
            rect,
            registration,
            center_offset,
            plate.map_or(1.0, plate_aspect),
        ),
        sprites,
        animated,
    }
}

/// `SetMaterialRenderState`'s custom-vertex sets from the bitmap's tight
/// bounds: twenty points across the five sets, or one set of four for all.
pub fn custom_verts(bitmap: TagStruct<'_>) -> [[[f32; 2]; 4]; 5] {
    let flag =
        |option: &str| has_flag(bitmap, "Flags", option) || has_flag(bitmap, "flags", option);
    let tight = flag("generate tight bounds");
    let black_point = flag("generate black-point tight bounds");
    let points: Vec<[f32; 2]> = elements(bitmap, "tight bounds")
        .into_iter()
        .map(|point| {
            let uv = point.read_point2d("uv");
            [uv.x, uv.y]
        })
        .collect();
    if black_point && points.len() == 20 {
        return std::array::from_fn(|set| std::array::from_fn(|corner| points[set * 4 + corner]));
    }
    if !black_point && tight && points.len() == 4 {
        return [std::array::from_fn(|corner| points[corner]); 5];
    }
    [UNIT_QUAD; 5]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_untouched_sprite_spans_minus_one_to_one() {
        let placement = sprite_placement(None, 0, 0.0, false, false, [0.0; 2]);
        assert_eq!(placement.offset_and_scale, [-1.0, -1.0, 2.0, 2.0]);
        assert_eq!(placement.sprites, vec![[0.0, 0.0, 1.0, 1.0]]);
        assert!(!placement.animated);
        // A centre offset moves the registration, so the quad shifts.
        let moved = sprite_placement(None, 0, 0.0, false, false, [0.25, 0.0]);
        assert_eq!(moved.offset_and_scale, [-1.5, -1.0, 2.0, 2.0]);
    }

    #[test]
    fn sprite_index_rounds_half_away_and_wraps() {
        assert_eq!(sprite_index(4, false, 0.0), 0);
        assert_eq!(
            sprite_index(4, false, 0.125),
            1,
            "0.5 rounds away from zero"
        );
        assert_eq!(sprite_index(4, false, 1.0), 0, "wraps");
        assert_eq!(sprite_index(4, true, 1.0), 3, "one shot stops at the last");
    }
}
