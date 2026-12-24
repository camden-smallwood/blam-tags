//! What Halo 4's `c_particle_definition::postprocess` derives from a
//! particle tag and its bitmap, before any draw: the runtime appearance bits
//! it adds over the tag's, the sprite placement `postprocess_frame_animation`
//! builds and the custom-vertex sets from the bitmap's tight bounds.

use std::sync::Arc;

use blam_tags::ParticleModelStrip;
use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::particles::look::{plate_aspect, sprite_corner, sprite_frame};
use crate::effects::particles::rules::MOST_FRAMES;
use crate::effects::particles::shader::SpriteShader;
use crate::render_methods::render_method_types::Gen3Value;
use crate::render_methods::surface_shader::SurfaceShader;

/// The runtime appearance bits `c_particle_definition::postprocess` (X360
/// 0x831F0A18) adds over the tag's.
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

/// The data read by the native particle material, independent of its GPU buffers.
#[derive(Debug, Clone)]
pub struct Halo4ParticleLook {
    pub flags: [u32; 3],
    pub billboard: u32,
    pub sprite: [f32; 4],
    pub sprites: Vec<[f32; 4]>,
    pub custom_verts: [[[f32; 2]; 4]; 5],
    pub tint_factor: f32,
    pub model: Option<Arc<ParticleModelStrip>>,
}

impl Halo4ParticleLook {
    pub(super) fn read(
        root: TagStruct<'_>,
        shader: &SpriteShader,
        placement: SpritePlacement,
        bitmap: Option<TagStruct<'_>>,
        model: Option<Arc<ParticleModelStrip>>,
    ) -> Option<Self> {
        let SurfaceShader::Material(material) = &shader.material else { return None };
        let number = |name, default| match material.parameter(name).map(|parameter| &parameter.value) {
            Some(Gen3Value::Floats([value, ..])) => *value,
            Some(Gen3Value::Integer(value)) => *value as f32,
            Some(Gen3Value::FloatArray(_)) | None => default,
        };
        let mut main = root.int("main flags") as u32;
        if root.elements("attachments").is_empty() {
            main |= NO_ATTACHMENTS;
        }
        let mut appearance = root.int("appearance flags") as u32 & 0x3FFF;
        let mut animation = root.int("animation flags") as u32;
        for (flag, on) in [
            (LIGHTMAP_LIT, number("LightingPerParticle", 0.0) != 0.0 || number("LightingSmooth", 0.0) != 0.0),
            (DEPTH_FADE, number("DepthFadeRange", 0.5) >= 0.025),
            (DISTORTION, shader.distortion.is_some()),
            (PARTICLE_MODEL, model.is_some()),
            (OPAQUE, shader.blend == AlphaBlendMode::Opaque),
            (SPHERE_WARP, number("SphereWarpStrength", 0.0) > 0.01),
            (NEW_SCHOOL_FRAMES, number("NewSchoolFrameIndex", 0.0) != 0.0),
        ] {
            if on {
                appearance |= flag;
            }
        }
        if !placement.animated {
            animation |= STATIC_FRAME;
        }
        let mirrors = root.has_flag("appearance flags", "random u mirror") || root.has_flag("appearance flags", "random v mirror");
        let bounded = !mirrors && matches!(shader.blend, AlphaBlendMode::Additive | AlphaBlendMode::AlphaBlend | AlphaBlendMode::AddSrcTimesSrcAlpha);
        Some(Self {
            flags: [main, appearance, animation],
            billboard: root.int("particle billboard style").max(0) as u32,
            sprite: placement.offset_and_scale,
            sprites: placement.sprites,
            custom_verts: bitmap.filter(|_| bounded).map_or([UNIT_QUAD; 5], custom_verts),
            tint_factor: root.int("tint factor") as f32,
            model,
        })
    }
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
    plate: Option<&BitmapHeader>,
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
    let tight = bitmap.has_flag("Flags", "generate tight bounds");
    let black_point = bitmap.has_flag("Flags", "generate black-point tight bounds");
    let points: Vec<[f32; 2]> = bitmap
        .elements("tight bounds")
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

    /// With `BLAM_TEST_H4EK`: the sprint pickup's icon. Its tag sets no flag
    /// and lists no attachment, so the runtime words are no attachments
    /// (main 0x40), depth fade alone among the appearance bits, and a static
    /// frame; it draws the whole sprite, `add_src_times_srcalpha`, screen
    /// facing, and the unit quad for every custom set, as its bitmap has no
    /// tight bounds.
    #[test]
    fn the_equipment_icon_reads_its_draw() {
        use crate::effects::particles::look::ParticleLook;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let look = tags.runtime::<ParticleLook>((b"prt3", r"objects\equipment\sprint\fx\particles\equipment_icon"), &())
            .expect("the equipment icon reads");
        let native = look.halo4.as_ref().expect("Halo 4's own draw");
        assert_eq!(native.flags, [NO_ATTACHMENTS, DEPTH_FADE, STATIC_FRAME]);
        assert_eq!(native.flags[1] & LIGHTMAP_LIT, 0);
        assert_eq!(look.shader.blend, AlphaBlendMode::AddSrcTimesSrcAlpha);
        assert_eq!(native.sprite, [-1.0, -1.0, 2.0, 2.0]);
        assert_eq!(native.sprites, vec![[0.0, 0.0, 1.0, 1.0]]);
        assert_eq!(native.custom_verts, [UNIT_QUAD; 5]);
        assert_eq!(native.billboard, 0);
    }

    fn close(left: [f32; 4], right: [f32; 4]) -> bool {
        left.iter().zip(right).all(|(left, right)| (left - right).abs() < 1e-5)
    }

    /// A sprite as a frame keeps it: left, top, width and height.
    fn frame([left, right, top, bottom]: [f32; 4]) -> [f32; 4] {
        [left, top, right - left, bottom - top]
    }

    /// With `BLAM_TEST_H4EK`: Halo 4's placement is the starting sprite's
    /// quad, moved by the centre offset, with the frames of the sequence after
    /// it (the manual sequences in place of the others where there are any).
    #[test]
    fn h4_sprite_placement_reads_the_starting_sprite_and_next_sequence() {
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let plate = |path: &str| tags.runtime::<BitmapHeader>((b"bitm", path), &()).expect(path);

        // One sequence of twelve on a square plate: sprite round(12 · 0.1) = 1.
        let tumbleweed = plate(r"fx\bitmaps\3d\plant\tumbleweed_3d");
        let placement = sprite_placement(Some(&*tumbleweed), 0, 0.1, false, true, [0.01, 0.02]);
        assert!(placement.animated);
        assert_eq!(placement.sprites.len(), 12);
        assert_eq!(
            placement.sprites[..2],
            [frame([0.476_562_5, 0.693_359_4, 0.0, 0.236_328_13]), frame([0.695_312_5, 0.931_640_6, 0.0, 0.236_328_13])]
        );
        // Sprite 1, square: `2 · registration / size - 1` from its middle.
        let size = 0.931_640_6_f32 - 0.695_312_5;
        let cx = 2.0 * (0.125 + 0.01) / size - 1.0;
        let cy = 2.0 * (0.132_812_5 - 0.02) / size - 1.0;
        assert!(close(placement.offset_and_scale, [-1.0 - cx, -1.0 - cy, 2.0, 2.0]), "{:?}", placement.offset_and_scale);
        assert!(!sprite_placement(Some(&*tumbleweed), 0, 0.1, false, false, [0.01, 0.02]).animated);

        // A plate twice as wide as it is tall, its sprite half as wide as tall:
        // a square quad, and the frames of sequence 2.
        let skulls = plate(r"ui\chud\bitmaps\skulls");
        let placement = sprite_placement(Some(&*skulls), 1, 0.0, false, true, [0.0; 2]);
        assert!(!placement.animated);
        assert_eq!(placement.sprites, [frame([0.312_5, 0.468_75, 0.0, 0.312_5])]);
        assert!(close(placement.offset_and_scale, [-1.0, -1.0, 2.0, 2.0]));

        // No sequence but a manual one: its eight frames.
        let plasma = plate(r"fx\bitmaps\plasma\plasma_clouds_256_a");
        let placement = sprite_placement(Some(&*plasma), 0, 0.0, false, true, [0.0; 2]);
        assert_eq!(placement.sprites.len(), 8);
        assert_eq!(
            placement.sprites[0],
            frame([0.252_979_28, 1.252_979_3, 0.357_060_64, 1.357_061])
        );
    }
}
