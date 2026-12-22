//! Reading what an event of a Halo CE effect lets go: an element of its
//! `particles`, and the `particle` tag that one names.

use crate::bitmaps::bitmap_group_halo1::{CeSpriteFrame, CeSpriteSheet, read_secondary_map, read_sprite_sheet};
use crate::effects::classic_effects::CeSpriteLook;
use crate::effects::effects::definition::{PartConditions, PartScales};
use crate::effects::effects_halo1::events::Distribution;
use crate::physics::point_physics::PointPhysicsDefinition;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};
use crate::tag_files::tag_fields::nth_field;
use crate::tag_files::tag_options_halo1::{CeOption, ParticleOrientation};
use blam_tags::math::color_math::RgbInterpolation;
use blam_tags::{TagFieldData, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// A `particle`'s `flags`, by name.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleFlags {
    pub can_animate_backwards: bool,
    pub animation_stops_at_rest: bool,
    pub starts_on_random_frame: bool,
    pub animate_once_per_frame: bool,
    pub dies_at_rest: bool,
    pub dies_on_structure: bool,
    pub dies_in_air: bool,
    pub dies_in_water: bool,
    pub tint_from_diffuse: bool,
    pub self_illuminated: bool,
    pub random_horizontal_mirror: bool,
    pub random_vertical_mirror: bool,
}

impl ParticleFlags {
    pub fn read(root: TagStruct<'_>) -> Self {
        let set = |option: &str| root.has_flag("flags", option);
        Self {
            can_animate_backwards: set("can animate backwards"),
            animation_stops_at_rest: set("animation stops at rest"),
            starts_on_random_frame: set("animation starts on random frame"),
            animate_once_per_frame: set("animate once per frame"),
            dies_at_rest: set("dies at rest"),
            dies_on_structure: set("dies on contact with structure"),
            dies_in_air: set("dies on contact with air"),
            dies_in_water: set("dies on contact with water"),
            tint_from_diffuse: set("tint from diffuse texture"),
            self_illuminated: set("self-illuminated"),
            random_horizontal_mirror: set("random horizontal mirroring"),
            random_vertical_mirror: set("random vertical mirroring"),
        }
    }
}

/// A `particle` tag as the load step leaves it.
#[derive(Debug, Clone)]
pub struct CeParticleDefinition {
    pub tag: TagReference,
    pub flags: ParticleFlags,
    pub physics: Option<Arc<PointPhysicsDefinition>>,
    /// Seconds, without what its final sequence takes.
    pub lifespan: [f32; 2],
    pub fade_in: f32,
    pub fade_out: f32,
    /// Pixels: it is drawn no smaller.
    pub minimum_size: f32,
    /// What its radius is multiplied by, new and at the end of its life.
    pub radius_animation: [f32; 2],
    /// Frames a second.
    pub animation_rate: [f32; 2],
    pub contact_deterioration: f32,
    /// Pixels: at or below it, it is not drawn.
    pub fade_end_size: f32,
    pub first_sequence: i32,
    /// Its initial, its looping and its final sequences.
    pub sequence_counts: [i32; 3],
    pub orientation: ParticleOrientation,
    /// One over the widest of its sprites in pixels.
    pub sprite_scale: f32,
    pub sheet: Arc<CeSpriteSheet>,
    pub look: Arc<CeSpriteLook>,
    /// `collision effect` and `death effect`, where they are effects: a sound
    /// in their place makes nothing to see.
    pub collision_effect: Option<TagReference>,
    pub death_effect: Option<TagReference>,
}

impl RuntimeTag for CeParticleDefinition {
    type Params = ();
    /// Above its bitmap and its physics, below the effect that names it.
    const LAYER: u8 = 34;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let unusable = |why: &str| TagLoadError::NotUsable { file: format!("{}.particle", cx.key().name), why: why.into() };
        let bitmap = root.reference("bitmap").ok_or_else(|| unusable("it names no bitmap"))?;
        let sheet = read_sprite_sheet(cx, bitmap.name).ok_or_else(|| unusable("its bitmap cannot be read"))?;
        // The shader's own map is the second field of that name.
        let secondary = nth_field(root, "bitmap", 1).and_then(|field| read_secondary_map(cx, root, &format!("bitmap#{}", field.ordinal())));
        let physics = root.reference("physics").and_then(|physics| cx.noted(cx.runtime::<PointPhysicsDefinition>(physics, &())));
        let made = |name: &str| {
            let effect = root.reference(name).filter(|made| made.group == u32::from_be_bytes(*b"effe"))?;
            Some(TagReference { group: Some(effect.group), path: effect.name.to_owned() })
        };
        let count = |name: &str| root.int(name) as i32;
        let mut particle = Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() },
            flags: ParticleFlags::read(root),
            physics,
            lifespan: root.bounds("lifespan"),
            fade_in: root.real("fade in time"),
            fade_out: root.real("fade out time"),
            minimum_size: root.real("minimum size"),
            radius_animation: root.bounds("radius animation"),
            animation_rate: root.bounds("animation rate"),
            contact_deterioration: root.real("contact deterioration"),
            fade_end_size: root.real("fade end size"),
            first_sequence: count("first sequence index"),
            sequence_counts: [count("initial sequence count"), count("looping sequence count"), count("final sequence count")],
            orientation: ParticleOrientation::read(root, "orientation").unwrap_or_default(),
            sprite_scale: 1.0,
            look: CeSpriteLook::read(root, sheet.bitmap.clone(), secondary),
            sheet: Arc::new(sheet),
            collision_effect: made("collision effect"),
            death_effect: made("death effect"),
        };
        particle_postprocess(&mut particle, root.real("fade start size"));
        Ok(particle)
    }

    fn heap_bytes(&self) -> usize {
        self.sheet.sizes.capacity() * size_of::<[f32; 2]>()
            + self.sheet.sequences.iter().map(|sequence| sequence.capacity() * size_of::<CeSpriteFrame>()).sum::<usize>()
    }
}

/// Halo CE's `part` load step (0x5A4420): what a tag leaves unset, the sprite
/// its size is measured by, and its life without the final sequence.
fn particle_postprocess(particle: &mut CeParticleDefinition, fade_start_size: f32) {
    for scale in &mut particle.radius_animation {
        if *scale <= 0.0 {
            *scale = 1.0;
        }
    }
    let [lower, upper] = particle.animation_rate;
    let lower = lower.clamp(0.0, 90.0);
    particle.animation_rate = [lower, if lower <= upper { upper.min(90.0) } else { lower }];
    particle.contact_deterioration = particle.contact_deterioration.max(0.0);

    let [initial, looping, last] = particle.sequence_counts;
    let sprites_of = |at: i32| particle.sheet.count(particle.first_sequence + initial + looping + at);
    let final_frames = (0..last).map(sprites_of).max().unwrap_or(0) as f32;
    // The upper rate as the tag has it, not as it was just held.
    let step = final_frame_step(particle.flags.animate_once_per_frame, upper);
    for end in &mut particle.lifespan {
        *end -= final_frames * step;
    }

    let sheet = &particle.sheet;
    let mut widest = 0.0f32;
    for at in 0..particle.sequence_counts.iter().sum::<i32>() {
        let sequence = usize::try_from(particle.first_sequence + at).ok().and_then(|at| sheet.sequences.get(at));
        for sprite in sequence.into_iter().flatten() {
            let [width, height] = sheet.sizes.get(sprite.image).copied().unwrap_or([1.0; 2]);
            let [left, right, top, bottom] = sprite.rect;
            // Cut to whole pixels at every sprite, as the step does.
            widest = widest.max(((right - left) * width).max((bottom - top) * height)).floor();
        }
    }
    particle.sprite_scale = if widest > 0.0 { 1.0 / widest } else { 1.0 };

    // Either size unset, and both take their defaults (start 5, end 4); only
    // the end is drawn by.
    if particle.fade_end_size <= 0.0 || fade_start_size <= 0.0 {
        particle.fade_end_size = 4.0;
    }
}

/// How much of a particle's lifespan each frame of its final sequence takes
/// off, as the `part` load step does it (tag_test 0x528BD0): a thirtieth of a
/// second (`0x3D088889`) for one animated once a frame, or else the raw upper
/// `animation rate`, read before it is held to its range. That is frames per
/// second times frames, which is what the step does.
pub fn final_frame_step(once_per_frame: bool, rate_upper_raw: f32) -> f32 {
    if once_per_frame { 1.0 / 30.0 } else { rate_upper_raw }
}

impl CeParticleDefinition {
    /// What its radius is multiplied by at `age` of a life of `lifespan`.
    pub fn radius_scale(&self, age: f32, lifespan: f32) -> f32 {
        let [lower, upper] = self.radius_animation;
        lower + (upper - lower) * age / lifespan
    }
}

/// One element of an event's `particles`.
#[derive(Debug, Clone)]
pub struct CeParticlePart {
    /// Index in the tag's `particles`.
    pub index: u16,
    /// Index in the effect's `locations`; one past them has no place and makes
    /// nothing (0x4D5620).
    pub location: u16,
    pub conditions: PartConditions,
    /// `relative direction`, as a vector of its location.
    pub direction: [f32; 3],
    pub offset: [f32; 3],
    pub particle: Arc<CeParticleDefinition>,
    pub stay_attached: bool,
    pub random_initial_angle: bool,
    pub tint_from_object: bool,
    pub tint_interpolation: RgbInterpolation,
    pub distribution: Distribution,
    pub count: [f32; 2],
    pub distribution_radius: [f32; 2],
    pub velocity: [f32; 2],
    pub cone: f32,
    pub angular_velocity: [f32; 2],
    pub radius: [f32; 2],
    /// Red, green, blue, alpha.
    pub tint: [[f32; 4]; 2],
    pub scales_a: PartScales,
    pub scales_b: PartScales,
}

impl CeParticlePart {
    /// `None` for one whose particle is not named or cannot be read, which is
    /// noted.
    pub(crate) fn read(entry: TagStruct<'_>, index: u16, cx: &BuildContext<'_>) -> Option<Self> {
        let particle = cx.noted(cx.runtime::<CeParticleDefinition>(entry.reference("particle type")?, &()))?;
        let set = |option: &str| entry.has_flag("flags", option);
        let angles = entry.read_euler2d("relative direction");
        let offset = match entry.field("relative offset").and_then(|field| field.value()) {
            Some(TagFieldData::RealVector3d(offset)) => [offset.i, offset.j, offset.k],
            _ => [0.0; 3],
        };
        Some(Self {
            index,
            location: entry.index("location").and_then(|at| u16::try_from(at).ok()).unwrap_or(u16::MAX),
            conditions: PartConditions::read(entry, "create in", "violence mode", "create", false),
            // The load step keeps the vector in the place of the angles
            // (0x5A4110).
            direction: [angles.yaw.cos() * angles.pitch.cos(), angles.yaw.sin() * angles.pitch.cos(), angles.pitch.sin()],
            offset,
            particle,
            stay_attached: set("stay attached to marker"),
            random_initial_angle: set("random initial angle"),
            tint_from_object: set("tint from object color"),
            tint_interpolation: RgbInterpolation { hsv: set("interpolate tint as HSV"), long_way: set("... across the long hue path") },
            distribution: Distribution::read(entry),
            count: entry.bounds("count"),
            distribution_radius: entry.bounds("distribution radius"),
            velocity: entry.bounds("velocity"),
            cone: entry.real("velocity cone angle"),
            angular_velocity: entry.bounds("angular velocity"),
            radius: entry.bounds("radius"),
            tint: ["tint lower bound", "tint upper bound"].map(|name| entry.argb(name)),
            scales_a: PartScales::read(entry, "A scales values"),
            scales_b: PartScales::read(entry, "B scales values"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::final_frame_step;

    #[test]
    fn a_once_a_frame_particle_loses_a_thirtieth_of_a_second_per_final_frame() {
        let lifespan = 2.0f32;
        let shortened = lifespan - 6.0 * final_frame_step(true, 15.0);
        assert!((shortened - 1.8).abs() < 1e-6, "{shortened}");
        assert_eq!(final_frame_step(true, 15.0).to_bits(), 0x3D08_8889);
        // Otherwise the load step takes the raw upper rate as it is.
        assert_eq!(final_frame_step(false, 15.0), 15.0);
    }
}
