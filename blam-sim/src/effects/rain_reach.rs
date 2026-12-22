//! Reach's finished `rain_definition`. Weather setting weights belong to the
//! level; the renderer and audio share the loaded definition for each row.

use blam_tags::TagStruct;
use blam_tags::math::real_math::dot;
use blam_tags_definitions::runtime::TagReference;

use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// One `rain_definition`, shared by the renderer and audio.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachWeather {
    pub definition: RainDefinition,
}

impl RuntimeTag for ReachWeather {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_raw()?;
        let root = tag.root();
        let reference = TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() };
        let mut definition = RainDefinition::read(reference, &root);
        definition.postprocess(root.int("version"));
        Ok(Self { definition })
    }

    fn heap_bytes(&self) -> usize {
        let d = &self.definition;
        d.tag.path.capacity()
            + [&d.effect, &d.screen_effect, &d.camera_fx, &d.drop_texture, &d.splash_texture, &d.sheet_texture, &d.light_volume_texture]
                .into_iter()
                .flatten()
                .map(|reference| reference.path.capacity())
                .sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// A `rain_definition`, the fields the parameters accumulate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RainDefinition {
    pub tag: TagReference,
    pub amount: f32,
    pub effect: Option<TagReference>,
    pub screen_effect: Option<TagReference>,
    pub camera_fx: Option<TagReference>,
    pub alpha_blend: bool,
    pub disable_collision: bool,
    pub drop_texture: Option<TagReference>,
    pub splash_texture: Option<TagReference>,
    /// Side of the drop cube, in world units.
    pub density: f32,
    pub direction: [f32; 3],
    pub fall_speed: f32,
    pub size: f32,
    /// Camera-relative vertical velocity limit, divided by 15π.
    pub max_vertical_motion: f32,
    pub max_aspect: f32,
    pub min_aspect: f32,
    pub tint: [f32; 3],
    pub intensity: f32,
    pub alpha_scale: f32,
    pub drop_near_fade: f32,
    pub collision_range: f32,
    pub splash_size: f32,
    pub splash_height: f32,
    /// Inverse splash lifetime.
    pub splash_lifetime: f32,
    pub splash_near_fade: f32,
    pub splash_tint: [f32; 3],
    pub splash_intensity: f32,
    pub splash_alpha: f32,
    pub ripple_initial_size: f32,
    /// Growth over the initial size.
    pub ripple_max_size: f32,
    /// Inverse ripple lifetime relative to the splash's lifetime.
    pub ripple_lifetime: f32,
    pub ripple_intensity: f32,
    pub sheet_texture: Option<TagReference>,
    pub sheet_speed: f32,
    pub sheet_intervals: f32,
    pub sheet_min_distance: f32,
    pub sheet_intensity: f32,
    pub sheet_tile_scale: f32,
    pub sheet_parallax: f32,
    pub sheet_depth_fade: f32,
    pub sort_distance: f32,
    pub sort_layer: f32,
    pub light_volume_texture: Option<TagReference>,
    pub light_volume_intensity: f32,
    pub light_volume_texture_scale: f32,
    pub particle_intensity: f32,
    pub farthest_particle_distance: f32,
    pub closest_sheet_distance: f32,
    pub drop_length_compensation: f32,
    /// Inverse fade times.
    pub wetness_fade_in: f32,
    pub wetness_fade_out: f32,
    pub dim_point_light: f32,
    pub dim_imposters: f32,
    pub dim_decorators: f32,
}

fn real(s: &TagStruct<'_>, name: &str) -> f32 {
    s.read_real(name).unwrap_or(0.0)
}

fn vec3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn has_flag(s: &TagStruct<'_>, field: &str, flag: &str) -> bool {
    s.read_flag_names(field).is_some_and(|set| set.iter().any(|(_, name)| name == flag))
}

impl RainDefinition {
    fn read(tag: TagReference, root: &TagStruct<'_>) -> Self {
        let reference = |name| root.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() });
        Self {
            tag,
            amount: real(root, "rain amount"),
            effect: reference("effect"),
            screen_effect: reference("screen effect"),
            camera_fx: reference("camera fx"),
            alpha_blend: has_flag(root, "flags", "alpha blend"),
            disable_collision: has_flag(root, "flags", "disable collision"),
            drop_texture: reference("drop texture"),
            splash_texture: reference("splash texture"),
            density: real(root, "density"),
            direction: vec3(root, "direction"),
            fall_speed: real(root, "fall speed"),
            size: real(root, "size"),
            max_vertical_motion: real(root, "max vertical camera-relative motion"),
            max_aspect: real(root, "max aspect ratio"),
            min_aspect: real(root, "min aspect for intensity"),
            tint: rgb(root, "tint color"),
            intensity: real(root, "intensity"),
            alpha_scale: real(root, "alpha scale"),
            drop_near_fade: real(root, "drop near fade distance"),
            collision_range: real(root, "collision range"),
            splash_size: real(root, "splash size"),
            splash_height: real(root, "splash height"),
            splash_lifetime: real(root, "splash lifetime"),
            splash_near_fade: real(root, "near fade distance"),
            splash_tint: rgb(root, "splash tint"),
            splash_intensity: real(root, "splash intensity"),
            splash_alpha: real(root, "splash alpha"),
            ripple_initial_size: real(root, "ripple initial size"),
            ripple_max_size: real(root, "ripple max size"),
            ripple_lifetime: real(root, "ripple lifetime"),
            ripple_intensity: real(root, "ripple intensity"),
            sheet_texture: reference("rain sheet texture"),
            sheet_speed: real(root, "rain sheet speed"),
            sheet_intervals: real(root, "rain sheet intervals"),
            sheet_min_distance: real(root, "rain sheet minimum distance"),
            sheet_intensity: real(root, "rain sheet intensity"),
            sheet_tile_scale: real(root, "rain texture tile scale"),
            sheet_parallax: real(root, "rain sheet parallax speed"),
            sheet_depth_fade: real(root, "rain sheet depth fade"),
            sort_distance: real(root, "transparent sort distance"),
            sort_layer: real(root, "transparent sort layer"),
            light_volume_texture: reference("light volume texture"),
            light_volume_intensity: real(root, "light volume intensity"),
            light_volume_texture_scale: real(root, "light volume texture scale"),
            // The clean name of `rain drop/particle intensity` spells `/` as `\`.
            particle_intensity: real(root, "rain drop\\particle intensity"),
            farthest_particle_distance: real(root, "farthest rain particle distance"),
            closest_sheet_distance: real(root, "closest rain sheet distance"),
            drop_length_compensation: real(root, "rain drop length compensation"),
            wetness_fade_in: real(root, "wetness fade in time"),
            wetness_fade_out: real(root, "wetness fade out time"),
            dim_point_light: real(root, "dim of point light"),
            dim_imposters: real(root, "dim of imposters"),
            dim_decorators: real(root, "dim of decorators"),
        }
    }

    /// Reach Sapien 0x140B39EC0 upgrades the internal version before
    /// converting authored units for runtime accumulation.
    fn postprocess(&mut self, version: i64) {
        const EPSILON: f32 = 0.0001;
        let reciprocal = |value: f32| value.max(EPSILON).recip();
        if version == 0 {
            self.alpha_blend = true;
            self.amount = 1.0;
        }
        if (0..=1).contains(&version) {
            self.ripple_initial_size = 0.02;
            self.ripple_max_size = 0.05;
            self.ripple_lifetime = 0.33;
            self.ripple_intensity = 1.0;
        }
        if (0..=2).contains(&version) {
            self.max_vertical_motion = 4.5;
            self.intensity *= self.max_aspect;
        }
        if (0..=3).contains(&version) {
            self.min_aspect = self.max_aspect.min(5.0);
        }
        self.density = (16_384.0 / self.density.max(EPSILON)).sqrt();
        self.splash_lifetime = reciprocal(self.splash_lifetime);
        self.ripple_max_size -= self.ripple_initial_size;
        self.ripple_lifetime = reciprocal(self.ripple_lifetime * self.splash_lifetime);
        self.max_vertical_motion /= 15.0 * std::f32::consts::PI;
        self.wetness_fade_in = reciprocal(self.wetness_fade_in);
        self.wetness_fade_out = reciprocal(self.wetness_fade_out);
        self.sheet_parallax = -self.sheet_parallax.abs();
        let length = dot(self.direction, self.direction).sqrt();
        if length >= EPSILON {
            self.direction = self.direction.map(|axis| axis / length);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_and_timings_are_finished_in_runtime_units() {
        let mut rain = RainDefinition {
            density: 64.0,
            direction: [0.0, 3.0, -4.0],
            splash_lifetime: 0.5,
            ripple_initial_size: 0.25,
            ripple_max_size: 1.0,
            ripple_lifetime: 0.125,
            wetness_fade_in: 2.0,
            wetness_fade_out: 4.0,
            sheet_parallax: 2.0,
            ..RainDefinition::default()
        };
        rain.postprocess(4);
        assert_eq!(rain.density, 16.0);
        assert_eq!(rain.direction, [0.0, 0.6, -0.8]);
        assert_eq!((rain.splash_lifetime, rain.ripple_max_size, rain.ripple_lifetime), (2.0, 0.75, 4.0));
        assert_eq!((rain.wetness_fade_in, rain.wetness_fade_out, rain.sheet_parallax), (0.5, 0.25, -2.0));
    }

    #[test]
    fn old_tags_upgrade_before_finishing_units() {
        let mut rain = RainDefinition { max_aspect: 3.0, intensity: 0.5, ..RainDefinition::default() };
        rain.postprocess(0);
        assert!(rain.alpha_blend);
        assert_eq!((rain.amount, rain.min_aspect, rain.intensity), (1.0, 3.0, 1.5));
        assert!((rain.density - 12_800.0).abs() < 0.002);
        assert!((rain.ripple_max_size - 0.03).abs() < 1e-6);
        assert_eq!(rain.splash_lifetime, 10_000.0);
    }
}
