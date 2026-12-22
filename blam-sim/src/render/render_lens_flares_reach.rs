//! Reach lighting-info flares. Object and effect flares run in `FlareWorld`.

use blam_tags::math::real_math::BoundingSphere;

use crate::effects::lens_flares::{FlareInput, LensFlareDefinition};
use crate::render::render_lens_flares::{FlareListing, LaterLevelFlares};
use crate::scenario::scenario_zone_state::{BspLightingInfo, LoadedLevel};
use crate::structures::structure_lighting_info_reach::lights_add_max_light_in_lighting_info;
use crate::tag_files::Tags;

pub(super) fn reach_level_flares(level: &LoadedLevel, tags: &Tags, out: &mut LaterLevelFlares) {
    for bsp in &level.bsps {
        let BspLightingInfo::Reach(info) = &bsp.lighting_info else { continue };
        for light in lights_add_max_light_in_lighting_info(bsp.index, info) {
            let Some(tag) = &light.lens_flare else { continue };
            let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(tag, &())) else { continue };
            let input = FlareInput {
                position: light.lens_flare_position.to_array(),
                forward: light.forward.to_array(),
                up: light.up.to_array(),
                color: [light.color.red, light.color.green, light.color.blue],
                scale: 1.0,
                age: 0.0,
                light_scale: 1.0,
            };
            // The lighting-info light's fade uses its attenuation origin,
            // which is not necessarily where the flare was placed.
            let sphere = BoundingSphere { center: light.origin.to_array(), radius: light.fade_out_distance.max(0.0) };
            out.push_fixed(definition, input, FlareListing::Priority { sphere, priority: None, fade_out: light.fade_out_distance });
        }
    }
}
