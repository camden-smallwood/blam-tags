//! Direct flag placements and the flare of a lighting-info light.

use std::sync::Arc;

use crate::effects::lens_flares::{FlareInput, LensFlareDefinition};
use crate::objects::object_lights_halo4::{SMALLEST, too_dark};
use crate::render::render_lens_flares::{FlareListing, LaterLevelFlares};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::{BspLightingInfo, LoadedLevel};
use crate::scenario::structure_meta_halo4::flag_transform;
use crate::sky_atm::atmosphere::AttachmentKind;
use crate::structures::structure_lighting_info_halo4::{Halo4LightMode, Halo4LightingInfo};
use crate::tag_files::Tags;

/// A light of a lighting info that has a datum, and so submits its flare: a
/// `Dynamic` one (H4 Sapien 0x1412FCBB0, H2AMP 0x1412FB730).
pub(in crate::render) struct Halo4FlareLight {
    info: Arc<Halo4LightingInfo>,
    instance: usize,
}

impl Halo4FlareLight {
    pub(in crate::render) fn of(level: &LoadedLevel, bsp: BspIndex, instance: u32) -> Option<Self> {
        let BspLightingInfo::Halo4(info) = &level.bsp(bsp)?.lighting_info else { return None };
        Self::of_info(info, instance as usize)
    }

    fn of_info(info: &Arc<Halo4LightingInfo>, instance: usize) -> Option<Self> {
        (info.instances.get(instance)?.mode == Halo4LightMode::Dynamic).then(|| Self { info: Arc::clone(info), instance })
    }

    /// The color of its datum, which its flare takes; none while that is too
    /// dark or reaches nowhere (H4 Sapien 0x1412FBEB0). How far the camera is
    /// and whether a cinematic runs is asked only of the light that is drawn
    /// (0x140C5C520, 0x140C5BB20).
    pub(in crate::render) fn color(&self, time: f64) -> Option<[f32; 3]> {
        let instance = self.info.instances.get(self.instance)?;
        let definition = self.info.definitions.get(instance.definition? as usize)?.at(time as f32, 0.0);
        let color = definition.color.map(|channel| channel * definition.intensity);
        (definition.attenuation_end > SMALLEST && !too_dark(color)).then_some(color)
    }
}

/// The structure meta's flares. Those of an active BSP go to every view wherever
/// their flags stand: the game asks neither a cluster nor the PVS (Halo 4 Sapien
/// 0x140C2B850, Halo 2 Anniversary 0x140C2A9E0).
pub(in crate::render) fn flag_flares(level: &LoadedLevel, tags: &Tags, out: &mut LaterLevelFlares) {
    for flag in &level.assembly.attached {
        if flag.kind != AttachmentKind::LensFlare {
            continue;
        }
        let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(&flag.tag, &())) else { continue };
        let (input, listing) = flag_flare(flag.position, flag.facing);
        out.push_fixed(definition, input, listing);
    }
}

fn flag_flare(position: [f32; 3], facing: [f32; 3]) -> (FlareInput, FlareListing) {
    let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = flag_transform(position, facing);
    let input = FlareInput {
        position: [x, y, z], forward: [fx, fy, fz], up: [ux, uy, uz], color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0,
    };
    (input, FlareListing::Always)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_lighting_info_halo4::{Halo4LightDefinition, Halo4LightInstance};

    /// A flag's flare is listed by no cluster, so one whose flag stands outside
    /// every cluster, or in one the walk does not reach, is still drawn.
    #[test]
    fn a_flags_flare_is_listed_everywhere() {
        let (input, listing) = flag_flare([4.0, 5.0, 6.0], Default::default());
        assert_eq!(input.position, [4.0, 5.0, 6.0]);
        assert!(matches!(listing, FlareListing::Always), "{listing:?}");
    }

    /// A dynamic light submits its flare whatever its camera fade and `Cinema
    /// Only` say; an analytic and a static one have no datum to submit one,
    /// and a dark one gives none.
    #[test]
    fn a_level_lights_flare_goes_by_its_datum() {
        let light = Halo4LightDefinition {
            color: [1.0, 0.5, 0.0], intensity: 2.0, attenuation_end: 4.0, camera_fade: (1.0, 2.0), cinema_only: true, ..Default::default()
        };
        let dark = Halo4LightDefinition { intensity: 0.0, ..light.clone() };
        let placed = |definition, mode| Halo4LightInstance { definition: Some(definition), mode, ..Default::default() };
        let info = Arc::new(Halo4LightingInfo {
            definitions: vec![light, dark],
            instances: vec![
                placed(0, Halo4LightMode::Dynamic),
                placed(1, Halo4LightMode::Dynamic),
                placed(0, Halo4LightMode::Analytic),
                placed(0, Halo4LightMode::Static),
            ],
        });
        let colors = [0, 1, 2, 3].map(|instance| Halo4FlareLight::of_info(&info, instance).map(|light| light.color(0.0)));
        assert_eq!(colors, [Some(Some([2.0, 1.0, 0.0])), Some(None), None, None]);
    }
}
