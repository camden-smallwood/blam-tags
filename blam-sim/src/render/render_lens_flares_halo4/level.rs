//! Direct flag placements and the flare of a lighting-info light.

use std::sync::Arc;

use blam_tags::math::real_math::{length, minus};

use crate::effects::lens_flares::{FlareInput, LensFlareDefinition};
use crate::render::render_lens_flares::{FlareListing, LaterLevelFlares};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::{BspLightingInfo, LoadedLevel};
use crate::scenario::structure_meta_halo4::flag_transform;
use crate::sky_atm::atmosphere::AttachmentKind;
use crate::structures::structure_lighting_info_halo4::{Halo4LightMode, Halo4LightingInfo};
use crate::tag_files::Tags;

pub(in crate::render) struct Halo4FlareLight {
    info: Arc<Halo4LightingInfo>,
    instance: usize,
}

impl Halo4FlareLight {
    pub(in crate::render) fn of(level: &LoadedLevel, bsp: BspIndex, instance: u32) -> Option<Self> {
        let BspLightingInfo::Halo4(info) = &level.bsp(bsp)?.lighting_info else { return None };
        Some(Self { info: Arc::clone(info), instance: instance as usize })
    }

    pub(in crate::render) fn color(&self, eye: [f32; 3], time: f64) -> Option<[f32; 3]> {
        let instance = self.info.instances.get(self.instance)?;
        let definition = self.info.definitions.get(instance.definition? as usize)?;
        let distance = length(minus(eye, instance.origin));
        let (start, end) = definition.camera_fade;
        if distance >= instance.fade.0 || (end > 0.0 && distance >= end) || definition.cinema_only {
            return None;
        }
        let fade = if end > start { ((end - distance) / (end - start)).clamp(0.0, 1.0) } else { 1.0 };
        let definition = match instance.mode {
            Halo4LightMode::Dynamic | Halo4LightMode::Analytic => definition.at(time as f32, 0.0),
            Halo4LightMode::Static => return None,
        };
        (fade > 1e-4).then(|| definition.color.map(|channel| channel * definition.intensity))
    }
}

pub(in crate::render) fn flag_flares(level: &LoadedLevel, tags: &Tags, out: &mut LaterLevelFlares) {
    for flag in &level.assembly.attached {
        if flag.kind != AttachmentKind::LensFlare {
            continue;
        }
        let Some(cluster) = level.cluster_at(flag.position) else { continue };
        let Some(definition) = tags.noted(tags.runtime::<LensFlareDefinition>(&flag.tag, &())) else { continue };
        let [fx, fy, fz, _, _, _, ux, uy, uz, x, y, z] = flag_transform(flag.position, flag.facing);
        let input = FlareInput {
            position: [x, y, z], forward: [fx, fy, fz], up: [ux, uy, uz], color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0,
        };
        out.push_fixed(definition, input, FlareListing::Clusters(Arc::from([cluster].as_slice())));
    }
}
