//! Structure lighting for the CE transparent vertex stages.

use std::sync::Arc;

use blam_sim::render::render_objects_static_lighting_halo1::RenderLighting;

use crate::render::render_stages::{DrawOverrides, OverrideValue};

#[derive(Debug, Clone, Copy)]
pub(super) struct LightRows {
    direct: [f32; 4],
    rows: [[f32; 4]; 5],
}

impl LightRows {
    pub(super) fn new(light: &RenderLighting) -> Self {
        let color = |index: usize| {
            if index < usize::from(light.distant_light_count) { light.distant[index].color } else { [0.0; 3] }
        };
        let vector = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        Self {
            direct: vector(light.distant[0].direction),
            rows: [
                vector(light.ambient), vector(light.distant[0].direction), vector(color(0)),
                vector(light.distant[1].direction), vector(color(1)),
            ],
        }
    }

    pub(super) fn write(self, out: &mut DrawOverrides, slot: Option<u32>, texture_rows: Option<&[[f32; 4]]>, fog: Option<[f32; 4]>) {
        out.values.extend([
            (slot, "u_light_direct", OverrideValue::Vec4(self.direct)),
            (slot, "u_ce_light", OverrideValue::Rows(Arc::from(self.rows))),
        ]);
        if let Some(rows) = texture_rows {
            let mut rows = rows.to_vec();
            if let Some(light) = rows.get_mut(4..8) {
                let [ambient, _, first, second_direction, second] = self.rows;
                light.copy_from_slice(&[ambient, first, second_direction, second]);
                if let (Some(fog), Some(row)) = (fog, rows.get_mut(9)) {
                    *row = fog;
                }
                out.values.push((slot, "u_texture_rows", OverrideValue::Rows(rows.into())));
            }
        }
    }

    pub(super) fn texture_rows(overrides: &DrawOverrides) -> Option<Arc<[[f32; 4]]>> {
        overrides.values.iter().find_map(|(_, name, value)| match (*name, value) {
            ("u_texture_rows", OverrideValue::Rows(rows)) => Some(Arc::clone(rows)),
            _ => None,
        })
    }
}
