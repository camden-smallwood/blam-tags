//! Reach's constants for the explicit atmospheric table and strip shaders.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{REACH_SCREEN_ATM_FOG, REACH_SCREEN_ATM_FOG_ALBEDO, REACH_SCREEN_ATM_FOG_STATIC_SH};
use blam_sim::render::render_view::{Mat4, View, invert, mat_mul};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::FogView;
use blam_sim::sky_atm::atmosphere_fog_reach::ScreenFogConstants;
use blam_tags::math::real_math::Aabb;

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::screen_quad_layout;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue, TargetRef};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialId};
use crate::sky_atm::screen_fog::{FOG_TABLE_TARGET, ScreenFog, add_quad, engine_pass};

pub(super) const FOG_TABLE: EntryName = EntryName("reach_fog_table");
const SCREEN_FOG: EntryName = EntryName("reach_screen_fog");
const SCREEN_FOG_LIT: EntryName = EntryName("reach_screen_fog_lit");

pub(super) fn strip_entry(lights: bool) -> EntryName {
    if lights { SCREEN_FOG_LIT } else { SCREEN_FOG }
}

pub(super) fn load(cx: &MaterialBuild<'_>, sink: &mut SceneSink, level: Arc<LoadedLevel>) -> Result<ScreenFog, String> {
    let layout = screen_quad_layout().id();
    let textures = &[
        (&["k_ps_screen_atm_fog_sampler_depth_buffer"][..], TargetRef::Depth, SamplerState::point_clamp()),
        (&["k_ps_screen_atm_fog_sampler_fog_table"][..], FOG_TABLE_TARGET, SamplerState::bilinear_clamp()),
    ];
    let table = engine_pass(cx, REACH_SCREEN_ATM_FOG_ALBEDO, 0, FOG_TABLE, layout, true, &[])?;
    let strip = engine_pass(cx, REACH_SCREEN_ATM_FOG, 0, SCREEN_FOG, layout, false, textures)?;
    let lit = engine_pass(cx, REACH_SCREEN_ATM_FOG_STATIC_SH, 0, SCREEN_FOG_LIT, layout, false, textures)?;
    let table = add_quad(cx, sink, table, |id| quad(id, false));
    let strip = add_quad(cx, sink, strip, |id| quad(id, true));
    let lit = add_quad(cx, sink, lit, |id| quad(id, true));
    Ok(ScreenFog::reach(level, (FOG_TABLE, table), [(SCREEN_FOG, strip), (SCREEN_FOG_LIT, lit)]))
}

fn quad(material: MaterialId, strip: bool) -> MeshDesc {
    let mut mesh = screen_quad_mesh(material);
    // The kit VS uses the instance ID to place its 8 × 8 tiles. It
    // projects each corner to the distance where that ray starts to fog.
    mesh.parts[0].instances = strip.then_some(0..64);
    mesh
}

pub(crate) fn screen_quad_mesh(material: MaterialId) -> MeshDesc {
    let vertices: Vec<_> = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        .iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    MeshDesc::new(screen_quad_layout(), vertices, vec![0u32, 1, 2, 2, 1, 3], vec![MeshPart::new(0, 6, material)], Aabb { min: [-1.0; 3], max: [1.0; 3] })
}

/// The kit shader multiplies row vectors by the matrix's transpose. Its
/// pixel coordinate runs down the render target; clip Y runs the same way.
pub(crate) fn view_xform_inverse(view: &View) -> Option<[f32; 16]> {
    let inverse = invert(&view.view_projection())?;
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    let pixel = [[2.0 / w, 0.0, 0.0, 0.0], [0.0, 2.0 / h, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, -1.0, 0.0, 1.0]];
    Some(shader_matrix(&mat_mul(&inverse, &pixel)))
}

/// `matrix` as a kit shader's `mul(v, transpose(m))` reads it: its rows, one
/// after the other.
pub(crate) fn shader_matrix(matrix: &Mat4) -> [f32; 16] {
    std::array::from_fn(|i| matrix[i % 4][i / 4])
}

pub(super) fn table_rows(fog: &FogView, constants: ScreenFogConstants) -> [[f32; 4]; 8] {
    std::array::from_fn(|index| if index < 4 { constants.vectors[index] } else { fog.constants[index - 4] })
}

const ATM_PS: [&str; 4] = [
    "k_ps_atmosphere_constants.atm_data0", "k_ps_atmosphere_constants.atm_data1", "k_ps_atmosphere_constants.atm_data2", "k_ps_atmosphere_constants.atm_data3",
];

pub(super) fn table_values(rows: &[[f32; 4]; 8]) -> DrawOverrides {
    let mut values: Vec<_> = ATM_PS.into_iter().zip(rows).map(|(name, row)| (None, name, OverrideValue::Vec4(*row))).collect();
    let lut = OverrideValue::Rows(Arc::from(&rows[4..]));
    values.push((None, "k_ps_atmosphere_lut_constants.lut_data", lut));
    DrawOverrides { values, ..DrawOverrides::default() }
}

pub(super) fn strip_values(view: &View, constants: &ScreenFogConstants, lut: &[[f32; 4]]) -> DrawOverrides {
    // The strip casts the vertex LUT register to atmosphere constants.
    // Reflection keeps the backing array's name, not the cast's field names.
    let mut values = vec![(None, "k_vs_LUT_constants.lut_data", OverrideValue::Rows(Arc::from(&constants.vectors[..4])))];
    // Both fragment variants read the lookup; the lit variant also reads the light.
    for (name, row) in ["k_ps_atmosphere_fog_constants.fog_data0", "k_ps_atmosphere_fog_constants.fog_data1", "k_ps_atmosphere_fog_constants.fog_data2"]
        .into_iter().zip(&constants.vectors[4..])
    {
        values.push((None, name, OverrideValue::Vec4(*row)));
    }
    values.push((None, "k_ps_atmosphere_lut_constants.lut_data", OverrideValue::Rows(Arc::from(lut))));
    values.push((None, "k_vs_world_to_projective", OverrideValue::Matrix(shader_matrix(&view.view_projection()))));
    if let Some(matrix) = invert(&view.view_projection()) {
        values.push((None, "k_vs_projective_to_world", OverrideValue::Matrix(shader_matrix(&matrix))));
    }
    if let Some(matrix) = view_xform_inverse(view) {
        values.push((None, "k_ps_view_xform_inverse", OverrideValue::Matrix(matrix)));
    }
    let [x, y, z] = view.position;
    values.push((None, "Camera_Position", OverrideValue::Vec4([x, y, z, 0.0])));
    DrawOverrides { values, ..DrawOverrides::default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lit_entry_does_not_change_the_table() {
        let first = ScreenFogConstants { fog_type: 1, vectors: [[1.0; 4]; 7] };
        let mut lit = ScreenFogConstants { fog_type: 2, ..first };
        lit.vectors[4..].fill([2.0; 4]);
        assert_eq!(table_rows(&FogView::default(), first), table_rows(&FogView::default(), lit));
        assert_ne!(strip_entry(false), strip_entry(true));
    }

    #[test]
    fn the_table_key_includes_eye_height_and_exact_rows() {
        use crate::sky_atm::screen_fog::table_key;

        let mut rows = [[0.0; 4]; 8];
        let key = table_key(FOG_TABLE, 10.0, &[&rows]);
        assert_ne!(key, table_key(FOG_TABLE, 10.5, &[&rows]));
        rows[0][0] = 0.25;
        assert_ne!(key, table_key(FOG_TABLE, 10.0, &[&rows]));
    }
}
