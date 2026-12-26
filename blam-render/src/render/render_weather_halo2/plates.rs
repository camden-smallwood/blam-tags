//! Halo 2's background weather plates (`0x6ADDF0`, `0x6ADF40`). The game draws
//! them as a pass over the picture of five texture coordinates (`0x6ABA80`), so
//! with `screen_5_stage`; MCC binds `weather_plate.vertex_shader` nowhere.

use std::sync::Arc;

use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::ShaderSources;
use blam_sim::render::render_weather_halo2::{PlateFrame, WeatherBackgroundPlate};
use blam_sim::render_methods::render_method_forms::DefaultImage;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_patchy_fog_halo2::fog_blend;
use crate::render::screen_postprocess_halo2::{BlobRecipe, BlobVertex, H2BlobMaterial, ScreenCoord, ScreenVertex, depth_digits, screen_state, screen_vertex};
use crate::render_methods::render_method_submit::EntryName;

pub(super) const ENTRY: EntryName = EntryName("h2 weather plates");

pub(super) fn material(cx: &LoadCx<'_>, library: &Library, sources: &dyn ShaderSources, plate: &WeatherBackgroundPlate, id: usize) -> Result<Result<Arc<H2BlobMaterial>, String>, LoadError> {
    let table = cx.materials()?.textures;
    if let Some(slot) = plate.textures.iter().position(|reference| reference.as_ref().is_none_or(|tag| tag.path.is_empty())) {
        return Ok(Err(format!("Halo 2 weather plate: no texture {slot}")));
    }
    let images = plate.textures.each_ref().map(|reference| table.bitmap(cx.tags, reference.as_ref(), DefaultImage::White, TextureKind::D2, SamplerState::wrap()));
    let vertex = match screen_vertex(sources, 5) {
        Ok(vertex) => vertex,
        Err(why) => return Ok(Err(format!("Halo 2 weather plates: {why}"))),
    };
    let (blend, constant) = fog_blend();
    Ok(H2BlobMaterial::new(library, Role::WeatherRainSnow, BlobRecipe {
        entry: ENTRY,
        vertex: BlobVertex::Screen(&vertex),
        state: screen_state(blend, wgpu::CompareFunction::Always),
        blend_constant: Some(constant),
        texture: &|slot| slot.checked_sub(1).and_then(|image| images.get(image as usize)).cloned().unwrap_or_else(depth_digits),
        constants: &["tint_colors", "dot_factors"],
        values: Arc::new(move |draw, rows| {
            let Some(frame) = draw.frame.game.halo2().and_then(|view| view.weather.halo2.plate(id)) else { return };
            rows.constant(0, frame.tint_colors.as_flattened());
            rows.constant(1, frame.dot_factors.as_flattened());
            rows.screen(&plate_vertex(frame));
        }),
    }))
}

fn plate_vertex(frame: &PlateFrame) -> ScreenVertex {
    let mut vertex = ScreenVertex::default();
    vertex.coords[0] = ScreenCoord::screen();
    vertex.coords[1] = ScreenCoord::constant(frame.depth);
    for (coord, (&s, &[u, v])) in vertex.coords[2..5].iter_mut().zip(frame.uv_scale.iter().zip(&frame.uv_offset)) {
        *coord = ScreenCoord { a: [s, 0.0, 0.0], b: [0.0, s, 0.0], k: [u, v, 0.0] };
    }
    vertex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plate_coordinates_follow_the_callback() {
        let frame = PlateFrame { depth: [20.48, 0.0, -0.2], uv_scale: [2.0, 3.0, 4.0], uv_offset: [[0.5, 0.25], [0.0; 2], [0.0; 2]], ..PlateFrame::default() };
        let vertex = plate_vertex(&frame);
        assert_eq!(vertex.coords[0].at([1.0, 0.0]), [1.0, 0.0, 0.0]);
        assert_eq!(vertex.coords[1].at([1.0, 1.0]), frame.depth);
        assert_eq!(vertex.coords[2].at([1.0, 1.0]), [2.5, 2.25, 0.0]);
        assert_eq!(vertex.coords[3].at([1.0, 1.0]), [3.0, 3.0, 0.0]);
        assert_eq!(vertex.depth, 0.0);
    }
}
