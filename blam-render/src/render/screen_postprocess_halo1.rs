//! What Halo CE's passes over the picture share: the kit's own stages from
//! beside its `tags` (`shaders\vsh`, `shaders\fx`, `shaders\psh`), the registers
//! of the vertex shaders `convolution`, `lens_flare` and `screen`, and the quad
//! they are drawn on.
//!
//! The rows of our targets run from the bottom of the picture up, those of the
//! game's from the top down. A stage therefore reads a target of ours at one
//! minus the game's `v` ([`Tap::rows_up`]), and a bitmap as the game does.

use std::sync::Arc;

use blam_shade::link_dx9::VERTEX_BANK;
use blam_tags::math::real_math::Aabb;

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_states::{CullKey, PassState};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue};
use crate::render::screen_postprocess::{ScreenQuad, corner_layout, screen_state};
use crate::render_methods::render_method_submit::{EntryName, MaterialId};
use crate::render_methods::shader_pass::ShaderPass;

/// The pixel shader's registers, in rows from `c0`.
pub(crate) const PIXEL_BANK: &str = "c";

/// `entry` of the pixel shader `file` (`shaders\fx\sun_glow_draw.psh`) behind
/// the vertex shader `vertex` (`lens_flare.vsh`), for a mesh with the
/// [`corner_layout`]. `None`: the kit does not have them, and the user is told
/// what is missing or wrong.
pub(crate) fn kit_pass(cx: &LoadCx<'_>, vertex: &str, file: &str, entry: &str) -> Result<Option<ShaderPass>, LoadError> {
    match ShaderPass::halo1(cx.materials()?, vertex, file, entry) {
        Ok(pass) => Ok(Some(pass.layout(corner_layout().id()).state(over_state()))),
        Err(why) => {
            cx.note(why);
            Ok(None)
        }
    }
}

/// The finished pass, or a note that says what it lacks.
pub(crate) fn built(cx: &LoadCx<'_>, pass: ShaderPass) -> Option<Arc<ShaderPass>> {
    pass.build().map_err(|why| cx.note(why)).ok()
}

/// Every channel of the target, whatever its depth, nothing culled.
pub(crate) fn over_state() -> PassState {
    PassState { depth_write: false, cull: CullKey::NONE, ..screen_state() }
}

/// The registers a draw gives a pass: the vertex shader's and the pixel
/// shader's, each in the rows of its bank. An empty list keeps the pass's own.
pub(crate) fn registers(vertex: &[[f32; 4]], pixel: &[[f32; 4]]) -> DrawOverrides {
    let banks = [(VERTEX_BANK, vertex), (PIXEL_BANK, pixel)].into_iter().filter(|(_, rows)| !rows.is_empty());
    DrawOverrides { values: banks.map(|(name, rows)| (None, name, OverrideValue::Rows(rows.into()))).collect(), ..DrawOverrides::default() }
}

/// Where a pass reads one of its textures, from the corner's texture coordinate
/// (0 to 1, down from the top left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tap {
    pub scale: [f32; 2],
    pub offset: [f32; 2],
}

impl Tap {
    pub(crate) const WHOLE: Self = Self { scale: [1.0; 2], offset: [0.0; 2] };

    /// The whole texture, moved.
    pub(crate) const fn moved(offset: [f32; 2]) -> Self {
        Self { offset, ..Self::WHOLE }
    }

    /// The same place in a target of ours.
    pub(crate) fn rows_up(self) -> Self {
        let ([across, down], [left, top]) = (self.scale, self.offset);
        Self { scale: [across, -down], offset: [left, 1.0 - top] }
    }

    /// The two rows that a register pair of `convolution.vsh` holds. The
    /// shader's coordinate is `(u, v, 0, 1)`.
    pub(crate) fn rows(self) -> [[f32; 4]; 2] {
        let ([across, down], [left, top]) = (self.scale, self.offset);
        [[across, 0.0, 0.0, left], [0.0, down, 0.0, top]]
    }
}

/// The bank of `convolution.vsh`, c13 to c20: the rows of its four texture
/// coordinates.
pub(crate) fn convolution_rows(coordinates: [[[f32; 4]; 2]; 4]) -> [[f32; 4]; 8] {
    std::array::from_fn(|row| coordinates[row / 2][row % 2])
}

/// The four diagonal neighbors that the game's blurs read, `half` a texel of the
/// source away: `T0` up left, `T1` down right, `T2` down left, `T3` up right
/// (MCC `0x84F950`).
pub(crate) fn blur_taps(side: u32) -> [[[f32; 4]; 2]; 4] {
    let half = 0.5 / side.max(1) as f32;
    [[-half, -half], [half, half], [-half, half], [half, -half]].map(|offset| Tap::moved(offset).rows_up().rows())
}

/// The bank of `lens_flare.vsh` and of `screen.vsh`: c13 to c16 put a quad over
/// the whole screen into the square `[left, bottom, right, top]`, 1 at the
/// picture's edges and y up, at `depth`. The last row is the scale of `screen.vsh`'s texture
/// coordinate (c17), or the tint of `lens_flare.vsh` (c18): both 1.
pub(crate) fn screen_rows([left, bottom, right, top]: [f32; 4], depth: f32) -> [[f32; 4]; 5] {
    [
        [0.5 * (right - left), 0.0, 0.0, 0.5 * (right + left)],
        [0.0, 0.5 * (top - bottom), 0.0, 0.5 * (top + bottom)],
        [0.0, 0.0, 0.0, depth],
        [0.0, 0.0, 0.0, 1.0],
        [1.0; 4],
    ]
}

/// The whole screen for [`screen_rows`].
pub(crate) const WHOLE_SCREEN: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// `pass` on a quad of its own ([`quad_mesh`]), which only its stages draw.
pub(crate) fn placed(sink: &mut SceneSink, entry: EntryName, layer: Layer, pass: Arc<ShaderPass>, rows_up: bool) -> ScreenQuad {
    ScreenQuad::in_layer(sink, entry, layer, pass, |material| quad_mesh(material, rows_up))
}

/// A white quad over the whole screen in the [`corner_layout`]. `rows_up`: its
/// texture is a target of ours.
pub(crate) fn quad_mesh(material: MaterialId, rows_up: bool) -> MeshDesc {
    let corners = [[-1.0f32, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    let mut vertices: Vec<u8> = Vec::new();
    for [x, y] in corners {
        let down = 0.5 - 0.5 * y;
        let v = if rows_up { 1.0 - down } else { down };
        let vertex = [x, y, 0.0, 1.0, 0.5 + 0.5 * x, v, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        vertices.extend(vertex.iter().flat_map(|value: &f32| value.to_le_bytes()));
    }
    let bounds = Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] };
    MeshDesc::new(corner_layout(), vertices, vec![0u32, 1, 2, 2, 1, 3], vec![MeshPart::new(0, 6, material)], bounds)
}

/// That the kit's files make a pass with these names, for the test of every file
/// that draws one. Without a kit there is nothing to see.
#[cfg(test)]
pub(crate) fn assert_kit_pass(vertex: &str, file: &str, entry: &str, pixel_rows: u32, textures: &[&str]) {
    use blam_shade::shader_library::{Halo1Vertex, PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_tags::game::GameId;

    let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::HaloCe) else { return };
    let tags = kit.tags();
    let shaders = ShaderLibrary::new(ShaderLibraryConfig::default());
    let session = shaders.session(TagShaderFiles::new(&tags));
    let request = PassRequest::Halo1 { vertex: Halo1Vertex::Kit(vertex.to_owned()), file: file.to_owned(), entry: entry.to_owned(), alpha_reference: None };
    let pass = session.pass(&request).unwrap_or_else(|fault| panic!("{file} {entry}: {fault:?}"));
    let rows = |name: &str| pass.interface.members().find(|(_, member)| member.name == name).map_or(0, |(_, member)| member.count);
    let vertex_rows = if vertex == "convolution.vsh" { 8 } else { 5 };
    assert_eq!(rows(VERTEX_BANK), vertex_rows, "{vertex}: the rows of `convolution_rows` or `screen_rows`");
    assert_eq!(rows(PIXEL_BANK), pixel_rows, "{file} {entry}");
    let mut found: Vec<&str> = pass.interface.textures.iter().map(|texture| texture.name.as_str()).collect();
    found.sort_unstable();
    assert_eq!(found, textures, "{file} {entry}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at([x, y]: [[f32; 4]; 2], [u, v]: [f32; 2]) -> [f32; 2] {
        [x, y].map(|row| row[0] * u + row[1] * v + row[3])
    }

    #[test]
    fn a_target_of_ours_is_read_from_the_bottom_up() {
        let tap = Tap { scale: [0.5, 0.25], offset: [0.1, 0.2] };
        for (tap, down) in [(tap, 0.45), (tap.rows_up(), 0.55)] {
            let [u, v] = at(tap.rows(), [1.0, 1.0]);
            assert!((u - 0.6).abs() < 1e-6 && (v - down).abs() < 1e-6, "{u} {v}");
        }
    }

    /// The registers of `rasterizer_dx9_vertex_shaders_defs2.h`: the first
    /// texture transform and the screen projection both start at c13, the first
    /// row of these banks.
    #[test]
    fn the_first_row_is_c13() {
        let rows = convolution_rows([Tap::WHOLE.rows(); 4]);
        assert_eq!(rows[..2], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]);
        let rows = screen_rows([-0.5, 0.0, 0.5, 1.0], 0.25);
        let clip = |x: f32, y: f32| std::array::from_fn::<f32, 4, _>(|row| rows[row][0] * x + rows[row][1] * y + rows[row][3]);
        assert_eq!((clip(-1.0, -1.0), clip(1.0, 1.0)), ([-0.5, 0.0, 0.25, 1.0], [0.5, 1.0, 0.25, 1.0]));
    }
}
