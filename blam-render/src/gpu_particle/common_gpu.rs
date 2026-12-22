//! Ares `gpu_particle/common_gpu`: the packings every Halo 4 effect's state
//! buffer shares (particles, tracers, light volumes), as HLSL's `f32tof16`,
//! `PackUShort2N`, `PackDec3N` and `PackARGB8` write them.

use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_tags::math::floating_point_tools::f32_to_half;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::render::render_instance::{DrawableTags, Instance, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_quad_batches::quad_mesh;
use crate::render::render_scene_sink::SceneSink;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, PassRef, Sharing, VertexKind,
};
use crate::render_methods::shader_pass::ShaderPass;

/// A ShaderPass whose vertex records belong to an immutable frame packet.
pub(crate) struct StreamPass(pub Arc<ShaderPass>);

impl MaterialPasses for StreamPass {
    fn revision(&self) -> u64 {
        self.0.revision()
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.0.pass(entry, vertex)
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Draw, instanced: false, ..self.0.facts(entry) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.0.bind(entry, draw, out);
        if let Some(effect) = draw.effect {
            out.storage(0, &effect.storage);
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.0.bind_draw(entry, draw, out);
    }

    fn live_indices(&self, _: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        Some(draw.effect_draw.map_or(0..0, |effect| effect.indices.clone()))
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.0.images(visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.0.passes(visit);
    }
}

/// One scene instance for one material. The view supplies its live index
/// ranges, so there is no vertex capacity measured from the load pose.
pub(crate) fn stream_instance(sink: &mut SceneSink, passes: Arc<dyn MaterialPasses>) -> u32 {
    let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
    let mesh = sink.mesh(quad_mesh(material));
    sink.instance(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: Default::default(),
        cubemap: None,
        fade: Default::default(),
        cluster: None,
        tags: DrawableTags::PARTICLES,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::None,
        layer: Layer::Particles,
    })
}

pub fn pack_half2(x: f32, y: f32) -> u32 {
    u32::from(f32_to_half(x)) | (u32::from(f32_to_half(y)) << 16)
}

pub fn pack_ushort2n(x: f32, y: f32) -> u32 {
    let unit = |value: f32| (value.clamp(0.0, 1.0) * 65535.0) as u32;
    unit(x) | (unit(y) << 16)
}

pub fn pack_argb8([r, g, b, a]: [f32; 4]) -> u32 {
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0) as u32;
    byte(b) | (byte(g) << 8) | (byte(r) << 16) | (byte(a) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::unit_vector_quantization::pack_dec3n;

    #[test]
    fn halves_round_to_nearest_even_and_keep_their_extremes() {
        assert_eq!(f32_to_half(1.0), 0x3C00);
        assert_eq!(f32_to_half(0.5), 0x3800);
        assert_eq!(f32_to_half(-2.0), 0xC000);
        assert_eq!(f32_to_half(65504.0), 0x7BFF);
        assert_eq!(f32_to_half(1e6), 0x7C00, "past the largest half is infinite");
        assert_eq!(f32_to_half(0.0), 0);
        // 1 + 2^-11 lies halfway between 1 and the next half: even wins.
        assert_eq!(f32_to_half(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_half(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_half(2f32.powi(-24)), 1, "the smallest subnormal");
    }

    /// Every cast truncates: a black point of 0.2 packs to 102/511, which picks
    /// set 0, not 1; an alpha under 1/255 packs to nothing.
    #[test]
    fn packing_truncates() {
        let black = pack_dec3n(0.2, 0.0, 0.0) & 0x3FF;
        assert_eq!(black, 102);
        assert_eq!(((black as f32 / 511.0) * 5.0) as i32, 0);
        assert_eq!(pack_argb8([0.0, 0.0, 0.0, 0.003]) >> 24, 0);
        assert_eq!(pack_dec3n(-1.0, 0.0, 0.0) & 0x3FF, (-511i32 as u32) & 0x3FF);
        assert_eq!(pack_ushort2n(1.0, 0.5), 0xFFFF | (32767 << 16));
    }
}
