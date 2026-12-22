//! Halo 4's lights on the renderer (Ares `render/render_lights`; Halo 4
//! `MidnightLightParfait`): the screen-space lights over the G-buffer
//! ([`screen`], with the object view's feed), the forward-drawn artistic
//! spots ([`forward`]) and the shadowed spots' maps ([`shadows`]). What each
//! light is before any GPU work is blam-sim's (`objects::object_lights_halo4`,
//! `structures::structure_lighting_info_halo4`, `render::render_lights_halo4`).

use blam_sim::objects::light_locations::LightPartition;
use blam_sim::render::render_view::View;

pub mod forward;
pub mod light_programs;
pub use light_programs::read_h4_light_passes;
pub mod screen;
pub mod shadows;

/// One light's place in the lists of the level's clusters. A view draws the
/// lights its visibility collection holds: those a walked cluster lists,
/// seen through the cluster's volumes (Halo 4 Sapien `0x140B46A20`).
#[derive(Debug, Clone, Default)]
pub struct H4LightListing {
    lists: LightPartition,
    light: u32,
}

impl H4LightListing {
    /// Light `light` of `lists`.
    pub fn new(lists: &LightPartition, light: usize) -> Self {
        Self { lists: lists.clone(), light: light as u32 }
    }

    /// Whether the view draws the light now. One no level listed always
    /// draws.
    pub fn draws(&self) -> bool {
        self.lists.draws(self.light)
    }
}

/// Lists of `count` lights, each in the cluster of its own number alone.
#[cfg(test)]
pub(crate) fn lists_for_tests(count: u16) -> LightPartition {
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_tags::math::real_math::BoundingSphere;
    let sphere = BoundingSphere { center: [0.0; 3], radius: 1.0 };
    LightPartition::new((0..count).map(|cluster| Some((ClusterReference { bsp: 0, cluster }, sphere))).collect(), &|start, _| vec![start])
}

/// Matrix inputs must match bit for bit: signed zero is significant even
/// when two views compare equal as floats.
pub(super) fn same_view(a: &View, b: &View) -> bool {
    fn floats(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    a.size == b.size
        && a.depth == b.depth
        && floats(&a.position, &b.position)
        && floats(&a.forward, &b.forward)
        && a.view.iter().zip(&b.view).all(|(a, b)| floats(a, b))
        && a.projection.iter().zip(&b.projection).all(|(a, b)| floats(a, b))
}
