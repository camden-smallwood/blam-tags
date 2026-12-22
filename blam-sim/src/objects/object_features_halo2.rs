//! Which of the loaded model's features are Halo 2's own, by the path the load gate names, and how each
//! moves and what it reads.

/// What a Halo 2 material carries beside the shader it names.
#[derive(Debug, Clone, Default)]
pub struct H2Features {
    /// Halo 2 precomputed radiance transfer, on the few models that have it.
    pub prt: Option<crate::geometry::geometry_definitions_halo2::H2Prt>,
    /// Halo 2: the function whose value above nothing turns on the model's
    /// hologram shader.
    pub hologram_control: Option<String>,
    /// Halo 2: how each variant orders its regions among the transparents,
    /// by variant.
    pub region_sort_orders: Vec<crate::models::model_definitions_halo2::RegionSortOrders>,
    /// Halo 2 lens flares, on the markers of the object and what it holds.
    pub flares: Vec<crate::objects::lights_halo2::H2FlareAt>,
    /// Halo 2 sphere lights on the object and what it holds.
    pub point_lights: Vec<crate::objects::lights_halo2::H2PointLight>,
    pub gel_lights: Vec<crate::objects::lights_halo2::H2GelLight>,
    pub light_volumes: Vec<crate::effects::light_volumes_halo2::H2LightVolume>,
    pub contrails: Vec<crate::effects::contrails_halo2::H2ContrailAt>,
    pub liquids: Vec<crate::effects::liquid_halo2::H2LiquidAt>,
    /// The `decal` parts (and count of `colony` parts) of the effects the
    /// object's own attachments run, for a level to place (H2-FX-AUDIT).
    pub effect_decals: crate::effects::decals_halo2::H2EffectDecalsFound,
    /// Each model placement's constants (`c203` to `c207`), by batch.
    pub decorator_rigid: std::collections::BTreeMap<usize, [[f32; 4]; 5]>,
    /// Each batch's permutation's fade rate (`c53.x`), by batch.
    pub decorator_fade: std::collections::BTreeMap<usize, f32>,
}

impl H2Features {
    /// Where `batch` sorts on an object drawn as `variant`: its part's own
    /// place, its region moved by the variant's `sort order`.
    pub fn sort_position(&self, batch: &RenderModelBatch, variant: Option<usize>) -> Option<BatchSortPosition> {
        let mut place = batch.sort_position?;
        let order = variant.and_then(|variant| self.region_sort_orders.get(variant)?.get(&batch.region_name));
        place.farther += order.copied().unwrap_or(0.0);
        Some(place)
    }
}

use crate::models::model_features::{attached_feature, features};
use crate::models::models::{BatchSortPosition, RenderModelBatch};

features!(H2Features {
    flares => "h2.flares",
    point_lights => "h2.point_lights",
    gel_lights => "h2.gel_lights",
    light_volumes => "h2.light_volumes",
    contrails => "h2.contrails",
    liquids => "h2.liquids";
    skip prt, hologram_control, region_sort_orders, decorator_rigid, decorator_fade, effect_decals
});

// Lights and flares move when they animate (`object_moves`), and read their
// scale and the functions their channels name (`shader_input_names`).
attached_feature!(sprite values crate::objects::lights_halo2::H2FlareAt, moves: |at| at.animates(), inputs: |at| at.input_names().into_iter().collect());

attached_feature!(values crate::objects::lights_halo2::H2PointLight, moves: |at| at.animates(), inputs: |at| vec![at.scale_name()]);

attached_feature!(values crate::objects::lights_halo2::H2GelLight, moves: |at| at.animates(), inputs: |at| vec![at.scale_name()]);

// Halo 2's light volumes draw still at rest, unless an effect's event fades them.
attached_feature!(sprite crate::effects::light_volumes_halo2::H2LightVolume, moves: |at| at.moves(), inputs: |at| at.input_names().into_iter().collect());

attached_feature!(sprite crate::effects::contrails_halo2::H2ContrailAt, moves: |_at| true, inputs: |at| vec![at.scale_name()]);

attached_feature!(sprite crate::effects::liquid_halo2::H2LiquidAt, moves: |_at| true, inputs: |at| vec![at.scale_name()]);

#[cfg(test)]
mod tests {
    use super::*;

    /// A region moves only on an object drawn as the variant that says so.
    #[test]
    fn a_batch_sorts_by_the_shown_variants_order() {
        let place = BatchSortPosition { point: [1.0, 2.0, 3.0], node: 2, farther: 0.0 };
        let features = H2Features { region_sort_orders: vec![Default::default(), [("glass".to_owned(), 0.5)].into()], ..Default::default() };
        let batch = |region: &str, sort_position| RenderModelBatch { region_name: region.to_owned(), sort_position, ..Default::default() };
        let farther = |region, variant| features.sort_position(&batch(region, Some(place)), variant).map(|place| place.farther);
        assert_eq!(features.sort_position(&batch("glass", Some(place)), Some(1)), Some(BatchSortPosition { farther: 0.5, ..place }));
        for (region, variant) in [("glass", Some(0)), ("glass", None), ("glass", Some(2)), ("hull", Some(1))] {
            assert_eq!(farther(region, variant), Some(0.0), "{region} of variant {variant:?}");
        }
        assert_eq!(features.sort_position(&batch("glass", None), Some(1)), None, "a batch the sort measures itself");
    }
}
