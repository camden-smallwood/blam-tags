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


use crate::models::model_features::{attached_feature, features};

features!(H2Features {
    flares => "h2.flares",
    point_lights => "h2.point_lights",
    gel_lights => "h2.gel_lights",
    light_volumes => "h2.light_volumes",
    contrails => "h2.contrails",
    liquids => "h2.liquids";
    skip prt, hologram_control, decorator_rigid, decorator_fade, effect_decals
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
