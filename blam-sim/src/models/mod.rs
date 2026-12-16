//! Models (Ares `models/`): render models' markers and nodes, and a loaded
//! model's products: its geometry, materials, levels of detail and stand-ins.
pub mod render_model_markers;
pub mod imposter_models_reach;
#[allow(clippy::module_inception)]
pub mod models;
#[cfg(feature = "iostore")]
pub mod models_campaign_evolved;
pub mod model_definitions;
pub mod model_definitions_halo2;
pub mod render_model_definitions_dx9;
pub mod render_models;
pub mod render_models_dx9;
pub mod render_models_merge;
pub mod model_features;
