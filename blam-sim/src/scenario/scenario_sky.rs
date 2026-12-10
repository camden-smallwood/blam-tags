//! The scenario's skies and the sky attached to each cluster (Ares
//! `scenario/scenario_sky.cpp`). Owned by package E-A.

use crate::tag_files::TagRef;

/// One of the scenario's skies. Fields beyond these: E-A.
#[derive(Debug, Clone, Default)]
pub struct ScenarioSky {
    pub sky: Option<TagRef>,
}
