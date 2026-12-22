//! Halo CE uses different specular receiver entries for spot and point lights.

use blam_sim::objects::lights_halo1::light::CeLightDefinition;
use blam_sim::objects::object_attachments_halo1::halo1_specular_is_point;

pub(super) fn is_spot(definition: &CeLightDefinition) -> bool {
    !halo1_specular_is_point(definition)
}
