//! What Halo CE keeps running for each of the renderer's slots: its effects'
//! and widgets' simulations.

/// Halo CE's simulations for one slot, which run on from frame to frame.
#[derive(Default)]
pub struct CeSimulations {
    pub contrails: crate::effects::contrails_halo1::CeContrailField,
    pub glows: crate::objects::widgets_halo1::CeGlowField,
    pub flags: crate::objects::flags_halo1::CeFlagField,
    /// The effects' particles, systems and lights.
    pub particles: crate::effects::effects_halo1::CeParticleField,
    /// The attached particle systems.
    pub pctl: crate::effects::particle_systems_halo1::CeParticleSystemField,
}

impl CeSimulations {
}
