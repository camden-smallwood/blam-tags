//! What Halo CE keeps running for each of the renderer's slots: its effects'
//! and widgets' simulations.

/// Halo CE's simulations for one slot, which run on from frame to frame.
#[derive(Default)]
pub struct CeSimulations {
    pub contrails: crate::effects::halo1::contrails::CeContrailField,
    pub glows: crate::effects::halo1::widgets::CeGlowField,
    pub flags: crate::effects::halo1::flags::CeFlagField,
    /// The effects' particles, systems and lights.
    pub particles: crate::effects::halo1::effects::CeParticleField,
    /// The attached particle systems.
    pub pctl: crate::effects::halo1::particle_systems::CeParticleSystemField,
}

impl CeSimulations {
}
