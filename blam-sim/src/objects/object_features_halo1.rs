//! Which of the loaded model's features are Halo CE's own, by the path the load gate names, and how each
//! moves and what it reads.

/// What a Halo CE material carries beside the shader it names.
#[derive(Debug, Clone, Default)]
pub struct CeFeatures {
    /// Halo CE: the lens flares of the object and what it holds.
    pub lights: Vec<crate::objects::lights_halo1::CeLight>,
    /// Halo CE: the antennas among the object's widgets.
    pub antennas: Vec<crate::objects::antennas::antenna_halo1::CeAntenna>,
    /// Halo CE effects the object's attachments hang on it, then those it
    /// names for its events.
    pub effects: Vec<crate::effects::effects_halo1::CeEffectAt>,
    /// Halo CE weapons whose triggers the panel fires: the opened one, or
    /// the one the opened unit holds.
    pub firing: Vec<crate::items::weapons_halo1::CeWeaponFiring>,
    pub contrails: Vec<crate::effects::contrails_halo1::CeContrailAt>,
    pub light_volumes: Vec<crate::objects::widgets_halo1::CeLightVolume>,
    pub lightning: Vec<crate::objects::widgets_halo1::CeLightning>,
    pub glows: Vec<crate::objects::widgets_halo1::CeGlow>,
    pub flags: Vec<crate::objects::flags_halo1::CeFlagAt>,
    pub particle_systems: Vec<crate::effects::particle_systems_halo1::CeParticleSystemAt>,
}


use crate::models::model_features::{Feature, features};

features!(CeFeatures {
    lights => "ce.lights",
    antennas => "ce.antennas",
    effects => "ce.effects",
    contrails => "ce.contrails",
    light_volumes => "ce.light_volumes",
    lightning => "ce.lightning",
    glows => "ce.glows",
    flags => "ce.flags",
    particle_systems => "ce.particle_systems";
    skip firing
});

// Halo CE's features take their inputs from the object's A to D outputs, not
// from Halo 2's function names; an effect runs at rest only when no event
// plays it.
impl Feature for crate::objects::antennas::antenna_halo1::CeAntenna {
    const SPRITE: bool = true;
}

impl Feature for crate::objects::lights_halo1::CeLight {
    const SPRITE: bool = true;
}

impl Feature for crate::objects::widgets_halo1::CeLightVolume {
    const SPRITE: bool = true;
}

impl Feature for crate::effects::effects_halo1::CeEffectAt {
    const SPRITE: bool = true;

    /// An event's effect runs only when played, and asks for frames then.
    fn moves(&self) -> bool {
        self.event.is_none()
    }
}

impl Feature for crate::effects::contrails_halo1::CeContrailAt {
    const SPRITE: bool = true;

    fn moves(&self) -> bool {
        true
    }
}

impl Feature for crate::objects::widgets_halo1::CeLightning {
    const SPRITE: bool = true;

    fn moves(&self) -> bool {
        true
    }
}

impl Feature for crate::objects::widgets_halo1::CeGlow {
    const SPRITE: bool = true;

    fn moves(&self) -> bool {
        true
    }
}

impl Feature for crate::objects::flags_halo1::CeFlagAt {
    fn moves(&self) -> bool {
        true
    }
}

impl Feature for crate::effects::particle_systems_halo1::CeParticleSystemAt {
    const SPRITE: bool = true;

    fn moves(&self) -> bool {
        true
    }
}
