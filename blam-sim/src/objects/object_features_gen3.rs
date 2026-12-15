//! Which of the loaded model's features are the gen3 games' own, by the path the load gate names, and
//! how each moves and what it reads.

/// What more than one of the gen3 games' objects bring to their previews:
/// Halo 3's, ODST's, Reach's and Halo 4's, each field naming those it is for.
#[derive(Debug, Clone, Default)]
pub struct Gen3Features {
    pub prt: Option<crate::geometry::geometry_definitions::Gen3Prt>,
    /// Reach's and Halo 4's cheap particle emitters, on their attached
    /// effects' parts.
    pub cheap_emitters: Vec<crate::effects::cheap_particles_reach::CheapEmitterAt>,
    /// The markers a Reach or Halo 4 unit's IK chains can reach for: its own
    /// and its held weapons', in bind space on the nodes they ride.
    pub ik_markers: Vec<crate::animations::animation_ik::solve::IkMarker>,
    pub flares: Vec<crate::effects::lens_flares_gen3::Gen3FlareAt>,
    pub light_volumes: Vec<crate::effects::light_volumes::Gen3LightVolumeAt>,
    pub strips: Vec<std::sync::Arc<crate::effects::strips::Gen3StripAt>>,
    pub screen_effects: Vec<crate::effects::screen_effect::Gen3ScreenEffectAt>,
    /// Halo 3's and ODST's water ripple parts (`rwrd`) on its attached
    /// effects, which a level turns into ripples on its water.
    pub ripples: Vec<crate::effects::ripples::Gen3RippleAt>,
}


use crate::models::model_features::{Feature, attached_feature, features};

features!(Gen3Features {
    cheap_emitters => "gen3.cheap_emitters",
    flares => "gen3.flares",
    light_volumes => "gen3.light_volumes",
    strips => "gen3.strips",
    screen_effects => "gen3.screen_effects";
    skip prt, ik_markers, ripples
});

attached_feature!(sprite crate::effects::lens_flares_gen3::Gen3FlareAt, moves: |at| at.animates(), inputs: |at| at.scale_names().into_iter().collect());

attached_feature!(sprite crate::effects::light_volumes::Gen3LightVolumeAt, moves: |at| at.animates(), inputs: |at| at.scale_names().into_iter().collect());

attached_feature!(sprite crate::effects::strips::Gen3StripAt, moves: |_at| true, inputs: |at| at.scale_names().into_iter().collect());

impl Feature for crate::effects::screen_effect::Gen3ScreenEffectAt {
    fn moves(&self) -> bool {
        true
    }

    fn inputs(&self, object: u8) -> Vec<&str> {
        if self.object != object {
            return Vec::new();
        }
        vec![self.scale_name()]
    }

    /// The object functions its falloffs read, offered after every screen
    /// effect's scale.
    fn late_inputs(&self, object: u8) -> Vec<&str> {
        if self.object != object {
            return Vec::new();
        }
        self.object_inputs().collect()
    }
}
