//! The `light` tag of every game: one definition, read once after the game's
//! load step, for a level, a preview of one object, an effect and an outline
//! alike. What a game keeps and how it shines is its own, in a file each; here
//! is what all of them answer.
//!
//! Halo CE and Halo 2 have theirs in [`lights_halo1`] and [`lights_halo2`], Halo
//! 3 and ODST in [`object_lights_halo3`], Reach and Campaign Evolved in
//! [`object_lights_reach`], Halo 4 and Halo 2 Anniversary in
//! [`object_lights_halo4`].
//!
//! [`lights_halo1`]: crate::objects::lights_halo1
//! [`lights_halo2`]: crate::objects::lights_halo2
//! [`object_lights_halo3`]: crate::objects::object_lights_halo3
//! [`object_lights_reach`]: crate::objects::object_lights_reach
//! [`object_lights_halo4`]: crate::objects::object_lights_halo4

use crate::effects::effect_world::CarriedNow;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::objects::lights::Halo3Light;
use crate::objects::lights_halo1::dynamic_light::CeLitLight;
use crate::objects::lights_halo1::light::CeLightDefinition;
use crate::objects::lights_halo2::light::{H2LightDefinition, H2LitLight};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_lights_halo3::H3LightDefinition;
use crate::objects::object_lights_halo4::{H4LightDefinition, H4LitLight};
use crate::objects::object_lights_reach::{ReachLightDefinition, ReachLitLight};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};
use blam_tags::TagFunction;
use blam_tags::game::GameId;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

pub use crate::objects::object_lights_reach::{CheapFalloff, CheapLightDefinition};

/// `allow shadows and gels`, and what older layouts label it.
pub const SHADOWS_AND_GELS: [&str; 3] = ["allow shadows and gels", "allow shadows", "expensive light"];

/// One `light` tag after its load step. The variants keep each game's own fields
/// and math.
#[derive(Debug, Clone)]
pub enum LightDefinition {
    Halo1(CeLightDefinition),
    Halo2(H2LightDefinition),
    /// Halo 3 and ODST.
    Halo3(H3LightDefinition),
    /// Reach and Campaign Evolved.
    Reach(ReachLightDefinition),
    /// Halo 4 and Halo 2 Anniversary.
    Halo4(H4LightDefinition),
}

/// A light as it shines this step, one record per game family.
#[derive(Debug, Clone)]
pub enum LitLight {
    Halo1(CeLitLight),
    Halo2(H2LitLight),
    Halo3(Halo3Light),
    Reach(ReachLitLight),
    Halo4(H4LitLight),
}

impl RuntimeTag for LightDefinition {
    type Params = ();
    /// Beside the cheap lights: over its lens flare, under the effects that make
    /// lights.
    const LAYER: u8 = 38;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        match cx.game() {
            Some(GameId::HaloCe) => CeLightDefinition::read(cx).map(Self::Halo1),
            Some(GameId::Halo2) => H2LightDefinition::read(cx).map(Self::Halo2),
            Some(GameId::Halo3 | GameId::Halo3Odst) => H3LightDefinition::read(cx).map(Self::Halo3),
            Some(GameId::HaloReach | GameId::CampaignEvolved) => ReachLightDefinition::read(cx).map(Self::Reach),
            Some(GameId::Halo4 | GameId::Halo2Amp) => H4LightDefinition::read(cx).map(Self::Halo4),
            Some(GameId::Halo5 | GameId::HaloCeSpeartest) | None => {
                Err(TagLoadError::NotUsable { file: format!("{}.light", cx.key().name), why: "no game whose lights are known has this layout".into() })
            }
        }
    }

    fn heap_bytes(&self) -> usize {
        // The curves are nearly all of it; the flare counts for itself.
        let tag = |tag: &TagReference| tag.path.capacity();
        let curves = |count: usize| count * size_of::<TagFunction>();
        match self {
            Self::Halo1(light) => tag(&light.tag) + light.gel.as_ref().map_or(0, tag) + light.secondary_gel.as_ref().map_or(0, tag),
            Self::Halo2(light) => {
                tag(&light.tag)
                    + light.gel.iter().chain(light.frustum.iter().filter_map(|frustum| frustum.gel.as_ref()))
                        .map(|image| tag(&image.bitmap)).sum::<usize>()
                    + light.light_volume.as_ref().map_or(0, tag)
                    + curves(usize::from(light.color_animation.is_some()) + usize::from(light.brightness_animation.is_some()))
            }
            Self::Halo3(light) => tag(&light.tag) + curves(2),
            Self::Reach(light) => tag(&light.tag) + curves(2),
            Self::Halo4(light) => tag(&light.tag) + curves(4),
        }
    }
}

impl LightDefinition {
    /// The flare it submits while it shines.
    pub fn flare(&self) -> Option<&Arc<LensFlareDefinition>> {
        match self {
            Self::Halo1(light) => light.flare.as_ref(),
            Self::Halo2(light) => light.flare.as_ref(),
            Self::Halo3(light) => light.flare.as_ref(),
            Self::Reach(light) => light.flare.as_ref(),
            Self::Halo4(light) => light.flare.as_ref(),
        }
    }

    /// The object functions its own curves name. The scale its attachment gives
    /// it is not among them.
    pub fn function_names(&self) -> &[FunctionName] {
        match self {
            Self::Halo3(light) => light.function_names(),
            Self::Reach(light) => light.function_names(),
            // Halo CE's and Halo 2's go by their attachment's scale alone, and
            // Halo 4 looks the names in its curves up on no object.
            Self::Halo1(_) | Self::Halo2(_) | Self::Halo4(_) => &[],
        }
    }

    /// Largest sphere it can ever light from its place `now`, for clusters.
    pub fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        match self {
            Self::Halo1(light) => light.reach(now),
            Self::Halo2(light) => light.reach(now),
            Self::Halo3(light) => light.reach(now),
            Self::Reach(light) => light.reach(now),
            Self::Halo4(light) => light.reach(now),
        }
    }

    /// Whether it changes with time alone where an object carries it.
    pub fn animates(&self) -> bool {
        match self {
            Self::Halo1(light) => light.animates(),
            Self::Halo2(light) => light.animates(),
            Self::Halo3(light) => light.animates(),
            Self::Reach(light) => light.animates(),
            Self::Halo4(light) => light.animates(),
        }
    }

    /// Whether it leaves the object unlit that it hangs on: Halo CE's `don't
    /// light own object`, Halo 2's `ignore parent object` with `ignore all
    /// parents` (Sapien `0x814DC0`). It lights every other thing. One that an
    /// effect made hangs on nothing in Halo 2 (Sapien `0x9F7250`), so it lights
    /// the object too.
    pub fn spares_own_object(&self, made_by_effect: bool) -> bool {
        match self {
            Self::Halo1(light) => light.dont_light_own_object,
            Self::Halo2(light) => !light.lights_model && !made_by_effect,
            Self::Halo3(_) | Self::Reach(_) | Self::Halo4(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::test_kits;
    use blam_tags::TagFile;

    /// A `light` reads by its own game's rules, from a tag with nothing in it.
    /// Those of Reach and Halo 4 want their functions.
    #[test]
    fn each_game_reads_its_own_light() {
        for (game, folder) in [
            (GameId::HaloCe, "haloce_mcc"),
            (GameId::Halo2, "halo2_mcc"),
            (GameId::Halo3, "halo3_mcc"),
            (GameId::Halo3Odst, "halo3odst_mcc"),
        ] {
            let tag = TagFile::new(blam_tags::test_kits::definition(&format!("{folder}/light.json"))).expect("a definition");
            let kit = test_kits::documents(game, vec![(b"ligh", r"lights\empty", tag)]);
            let light = kit.tags().runtime::<LightDefinition>((b"ligh", r"lights\empty"), &()).expect("it reads");
            let same = kit.tags().runtime::<LightDefinition>((b"ligh", r"LIGHTS\EMPTY"), &()).expect("the same runtime definition");
            assert!(Arc::ptr_eq(&light, &same), "{game:?}");
            let own = match &*light {
                LightDefinition::Halo1(_) => game == GameId::HaloCe,
                LightDefinition::Halo2(_) => game == GameId::Halo2,
                LightDefinition::Halo3(_) => matches!(game, GameId::Halo3 | GameId::Halo3Odst),
                LightDefinition::Reach(_) | LightDefinition::Halo4(_) => false,
            };
            assert!(own, "{game:?}");
            assert!(light.flare().is_none() && !light.spares_own_object(false), "{game:?}");
        }
    }
}
