//! The recipes of the five game frames: the places a stage can take. Declaration order is draw order.
//!
//! A level and an object preview of a game share the enum; the object preview has fewer stages.

/// Halo CE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo1Slot {
    MirrorViews, Clear, Sky, Objects, ObjectDecals, Lightmap, Shadows, DynamicLights, DecalsLight, StructureDiffuse, DecalsPrimary,
    /// Pushed in this order: the specular of the map's lights (`SpecularLights`), then the mask.
    ReflectionMask,
    MirrorReflections, StructureTransparent, AtmosphericFog, FrameCopy, TransparentWater, DecalsWater, DetailObjects,
    /// Glass, mirror glass, particles, contrails and weather sorted together.
    Transparents, EffectScenery, Weather, FogScreen, HelpersUnder, LensFlares, SunGlow, ScreenEffects, HelpersOver,
}

/// Halo 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo2Slot {
    Clear, TexAccum, LightDiffuse, Lightmap, Decorators, ObjectLightmap, Environment, Shadows, SelfIllumination,
    /// Projected lights and their shadow maps.
    LightReceivers, Overlay, DecalsLate, Sky, AtmosphericFog,
    /// The game draws patchy fog here when the camera is below its plane, else at `PatchyFog`.
    PatchyFogEarly,
    FrameCopy, WaterReflection, Water, Weather, Transparents, Distortion, PatchyFog, LensFlares, HelpersUnder,
    Resolve, Bloom,
    /// The scenario's list: after the bloom, before the suns (Sapien `0xA6AA60`).
    ScreenEffects,
    SunGlow, Gamma, HelpersOver,
}

/// Halo 3 and ODST.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo3Slot {
    Clear, StipplePattern, Decorators, Albedo, ObjectAlbedoDecals, DecalsAlbedo, DecalsBump,
    /// The picture in a scope's glass: one full-screen stage of the engine's shader 60 over the middle half of the view,
    /// read as `ExternTexture::ScopeCamera`. Only there while a visible material asks for it.
    ScopeScreen,
    Ssao, AlbedoCopy,
    StaticLighting, DecalsLit, Shadows, Lights, WaterRipples, Water,
    /// Before the sky's transparents: opaque particles write depth.
    SolidParticles,
    SkyTransparents, DistortionMap, CamoLight, Transparents, DistortionApply, Shields, LensFlares, HelpersUnder,
    MotionBlur, DepthOfField, Bloom, Composite, LightShafts, ScreenEffects, AntiAliasing,
    /// ODST only; last on purpose.
    Visr, HelpersOver,
}

/// Halo: Reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReachSlot {
    Clear, DepthPrepass, StipplePattern, DepthPrepassFaded, Decorators, Imposters, SinglePass, SinglePassFar,
    Albedo, AlbedoFaded, OcclusionTests, ObjectAlbedoDecals, DecalsAlbedo, DecalsBump,
    /// As [`Halo3Slot::ScopeScreen`]: the end of `render_albedo` (Sapien `0x140B72E20`).
    ScopeScreen,
    ShadowMaskClear, Shadows, Ssao,
    /// Drawn again: the ambient occlusion stamp and the shadow boxes overwrite the pattern.
    StippleAgain,
    SinglePassMask, OcclusionPoll, SolidParticles, StaticLighting, StaticLightingFaded, DecalsLit,
    /// Sapien `0x140B723F0`: layer 2 on the lit scene, before screen-space lights.
    PreTransparentScreenEffects,
    ScreenLights, ShadowedLights,
    WaterRipples, Water, UnderwaterFog, FogTable, ScreenFog, PlanarFog, SkyTransparents, PatchyFogPrepass,
    CamoLight, Transparents,
    /// Sapien adds each shield to the sorted transparents (`0x140B9B3C0`
    /// through `render_transparent_add`, `0x140BB51C0`, its draw `0x140B9BB20`)
    /// that `render_transparents` (`0x140B74C80`) draws at `0x140B74DD2`:
    /// with them, before the cheap particles (`0x140B72726`).
    Shields,
    CheapParticles, Splashes, DistortionMap, DistortionApply, LensFlares, HelpersUnder,
    ScreenEffects, Bloom, Composite, AntiAliasing, HelpersOver,
}

/// Halo 4 and Halo 2 Anniversary multiplayer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo4Slot {
    /// Decorators, instance imposters, object imposters, in this order.
    Clear, StipplePattern, Decorators, Imposters, Albedo, Decals, AlbedoDecals, ShadowMaskClear,
    /// The sun's live shadow round the camera.
    FloatingShadows,
    Shadows, SelfShadows, DecoratorShadowMask,
    /// Or the holograms' surface, which a frame has in its place.
    VolumeFogMap, StaticLighting,
    /// Composite over the lit picture, never merged into it.
    SinglePassComposite,
    ShadowedTransparents, DynamicLights, ShadowedLights,
    /// Every subtracting light of every kind, after all adding ones.
    LightsSubtract, DecalsLit, UnderwaterCopy, WaterRipples, Water, WaterDepth, FogTable, ScreenFog, UnderwaterFog,
    SkyTransparents, PatchyFog, VolumeFogApply, SolidParticles, Transparents, CheapParticles, Splashes,
    DistortionMap, DistortionApply,
    /// What the first-person pass draws of the effects (`0x140C71F50`).
    FirstPersonEffects,
    LensFlares, HelpersUnder, ScreenEffects, LightShafts, Bloom, Composite, AntiAliasing, HelpersOver,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ascending<T: Ord + std::fmt::Debug>(slots: &[T]) {
        for pair in slots.windows(2) {
            assert!(pair[0] < pair[1], "{:?} must come before {:?}", pair[0], pair[1]);
        }
    }

    /// Halo CE's `render_window`: the decal layers round the diffuse
    /// multiply, the transparent structure before the fog pass, the water
    /// after the frame copy, then the sorted transparents.
    #[test]
    fn the_level_frame_follows_render_window() {
        ascending(&[
            Halo1Slot::Clear,
            Halo1Slot::Objects,
            Halo1Slot::ObjectDecals,
            Halo1Slot::Lightmap,
            Halo1Slot::DecalsLight,
            Halo1Slot::StructureDiffuse,
            Halo1Slot::DecalsPrimary,
            Halo1Slot::ReflectionMask,
            Halo1Slot::MirrorReflections,
            Halo1Slot::StructureTransparent,
            Halo1Slot::AtmosphericFog,
            Halo1Slot::FrameCopy,
            Halo1Slot::TransparentWater,
            Halo1Slot::DecalsWater,
            Halo1Slot::Transparents,
        ]);
    }

    /// Reach Sapien `player_view_render` (`0x140B71A30`) draws the lens
    /// flares (`0x140B728C9`) after the rain and the distortion apply, and
    /// before `postprocess_window` (`0x140B729B1`).
    #[test]
    fn reach_flares_follow_the_sprites_and_come_before_the_bloom() {
        ascending(&[
            ReachSlot::Transparents,
            ReachSlot::CheapParticles,
            ReachSlot::Splashes,
            ReachSlot::DistortionApply,
            ReachSlot::LensFlares,
            ReachSlot::ScreenEffects,
            ReachSlot::Bloom,
            ReachSlot::Composite,
        ]);
    }

    /// Reach Sapien draws the shields among the sorted transparents
    /// (`render_transparents`, `0x140B74C80`, called at `0x140B72713`), so
    /// before the cheap particles (`0x140B72726`), the splashes and the
    /// distortion.
    #[test]
    fn reach_shields_draw_with_the_transparents() {
        ascending(&[
            ReachSlot::Transparents,
            ReachSlot::Shields,
            ReachSlot::CheapParticles,
            ReachSlot::Splashes,
            ReachSlot::DistortionMap,
            ReachSlot::DistortionApply,
        ]);
    }

    /// Halo 4 Sapien `0x140C70460` draws the lens flares (`0x140C713E3`)
    /// after the transparents, the distortion apply and the first-person pass
    /// (`0x140C71F50`), before the postprocess reads the light.
    #[test]
    fn halo4_flares_come_after_the_transparents_and_before_the_bloom() {
        ascending(&[
            Halo4Slot::Transparents,
            Halo4Slot::DistortionApply,
            Halo4Slot::FirstPersonEffects,
            Halo4Slot::LensFlares,
            Halo4Slot::LightShafts,
            Halo4Slot::Bloom,
            Halo4Slot::Composite,
        ]);
    }

    /// Sapien `0x140C70460`: the ripples after the lights, just before the
    /// water that reads them.
    #[test]
    fn halo4_draws_the_ripples_before_the_water() {
        ascending(&[Halo4Slot::DynamicLights, Halo4Slot::WaterRipples, Halo4Slot::Water, Halo4Slot::WaterDepth]);
    }

    /// The sun glow is drawn over the bloomed picture and the screen effects,
    /// before the gamma; Halo CE's after its lens flares.
    #[test]
    fn the_sun_glow_comes_after_the_bloom_and_the_flares() {
        ascending(&[Halo2Slot::LensFlares, Halo2Slot::Bloom, Halo2Slot::ScreenEffects, Halo2Slot::SunGlow, Halo2Slot::Gamma]);
        ascending(&[Halo1Slot::Transparents, Halo1Slot::LensFlares, Halo1Slot::SunGlow, Halo1Slot::ScreenEffects]);
    }
}
