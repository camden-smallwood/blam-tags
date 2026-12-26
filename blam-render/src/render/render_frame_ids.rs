//! What a stage or a target of a frame is for, as ids.
//!
//! A `StageId` names a purpose, not a game and not a place: the world's game tells the rest, and several stages of one
//! frame may share an id (32 casters are 32 `ShadowMap`). A target's id is unique in its frame.

/// An enum of ids with the text of each for labels, captures and logs. `numbered` adds the list by number.
macro_rules! ids {
    ($(#[$meta:meta])* $name:ident { $($variant:ident),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u16)]
        pub enum $name { $($variant),* }

        impl $name {
            /// For labels, captures and logs. Nothing compares it.
            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => stringify!($variant)),*
                }
            }
        }
    };
    (numbered $(#[$meta:meta])* $name:ident { $($variant:ident),* $(,)? }) => {
        ids! { $(#[$meta])* $name { $($variant),* } }

        impl $name {
            /// Every id at its own number.
            pub(crate) const ALL: &'static [Self] = &[$(Self::$variant),*];
        }
    };
}

ids! {
    /// What a stage of a frame does.
    StageId {
        // base
        Clear, ClearNormal, Sky, DepthPrepass, DepthPrepassFaded, StipplePattern, StippleObjects, StippleVolume,
        Decorators, DecoratorClear, DecoratorShadowMask, Imposters, ObjectImposters,
        Albedo, AlbedoFaded, AlbedoCopy, AlbedoDecals, ObjectAlbedoDecals, DecalsAlbedo, DecalsBump, DecalsLit, DecalsWater,
        SinglePass, SinglePassFar, SinglePassObjects, SinglePassMask, SinglePassComposite,
        StaticLighting, StaticLightingFaded, SkyTransparents, ShadowedTransparents, SolidParticles, Transparents,
        TransparentsBehind, Particles, CheapParticlesUpdate, CheapParticles, Trails, EffectScenery, DetailObjects,
        // Halo CE and Halo 2 layers
        MirrorClear, MirrorView, MirrorReflections, MirrorGlass, ReflectionMask, Objects, ObjectDecals, Lightmap,
        ObjectLightmap, LightmapProbe, StructureDiffuse, StructureTransparent, DecalsLight, DecalsPrimary, DecalsSecondary, SpecularLights,
        DynamicLights, LightAlbedo, LightDiffuse, LightSpecular, LightReceivers, TexAccum, Environment, DecalLayer, SelfIllumination, Overlay,
        DepthAsColor, FrameCopy, Hologram, HologramCopy,
        // lights and shadows
        ShadowMaskClear, ShadowDepthCopy, ShadowStencil, ShadowMap, ShadowBlurAcross, ShadowBlurDown, ShadowApply, SunShadowMap, SunShadowApply,
        SelfShadowMap, SelfShadowMask, SelfShadowApply, LightShadowMap, LightShadowBlur,
        ScreenLights, ScreenLightsSubtract, ForwardLights, ForwardLightsSubtract, RerenderLight, LightCones, ObjectLights,
        SsaoDepth, SsaoMask, SsaoMaskMax, SsaoStamp, SsaoBlur, SsaoApply,
        // fog, water, weather
        AtmosphericFog, FogTable, ScreenFog, FogScreen, PlanarFog, PatchyFogDepth, PatchyFogLayers, PatchyFog,
        VolumeFogClear, VolumeFogStencil, VolumeFogDepth, VolumeFogOverlap, VolumeFogBlur, VolumeFog,
        RippleApply, RippleSlope, WaterReflectionClear, WaterReflection, WaterCopy, WaterDepthCopy, WaterEdgeBlend, WaterTessellation, Water, WaterDepth,
        UnderwaterCopy, UnderwaterFog, Weather, WeatherPlates, RainShelter, Rain, Splashes,
        // effects on the picture
        CamoLightClear, CamoLight, BehindCopy, CamoDepth, Camo, CamoBloomSource, CamoBackdrop, BackdropMap, BackdropKeptClear, BackdropKept, Backdrop, Shield, ScopeScreen,
        DistortionAccumulate, DistortionCopy, DistortionApply, FirstPersonEffects, FlareCount, Flares, SunGlowMask, SunGlowCopy, SunGlowBlur, SunGlow,
        BloomSource, BloomThreshold, BloomThresholdLdr, BloomDown, BloomBlurAcross, BloomBlurDown, BloomAdd, Exposure,
        LightShaftsExtract, LightShaftsDown, LightShaftsMarch, LightShaftsAdd,
        Resolve, MotionBlur, DepthOfField, ScreenShaders, ScreenBlur, Composite, Fxaa, Visr, Gamma,
        // Reach's instance tests
        OcclusionTests, OcclusionPoll,
        // editor
        HelpersUnder, HelpersOver, Labels, Wireframe, PlainDepth, PlainOpaque, PlainTransparents, PlainEncode,
        CeFogScreenDepth, CeFogScreenCoverage,
        // the page of an object of Halo 3
        SoftFadeDepth,
    }
}

ids! {
    numbered
    /// What a target of a frame holds.
    TargetId {
        Albedo, Normal, Dark, TexAccum, DepthAsColor, Behind, BehindDepth, SecondCopy, Resolved, PostSource, Composited, PreviousPicture,
        ShadowMap, ShadowMapBlur, ShadowMask, ShadowVariance0, ShadowVariance1, SunShadowMap,
        SelfShadowMap, SelfShadowVariance0, SelfShadowVariance1, SelfShadowMask, LightShadowMap, LightShadowVariance,
        SsaoDepth, SsaoLow, SsaoMask, SsaoStencilMask,
        FogTable, PatchyOpticalDepth, PatchyColor, VolumeFog, VolumeFogScratch, VolumeFogDepth,
        RippleHeight, RippleSlope, WaterReflection, WaterDepth, MirrorColor, MirrorDepth, RainShelter,
        CamoLight, CamoBloomSource, Distortion, FlareCounts, ScopeScreen,
        SunGlowMask, SunGlowBlur, SunGlowScratch, LightShafts, LightShaftsScratch,
        BloomFull, BloomFullScratch, BloomHalf, BloomHalfScratch, BloomSmall, BloomSmallScratch,
        BloomTiny, BloomTinyScratch, BloomMini, BloomMiniScratch, Exposure, ExposureInput,
        HelpersDepth, Spare0, Spare1, RerenderShadowMap,
        HologramSurface, HologramDepth, HologramCombined, HologramBackground, LightShaftsTemp, DistortionSource,
        CeFogScreenDepth, CeFogScreenCoverage, BackdropMap, BackdropThrough, BackdropKept, BackdropKeptBehind,
        GammaSource, ShadowDepth, SoftFadeDepth,
        ScaledPicture, StillDisplacement, LightShadowDepth, TurnedNormal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_stands_at_its_own_number() {
        for (number, &id) in TargetId::ALL.iter().enumerate() {
            assert_eq!(id as usize, number, "{}", id.name());
        }
        assert_eq!(StageId::ShadowMap.name(), "ShadowMap");
    }
}
