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
    FrameCopy, WaterReflection, Water, Weather, Transparents, Particles, Distortion, PatchyFog, LensFlares, HelpersUnder,
    Resolve, Bloom, SunGlow, ScreenEffects, Gamma, HelpersOver,
}

/// Halo 3 and ODST.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo3Slot {
    Clear, StipplePattern, Decorators, Albedo, ObjectAlbedoDecals, DecalsAlbedo, DecalsBump,
    /// The picture in a scope's glass: one full-screen stage of the engine's shader 60 over the middle half of the view,
    /// read as `ExternTexture::ScopeCamera`. Only there while a visible material asks for it.
    ScopeScreen,
    Ssao, AlbedoCopy,
    StaticLighting, DecalsLit,
    /// Halo 3 clears the dither bits under all shadow boxes once, before the first apply.
    ShadowStencil,
    Shadows, Lights, WaterRipples, Water,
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
    Albedo, AlbedoFaded, OcclusionTests, ObjectAlbedoDecals, DecalsAlbedo, DecalsBump, ShadowMaskClear, Shadows, Ssao,
    /// Drawn again: the ambient occlusion stamp and the shadow boxes overwrite the pattern.
    StippleAgain,
    SinglePassMask, OcclusionPoll, SolidParticles, StaticLighting, StaticLightingFaded, DecalsLit,
    /// Sapien `0x140B723F0`: layer 2 on the lit scene, before screen-space lights.
    PreTransparentScreenEffects,
    ScreenLights, ShadowedLights,
    WaterRipples, Water, UnderwaterFog, FogTable, ScreenFog, PlanarFog, SkyTransparents, PatchyFogPrepass,
    CamoLight, Transparents, CheapParticles, Splashes, DistortionMap, DistortionApply, Shields, LensFlares, HelpersUnder,
    ScreenEffects, Bloom, Composite, AntiAliasing, HelpersOver,
}

/// Halo 4 and Halo 2 Anniversary multiplayer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Halo4Slot {
    /// Decorators, instance imposters, object imposters, in this order.
    Clear, StipplePattern, Decorators, Imposters, Albedo, Decals, AlbedoDecals, ShadowMaskClear,
    /// The sun's live shadow round the camera.
    FloatingShadows,
    Shadows, SelfShadows, DecoratorShadowMask, VolumeFogMap, StaticLighting,
    /// Composite over the lit picture, never merged into it.
    SinglePassComposite,
    ShadowedTransparents, DynamicLights, ShadowedLights,
    /// Every subtracting light of every kind, after all adding ones.
    LightsSubtract, DecalsLit, UnderwaterCopy, Water, WaterDepth, FogTable, ScreenFog, UnderwaterFog,
    SkyTransparents, PatchyFog, VolumeFogApply, SolidParticles, CamoCopy, Transparents, CheapParticles, Splashes, Holograms, Camo, Shields,
    DistortionMap, DistortionApply, LensFlares, HelpersUnder, ScreenEffects, LightShafts, Bloom, Composite, AntiAliasing, HelpersOver,
}
