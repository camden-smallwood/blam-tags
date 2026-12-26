//! The dx9 shader layers a pass draws in, and Halo 2's template layer names and implementations.

/// A layer the preview draws, in the order the game's `render_scene` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9Layer {
    Texaccum,
    /// A late fill of the texaccum target, drawn to it per light in the game,
    /// for shaders whose color changes rather than sitting in a base map.
    LightAlbedo,
    /// The fallback for a scene with no lightmaps, which adds the default
    /// lights on top.
    Lightmap,
    /// The object path in a level with lightmaps; see `H2_OBJECT_LIGHTMAP_IMPLEMENTATION`.
    ObjectLightmap,
    /// A level surface whose light is in a lightmap image.
    LightmapPerPixel,
    /// A level surface whose light is in its vertices.
    LightmapPerVertex,
    /// Precomputed radiance transfer, for the shaders with no lightmap pass.
    Prt,
    Environment,
    /// Render layer 20, which the game draws after the environment map for
    /// the world, its objects and a camouflage node (MCC Sapien `0x82E860`,
    /// `0x81F1B0`).
    Decal,
    SelfIllumination,
    Overlay,
    LightDiffuse,
    /// `LightDiffuse` for a light of another `diffuse contrast`: `high`.
    LightDiffuseHigh,
    /// `low`.
    LightDiffuseLow,
    /// `very low`.
    LightDiffuseVeryLow,
    /// A frustum light's gel pass, drawn once per light.
    LightGel,
    /// A frustum light with specular: its diffuse pass's first implementation.
    LightFrustum,
    /// What `shadow_apply_combined`'s third implementation leaves in the frame's
    /// alpha for `LightFrustum`.
    GelMask,
    LightSpecular,
    Hologram,
    /// Takes over from every other opaque layer while camo is on.
    ActiveCamo,
    /// Render layer 16 with the planar fog and the atmospheric fog.
    FogPlanar,
    /// The atmospheric fog alone.
    FogAtmosphericOnly,
    /// The planar fog alone.
    FogPlanarOnly,
    /// The shore, whose alpha the water that is drawn next blends by.
    WaterEdgeBlend,
    Transparent,
    /// A mask written to the frame's alpha, for the glow drawn from it.
    Bloom,
    /// What a surface draws into a shadow's map.
    ShadowCaster,
    /// Not the game's: see `dx9_shadow_passes`.
    ShadowMask,
    /// Darkens what the lit pass drew by a shadow's map.
    ShadowApply,
}

pub const DX9_LAYER_COUNT: usize = 30;

impl Dx9Layer {
    pub const ALL: [Self; DX9_LAYER_COUNT] = [
        Self::Texaccum,
        Self::LightAlbedo,
        Self::Lightmap,
        Self::ObjectLightmap,
        Self::LightmapPerPixel,
        Self::LightmapPerVertex,
        Self::Prt,
        Self::Environment,
        Self::Decal,
        Self::SelfIllumination,
        Self::Overlay,
        Self::LightDiffuse,
        Self::LightDiffuseHigh,
        Self::LightDiffuseLow,
        Self::LightDiffuseVeryLow,
        Self::LightGel,
        Self::LightFrustum,
        Self::GelMask,
        Self::LightSpecular,
        Self::Hologram,
        Self::ActiveCamo,
        Self::FogPlanar,
        Self::FogAtmosphericOnly,
        Self::FogPlanarOnly,
        Self::WaterEdgeBlend,
        Self::Transparent,
        Self::Bloom,
        Self::ShadowCaster,
        Self::ShadowMask,
        Self::ShadowApply,
    ];
}

// `ALL` lists every layer once, in declaration order, so `layer as usize`
// indexes it and the arrays sized by `DX9_LAYER_COUNT`: a layer added to the
// enum but not to `ALL` (or out of order) fails to compile.
const _: () = {
    let mut at = 0;
    while at < DX9_LAYER_COUNT {
        assert!(Dx9Layer::ALL[at] as usize == at);
        at += 1;
    }
    assert!(Dx9Layer::ShadowApply as usize + 1 == DX9_LAYER_COUNT);
};
