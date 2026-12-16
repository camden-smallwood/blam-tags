//! The render-method enums: entry points, sort layers, parameter and
//! animated-parameter types, externs, sampler modes, blend modes and
//! render-method classes.

/// `global_render_method_flags_defintion` (word_flags, schema `shader
/// flags*`). Readonly/tool-derived render-state hints.
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u16)]
pub enum GlobalRenderMethodFlags {
    #[strum(serialize = "don't fog me")] DontFogMe = 0,
    #[strum(serialize = "use custom setting")] UseCustomSetting = 1,
    #[strum(serialize = "calculate Z camera")] CalculateZCamera = 2,
    // Reach, read by `render_model_postprocess`: the first keeps a part out
    // of the shield pass; the second draws it only in the shield pass, so
    // the normal passes skip it.
    #[strum(serialize = "never render for shields")] NeverRenderForShields = 3,
    #[strum(serialize = "only render for shields")] OnlyRenderForShields = 4,
}

/// `global_sort_layer_enum_defintion` (char_enum, schema `sort layer*`).
/// Transparent draw-order bucket. Ordered by discriminant.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(i8)]
pub enum GlobalSortLayer {
    #[default]
    #[strum(serialize = "invalid")] Invalid = 0,
    #[strum(serialize = "pre-pass")] PrePass = 1,
    #[strum(serialize = "normal")] Normal = 2,
    #[strum(serialize = "post-pass")] PostPass = 3,
}

/// `global_render_method_runtime_flags_defintion` (byte_flags, schema
/// `runtime flags!`). Runtime-resolved; 0 in source tags.
#[derive(Clone, Copy, PartialEq, Eq, Debug,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
#[repr(u8)]
pub enum GlobalRenderMethodRuntimeFlags {
    #[strum(serialize = "use VS with misc")] UseVsWithMisc = 0,
}
// =============================================================================
// Enums
// =============================================================================

/// Parameter data type (`render_method_parameter_type_enum`). Mirrors
/// Ares `e_render_method_parameter_type`. Resolved by embedded schema
/// name; `value`/`switch` are cross-build aliases for `real`/`int`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum RenderMethodParameterType {
    #[strum(serialize = "bitmap")]                       Bitmap    = 0,
    #[strum(serialize = "color")]                        Color     = 1,
    #[strum(serialize = "real", serialize = "value")]    Real      = 2,
    #[strum(serialize = "int", serialize = "switch")]    Int       = 3,
    #[strum(serialize = "bool")]                         Bool      = 4,
    #[strum(serialize = "argb color")]                   ArgbColor = 5,
}

/// Per-channel target for an animated parameter's evaluated function
/// output. Mirrors Ares `e_render_method_animated_parameter_type` (the
/// MCC tag schema only encodes the first 9; runtime extends to 15).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum RenderMethodAnimatedParameterType {
    #[strum(serialize = "value")]         Value         = 0,
    #[strum(serialize = "color")]         Color         = 1,
    #[strum(serialize = "scale uniform")] ScaleUniform  = 2,
    #[strum(serialize = "scale x")]       ScaleX        = 3,
    #[strum(serialize = "scale y")]       ScaleY        = 4,
    #[strum(serialize = "translation x")] TranslationX  = 5,
    #[strum(serialize = "translation y")] TranslationY  = 6,
    #[strum(serialize = "frame index")]   FrameIndex    = 7,
    #[strum(serialize = "alpha")]         Alpha         = 8,
}

/// What a classic Halo 2 shader animation property drives: the halo2_mcc
/// `shader_animation_property_block` `type` enum (`type_2`, extracted from
/// tool.exe). Resolved by option name, so the stored index never matters.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum Halo2ShaderAnimationType {
    #[strum(serialize = "bitmap scale uniform")]   BitmapScaleUniform  = 0,
    #[strum(serialize = "bitmap scale x")]         BitmapScaleX        = 1,
    #[strum(serialize = "bitmap scale y")]         BitmapScaleY        = 2,
    #[strum(serialize = "bitmap scale z")]         BitmapScaleZ        = 3,
    #[strum(serialize = "bitmap translation x")]   BitmapTranslationX  = 4,
    #[strum(serialize = "bitmap translation y")]   BitmapTranslationY  = 5,
    #[strum(serialize = "bitmap translation z")]   BitmapTranslationZ  = 6,
    #[strum(serialize = "bitmap rotation angle")]  BitmapRotationAngle = 7,
    #[strum(serialize = "bitmap rotation axis x")] BitmapRotationAxisX = 8,
    #[strum(serialize = "bitmap rotation axis y")] BitmapRotationAxisY = 9,
    #[strum(serialize = "bitmap rotation axis z")] BitmapRotationAxisZ = 10,
    #[strum(serialize = "value")]                  Value               = 11,
    #[strum(serialize = "color")]                  Color               = 12,
    #[strum(serialize = "bitmap index")]           BitmapIndex         = 13,
}

/// Engine-bound parameter source. Mirrors Ares `e_render_method_extern`
/// — 49 H3 entries — then the Gen3 remaster additions, then the names the
/// shipped H3 tags turn out to offer that Ares' list does not.
///
/// The set is the union across games on purpose: `source extern` resolves by the
/// name embedded in the tag, so a name with no variant here is a panic, not a
/// fallback. Add rather than reorder.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum RenderMethodExtern {
    #[strum(serialize = "none")]                             None                                 = 0,
    #[strum(serialize = "texaccum target")]                  TextureGlobalTargetTexaccum          = 1,
    #[strum(serialize = "normal target")]                    TextureGlobalTargetNormal            = 2,
    #[strum(serialize = "z target")]                         TextureGlobalTargetZ                 = 3,
    #[strum(serialize = "shadow 1 target")]                  TextureGlobalTargetShadowBuffer1     = 4,
    #[strum(serialize = "shadow 2 target")]                  TextureGlobalTargetShadowBuffer2     = 5,
    #[strum(serialize = "shadow 3 target")]                  TextureGlobalTargetShadowBuffer3     = 6,
    #[strum(serialize = "shadow 4 target")]                  TextureGlobalTargetShadowBuffer4     = 7,
    #[strum(serialize = "texture camera target")]            TextureGlobalTargetTextureCamera     = 8,
    #[strum(serialize = "reflection target")]                TextureGlobalTargetReflection        = 9,
    #[strum(serialize = "refraction target")]                TextureGlobalTargetRefraction        = 10,
    #[strum(serialize = "lightprobe texture")]               TextureLightprobeTexture             = 11,
    #[strum(serialize = "dominant light intensity texture")] TextureDominantLightIntensityMap     = 12,
    #[strum(serialize = "unused 1")]                         TextureUnused1                       = 13,
    #[strum(serialize = "unused 2")]                         TextureUnused2                       = 14,
    #[strum(serialize = "change color primary")]             ObjectChangeColorPrimary             = 15,
    #[strum(serialize = "change color secondary")]           ObjectChangeColorSecondary           = 16,
    #[strum(serialize = "change color tertiary")]            ObjectChangeColorTertiary            = 17,
    #[strum(serialize = "change color quaternary")]          ObjectChangeColorQuaternary          = 18,
    #[strum(serialize = "change color quinary")]             ObjectChangeColorQuinary             = 19,
    #[strum(serialize = "emblem color background")]          ObjectEmblemColorBackground          = 20,
    #[strum(serialize = "emblem color primary")]             ObjectEmblemColorPrimary             = 21,
    #[strum(serialize = "emblem color secondary")]           ObjectEmblemColorSecondary           = 22,
    #[strum(serialize = "dynamic environment map 1")]        TextureDynamicEnvironmentMap0        = 23,
    #[strum(serialize = "dynamic environment map 2")]        TextureDynamicEnvironmentMap1        = 24,
    #[strum(serialize = "cook torrance cc0236")]             TextureCookTorranceCc0236            = 25,
    #[strum(serialize = "cook torrance dd0236")]             TextureCookTorranceDd0236            = 26,
    #[strum(serialize = "cook torrance c78d78")]             TextureCookTorranceC78d78            = 27,
    #[strum(serialize = "light dir 0")]                      LightDir0                            = 28,
    #[strum(serialize = "light color 0")]                    LightColor0                          = 29,
    #[strum(serialize = "light dir 1")]                      LightDir1                            = 30,
    #[strum(serialize = "light color 1")]                    LightColor1                          = 31,
    #[strum(serialize = "light dir 2")]                      LightDir2                            = 32,
    #[strum(serialize = "light color 2")]                    LightColor2                          = 33,
    #[strum(serialize = "light dir 3")]                      LightDir3                            = 34,
    #[strum(serialize = "light color 3")]                    LightColor3                          = 35,
    #[strum(serialize = "unused 3")]                         TextureUnused3                       = 36,
    #[strum(serialize = "unused 4")]                         TextureUnused4                       = 37,
    #[strum(serialize = "unused 5")]                         TextureUnused5                       = 38,
    #[strum(serialize = "dynamic light gel 0")]              TextureDynamicLightGel0              = 39,
    #[strum(serialize = "flat envmap matrix x")]             FlatEnvmapMatrixX                    = 40,
    #[strum(serialize = "flat envmap matrix y")]             FlatEnvmapMatrixY                    = 41,
    #[strum(serialize = "flat envmap matrix z")]             FlatEnvmapMatrixZ                    = 42,
    #[strum(serialize = "debug tint")]                       DebugTint                            = 43,
    #[strum(serialize = "screen constants")]                 ScreenConstants                      = 44,
    #[strum(serialize = "active camo distortion texture")]   ActiveCamoDistortionTexture          = 45,
    #[strum(serialize = "scene ldr texture")]                SceneLdrTexture                      = 46,
    #[strum(serialize = "scene hdr texture")]                SceneHdrTexture                      = 47,
    #[strum(serialize = "water memexport addr")]             WaterMemoryExportAddress             = 48,
    #[strum(serialize = "tree animation timer")]             TreeAnimationTimer                   = 49,
    // Gen3 remaster externs (ODST/Reach/H4/H2A). Appended rather than inserted:
    // the rmop `source extern` decode matches by strum NAME, so these only need
    // unique indices here — the per-game schema index order differs and is the
    // index-only fields' concern, not this name-bearing one.
    #[strum(serialize = "depth constants")]                  DepthConstants                       = 50,
    #[strum(serialize = "camera forward")]                   CameraForward                        = 51,
    #[strum(serialize = "shadow mask")]                      ShadowMask                           = 52,
    #[strum(serialize = "dualvmf direction ps")]             DualVmfDirectionPs                   = 53,
    #[strum(serialize = "dualvmf intensity ps")]             DualVmfIntensityPs                   = 54,
    #[strum(serialize = "dualvmf direction vs")]             DualVmfDirectionVs                   = 55,
    #[strum(serialize = "dualvmf intensity vs")]             DualVmfIntensityVs                   = 56,
    #[strum(serialize = "gel texture of analytical light")]  GelTextureOfAnalyticalLight          = 57,
    #[strum(serialize = "cook torrance array")]              CookTorranceArray                    = 58,
    #[strum(serialize = "vmf diffuse table")]                VmfDiffuseTable                      = 59,
    #[strum(serialize = "vmf diffuse table vs")]             VmfDiffuseTableVs                    = 60,
    #[strum(serialize = "direction lut")]                    DirectionLut                         = 61,
    #[strum(serialize = "zonal rotation table")]             ZonalRotationTable                   = 62,
    #[strum(serialize = "phong specular table")]             PhongSpecularTable                   = 63,
    #[strum(serialize = "diffuse power specular table")]     DiffusePowerSpecularTable            = 64,
    #[strum(serialize = "wrinkle weights a")]                WrinkleWeightsA                      = 65,
    #[strum(serialize = "wrinkle weights b")]                WrinkleWeightsB                      = 66,
    #[strum(serialize = "static lighting previs")]           StaticLightingPrevis                 = 67,
    #[strum(serialize = "emblem bitmaps and data")]          EmblemBitmapsAndData                 = 68,
    // Names the *shipped H3 tags* offer that the Ares list above does not, taken
    // from the option lists embedded in the H3 editing kit's
    // `render_method_option` tags. Those are a different vintage of the schema: H3
    // predates the lightprobe/dominant-light externs and binds lightmaps and
    // irradiance maps instead, and its change-color set has animated variants.
    //
    // Appended, like the block above, because the decode matches by name. Three
    // H3 option tags select `bounding sphere` / `change color primary anim` /
    // `change color secondary anim`, and reading any of them used to panic in
    // `Enum::resolve` and take the caller down (the audit's E01c-02). It reports
    // now — which is the right thing for a reader and the wrong thing for
    // correctness, because an unmapped name reads as nothing rather than as a
    // failure. The list still has to be complete; `every_h3_source_extern_name_
    // resolves` below is what keeps it so.
    #[strum(serialize = "unused 0")]                         TextureUnused0                       = 69,
    #[strum(serialize = "lightmap")]                         TextureLightmap                      = 70,
    #[strum(serialize = "irradiance map red")]               TextureIrradianceMapRed              = 71,
    #[strum(serialize = "irradiance map green")]             TextureIrradianceMapGreen            = 72,
    #[strum(serialize = "irradiance map blue")]              TextureIrradianceMapBlue             = 73,
    #[strum(serialize = "irradiance map extra red")]         TextureIrradianceMapExtraRed         = 74,
    #[strum(serialize = "irradiance map extra green")]       TextureIrradianceMapExtraGreen       = 75,
    #[strum(serialize = "irradiance map extra blue")]        TextureIrradianceMapExtraBlue        = 76,
    #[strum(serialize = "ibr target")]                       TextureGlobalTargetIbr               = 77,
    #[strum(serialize = "cheap texture camera Z")]            TextureGlobalTargetCheapTextureCameraZ = 78,
    #[strum(serialize = "emblem clan chest texture")]        TextureEmblemClanChest               = 79,
    #[strum(serialize = "emblem player shoulder texture")]   TextureEmblemPlayerShoulder          = 80,
    #[strum(serialize = "bounding sphere")]                  ObjectBoundingSphere                 = 81,
    #[strum(serialize = "change color primary anim")]        ObjectChangeColorPrimaryAnim         = 82,
    #[strum(serialize = "change color secondary anim")]      ObjectChangeColorSecondaryAnim       = 83,
}

impl RenderMethodExtern {
    pub const COUNT: usize = 84;

    /// Map by index. **Only for raw integer fields that carry no embedded
    /// name**. The name-bearing rmop `source extern` field is resolved by
    /// name instead (drift-immune) via the typed [`Enum`](crate::typed_enums::Enum) wrapper. Discriminants 0..=49 match the JSON schema
    /// (including `emblem color background` at 20); 50 and above are the
    /// appended name-only variants, which this still maps (up to
    /// [`Self::COUNT`]) though an index-only field from the schema never
    /// holds one.
    pub fn from_index(i: i128) -> Option<Self> {
        <Self as num_traits::FromPrimitive>::from_i128(i)
    }
}

/// Rendering pass entry point. Mirrors Ares `e_entry_point` (18 H3
/// values — schema spells some with spaces, e.g., "vertex color
/// lighting"). Later games have more (Reach's `entry_points_flags` lists
/// 30), so the packers take an entry index rather than this type: pass
/// `EntryPoint::Albedo as usize` for a Halo 3 one.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, num_derive::FromPrimitive)]
pub enum EntryPoint {
    Default                    = 0,
    Albedo                     = 1,
    StaticLightingDefault      = 2,
    StaticLightingPerPixel     = 3,
    StaticLightingPerVertex    = 4,
    StaticLightingSh           = 5,
    StaticLightingPrtAmbient   = 6,
    StaticLightingPrtLinear    = 7,
    StaticLightingPrtQuadratic = 8,
    DynamicLighting            = 9,
    ShadowGenerate             = 10,
    ShadowApply                = 11,
    ActiveCamo                 = 12,
    LightmapDebugMode          = 13,
    VertexColorLighting        = 14,
    WaterTessellation          = 15,
    WaterShading               = 16,
    DynamicLightingCinematic   = 17,
}

impl EntryPoint {
    pub const COUNT: usize = 18;

    pub fn from_index(i: i128) -> Option<Self> {
        <Self as num_traits::FromPrimitive>::from_i128(i)
    }
}

/// Bitmap sampler filter mode. The schema enum
/// `render_method_bitmap_filter_mode_enum` (rmop `default filter mode`,
/// name-resolved); the rmsh per-instance `bitmap filter mode` is a raw
/// `short_integer` (no embedded names) decoded positionally via
/// [`Self::from_index`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum BitmapFilterMode {
    #[default]
    #[strum(serialize = "trilinear")]                  Trilinear              = 0,
    #[strum(serialize = "point")]                      Point                  = 1,
    #[strum(serialize = "bilinear")]                   Bilinear               = 2,
    #[strum(serialize = "anisotropic (1)")]            Anisotropic1           = 3,
    #[strum(serialize = "anisotropic (2) expensive")]  Anisotropic2Expensive  = 4,
    #[strum(serialize = "anisotropic (3) Expensive")]  Anisotropic3Expensive  = 5,
    #[strum(serialize = "anisotropic (4) EXPENSIVE")]  Anisotropic4Expensive  = 6,
    #[strum(serialize = "lightprobe texture array")]   LightprobeTextureArray = 7,
    #[strum(serialize = "comparison point")]           ComparisonPoint        = 8,
    #[strum(serialize = "comparison bilinear")]        ComparisonBilinear     = 9,
    // ODST's in place of the comparison modes, at 8 and 9.
    #[strum(serialize = "anisotropic (8)")]            Anisotropic8           = 10,
    #[strum(serialize = "anisotropic (16)")]           Anisotropic16          = 11,
    // Reach, Halo 4 and H2A: unused slots at 3 and 5, texture-array modes at
    // 8 and 9.
    #[strum(serialize = "UNUSED 0")]                   Unused0                = 12,
    #[strum(serialize = "UNUSED 1")]                   Unused1                = 13,
    #[strum(serialize = "texture array quadlinear")]   TextureArrayQuadlinear = 14,
    #[strum(serialize = "texture array quadanisotropic (2)")]
    TextureArrayQuadanisotropic2 = 15,
}

impl BitmapFilterMode {
    /// A stored mode by Halo 3's positions. Later games reuse positions 3, 5,
    /// 8 and 9 for other modes, so a mode's name for display comes from the
    /// option's own [`RenderMethodOption::filter_mode_names`](super::RenderMethodOption::filter_mode_names).
    pub fn from_index(i: i128) -> Option<Self> {
        Some(match i {
            0 => Self::Trilinear,
            1 => Self::Point,
            2 => Self::Bilinear,
            3 => Self::Anisotropic1,
            4 => Self::Anisotropic2Expensive,
            5 => Self::Anisotropic3Expensive,
            6 => Self::Anisotropic4Expensive,
            7 => Self::LightprobeTextureArray,
            8 => Self::ComparisonPoint,
            9 => Self::ComparisonBilinear,
            _ => return None,
        })
    }
}

/// Bitmap sampler address mode. The schema enum
/// `render_method_bitmap_address_mode_enum` (rmop `default address mode`,
/// name-resolved); the rmsh per-instance `bitmap address mode[ x/y]` and
/// the packed postprocess `address mode` nibbles are raw integers decoded
/// positionally via [`Self::from_index`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum BitmapAddressMode {
    #[default]
    #[strum(serialize = "wrap")]         Wrap        = 0,
    #[strum(serialize = "clamp")]        Clamp       = 1,
    #[strum(serialize = "mirror")]       Mirror      = 2,
    #[strum(serialize = "black border")] BlackBorder = 3,
    // Reach, Halo 4 and H2A.
    #[strum(serialize = "mirroronce")]        MirrorOnce       = 4,
    #[strum(serialize = "mirroronce border")] MirrorOnceBorder = 5,
}

impl BitmapAddressMode {
    pub fn from_index(i: i128) -> Option<Self> {
        Some(match i {
            0 => Self::Wrap,
            1 => Self::Clamp,
            2 => Self::Mirror,
            3 => Self::BlackBorder,
            // Every game lists Halo 3's four first, so these positions hold.
            4 => Self::MirrorOnce,
            5 => Self::MirrorOnceBorder,
            _ => return None,
        })
    }
}

/// Bitmap sampler comparison function. The schema enum
/// `render_method_bitmap_comparison_function_enum` (rmop `default
/// comparison function`, name-resolved); the rmsh per-instance forms are
/// raw integers decoded positionally via [`Self::from_index`]. Used by
/// the comparison-filter sampler modes for shadow / depth fetches.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum BitmapComparisonFunction {
    #[default]
    #[strum(serialize = "never")]         Never        = 0,
    #[strum(serialize = "less")]          Less         = 1,
    #[strum(serialize = "equal")]         Equal        = 2,
    #[strum(serialize = "less equal")]    LessEqual    = 3,
    #[strum(serialize = "greater")]       Greater      = 4,
    #[strum(serialize = "not equal")]     NotEqual     = 5,
    #[strum(serialize = "greater equal")] GreaterEqual = 6,
    #[strum(serialize = "always")]        Always       = 7,
}

impl BitmapComparisonFunction {
    pub fn from_index(i: i128) -> Option<Self> {
        Some(match i {
            0 => Self::Never,
            1 => Self::Less,
            2 => Self::Equal,
            3 => Self::LessEqual,
            4 => Self::Greater,
            5 => Self::NotEqual,
            6 => Self::GreaterEqual,
            7 => Self::Always,
            _ => return None,
        })
    }
}

/// Runtime rasterizer alpha-blend mode — Bungie `e_alpha_blend_mode`
/// (`rasterizer.h`), the one blend-mode concept every gen3 and gen4 game
/// shares. This is the value the rasterizer switches on in
/// `c_rasterizer::set_alpha_blend_mode_no_cache @ dllcache 0x18066E930`
/// (decompile-verified 2026-06-10), **not** the authored `blend_mode`
/// shader-category index — the tool BAKES the category choice into this
/// enum at the `rmt2` pass `alpha blend mode` field and the rmsh
/// postprocess `blend mode` field.
///
/// The variants are the union of every game's list, by option name:
/// Halo 3's and ODST's thirteen runtime modes come first (`opaque` ..
/// `motion_blur_inhibit`), every later game's list starts with them; Halo 4's
/// and Halo 2 Anniversary MP's `alpha_blend_mode_enum` (`rasterizer_states.cpp`,
/// a `material`'s `alpha blend mode`) adds twelve more, of which Reach's tool
/// table ([`REACH_BLEND_MODES`](crate::render_method::REACH_BLEND_MODES)) holds
/// the first five; Halo 3's `blend_mode_from_string` table
/// ([`BLEND_MODES`](crate::render_method::BLEND_MODES)) ends with
/// [`Self::AddSrcTimesSrcAlphaAccumAlpha`], which no other list has. The
/// discriminants are Halo 4's values (and so Halo 3's and Reach's, which are
/// its prefixes); the one variant only Halo 3's table names comes last.
///
/// The strum names match the `blend_mode` render-method category's
/// option names exactly, but the engine reads an authored choice by
/// prefix through a per-game table, so resolve one with
/// [`RenderMethodChoices::blend_mode`](crate::render_method::RenderMethodChoices::blend_mode) or [`RenderMethodDialect`](crate::render_method::dialect::RenderMethodDialect)
/// rather than by exact name; [`Self::from_index`] decodes Halo 3's baked `i32`.
///
/// Value order cross-checked against the dllcache packed-state words:
/// options 5 and 7 (`pre_multiplied_alpha`, `multiply_add`) share one
/// D3D blend word (`1016612034`); 6 (`maximum`) is distinct
/// (`1049121858`) — confirming `maximum` sits between them at value 6,
/// not the other way around.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default,
         num_derive::FromPrimitive, num_derive::ToPrimitive,
         strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
#[strum(ascii_case_insensitive)]
pub enum AlphaBlendMode {
    #[default]
    #[strum(serialize = "opaque")]
    Opaque = 0,
    #[strum(serialize = "additive")]
    Additive = 1,
    #[strum(serialize = "multiply")]
    Multiply = 2,
    #[strum(to_string = "alpha_blend", serialize = "alpha blend")]
    AlphaBlend = 3,
    #[strum(to_string = "double_multiply", serialize = "double multiply")]
    DoubleMultiply = 4,
    #[strum(to_string = "pre_multiplied_alpha", serialize = "pre multiplied alpha")]
    PreMultipliedAlpha = 5,
    #[strum(serialize = "maximum")]
    Maximum = 6,
    #[strum(to_string = "multiply_add", serialize = "multiply add")]
    MultiplyAdd = 7,
    #[strum(to_string = "add_src_times_dstalpha", serialize = "add src times dstalpha")]
    AddSrcTimesDstAlpha = 8,
    #[strum(to_string = "add_src_times_srcalpha", serialize = "add src times srcalpha")]
    AddSrcTimesSrcAlpha = 9,
    #[strum(to_string = "inv_alpha_blend", serialize = "inv alpha blend")]
    InvAlphaBlend = 10,
    #[strum(to_string = "motion_blur_static", serialize = "motion blur static")]
    MotionBlurStatic = 11,
    #[strum(to_string = "motion_blur_inhibit", serialize = "motion blur inhibit")]
    MotionBlurInhibit = 12,
    #[strum(serialize = "apply_shadow_into_shadow_mask")]
    ApplyShadowIntoShadowMask = 13,
    #[strum(serialize = "alpha_blend_constant")]
    AlphaBlendConstant = 14,
    #[strum(serialize = "overdraw_apply")]
    OverdrawApply = 15,
    #[strum(serialize = "wet_screen_effect")]
    WetScreenEffect = 16,
    #[strum(serialize = "minimum")]
    Minimum = 17,
    #[strum(serialize = "revsubtract")]
    RevSubtract = 18,
    #[strum(serialize = "forge_lightmap")]
    ForgeLightmap = 19,
    #[strum(serialize = "forge_lightmap_inv")]
    ForgeLightmapInv = 20,
    #[strum(serialize = "replace_all_channels")]
    ReplaceAllChannels = 21,
    #[strum(serialize = "alpha_blend_max")]
    AlphaBlendMax = 22,
    #[strum(serialize = "opaque_alpha_blend")]
    OpaqueAlphaBlend = 23,
    #[strum(serialize = "alpha_blend_additive_transparent")]
    AlphaBlendAdditiveTransparent = 24,
    /// The last entry of Halo 3's `blend_mode_from_string` table. The table
    /// is read by prefix and `add_src_times_srcalpha` comes first, so no
    /// option name reaches it there.
    #[strum(serialize = "add_src_times_srcalpha_accum_alpha")]
    AddSrcTimesSrcAlphaAccumAlpha = 25,
}

impl AlphaBlendMode {
    /// How many modes Halo 3's runtime enum has: the ones every game's list
    /// starts with.
    pub const COUNT: usize = 13;

    /// How many modes Halo 4's and Halo 2 Anniversary MP's
    /// `alpha_blend_mode_enum` has: the first this many variants, in order.
    pub const HALO4_COUNT: usize = 25;

    /// Halo 3's `blend_mode_from_string` table ([`BLEND_MODES`](crate::render_method::BLEND_MODES)),
    /// in its order.
    pub const HALO3_TABLE: [Self; 14] = [
        Self::Opaque,
        Self::Additive,
        Self::Multiply,
        Self::AlphaBlend,
        Self::DoubleMultiply,
        Self::PreMultipliedAlpha,
        Self::Maximum,
        Self::MultiplyAdd,
        Self::AddSrcTimesDstAlpha,
        Self::AddSrcTimesSrcAlpha,
        Self::InvAlphaBlend,
        Self::MotionBlurStatic,
        Self::MotionBlurInhibit,
        Self::AddSrcTimesSrcAlphaAccumAlpha,
    ];

    /// Decode the BAKED runtime index (rmt2 pass `alpha blend mode` /
    /// postprocess `blend mode` — plain integers, no embedded name) of
    /// Halo 3's enum: one of its [`Self::COUNT`] modes.
    /// For the AUTHORED category choice, resolve by name via
    /// [`RenderMethodChoices::blend_mode`](crate::render_method::RenderMethodChoices::blend_mode) instead.
    pub fn from_index(i: i128) -> Option<Self> {
        usize::try_from(i).ok().filter(|&i| i < Self::COUNT).map(|i| Self::HALO3_TABLE[i])
    }

    /// Reach's `blend_mode` table entry `index` ([`REACH_BLEND_MODES`](crate::render_method::REACH_BLEND_MODES)).
    /// Its own entries (past `motion_blur_inhibit`) are offered as options by
    /// no Reach definition, so none reach here, and one that did draws opaque.
    pub fn from_reach_index(index: usize) -> Self {
        if index < Self::COUNT {
            Self::HALO3_TABLE[index]
        } else {
            Self::Opaque
        }
    }
}

/// A Halo 4 or Halo 2 Anniversary MP `material`'s `alpha blend mode` (the
/// generated `alpha_blend_mode_enum`) by its option name. Every option has a
/// variant; one a later definition adds is an [`UnmappedOption`](blam_tags_definitions::runtime::UnmappedOption).
impl TryFrom<blam_tags_definitions::dx9::materials::material::MaterialStructAlphaBlendMode> for AlphaBlendMode {
    type Error = blam_tags_definitions::runtime::UnmappedOption;

    fn try_from(option: blam_tags_definitions::dx9::materials::material::MaterialStructAlphaBlendMode) -> Result<Self, Self::Error> {
        use blam_tags_definitions::runtime::TagOptionList;
        option.name().parse().map_err(|_| blam_tags_definitions::runtime::UnmappedOption(option.name()))
    }
}

/// The concrete `rm**` subclass. A typed discriminator that replaces
/// raw-fourcc dispatch on [`RenderMethod::group_tag`](super::RenderMethod::group_tag).
///
/// Standalone-present in the shipped H3 tag set (have on-disk files):
/// Shader/Terrain/Water/Decal/Halogram/Cortana/Custom/Foliage + base.
/// Embedded-only (zero standalone tags across H3/Reach/H4 — carried
/// inside their container tag): Skin/Beam/LightVolume/Particle/Contrail.
/// The last two have only *nominal* `?rmp`/`?rmc` schema-registry slots
/// (a `0x3f` sentinel first byte) that never appear on disk; they get
/// distinct discriminants here instead of being aliased onto another
/// group's fourcc (the old code stamped Contrail's embedded shader as
/// `rmct`, colliding with Cortana).
///
/// Later games add standalone subclasses, named from their definitions' tag
/// group tables: ODST's `rmss` and `rmbk`; Reach's `rmgl`, `rmmx`, `rmmm`,
/// `rmfu` and `rmfs` (also in Halo 4 and Halo 2 Anniversary MP, which add
/// `rmwf`). A group none of these name is [`Self::Other`], never [`Self::Base`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderMethodClass {
    #[default]
    Base, // rm
    Shader,      // rmsh
    Terrain,     // rmtr
    Water,       // rmw
    Decal,       // rmd
    Halogram,    // rmhg
    Cortana,     // rmct
    Custom,      // rmcs
    Foliage,     // rmfl
    Skin,        // rmsk (embedded)
    Beam,        // rmb  (embedded)
    LightVolume, // rmlv (embedded)
    Particle,    // embedded (nominal ?rmp)
    Contrail,    // embedded (nominal ?rmc)
    Screen,      // rmss (ODST+)
    Black,       // rmbk (ODST)
    Glass,       // rmgl (Reach+)
    Mux,         // rmmx (Reach+)
    MuxMaterial, // rmmm (Reach+)
    Fur,         // rmfu (Reach+)
    FurStencil,  // rmfs (Reach+)
    Waterfall,   // rmwf (Halo 4, H2A MP)
    /// A render-method group none of the above name, by its fourcc.
    Other([u8; 4]),
}

impl RenderMethodClass {
    /// Resolve from a standalone tag's group fourcc. Returns `None` for
    /// the embedded-only nominal slots (`?rmp`/`?rmc`) and anything
    /// unrecognized — embedded subclasses are set by their container
    /// walker, not by a disk group. [`Self::from_group_tag_or_other`] keeps
    /// an unrecognized one as [`Self::Other`].
    pub fn from_group_tag(tag: [u8; 4]) -> Option<Self> {
        Some(match &tag {
            b"rm  " => Self::Base,
            b"rmsh" => Self::Shader,
            b"rmtr" => Self::Terrain,
            b"rmw " => Self::Water,
            b"rmd " => Self::Decal,
            b"rmhg" => Self::Halogram,
            b"rmct" => Self::Cortana,
            b"rmcs" => Self::Custom,
            b"rmfl" => Self::Foliage,
            b"rmsk" => Self::Skin,
            b"rmb " => Self::Beam,
            b"rmlv" => Self::LightVolume,
            b"rmss" => Self::Screen,
            b"rmbk" => Self::Black,
            b"rmgl" => Self::Glass,
            b"rmmx" => Self::Mux,
            b"rmmm" => Self::MuxMaterial,
            b"rmfu" => Self::Fur,
            b"rmfs" => Self::FurStencil,
            b"rmwf" => Self::Waterfall,
            _ => return None,
        })
    }

    /// [`Self::from_group_tag`], with a fourcc it doesn't name kept as
    /// [`Self::Other`] rather than dropped.
    pub fn from_group_tag_or_other(tag: [u8; 4]) -> Self {
        Self::from_group_tag(tag).unwrap_or(Self::Other(tag))
    }

    /// The standalone on-disk group fourcc when this subclass exists as a
    /// file; `None` for embedded-only subclasses (Skin/Beam/LightVolume/
    /// Particle/Contrail).
    pub fn standalone_group(self) -> Option<[u8; 4]> {
        Some(match self {
            Self::Base => *b"rm  ",
            Self::Shader => *b"rmsh",
            Self::Terrain => *b"rmtr",
            Self::Water => *b"rmw ",
            Self::Decal => *b"rmd ",
            Self::Halogram => *b"rmhg",
            Self::Cortana => *b"rmct",
            Self::Custom => *b"rmcs",
            Self::Foliage => *b"rmfl",
            Self::Screen => *b"rmss",
            Self::Black => *b"rmbk",
            Self::Glass => *b"rmgl",
            Self::Mux => *b"rmmx",
            Self::MuxMaterial => *b"rmmm",
            Self::Fur => *b"rmfu",
            Self::FurStencil => *b"rmfs",
            Self::Waterfall => *b"rmwf",
            Self::Other(tag) => tag,
            Self::Skin | Self::Beam | Self::LightVolume | Self::Particle | Self::Contrail => {
                return None
            }
        })
    }
}


#[cfg(test)]
mod render_method_class_tests {
    use super::RenderMethodClass;
    use std::collections::HashMap;

    /// Every group that inherits `render_method` in any game's definitions
    /// has its own class and round-trips through its standalone fourcc (the
    /// `?rm*` registry slots aside, which name embedded shaders); a fourcc no
    /// game uses is `Other`, kept, not `Base`.
    #[test]
    fn every_render_method_group_in_the_definitions_has_a_class() {
        let root = crate::test_kits::definitions_root();
        let mut checked = 0;
        for game in std::fs::read_dir(&root).unwrap().flatten() {
            let mut parents = HashMap::new();
            let Ok(entries) = std::fs::read_dir(game.path()) else { continue };
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.ends_with(".json") || name.starts_with('_') {
                    continue;
                }
                let bytes = std::fs::read(entry.path()).unwrap();
                let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes)) else { continue };
                if let Some(tag) = value["tag"].as_str() {
                    parents.insert(tag.to_owned(), value["parent_tag"].as_str().map(str::to_owned));
                }
            }
            for tag in parents.keys() {
                let mut at = Some(tag.clone());
                let inherits = (0..8).any(|_| match at.take() {
                    Some(group) if group == "rm  " => true,
                    Some(group) => {
                        at = parents.get(&group).cloned().flatten();
                        false
                    }
                    None => false,
                });
                let Ok(fourcc) = <[u8; 4]>::try_from(tag.as_bytes()) else { continue };
                if !inherits || fourcc[0] == b'?' {
                    continue;
                }
                let class = RenderMethodClass::from_group_tag(fourcc)
                    .unwrap_or_else(|| panic!("{}: `{tag}` has no class", game.path().display()));
                if let Some(standalone) = class.standalone_group() {
                    assert_eq!(standalone, fourcc, "{tag}");
                }
                checked += 1;
            }
        }
        assert!(checked > 20, "only {checked} render-method groups found");
        assert_eq!(RenderMethodClass::from_group_tag(*b"rmzz"), None);
        assert_eq!(RenderMethodClass::from_group_tag_or_other(*b"rmzz"), RenderMethodClass::Other(*b"rmzz"));
        assert_eq!(RenderMethodClass::Other(*b"rmzz").standalone_group(), Some(*b"rmzz"));
    }
}
