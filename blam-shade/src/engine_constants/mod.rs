//! The values an engine gives its shaders: which there are, under which
//! names, how long each stays the same, and where it stands in the kept rows.
//!
//! One table a family of games ([`ConstantTable::of`]), one file each.
//! The emitter reads it when it declares a stage's uniform blocks
//! ([`crate::hlsl::wgpu_layout`]); the renderer reads it when it writes a
//! `View` or an `Object` row. Neither looks a name up while drawing.
//!
//! Names are the HLSL ones, as the `hlsl_include` or the material shader of
//! the kit declares them on its `DX_VERSION == 11` side. Each row's type is the
//! declared one; `bool` is a `UInt`, as in every block of ours.

use crate::interface::{BlockLifetime, UniformBlock, UniformMember, ValueType};

/// Whose shader source the names come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ConstantFamily {
    /// Our own WGSL: view row = the header alone, no object row.
    Plain,
    /// Halo 3 and ODST.
    Halo3,
    Reach,
    /// Halo 4 and Halo 2 Anniversary.
    Halo4,
    /// Halo CE and Halo 2: view row = the header alone; registers are
    /// `Material` or `Draw` as the pass says.
    Dx9,
}

/// Constants whose lifetime a kind of pass changes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PassScope {
    /// The table as it stands.
    #[default]
    Surface,
    /// One light at a time (Halo 3 `dynamic_light`, Reach shadow and light
    /// entries, Halo 4 spotlight): light rows, shadow projection and
    /// `p_lighting_constant_*` go to `Draw`.
    LightPass,
    /// A pass over the screen or a quad: no Object block, all of its values go
    /// to `Draw`. It has no material either, so the pass fills one block:
    /// everything that is not the view's.
    Screen,
    /// A particle that is a model of Halo 4's: `mesh_vertices` is the emitter's
    /// own buffer, so the compression it is stored in goes to `Draw`.
    ParticleModel,
}

impl PassScope {
    /// The block a pass of this scope finds `row` in.
    pub fn lifetime(self, row: &ConstantRow) -> BlockLifetime {
        match (self, row.lifetime) {
            (Self::Screen, BlockLifetime::Material | BlockLifetime::Object) => BlockLifetime::Draw,
            (Self::LightPass, _) if row.constant.is_of_the_light() => BlockLifetime::Draw,
            (Self::ParticleModel, _) if row.constant.is_of_the_mesh() => BlockLifetime::Draw,
            (_, lifetime) => lifetime,
        }
    }
}

/// One value the engine gives a shader. One enum for all families: a family's
/// table says which it has and under which name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u16)]
pub enum EngineConstant {
    // The header of every View row (`ViewHeader`).
    DrawViewProjection,
    DrawEye,
    DrawParams,

    // The camera.
    /// World to clip, as the header has it: **y is not turned**. A translated
    /// vertex stage turns y itself, at its end or in its own copy of this
    /// matrix ([`ScreenCoordinates`](crate::hlsl::emit::ScreenCoordinates)).
    ViewProjection,
    PreviousViewProjection,
    View,
    CameraToWorld,
    CameraPosition,
    CameraForward,
    CameraLeft,
    CameraUp,
    WorldspaceNormalAxis,
    ClipPlane,
    GlobalDepthConstants,
    GlobalCameraForward,

    // The view.
    Exposure,
    AltExposure,
    Time,
    TextureSize,
    ScreenspaceXform,
    GlobalMipBias,
    GlobalViewportRes,
    GlobalViewportTopLeftPixel,
    GlobalViewportResMultipliers,
    GlobalViewportBoundsUv,
    GlobalRenderResolution,
    GlobalRenderPixelSize,
    GlobalIsTextureInViewportFlags,
    TilingVposOffset,
    AntialiasScalars,
    CameraVelocity,

    // Switches the engine sets once.
    AlwaysTrue,
    ActuallyCalcAlbedo,
    ShaderPcSpecularEnabled,
    ShaderPcAlbedoLighting,
    PixelKillEnabled,
    LdrGamma2,
    HdrGamma2,
    RenderDebugMode,
    EnableImposterCapture,
    HiddenFromCompiler,
    TessellationParameter,

    // Fog, weather and the sun.
    AtmosphereConstant0,
    AtmosphereConstant1,
    AtmosphereConstant2,
    AtmosphereConstant3,
    AtmosphereConstant4,
    AtmosphereConstant5,
    AtmosphereConstant6,
    AtmosphereConstant7,
    AtmosphereConstant8,
    AtmosphereConstant9,
    AtmosphereConstantExtra,
    AtmosphereFogEnable,
    AtmosphereFogLightEnable,
    LutConstants,
    FogConstants,
    EnableAtmFog,
    PlanarFogConstant0,
    PlanarFogConstant1,
    EnableWetEffect,
    WetnessConstants,
    WetnessCoefficients,
    RainRippleCoefficients,
    CloudMotion,
    AnalyticalGelXform,
    ShadowMaskEnabled,
    FloatingShadowLightDirection,
    FloatingShadowLightIntensity,
    StaticFloatingShadowSharpening,
    FlatEnvmapMatrixX,
    FlatEnvmapMatrixY,
    FlatEnvmapMatrixZ,

    // Placement and pose.
    PositionCompressionScale,
    PositionCompressionOffset,
    UvCompressionScaleOffset,
    MeshLightmapCompressConstant,
    ObjectVelocity,
    /// Always the last row of an Object block: a rigid stage declares its
    /// first three rows, a skinned one all of them.
    Nodes,

    // What an object says about itself.
    PrimaryChangeColor,
    SecondaryChangeColor,
    TertiaryChangeColor,
    QuaternaryChangeColor,
    TreeAnimationCoeff,
    BoundSphere,
    ShieldDynamicQuantities,
    ActiveCamoFactor,
    MaterialObjectParameters,

    // Its light.
    LightingConstant0,
    LightingConstant1,
    LightingConstant2,
    LightingConstant3,
    LightingConstant4,
    LightingConstant5,
    LightingConstant6,
    LightingConstant7,
    LightingConstant8,
    LightingConstant9,
    LightingConstants,
    ModelShLighting,
    DominantLightDirection,
    DominantLightIntensity,
    AnalyticalLightDirection,
    AnalyticalLightIntensity,
    BounceLightDirection,
    BounceLightIntensity,
    IsUberLightDirectional,
    PerVertexLightingOffset,
    AnalyticLightPosition,
    AnalyticLightIntensity,
    AnalyticLightGoboRotationMatrix0,
    AnalyticLightGoboRotationMatrix1,
    AnalyticLightGoboRotationMatrix2,
    UsingFloatingSun,
    UsingAnalyticLight,
    UsingAnalyticLightGobo,
    UsingStaticLightmapOnly,
    SimpleLightCount,
    SimpleLights,

    // The place a material is used in, and its registers.
    DynamicEnvironmentBlend,
    LightmapCompressConstant0,
    LightmapCompressConstant1,
    LightmapCompressConstant2,
    LightmapCompressConstantUsingDxt,
    VertexLightmapCompressConstant,
    LightmapScaleConstants,
    EnableSharpenedFalloff,
    DebugAmbientIntensity,
    ForgeLightmapPackingConstant,
    ForgeLightmapCompressConstant,
    VertexForgeLightmapPackingConstant,
    MaterialBlendConstant,
    MaterialShaderTransforms,

    // One draw.
    Fade,
    Sprite,
    StippleThreshold,
    DecoratorSunDirection,
    DecoratorSunColor,
    DepthConstants,
    DistortBounds,
    ConstantShadowAlpha,
    ShadowProjection,
    ShadowDirection,
    ShadowPixelSize,
    DynamicLightShadowing,
    DynamicLightClipPlane,
    DynamicLights,
    DynamicLightGobo,
    DynamicLightGoboRotation,
    DynamicLightPhysicallyCorrect,
    LightRotation,
    CloudConstant,
    FloatingShadowInverseFrustumTransform,
    MaterialGenericParameters,
    VertexMaterialGenericParameters,
    RenderRigidImposter,
    ImposterChangingColor0,
    ImposterChangingColor1,
    ImposterChangingColor2,
    ImposterChangingColor3,
}

impl EngineConstant {
    /// Whether [`PassScope::LightPass`] takes the constant from its kept row:
    /// such a pass sets it for the light it draws.
    pub fn is_of_the_light(self) -> bool {
        matches!(
            self,
            Self::LightingConstant0
                | Self::LightingConstant1
                | Self::LightingConstant2
                | Self::LightingConstant3
                | Self::LightingConstant4
                | Self::LightingConstant5
                | Self::LightingConstant6
                | Self::LightingConstant7
                | Self::LightingConstant8
                | Self::LightingConstant9
                | Self::DominantLightDirection
                | Self::DominantLightIntensity
                | Self::AnalyticalLightDirection
                | Self::AnalyticalLightIntensity
                | Self::AnalyticalGelXform
                | Self::SimpleLightCount
                | Self::SimpleLights
                | Self::MaterialBlendConstant
        )
    }

    /// Whether the constant unpacks a mesh's own vertices, which
    /// [`PassScope::ParticleModel`] sets for the buffer it draws.
    pub fn is_of_the_mesh(self) -> bool {
        matches!(self, Self::PositionCompressionScale | Self::PositionCompressionOffset | Self::UvCompressionScaleOffset)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ConstantRow {
    pub constant: EngineConstant,
    /// The HLSL names, all of them (`Camera_Position`, `Camera_Position_PS`).
    pub names: &'static [&'static str],
    pub lifetime: BlockLifetime,
    pub ty: ValueType,
    pub count: u32,
    /// In the family's View or Object row; a multiple of 16. `Material` and
    /// `Draw`: unused (0).
    pub offset: u32,
}

impl ConstantRow {
    /// Bytes the row takes in a kept row.
    pub const fn size(&self) -> u32 {
        let element = match self.ty {
            ValueType::Float
            | ValueType::Vec2
            | ValueType::Vec3
            | ValueType::Vec4
            | ValueType::Int
            | ValueType::IVec2
            | ValueType::IVec3
            | ValueType::IVec4
            | ValueType::UInt
            | ValueType::UVec2
            | ValueType::UVec3
            | ValueType::UVec4 => 16,
            ValueType::Mat3 => 48,
            ValueType::Mat4 | ValueType::Mat4x3 => 64,
        };
        element * self.count
    }

    /// The row as [`UniformWriter`](crate::uniform_writer::UniformWriter) takes
    /// it: its first name, at its place in the kept row.
    pub fn member(&self) -> UniformMember {
        UniformMember {
            name: self.names.first().copied().unwrap_or_default().to_owned(),
            ty: self.ty,
            offset: self.offset,
            stride: if self.count > 1 { self.size() / self.count } else { 0 },
            count: self.count,
        }
    }
}

pub struct ConstantTable {
    pub family: ConstantFamily,
    pub rows: &'static [ConstantRow],
    /// Bytes of a full View row; it starts with [`ViewHeader`].
    pub view_size: u32,
    /// Bytes of an Object row without nodes and with all of them; `Nodes` is
    /// the last member.
    pub object_size: u32,
    pub object_size_with_nodes: u32,
}

impl ConstantTable {
    pub fn of(family: ConstantFamily) -> &'static ConstantTable {
        match family {
            ConstantFamily::Plain => &dx9::PLAIN,
            ConstantFamily::Halo3 => &halo3::TABLE,
            ConstantFamily::Reach => &reach::TABLE,
            ConstantFamily::Halo4 => &halo4::TABLE,
            ConstantFamily::Dx9 => &dx9::TABLE,
        }
    }

    /// The row a shader's `name` means.
    pub fn named(&self, name: &str) -> Option<&'static ConstantRow> {
        self.rows.iter().find(|row| row.names.contains(&name))
    }

    pub fn row(&self, constant: EngineConstant) -> Option<&'static ConstantRow> {
        self.rows.iter().find(|row| row.constant == constant)
    }

    /// The whole kept row of `lifetime` as a block: what the renderer writes a
    /// row through. Empty for `Material` and `Draw`, which each pass lays out.
    pub fn block(&self, lifetime: BlockLifetime) -> UniformBlock {
        let size = match lifetime {
            BlockLifetime::View => self.view_size,
            BlockLifetime::Object => self.object_size_with_nodes,
            BlockLifetime::Material | BlockLifetime::Draw => return UniformBlock::default(),
        };
        UniformBlock { size, members: self.rows.iter().filter(|row| row.lifetime == lifetime).map(ConstantRow::member).collect() }
    }

    /// Whether `name` is a value the material itself defines, from its options
    /// or its registers: the prefix its declaration macro puts on.
    /// - `UserParameter_` (`PARAM`, `global_parameters`): Halo 3, ODST, Reach.
    /// - `user_parameter_`, `user_vertex_parameter_` (`UserParametersPS` and
    ///   `UserParametersVS`, `core/user_parameters.fxh`): Halo 4, H2A.
    pub fn is_material_parameter(&self, name: &str) -> bool {
        match self.family {
            ConstantFamily::Halo3 | ConstantFamily::Reach => name.starts_with("UserParameter_"),
            ConstantFamily::Halo4 => name.starts_with("user_parameter_") || name.starts_with("user_vertex_parameter_"),
            ConstantFamily::Plain | ConstantFamily::Dx9 => false,
        }
    }

    const fn new(family: ConstantFamily, rows: &'static [ConstantRow]) -> Self {
        let mut view_size = 0;
        let mut object_size = 0;
        let mut object_size_with_nodes = 0;
        let mut at = 0;
        while at < rows.len() {
            let row = &rows[at];
            match row.lifetime {
                BlockLifetime::View => view_size += row.size(),
                BlockLifetime::Object => {
                    object_size_with_nodes += row.size();
                    if !matches!(row.constant, EngineConstant::Nodes) {
                        object_size += row.size();
                    }
                }
                BlockLifetime::Material | BlockLifetime::Draw => {}
            }
            at += 1;
        }
        Self { family, rows, view_size, object_size, object_size_with_nodes }
    }
}

/// `rows` with the offsets of the kept ones, in the order they are written.
const fn placed<const N: usize>(mut rows: [ConstantRow; N]) -> [ConstantRow; N] {
    let mut view = 0;
    let mut object = 0;
    let mut at = 0;
    while at < N {
        match rows[at].lifetime {
            BlockLifetime::View => {
                rows[at].offset = view;
                view += rows[at].size();
            }
            BlockLifetime::Object => {
                rows[at].offset = object;
                object += rows[at].size();
            }
            BlockLifetime::Material | BlockLifetime::Draw => {}
        }
        at += 1;
    }
    rows
}

/// A family's table: `Constant = "name" | "other name": Type [count],` under
/// the lifetime it has. The header's three rows come first in every View row.
macro_rules! engine_constants {
    ($table:ident = $family:ident {
        $($lifetime:ident { $($constant:ident = $($name:literal)|+ : $ty:ident $([$count:literal])?,)* })*
    }) => {
        pub(super) static $table: super::ConstantTable = super::ConstantTable::new(super::ConstantFamily::$family, {
            const ROWS: &[super::ConstantRow] = &super::placed([
                engine_constants!(@row View DrawViewProjection ["baboon_draw_view_projection"] Mat4),
                engine_constants!(@row View DrawEye ["baboon_draw_eye"] Vec4),
                engine_constants!(@row View DrawParams ["baboon_draw_params"] Vec4),
                $($(engine_constants!(@row $lifetime $constant [$($name),+] $ty $($count)?),)*)*
            ]);
            ROWS
        });
    };
    (@row $lifetime:ident $constant:ident [$($name:literal),+] $ty:ident $($count:literal)?) => {
        super::ConstantRow {
            constant: super::EngineConstant::$constant,
            names: &[$($name),+],
            lifetime: crate::interface::BlockLifetime::$lifetime,
            ty: crate::interface::ValueType::$ty,
            count: engine_constants!(@count $($count)?),
            offset: 0,
        }
    };
    (@count) => { 1 };
    (@count $count:literal) => { $count };
}

mod dx9;
mod halo3;
mod halo4;
mod reach;

/// First 96 bytes of every View row of every family: what our own vertex code
/// reads. GLSL members keep their names (`baboon_draw_view_projection`,
/// `baboon_draw_eye`, `baboon_draw_params`).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ViewHeader {
    /// Depth form `Direct`: reversed, clip z in 0..w. There is no other. World
    /// to clip, column major, **y not turned**: a stage turns y at its end,
    /// since targets keep the bottom row of the picture first.
    pub view_projection: [[f32; 4]; 4],
    /// xyz: eye in world units; w: the frame's exposure.
    pub eye: [f32; 4],
    /// x: the far plane's distance less the near one's for the Direct3D 9
    /// games, else 0; y, z: target size in pixels; w: time in seconds.
    pub params: [f32; 4],
}

/// WGSL for hand-written stages that draw meshes, put before their own text.
/// `view` is the first 96 bytes of the View row ([`ViewHeader`]); `instances`
/// are the renderer's instance rows, which a stage reads by its instance
/// index. A stage's own uniform struct is `@group(3) @binding(1)` (material) or
/// `(3)` (draw).
pub const DRAW_WGSL: &str = r"
struct DrawView {
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
};
@group(3) @binding(0) var<uniform> view: DrawView;

struct InstanceRow {
    transform: array<vec4<f32>, 3>,
    fade: f32,
    pad_0: u32,
    pad_1: u32,
    pad_2: u32,
    material: u32,
    cluster: u32,
    instance: u32,
    pick: u32,
};
@group(0) @binding(0) var<storage, read> instances: array<InstanceRow>;

fn world_position(row: InstanceRow, p: vec3<f32>) -> vec3<f32> {
    let at = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(row.transform[0], at), dot(row.transform[1], at), dot(row.transform[2], at));
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const FAMILIES: [ConstantFamily; 5] =
        [ConstantFamily::Plain, ConstantFamily::Halo3, ConstantFamily::Reach, ConstantFamily::Halo4, ConstantFamily::Dx9];

    /// Rows of one kept row follow each other without a gap, at multiples of
    /// 16, and the sizes are where they end; no name means two rows.
    #[test]
    fn every_table_is_laid_out_without_gaps() {
        for family in FAMILIES {
            let table = ConstantTable::of(family);
            assert_eq!(table.family, family);
            let mut view = 0;
            let mut object = 0;
            let mut names = HashSet::new();
            let mut constants = HashSet::new();
            for row in table.rows {
                assert!(!row.names.is_empty() && row.count > 0, "{:?}", row.constant);
                assert!(row.names.iter().all(|name| names.insert(*name)), "{family:?}: a name of {:?} twice", row.constant);
                assert!(constants.insert(row.constant), "{family:?}: {:?} twice", row.constant);
                match row.lifetime {
                    BlockLifetime::View => {
                        assert_eq!(row.offset, view, "{family:?} {:?}", row.constant);
                        view += row.size();
                    }
                    BlockLifetime::Object => {
                        assert_eq!(row.offset, object, "{family:?} {:?}", row.constant);
                        object += row.size();
                    }
                    BlockLifetime::Material | BlockLifetime::Draw => assert_eq!(row.offset, 0),
                }
                assert!(row.offset.is_multiple_of(16) && row.size().is_multiple_of(16));
            }
            assert_eq!((table.view_size, table.object_size_with_nodes), (view, object), "{family:?}");
            assert!(view < 4096, "{family:?}: a View row of {view} bytes");
        }
    }

    /// The header is the start of every View row, and `Nodes` the end of every
    /// Object row.
    #[test]
    fn the_header_is_first_and_the_nodes_are_last() {
        assert_eq!(size_of::<ViewHeader>(), 96);
        for family in FAMILIES {
            let table = ConstantTable::of(family);
            for (constant, offset) in [(EngineConstant::DrawViewProjection, 0), (EngineConstant::DrawEye, 64), (EngineConstant::DrawParams, 80)] {
                assert_eq!(table.row(constant).map(|row| (row.lifetime, row.offset)), Some((BlockLifetime::View, offset)), "{family:?}");
            }
            let nodes = table.row(EngineConstant::Nodes);
            match family {
                ConstantFamily::Halo3 | ConstantFamily::Reach | ConstantFamily::Halo4 => {
                    let nodes = nodes.unwrap();
                    assert_eq!((nodes.offset, nodes.count), (table.object_size, 210));
                    assert_eq!(table.object_size_with_nodes, table.object_size + 210 * 16);
                }
                ConstantFamily::Plain | ConstantFamily::Dx9 => {
                    assert!(nodes.is_none());
                    assert_eq!((table.view_size, table.object_size_with_nodes), (96, 0));
                }
            }
        }
    }

    #[test]
    fn a_scope_moves_what_its_pass_sets() {
        let table = ConstantTable::of(ConstantFamily::Halo3);
        let place = |scope: PassScope, name: &str| scope.lifetime(table.named(name).unwrap());
        assert_eq!(place(PassScope::Surface, "p_lighting_constant_3"), BlockLifetime::Object);
        assert_eq!(place(PassScope::LightPass, "v_lighting_constant_3"), BlockLifetime::Draw);
        assert_eq!(place(PassScope::LightPass, "Nodes"), BlockLifetime::Object);
        assert_eq!(place(PassScope::Screen, "Position_Compression_Scale"), BlockLifetime::Draw);
        assert_eq!(place(PassScope::Screen, "p_lightmap_compress_constant_0"), BlockLifetime::Draw);
        assert_eq!(place(PassScope::Screen, "g_exposure"), BlockLifetime::View);

        let table = ConstantTable::of(ConstantFamily::Halo4);
        for name in ["vs_mesh_position_compression_scale", "vs_mesh_position_compression_offset", "vs_mesh_uv_compression_scale_offset"] {
            let row = table.named(name).unwrap();
            assert_eq!(PassScope::Surface.lifetime(row), BlockLifetime::Object, "{name}");
            assert_eq!(PassScope::ParticleModel.lifetime(row), BlockLifetime::Draw, "{name}");
        }
        let depth = table.named("psDepthConstants").unwrap();
        assert_eq!(PassScope::ParticleModel.lifetime(depth), BlockLifetime::View);
    }

    #[test]
    fn receiver_lighting_is_kept_with_the_receiver() {
        use EngineConstant::{AnalyticalGelXform, FloatingShadowLightDirection, FloatingShadowLightIntensity, StaticFloatingShadowSharpening};

        let reach = ConstantTable::of(ConstantFamily::Reach).row(AnalyticalGelXform).unwrap();
        assert_eq!(PassScope::Surface.lifetime(reach), BlockLifetime::Object);
        assert_eq!(PassScope::LightPass.lifetime(reach), BlockLifetime::Draw);

        let halo4 = ConstantTable::of(ConstantFamily::Halo4);
        for constant in [FloatingShadowLightDirection, FloatingShadowLightIntensity, StaticFloatingShadowSharpening] {
            let row = halo4.row(constant).unwrap();
            assert_eq!(PassScope::Surface.lifetime(row), BlockLifetime::Object);
            assert_eq!(PassScope::Screen.lifetime(row), BlockLifetime::Draw);
        }
    }

    /// A stage that reads the header alone declares the row's own offsets.
    #[test]
    fn a_kept_row_is_a_block() {
        let table = ConstantTable::of(ConstantFamily::Reach);
        let view = table.block(BlockLifetime::View);
        assert_eq!(view.size, table.view_size);
        assert_eq!(view.members[1].name, "baboon_draw_eye");
        assert_eq!((view.members[1].offset, view.members[1].stride, view.members[1].count), (64, 0, 1));
        let nodes = table.block(BlockLifetime::Object).members.pop().unwrap();
        assert_eq!((nodes.name.as_str(), nodes.stride, nodes.count), ("Nodes", 16, 210));
        assert_eq!(table.block(BlockLifetime::Draw), UniformBlock::default());
    }

    /// The parameter `name` of the Reach kit's option `option`, by the extern
    /// that answers it; `None` without the kit.
    fn reach_option_extern(option: &str, name: &str) -> Option<blam_tags::render_method::RenderMethodExtern> {
        use blam_tags::render_method::{RenderMethodExtern, RenderMethodOption};
        let tags = blam_tags::test_kits::game_kit_tags(blam_tags::game::GameId::HaloReach)?;
        let path = tags.join(format!("{option}.render_method_option"));
        let tag = blam_tags::TagFile::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let option = RenderMethodOption::from_tag(&tag).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let parameter = option.parameters.iter().find(|parameter| parameter.parameter_name == name).unwrap_or_else(|| panic!("{} has no {name}", path.display()));
        Some(parameter.source_extern.map_or(RenderMethodExtern::None, |source| source.get()))
    }

    /// The halogram's depth fade binds its two names to the externs the engine
    /// answers (`depth constants`, `camera forward`), and those names are the
    /// engine's rows; its `depth_buffer` is the `z target`.
    #[test]
    fn the_reach_kit_binds_the_depth_fade_externs() {
        use blam_tags::render_method::RenderMethodExtern;
        const OPTION: &str = "shaders/screen_options/illum_palettized_depth_fade";
        let table = ConstantTable::of(ConstantFamily::Reach);
        for (name, source, constant) in [
            ("global_depth_constants", RenderMethodExtern::DepthConstants, EngineConstant::GlobalDepthConstants),
            ("global_camera_forward", RenderMethodExtern::CameraForward, EngineConstant::GlobalCameraForward),
        ] {
            let Some(bound) = reach_option_extern(OPTION, name) else { return };
            assert_eq!(bound, source, "{name}");
            assert_eq!(table.named(&format!("UserParameter_{name}")).map(|row| row.constant), Some(constant), "{name}");
        }
        assert_eq!(reach_option_extern(OPTION, "depth_buffer"), Some(RenderMethodExtern::TextureGlobalTargetZ));
    }

    /// Every foliage material option binds `g_tree_animation_coeff` to the
    /// `tree animation timer`, the engine's row of that name; the amplitude is
    /// the method's own value.
    #[test]
    fn the_reach_kit_binds_the_tree_animation_timer() {
        use blam_tags::render_method::RenderMethodExtern;
        let table = ConstantTable::of(ConstantFamily::Reach);
        assert_eq!(table.named("UserParameter_g_tree_animation_coeff").map(|row| row.constant), Some(EngineConstant::TreeAnimationCoeff));
        for option in ["material_flat", "material_specular", "material_translucent"] {
            let option = format!("shaders/foliage_options/{option}");
            let Some(bound) = reach_option_extern(&option, "g_tree_animation_coeff") else { return };
            assert_eq!(bound, RenderMethodExtern::TreeAnimationTimer, "{option}");
            assert_eq!(reach_option_extern(&option, "animation_amplitude_horizontal"), Some(RenderMethodExtern::None), "{option}");
        }
    }
}
