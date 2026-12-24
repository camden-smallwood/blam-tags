//! The vertex stages of Halo CE's and Halo 2's passes: most of them written
//! here, the rest the kit's own, translated.
//!
//! A pass names its vertex stage ([`Halo1Vertex`], [`Halo2Vertex`]) and
//! [`Halo1Vertex::text`] gives the GLSL that [`link_dx9`](crate::link_dx9)
//! joins to the pass's pixel stage. Our stages do what the kit's do, with
//! their values under names instead of register numbers. All of them are rows
//! of four, a lone number in `x`:
//!
//! - `u_texture_rows[10]`, `u_tints[6]`: what the shader and its animations
//!   give. The tints are Halo 2's `Vn10` to `Vn15` (c202 to c207; a pass's
//!   `Vn n` is c(192 + n), MCC Sapien `0xA7ECAB`): the first two the color
//!   facing the eye and at a glancing angle, which Halo CE's model has too;
//!   `u_water_rows[5]`: c21 to c25 of a `water` shader's draw (`0x8120C0`);
//! - `u_object[3]`, `u_bones[192]` (`[3]` for a mesh of one node),
//!   `u_object_center`: the placement, three rows for each node, and the
//!   middle of the object in the world (`w` 1; without it the placement's own
//!   origin). What a draw leaves 0 is not applied, so a level's own surfaces
//!   and an object without a pose write nothing;
//! - `u_light_direct`, `u_light_indirect`, `u_light_position`,
//!   `u_light_falloff`, `u_gel_rows[4]`, `u_ce_point[6]`, `u_ce_light[5]`,
//!   `u_h2_fog[4]`, `u_prt[120]`, `u_prt_light`, `u_reflection_scale`: the
//!   draw's light, fog and reflection.
//!
//! The eye, the view's axes and the size of the target come from the header of
//! the View row. A stage that reads the target or the frame behind it at its
//! own place computes that from `gl_Position` as OpenGL has it, y up: the
//! linker turns y over once the stage has run, and the rows of every target
//! lie the same way.

use std::fmt::Write as _;
use std::sync::Arc;

use super::decorator_vertex_shaders_halo2::{as_dx9_stage, as_halo1_stage, kit_vertex_stage};
use crate::hlsl::pre::Lines;
use crate::link_dx9::{Dx9LinkRules, VERTEX_BANK, trim_static_vertex_bank, word_count};
use crate::shader_library::{ShaderFault, ShaderFaultKind, ShaderFile, ShaderSources, SourceError};

/// Halo CE's vertex stage of a pass, by the part it plays, or by the kit's
/// file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Halo1Vertex {
    /// `model.vsh`: two distant lights, two point lights and the ambient light
    /// in the first color, the reflection's tint and its fade in the second.
    Model,
    /// The bump map's frame and the vector to the eye in `tc1..3`: glass's
    /// bumped reflection and water's.
    ModelReflection,
    /// `environment_lightmap.vsh`, as the kit has it.
    Environment,
    /// `transparent_generic.vsh`: four maps through their transforms, the two
    /// fades in the colors.
    Transparent,
    /// The first map a cube read by the reflection.
    TransparentCube,
    /// `transparent_generic_lit_m.vsh`: [`Self::Transparent`] with the light on
    /// the object in the first color.
    TransparentLit,
    /// `transparent_glass_diffuse_light.vsh` for a surface with a lightmap
    /// page: two maps by scale, lit, and the page's texcoord in `tc2`. A
    /// surface without one takes the kit's file by its name, which is the same
    /// stage without that texcoord.
    GlassDiffuseLight,
    /// `effect.vsh`, as the kit has it.
    Sprite,
    /// `screen.vsh`, as the kit has it.
    Screen,
    /// A file of `shaders\vsh` by its name, or any by its path under the kit.
    /// A name one of our stages was written from gives that stage.
    Kit(String),
}

/// Halo 2's vertex stage of a pass.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Halo2Vertex {
    /// `transparent_generic_default` for vertices already in the world.
    World,
    /// The same for a mesh of one node.
    Rigid,
    /// The same for a mesh of weighted nodes.
    Skinned,
    /// `prt`: precomputed radiance transfer.
    Prt,
    /// A vertex shader's own code for one kind of vertex: the tag's path, and
    /// in brackets the classification, by number or name
    /// (`rasterizer\vertex_shaders_dx9\decorator[screen]`). Without brackets
    /// the first, `world`.
    Decorator(String),
    /// The vertex shader a pass names, as its tag: the field is the
    /// classification's code (`geometry classifications dx9[1]/code`). A
    /// shader one of our stages was written from gives that stage, in the form
    /// the classification asks for.
    Translated(ShaderFile),
    /// `screen`, for vertices already in clip space.
    Screen,
    /// An otherwise unchanged vertex stage drawn at the reversed far depth.
    AtFarPlane(Box<Self>),
}

/// Where Halo 2's vertex shaders are.
const HALO2_FOLDER: &str = "rasterizer\\vertex_shaders_dx9\\";
/// Where Halo CE's are, under the kit.
const HALO1_FOLDER: &str = "shaders\\vsh\\";

/// The code of each `geometry classifications dx9` element, in the order of
/// the `vertex_shader` group. A source file is asked for by a field that lives
/// as long as the program, so each is spelled out.
pub(crate) static CLASSIFICATIONS: [(&str, &str); 12] = [
    ("world", "geometry classifications dx9[0]/code"),
    ("rigid", "geometry classifications dx9[1]/code"),
    ("rigid boned", "geometry classifications dx9[2]/code"),
    ("skinned 1 bone", "geometry classifications dx9[3]/code"),
    ("skinned 2 bone", "geometry classifications dx9[4]/code"),
    ("skinned 3 bone", "geometry classifications dx9[5]/code"),
    ("skinned 4 bone", "geometry classifications dx9[6]/code"),
    ("screen", "geometry classifications dx9[7]/code"),
    ("parallel", "geometry classifications dx9[8]/code"),
    ("perpendicular", "geometry classifications dx9[9]/code"),
    ("vertical", "geometry classifications dx9[10]/code"),
    ("horizontal", "geometry classifications dx9[11]/code"),
];

/// How a stage's vertices get into the world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// By the placement alone.
    World,
    /// By the mesh's one node, then the placement.
    Rigid,
    /// By their weighted nodes, then the placement.
    Skinned,
}

/// A stage written here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Program {
    /// All four texture coordinates through their transforms.
    Default,
    /// `tc0` is the reflection vector.
    Reflection,
    /// The surface pushed along its normal, with 3D coordinates from position.
    Offset,
    /// Tangent space in `tc1..3`, the vector to the eye in their `w`.
    Bumped,
    /// A lightmap pass. Every variant has its base coordinates in `tc0`, the
    /// bump map's in `tc2`, the direct light in tangent space in `tc3`, and
    /// the eye and indirect light packed into the two colors. They differ in
    /// the rest.
    Lightmap,
    /// `tc1` is the reflection vector.
    LightmapEnv,
    /// Adds a mask at `tc4`.
    LightmapMark,
    /// Reflection in `tc1`, detail at `tc4`, two masks at `tc5` and `tc6`.
    LightmapEnvStencil,
    /// Masks at `tc4` and `tc5`.
    LightmapMarkStencil,
    /// `tc1` is the tangent-space eye vector, otherwise as `LightmapEnvStencil`.
    LightmapStencil,
    /// Reads the texaccum target back: `tc0` is the pixel's screen position
    /// and `tc1` the reflection vector.
    LightmapTarget,
    /// `LightmapTarget` with the tangent-space eye vector in `tc1`.
    LightmapTargetEye,
    /// `tc1` is the tangent-space eye vector, and only base and bump are read.
    LightmapEye,
    /// `LightmapEye` with a chained map at `tc4` and a third at `tc5`.
    LightmapEyeBlend,
    /// Fills the texaccum target: base, detail and two masks.
    Texaccum,
    /// A bump at `tc0`, and in `tc1` and `tc2` the rows that turn it into a
    /// bent screen position to read the frame behind at.
    ActiveCamo,
    /// One map at `tc0`.
    TextureCamera,
    /// The frame behind it at `tc0`, and three maps laid out across the view.
    Hologram,
    /// Precomputed radiance transfer, reading the texaccum target at `tc0`.
    Prt,
    /// `Prt` with its own base at `tc0` and a detail map at `tc4`.
    PrtDetail,
    /// Self-illumination: four coordinates off one base transform.
    Emissive,
    /// A reflection without a bump basis: the eye in `tc2`, reflection in `tc3`.
    Environment,
    /// A sphere light's diffuse pass: the light in tangent space in `tc1`, and
    /// the position within its falloff volume in `tc3`.
    LightDiffuse,
    /// `LightDiffuse` reading its albedo from the texaccum target.
    LightDiffuseTarget,
    /// `LightDiffuse` with a detail map at `tc4`.
    LightDiffuseDetail,
    /// A frustum light's diffuse pass: the light in tangent space in `tc1`, the
    /// gel's projection in `tc3`, its falloff in one color and near plane in
    /// the other.
    LightGel,
    /// `LightGel` reading its albedo from the texaccum target.
    LightGelTarget,
    /// `LightGel` with a detail map at `tc4`.
    LightGelDetail,
    /// A sphere light's specular pass: light and eye in tangent space.
    LightSpecular,
    /// A frustum light's diffuse and specular together, through the frame's
    /// alpha: light and eye in tangent space, the falloff in a color.
    LightFrustum,
    /// `LightFrustum` reading its albedo from the texaccum target.
    LightFrustumTarget,
    /// `LightFrustum` with a detail map at `tc4`.
    LightFrustumDetail,
    /// `LightFrustum` without the eye: the frustum light's diffuse pass of a
    /// shader without specular, and the first person's.
    LightFrustumNoEye,
    /// `LightFrustumNoEye` with a detail map at `tc3`.
    LightFrustumNoEyeDetail,
    /// `LightFrustumNoEye` reading its albedo from the texaccum target: the
    /// falloff in `tc0.z` and the fog, none in a color.
    LightFrustumNoEyeTarget,
    /// `lightmap_dynamic_tex_change_color`: base at `tc0` and `tc1`, the two
    /// lightmap colors by the light's vectors in the first color, the
    /// specular tints by the eye in the second.
    LightmapChangeColor,
    /// `LightmapChangeColor` with the reflection vector in `tc2`.
    LightmapChangeColorEnv,
    /// `lightmap_dynamic_tex_change_color_default`: base and bump, the two
    /// light vectors in tangent space.
    LightmapChangeColorDefault,
    /// `stencil_env_super_fast`: the reflection vector in `tc0`, the tints by
    /// the eye.
    EnvironmentSuperFast,
    /// `transparent_simple_world`: the map as it lies, and the vertex's
    /// color.
    SimpleWorld,
    /// `water_pool`: the bump map laid by position, the frame behind at the
    /// pixel twice, the sun's spot.
    WaterPool,
    /// `water_pool_static`: the frame behind not held to the screen, and a
    /// refraction map at `tc2`.
    WaterPoolStatic,
    /// `water_static`: the ocean's static passes, faded by the water's fog.
    WaterStatic,
    /// Halo CE's `model.vsh`.
    CeModel,
    /// Shared output of CE's model and environment fog-screen vertices.
    CeFogScreen,
    /// Halo CE's `Bumped`, whose two passes fade in the fog.
    CeBumped,
    /// Halo CE's `transparent_generic`: four maps through their transforms,
    /// the fades in the colors.
    CeTransparent,
    /// With the first map a cube, by the reflection.
    CeTransparentReflection,
    /// By the normal.
    CeTransparentObject,
    /// By the vector to the eye.
    CeTransparentViewer,
    /// With the first map laid across the view.
    CeTransparentScreen,
    /// With the light on the object in the first color.
    CeTransparentLit,
    /// Halo CE's glass: two maps by scale, lit as `CeModel` is.
    CeGlassLit,
    /// With the lightmap page's texcoord.
    CeGlassPage,
    /// A reflection with no bump map to bend it.
    CeGlassFlat,
    /// One map, as it lies.
    CeMeter,
    /// Water's base map, and the eye in tangent space.
    CeWaterOpacity,
    /// Two 3D noise lookups by position, pushed out along the normal.
    CePlasma,
    /// `model_active_camouflage.vsh`: the view-space normal, and how far the
    /// surface bends the frame behind it at this distance.
    CeActiveCamo,
}

/// What a level's lightmap pass adds to its dynamic twin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BakedLight {
    /// `lightmap_perpixel_*`: the lightmap's coordinates and the direction the
    /// light comes from.
    PerPixel,
    /// `lightmap_pervertex_*`: that direction and the vertex's own light.
    PerVertex,
}

/// One of our stages, and what the vertices and the pass ask of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stage {
    program: Program,
    form: Form,
    baked: Option<BakedLight>,
    /// A `*_sky` shader: its vertices are on the far plane.
    far: bool,
}

impl Stage {
    const fn plain(program: Program, form: Form) -> Self {
        Self { program, form, baked: None, far: false }
    }
}

/// Halo 2's vertex shaders our stages were written from.
pub(super) const HALO2_PROGRAMS: [(&str, Program); 47] = [
    ("transparent_generic_default", Program::Default),
    ("transparent_generic_reflection", Program::Reflection),
    ("transparent_generic_offset", Program::Offset),
    ("stencil_env_bumped_tangentspace", Program::Bumped),
    ("lightmap_dynamic_tex_detail", Program::Lightmap),
    ("lightmap_dynamic_tex_env", Program::LightmapEnv),
    ("lightmap_dynamic_tex_mark", Program::LightmapMark),
    ("lightmap_dynamic_tex_env_stencil", Program::LightmapEnvStencil),
    ("lightmap_dynamic_tex_mark_stencil", Program::LightmapMarkStencil),
    ("lightmap_dynamic_tex_stencil", Program::LightmapStencil),
    ("lightmap_dynamic_env", Program::LightmapTarget),
    ("lightmap_dynamic", Program::LightmapTargetEye),
    ("lightmap_dynamic_tex", Program::LightmapEye),
    ("lightmap_dynamic_tex_detail_blend", Program::LightmapEyeBlend),
    ("hologram", Program::Hologram),
    ("texture_camera", Program::TextureCamera),
    ("transparent_active_camo_viewer_normal", Program::ActiveCamo),
    ("prt", Program::Prt),
    ("prt_lightmap", Program::PrtDetail),
    ("stencil_texture", Program::Texaccum),
    ("stencil_emissive", Program::Emissive),
    ("stencil_env", Program::Environment),
    ("lightaccum_sphere_diffuse_tex", Program::LightDiffuse),
    ("lightaccum_sphere_diffuse", Program::LightDiffuseTarget),
    ("lightaccum_sphere_diffuse_tex_detail", Program::LightDiffuseDetail),
    ("lightaccum_frustum_no_specular_gel_tex", Program::LightGel),
    ("lightaccum_frustum_no_specular_gel", Program::LightGelTarget),
    ("lightaccum_frustum_no_specular_gel_tex_detail", Program::LightGelDetail),
    ("stencil_light_specular_tangentspace_sphere", Program::LightSpecular),
    ("lightaccum_frustum_tex", Program::LightFrustum),
    ("lightaccum_frustum", Program::LightFrustumTarget),
    ("lightaccum_frustum_tex_detail", Program::LightFrustumDetail),
    // The kit's files below each match the program they are listed with
    // line for line.
    ("lightaccum_frustum_no_specular_tex", Program::LightFrustumNoEye),
    ("lightaccum_frustum_tex_first_person", Program::LightFrustumNoEye),
    ("lightaccum_frustum_no_specular_tex_detail", Program::LightFrustumNoEyeDetail),
    ("lightaccum_frustum_tex_first_person_detail", Program::LightFrustumNoEyeDetail),
    ("lightaccum_frustum_tex_first_person_change_color", Program::LightFrustumNoEyeDetail),
    ("lightaccum_frustum_no_specular", Program::LightFrustumNoEyeTarget),
    // `water_edge_blend` is `texture_camera`: one map through `Cn0`.
    ("water_edge_blend", Program::TextureCamera),
    ("lightmap_dynamic_tex_change_color", Program::LightmapChangeColor),
    ("lightmap_dynamic_tex_change_color_env", Program::LightmapChangeColorEnv),
    ("lightmap_dynamic_tex_change_color_default", Program::LightmapChangeColorDefault),
    ("stencil_env_super_fast", Program::EnvironmentSuperFast),
    ("transparent_simple_world", Program::SimpleWorld),
    ("water_pool", Program::WaterPool),
    ("water_pool_static", Program::WaterPoolStatic),
    ("water_static", Program::WaterStatic),
];

/// Halo CE's, without the `_m` of a file for skinned vertices.
pub(super) const HALO1_PROGRAMS: [(&str, Program); 18] = [
    ("model", Program::CeModel),
    ("environment_fog_screen", Program::CeFogScreen),
    ("model_fog_screen", Program::CeFogScreen),
    ("model_active_camouflage", Program::CeActiveCamo),
    ("transparent_generic", Program::CeTransparent),
    ("transparent_generic_reflection", Program::CeTransparentReflection),
    ("transparent_generic_object_centered", Program::CeTransparentObject),
    ("transparent_generic_viewer_centered", Program::CeTransparentViewer),
    ("transparent_generic_screenspace", Program::CeTransparentScreen),
    ("transparent_generic_lit", Program::CeTransparentLit),
    ("transparent_glass_diffuse_light", Program::CeGlassLit),
    ("transparent_glass_tint", Program::CeGlassLit),
    ("transparent_glass_reflection_flat", Program::CeGlassFlat),
    ("transparent_glass_reflection_bumped", Program::CeBumped),
    ("transparent_meter", Program::CeMeter),
    ("transparent_plasma", Program::CePlasma),
    ("transparent_water_opacity", Program::CeWaterOpacity),
    ("transparent_water_reflection", Program::CeBumped),
];

/// Where a pass's vertex stage comes from.
enum Origin<File> {
    Ours(Stage),
    /// The kit's own code, read from this file.
    Kit(File),
}

impl<File> Origin<File> {
    /// Our stages take the view's matrix from the View row. The kits' have it
    /// in the first four registers of a bank of their own.
    fn link_rules(&self) -> Dx9LinkRules {
        match self {
            Self::Ours(stage) => Dx9LinkRules { kit_clip: false, vertex_bank: None, pin_far: stage.far },
            Self::Kit(_) => Dx9LinkRules { kit_clip: true, vertex_bank: Some(VERTEX_BANK), pin_far: false },
        }
    }
}

impl Halo1Vertex {
    /// The stage's GLSL. Its registers are loose `uniform`s and its `main`
    /// leaves y up: only [`link_dx9`](crate::link_dx9::link_dx9) takes it.
    pub fn text(&self, sources: &dyn ShaderSources) -> Result<String, ShaderFault> {
        match self.origin() {
            Origin::Ours(stage) => Ok(stage.text()),
            Origin::Kit(path) => kit_text_halo1(&path, sources),
        }
    }

    /// How [`Self::text`] is linked.
    pub fn link_rules(&self) -> Dx9LinkRules {
        self.origin().link_rules()
    }

    /// Select the stream variant of a translated CE pass. The BSP has no
    /// node weights; models use the kit's `_m` form of these same stages.
    pub fn for_mesh(&self, skinned: bool) -> Self {
        let file = match self {
            Self::Model if !skinned => "model",
            Self::ModelReflection if !skinned => "transparent_glass_reflection_bumped",
            Self::Transparent if !skinned => "transparent_generic",
            Self::TransparentCube if !skinned => "transparent_generic_reflection",
            Self::TransparentLit if !skinned => "transparent_generic_lit",
            Self::Kit(file) => {
                let name = leaf(file);
                let stem = name.strip_suffix("_m").unwrap_or(&name);
                if !HALO1_PROGRAMS.iter().any(|(known, _)| *known == stem) {
                    return self.clone();
                }
                let suffix = if skinned { "_m" } else { "" };
                return Self::Kit(format!("{stem}{suffix}.vsh"));
            }
            Self::Model
            | Self::ModelReflection
            | Self::Environment
            | Self::Transparent
            | Self::TransparentCube
            | Self::TransparentLit
            | Self::GlassDiffuseLight
            | Self::Sprite
            | Self::Screen => return self.clone(),
        };
        Self::Kit(format!("{file}.vsh"))
    }

    /// The kit's file by its path under the kit.
    fn origin(&self) -> Origin<String> {
        let ours = |program| Origin::Ours(Stage::plain(program, Form::Skinned));
        let kit = |file: &str| Origin::Kit(format!("{HALO1_FOLDER}{file}"));
        match self {
            Self::Model => ours(Program::CeModel),
            Self::ModelReflection => ours(Program::CeBumped),
            Self::Transparent => ours(Program::CeTransparent),
            Self::TransparentCube => ours(Program::CeTransparentReflection),
            Self::TransparentLit => ours(Program::CeTransparentLit),
            Self::GlassDiffuseLight => Origin::Ours(Stage::plain(Program::CeGlassPage, Form::World)),
            Self::Environment => kit("environment_lightmap.vsh"),
            Self::Sprite => kit("effect.vsh"),
            Self::Screen => kit("screen.vsh"),
            Self::Kit(file) => {
                let leaf = leaf(file);
                let name = leaf.strip_suffix("_m").unwrap_or(&leaf);
                match HALO1_PROGRAMS.iter().find(|(known, _)| *known == name) {
                    Some((_, program)) => {
                        let form = if leaf.ends_with("_m") { Form::Skinned } else { Form::World };
                        Origin::Ours(Stage::plain(*program, form))
                    }
                    None if file.contains(['\\', '/']) => Origin::Kit(file.clone()),
                    None => kit(file),
                }
            }
        }
    }
}

impl Halo2Vertex {
    /// Keep this stage's vertex program and output its position at far depth.
    pub fn at_far_plane(self) -> Self {
        Self::AtFarPlane(Box::new(self))
    }

    /// The stage's GLSL, as [`Halo1Vertex::text`] gives it.
    pub fn text(&self, sources: &dyn ShaderSources) -> Result<String, ShaderFault> {
        match self.origin()? {
            Origin::Ours(stage) => Ok(stage.text()),
            Origin::Kit(file) => {
                let source = read(&file, sources)?;
                // The tags' code includes nothing.
                let translated = kit_vertex_stage(&source, &mut |_: &str, _: &str| None).map_err(|why| fault(&file, why))?;
                Ok(as_dx9_stage(&translated))
            }
        }
    }

    /// How [`Self::text`] is linked. A `*_sky` shader is pinned to the far
    /// plane.
    pub fn link_rules(&self) -> Dx9LinkRules {
        // A stage that has no text is never linked.
        let mut rules = self.origin().map_or(Dx9LinkRules { kit_clip: true, vertex_bank: None, pin_far: false }, |origin| origin.link_rules());
        rules.pin_far |= matches!(self, Self::AtFarPlane(_));
        rules
    }

    /// Whether the rows of `u_texture_rows` hold a map's scale and offset
    /// instead of a transform's two rows.
    pub fn uses_scale_rows(&self) -> bool {
        self.ours().is_some_and(|stage| !matches!(stage.program, Program::Default | Program::Reflection | Program::Offset))
    }

    /// Whether they also carry lone values, which a pass gives by component.
    pub fn takes_row_values(&self) -> bool {
        self.ours().is_some_and(|stage| {
            matches!(stage.program, Program::ActiveCamo | Program::Offset | Program::Prt | Program::PrtDetail)
        })
    }

    fn ours(&self) -> Option<Stage> {
        match self.origin() {
            Ok(Origin::Ours(stage)) => Some(stage),
            Ok(Origin::Kit(_)) | Err(_) => None,
        }
    }

    fn origin(&self) -> Result<Origin<ShaderFile>, ShaderFault> {
        let tag = |name: &str, field: &'static str| ShaderFile::Tag { group: *b"vrtx", name: name.to_owned(), field };
        Ok(match self {
            Self::World => Origin::Ours(Stage::plain(Program::Default, Form::World)),
            Self::Rigid => Origin::Ours(Stage::plain(Program::Default, Form::Rigid)),
            Self::Skinned => Origin::Ours(Stage::plain(Program::Default, Form::Skinned)),
            Self::Prt => Origin::Ours(Stage::plain(Program::Prt, Form::Skinned)),
            Self::Screen => Origin::Kit(tag(&format!("{HALO2_FOLDER}screen"), CLASSIFICATIONS[0].1)),
            Self::AtFarPlane(vertex) => return vertex.origin(),
            Self::Decorator(path) => {
                let (name, wanted) = path.strip_suffix(']').and_then(|open| open.split_once('[')).unwrap_or((path.as_str(), "world"));
                let by_number = wanted.trim().parse::<usize>().ok().and_then(|index| CLASSIFICATIONS.get(index));
                let by_name = || CLASSIFICATIONS.iter().find(|(known, _)| known.eq_ignore_ascii_case(wanted.trim()));
                let Some((_, field)) = by_number.or_else(by_name) else {
                    return Err(ShaderFault { what: path.clone(), why: ShaderFaultKind::NoSuchEntry });
                };
                Origin::Kit(tag(name, field))
            }
            Self::Translated(file) => {
                let ours = match file {
                    ShaderFile::Tag { name, field, .. } => halo2_stage(name, field),
                    ShaderFile::Kit(path) => halo2_stage(path, ""),
                    ShaderFile::Include(_) | ShaderFile::Embedded { .. } => None,
                };
                ours.map_or_else(|| Origin::Kit(file.clone()), Origin::Ours)
            }
        })
    }
}

/// The file name at the end of `path`, without its extension, in lower case.
fn leaf(path: &str) -> String {
    let leaf = path.rsplit(['\\', '/']).next().unwrap_or(path);
    leaf.split('.').next().unwrap_or(leaf).to_ascii_lowercase()
}

/// Our stage for a Halo 2 vertex shader, in the form of the classification
/// `field` names; without one, the form that takes every vertex.
fn halo2_stage(path: &str, field: &str) -> Option<Stage> {
    let leaf = leaf(path);
    let (name, far) = match leaf.strip_suffix("_sky") {
        Some(name) => (name, true),
        None => (leaf.as_str(), false),
    };
    let form = match CLASSIFICATIONS.iter().position(|(_, code)| *code == field) {
        Some(0) => Form::World,
        Some(1) => Form::Rigid,
        _ => Form::Skinned,
    };
    let of = |name: &str| HALO2_PROGRAMS.iter().find(|(known, _)| *known == name).map(|(_, program)| *program);
    // A level's lightmap passes do what the dynamic ones do and write the
    // baked light over it. One without a twin has the plain one's rest.
    for (prefix, baked) in [("lightmap_perpixel", BakedLight::PerPixel), ("lightmap_pervertex", BakedLight::PerVertex)] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let program = of(&format!("lightmap_dynamic{rest}")).filter(|program| program.is_lightmap()).unwrap_or(Program::Lightmap);
            return Some(Stage { program, form, baked: Some(baked), far });
        }
    }
    Some(Stage { program: of(name)?, form, baked: None, far })
}

/// A Halo CE vertex shader of the kit, its includes beside it.
fn kit_text_halo1(path: &str, sources: &dyn ShaderSources) -> Result<String, ShaderFault> {
    let file = ShaderFile::Kit(path.to_owned());
    let source = read(&file, sources)?;
    let folder = &path[..path.rfind(['\\', '/']).map_or(0, |at| at + 1)];
    // The first include that cannot be read: the preprocessor only knows that
    // there was none.
    let mut missing = None;
    let translated = kit_vertex_stage(&source, &mut |name: &str, from: &str| {
        let folder = from.rfind(['\\', '/']).map_or(folder, |at| &from[..at + 1]);
        let included = format!("{folder}{}", name.replace('/', "\\"));
        match read(&ShaderFile::Kit(included.clone()), sources) {
            Ok(text) => Some((Arc::from(included), Arc::new(Lines::of(&text)))),
            Err(why) => {
                if missing.is_none() {
                    missing = Some(why);
                }
                None
            }
        }
    });
    match (translated, missing) {
        (Ok(text), _) => {
            let trimmed = match path.strip_prefix(HALO1_FOLDER) {
                // These world shaders read the kit bank directly. Other kit
                // shaders can have runtime indices or external bank writers.
                Some("environment_lightmap.vsh" | "environment_texture.vsh" | "environment_fog.vsh") => trim_static_vertex_bank(&text),
                _ => None,
            };
            Ok(as_halo1_stage(trimmed.as_deref().unwrap_or(&text)))
        }
        (Err(_), Some(missing)) => Err(missing),
        (Err(why), None) => Err(fault(&file, why)),
    }
}

/// `file`'s text.
pub(super) fn read(file: &ShaderFile, sources: &dyn ShaderSources) -> Result<Arc<str>, ShaderFault> {
    match sources.file(file) {
        Ok(source) => Ok(source.text.clone()),
        Err(SourceError::Missing) => Err(ShaderFault { what: named(file), why: ShaderFaultKind::MissingFile(file.clone()) }),
        Err(SourceError::Unreadable(why)) => Err(fault(file, why.to_string())),
    }
}

pub(super) fn fault(file: &ShaderFile, why: String) -> ShaderFault {
    ShaderFault { what: named(file), why: ShaderFaultKind::Translate(why) }
}

/// A file as a note names it.
fn named(file: &ShaderFile) -> String {
    match file {
        ShaderFile::Include(name) | ShaderFile::Kit(name) | ShaderFile::Tag { name, .. } => name.clone(),
        ShaderFile::Embedded { shader, file } => format!("{shader}: {file}"),
    }
}

impl Program {
    /// Whether this is one of the lightmap family.
    fn is_lightmap(self) -> bool {
        matches!(
            self,
            Self::Lightmap
                | Self::LightmapEnv
                | Self::LightmapMark
                | Self::LightmapEnvStencil
                | Self::LightmapMarkStencil
                | Self::LightmapStencil
                | Self::LightmapTarget
                | Self::LightmapTargetEye
                | Self::LightmapEye
                | Self::LightmapEyeBlend
                | Self::Texaccum
        )
    }

    /// What the program writes: what it has in common with its variants, and
    /// what is its own.
    fn outputs(self) -> (&'static str, &'static str) {
        /// The texaccum target, or the frame behind, at the pixel's own place.
        const SCREEN: &str = "v_tc0 = vec4((gl_Position.xy + gl_Position.w) * 0.5, gl_Position.ww);";
        const DETAIL: &str = "v_tc4.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;";
        match self {
            Self::Default => (
                "v_tc0.xy = vec2(row(0, uv), row(1, uv));
    v_tc1.xy = vec2(row(2, uv), row(3, uv));
    v_tc2.xy = vec2(row(4, uv), row(5, uv));
    v_tc3.xy = vec2(row(6, uv), row(7, uv));
    v_color1 = vec4(h2_vertex_fog(position));",
                "",
            ),
            Self::Reflection => (
                "v_tc0.xyz = normal * dot(to_eye, normal) * u_reflection_scale.x - to_eye;
    v_tc1.xy = vec2(row(2, uv), row(3, uv));
    v_tc2.xy = vec2(row(4, uv), row(5, uv));
    v_tc3.xy = vec2(row(6, uv), row(7, uv));
    v_color1 = vec4(h2_vertex_fog(position));",
                "",
            ),
            Self::Offset => (
                "v_tc0.xyz = vec3(row(0, position), row(1, position), row(2, position));
    v_tc1.xyz = vec3(row(3, position), row(4, position), row(5, position));
    v_color1 = vec4(h2_vertex_fog(position));",
                "",
            ),
            Self::Bumped => (BUMPED, ""),
            Self::CeBumped => (BUMPED, CE_BUMPED_FOG),
            Self::Lightmap
            | Self::LightmapEnv
            | Self::LightmapMark
            | Self::LightmapEnvStencil
            | Self::LightmapMarkStencil
            | Self::LightmapStencil
            | Self::LightmapTarget
            | Self::LightmapTargetEye
            | Self::LightmapEye
            | Self::LightmapEyeBlend
            | Self::Texaccum => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = base;
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3.xyz = tangent_space(-u_light_direct.xyz, tangent, binormal, normal);
    vec3 eye_vector = tangent_space(to_eye, tangent, binormal, normal);
    v_color0 = vec4(normalize(eye_vector) * 0.5 + 0.5, 1.0);
    vec3 indirect = tangent_space(-u_light_indirect.xyz, tangent, binormal, normal);
    v_color1 = vec4(normalize(indirect) * 0.5 + 0.5, 1.0);",
                self.lightmap_outputs(),
            ),
            Self::ActiveCamo => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    vec3 view_axis_right = view_right();
    vec3 view_axis_up = view_up();
    vec3 view_axis_back = view_back();
    v_tc0.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_color0 = vec4(tangent_space(view_axis_back, tangent, binormal, normal) * 0.5 + 0.5, 1.0);
    vec3 view_normal = vec3(dot(view_axis_right, normal), dot(view_axis_up, normal), dot(view_axis_back, normal));
    v_tc3.xyz = view_normal;
    float bend = log2(max(view_normal.z, 0.0));
    vec4 refraction = vec4(
        view_normal.xy * pow(2.0, bend * u_texture_rows[9].y) * u_texture_rows[8].y + u_texture_rows[8].zw,
        vec2(pow(2.0, bend * u_texture_rows[9].x) * u_texture_rows[8].x));
    refraction *= u_texture_rows[9].z / 320.0;
    vec2 screen = gl_Position.xy / gl_Position.w * 0.5 + 0.5;
    vec3 across = view_axis_right * refraction.z;
    vec3 down = view_axis_up * refraction.w;
    v_tc1 = vec4(dot(across, tangent), dot(across, binormal), screen.x + refraction.x, 1.0);
    // The game's screen runs down, a target's rows run up.
    v_tc2 = vec4(dot(down, tangent), dot(down, binormal), screen.y - refraction.y, 1.0);
    v_tc2.xy = -v_tc2.xy;
    v_fog = dot(-to_eye, view_axis_back) * u_texture_rows[5].x + u_texture_rows[5].y;",
                "",
            ),
            Self::TextureCamera => ("v_tc0.xy = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;", ""),
            Self::Hologram => (
                "vec3 offset = position - baboon_draw_eye.xyz;
    vec2 across = vec2(dot(offset, view_right()), dot(offset, view_up()));
    v_tc1.xy = across * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc2.xy = across * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc3.xy = across * u_texture_rows[2].xy + u_texture_rows[2].zw;",
                SCREEN,
            ),
            Self::Prt => (PRT, SCREEN),
            Self::PrtDetail => (
                PRT,
                "v_tc0.xy = base;
    v_tc4.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;",
            ),
            Self::Emissive => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc1.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc2.xy = base * u_texture_rows[3].xy + u_texture_rows[3].zw;
    v_tc3.xy = base * u_texture_rows[4].xy + u_texture_rows[4].zw;",
                "",
            ),
            Self::Environment => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc1.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc2.xyz = tangent_space(to_eye, tangent, binormal, normal);
    v_tc3.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;",
                "",
            ),
            Self::LightDiffuse => (LIGHT_DIFFUSE, ""),
            Self::LightDiffuseTarget => (LIGHT_DIFFUSE, SCREEN),
            Self::LightDiffuseDetail => (LIGHT_DIFFUSE, DETAIL),
            Self::LightGel => (LIGHT_GEL, ""),
            Self::LightGelTarget => (LIGHT_GEL, SCREEN),
            Self::LightGelDetail => (LIGHT_GEL, DETAIL),
            Self::LightFrustum => (LIGHT_FRUSTUM, ""),
            Self::LightFrustumTarget => (LIGHT_FRUSTUM, SCREEN),
            Self::LightFrustumDetail => (LIGHT_FRUSTUM, DETAIL),
            Self::LightFrustumNoEye => (LIGHT_FRUSTUM_NO_EYE, ""),
            Self::LightFrustumNoEyeDetail => (LIGHT_FRUSTUM_NO_EYE, "v_tc3.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;"),
            Self::LightFrustumNoEyeTarget => (
                LIGHT_FRUSTUM_NO_EYE,
                "v_tc0 = vec4((gl_Position.xy + gl_Position.w) * 0.5, falloff, gl_Position.w);
    v_color0 = vec4(1.0);
    v_fog = falloff;",
            ),
            Self::LightmapChangeColor => (LIGHTMAP_CHANGE_COLOR, ""),
            Self::LightmapChangeColorEnv => (LIGHTMAP_CHANGE_COLOR, "v_tc2.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;"),
            Self::LightmapChangeColorDefault => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = base;
    v_tc1.xy = base;
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3.xyz = tangent_space(-u_light_direct.xyz, tangent, binormal, normal);
    v_color0 = vec4(1.0);
    v_color1 = vec4(tangent_space(-u_light_indirect.xyz, tangent, binormal, normal) * 0.5 + 0.5, 1.0);",
                "",
            ),
            // The tints by the eye in the first color are the stage's own.
            Self::EnvironmentSuperFast => ("v_tc0.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;", ""),
            Self::SimpleWorld => (
                "v_tc0.xy = uv.xy;
    v_color0 = vec4(a_lightmap_color, 1.0);",
                "",
            ),
            Self::WaterPool => (
                WATER_POOL,
                "v_tc1.xy = max(min(screen.xy / screen.w, water_row(0).x), 0.0);
    v_tc2.xy = v_tc1.xy;",
            ),
            Self::WaterPoolStatic => (
                WATER_POOL,
                "v_tc1 = vec4(screen.xyz / screen.w, 1.0);
    v_tc2.xy = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;",
            ),
            Self::WaterStatic => (
                "vec4 screen = water_screen(gl_Position);
    v_fog = gl_Position.w * water_row(3).x + water_row(3).y;
    v_tc0.xyz = vec3(position.xy * u_texture_rows[2].xy + u_texture_rows[2].zw, v_fog);
    v_tc1 = vec4(screen.xyz / screen.w, 1.0);
    v_tc2.xy = (position.xy * water_row(0).xy - water_row(1).xy) * water_row(1).zw * 0.5 + 0.5;
    v_tc3.xy = normalize(to_eye).xy * 0.5 + 0.5;
    v_color0 = water_row(2);
    v_color1.rgb = water_row(4).rgb;",
                "",
            ),
            Self::LightSpecular => (
                "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc1.xyz = tangent_space(u_light_position.xyz - position, tangent, binormal, normal);
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3.xyz = tangent_space(to_eye, tangent, binormal, normal);
    v_color0 = u_tints[0];
    v_color1 = u_tints[1];",
                "",
            ),
            Self::CeModel => (CE_MODEL, CE_MODEL_FOG),
            Self::CeFogScreen => (
                "v_tc0.x = row(1, position);
    v_tc1.xy = uv.xy * u_texture_rows[0].xy;",
                "",
            ),
            Self::CeTransparent => (CE_TRANSPARENT, ""),
            Self::CeTransparentReflection => ("vec3 cube = normal * dot(to_eye, normal) * 2.0 - to_eye;", CE_TRANSPARENT_CUBE),
            Self::CeTransparentObject => ("vec3 cube = normal;", CE_TRANSPARENT_CUBE),
            Self::CeTransparentViewer => ("vec3 cube = to_eye;", CE_TRANSPARENT_CUBE),
            Self::CeTransparentScreen => (
                CE_TRANSPARENT,
                "v_tc0 = vec4(row(0, vec3(gl_Position.xy, 0.0)) + u_texture_rows[0].w * (gl_Position.w - 1.0),
        row(1, vec3(gl_Position.xy, 0.0)) + u_texture_rows[1].w * (gl_Position.w - 1.0), 0.0, gl_Position.w);",
            ),
            Self::CeTransparentLit => (CE_TRANSPARENT, CE_LIGHT_ON_TRANSPARENT),
            Self::CeGlassLit | Self::CeGlassPage => (CE_GLASS_LIGHT, CE_GLASS_FOG),
            Self::CeGlassFlat => (
                "v_tc0.xy = uv.xy * u_texture_rows[2].xy;
    v_tc1.xyz = tangent_space(view_back(), tangent, binormal, normal);
    v_tc2.xyz = normal;
    v_tc3.xyz = normal * dot(to_eye, normal) * 2.0 - to_eye;",
                CE_GLASS_FOG,
            ),
            Self::CeMeter => ("v_tc0.xy = uv.xy;", ""),
            Self::CeWaterOpacity => (
                "v_tc0.xy = uv.xy;
    v_tc1.xyz = tangent_space(to_eye, tangent, binormal, normal);",
                CE_WATER_FOG,
            ),
            Self::CeActiveCamo => (
                "vec3 view_axis_back = view_back();
    float depth = dot(to_eye, view_axis_back);
    float near = clamp(u_texture_rows[0].y / (depth * depth), 0.0, 1.0);
    v_color0 = vec4(u_texture_rows[1].rgb, near);
    v_tc0.xyz = vec3(dot(normal, view_right()), dot(normal, view_up()), -dot(normal, view_axis_back));
    v_tc1.xyz = vec3(near * u_texture_rows[0].x, 0.0, 1.0 / baboon_draw_params.y);
    // The game's screen runs down, a target's rows run up.
    v_tc2.xyz = vec3(0.0, -near * u_texture_rows[0].x, 1.0 / baboon_draw_params.z);",
                "",
            ),
            Self::CePlasma => (
                "vec4 place = vec4(a_position, 1.0);
    v_tc0.xyz = vec3(dot(place, u_texture_rows[0]), dot(place, u_texture_rows[1]),
        dot(place, u_texture_rows[2]));
    v_tc1.xyz = vec3(dot(place, u_texture_rows[3]), dot(place, u_texture_rows[4]),
        dot(place, u_texture_rows[5]));
    v_color0 = clamp(u_texture_rows[7] * dot(normalize(to_eye), normal) + u_texture_rows[6], 0.0, 1.0);",
                CE_GLASS_FOG,
            ),
        }
    }

    /// What differs between the lightmap variants.
    fn lightmap_outputs(self) -> &'static str {
        match self {
            Self::LightmapEnv => "v_tc1.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;",
            Self::LightmapMark => {
                "v_tc1.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc4.xy = base * u_texture_rows[3].xy;"
            }
            Self::LightmapEnvStencil => {
                "v_tc1.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;
    v_tc4.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc5.xy = base * u_texture_rows[3].xy;
    v_tc6.xy = base * u_texture_rows[3].zw;"
            }
            Self::LightmapMarkStencil => {
                "v_tc1.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc4.xy = base * u_texture_rows[3].xy;
    v_tc5.xy = base * u_texture_rows[3].zw;"
            }
            Self::LightmapTarget => {
                "v_tc0 = vec4((gl_Position.xy + gl_Position.w) * 0.5, gl_Position.ww);
    v_tc1.xyz = normal * dot(normal, to_eye) * u_reflection_scale.x - to_eye;"
            }
            Self::LightmapTargetEye => {
                "v_tc0 = vec4((gl_Position.xy + gl_Position.w) * 0.5, gl_Position.ww);
    v_tc1.xyz = tangent_space(to_eye, tangent, binormal, normal);"
            }
            Self::LightmapEye => "v_tc1.xyz = tangent_space(to_eye, tangent, binormal, normal);",
            Self::LightmapEyeBlend => {
                "v_tc1.xyz = tangent_space(to_eye, tangent, binormal, normal);
    v_tc4.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc5.xy = base * u_texture_rows[3].xy;"
            }
            Self::Texaccum => {
                "v_tc1.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc2.xy = base * u_texture_rows[2].xy;
    v_tc3 = vec4(base * u_texture_rows[2].zw, 0.0, 1.0);"
            }
            Self::LightmapStencil => {
                "v_tc1.xyz = tangent_space(to_eye, tangent, binormal, normal);
    v_tc4.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;
    v_tc5.xy = base * u_texture_rows[3].xy;
    v_tc6.xy = base * u_texture_rows[3].zw;"
            }
            _ => "v_tc1.xy = base * u_texture_rows[1].xy + u_texture_rows[1].zw;",
        }
    }

    /// Where the surface is drawn: Halo 2's offset shader and Halo CE's plasma
    /// move it out along the normal.
    fn drawn_position(self) -> &'static str {
        match self {
            Self::Offset => "position + normal * u_texture_rows[8].w",
            Self::CePlasma => "position + normal * u_texture_rows[0].z",
            _ => "position",
        }
    }
}

impl Stage {
    fn text(self) -> String {
        let (shared, own) = self.program.outputs();
        let baked = match self.baked {
            None => "",
            Some(BakedLight::PerPixel) => PER_PIXEL_LIGHT,
            Some(BakedLight::PerVertex) => PER_VERTEX_LIGHT,
        };
        let on_page = matches!(self.program, Program::CeGlassPage);
        let page = if on_page { "v_tc2.xy = a_lightmap_texcoord;" } else { "" };
        let outputs: Vec<&str> = [shared, own, baked, page].into_iter().map(str::trim).filter(|text| !text.is_empty()).collect();
        let outputs = outputs.join("\n    ");
        let pose = match self.form {
            Form::World => "place_object(position, normal_in, tangent, binormal);",
            Form::Rigid => "move_by_node(position, normal_in, tangent, binormal);\n    place_object(position, normal_in, tangent, binormal);",
            Form::Skinned => "skin(position, normal_in, tangent, binormal);\n    place_object(position, normal_in, tangent, binormal);",
        };

        let mut inputs = String::new();
        if self.form == Form::Skinned {
            inputs.push_str("in vec4 a_node_indices;\nin vec4 a_node_weights;\n");
        }
        if matches!(self.program, Program::Prt | Program::PrtDetail) {
            inputs.push_str(include_str!("shaders/prt.glsl"));
        }
        if on_page {
            inputs.push_str("in vec2 a_lightmap_texcoord;\n");
        }
        if self.baked.is_some() {
            inputs.push_str("in vec2 a_lightmap_texcoord;\nin vec3 a_incident_radiosity;\nin vec3 a_lightmap_color;\n");
        } else if self.program == Program::SimpleWorld {
            inputs.push_str("in vec3 a_lightmap_color;\n");
        }

        let main = fill(include_str!("shaders/stage.vert"), &[("pose", pose), ("drawn", self.program.drawn_position()), ("outputs", outputs.as_str())]);
        let pieces = pieces(&main);
        fill(&main, &[("inputs", inputs.as_str()), ("pieces", pieces.as_str())])
    }
}

/// `text` with each `${name}` replaced.
fn fill(text: &str, slots: &[(&str, &str)]) -> String {
    slots.iter().fold(text.to_owned(), |text, (name, value)| text.replace(&format!("${{{name}}}"), value))
}

/// The functions `text` calls with the uniforms they read, and those they
/// call in turn. A function nobody calls stays out, and its uniforms with it.
fn pieces(text: &str) -> String {
    let mut wanted: Vec<&str> = Vec::new();
    // A piece only calls those before it.
    for (names, piece) in PIECES.iter().rev() {
        let called = |name: &&str| word_count(text, name) > 0 || wanted.iter().any(|piece| word_count(piece, name) > 0);
        if names.iter().any(called) {
            wanted.push(*piece);
        }
    }
    let mut out = String::new();
    for piece in wanted.iter().rev() {
        let _ = writeln!(out, "{}", piece.trim_end());
    }
    out
}

/// What the stages share, each piece with the names it is wanted by. All rows
/// of matrices: a point's coordinate is a row's product with `(p, 1)`.
static PIECES: [(&[&str], &str); 21] = [
    (&["u_texture_rows"], "uniform vec4 u_texture_rows[10];"),
    (&["water_row"], WATER_ROW),
    (&["water_screen"], WATER_SCREEN),
    (&["u_reflection_scale"], "uniform vec4 u_reflection_scale;"),
    (&["u_light_direct"], "uniform vec4 u_light_direct;"),
    (&["u_light_indirect"], "uniform vec4 u_light_indirect;"),
    (&["u_light_position"], "uniform vec4 u_light_position;"),
    (&["u_light_falloff"], "uniform vec4 u_light_falloff;"),
    (&["u_gel_rows"], "uniform vec4 u_gel_rows[4];"),
    (&["u_ce_light"], "uniform vec4 u_ce_light[5];"),
    (
        &["tangent_space"],
        "vec3 tangent_space(vec3 value, vec3 tangent, vec3 binormal, vec3 normal) {
    return vec3(dot(value, tangent), dot(value, binormal), dot(value, normal));
}",
    ),
    (
        &["row"],
        "float row(int index, vec3 point) {
    return dot(u_texture_rows[index].xyz, point) + u_texture_rows[index].w;
}",
    ),
    (
        &["view_back"],
        "// The view's axes, out of its matrix. `w` is the distance along the view;
// a parallel view has none, and looks along what its other two axes span.
vec3 view_back() {
    mat4 view = baboon_draw_view_projection;
    vec3 ahead = vec3(view[0].w, view[1].w, view[2].w);
    if (dot(ahead, ahead) > 0.0) {
        return -normalize(ahead);
    }
    return normalize(cross(vec3(view[0].x, view[1].x, view[2].x), vec3(view[0].y, view[1].y, view[2].y)));
}",
    ),
    (
        &["view_right"],
        "vec3 view_right() {
    mat4 view = baboon_draw_view_projection;
    vec3 back = view_back();
    vec3 across = vec3(view[0].x, view[1].x, view[2].x);
    return normalize(across - back * dot(across, back));
}",
    ),
    (
        &["view_up"],
        "vec3 view_up() {
    mat4 view = baboon_draw_view_projection;
    vec3 back = view_back();
    vec3 up = vec3(view[0].y, view[1].y, view[2].y);
    return normalize(up - back * dot(up, back));
}",
    ),
    (&["ce_point_light"], CE_POINT_LIGHT),
    (&["h2_vertex_fog"], H2_VERTEX_FOG),
    (
        &["place_object"],
        "uniform vec4 u_object[3];
bool given(vec4 a, vec4 b, vec4 c) {
    return dot(a, a) + dot(b, b) + dot(c, c) > 0.0;
}
vec3 turned(vec4 a, vec4 b, vec4 c, vec3 value) {
    return vec3(dot(a.xyz, value), dot(b.xyz, value), dot(c.xyz, value));
}
void moved(vec4 a, vec4 b, vec4 c, inout vec3 position, inout vec3 normal, inout vec3 tangent, inout vec3 binormal) {
    position = turned(a, b, c, position) + vec3(a.w, b.w, c.w);
    normal = turned(a, b, c, normal);
    tangent = turned(a, b, c, tangent);
    binormal = turned(a, b, c, binormal);
}
void place_object(inout vec3 position, inout vec3 normal, inout vec3 tangent, inout vec3 binormal) {
    if (given(u_object[0], u_object[1], u_object[2])) {
        moved(u_object[0], u_object[1], u_object[2], position, normal, tangent, binormal);
    }
}",
    ),
    (
        &["move_by_node"],
        "uniform vec4 u_bones[3];
void move_by_node(inout vec3 position, inout vec3 normal, inout vec3 tangent, inout vec3 binormal) {
    if (given(u_bones[0], u_bones[1], u_bones[2])) {
        moved(u_bones[0], u_bones[1], u_bones[2], position, normal, tangent, binormal);
    }
}",
    ),
    (&["skin"], SKIN),
    (
        &["object_center"],
        "uniform vec4 u_object_center;
vec3 object_center() {
    return u_object_center.w > 0.0 ? u_object_center.xyz : vec3(u_object[0].w, u_object[1].w, u_object[2].w);
}",
    ),
];

/// Sixty-four nodes: the games have 63 at most (`NODEMATRIX_COUNT` of
/// `rasterizer_dx9_vsh_constants.h`). The sum of the weighted vectors is not
/// normalized: the stage does that for the normal, as the kits' do.
const SKIN: &str = "uniform vec4 u_bones[192];
void skin_influence(float node, float weight, inout vec3 position, inout vec3 normal, inout vec3 tangent, inout vec3 binormal) {
    if (weight <= 0.0) {
        return;
    }
    int first = int(node + 0.5) * 3;
    vec3 p = a_position;
    vec3 n = a_normal;
    vec3 t = a_tangent;
    vec3 b = a_binormal;
    moved(u_bones[first], u_bones[first + 1], u_bones[first + 2], p, n, t, b);
    position += weight * p;
    normal += weight * n;
    tangent += weight * t;
    binormal += weight * b;
}
void skin(inout vec3 position, inout vec3 normal, inout vec3 tangent, inout vec3 binormal) {
    float total = a_node_weights.x + a_node_weights.y + a_node_weights.z + a_node_weights.w;
    if (total <= 0.0001 || !given(u_bones[0], u_bones[1], u_bones[2])) {
        return;
    }
    vec3 p = vec3(0.0);
    vec3 n = vec3(0.0);
    vec3 t = vec3(0.0);
    vec3 b = vec3(0.0);
    skin_influence(a_node_indices.x, a_node_weights.x, p, n, t, b);
    skin_influence(a_node_indices.y, a_node_weights.y, p, n, t, b);
    skin_influence(a_node_indices.z, a_node_weights.z, p, n, t, b);
    skin_influence(a_node_indices.w, a_node_weights.w, p, n, t, b);
    position = p / total;
    normal = n;
    tangent = t;
    binormal = b;
}";

/// Halo CE's two point lights, three rows each: the place and one over the
/// radius squared, the direction and `spot a`, the color and `spot b`.
/// `model.vsh` holds only the second light's cone to 1;
/// `transparent_generic_lit_m.vsh` holds both.
const CE_POINT_LIGHT: &str = "uniform vec4 u_ce_point[6];
vec3 ce_point_light(vec3 position, vec3 normal, bool both_held) {
    vec3 sum = vec3(0.0);
    for (int light = 0; light < 2; light++) {
        vec4 place = u_ce_point[light * 3];
        vec4 aim = u_ce_point[light * 3 + 1];
        vec4 color = u_ce_point[light * 3 + 2];
        vec3 to_light = place.xyz - position;
        float squared = dot(to_light, to_light);
        to_light /= sqrt(max(squared, 0.000001));
        float near = max(1.0 - squared * place.w, 0.0);
        float facing = clamp(dot(to_light, normal), 0.0, 1.0);
        float spot = max(dot(to_light, -aim.xyz) * aim.w + color.w, 0.0);
        if (both_held || light == 1) {
            spot = min(spot, 1.0);
        }
        sum += near * facing * spot * color.rgb;
    }
    return sum;
}";

/// Halo 2's vertex fog (`transparent_generic*.vertex_shader`, `oD1`): the
/// window's c12 (atmospheric), c13 (depth below the planar fog's plane), c14
/// (planar distance) and c15 (eye depth fraction, 0, atmospheric and planar
/// maximum density). All 0, it lets everything through.
const H2_VERTEX_FOG: &str = "uniform vec4 u_h2_fog[4];
float h2_vertex_fog(vec3 position) {
    vec4 p = vec4(position, 1.0);
    vec3 t = vec3(dot(p, u_h2_fog[1]), dot(p, u_h2_fog[2]), dot(p, u_h2_fog[0]));
    vec3 r = max(vec3(1.0) - t, vec3(0.0));
    r = min(r * r, vec3(1.0));
    float above = 1.0 - min(r.x + r.y, 1.0);
    float inside = 1.0 - r.y;
    float atmospheric = 1.0 - r.z;
    float planar = (u_h2_fog[3].x * (inside * inside - above * above) + above * above) * u_h2_fog[3].w;
    return (1.0 - atmospheric * atmospheric * u_h2_fog[3].z) * (1.0 - planar);
}";

const BUMPED: &str = "v_tc0.xy = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = v_tc0.xy * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc1 = vec4(tangent.x, binormal.x, normal.x, to_eye.x);
    v_tc2 = vec4(tangent.y, binormal.y, normal.y, to_eye.y);
    v_tc3 = vec4(tangent.z, binormal.z, normal.z, to_eye.z);
    v_color0 = u_tints[0];
    v_color1 = u_tints[1];";

const PRT: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc1.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    vec3 eye_unit = normalize(to_eye);
    float eye_facing = dot(normal, eye_unit);
    v_tc2.xyz = normal * eye_facing * u_reflection_scale.x - eye_unit;
    int cluster = int(a_prt_cluster + 0.5) * 4;
    vec3 transfer = u_prt[cluster].xyz + vec3(
        dot(a_prt_weights, u_prt[cluster + 1]),
        dot(a_prt_weights, u_prt[cluster + 2]),
        dot(a_prt_weights, u_prt[cluster + 3]));
    v_color0 = vec4(transfer * u_texture_rows[3].x, dot(transfer, transfer));
    v_tc3.xyz = tangent_space(u_prt_light.xyz, tangent, binormal, normal);
    vec3 halfway = normalize(u_prt_light.xyz + eye_unit);
    v_color1 = vec4(tangent_space(halfway, tangent, binormal, normal) * 0.5 + 0.5, eye_facing * eye_facing);";

const LIGHT_DIFFUSE: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    vec3 to_light = u_light_position.xyz - position;
    v_tc0.xy = base;
    v_tc1.xyz = tangent_space(to_light, tangent, binormal, normal);
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3.xyz = to_light * -u_light_falloff.x + 0.5;";

const LIGHT_GEL: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    vec3 to_light = u_light_position.xyz - position;
    v_tc0.xy = base;
    v_tc1.xyz = tangent_space(to_light, tangent, binormal, normal);
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3 = vec4(dot(to_light, u_gel_rows[0].xyz) + u_gel_rows[0].w,
        dot(to_light, u_gel_rows[1].xyz) + u_gel_rows[1].w,
        0.0, dot(to_light, u_gel_rows[2].xyz));
    v_tc3.z = v_tc3.w;
    v_color0 = vec4(vec3(clamp(dot(to_light, u_gel_rows[2].xyz) + u_gel_rows[2].w, 0.0, 1.0)), 1.0);
    v_color1 = vec4(vec3(clamp(dot(to_light, u_gel_rows[3].xyz) + u_gel_rows[3].w, 0.0, 1.0)), 1.0);";

/// `LightFrustum`'s rest, for the variants that write their own.
const LIGHT_FRUSTUM_NO_EYE: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    vec3 to_light = u_light_position.xyz - position;
    v_tc0.xy = base;
    v_tc1.xyz = tangent_space(to_light, tangent, binormal, normal);
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    float falloff = dot(to_light, u_gel_rows[2].xyz) + u_gel_rows[2].w;
    v_color0 = vec4(vec3(falloff), 1.0);";

/// `lightmap_dynamic_tex_change_color`: `Vn11` and `Vn12`, the lightmap's
/// direct and indirect colors, by how the surface faces `Cn8` and `Cn9`;
/// `Vn13` and `Vn14`, the specular and glancing tints, by how it faces the
/// eye, times `Vn15`, the lightmap's specular color. The first alpha is the
/// direct light times c7's `w` (767.8125, MCC Sapien `0xA6E660`), the second
/// how the eye lies along the light's reflection. Nothing is held to [0, 1]:
/// MCC draws the kit's shaders through Direct3D 11.
const LIGHTMAP_CHANGE_COLOR: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    v_tc0.xy = base;
    v_tc1.xy = base;
    float direct = dot(-u_light_direct.xyz, normal);
    float indirect = max(dot(-u_light_indirect.xyz, normal), 0.0);
    v_color0 = vec4(u_tints[1].rgb * max(direct, 0.0) + u_tints[2].rgb * indirect, direct * 767.8125);
    vec3 eye_unit = normalize(to_eye);
    float eye_facing = dot(eye_unit, normal);
    float lit = max(eye_facing, 0.0);
    vec3 specular = u_tints[3].rgb * lit + u_tints[4].rgb * (1.0 - lit);
    v_color1 = vec4(u_tints[5].rgb * specular, direct * eye_facing * u_reflection_scale.x - dot(-u_light_direct.xyz, eye_unit));";

/// The water pools' common part. The bump map is laid by the world's x and
/// y through `Cn2`. The sun's spot: the halfway vector of the eye and c22,
/// raised to c22's `w` as the kit's `lit` does it (a power past 127.9961
/// either way is -127.9961), times c25. c23 is the first color. A shader
/// flagged `water` drawn where the BSP has a water definition gets c21 to c25
/// from `0x8120C0` after its pass's own (MCC Sapien `0xAA7C20`, at `0xAA8234`),
/// so c22 then holds the definition's center and the reciprocals of its
/// extents (`water_row`), and the kit's shader takes them for the sun as the
/// game does.
const WATER_POOL: &str = "vec4 screen = water_screen(gl_Position);
    v_tc0.xy = position.xy * u_texture_rows[2].xy + u_texture_rows[2].zw;
    vec3 eye_unit = normalize(to_eye);
    vec4 sun = water_row(1);
    vec3 halfway = eye_unit + sun.xyz;
    float rise = halfway.z * inversesqrt(dot(halfway, halfway));
    float power = abs(sun.w) > 127.9961 ? -127.9961 : sun.w;
    float spot = sun.w > 0.0 && rise > 0.0 ? pow(rise, power) : 0.0;
    v_color0 = water_row(2);
    v_color1 = water_row(4) * spot;
    v_tc3.xy = eye_unit.xy * 0.5 + 0.5;";

/// c21 to c25 of a draw of a `water` shader: what `0x8120C0` writes from the
/// active BSP's first water definition after the pass's own constants (MCC
/// Sapien `0x812340`, called by the section draw at `0xAA8234`). A draw
/// without them leaves them 0 (c21's `w` is ½ in any), and the pass's own
/// `Cn3` to `Cn7` stand there.
const WATER_ROW: &str = "uniform vec4 u_water_rows[5];
vec4 water_row(int at) {
    return u_water_rows[0].w != 0.0 ? u_water_rows[at] : u_texture_rows[3 + at];
}";

/// The water shaders' place on the screen by c21, before its divide. The
/// game's screen runs down and a target's rows run up, so the clip's y is
/// turned first.
const WATER_SCREEN: &str = "vec4 water_screen(vec4 drawn) {
    vec4 clip = vec4(drawn.x, -drawn.y, drawn.zw);
    vec4 c21 = water_row(0);
    return (clip.w * c21.xzxx + clip) * c21.xyxx;
}";

const LIGHT_FRUSTUM: &str = "vec2 base = uv.xy * u_texture_rows[0].xy + u_texture_rows[0].zw;
    vec3 to_light = u_light_position.xyz - position;
    v_tc0.xy = base;
    v_tc1.xyz = tangent_space(to_light, tangent, binormal, normal);
    v_tc2.xy = base * u_texture_rows[2].xy + u_texture_rows[2].zw;
    v_tc3.xyz = tangent_space(to_eye, tangent, binormal, normal);
    v_color0 = vec4(vec3(dot(to_light, u_gel_rows[2].xyz) + u_gel_rows[2].w), 1.0);";

/// `lightmap_perpixel_*`: `oT3` the lightmap's coordinates, `oD1` the way the
/// light comes in and how much, `oD0` the view's back. The kit's code reads
/// the vertex's frame as it is stored, not normalized.
const PER_PIXEL_LIGHT: &str = "vec3 world_eye = tangent_space(view_back(), tangent, binormal, normal_in);
    v_color0 = vec4(world_eye * 0.5 + 0.5, 1.0);
    vec3 world_incident = tangent_space(a_incident_radiosity, tangent, binormal, normal_in);
    float world_length = length(world_incident);
    vec3 world_unit = world_length > 0.0 ? world_incident / world_length : vec3(0.0);
    v_color1 = vec4(world_unit * 0.5 + 0.5, length(a_incident_radiosity));
    v_tc3 = vec4(a_lightmap_texcoord, 1.0, 1.0);";

/// `lightmap_pervertex_*`: `oT3` the way the light comes in, `oD1` its color.
const PER_VERTEX_LIGHT: &str = "vec3 world_eye = tangent_space(view_back(), tangent, binormal, normal_in);
    v_color0 = vec4(world_eye * 0.5 + 0.5, 1.0);
    v_tc3 = vec4(tangent_space(a_incident_radiosity, tangent, binormal, normal_in), 1.0);
    v_color1 = vec4(a_lightmap_color, length(a_incident_radiosity));";

/// `model.vsh`, and `model_fogged.vsh`, which is the same with the planar fog in
/// the first color's alpha ([`CE_MODEL_FOG`]). Rows 4 to 7 are the ambient light, the first distant light's
/// color and the second's direction and color. The reflection fades once for
/// the whole object, by the depth of its middle (sapien `0x61EEF0`: `+180` to
/// `+188` of the draw's data), so a large vehicle does not lose it part by
/// part.
const CE_MODEL: &str = "v_tc0.xy = vec2(row(0, uv), row(1, uv));
    v_tc1.xy = v_tc0.xy * u_texture_rows[2].xy;
    v_tc2.xy = v_tc0.xy;
    vec3 surface = normal * u_texture_rows[3].y;
    v_tc3.xyz = surface * dot(to_eye, surface) * 2.0 - to_eye;
    float first = dot(surface, -u_light_direct.xyz);
    first = max(first, -first * u_texture_rows[3].x);
    float second = dot(surface, -u_texture_rows[6].xyz);
    v_color0 = vec4(clamp(u_texture_rows[4].rgb + ce_point_light(position, surface, false)
        + max(first, 0.0) * u_texture_rows[5].rgb
        + max(second, 0.0) * u_texture_rows[7].rgb, 0.0, 1.0), 0.0);
    float view = dot(normalize(to_eye), surface);
    v_color1 = clamp(u_tints[0] * view + u_tints[1], 0.0, 1.0);
    if (u_texture_rows[8].x != 0.0) {
        float along = dot(view_back(), baboon_draw_eye.xyz - object_center());
        v_color1.a *= clamp((along - u_texture_rows[8].x)
            / (u_texture_rows[8].y - u_texture_rows[8].x), 0.0, 1.0);
    }";

/// The light sum of `transparent_generic_lit_m.vsh`: the ambient light, both
/// point lights, and two distant ones, of which only the first shines through
/// the surface, by the shader's translucency. `u_ce_light` is c21 to c25:
/// each distant light's direction and color, then the ambient color.
const CE_LIGHT_ON_TRANSPARENT: &str = "float through = dot(normal, -u_ce_light[0].xyz);
    through = clamp(max(through, -through * u_texture_rows[8].x), 0.0, 1.0);
    float second = clamp(dot(normal, -u_ce_light[2].xyz), 0.0, 1.0);
    v_color0.rgb = u_ce_light[4].rgb + ce_point_light(position, normal, true)
        + through * u_ce_light[1].rgb + second * u_ce_light[3].rgb;";

/// The transparent stages' vertex fog (the fog block of the kit's
/// `transparent_generic*.vsh`): `F = (1 - Af)(1 - Pf)` from the window's c6 to
/// c8 gradients and c9 densities. `u_gel_rows[0..3]` holds the gradients and
/// `u_texture_rows[9]` c9; a draw that leaves its `w` 0 has no fog.
macro_rules! ce_fog_block {
    ($apply:literal) => {
        concat!(
            "if (u_texture_rows[9].w != 0.0) {
        vec4 fog_point = vec4(position, 1.0);
        float fog_x = dot(fog_point, u_gel_rows[1]);
        float fog_y = dot(fog_point, u_gel_rows[2]);
        float fog_z = dot(fog_point, u_gel_rows[0]);
        float fog_a = min(pow(max(1.0 - fog_x, 0.0), 2.0), 1.0);
        float fog_b = min(pow(max(1.0 - fog_y, 0.0), 2.0), 1.0);
        float fog_above = pow(1.0 - min(fog_a + fog_b, 1.0), 2.0);
        float fog_inside = pow(1.0 - fog_b, 2.0);
        float fog_planar = (fog_above + (fog_inside - fog_above) * u_texture_rows[9].y) * u_texture_rows[9].z;
        float fog_atmospheric = clamp(fog_z, 0.0, 1.0) * u_texture_rows[9].x;
        float fog_survival = (1.0 - fog_atmospheric) * (1.0 - fog_planar);
        ",
            $apply,
            "
    }"
        )
    };
}

/// The planar fog alone, `D0.w = Pf` (`model_fogged.vsh`): the pixel stage has
/// the atmospheric fog from the object's own constants.
const CE_MODEL_FOG: &str = ce_fog_block!("v_color0.a = fog_planar;");

/// Glass's two maps by scale and the light on it.
const CE_GLASS_LIGHT: &str = "v_tc0.xy = uv.xy * u_texture_rows[2].xy;
    v_tc1.xy = uv.xy * u_texture_rows[2].zw;
    float first = max(dot(normal, -u_light_direct.xyz), 0.0);
    float second = max(dot(normal, -u_texture_rows[6].xyz), 0.0);
    v_color0 = vec4(clamp(u_texture_rows[4].rgb + ce_point_light(position, normal, false)
        + first * u_texture_rows[5].rgb + second * u_texture_rows[7].rgb, 0.0, 1.0), 1.0);";

/// The glass stages' fog: `D0.a = F` (`transparent_glass_*.vsh`: the tint
/// `lerp(1, tint, D0.a * intensity)`, the reflection's mask `* D0.a`, the
/// diffuse light `* D0`).
const CE_GLASS_FOG: &str = ce_fog_block!("v_color0.a *= fog_survival;");

/// The fog of the two passes on the bump map's frame: glass's bumped
/// reflection (`transparent_glass_reflection_bumped.vsh`, `D0.w = F`) and
/// water's (`transparent_water_reflection.vsh`, `T4 = saturate(c6 . P)`).
const CE_BUMPED_FOG: &str = ce_fog_block!("v_color0.a *= fog_survival;\n        v_tc4 = vec4(clamp(fog_z, 0.0, 1.0));");

/// Water's opacity stage's fog (`transparent_water_opacity.vsh`): `T2 =
/// saturate(c6 . P)`, the atmospheric term alone, which the pixel stage mixes
/// in where the shader's `atmospheric fog` flag sets c2.x.
const CE_WATER_FOG: &str = "if (u_texture_rows[9].w != 0.0) {
        v_tc2 = vec4(clamp(dot(vec4(position, 1.0), u_gel_rows[0]), 0.0, 1.0));
    }";

/// The transparent stages' fog: the fade (`D0.a`, and `D1` by fade mode)
/// scaled by `F`.
macro_rules! ce_transparent {
    ($file:literal) => {
        concat!(include_str!($file), "    ", ce_fog_block!("v_color0.a *= fog_survival;\n        v_color1 *= fog_survival;"))
    };
}

/// `transparent_generic.vsh`, whatever the first map does.
const CE_TRANSPARENT: &str = ce_transparent!("shaders/ce_transparent.glsl");

/// The first map's cube coordinate, from `cube` and the map's transform, and
/// everything else as [`CE_TRANSPARENT`] has it.
const CE_TRANSPARENT_CUBE: &str = ce_transparent!("shaders/ce_transparent_cube.glsl");
