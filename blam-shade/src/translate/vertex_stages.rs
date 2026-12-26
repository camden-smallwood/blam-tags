//! The vertex stages of Halo CE's and Halo 2's passes: the kits' own files,
//! translated.
//!
//! A pass names its vertex stage ([`Halo1Vertex`], [`Halo2Vertex`]) and
//! [`Halo1Vertex::text`] gives the GLSL that [`link_dx9`](crate::link_dx9)
//! joins to the pass's pixel stage. There are two kinds:
//!
//! - a surface's stage reads what the renderer has under names
//!   (`vertex_registers.rs`): the placement, the nodes, the maps' rows, the
//!   light and the fog;
//! - any other keeps the bank of registers it was written with, which its pass
//!   fills by number.

use std::sync::Arc;

use super::decorator_vertex_shaders_halo2::{as_dx9_stage, as_halo1_stage, kit_vertex_stage};
use super::vertex_registers::{Form, Halo1Surface, Halo2Surface};
use crate::hlsl::pre::Lines;
use crate::link_dx9::{Dx9LinkRules, VERTEX_BANK, pack_vertex_bank, trim_static_vertex_bank};
use crate::shader_library::{ShaderFault, ShaderFaultKind, ShaderFile, ShaderSources, SourceError};

/// Halo CE's vertex stage of a pass, by the part it plays, or by the kit's
/// file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Halo1Vertex {
    /// `model_fogged.vsh`: two distant lights, two point lights and the ambient light
    /// in the first color, the reflection's tint and its fade in the second.
    Model,
    /// `transparent_glass_reflection_bumped_m.vsh`: the bump map's frame and
    /// the vector to the eye in `tc1..3`.
    ModelReflection,
    /// `environment_lightmap.vsh`, as the kit has it.
    Environment,
    /// `transparent_generic_m.vsh`: four maps through their transforms, the two
    /// fades in the colors.
    Transparent,
    /// `transparent_generic_reflection_m.vsh`: the first map a cube read by the
    /// reflection.
    TransparentCube,
    /// `transparent_generic_lit_m.vsh`: [`Self::Transparent`] with the light on
    /// the object in the first color.
    TransparentLit,
    /// `transparent_glass_diffuse_light.vsh` for a surface with a lightmap
    /// page: two maps by scale, lit, and the page's texcoord in `tc2`. A
    /// surface without one takes the file by its name, and has zero there.
    GlassDiffuseLight,
    /// `effect.vsh`, as the kit has it.
    Sprite,
    /// `screen.vsh`, as the kit has it.
    Screen,
    /// A file of `shaders\vsh` by its name, or any by its path under the kit.
    /// A surface's comes in the form of its vertices: `_m` for skinned.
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
    /// classification's code (`geometry classifications dx11[1]/code`). A
    /// surface's shader gives the code that MCC runs for those vertices.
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

/// The code of each `geometry classifications dx11` element, in the order of
/// the `vertex_shader` group: what MCC runs. A tag also has `dx9` elements,
/// and they are not the same shaders: `water`, `water_pool`, `prt`,
/// `particle_distortion` and others read the screen another way. A source file is asked for by a field that lives
/// as long as the program, so each is spelled out.
pub static CLASSIFICATIONS: [(&str, &str); 12] = [
    ("world", "geometry classifications dx11[0]/code"),
    ("rigid", "geometry classifications dx11[1]/code"),
    ("rigid boned", "geometry classifications dx11[2]/code"),
    ("skinned 1 bone", "geometry classifications dx11[3]/code"),
    ("skinned 2 bone", "geometry classifications dx11[4]/code"),
    ("skinned 3 bone", "geometry classifications dx11[5]/code"),
    ("skinned 4 bone", "geometry classifications dx11[6]/code"),
    ("screen", "geometry classifications dx11[7]/code"),
    ("parallel", "geometry classifications dx11[8]/code"),
    ("perpendicular", "geometry classifications dx11[9]/code"),
    ("vertical", "geometry classifications dx11[10]/code"),
    ("horizontal", "geometry classifications dx11[11]/code"),
];

/// The registers that the game fills for the stages of its passes over the
/// picture (`rasterizer_dx9_vsh_constants.h`): four maps' transforms, or the
/// projection and then the tint factor, the texture's scale, or the scales,
/// masks and offsets of three maps. The bank of such a stage has these rows
/// alone, in this order.
const PACKED_BANKS: [(&str, &[u32]); 4] = [
    ("convolution", &[13, 14, 15, 16, 17, 18, 19, 20]),
    ("lens_flare", &[13, 14, 15, 16, 18]),
    ("screen", &[13, 14, 15, 16, 17]),
    ("screen2", &[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]),
];

/// Where a pass's vertex stage comes from.
enum Origin<Surface, File> {
    /// A surface's, with the renderer's own names for its registers.
    Surface(Surface),
    /// A file with a bank of registers.
    Bank(File),
}

/// The first four registers of a bank are the view's matrix, which the pass
/// writes. A surface's stage takes it from the View row.
const BANK_RULES: Dx9LinkRules = Dx9LinkRules { kit_clip: true, vertex_bank: Some(VERTEX_BANK), pin_far: false };
const SURFACE_RULES: Dx9LinkRules = Dx9LinkRules { kit_clip: false, vertex_bank: None, pin_far: false };

impl Halo1Vertex {
    /// The stage's GLSL. Its registers are loose `uniform`s and its `main`
    /// leaves y up: only [`link_dx9`](crate::link_dx9::link_dx9) takes it.
    pub fn text(&self, sources: &dyn ShaderSources) -> Result<String, ShaderFault> {
        match self.origin() {
            Origin::Surface(surface) => {
                let path = format!("{HALO1_FOLDER}{}.vsh", surface.file);
                let text = kit_text_halo1(&path, sources)?;
                surface.stage(&text).map_err(|why| fault(&ShaderFile::Kit(path), why))
            }
            Origin::Bank(path) => {
                let text = kit_text_halo1(&path, sources)?;
                if let Some((_, registers)) = PACKED_BANKS.iter().find(|(name, _)| *name == leaf(&path)) {
                    let packed = pack_vertex_bank(&text, registers).map_err(|why| fault(&ShaderFile::Kit(path), why))?;
                    return Ok(as_halo1_stage(&packed));
                }
                let trimmed = match path.strip_prefix(HALO1_FOLDER) {
                    // These read the bank by numbers alone. Other shaders can
                    // have runtime indices or external bank writers.
                    Some("environment_lightmap.vsh" | "environment_texture.vsh" | "environment_fog.vsh") => trim_static_vertex_bank(&text),
                    _ => None,
                };
                Ok(as_halo1_stage(trimmed.as_deref().unwrap_or(&text)))
            }
        }
    }

    /// How [`Self::text`] is linked.
    pub fn link_rules(&self) -> Dx9LinkRules {
        match self.origin() {
            Origin::Surface(_) => SURFACE_RULES,
            Origin::Bank(_) => BANK_RULES,
        }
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
                if Halo1Surface::of(stem, skinned).is_none() {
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

    /// A file by its path under the kit.
    fn origin(&self) -> Origin<Halo1Surface, String> {
        let file: &str = match self {
            Self::Model => "model_m.vsh",
            Self::ModelReflection => "transparent_glass_reflection_bumped_m.vsh",
            Self::Transparent => "transparent_generic_m.vsh",
            Self::TransparentCube => "transparent_generic_reflection_m.vsh",
            Self::TransparentLit => "transparent_generic_lit_m.vsh",
            Self::GlassDiffuseLight => "transparent_glass_diffuse_light.vsh",
            Self::Environment => "environment_lightmap.vsh",
            Self::Sprite => "effect.vsh",
            Self::Screen => "screen.vsh",
            Self::Kit(file) => file,
        };
        let leaf = leaf(file);
        let (stem, skinned) = leaf.strip_suffix("_m").map_or((leaf.as_str(), false), |stem| (stem, true));
        match Halo1Surface::of(stem, skinned) {
            Some(surface) if *self == Self::GlassDiffuseLight => Origin::Surface(surface.on_page()),
            Some(surface) => Origin::Surface(surface),
            None if file.contains(['\\', '/']) => Origin::Bank(file.to_owned()),
            None => Origin::Bank(format!("{HALO1_FOLDER}{file}")),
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
        // The tags' code includes nothing.
        let translated = |file: &ShaderFile| {
            let source = read(file, sources)?;
            kit_vertex_stage(&source, &mut |_: &str, _: &str| None).map_err(|why| fault(file, why))
        };
        match self.origin()? {
            Origin::Surface(surface) => {
                let file = surface.file();
                surface.stage(&translated(&file)?).map_err(|why| fault(&file, why))
            }
            Origin::Bank(file) => Ok(as_dx9_stage(&translated(&file)?)),
        }
    }

    /// How [`Self::text`] is linked. A `*_sky` shader is pinned to the far
    /// plane.
    pub fn link_rules(&self) -> Dx9LinkRules {
        let pinned = matches!(self, Self::AtFarPlane(_));
        match self.origin() {
            Ok(Origin::Surface(surface)) => Dx9LinkRules { pin_far: pinned || surface.far, ..SURFACE_RULES },
            Ok(Origin::Bank(_)) => Dx9LinkRules { pin_far: pinned, ..BANK_RULES },
            // A stage that has no text is never linked.
            Err(_) => Dx9LinkRules { kit_clip: true, vertex_bank: None, pin_far: pinned },
        }
    }

    /// Whether the rows of `u_texture_rows` hold a map's scale and offset
    /// instead of a transform's two rows.
    pub fn uses_scale_rows(&self) -> bool {
        self.surface().is_some_and(|surface| surface.uses_scale_rows())
    }

    /// Whether they also carry lone values, which a pass gives by component.
    pub fn takes_row_values(&self) -> bool {
        self.surface().is_some_and(|surface| surface.takes_row_values())
    }

    /// The file [`Self::text`] is read from.
    pub fn source_file(&self) -> Option<ShaderFile> {
        self.origin().ok().map(|origin| match origin {
            Origin::Surface(surface) => surface.file(),
            Origin::Bank(file) => file,
        })
    }

    fn surface(&self) -> Option<Halo2Surface> {
        match self.origin() {
            Ok(Origin::Surface(surface)) => Some(surface),
            Ok(Origin::Bank(_)) | Err(_) => None,
        }
    }

    fn origin(&self) -> Result<Origin<Halo2Surface, ShaderFile>, ShaderFault> {
        let tag = |name: &str, field: &'static str| ShaderFile::Tag { group: *b"vrtx", name: name.to_owned(), field };
        let surface = |name: &str, form: Form, field: &'static str| {
            let path = format!("{HALO2_FOLDER}{name}");
            Halo2Surface::of(&path, form).map_or_else(|| Origin::Bank(tag(&path, field)), Origin::Surface)
        };
        Ok(match self {
            Self::World => surface("transparent_generic_default", Form::World, CLASSIFICATIONS[0].1),
            Self::Rigid => surface("transparent_generic_default", Form::Rigid, CLASSIFICATIONS[1].1),
            Self::Skinned => surface("transparent_generic_default", Form::Skinned, CLASSIFICATIONS[6].1),
            Self::Prt => surface("prt", Form::Skinned, CLASSIFICATIONS[0].1),
            Self::Screen => Origin::Bank(tag(&format!("{HALO2_FOLDER}screen"), CLASSIFICATIONS[0].1)),
            Self::AtFarPlane(vertex) => return vertex.origin(),
            Self::Decorator(path) => {
                let (name, wanted) = path.strip_suffix(']').and_then(|open| open.split_once('[')).unwrap_or((path.as_str(), "world"));
                let by_number = wanted.trim().parse::<usize>().ok().and_then(|index| CLASSIFICATIONS.get(index));
                let by_name = || CLASSIFICATIONS.iter().find(|(known, _)| known.eq_ignore_ascii_case(wanted.trim()));
                let Some((_, field)) = by_number.or_else(by_name) else {
                    return Err(ShaderFault { what: path.clone(), why: ShaderFaultKind::NoSuchEntry });
                };
                Origin::Bank(tag(name, field))
            }
            Self::Translated(file) => match file {
                ShaderFile::Tag { name, field, .. } => {
                    // Without a classification, the form that takes every
                    // vertex.
                    let form = match CLASSIFICATIONS.iter().position(|(_, code)| code == field) {
                        Some(0) => Form::World,
                        Some(1) => Form::Rigid,
                        _ => Form::Skinned,
                    };
                    Halo2Surface::of(name, form).map_or_else(|| Origin::Bank(file.clone()), Origin::Surface)
                }
                ShaderFile::Kit(_) | ShaderFile::Include(_) | ShaderFile::Embedded { .. } => Origin::Bank(file.clone()),
            },
        })
    }
}

/// The file name at the end of `path`, without its extension, in lower case.
pub(super) fn leaf(path: &str) -> String {
    let leaf = path.rsplit(['\\', '/']).next().unwrap_or(path);
    leaf.split('.').next().unwrap_or(leaf).to_ascii_lowercase()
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
        (Ok(text), _) => Ok(text),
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
