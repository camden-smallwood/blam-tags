//! A pass of Halo CE or Halo 2 as data: its shader, states, textures and
//! constants, and which of them the clock, the object, its light and the view
//! change. `halo1_passes` and `halo2_passes` list a shader's; a
//! [`Dx9Material`](super::dx9_material::Dx9Material) draws them.

use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::PassRequest;
use blam_sim::render::parameter_animation::{Dx9AnimatedRow, Dx9AnimatedTint, Dx9Animation, PassVisibility};
use blam_sim::render::pass_animation_halo1::{CeGlow, CeModelAnimation, CeScroll};
use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render_methods::render_method_definitions_halo2::Dx9Pass;
use blam_sim::render_methods::render_method_definitions_halo2::externs::H2Extern;
use blam_sim::render_methods::render_method_forms::BitmapUse;

use crate::rasterizer::Filter;
use crate::render::render_stages::CopyWhen;
use crate::render_methods::render_method_submit::EntryName;

pub use blam_sim::render_methods::render_state_dx9::{Dx9Address, Dx9Compare, Dx9Cull, Dx9Depth, Dx9DepthBias};

/// One texture unit of a pass: its slot, its shape, what it is bound to and
/// how it is read.
#[derive(Debug, Clone)]
pub struct Dx9DrawTexture {
    pub slot: u32,
    pub kind: TextureKind,
    pub source: Dx9TextureSource,
    pub filter: Filter,
    /// The address modes U, V, W the pass sets on the stage, for flat images
    /// and volumes alike; a cube's faces are joined, so it reads none. `None`:
    /// what [`Dx9Rules::address`](super::dx9_material::Dx9Rules) says of a
    /// stage without.
    pub address: Option<[Dx9Address; 3]>,
    /// 8 where the pass asks for it, else 1.
    pub anisotropy: u16,
    /// Border-addressed axes and the ARGB border color authored by Halo 2.
    pub halo2_border: Option<([bool; 3], u32)>,
}

/// What a pass's texture unit is bound to: a bitmap, or what the engine puts
/// there.
#[derive(Debug, Clone)]
pub enum Dx9TextureSource {
    /// One image of a bitmap, by the number the shader stores; past the
    /// bitmap's last it starts over.
    Bitmap { bitmap: BitmapUse, image: u32 },
    /// The bitmap's images in turn, by a `bitmap index` animation.
    Frames { bitmap: BitmapUse, index: Dx9Animation },
    /// The cube that normalizes a vector by sampling it.
    Normalization,
    /// Halo 2's texaccum target.
    Texaccum,
    /// A copy of the frame so far.
    FrameCopy,
    /// Halo 2's once-per-frame refraction picture, apart from distortion
    /// and active camouflage.
    WaterRefraction,
    /// Halo 2: how a light fades from its middle to its radius. White without
    /// a light, which is its middle.
    Falloff,
    /// Halo 2: the drawn light's own `gel map`. White without one.
    Gel,
}

impl Dx9DrawTexture {
    /// The first image of `bitmap`, trilinear, by the address modes of a stage
    /// without any of its own.
    pub fn bitmap(slot: u32, kind: TextureKind, bitmap: BitmapUse) -> Self {
        Self::of(slot, kind, Dx9TextureSource::Bitmap { bitmap, image: 0 })
    }

    /// `source`, trilinear.
    pub fn of(slot: u32, kind: TextureKind, source: Dx9TextureSource) -> Self {
        Self { slot, kind, source, filter: Filter::Trilinear, address: None, anisotropy: 1, halo2_border: None }
    }
}

/// The two colors Halo CE's water reflection is tinted between, by how
/// squarely the camera looks at the water's plane
/// (`rasterizer_water_draw`, 0x623200).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeWaterTint {
    pub perpendicular: [f32; 3],
    pub parallel: [f32; 3],
}

impl CeWaterTint {
    /// Pixel register 0 for water on the plane `normal`, seen along `forward`:
    /// `perpendicular x v + parallel x (1 - v)` with `v = saturate(-normal .
    /// forward)`, alpha 0. Water without a plane (a zero normal: a structure
    /// material whose `coplanar` flag is off) keeps white.
    pub fn constant(&self, normal: [f32; 3], forward: [f32; 3]) -> [f32; 4] {
        if normal == [0.0; 3] {
            return [1.0, 1.0, 1.0, 0.0];
        }
        let squarely: f32 = normal.iter().zip(forward).map(|(n, f)| -n * f).sum();
        let v = squarely.clamp(0.0, 1.0);
        let [red, green, blue] = std::array::from_fn(|at| self.perpendicular[at] * v + self.parallel[at] * (1.0 - v));
        [red, green, blue, 0.0]
    }
}

/// The three glows of a Halo CE structure's self-illumination, by the names its
/// pixel shader has for them: `c_plasma_animation`, `c_primary_color`,
/// `c_secondary_color`.
#[derive(Debug, Clone)]
pub struct CeGlows {
    pub plasma: CeGlow,
    pub primary: CeGlow,
    pub secondary: CeGlow,
}

/// One component of what a pass's stages read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9Target {
    /// A pixel constant register.
    Constant { register: u32, component: usize },
    /// One of the rows of the maps' transforms.
    Row { row: usize, component: usize },
    /// One of the [`Dx9Tints`] registers, from 0 for `Vn10`.
    Tint { register: usize, component: usize },
    /// A component of the direct or indirect vertex light vector.
    LightVector { direct: bool, component: usize },
}

/// How many [`Dx9Tints`] registers there are.
pub const DX9_TINT_REGISTERS: usize = 6;

/// Halo 2's vertex registers `Vn10` to `Vn15` (c202 to c207: a pass's `Vn n`
/// is c(192 + n), MCC Sapien `0xA7ECAB`), what a pass's `Vn` constants and
/// their animations give them, from 0 for `Vn10`. The first two are the tint
/// facing the eye and at a glancing angle, which Halo CE's model has too; the
/// lightmap pass of a change-color shader reads all six (the lightmap's
/// direct, indirect and specular colors, and the specular tints).
#[derive(Debug, Clone)]
pub struct Dx9Tints {
    pub values: [[f32; 4]; DX9_TINT_REGISTERS],
    /// The animations of each register's components.
    pub animated: [Vec<Dx9AnimatedTint>; DX9_TINT_REGISTERS],
}

impl Default for Dx9Tints {
    /// White, as a register no constant fills reads to our stages.
    fn default() -> Self {
        Self { values: [[1.0; 4]; DX9_TINT_REGISTERS], animated: Default::default() }
    }
}

/// A pass with everything the shader's tag gives it.
#[derive(Debug, Clone)]
pub struct Dx9DrawPass {
    /// The entry of the material that draws it. Several passes of one entry
    /// are drawn one after another, in the order of the list.
    pub entry: EntryName,
    pub layer: Dx9Layer,
    /// The two stages it is drawn with.
    pub request: PassRequest,
    pub blend: Option<Dx9Blend>,
    pub depth: Dx9Depth,
    /// What Halo CE's `rasterizer_dx9_set_decal_zbias` sets, and Halo 2's
    /// shader and pass together.
    pub depth_bias: Dx9DepthBias,
    pub cull: Dx9Cull,
    pub channels: [bool; 4],
    /// Gone on a fully camouflaged object.
    pub hidden_by_camo: bool,
    /// Drawn only while this shows: one digit of a Halo CE numeric display.
    pub numeric: Option<Arc<dyn PassVisibility>>,
    /// Drawn only while the part is this many pixels in size on a screen of 480
    /// lines (Halo 2's levels of detail).
    pub pixels: Range<f32>,
    /// Drawn only while the middle of the object is this far from the eye
    /// (Halo CE's `two-sided` leaves).
    pub distance: Range<f32>,
    /// `Some(true)`: only on a surface with a lightmap page; `Some(false)`:
    /// only on one without; `None`: on any.
    pub lightmap: Option<bool>,
    pub textures: Vec<Dx9DrawTexture>,
    /// Pixel constant registers, by number.
    pub constants: Vec<(u32, [f32; 4])>,
    /// Pixel constants by the name the kit's source declares them with, where
    /// the number is known once the shader is translated.
    pub named: Vec<(&'static str, [f32; 4])>,
    /// The rows of the maps' transforms. A Halo CE vertex stage that is the
    /// kit's own text has row `n` as its register `c(10 + n)`; a Halo 2 one,
    /// as the pass's `Cn n`, `c(18 + n)` (MCC Sapien `0xA7ED5A`).
    pub texture_rows: [[f32; 4]; DX9_TEXTURE_ROWS],
    pub tints: Dx9Tints,
    /// Halo CE's `scale first map with distance` (0x7B1800, 0x7B22D0): the
    /// scales in rows 0 and 1 times the depth of the object along the view.
    pub first_map_by_distance: bool,
    /// Halo CE: how many registers from c13 on the group's draw fills with its
    /// maps' transforms (rows 0 and on), over whatever they held: eight for a
    /// generic with a map (MCC Sapien `0x7B1800`) and for both chicagos
    /// (`0x7B22D0`, `0x7B2F90`), six for a plasma (`0x7B3BB0`).
    pub map_registers: u8,
    /// Constant components the object's change colors fill: register,
    /// component, color.
    pub change_colors: Vec<(u32, usize, usize)>,
    /// Constant components that hold how far the object is camouflaged:
    /// register, component. Plenty of passes read it with no camouflage on.
    pub camo_amounts: Vec<(u32, usize)>,
    /// Halo 2: the components a `source extern` fills, each with the same
    /// component of the extern's value.
    pub externs: Vec<(Dx9Target, H2Extern)>,
    /// Halo 2's water: the pixel registers of `bumpenv1` to `bumpenv3`, which
    /// the kit's shaders declare and no `#const` fills, with their number from
    /// 0. Turned with the camera (`rasterizer_water_draw`).
    pub carried_bumps: Vec<(u32, u8)>,
    /// Halo 2: the pass is one of a `water` shader's, so each section draw
    /// writes pixel c0 to c2 from the active BSP's first water definition
    /// over the pass's own values (MCC Sapien `0xAA8208` → `0x812340`, after
    /// the pass's constants at `0xAA8190`).
    pub water_section: bool,
    /// How often the pass needs a copy of the frame.
    pub copies_frame: Option<CopyWhen>,
    /// The vectors a lightmap pass lights by where the draw has no light
    /// record. Most passes keep them in the tag, each as its pixel shader
    /// expects: some negate them.
    pub light_direct: [f32; 3],
    pub light_indirect: [f32; 3],
    /// Components of `constants` the shader animates: register, component.
    pub animated_constants: Vec<(u32, usize, Vec<Dx9Animation>)>,
    pub animated_rows: Vec<Dx9AnimatedRow>,
    /// One component of a row that a stage reads as a value, and the value
    /// animations that replace it (0x6DE0F0): row, component.
    pub animated_row_values: Vec<(usize, usize, Vec<Dx9Animation>)>,
    /// Halo CE reworks its rows and constants by its own functions.
    pub own_animation: Option<Arc<CeModelAnimation>>,
    /// A Halo CE structure's base map moving along U and V: the `w` of rows 1
    /// and 2.
    pub base_scroll: Option<[CeScroll; 2]>,
    pub glows: Option<CeGlows>,
    /// The tint of Halo CE's water reflection, in pixel register 0.
    pub water_tint: Option<CeWaterTint>,
    /// Water with `atmospheric fog`: the pixel register that is (1, 0, 0, 0)
    /// while the view has the fog (0x8615B0).
    pub water_fog: Option<u32>,
    /// Pixel register carrying the planar tint for an alpha-blended Halo CE sky group.
    pub ce_sky_fog: Option<u32>,
    /// Halo CE's fog pass over the structure: pixel registers 0 to 3 are the
    /// view's fog.
    pub planar_fog: bool,
    /// A Halo 2 pass as its template has it. Which registers and stages its
    /// parameters fill is known once its shader is translated, so `constants`,
    /// `textures` and what changes of them are filled then.
    pub template: Option<Arc<Dx9Pass>>,
}

impl Dx9DrawPass {
    /// A pass with nothing bound and no blending, drawn on any part of any
    /// size, its values and textures to fill.
    pub fn new(entry: EntryName, layer: Dx9Layer, request: PassRequest, depth: Dx9Depth) -> Self {
        Self {
            entry,
            layer,
            request,
            blend: None,
            depth,
            depth_bias: Dx9DepthBias::default(),
            cull: Dx9Cull::Frame,
            channels: [true; 4],
            hidden_by_camo: false,
            numeric: None,
            pixels: ALWAYS,
            distance: ALWAYS,
            lightmap: None,
            textures: Vec::new(),
            constants: Vec::new(),
            named: Vec::new(),
            texture_rows: [[0.0; 4]; DX9_TEXTURE_ROWS],
            tints: Dx9Tints::default(),
            first_map_by_distance: false,
            map_registers: 0,
            change_colors: Vec::new(),
            camo_amounts: Vec::new(),
            externs: Vec::new(),
            carried_bumps: Vec::new(),
            water_section: false,
            copies_frame: None,
            light_direct: [0.0; 3],
            light_indirect: [0.0; 3],
            animated_constants: Vec::new(),
            animated_rows: Vec::new(),
            animated_row_values: Vec::new(),
            own_animation: None,
            base_scroll: None,
            glows: None,
            water_tint: None,
            water_fog: None,
            ce_sky_fog: None,
            planar_fog: false,
            template: None,
        }
    }
}

/// Any size, any distance.
pub(crate) const ALWAYS: Range<f32> = 0.0..f32::INFINITY;

/// Rows of an identity 2D transform: `x` in even registers, `y` in odd ones.
pub fn identity_rows() -> [[f32; 4]; DX9_TEXTURE_ROWS] {
    std::array::from_fn(|row| if row % 2 == 0 { [1.0, 0.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0, 0.0] })
}

#[cfg(test)]
mod tests;
