//! Decorator sets: the grass, flowers and rocks a level scatters by the
//! thousand (Ares `decorators/decorator_tag_definitions`).
//!
//! Halo 3 to Halo 2 Anniversary share one design. A set names a render model
//! whose one mesh holds a subpart per plant, a texture that is its only
//! material, and the explicit shader its `render shader` chooses. The game
//! draws a plant as one strip, instanced per placement.
//!
//! [`DecoratorSetDefinition`] is the set as its load step leaves it, with what
//! that step takes from the render models. A level's bake and its draw read it,
//! and so does a set opened alone, which is laid out the way the game's brush
//! lays one ([`super::decorator_placement_reach`]).
//!
//! Every flag and enum is read by its option name from the tag's own layout.
//! Layouts add and drop options: the newer Halo 3 maps' sets have a third
//! render flag, and Reach renamed every `render shader` option.

mod read;
mod shader;

pub use shader::DecoratorShader;

use blam_tags_definitions::runtime::TagReference;

use super::decorator_bake::InstancePlacement;

/// A `decorator_set` of Halo 3, ODST, Reach, Halo 4 or Halo 2 Anniversary,
/// finished as the game finishes it at load (`decorator_set_postprocess`:
/// Halo 3 0x1407F07B0, ODST 0x14087AB80, Reach 0x140B196B0, Halo 4 0x140BE9CA0,
/// Halo 2 Anniversary 0x140BE8E50). It has a type and a render model that
/// loads, or it is not made.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoratorSetDefinition {
    /// `render model`, from Reach on `Base`.
    pub render_model: Option<TagReference>,
    /// `Lod2` to `Lod4`, as the tag names them; none before Reach.
    pub lod_models: [Option<TagReference>; 3],
    pub texture: Option<TagReference>,
    /// Finished levels, at most four, nearest first; a slot without a model
    /// is left out. One in Halo 3 and ODST, whose range is the set's two
    /// fades, and one without a range in Halo 2 Anniversary, whose draw knows
    /// no levels.
    pub levels: Vec<DecoratorLevel>,
    /// Where the last of the four levels ends, 0 for never: Halo 4 culls a
    /// block by it (0x140BED7A0) though the set may have fewer levels, and then
    /// it is the number stored in the tag. Reach and Halo 4 alone have it.
    pub block_cull_end: f32,
    /// The mesh of each type, for one level after another: level times number
    /// of types plus type. It is a subpart of the level's render model, and
    /// for the nearest level an [`Self::instance_placements`] too. -1: the
    /// model has no such mesh, and a placement of the type is left out.
    pub type_meshes: Vec<i16>,
    pub shader: DecoratorShader,
    /// `render two sided`: drawn with no culling.
    pub two_sided: bool,
    /// `dont sample light through geometry`.
    pub no_light_through_geometry: bool,
    /// Halo 4's `do not desaturate`: keep the sampled light's color.
    pub do_not_desaturate: bool,
    /// `light sampling pattern` is `hanging`: light is looked for from below.
    pub hanging: bool,
    /// `more strictly respect block size`: 31 blocks along a side instead of
    /// 10.
    pub cells_31: bool,
    /// As stored; the bake holds it to its game's range.
    pub cull_block_size: f32,
    /// The shader's `translucency`: `translucency A`, `B` and `C`, which the
    /// load step works out, and `translucency` itself.
    pub translucency: [f32; 4],
    /// `wavelength X`, `wavelength Y`, `wave speed` and `wave frequency`: the
    /// wavy shader's `wave_flow`.
    pub wave: [f32; 4],
    /// `shaded dark` and `shaded bright`: the shaded shader's `contrast`.
    pub shaded: [f32; 2],
    pub early_cull: f32,
    /// How far the nearest model reaches from its origin: the length of the
    /// largest magnitude on each axis of [`Self::bounds`].
    pub radius: f32,
    /// The nearest model's box, least corner first.
    pub bounds: [[f32; 3]; 2],
    /// Where each mesh of the nearest model sits in it.
    pub instance_placements: Vec<InstancePlacement>,
    /// How plants of the nearest level thin out with distance. `None`: whole
    /// plants only.
    pub decimation: Option<Decimation>,
    /// Lights beside the baked one shine through the leaves by
    /// [`Self::translucency`]: ODST on.
    pub lobe_light: bool,
    /// The names of [`Self::instance_placements`].
    pub names: Vec<String>,
    pub types: Vec<DecoratorType>,
}

/// How a set thins its plants, as stored: the shares of a plant drawn at a
/// distance follow from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decimation {
    /// `distance · scale + offset` is 1 at `decimation start` and 0 at
    /// `decimation end`.
    Reach { scale: f32, offset: f32 },
    /// `decimation speed`, `decimation start distance`, and as `floor` a
    /// hundredth of `decimate to`.
    Halo4 { speed: f32, start_distance: f32, floor: f32 },
}

/// One level of detail of a set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoratorLevel {
    /// The field that names its render model: 0 for
    /// [`DecoratorSetDefinition::render_model`], 1 to 3 for
    /// [`DecoratorSetDefinition::lod_models`].
    pub model: Option<u8>,
    pub lod: DecoratorLod,
}

/// Over what distances a level gives way to the next: `distance · scale +
/// offset` is 1 at `start` and 0 at `end`, and the level draws while it is
/// above 0.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorLod {
    pub start: f32,
    pub end: f32,
    pub scale: f32,
    pub offset: f32,
}

/// One `decorator types` element: which mesh it draws, and the ranges the
/// brush picks each placement's look from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecoratorType {
    /// The render model instance placement its `mesh` names.
    pub mesh_name: String,
    pub random_rotation: bool,
    /// Reach's and Halo 4's `align random` without `align to normal`, which
    /// the game takes first: its up turned to a random direction.
    pub align_random: bool,
    pub scale: [f32; 2],
    /// In degrees.
    pub tilt: [f32; 2],
    pub wind: [f32; 2],
    /// `color 0`, `color 1` and `color 2`, which a placement mixes.
    pub colors: [[f32; 3]; 3],
    pub ground_tint: [f32; 2],
    pub hover: [f32; 2],
    pub minimum_distance: f32,
    /// Reach's and Halo 4's `placement weight`; Halo 3's types have none, and
    /// are picked evenly.
    pub placement_weight: Option<f32>,
}

impl DecoratorSetDefinition {
    /// The render model `level` draws.
    pub fn level_model(&self, level: &DecoratorLevel) -> Option<&TagReference> {
        match usize::from(level.model?).checked_sub(1) {
            None => self.render_model.as_ref(),
            Some(further) => self.lod_models.get(further)?.as_ref(),
        }
    }

    /// The subpart type `kind` draws at level `level`, counted in
    /// [`Self::levels`].
    pub fn mesh(&self, level: usize, kind: usize) -> Option<usize> {
        let types = self.types.len();
        let at = level.checked_mul(types)?.checked_add(kind)?;
        if kind < types { usize::try_from(*self.type_meshes.get(at)?).ok() } else { None }
    }

    /// Whether type `kind` has a mesh to draw.
    pub fn draws(&self, kind: usize) -> bool {
        self.mesh(0, kind).is_some()
    }
}

impl DecoratorLod {
    /// A level that never gives way: Halo 4's choice takes an end of 0 for
    /// none.
    pub(super) const WHOLE: Self = Self { start: 0.0, end: 0.0, scale: 0.0, offset: 1.0 };

    /// The range from `start` to `end`, with the scale and offset the load
    /// step writes beside it.
    pub(super) fn over(start: f32, end: f32) -> Self {
        let scale = -1.0 / (end - start).max(0.0001);
        Self { start, end, scale, offset: 1.0 - start * scale }
    }
}

#[cfg(test)]
impl DecoratorSetDefinition {
    /// A set of `types` with one level and no render model.
    pub(crate) fn of_types(types: Vec<DecoratorType>) -> Self {
        Self {
            render_model: None,
            lod_models: [const { None }; 3],
            texture: None,
            levels: vec![DecoratorLevel { model: Some(0), lod: DecoratorLod::default() }],
            block_cull_end: 0.0,
            type_meshes: vec![-1; types.len()],
            shader: DecoratorShader::WindDynamicLights,
            two_sided: false,
            no_light_through_geometry: false,
            do_not_desaturate: false,
            hanging: false,
            cells_31: false,
            cull_block_size: 0.0,
            translucency: [0.0; 4],
            wave: [0.0; 4],
            shaded: [0.0; 2],
            early_cull: 0.0,
            radius: 0.0,
            bounds: [[0.0; 3]; 2],
            instance_placements: Vec::new(),
            decimation: None,
            lobe_light: false,
            names: Vec::new(),
            types,
        }
    }
}
