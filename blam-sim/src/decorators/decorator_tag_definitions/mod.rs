//! Decorator sets: the grass, flowers and rocks a level scatters by the
//! thousand (Ares `decorators/decorator_tag_definitions`).
//!
//! Halo 3, ODST, Reach and Halo 4 share one design. A set names a render
//! model whose one mesh holds a subpart per decorator type, a texture that is
//! its only material, and the explicit shader its `render shader` chooses.
//! The game draws each type as one strip, instanced per placement.
//!
//! A level bakes where its decorators stand and how they are lit, so a set on
//! its own has neither: a set opened alone is laid out the way the game's
//! brush does ([`super::decorator_placement_reach`]), from the ranges each
//! type gives.
//!
//! Every flag and enum is read by its option name from the tag's own layout.
//! Layouts add and drop options: the newer Halo 3 maps' sets have a third
//! render flag, and Reach renamed every `render shader` option.

pub mod read;
pub mod shader;

pub use read::read_decorator_set;
pub use shader::DecoratorShader;

use super::decorator_lod_reach::DetailLevels;
use super::decorator_placement::Placement;
use super::decorator_placement_reach::Layout;
use super::decorator_tag_definitions_halo2::Halo2Set;
use crate::scenario::wind_definitions::WindDefinition;
use crate::structures::detail_object_definitions_halo1::HaloCeCollection;

/// A decorator set (`s_decorator_set`), as it is read and laid out.
#[derive(Debug, Clone, Default)]
pub struct DecoratorSet {
    /// The shader `render shader` names; `None` for an option this build
    /// does not know.
    pub shader: Option<DecoratorShader>,
    /// `render two sided`: drawn with no culling.
    pub two_sided: bool,
    /// `translucency A`, `B`, `C` and `translucency`, as the tag has them:
    /// the shader's `translucency`, which its dynamic lights and sun read.
    pub translucency: [f32; 4],
    /// `wavelength X`, `wavelength Y`, `wave speed` and `wave frequency`: the
    /// wavy shader's `wave_flow`, as the tag has them.
    pub wave: [f32; 4],
    /// `shaded dark` and `shaded bright`: the shaded shader's `contrast`.
    pub shaded: [f32; 2],
    /// Halo 3's and ODST's `start fade` and `end fade`.
    pub fade_range: Option<[f32; 2]>,
    /// The wind it sways in: the globals' default.
    pub wind: Option<std::sync::Arc<WindDefinition>>,
    pub types: Vec<DecoratorType>,
    /// Each type's mesh, by type: the nearest level's. Shared, so a change
    /// of layout copies the placements and not the geometry.
    pub meshes: std::sync::Arc<[DecoratorMesh]>,
    /// Reach's and Halo 4's further levels' meshes, by type, in the order
    /// their slots name them: model `n` is `levels[n − 1]`.
    pub levels: std::sync::Arc<[Vec<DecoratorMesh>]>,
    /// Reach's and Halo 4's levels and how the game picks between them.
    pub detail: Option<DetailLevels>,
    /// The patch [`Self::placements`] fill.
    pub layout: Layout,
    /// A Halo 2 set's own: its classes, models and placements. Its types
    /// are its permutations, which [`Self::types`] names alone.
    pub halo2: Option<std::sync::Arc<Halo2Set>>,
    /// A Halo CE detail object collection's own: its sprite plate and
    /// instances. Its types are its own, which [`Self::types`] names.
    pub halo_ce: Option<std::sync::Arc<HaloCeCollection>>,
    /// Where the preview stands each decorator.
    pub placements: Vec<Placement>,
}

/// One `decorator types` element: which mesh it draws, and the ranges the
/// brush picks each placement's look from.
#[derive(Debug, Clone, Default)]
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

/// One type's mesh: its subpart of the render model's decorator mesh, as the
/// strip the game draws and as a triangle list.
#[derive(Debug, Clone, Default)]
pub struct DecoratorMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub texcoords: Vec<[f32; 2]>,
    /// The strip, `u32::MAX` where it restarts.
    pub strip: Vec<u32>,
    pub indices: Vec<u32>,
}

impl DecoratorSet {
    /// Model `model`'s meshes, by type: 0 the nearest.
    pub fn level_meshes(&self, model: usize) -> Option<&[DecoratorMesh]> {
        match model {
            0 => Some(&self.meshes),
            _ => self.levels.get(model - 1).map(Vec::as_slice),
        }
    }

    /// How many levels it has: 1 where the game has no others.
    pub fn level_count(&self) -> usize {
        1 + self.levels.len()
    }

    /// The level the layout draws whole: the Distance card's, within the
    /// levels it has.
    pub fn shown_level(&self) -> usize {
        self.layout.level.min(self.level_count() - 1)
    }

    /// Whether its shader moves it on the clock: the wind's, or the waves'.
    pub fn moves(&self) -> bool {
        self.layout.sway && self.shader.is_some_and(DecoratorShader::moves)
    }

    /// How many of type `index` the patch stands.
    #[cfg(any(test, feature = "test-support"))]
    pub fn placed(&self, index: usize) -> usize {
        if let Some(set) = &self.halo2 {
            return set
                .records
                .iter()
                .filter(|record| set.type_index(record.class, record.permutation) == index)
                .count();
        }
        if let Some(collection) = &self.halo_ce {
            return collection
                .instances
                .iter()
                .filter(|instance| instance.type_index == index)
                .count();
        }
        self.placements
            .iter()
            .filter(|placement| placement.type_index == index)
            .count()
    }

    /// [`Self::placed`] for every type, in one pass over the placements: a
    /// card listing the types would otherwise walk them once per type.
    pub fn placed_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.types.len()];
        let types: Vec<usize> = if let Some(set) = &self.halo2 {
            // Each class's first type, as `type_index` sums them.
            let mut first = Vec::with_capacity(set.classes.len());
            let mut sum = 0;
            for class in &set.classes {
                first.push(sum);
                sum += class.permutations.len();
            }
            set.records
                .iter()
                .filter_map(|record| Some(first.get(record.class)? + record.permutation))
                .collect()
        } else if let Some(collection) = &self.halo_ce {
            collection.instances.iter().map(|instance| instance.type_index).collect()
        } else {
            self.placements.iter().map(|placement| placement.type_index).collect()
        };
        for index in types {
            if let Some(count) = counts.get_mut(index) {
                *count += 1;
            }
        }
        counts
    }

    /// How many the patch stands in all, from whichever game's placements
    /// it keeps: Halo 2's records, Halo CE's instances or the later games'.
    pub fn placed_total(&self) -> usize {
        if let Some(set) = &self.halo2 {
            return set.records.len();
        }
        if let Some(collection) = &self.halo_ce {
            return collection.instances.len();
        }
        self.placements.len()
    }

    /// Whether type `index` has anything to draw.
    pub fn draws_type(&self, index: usize) -> bool {
        if let Some(set) = &self.halo2 {
            return set.draws(index);
        }
        if let Some(collection) = &self.halo_ce {
            return collection.draws(index);
        }
        self.meshes
            .get(index)
            .is_some_and(|mesh| !mesh.indices.is_empty())
    }

    /// The type a batch's region names (the bake's `type_name`).
    ///
    /// The name begins with the type's index, so that is read and checked
    /// against the type it names: it runs per batch every frame, and building
    /// each type's name to compare would allocate for every one.
    pub fn type_of_region(&self, region: &str) -> Option<usize> {
        let (number, mesh_name) = match region.split_once(": ") {
            Some((number, mesh_name)) => (number, mesh_name),
            None => (region, ""),
        };
        let index: usize = number.parse().ok()?;
        let named = self.types.get(index)?;
        (named.mesh_name == mesh_name).then_some(index)
    }
}
