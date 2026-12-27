//! The bounding sphere of an object's definition, as the game's load step
//! leaves it. Four questions are asked of it, and the games answer them from
//! different fields: [`BoundsUse`].
//!
//! Many tags store `bounding radius` 0, and the load fills it from the model
//! (`object_postprocess`):
//!
//! - Halo 2 (Sapien 0xA2F130): the model's `model object data[0]`, radius and
//!   offset as stored.
//! - Halo 3 (0x1409AB180), ODST (0x140A4B390): the same element, its offset
//!   carried through the inverse bind matrix of the render model's first node
//!   where its `type` is `user defined` or `auto generated`.
//! - Reach (0x1410DEB20), Halo 4 (0x1412A6B30), Halo 2 Anniversary
//!   (0x1412A7550): the sphere of the render model's first compression
//!   bounds, its center through the same matrix, its radius not scaled. The
//!   offset is overwritten even where that radius is 0.
//!
//! A radius above 0 is kept with its offset, and so is that of an object
//! without a model. None is left below 0.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealQuaternion, RealVector3d};
use blam_tags::math::matrix_math::rows_transform_point;
use blam_tags::math::real_math::{BoundingSphere, length, minus, plus};

use crate::objects::object_definitions::ObjectModel;

/// A sphere in object space.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectBounds {
    pub center: [f32; 3],
    pub radius: f32,
}

/// What a definition's sphere is wanted for. The sphere follows node 0 and
/// never the pose of another node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundsUse {
    /// Which BSPs and clusters an object stands in, and its distances: `bounding
    /// offset` and `bounding radius`.
    Placement,
    /// Where its light is sampled. Halo CE's offset is a point of node 0, which
    /// its models do not keep at the origin, so there it is the point the node
    /// carries it to in the default pose. A placement's shift by the physics'
    /// center of mass and by the definition's `origin offset` is in the object's
    /// transform and not here.
    Lighting,
    /// Whether a view sees it: the center is a point of node 0, for the
    /// caller to put where the node stands now. Halo CE's radius is the larger
    /// of `render bounding radius` and `bounding radius` (Sapien 0x505690,
    /// definition +260); every other game's is `bounding radius`.
    Culling,
    /// Which dynamic lights and shadows reach it. The `dynamic light sphere`
    /// of Halo 2, Halo 3 and ODST where its radius is above 0 (Halo 2 Sapien
    /// 0x9C7870, Halo 3 Sapien 0x140946DA0), whose offset
    /// lies along the **world's** axes from the center of
    /// [`Self::Culling`]: this center less that one is the offset. Else, and in
    /// every other game, the same sphere.
    DynamicLight,
}

impl ObjectBounds {
    /// The sphere placed by `transform`, scaled by its largest axis, as every
    /// game does.
    pub fn world(&self, transform: &[f32; 12]) -> BoundingSphere {
        BoundingSphere { center: self.center, radius: self.radius }.transformed(transform)
    }

    /// The sphere of the object struct `object` with the render model `model`,
    /// by the game's rule at load. Halo 2, Halo 3 and ODST fill a missing
    /// radius from the `.model` tag, which [`Self::read_with_model`] takes; here
    /// such an object keeps 0.
    pub fn read(object: &TagStruct<'_>, model: Option<&ObjectModel>, game: GameId, use_: BoundsUse) -> Self {
        Self::read_with_model(object, model, None, game, use_)
    }

    /// [`Self::read`] with `model_tag`, the root of the object's `.model`.
    pub fn read_with_model(
        object: &TagStruct<'_>,
        model: Option<&ObjectModel>,
        model_tag: Option<&TagStruct<'_>>,
        game: GameId,
        use_: BoundsUse,
    ) -> Self {
        let stored = Self { center: object.read_point3d("bounding offset").to_array(), radius: object.real("bounding radius") };
        let filled = match game {
            // Campaign Evolved and Halo 5 load their tags with engines of their
            // own, which nobody has read.
            GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 => stored,
            // The tag has no sphere at all.
            GameId::HaloCeSpeartest => Self::of_compression_bounds(model),
            GameId::Halo2 => stored.or_else(|| model_tag.and_then(|tag| Self::of_model_object_data(tag, None))),
            GameId::Halo3 | GameId::Halo3Odst => stored.or_else(|| model_tag.and_then(|tag| Self::of_model_object_data(tag, model))),
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
                let has_model = model_tag.is_some() || object.reference("model").is_some();
                stored.or_else(|| has_model.then(|| Self::of_compression_bounds(model)))
            }
        };
        let bounds = Self { radius: filled.radius.max(0.0), ..filled };
        match use_ {
            BoundsUse::Lighting if game == GameId::HaloCe => Self { center: carried_by_node_zero(model, bounds.center), ..bounds },
            BoundsUse::Culling if game == GameId::HaloCe => Self { radius: bounds.radius.max(object.real("render bounding radius")), ..bounds },
            BoundsUse::DynamicLight if matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst) => {
                let radius = object.real("dynamic light sphere radius");
                if radius <= 0.0 {
                    return bounds;
                }
                let offset = object.read_point3d("dynamic light sphere offset").to_array();
                Self { center: plus(bounds.center, offset), radius }
            }
            BoundsUse::Placement | BoundsUse::Lighting | BoundsUse::Culling | BoundsUse::DynamicLight => bounds,
        }
    }

    /// These bounds, or the model's where the tag stores no radius.
    fn or_else(self, of_model: impl FnOnce() -> Option<Self>) -> Self {
        if self.radius <= 0.0 { of_model().unwrap_or(self) } else { self }
    }

    /// `model object data[0]` of a `.model`. `through` is the render model
    /// whose first node the offset goes through where the element's type asks
    /// for it.
    fn of_model_object_data(model_tag: &TagStruct<'_>, through: Option<&ObjectModel>) -> Option<Self> {
        let elements = model_tag.elements("model object data");
        let data = elements.first()?;
        let offset = data.read_point3d("offset").to_array();
        let turned = matches!(&*data.option("type"), "user defined" | "auto generated");
        let center = if turned { taken_by_node_zero(through, offset) } else { offset };
        Some(Self { center, radius: data.real("radius") })
    }

    /// The model's own runtime sphere (`model_postprocess_bounding_sphere`,
    /// Reach tag_test 0x140284710): the box's center, the distance from it to
    /// the box's largest corner, no padding. The origin and 0 without a
    /// render model or without bounds.
    pub(super) fn of_compression_bounds(model: Option<&ObjectModel>) -> Self {
        let Some(bounds) = model.and_then(|model| model.compression_bounds) else {
            return Self::default();
        };
        let center = bounds.center();
        Self { center: taken_by_node_zero(model, center), radius: length(minus(bounds.max, center)) }
    }
}

/// A point of the object, in the space of its model's first node.
fn taken_by_node_zero(model: Option<&ObjectModel>, point: [f32; 3]) -> [f32; 3] {
    model.and_then(|model| model.nodes.first()).map_or(point, |node| rows_transform_point(&node.inverse_bind, point))
}

/// A point of the model's first node, in the space of the object at the
/// default pose (Halo CE `object_compute_node_matrices`, tag_test 0x800F70,
/// with the model's own orientations, 0x7DBC70).
fn carried_by_node_zero(model: Option<&ObjectModel>, point: [f32; 3]) -> [f32; 3] {
    let Some(node) = model.and_then(|model| model.nodes.first()) else { return point };
    let turn = {
        let [i, j, k, w] = node.bind_rotation;
        RealQuaternion { i, j, k, w }
    };
    let [i, j, k] = point;
    plus(turn.rotate(RealVector3d { i, j, k }).to_array(), node.bind_translation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use crate::objects::object_definitions::ObjectDefinition;
    use crate::tag_files::test_kits;
    use blam_tags::math::real_math::Aabb;

    fn model(node: RenderModelPreviewNode, compression_bounds: Option<Aabb>) -> ObjectModel {
        ObjectModel { nodes: vec![node].into(), compression_bounds, ..Default::default() }
    }

    fn still() -> RenderModelPreviewNode {
        RenderModelPreviewNode {
            bind_rotation: [0.0, 0.0, 0.0, 1.0],
            inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            ..Default::default()
        }
    }

    #[test]
    fn the_box_sphere_reaches_the_max_corner_and_the_node_moves_the_center() {
        let bounds = Some(Aabb { min: [-1.0, -2.0, 0.0], max: [3.0, 2.0, 2.0] });
        let plain = ObjectBounds::of_compression_bounds(Some(&model(still(), bounds)));
        assert_eq!(plain, ObjectBounds { center: [1.0, 0.0, 1.0], radius: 3.0 }, "sqrt(4 + 4 + 1) = 3");
        // A node whose inverse turns +x to +y, doubles and moves by (0, 0, 5):
        // the center moves, the radius does not scale.
        let turned = RenderModelPreviewNode { inverse_bind: [[0.0, -2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 5.0]], ..still() };
        let moved = ObjectBounds::of_compression_bounds(Some(&model(turned, bounds)));
        assert_eq!(moved, ObjectBounds { center: [0.0, 2.0, 7.0], radius: 3.0 });
        assert_eq!(ObjectBounds::of_compression_bounds(Some(&model(still(), None))), ObjectBounds::default());
        assert_eq!(ObjectBounds::of_compression_bounds(None), ObjectBounds::default());
    }

    #[test]
    fn only_a_radius_at_or_under_zero_takes_the_models_sphere() {
        let at = |radius: f32| ObjectBounds { center: [1.0; 3], radius };
        let of_model = ObjectBounds { center: [0.0, 0.0, 0.4], radius: 0.45 };
        assert_eq!(at(0.0).or_else(|| Some(of_model)), of_model);
        assert_eq!(at(-2.0).or_else(|| Some(of_model)), of_model);
        assert_eq!(at(0.3).or_else(|| Some(of_model)), at(0.3));
        assert_eq!(at(-2.0).or_else(|| None), at(-2.0));
        // A model with collision alone: the offset is overwritten too.
        assert_eq!(at(0.0).or_else(|| Some(ObjectBounds::default())), ObjectBounds::default());
    }

    /// Halo CE's root node turns the offset before it moves it.
    #[test]
    fn a_halo1_offset_hangs_on_the_root_node() {
        let quarter = std::f32::consts::FRAC_1_SQRT_2;
        let node = RenderModelPreviewNode { bind_rotation: [0.0, 0.0, quarter, quarter], bind_translation: [0.0, 0.0, 2.0], ..still() };
        let center = carried_by_node_zero(Some(&model(node, None)), [1.0, 0.0, 0.0]);
        for (got, want) in center.into_iter().zip([0.0, 1.0, 2.0]) {
            assert!((got - want).abs() < 1e-6, "{center:?}");
        }
        assert_eq!(carried_by_node_zero(None, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
    }

    /// Spartans, elite and warthog store radius 0. The expected spheres were
    /// computed outside the crate from the same tags with the engine's formula;
    /// node 0 is the identity in all three.
    #[test]
    #[ignore = "needs a Halo Reach editing kit"]
    fn kit_bipeds_and_vehicles_get_their_render_models_sphere() {
        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let cases = [
            (b"bipd", r"objects\characters\spartans\spartans", 0.449_023, [0.013_519, 0.000_053, 0.380_728]),
            (b"bipd", r"objects\characters\elite\elite", 0.599_527, [0.044_366, 0.000_021, 0.416_214]),
            (b"vehi", r"objects\vehicles\human\warthog\warthog", 1.183_607, [-0.046_977, -0.001_589, 0.379_574]),
        ];
        for (group, path, radius, center) in cases {
            let definition = tags.runtime::<ObjectDefinition>((group, path), &()).expect("the definition reads");
            let bounds = definition.bounds;
            assert!((bounds.radius - radius).abs() < 1e-5, "{path}: {bounds:?}");
            for (got, want) in bounds.center.into_iter().zip(center) {
                assert!((got - want).abs() < 1e-5, "{path}: {bounds:?}");
            }
        }
    }
}
