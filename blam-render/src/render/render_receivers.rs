//! What a view draws once more over what it has drawn: the pieces of the
//! structure and the objects that a light's or a shadow's volume touches.
//!
//! Every game draws its receivers again part by part. A cluster's mesh is a
//! room and more, so a volume that touches its sphere mostly touches a few of
//! its parts; those alone are listed. The boxes of the parts were measured when
//! the structure was dressed
//! ([`SceneOrigins::part`](crate::render::render_structure::SceneOrigins::part)).
//! What moves by itself (leaves, and every object) has no such boxes and is
//! drawn whole.

use std::sync::Arc;

use blam_tags::math::real_math::{Aabb, BoundingSphere, SphereTest, distance_squared, dot, sphere_test};

use crate::render::render_instance::{DrawableTags, Instance, PartChoice};
use crate::render::render_mesh::PartKind;
use crate::render::render_stages::StageParts;
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_world::WorldRef;

/// Instances and their parts to draw once more with another entry. Sorted by
/// slot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawAgain {
    /// Slot and fade.
    pub instances: Vec<(u32, f32)>,
    /// Of an instance that the volume touches in some parts only, those parts.
    pub parts: Arc<StageParts>,
}

/// Which structure pieces and objects a volume touches.
pub struct ReceiverQuery<'a> {
    pub world: WorldRef<'a>,
    /// Only what this view draws; `None` for a light's own set, which the
    /// camera never cuts.
    pub visible: Option<&'a VisibleLevel>,
    pub sphere: BoundingSphere,
    /// Facing out of the volume.
    pub planes: Option<&'a [[f32; 4]; 6]>,
    pub want: ReceiverKinds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceiverKinds {
    pub structure: bool,
    pub instances: bool,
    pub objects: bool,
    /// Their see-through parts too.
    pub transparents: bool,
}

impl ReceiverKinds {
    /// The sky receives nothing, and what a rig adds for its own stages is not
    /// there for others.
    pub(crate) fn take(self, instance: &Instance) -> bool {
        let is = |tags: DrawableTags| instance.tags.intersects(tags);
        !is(DrawableTags::SKY.union(DrawableTags::RIG))
            && (self.structure && is(DrawableTags::STRUCTURE)
                || self.instances && is(DrawableTags::INSTANCE)
                || self.objects && is(DrawableTags::OBJECT))
    }
}

/// Whole instances by their sphere, then parts by their local box. Order: slot.
/// Halo 2 lists (`collection`) and CE surfaces have their own.
pub fn draw_again(query: &ReceiverQuery<'_>) -> DrawAgain {
    draw_again_where(query, |_, _, _| true)
}

/// Reject candidates after the coarse receiver tests, before looking up their parts.
pub(crate) fn draw_again_where(
    query: &ReceiverQuery<'_>,
    keep: impl Fn(u32, &Instance, &BoundingSphere) -> bool,
) -> DrawAgain {
    let mut instances = Vec::new();
    let mut parts = Vec::new();
    let mut scratch = Vec::new();
    let mut add = |slot: u32, fade: f32| match query.touched(slot, &keep, &mut scratch) {
        Touched::Nothing => {}
        Touched::Whole => instances.push((slot, fade)),
        Touched::Parts(some) => {
            instances.push((slot, fade));
            parts.push((slot, some));
        }
    };
    match query.visible {
        Some(visible) => {
            visible.set.instances.iter().for_each(|&(slot, fade)| add(slot, fade));
            instances.sort_unstable_by_key(|(slot, _)| *slot);
            parts.sort_unstable_by_key(|(slot, _)| *slot);
        }
        // The live world iterator already visits slots in order.
        None => query.world.instances.iter().for_each(|(slot, _)| add(slot, 1.0)),
    }
    DrawAgain { instances, parts: Arc::new(StageParts(parts)) }
}

/// How much of an instance a volume touches.
enum Touched {
    Nothing,
    /// All that the view draws of it.
    Whole,
    Parts(Arc<[u16]>),
}

impl ReceiverQuery<'_> {
    fn touched(
        &self,
        slot: u32,
        keep: impl FnOnce(u32, &Instance, &BoundingSphere) -> bool,
        scratch: &mut Vec<u16>,
    ) -> Touched {
        if slot as usize >= self.world.instances.len() {
            return Touched::Nothing;
        }
        let instance = self.world.instance(slot);
        if !self.want.take(instance) {
            return Touched::Nothing;
        }
        let sphere = self.world.sphere(slot);
        if !self.reaches(&sphere) || !keep(slot, instance, &sphere) {
            return Touched::Nothing;
        }
        // The view's own choice of parts goes before the instance's, as it does
        // where they are drawn.
        let of_view = self.visible.and_then(|visible| visible.set.parts_of(slot));
        let chosen = match &instance.parts {
            PartChoice::None if of_view.is_none() => return Touched::Nothing,
            PartChoice::Some(parts) => Some(of_view.unwrap_or(parts)),
            PartChoice::All | PartChoice::None => of_view,
        };
        let Some(mesh) = self.world.assets.meshes.get(instance.mesh.0 as usize) else { return Touched::Nothing };
        let rows = &mesh.desc.parts;
        let volume = LocalVolume::of(self, instance.transform);
        let origins = &self.world.assets.origins;
        let touches = |part: &u16| {
            let part = usize::from(*part);
            let Some(row) = rows.get(part) else { return false };
            let bounds = origins.part(instance.mesh, part).and_then(|part| part.bounds);
            (row.kind == PartKind::Opaque || self.want.transparents) && bounds.is_none_or(|bounds| volume.touches(&bounds))
        };
        scratch.clear();
        let drawn = match chosen {
            Some(parts) => {
                scratch.extend(parts.iter().copied().filter(touches));
                parts.len()
            }
            None => {
                scratch.extend((0..rows.len()).map_while(|part| u16::try_from(part).ok()).filter(touches));
                rows.len()
            }
        };
        if scratch.is_empty() {
            Touched::Nothing
        } else if scratch.len() == drawn {
            Touched::Whole
        } else {
            Touched::Parts(Arc::from(scratch.as_slice()))
        }
    }

    fn reaches(&self, sphere: &BoundingSphere) -> bool {
        let reach = self.sphere.radius + sphere.radius;
        distance_squared(self.sphere.center, sphere.center) <= reach * reach
            && self.planes.is_none_or(|planes| sphere_test(planes, sphere) != SphereTest::Outside)
    }
}

/// A query's volume as the boxes of one instance's parts are tested against it.
struct LocalVolume {
    sphere: BoundingSphere,
    local_sphere: Option<BoundingSphere>,
    /// Where the instance stands.
    transform: [f32; 12],
    /// In the instance's own space, so not of unit length where it is scaled:
    /// only the sign of a distance counts.
    planes: Option<[[f32; 4]; 6]>,
}

impl LocalVolume {
    fn of(query: &ReceiverQuery<'_>, transform: [f32; 12]) -> Self {
        let [xi, xj, xk, yi, yj, yk, zi, zj, zk, px, py, pz] = transform;
        let axes = [[xi, xj, xk], [yi, yj, yk], [zi, zj, zk]];
        let offset = [px, py, pz];
        let relative = std::array::from_fn(|axis| query.sphere.center[axis] - offset[axis]);
        let scales = axes.map(|axis| dot(axis, axis));
        let scale = scales[0];
        // BSP instances are uniformly scaled orthogonal frames. A malformed
        // transform uses the conservative world box instead.
        let epsilon = scale * 1e-5;
        let orthogonal = scale.is_finite() && scale > f32::MIN_POSITIVE
            && scales.iter().all(|length| (length - scale).abs() <= epsilon)
            && [(0, 1), (0, 2), (1, 2)].iter().all(|&(a, b)| dot(axes[a], axes[b]).abs() <= epsilon);
        let local_sphere = orthogonal.then(|| BoundingSphere {
            center: std::array::from_fn(|axis| dot(axes[axis], relative) / scales[axis]),
            radius: query.sphere.radius / (scale - epsilon).sqrt(),
        });
        let local = |&[i, j, k, d]: &[f32; 4]| {
            let normal = [i, j, k];
            [dot(normal, axes[0]), dot(normal, axes[1]), dot(normal, axes[2]), d - dot(normal, offset)]
        };
        Self { sphere: query.sphere, local_sphere, transform, planes: query.planes.map(|planes| planes.each_ref().map(local)) }
    }

    fn touches(&self, bounds: &Aabb) -> bool {
        !bounds.is_empty() && self.meets_planes(bounds) && match self.local_sphere {
            Some(sphere) => Self::meets_sphere(sphere, bounds),
            None => Self::meets_sphere(self.sphere, &bounds.transformed(&self.transform)),
        }
    }

    /// Both arguments are in the same space.
    fn meets_sphere(BoundingSphere { center, radius }: BoundingSphere, placed: &Aabb) -> bool {
        let nearest = std::array::from_fn(|axis| center[axis].max(placed.min[axis]).min(placed.max[axis]));
        distance_squared(center, nearest) <= radius * radius
    }

    /// False where one plane has the whole box on its outer side.
    fn meets_planes(&self, bounds: &Aabb) -> bool {
        let center = bounds.center();
        self.planes.iter().flatten().all(|&[i, j, k, d]| {
            let half: f32 = [i, j, k].iter().zip(center).zip(bounds.max).map(|((normal, middle), most)| normal.abs() * (most - middle)).sum();
            dot([i, j, k], center) - d <= half
        })
    }
}

#[cfg(test)]
mod tests {
    use blam_sim::structures::structure_lighting_info_halo4::H4ForwardSpot;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
    use crate::render::render_instance::{InstanceLighting, PickId};
    use crate::render::render_layer_filter::{Layer, LevelLayers};
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart};
    use crate::render::render_scene::Scene;
    use crate::render::render_structure::{SceneOrigins, StructurePart, StructureParts};
    use crate::render::render_visibility::VisibleSet;
    use crate::render::render_world::{LevelAssets, RenderWorld};
    use crate::render_methods::render_method_submit::MaterialId;

    const EVERYTHING: ReceiverKinds = ReceiverKinds { structure: true, instances: true, objects: true, transparents: true };

    fn some(parts: &[u16]) -> Arc<[u16]> {
        parts.into()
    }

    fn cube(at: f32) -> Aabb {
        Aabb { min: [at, 0.0, 0.0], max: [at + 1.0, 1.0, 1.0] }
    }

    /// A mesh of three parts: a wall at 0, glass at 10, and leaves, which have
    /// no box.
    fn mesh() -> MeshEntry {
        let part = |kind| MeshPart { kind, ..MeshPart::new(0, 3, MaterialId(0)) };
        let parts = vec![part(PartKind::Opaque), part(PartKind::Transparent), part(PartKind::Opaque)];
        let bounds = cube(0.0).union(cube(10.0));
        MeshEntry { desc: MeshDesc::new(position_layout(), vec![0u8; 36], vec![0u32, 1, 2], parts, bounds) }
    }

    fn placed(at: f32, tags: DrawableTags, parts: PartChoice) -> Instance {
        let mut transform = IDENTITY_TRANSFORM;
        transform[9] = at;
        Instance {
            mesh: MeshId(0),
            transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick: PickId::NONE,
            object: None,
            parts,
            layer: Layer::Structure,
        }
    }

    /// The world of `instances` over [`mesh`], and `ask` of it.
    fn with_world<T>(instances: Vec<Instance>, ask: impl FnOnce(WorldRef<'_>) -> T) -> T {
        let world = RenderWorld::of_scene(GameId::Halo3, Scene { meshes: vec![mesh()], instances, ..Scene::default() });
        let part = |number, bounds| StructurePart { number, bounds };
        let parts = StructureParts::new(vec![Box::new([part(0, Some(cube(0.0))), part(1, Some(cube(10.0))), part(2, None)])]);
        let origins = SceneOrigins { parts: Arc::new(parts), ..SceneOrigins::default() };
        let assets = LevelAssets { origins: Arc::new(origins), ..(*world.assets).clone() };
        ask(WorldRef { assets: &assets, instances: &world.instances, objects: &world.objects })
    }

    fn around(world: WorldRef<'_>, x: f32, want: ReceiverKinds) -> ReceiverQuery<'_> {
        ReceiverQuery { world, visible: None, sphere: BoundingSphere { center: [x, 0.5, 0.5], radius: 2.0 }, planes: None, want }
    }

    #[test]
    fn a_volume_takes_the_parts_it_touches() {
        let structure = |at| placed(at, DrawableTags::STRUCTURE, PartChoice::All);
        let sky = placed(0.0, DrawableTags::STRUCTURE.union(DrawableTags::SKY), PartChoice::All);
        with_world(vec![structure(0.0), structure(100.0), sky], |world| {
            let listed = |query: ReceiverQuery<'_>| draw_again(&query).parts.0.clone();
            assert_eq!(listed(around(world, 0.5, EVERYTHING)), [(0, some(&[0, 2]))]);
            assert_eq!(listed(around(world, 110.5, EVERYTHING)), [(1, some(&[1, 2]))], "the boxes stand where the instance does");
            let solid = ReceiverKinds { transparents: false, ..EVERYTHING };
            assert_eq!(listed(around(world, 10.5, solid)), [(0, some(&[2]))], "glass is not asked for");
            let both = ReceiverQuery { sphere: BoundingSphere { center: [5.0, 0.5, 0.5], radius: 50.0 }, ..around(world, 0.0, EVERYTHING) };
            assert_eq!(draw_again(&both), DrawAgain { instances: vec![(0, 1.0)], parts: Arc::default() }, "a whole instance names no parts");
            let objects = ReceiverKinds { structure: false, instances: false, ..EVERYTHING };
            assert_eq!(draw_again(&around(world, 0.5, objects)), DrawAgain::default());
        });
    }

    #[test]
    fn early_spot_rejection_matches_filtering_drawn_receivers() {
        let structure = |at| placed(at, DrawableTags::STRUCTURE, PartChoice::All);
        let chosen = |parts: &[u16]| placed(12.0, DrawableTags::INSTANCE, PartChoice::Some(some(parts)));
        let hidden_layer = Instance { layer: Layer::Decals, ..structure(0.0) };
        let outside_solo = placed(0.0, DrawableTags::OBJECT, PartChoice::All);
        let sky = placed(0.0, DrawableTags::SKY.union(DrawableTags::STRUCTURE), PartChoice::All);
        let instances = vec![
            structure(0.0), structure(-31.0), hidden_layer, outside_solo,
            chosen(&[0, 2]), chosen(&[1]), chosen(&[1, 2]), structure(100.0), sky,
        ];
        let spot = H4ForwardSpot {
            position: [-10.0, 0.5, 0.5], forward: [1.0, 0.0, 0.0], colour: [1.0; 3],
            start: 0.0, end: 24.0, inner: 0.25, outer: 0.5, specular: 0.0, diffuse: 1.0,
            camera_fade: (0.0, 0.0), ignore_objects: false, instance: 0, gobo: None,
        };
        with_world(instances, |world| {
            let want = ReceiverKinds { transparents: false, ..EVERYTHING };
            let layers = LevelLayers::ALL_ON.without(Layer::Decals);
            let compare = |spot: &H4ForwardSpot| {
                let query = ReceiverQuery { world, visible: None, sphere: spot.sphere(), planes: None, want };
                let keep = |slot, instance: &Instance, sphere: &BoundingSphere| {
                    layers.shown(instance.layer) && slot != 3 && spot.reaches(sphere)
                };
                let mut late = draw_again(&query);
                late.instances.retain(|&(slot, _)| keep(slot, world.instance(slot), &world.sphere(slot)));
                // Parts for rejected slots used to survive in the stage but
                // were never looked up because those slots were not drawn.
                Arc::make_mut(&mut late.parts).0.retain(|(slot, _)| late.instances.iter().any(|&(kept, _)| kept == *slot));
                let early = draw_again_where(&query, |slot, instance, sphere| {
                    assert!(slot < 7, "reject distant and sky slots before the predicate");
                    keep(slot, instance, sphere)
                });
                assert_eq!(early, late);
                early
            };
            let first = compare(&spot);
            assert_eq!(first.instances, [(0, 1.0), (4, 1.0), (6, 1.0)]);
            assert_eq!(first.parts.0, [(0, some(&[0, 2])), (6, some(&[2]))]);
            let moved = H4ForwardSpot { position: [-11.0, 0.5, 0.5], forward: [-1.0, 0.0, 0.0], ..spot };
            let second = compare(&moved);
            assert_eq!(second.instances, [(1, 1.0)]);
            assert_eq!(second.parts.0, [(1, some(&[0, 2]))]);
        });
    }

    /// Outward planes: a point is inside where every distance is negative.
    #[test]
    fn planes_cut_what_the_sphere_reaches() {
        let instances = vec![placed(0.0, DrawableTags::INSTANCE, PartChoice::Some(some(&[0, 1])))];
        with_world(instances, |world| {
            // Everything with x below 5.
            let mut planes = [[0.0, 0.0, 1.0, 1000.0]; 6];
            planes[0] = [1.0, 0.0, 0.0, 5.0];
            let query = ReceiverQuery { planes: Some(&planes), sphere: BoundingSphere { center: [5.0, 0.5, 0.5], radius: 50.0 }, ..around(world, 0.0, EVERYTHING) };
            assert_eq!(draw_again(&query).parts.0, [(0, some(&[0]))]);
        });
    }

    #[test]
    fn a_rotated_part_does_not_fill_its_world_box() {
        with_world(Vec::new(), |world| {
            let axis = std::f32::consts::FRAC_1_SQRT_2;
            let transform = [axis, axis, 0.0, -axis, axis, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let box_ = Aabb { min: [0.0; 3], max: [8.0, 0.25, 1.0] };
            let sphere = BoundingSphere { center: [0.0, 5.0, 0.5], radius: 0.25 };
            let query = ReceiverQuery { sphere, ..around(world, 0.0, EVERYTHING) };
            assert!(LocalVolume::meets_sphere(sphere, &box_.transformed(&transform)));
            assert!(!LocalVolume::of(&query, transform).touches(&box_));
        });
    }

    /// What the view leaves out of a mesh is not drawn again either, and its
    /// fade goes along.
    #[test]
    fn a_views_own_parts_go_first() {
        let structure = || placed(0.0, DrawableTags::STRUCTURE, PartChoice::All);
        with_world(vec![structure(), structure()], |world| {
            let set = VisibleSet::new(vec![(1, 0.25), (0, 0.5)], vec![(0, some(&[1, 2]))]);
            let visible = VisibleLevel { set, ..VisibleLevel::default() };
            let query = ReceiverQuery { visible: Some(&visible), ..around(world, 0.5, EVERYTHING) };
            assert_eq!(draw_again(&query), DrawAgain {
                instances: vec![(0, 0.5), (1, 0.25)],
                parts: Arc::new(StageParts(vec![(0, some(&[2])), (1, some(&[0, 2]))])),
            });
        });
    }
}
