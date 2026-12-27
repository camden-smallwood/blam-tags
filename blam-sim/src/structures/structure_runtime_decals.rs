//! Scenario decals in a level: the tools' bake into each BSP's `runtime
//! decals` and the decal mesh the game walks over collision surfaces (Ares
//! `structures/structure_runtime_decals.cpp`, `effects/decals.cpp`).
//!
//! # The bake
//!
//! `structure_bsp_build_runtime_decals_from_scenario` (T `0x140ADB9C0`, S
//! `0x140438740`; ODST T `0x140B51280` and its tag game `0x14064EE70` do the
//! same, 5-odst C.1): the scenario's decals sorted by the cluster their test
//! point falls in; each with a decal system gets the test point
//! `position + 0.1 × M.up` (M from its quaternion), its BSP's leaf there and
//! that leaf's cluster; outside the BSP it is skipped; the stored position is
//! the test point (2-h3 §6.1).
//!
//! # The mesh
//!
//! `c_decal_system::place` → `create_at_index` (Ares `decals.cpp:2409`):
//! projection forward = −M.up, up = −M.forward, a ray 1 wu long from
//! `origin − 0.01·forward`; on a decalable surface each decal of the system
//! walks the surface's collision polygon and its neighbours across every
//! edge whose UV segment crosses the unit tile, folding the projection at
//! the clamp angle and stopping at the cull angle
//! (`build_mesh_fragment_recursive` `0x18039C2D0`, `build_projection`
//! `0x18039E510`); a walk that never leaves the first polygon becomes the
//! floating quad 0.001 above the plane (`build_floating_quad` `0x18039C010`).
//! Halo 3 and ODST follow authored collision edges across active BSP seams
//! (MCC Sapien `0x14043D9F0` and `0x1404436B0`, respectively).
//!
//! Random choices follow `c_decal_system::create_at_index` and
//! `c_decal::create` (MCC halo3.dll `0x1801C0380`, `0x1801C1E5C`): the game's
//! generator and maps, drawing rotation, u mirror, v mirror, then per decal
//! radius, decay and lifespan (and two sprite draws for a sprite decal). The
//! game draws from one seed set from the clock at startup, so its values cannot
//! be reproduced; the seed here, the scenario decal's index, is a stand-in.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::math::real_math::BoundingSphere;

use crate::math::random_math::Random;
use crate::render_methods::render_method_forms::{BitmapUse, DecalKind, FinishedMaterial, FinishedRenderMethod, MethodBitmap, MethodPlace};
use crate::render_methods::render_method_types::Gen3Value;
use blam_tags::{TagLoadError, TagStruct};

use blam_tags::math::real_math::{cross, dot, unit_or_unchanged};
use blam_tags::math::real_math::{minus, plus_scaled, scaled};
use blam_tags::math::matrix_math::quaternion_basis;
use crate::geometry::geometry_sampling::CollisionMaterialInfo;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionSurface, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{to_local, to_world};
use crate::physics::collisions::LeafLocator;
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_zone_state::{Level, LevelError};
use crate::structures::cluster_partitions::structure_clusters_in_sphere;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::{CollisionSeamEdges, SeamMap};
pub use crate::structures::structure_runtime_decals_halo1::DecalSprite;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::rotate_about_by_matrix;

// ---------------------------------------------------------------- the bake

/// One baked decal: a BSP's `runtime decals` element.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeDecal {
    /// The decal's index in [`crate::scenario::scenario::ScenarioModel::decals`].
    pub scenario_decal: u32,
    pub definition: TagReference,
    pub rotation: RealQuaternion,
    /// The test point: the authored position moved 0.1 wu along the
    /// rotation's up.
    pub position: RealPoint3d,
    pub scale: (f32, f32),
    pub bsp: BspIndex,
    pub cluster: u16,
}

/// The test point of a scenario decal: `position + 0.1 × M.up`.
pub fn runtime_decal_test_point(position: RealPoint3d, rotation: RealQuaternion) -> RealPoint3d {
    let up = quaternion_basis(rotation)[2];
    RealPoint3d { x: position.x + 0.1 * up[0], y: position.y + 0.1 * up[1], z: position.z + 0.1 * up[2] }
}

/// BSP `bsp`'s runtime decals (T `0x140ADB9C0`), in the order the sort by
/// cluster leaves them. The game's qsort is not stable; this sort is, so
/// decals of one cluster keep their scenario order.
pub fn structure_bsp_build_runtime_decals(level: &Level, bsp: BspIndex) -> Vec<RuntimeDecal> {
    let Some(collision) = level.collision.bsp(bsp) else { return Vec::new() };
    let mut out: Vec<RuntimeDecal> = Vec::new();
    for (i, d) in level.scenario.decals.iter().enumerate() {
        let (Some(definition), Some(rotation)) = (d.definition.clone(), d.rotation) else { continue };
        let p = runtime_decal_test_point(d.position, rotation);
        let Some(leaf) = collision.structure.bsp3d_test_point(p) else { continue };
        let Some(cluster) = collision.cluster_of_leaf(leaf) else { continue };
        out.push(RuntimeDecal { scenario_decal: i as u32, definition, rotation, position: p, scale: d.scale, bsp, cluster });
    }
    out.sort_by_key(|d| d.cluster);
    out
}

// ---------------------------------------------------------------- definitions

/// A decal system's flags, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecalSystemFlags {
    pub random_rotation: bool,
    pub random_u_mirror: bool,
    pub random_v_mirror: bool,
    pub force_quad: bool,
    pub force_planar: bool,
    pub restrict_to_single_material: bool,
    pub use_primary_collision_only: bool,
    pub no_structure_collision: bool,
    pub no_instance_collision: bool,
    /// The overlapping threshold counts in the system's radius, not in world
    /// units.
    pub relative_overlapping_radius: bool,
    /// ODST.
    pub draws_only_in_vision_mode: bool,
    /// Reach: a placed decal's negative scale mirrors it, across and up.
    pub respects_negative_scale: [bool; 2],
}

/// Which pass a decal draws in (`runtime pass`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecalPass {
    /// Into the albedo targets after the opaque albedo (`pre-lighting`).
    #[default]
    PostAlbedo,
    /// Into the lit colour after static lighting (`post-lighting`).
    PostStaticLighting,
}

/// The `decay time` and `lifespan` of a decal that has none (Reach Sapien
/// 0x14064EBD0).
const SHORTEST_LIFE: f32 = 1.0e-4;

/// A placed scale below it is none (Reach Sapien 0x1408AD5A0).
const LEAST_SIZE: f32 = 1.0e-4;

/// One decal of a system, with the runtime fields the tools derive
/// (`c_decal_definition` block postprocess, T `0x140A87A20`, 2-h3 §6.2).
#[derive(Debug, Clone, Default)]
pub struct DecalDefinition {
    pub name: String,
    /// `radius` after the postprocess (min ≤ max; a max at or below 0 is
    /// `(0.1, 0.1)`).
    pub radius: (f32, f32),
    /// Seconds, after the same step (a max at or below 0 is `1e-4`):
    /// how long it fades, and how long it lasts with that.
    pub decay: (f32, f32),
    pub lifespan: (f32, f32),
    /// Degrees, `min(clamp, 89, cull)`.
    pub clamp_angle: f32,
    /// Degrees, at least 1.
    pub cull_angle: f32,
    pub pass: DecalPass,
    /// Option `specular` is `modulate`.
    pub specular_modulate: bool,
    pub specular_multiplier: f32,
    /// Option `bump_mapping` is exactly `standard`.
    pub bump_modulate: bool,
    /// The base map has sequences.
    pub has_sprite: bool,
    /// Option `blend_mode` is additive, `add_src_times_srcalpha` or
    /// `add_src_times_dstalpha`.
    pub additive: bool,
    /// The width over height of the base map's first image, whichever sprite is
    /// drawn (H3 Sapien 0x1405C8480, ODST 0x140651200, Reach 0x14064EE25); 1 when
    /// it can't be read.
    pub bitmap_aspect: f32,
    /// The embedded render method's definition and option names, by
    /// category, for the shader.
    pub render_method_definition: String,
    pub options: Vec<(String, String)>,
    bitmap: Option<Arc<BitmapHeader>>,
    pub(super) depth_bias: f32,
}

/// A `decal_system` tag as the bake and the mesh read it.
#[derive(Debug, Clone, Default)]
pub struct DecalSystemDefinition {
    pub flags: DecalSystemFlags,
    pub max_overlapping: i32,
    pub overlapping_threshold: f32,
    /// `next decal chain`: what stands in for this one where too many would
    /// overlap, how many near ones that takes, and how near.
    pub next_chain: Option<TagReference>,
    pub chain_upgrade_threshold: i32,
    pub chain_checking_radius: f32,
    /// `distance fade range`, `(0, 0)` → `(10, 15)` (1-h3 §11 row 12).
    pub distance_fade_range: (f32, f32),
    pub decals: Vec<DecalDefinition>,
    /// The largest decal radius (`runtime max radius`).
    pub runtime_max_radius: f32,
    pub sprite_bounds: (i16, i16),
}

impl RuntimeTag for DecalSystemDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        Ok(decal_system_definition(cx, &tag.root()))
    }

    fn heap_bytes(&self) -> usize {
        self.decals.capacity() * size_of::<DecalDefinition>()
            + self.decals.iter().map(|decal| {
                decal.name.capacity() + decal.render_method_definition.capacity()
                    + decal.options.capacity() * size_of::<(String, String)>()
                    + decal.options.iter().map(|(category, option)| category.capacity() + option.capacity()).sum::<usize>()
            }).sum::<usize>()
    }
}

fn decal_definition(cx: &BuildContext<'_>, e: &TagStruct<'_>, index: usize) -> DecalDefinition {
    let bounds = |name: &str| {
        let b = e.read_real_bounds(name);
        let (lo, hi) = (b.lower, b.upper.max(b.lower));
        if hi <= 0.0 { None } else { Some((lo, hi)) }
    };
    let radius = bounds("radius").unwrap_or((0.1, 0.1));
    let cull_angle = e.read_real("cull angle").unwrap_or(90.0).max(1.0);
    let clamp_angle = e.read_real("clamp angle").unwrap_or(75.0).min(89.0).min(cull_angle);
    let mut out = DecalDefinition {
        name: e.read_string_id("decal name").unwrap_or_default(),
        radius,
        decay: bounds("decay time").unwrap_or((SHORTEST_LIFE, SHORTEST_LIFE)),
        lifespan: bounds("lifespan").unwrap_or((SHORTEST_LIFE, SHORTEST_LIFE)),
        clamp_angle,
        cull_angle,
        bitmap_aspect: 1.0,
        ..DecalDefinition::default()
    };
    match cx.game() {
        Some(GameId::Halo4 | GameId::Halo2Amp) => {
            out.depth_bias = e.read_real("depth bias").unwrap_or(0.0).max(0.001);
            out.pass = if e.read_int_any("flags").unwrap_or(0) & 1 != 0 { DecalPass::PostStaticLighting } else { DecalPass::PostAlbedo };
            let place = MethodPlace::Embedded(format!("decals[{index}]/actual material?").into());
            if let Some(material) = cx.noted(cx.runtime::<FinishedMaterial>(cx.key(), &place)) {
                out.bitmap = material.parameters.iter().find_map(|p| p.bitmap.as_ref()).and_then(|bitmap| decal_bitmap(cx, bitmap));
            }
        }
        Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) => {
            let place = MethodPlace::Embedded(format!("decals[{index}]/actual shader?").into());
            let Some(method) = cx.noted(cx.runtime::<FinishedRenderMethod>(cx.key(), &place)) else { return out };
            out.render_method_definition.clone_from(&method.method.definition_path);
            out.options = method.options.iter().map(|(category, option)| (category.to_string(), option.to_string())).collect();
            out.pass = if method.decal == Some(DecalKind::PostLighting) { DecalPass::PostStaticLighting } else { DecalPass::PostAlbedo };
            out.bump_modulate = method.option("bump_mapping") == Some("standard");
            out.additive = matches!(method.option("blend_mode"), Some("additive" | "add_src_times_srcalpha" | "add_src_times_dstalpha"));
            out.specular_modulate = method.option("specular") == Some("modulate");
            if out.specular_modulate
                && let Some(Gen3Value::Floats(value)) = method.parameter("specular_multiplier").map(|p| &p.value)
            {
                out.specular_multiplier = value[0].clamp(0.0, 1.0);
            }
            if cx.game() == Some(GameId::HaloReach) {
                super::structure_runtime_decals_reach::reach_decal_specular_writes(&mut out);
            }
            out.bitmap = ["alpha_map", "base_map"].iter().filter_map(|name| method.parameter(name)?.bitmap.as_ref()).find_map(|bitmap| decal_bitmap(cx, bitmap));
        }
        Some(GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => {}
    }
    if let Some(bitmap) = &out.bitmap {
        out.bitmap_aspect = bitmap.images.first().map_or(1.0, |image| aspect(image.width, image.height));
        out.has_sprite = !bitmap.manual_sequences.is_empty() || !bitmap.sequences.is_empty();
    }
    out
}

fn decal_bitmap(cx: &BuildContext<'_>, bitmap: &MethodBitmap) -> Option<Arc<BitmapHeader>> {
    let BitmapUse::Tag(key) = &bitmap.bitmap else { return None };
    cx.noted(cx.runtime::<BitmapHeader>(key, &()))
}

fn aspect(width: u16, height: u16) -> f32 {
    if width == 0 || height == 0 { 1.0 } else { f32::from(width) / f32::from(height) }
}

fn decal_system_definition(cx: &BuildContext<'_>, root: &TagStruct<'_>) -> DecalSystemDefinition {
    let names: Vec<String> = root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n).collect();
    let has = |prefix: &str| names.iter().any(|n| n.starts_with(prefix));
    let halo4 = matches!(cx.game(), Some(GameId::Halo4 | GameId::Halo2Amp));
    let bits = root.read_int_any("flags").unwrap_or(0);
    let flags = DecalSystemFlags {
        random_rotation: if halo4 { bits & 1 != 0 } else { has("random rotation") },
        random_u_mirror: has("random u mirror"),
        random_v_mirror: has("random v mirror"),
        force_quad: has("force quad"),
        force_planar: if halo4 { bits & 2 != 0 } else { has("force planar") },
        restrict_to_single_material: has("restrict to single material"),
        use_primary_collision_only: has("use primary collision only"),
        no_structure_collision: has("don't collide with structure"),
        no_instance_collision: has("don't collide with instances"),
        relative_overlapping_radius: has("using relative overlapping radius"),
        draws_only_in_vision_mode: has("draws only in vision mode"),
        respects_negative_scale: ["horizontal", "vertical"].map(|axis| has(&format!("respects negative {axis} scale"))),
    };
    let fade = root.read_real_bounds("distance fade range");
    let distance_fade_range = if fade.lower == 0.0 && fade.upper == 0.0 { (10.0, 15.0) } else { (fade.lower, fade.upper) };
    let decals: Vec<DecalDefinition> = root
        .field("decals")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().enumerate().map(|(i, e)| decal_definition(cx, &e, i)).collect())
        .unwrap_or_default();
    let runtime_max_radius = decals.iter().map(|d| d.radius.1 * d.bitmap_aspect.max(1.0)).fold(0.0f32, f32::max);
    let sprite_bounds = root.read_short_bounds("random sprite index bounds");
    DecalSystemDefinition {
        flags,
        max_overlapping: root.read_int_any("max overlapping").unwrap_or(0) as i32,
        overlapping_threshold: root.read_real("overlapping threshold").unwrap_or(0.0),
        next_chain: reference(*root, "next decal chain"),
        chain_upgrade_threshold: root.read_int_any("chain upgrade threshold").unwrap_or(0) as i32,
        chain_checking_radius: root.read_real("chain upgrade checking radius").unwrap_or(0.0),
        distance_fade_range,
        decals,
        runtime_max_radius,
        sprite_bounds: (sprite_bounds.lower, sprite_bounds.upper),
    }
}

// ---------------------------------------------------------------- the mesh

/// A decal vertex: position (world), the decal UV (the shader discards
/// outside the unit square), and the tangent frame
/// (`rasterizer_vertex_world`, 1-h3 E.1.4).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecalVertex {
    pub position: RealPoint3d,
    pub texcoord: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub binormal: [f32; 3],
}

/// The decals and cluster memberships in the order of submission (ODST 0x1404461C0).
#[derive(Debug, Clone, Default)]
pub struct PlacedDecals {
    pub systems: Vec<(TagReference, Option<Arc<DecalSystemDefinition>>)>,
    pub meshes: Vec<DecalMesh>,
    pub clusters: Vec<(ClusterReference, Vec<u32>)>,
}

/// One piece in its own coordinate space; the center is in world space.
#[derive(Debug, Clone)]
pub struct DecalMesh {
    pub scenario_decal: u32,
    pub system: u16,
    pub decal: u16,
    pub cluster: ClusterReference,
    pub instance: Option<u16>,
    pub vertices: Vec<DecalVertex>,
    pub indices: Vec<u16>,
    pub sprite: DecalSprite,
    pub texture_scale: [f32; 2],
    pub radius: f32,
    pub extents: [f32; 2],
    pub center: [f32; 3],
    pub pass: DecalPass,
    pub specular: f32,
    pub floating: bool,
}

/// What a system further lies on, about its first hit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SecondaryReach {
    /// The hits in a cylinder that stands along the projection's `up`, not along
    /// the cast (H3 Sapien 0x1406A46A0, ODST 0x1407166B0 read that row).
    Cylinder,
    /// The structure hit in the sphere of the system's radius, and what a cast at
    /// each instance hits that touches the box around it (Reach Sapien
    /// 0x1404FAF30, 0x14078F2F0).
    Sphere,
}

impl SecondaryReach {
    /// Whether what the second cast hit counts. Offsets are from the first hit.
    fn holds(self, offset: [f32; 3], up: [f32; 3], radius: f32) -> bool {
        match self {
            Self::Cylinder => in_cylinder(offset, up, radius, 0.0),
            Self::Sphere => dot(offset, offset) <= radius * radius,
        }
    }

    /// Whether an instance whose sphere of radius `size` is centered there is
    /// cast at.
    fn meets(self, offset: [f32; 3], size: f32, up: [f32; 3], radius: f32) -> bool {
        match self {
            Self::Cylinder => in_cylinder(offset, up, radius, size),
            Self::Sphere => {
                let outside = offset.map(|axis| (axis.abs() - radius).max(0.0));
                dot(outside, outside) <= size * size
            }
        }
    }
}

/// Which way the cast at an instance leans: towards its center, and along the
/// normal by the radius (H3 Sapien 0x14043BDFD, ODST 0x140441ABD, Reach
/// 0x1404FB3E8). The games mean to take out the part along the cast, whose
/// length is the radius, and divide by that length once instead of twice.
fn instance_lean(offset: [f32; 3], normal: [f32; 3], radius: f32) -> [f32; 3] {
    unit_or_unchanged(plus_scaled(offset, normal, radius * dot(offset, normal)))
}

fn in_cylinder(offset: [f32; 3], axis: [f32; 3], radius: f32, padding: f32) -> bool {
    let along = dot(offset, axis);
    let lateral = plus_scaled(offset, axis, -along);
    along.abs() <= radius * 0.5 + padding && dot(lateral, lateral) <= (radius + padding).powi(2)
}

/// How a game lays decals down.
#[derive(Clone, Copy)]
pub(super) struct DecalLimits {
    vertices: usize,
    indices: usize,
    clusters: usize,
    reject_system: bool,
    secondary: SecondaryReach,
    /// The placed systems stand together, so `max overlapping` counts them (H3
    /// Sapien 0x14043B5A0, ODST 0x140441260). Reach's bake deletes each once it
    /// is copied (0x1404F9250): none ever meets another.
    placed_overlap: bool,
    /// A placed decal's scale is its size (Reach Sapien 0x1408AD440). Halo 3 and
    /// ODST place a decal by its rotation and position and never read its scale
    /// (H3 Sapien 0x14043ED70, ODST 0x140444A20).
    scale_is_size: bool,
}

impl DecalLimits {
    const HALO3: Self = Self { vertices: 5120, indices: 7168, clusters: 6, reject_system: true, ..Self::ODST };
    const ODST: Self = Self {
        vertices: 1024, indices: 1024, clusters: 4, reject_system: true,
        secondary: SecondaryReach::Cylinder, placed_overlap: true, scale_is_size: false,
    };
    pub(super) const REACH: Self = Self {
        vertices: 1024, indices: usize::MAX, clusters: 4, reject_system: false,
        secondary: SecondaryReach::Sphere, placed_overlap: false, scale_is_size: true,
    };
    const PIECES: usize = 16;

    fn permits(self, vertices: usize, indices: usize) -> bool {
        vertices < self.vertices && indices < self.indices
    }

    /// Half the width and height of a placed decal of radius `rolled`, whose
    /// picture has `aspect`.
    fn placed_extents(self, flags: DecalSystemFlags, scale: (f32, f32), rolled: f32, aspect: f32) -> [f32; 2] {
        let [width, height] = if self.scale_is_size {
            let size = |scale: f32, keeps_sign: bool| {
                if scale.abs() < LEAST_SIZE {
                    rolled
                } else if keeps_sign {
                    scale
                } else {
                    scale.abs()
                }
            };
            let [across, up] = flags.respects_negative_scale;
            [size(scale.0, across), size(scale.1, up)]
        } else {
            [rolled; 2]
        };
        [width * aspect, height]
    }
}

/// A projection: forward, left, up, position and scale (a `real_matrix4x3`).
#[derive(Debug, Clone, Copy)]
struct Projection {
    forward: [f32; 3],
    left: [f32; 3],
    up: [f32; 3],
    position: [f32; 3],
    scale: f32,
}

impl Projection {
    /// A world point in the projection's space (`matrix4x3_inverse_transform_point`).
    fn inverse_point(&self, p: [f32; 3]) -> [f32; 3] {
        let d = [p[0] - self.position[0], p[1] - self.position[1], p[2] - self.position[2]];
        let inv = if self.scale != 0.0 { 1.0 / self.scale } else { 1.0 };
        [dot(d, self.forward) * inv, dot(d, self.left) * inv, dot(d, self.up) * inv]
    }

    fn point(&self, l: [f32; 3]) -> [f32; 3] {
        let s = self.scale;
        [0, 1, 2].map(|k| self.position[k] + s * (l[0] * self.forward[k] + l[1] * self.left[k] + l[2] * self.up[k]))
    }
}

/// A neighbouring surface the walk reached: the surface, the plane it lies
/// on, the walk's origin and axis there.
#[derive(Debug, Clone, Copy)]
struct Fold {
    bsp: BspIndex,
    surface: u32,
    normal: [f32; 3],
    origin: [f32; 3],
    axis: [f32; 3],
}

/// `s_decal_projection_builder::build_projection` (Ares `decals.cpp:1906`,
/// `0x18039E510`): `None` when the surface faces away past the cull angle;
/// the projection folded about the shared edge past the clamp angle.
fn build_projection(mut m: Projection, fold: &Fold, cull_cos: f32, clamp_cos: f32, left_handed: bool) -> Option<Projection> {
    let facing = dot(m.forward, fold.normal);
    if -facing < cull_cos {
        return None;
    }
    if left_handed {
        m.left = unit_or_unchanged(cross(m.forward, m.up));
        m.up = cross(m.left, m.forward);
    } else {
        m.left = unit_or_unchanged(cross(m.up, m.forward));
        m.up = cross(m.forward, m.left);
    }
    if -facing < clamp_cos {
        let along = dot(m.forward, fold.axis);
        let mut new_forward = [0, 1, 2].map(|k| fold.axis[k] * along - fold.normal[k] * clamp_cos);
        let n_cross_axis = cross(fold.normal, fold.axis);
        let rotation_sign = if dot(m.forward, n_cross_axis) >= 0.0 { 1.0 } else { -1.0 };
        let last = rotation_sign * (1.0 - dot(new_forward, new_forward).clamp(0.0, 1.0)).sqrt();
        new_forward = [0, 1, 2].map(|k| new_forward[k] + n_cross_axis[k] * last);
        let old = cross(fold.axis, m.forward);
        let new = cross(fold.axis, new_forward);
        let old_len = dot(old, old);
        let fold_cos = if old_len > 0.0 { dot(old, new) / old_len } else { 1.0 };
        let fold_sin = -rotation_sign * (1.0 - (fold_cos * fold_cos).clamp(0.0, 1.0)).sqrt();
        let rel = [0, 1, 2].map(|k| m.position[k] - fold.origin[k]);
        let moved = rotate_about_by_matrix(rel, fold.axis, fold_sin, fold_cos);
        m.position = [0, 1, 2].map(|k| moved[k] + fold.origin[k]);
        m.forward = rotate_about_by_matrix(m.forward, fold.axis, fold_sin, fold_cos);
        m.left = rotate_about_by_matrix(m.left, fold.axis, fold_sin, fold_cos);
        m.up = rotate_about_by_matrix(m.up, fold.axis, fold_sin, fold_cos);
        // Renormalized (the builder's needs-renormalize flag is set at init).
        m.forward = unit_or_unchanged(m.forward);
        m.left = unit_or_unchanged(cross(m.up, m.forward));
        m.up = unit_or_unchanged(cross(m.forward, m.left));
        if left_handed {
            m.left = [-m.left[0], -m.left[1], -m.left[2]];
        }
    }
    Some(m)
}

/// `line_segment_intersects_unit_texture_tile` (Ares `decals.cpp:3918`).
pub fn segment_crosses_unit_tile(a: [f32; 2], b: [f32; 2]) -> bool {
    let s = [a[0] - 0.5, a[1] - 0.5];
    let e = [b[0] - 0.5, b[1] - 0.5];
    let d = [e[0] - s[0], e[1] - s[1]];
    let mut t = 0.0;
    if d[0] * d[0] + d[1] * d[1] > 0.0 {
        t = if d[1] * d[0] >= 0.0 { -(s[1] + s[0]) / (d[1] + d[0]) } else { -(s[1] - s[0]) / (d[1] - d[0]) };
    }
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let c = [(1.0 - t) * s[0] + t * e[0], (1.0 - t) * s[1] + t * e[1]];
    c[0].abs().max(c[1].abs()) < 0.5
}

/// The decalable test of a collision surface (Ares `decals.cpp:1323`): not
/// two-sided, invisible, breakable, invalid or conveyor, and with a material.
pub fn decalable_surface(s: &CollisionSurface) -> bool {
    s.flags & 0x3B == 0 && s.material != -1
}

/// A surface's plane normal, flipped when it faces the plane's back
/// (`bsp3d_get_plane_from_designator`).
fn surface_normal(model: &CollisionBspModel, s: u32) -> Option<([f32; 3], f32)> {
    let surface = model.surfaces.get(s as usize)?;
    let plane = model.planes.get(surface.plane_index() as usize)?;
    let k = if surface.faces_back() { -1.0 } else { 1.0 };
    Some(([plane.i * k, plane.j * k, plane.k * k], plane.d * k))
}

/// One edge of a surface's ring: the vertex it starts at and the surface on
/// its other side (`c_collision_surface_edge_iterator`, Ares `decals.cpp:1662`).
struct SurfaceEdge {
    index: u32,
    vertex: u32,
    opposite: i32,
}

fn surface_ring(model: &CollisionBspModel, s: u32) -> Vec<SurfaceEdge> {
    let mut out = Vec::new();
    let Some(surface) = model.surfaces.get(s as usize) else { return out };
    let first = surface.first_edge;
    let mut e = first;
    for _ in 0..1024 {
        let Some(edge) = model.edges.get(e as usize) else { return Vec::new() };
        let reversed = edge.right_surface == s as i32;
        if !reversed && edge.left_surface != s as i32 {
            return Vec::new();
        }
        let (vertex, opposite, next) =
            if reversed { (edge.end_vertex, edge.left_surface, edge.reverse_edge) } else { (edge.start_vertex, edge.right_surface, edge.forward_edge) };
        out.push(SurfaceEdge { index: e, vertex, opposite });
        if next == first {
            return out;
        }
        e = next;
    }
    Vec::new()
}

/// How far behind its place a decal's cast starts.
pub(crate) const DECAL_CAST_BACK: f32 = 0.01;

/// The primary collision of a decal (`c_decal_system::collide`, Ares
/// `decals.cpp:2763`): structure and instances (unless the system drops
/// one), front faces, invisible surfaces ignored; the hit must be on a
/// decalable surface, and an instance's definition must have no render BSP.
fn primary_collision(level: &Level, flags: DecalSystemFlags, origin: [f32; 3], forward: [f32; 3]) -> Option<Hit> {
    let [x, y, z] = std::array::from_fn(|axis| origin[axis] - DECAL_CAST_BACK * forward[axis]);
    let start = RealPoint3d { x, y, z };
    let v = RealVector3d { i: forward[0], j: forward[1], k: forward[2] };
    let test = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let mut best: Option<Hit> = None;
    let mut best_t = 1.0f32;
    for (index, b) in level.collision.bsps.iter().filter(|(index, _)| level.active.contains(*index)) {
        if !flags.no_structure_collision
            && let Some(h) = b.structure_test_vector(start, v, best_t, test)
            && best.is_none_or(|x| h.t < x.t)
        {
            best_t = h.t;
            best = Some(Hit { bsp: *index, leaf: Some(h.leaf), instance: None, surface: h.surface, t: h.t, point: [h.point.x, h.point.y, h.point.z] });
        }
        if !flags.no_instance_collision
            && let Some(h) = b.instances.test_vector(start, v, best_t, test)
            && best.is_none_or(|x| h.local.t < x.t)
        {
            best_t = h.local.t;
            best = Some(Hit { bsp: *index, leaf: None, instance: Some(h.instance), surface: h.local.surface, t: h.local.t, point: [h.point.x, h.point.y, h.point.z] });
        }
    }
    let hit = best?;
    let (model, _) = collision_model(level, &hit)?;
    decalable_surface(model.surfaces.get(hit.surface as usize)?).then_some(hit)
}

fn collision_model<'a>(level: &'a Level, hit: &Hit) -> Option<(&'a CollisionBspModel, Option<RealMatrix4x3>)> {
    let bsp = level.collision.bsp(hit.bsp)?;
    match hit.instance {
        None => Some((&bsp.structure, None)),
        Some(i) => {
            let at = bsp.instances.instances.binary_search_by_key(&i, |instance| instance.instance).ok()?;
            let inst = &bsp.instances.instances[at];
            if level.bsp(hit.bsp).and_then(|s| s.structure.definitions.get(inst.definition as usize)).is_some_and(|d| d.has_render_bsp) {
                return None;
            }
            Some((bsp.instances.definitions.get(inst.definition as usize)?.as_ref()?, Some(inst.transform)))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Hit {
    bsp: BspIndex,
    leaf: Option<u32>,
    instance: Option<u16>,
    surface: u32,
    t: f32,
    point: [f32; 3],
}

#[derive(Clone, Copy)]
struct DecalReceiver<'a> {
    model: &'a CollisionBspModel,
    materials: &'a [CollisionMaterialInfo],
    /// Structure only. Instances follow their own collision BSP's edges.
    seam_edges: Option<&'a CollisionSeamEdges>,
}

impl DecalReceiver<'_> {
    fn material(&self, index: i16) -> Option<&CollisionMaterialInfo> {
        self.materials.get(usize::try_from(index).ok()?)
    }
}

type CollisionVertex = (BspIndex, u32);

/// One decal's mesh fragment over the hit's surface and its neighbours
/// (`c_decal::build_mesh_fragment` `0x18039CCC0` and
/// `build_mesh_fragment_recursive` `0x18039C2D0`), in the space of the
/// collision model hit (an instance's own space); then welded and given a tangent frame.
#[allow(clippy::too_many_arguments)]
fn build_mesh(
    level: &Level,
    system: &DecalSystemDefinition,
    decal: &DecalDefinition,
    hit: &Hit,
    projection: Projection,
    texture_scale: [f32; 2],
    left_handed: bool,
    primary: bool,
    allow_quad: bool,
    limits: DecalLimits,
) -> Option<(Vec<DecalVertex>, Vec<u16>, bool)> {
    let (model, transform) = collision_model(level, hit)?;
    let structure = level.bsp(hit.bsp).map(|bsp| &bsp.structure);
    let initial_receiver = DecalReceiver {
        model,
        materials: structure.map_or(&[][..], |bsp| bsp.collision_materials.as_slice()),
        seam_edges: structure.filter(|_| hit.instance.is_none()).map(|bsp| &bsp.parts.visibility.collision_seam_edges),
    };
    let receiver_for = |bsp| {
        if bsp == hit.bsp {
            return Some(initial_receiver);
        }
        if !level.active.contains(bsp) {
            return None;
        }
        let structure = &level.bsp(bsp)?.structure;
        Some(DecalReceiver {
            model: &level.collision.bsp(bsp)?.structure,
            materials: &structure.collision_materials,
            seam_edges: Some(&structure.parts.visibility.collision_seam_edges),
        })
    };
    // The projection, origin and normal in the model's space.
    let mut desired = projection;
    let mut origin = hit.point;
    if let Some(t) = &transform {
        let (o, _) = to_local(t, origin, [0.0; 3]);
        origin = [o.x, o.y, o.z];
        let (pos, fwd) = to_local(t, desired.position, desired.forward);
        let (_, up) = to_local(t, desired.position, desired.up);
        desired.position = [pos.x, pos.y, pos.z];
        desired.forward = unit_or_unchanged([fwd.i, fwd.j, fwd.k]);
        desired.up = unit_or_unchanged([up.i, up.j, up.k]);
        desired.left = unit_or_unchanged(cross(desired.up, desired.forward));
        desired.scale = 1.0 / t.scale;
    }
    let (normal, d) = surface_normal(model, hit.surface)?;
    let mut axis = unit_or_unchanged(cross(desired.forward, normal));
    if !axis.iter().all(|v| v.is_finite()) || dot(axis, axis) < 0.5 {
        axis = unit_or_unchanged(cross(desired.up, normal));
    }
    let cull_cos = decal.cull_angle.to_radians().cos();
    let clamp_cos = decal.clamp_angle.to_radians().cos();
    let first = Fold { bsp: hit.bsp, surface: hit.surface, normal, origin, axis };
    let first_projection = build_projection(desired, &first, cull_cos, clamp_cos, left_handed)?;

    // The walk: (fold, its projection), growing as edges cross the tile.
    let mut work: Vec<(Fold, Projection)> = vec![(first, first_projection)];
    let mut vertices: Vec<(CollisionVertex, DecalVertex)> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let mut can_be_quad = allow_quad;
    let mut k = 0;
    if !system.flags.force_quad {
        while k < work.len() {
            let (fold, proj) = work[k];
            k += 1;
            let receiver = receiver_for(fold.bsp)?;
            let ring = surface_ring(receiver.model, fold.surface);
            if ring.len() < 3 {
                continue;
            }
            let start = vertices.len();
            if start + ring.len() > usize::from(u16::MAX) {
                return None;
            }
            for edge in &ring {
                let p = receiver.model.vertices.get(edge.vertex as usize)?;
                let tp = proj.inverse_point([p.x, p.y, p.z]);
                let texcoord = [tp[1] / (2.0 * texture_scale[0]) + 0.5, tp[2] / (2.0 * texture_scale[1]) + 0.5];
                vertices.push(((fold.bsp, edge.vertex), DecalVertex { position: *p, texcoord, normal: fold.normal, binormal: proj.up, ..DecalVertex::default() }));
            }
            // A secondary receiver is only useful if this polygon reaches the tile.
            if !primary && !polygon_reaches_tile(&vertices[start..]) {
                vertices.truncate(start);
                continue;
            }
            // The polygon's strip: v0, v0, v1, v(n−1), v2, v(n−2), …, last, last.
            let n = ring.len();
            indices.push(start as u16);
            indices.push(start as u16);
            for i in 1..n {
                let j = if i & 1 != 0 { (i + 1) >> 1 } else { n - (i >> 1) };
                indices.push((start + j) as u16);
            }
            if let Some(&last) = indices.last() {
                indices.push(last);
            }
            // Edges whose UV segment crosses the tile reach the neighbour.
            for (e, edge) in ring.iter().enumerate() {
                let a = vertices[start + e].1;
                let b = vertices[start + (e + 1) % n].1;
                if !segment_crosses_unit_tile(a.texcoord, b.texcoord) {
                    continue;
                }
                can_be_quad = false;
                let Some(next) = opposing_fold(receiver, &fold, edge, [a.position, b.position], system.flags, &level.seams, receiver_for) else {
                    continue;
                };
                if work.iter().any(|(f, _)| (f.bsp, f.surface) == (next.bsp, next.surface)) {
                    continue;
                }
                if let Some(p) = build_projection(proj, &next, cull_cos, clamp_cos, left_handed) {
                    work.push((next, p));
                }
            }
            if !can_be_quad && indices.len() >= limits.indices {
                return None;
            }
        }
    }
    if can_be_quad && (system.flags.force_quad || !vertices.is_empty()) {
        // `build_floating_quad`: the four corners on the hit plane, 0.001
        // above it.
        let mut out = Vec::with_capacity(4);
        for i in 0..4u32 {
            let texcoord = [(i / 2) as f32, (i % 2) as f32];
            let tp = [0.0, 2.0 * texture_scale[0] * (texcoord[0] - 0.5), 2.0 * texture_scale[1] * (texcoord[1] - 0.5)];
            let mut p = first_projection.point(tp);
            let denom = dot(normal, first_projection.forward);
            let t = if denom != 0.0 { (d - dot(normal, p)) / denom } else { 0.0 };
            p = [0, 1, 2].map(|k| p[k] + first_projection.forward[k] * t + normal[k] * 0.001);
            out.push(tangent_frame(DecalVertex { position: arr_point(p), texcoord, normal, binormal: first_projection.up, ..DecalVertex::default() }));
        }
        return Some((out, vec![0, 1, 2, 3], true));
    }
    // The weld uses collision vertex identity within a BSP: vertices with
    // UVs within 0.02 merge, their normals and binormals averaged.
    let mut welded: Vec<DecalVertex> = Vec::new();
    let mut by_vertex = HashMap::<CollisionVertex, Vec<usize>>::new();
    let mut remap = Vec::with_capacity(vertices.len());
    for (v, dv) in &vertices {
        let candidates = by_vertex.entry(*v).or_default();
        let found = candidates.iter().copied().find(|&index| {
            let x = &welded[index];
            (x.texcoord[0] - dv.texcoord[0]).abs() < 0.02 && (x.texcoord[1] - dv.texcoord[1]).abs() < 0.02
        });
        match found {
            Some(i) => {
                let x = &mut welded[i];
                for k in 0..3 {
                    x.normal[k] += dv.normal[k];
                    x.binormal[k] += dv.binormal[k];
                }
                remap.push(i as u16);
            }
            None => {
                remap.push(welded.len() as u16);
                candidates.push(welded.len());
                welded.push(*dv);
            }
        }
        if welded.len() >= limits.vertices {
            return None;
        }
    }
    let out = welded
        .into_iter()
        .map(|mut v| {
            v.normal = unit_or_unchanged(v.normal);
            v.binormal = unit_or_unchanged(v.binormal);
            tangent_frame(v)
        })
        .collect();
    let indices = indices.into_iter().map(|i| remap[i as usize]).collect();
    Some((out, indices, false))
}

fn polygon_reaches_tile(ring: &[(CollisionVertex, DecalVertex)]) -> bool {
    let mut above = false;
    let mut below = false;
    for i in 0..ring.len() {
        let [u, v] = ring[i].1.texcoord;
        let next = ring[(i + 1) % ring.len()].1.texcoord;
        if segment_crosses_unit_tile([u, v], next) {
            return true;
        }
        let side = (next[0] - u) * (0.5 - v) - (next[1] - v) * (0.5 - u);
        above |= side > 0.0;
        below |= side < 0.0;
    }
    !(above && below)
}

fn arr_point(p: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: p[0], y: p[1], z: p[2] }
}

/// The tangent frame from the normal and the projection's up
/// (`build_tangent_frame`, Ares `decals.cpp:3398`): tangent = normal ×
/// binormal, binormal = tangent × normal.
fn tangent_frame(mut v: DecalVertex) -> DecalVertex {
    v.tangent = unit_or_unchanged(cross(v.normal, v.binormal));
    v.binormal = unit_or_unchanged(cross(v.tangent, v.normal));
    v
}

/// The surface across an edge, when the walk may go there
/// (`get_opposing_surface_fold`). At a seam material, use the mapped
/// partner edge's first non-seam surface, testing left before right.
fn opposing_fold<'a>(
    receiver: DecalReceiver<'a>,
    fold: &Fold,
    edge: &SurfaceEdge,
    [start, end]: [RealPoint3d; 2],
    flags: DecalSystemFlags,
    seams: &SeamMap,
    receiver_for: impl Fn(BspIndex) -> Option<DecalReceiver<'a>>,
) -> Option<Fold> {
    let mut bsp = fold.bsp;
    let mut opposite = u32::try_from(edge.opposite).ok()?;
    let mut next = receiver;
    let mut s = receiver.model.surfaces.get(opposite as usize)?;
    if s.material == -1 {
        return None;
    }
    if let Some(source) = receiver.seam_edges
        && receiver.material(s.material).is_some_and(|material| material.seam_mapping.is_some())
    {
        let (other, mapped_edge) = seams.connected_collision_edge(bsp, edge.index, source, |bsp| receiver_for(bsp)?.seam_edges)?;
        bsp = other;
        next = receiver_for(bsp)?;
        let edge = next.model.edges.get(mapped_edge)?;
        (opposite, s) = [edge.left_surface, edge.right_surface].into_iter().find_map(|surface| {
            let surface = u32::try_from(surface).ok()?;
            let s = next.model.surfaces.get(surface as usize)?;
            next.material(s.material)?.seam_mapping.is_none().then_some((surface, s))
        })?;
    }
    if !decalable_surface(s) {
        return None;
    }
    if flags.restrict_to_single_material {
        let material = receiver.model.surfaces.get(fold.surface as usize)?.material;
        if next.material(s.material).map(|m| m.runtime_global_material) != receiver.material(material).map(|m| m.runtime_global_material) {
            return None;
        }
    }
    let (normal, _) = surface_normal(next.model, opposite)?;
    if flags.force_planar && (0..3).any(|k| (normal[k] - fold.normal[k]).abs() >= 0.0001) {
        return None;
    }
    let a = [start.x, start.y, start.z];
    let axis = unit_or_unchanged([end.x - start.x, end.y - start.y, end.z - start.z]);
    Some(Fold { bsp, surface: opposite, normal, origin: a, axis })
}

/// Load each referenced system once, then project the scenario decals onto collision.
pub fn decals_place(level: &Level, tags: &Tags, threads: usize) -> Result<PlacedDecals, LevelError> {
    let mut out = PlacedDecals::default();
    let mut candidates = Vec::new();
    let mut numbers = HashMap::new();
    if !matches!(level.scenario.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
        return Ok(out);
    }
    for decal in level.scenario.decals.iter() {
        if tags.is_cancelled() {
            return Err(LevelError::Cancelled);
        }
        let Some(tag) = &decal.definition else { continue };
        let key = tag.path.to_ascii_lowercase();
        if let std::collections::hash_map::Entry::Vacant(entry) = numbers.entry(key) {
            let Ok(index) = u16::try_from(out.systems.len()) else {
                tags.note("too many distinct decal systems");
                break;
            };
            entry.insert(index);
            let system = tags.noted(tags.runtime::<DecalSystemDefinition>(tag, &()));
            out.systems.push((tag.clone(), system));
        }
    }

    let limits = match level.scenario.game {
        GameId::Halo3 => Some(DecalLimits::HALO3),
        GameId::Halo3Odst => Some(DecalLimits::ODST),
        GameId::HaloReach => Some(DecalLimits::REACH),
        GameId::Halo4 | GameId::Halo2Amp => {
            candidates.extend(super::structure_runtime_decals_halo4::place(level, tags, threads, &numbers, &out.systems).into_iter().map(|mesh| {
                let cluster = mesh.cluster;
                (mesh, cluster)
            }));
            None
        }
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    };
    if let Some(limits) = limits {
        let jobs: Vec<_> = level.active.iter().flat_map(|bsp| structure_bsp_build_runtime_decals(level, bsp)).collect();
        let built = par_map(&jobs, threads, |rd| {
            if tags.is_cancelled() {
                return None;
            }
            let index = *numbers.get(&rd.definition.path.to_ascii_lowercase())?;
            let system = out.systems[usize::from(index)].1.as_deref()?;
            decal_meshes(level, system, index, rd, limits)
        });
        let mut overlaps = HashMap::<(u16, [i32; 3]), Vec<[f32; 3]>>::new();
        for (index, center, cluster, meshes) in built.into_iter().flatten() {
            let Some(system) = out.systems[usize::from(index)].1.as_deref() else { continue };
            let reach = 2.0 * system.runtime_max_radius - system.overlapping_threshold;
            if limits.placed_overlap && system.max_overlapping > 0 && reach.is_finite() && reach > 0.0
                && !admit_overlap(&mut overlaps, index, center, reach, system.max_overlapping as usize)
            {
                continue;
            }
            candidates.extend(meshes.into_iter().map(|mesh| (mesh, cluster)));
        }
    }
    if tags.is_cancelled() {
        return Err(LevelError::Cancelled);
    }
    candidates.sort_by_key(|(mesh, _)| (mesh.cluster.bsp, mesh.cluster.cluster, mesh.scenario_decal, mesh.decal));
    let mut by_cluster = BTreeMap::<(BspIndex, u16), Vec<u32>>::new();
    let mut coverage = HashMap::new();
    for (i, (mesh, primary)) in candidates.into_iter().enumerate() {
        let clusters = match limits {
            Some(limits) => {
                let key = (mesh.scenario_decal, primary, mesh.center.map(f32::to_bits), mesh.radius.to_bits());
                coverage.entry(key).or_insert_with(|| decal_clusters(level, primary, mesh.center, mesh.radius, limits)).as_slice()
            }
            None => std::slice::from_ref(&primary),
        };
        for cluster in clusters {
            by_cluster.entry((cluster.bsp, cluster.cluster)).or_default().push(i as u32);
        }
        out.meshes.push(mesh);
    }
    out.clusters = by_cluster.into_iter().map(|((bsp, cluster), meshes)| (ClusterReference { bsp, cluster }, meshes)).collect();
    Ok(out)
}

/// The clusters a decal system is drawn with: those its sphere reaches from the
/// one it lies in.
pub(super) fn decal_clusters(level: &Level, primary: ClusterReference, center: [f32; 3], radius: f32, limits: DecalLimits) -> Vec<ClusterReference> {
    let mut clusters = structure_clusters_in_sphere(&level.portals, primary, arr_point(center), radius, limits.clusters);
    if !clusters.contains(&primary) {
        clusters.truncate(limits.clusters - 1);
        clusters.insert(0, primary);
    }
    clusters
}

fn admit_overlap(
    overlaps: &mut HashMap<(u16, [i32; 3]), Vec<[f32; 3]>>,
    system: u16,
    center: [f32; 3],
    reach: f32,
    maximum: usize,
) -> bool {
    let cell = center.map(|value| (value / reach).floor() as i32);
    let mut near = 0;
    for x in -1_i32..=1 {
        for y in -1_i32..=1 {
            for z in -1_i32..=1 {
                let Some(key) = cell[0].checked_add(x).zip(cell[1].checked_add(y)).zip(cell[2].checked_add(z)) else { continue };
                let ((x, y), z) = key;
                for other in overlaps.get(&(system, [x, y, z])).into_iter().flatten() {
                    let delta = std::array::from_fn(|axis| other[axis] - center[axis]);
                    near += usize::from(dot(delta, delta).sqrt() < reach);
                    if near >= maximum {
                        return false;
                    }
                }
            }
        }
    }
    overlaps.entry((system, cell)).or_default().push(center);
    true
}

impl DecalDefinition {
    pub(super) fn sprite(&self, sequence: usize, index: usize, manual: bool) -> DecalSprite {
        let full = DecalSprite { right: 1.0, bottom: 1.0, ..DecalSprite::default() };
        let Some(bitmap) = &self.bitmap else { return full };
        let sequences = if manual && !bitmap.manual_sequences.is_empty() { &bitmap.manual_sequences } else { &bitmap.sequences };
        let Some(sprite) = sequences.get(sequence).and_then(|sequence| sequence.sprites.get(index)) else { return full };
        if sprite.left == sprite.right || sprite.top == sprite.bottom {
            return full;
        }
        DecalSprite {
            bitmap_index: sprite.bitmap_index, left: sprite.left, right: sprite.right,
            top: sprite.top, bottom: sprite.bottom, registration: sprite.registration_point,
        }
    }

    /// Every sprite a roll can give.
    pub fn sprites(&self) -> Vec<DecalSprite> {
        let Some(bitmap) = self.bitmap.as_ref().filter(|_| self.has_sprite) else { return vec![self.sprite(0, 0, true)] };
        let sequences = if bitmap.manual_sequences.is_empty() { &bitmap.sequences } else { &bitmap.manual_sequences };
        sequences
            .iter()
            .enumerate()
            .flat_map(|(at, sequence)| (0..sequence.sprites.len().max(1)).map(move |index| self.sprite(at, index, true)))
            .collect()
    }

    pub(super) fn first_sequence_sprites(&self) -> usize {
        self.bitmap.as_ref().and_then(|bitmap| bitmap.sequences.first()).map_or(0, |sequence| sequence.sprites.len())
    }

    fn roll_sprite(&self, random: &mut Random) -> DecalSprite {
        let (sequence, index) = match &self.bitmap {
            Some(bitmap) if self.has_sprite => {
                // 0x14043B380 uses the upper bits for both draws, and prefers manual sequences.
                let sequences = if bitmap.manual_sequences.is_empty() { &bitmap.sequences } else { &bitmap.manual_sequences };
                let sequence = random.random_range(0, sequences.len().min(i16::MAX as usize) as i16) as usize;
                let count = sequences.get(sequence).map_or(0, |sequence| sequence.sprites.len()).min(i16::MAX as usize) as i16;
                (sequence, random.random_range(0, count) as usize)
            }
            Some(_) | None => (0, 0),
        };
        self.sprite(sequence, index, true)
    }
}

/// What one decal of a system draws as it is made.
#[derive(Debug, Clone, Copy)]
pub(super) struct DecalRoll {
    pub radius: f32,
    pub decay: f32,
    pub lifespan: f32,
    pub sprite: DecalSprite,
}

impl DecalDefinition {
    pub(super) fn roll(&self, random: &mut Random) -> DecalRoll {
        let radius = random.real_random_range(self.radius.0, self.radius.1);
        let decay = random.real_random_range(self.decay.0, self.decay.1);
        let lifespan = random.real_random_range(self.lifespan.0, self.lifespan.1);
        let sprite = self.roll_sprite(random);
        DecalRoll { radius, decay, lifespan, sprite }
    }
}

/// A decal system's projection onto what it hit first.
pub(super) struct DecalCast {
    projection: Projection,
    left_handed: bool,
    primary: Hit,
}

impl DecalCast {
    /// Along the unit vector `forward`, `up` roughly up. The turn and the
    /// mirrors are drawn before the cast, whether or not it hits.
    pub(super) fn new(level: &Level, flags: DecalSystemFlags, origin: [f32; 3], forward: [f32; 3], up: [f32; 3], random: &mut Random) -> Option<Self> {
        let left = unit_or_unchanged(cross(up, forward));
        let up = cross(forward, left);
        let (projection, left_handed) = Projection { forward, left, up, position: origin, scale: 1.0 }.turned(flags, random);
        let primary = primary_collision(level, flags, origin, forward)?;
        Some(Self { projection: Projection { position: primary.point, ..projection }, left_handed, primary })
    }

    pub(super) fn center(&self) -> [f32; 3] {
        self.primary.point
    }

    /// How far along the ray it hit, as a part of its length.
    pub(super) fn distance(&self) -> f32 {
        self.primary.t
    }

    pub(super) fn cluster(&self, level: &Level, fallback: Option<ClusterReference>) -> Option<ClusterReference> {
        hit_cluster(level, &self.primary, fallback)
    }

    /// Everything the system lies on, the first hit first.
    pub(super) fn hits(&self, level: &Level, flags: DecalSystemFlags, radius: f32, limits: DecalLimits) -> Vec<Hit> {
        let mut hits = vec![self.primary];
        secondary_hits(level, flags, limits.secondary, self.projection.up, radius, &mut hits);
        hits
    }
}

impl Projection {
    /// Turned about its forward and mirrored as `flags` ask, and whether that
    /// left it left-handed.
    fn turned(mut self, flags: DecalSystemFlags, random: &mut Random) -> (Self, bool) {
        let rotation = if flags.random_rotation { random.real_random_range(0.0, std::f32::consts::TAU) } else { 0.0 };
        let u_mirror = flags.random_u_mirror && random.random_boolean();
        let v_mirror = flags.random_v_mirror && random.random_boolean();
        // The texture rotation about forward, then the mirrors.
        let (s, c) = rotation.sin_cos();
        let (l, u) = (self.left, self.up);
        self.left = [0, 1, 2].map(|k| c * l[k] + s * u[k]);
        self.up = [0, 1, 2].map(|k| -s * l[k] + c * u[k]);
        if u_mirror {
            self.left = self.left.map(|v| -v);
        }
        if v_mirror {
            self.up = self.up.map(|v| -v);
        }
        (self, u_mirror != v_mirror)
    }
}

/// One decal of a system as it is laid down.
pub(super) struct DecalPlacing<'a> {
    pub system: &'a DecalSystemDefinition,
    pub decal: &'a DecalDefinition,
    /// What its pieces are called ([`DecalMesh`]).
    pub names: (u32, u16, u16),
    pub sprite: DecalSprite,
    pub extents: [f32; 2],
    /// The system's.
    pub radius: f32,
    /// For a hit in no cluster.
    pub fallback: Option<ClusterReference>,
}

/// The pieces of one decal over `hits`. `None`: it cannot be built, or is too
/// large for `limits`.
pub(super) fn decal_pieces(level: &Level, cast: &DecalCast, hits: &[Hit], placing: &DecalPlacing<'_>, limits: DecalLimits) -> Option<Vec<DecalMesh>> {
    let DecalPlacing { system, decal, names: (scenario_decal, system_index, index), sprite, extents, radius, fallback } = *placing;
    if extents.iter().any(|&extent| !extent.is_finite() || extent == 0.0) {
        return None;
    }
    let mut pieces = Vec::new();
    let (mut vertex_count, mut index_count) = (0, 0);
    for (i, hit) in hits.iter().enumerate() {
        let Some(cluster) = hit_cluster(level, hit, fallback) else { continue };
        let (vertices, indices, floating) =
            build_mesh(level, system, decal, hit, cast.projection, extents, cast.left_handed, i == 0, hits.len() == 1, limits)?;
        if vertices.is_empty() || indices.len() < 3 {
            continue;
        }
        vertex_count += vertices.len();
        index_count += indices.len();
        pieces.push(DecalMesh {
            scenario_decal, system: system_index, decal: index, cluster, instance: hit.instance,
            vertices, indices, sprite, texture_scale: extents,
            radius,
            extents, center: cast.center(), pass: decal.pass,
            specular: if decal.specular_modulate { decal.specular_multiplier } else { 1.0 }, floating,
        });
    }
    (limits.permits(vertex_count, index_count) && !pieces.is_empty()).then_some(pieces)
}

/// The meshes of one runtime decal (`c_decal_system::create_at_index`, 0x14043C2D0).
fn decal_meshes(
    level: &Level,
    system: &DecalSystemDefinition,
    system_index: u16,
    rd: &RuntimeDecal,
    limits: DecalLimits,
) -> Option<(u16, [f32; 3], ClusterReference, Vec<DecalMesh>)> {
    // A stand-in seed: the game's is set from the clock (see the module doc).
    let mut random = Random(rd.scenario_decal.wrapping_mul(0x9E37_79B9) | 1);
    let m = quaternion_basis(rd.rotation);
    let mut forward = [-m[2][0], -m[2][1], -m[2][2]];
    forward = if dot(forward, forward) > 0.0 { unit_or_unchanged(forward) } else { [1.0, 0.0, 0.0] };
    let up = unit_or_unchanged([-m[0][0], -m[0][1], -m[0][2]]);
    let cast = DecalCast::new(level, system.flags, [rd.position.x, rd.position.y, rd.position.z], forward, up, &mut random)?;
    let fallback = Some(ClusterReference { bsp: rd.bsp, cluster: rd.cluster });
    let primary_cluster = cast.cluster(level, fallback)?;
    let radius = system.runtime_max_radius;
    let hits = cast.hits(level, system.flags, radius, limits);
    let mut out = Vec::new();
    for (index, decal) in (0u16..).zip(&system.decals) {
        let roll = decal.roll(&mut random);
        let extents = limits.placed_extents(system.flags, rd.scale, roll.radius, decal.bitmap_aspect);
        let placing = DecalPlacing { system, decal, names: (rd.scenario_decal, system_index, index), sprite: roll.sprite, extents, radius, fallback };
        // 0x140442390 and 0x14043C2D0 keep the system only if every decal built.
        match decal_pieces(level, &cast, &hits, &placing, limits) {
            Some(pieces) => out.extend(pieces),
            None if limits.reject_system => return None,
            None => {}
        }
    }
    (!out.is_empty()).then_some((system_index, cast.center(), primary_cluster, out))
}

/// The second cast goes through a primary instance and then each instance in
/// `reach` gets an individual cast (0x14043BBB1, 0x14043BF67). The first
/// is `collision_test_vector` without its instance bit (0x140440420 →
/// 0x1403F4640), so it passes the open seams as the primary cast does.
fn secondary_hits(level: &Level, flags: DecalSystemFlags, reach: SecondaryReach, up: [f32; 3], radius: f32, hits: &mut Vec<Hit>) {
    if flags.use_primary_collision_only || flags.force_quad || flags.force_planar || !radius.is_finite() || radius <= 0.0 {
        return;
    }
    let primary = hits[0];
    let Some((model, transform)) = collision_model(level, &primary) else { return };
    let Some((normal, _)) = surface_normal(model, primary.surface) else { return };
    let normal = transform.map_or(normal, |matrix| {
        let origin = [matrix.position.x, matrix.position.y, matrix.position.z];
        unit_or_unchanged(minus(to_world(&matrix, normal), origin))
    });
    let step = scaled(normal, -radius);
    let from = plus_scaled(primary.point, step, -0.5);
    let ray_flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let vector = |p: [f32; 3]| RealVector3d { i: p[0], j: p[1], k: p[2] };
    let material = |hit: &Hit| {
        let (model, _) = collision_model(level, hit)?;
        let material = usize::try_from(model.surfaces.get(hit.surface as usize)?.material).ok()?;
        Some(level.bsp(hit.bsp)?.structure.collision_materials.get(material)?.runtime_global_material)
    };
    let primary_material = material(&primary);
    let accepts = |hit: &Hit| {
        collision_model(level, hit).and_then(|(model, _)| model.surfaces.get(hit.surface as usize)).is_some_and(decalable_surface)
            && (!flags.restrict_to_single_material || material(hit) == primary_material)
    };
    let active = || level.collision.bsps.iter().filter(|(index, _)| level.active.contains(*index));
    if primary.instance.is_some() && !flags.no_structure_collision {
        let mut closest: Option<Hit> = None;
        for (index, bsp) in active() {
            let max = closest.map_or(1.0, |hit| hit.t);
            if let Some(h) = bsp.structure_test_vector(arr_point(from), vector(step), max, ray_flags) {
                closest = Some(Hit { bsp: *index, leaf: Some(h.leaf), instance: None, surface: h.surface, t: h.t, point: [h.point.x, h.point.y, h.point.z] });
            }
        }
        if let Some(hit) = closest.filter(|hit| reach.holds(minus(hit.point, primary.point), up, radius) && accepts(hit)) {
            hits.push(hit);
        }
    }
    if flags.no_instance_collision {
        return;
    }
    let sphere = BoundingSphere { center: primary.point, radius: radius * 1.25 };
    let mut candidates = Vec::new();
    for (index, bsp) in active() {
        let instances = &bsp.instances.instances;
        if let Some(tree) = &bsp.instances.bvh {
            tree.sphere(&sphere, &mut candidates);
        } else {
            candidates.clear();
            candidates.extend(0..instances.len() as u32);
        }
        for &candidate in &candidates {
            if hits.len() == DecalLimits::PIECES {
                return;
            }
            let Some(instance) = instances.get(candidate as usize) else { continue };
            let offset = minus(instance.center, primary.point);
            if (*index == primary.bsp && Some(instance.instance) == primary.instance)
                || instance.radius < 0.0 || !reach.meets(offset, instance.radius, up, radius)
            {
                continue;
            }
            let shift = instance_lean(offset, normal, radius);
            let start = plus_scaled(from, shift, 0.5 * radius);
            let cast = plus_scaled(step, shift, 0.5 * radius);
            let (start, cast) = to_local(&instance.transform, start, cast);
            let Some(model) = bsp.instances.definitions.get(usize::from(instance.definition)).and_then(Option::as_ref) else { continue };
            let Some(h) = model.test_vector(start, cast, 1.0, ray_flags) else { continue };
            let point = to_world(&instance.transform, [h.point.x, h.point.y, h.point.z]);
            let hit = Hit { bsp: *index, leaf: None, instance: Some(instance.instance), surface: h.surface, t: h.t, point };
            if accepts(&hit) {
                hits.push(hit);
            }
        }
    }
}

pub(super) fn placement_scale((x, y): (f32, f32)) -> [f32; 2] {
    let x = if x == 0.0 { 1.0 } else { x };
    [x, if y == 0.0 { x } else { y }]
}

fn hit_cluster(level: &Level, hit: &Hit, fallback: Option<ClusterReference>) -> Option<ClusterReference> {
    let bsp = level.collision.bsp(hit.bsp)?;
    let cluster = hit.leaf.and_then(|leaf| bsp.cluster_of_leaf(leaf))
        .or_else(|| level.collision.cluster_at(BspMask::single(hit.bsp), arr_point(hit.point)).map(|c| c.cluster))
        .or_else(|| fallback.filter(|fallback| fallback.bsp == hit.bsp).map(|fallback| fallback.cluster))?;
    Some(ClusterReference { bsp: hit.bsp, cluster })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::bitmap::{BitmapSequence, BitmapSprite};
    use blam_tags::math::RealPlane3d;
    use crate::physics::collision_bsp::CollisionEdge;
    use crate::structures::structure_seams::{SeamBspInput, SeamIdentifierInput};

    #[test]
    fn the_sprite_roll_prefers_manual_sequences() {
        let sheet = BitmapSequence { sprites: vec![BitmapSprite { right: 1.0, bottom: 1.0, ..BitmapSprite::default() }], ..BitmapSequence::default() };
        let sprite = BitmapSprite { bitmap_index: 2, left: 0.25, right: 0.75, top: 0.5, bottom: 0.75, ..BitmapSprite::default() };
        let manual = BitmapSequence {
            sprites: vec![BitmapSprite::default(), sprite, BitmapSprite::default(), BitmapSprite::default()],
            ..BitmapSequence::default()
        };
        let decal = DecalDefinition {
            bitmap: Some(Arc::new(BitmapHeader { sequences: vec![sheet], manual_sequences: vec![manual], ..BitmapHeader::default() })),
            has_sprite: true,
            ..DecalDefinition::default()
        };
        let mut random = Random(1);
        let made = decal.roll_sprite(&mut random);
        assert_eq!(made.bitmap_index, 2);
        assert_eq!([made.left, made.top, made.right, made.bottom], [0.25, 0.5, 0.75, 0.75]);
        let mut control = Random(1);
        control.skip(2);
        assert_eq!(random, control);
    }

    /// Halo 3 leaves the scale unread; Reach takes it for the size, where there
    /// is one. The picture widens both.
    #[test]
    fn a_placed_scale_is_a_size_in_reach() {
        let flags = DecalSystemFlags::default();
        let extents = |limits: DecalLimits, flags, scale| limits.placed_extents(flags, scale, 0.5, 2.0);
        assert_eq!(extents(DecalLimits::HALO3, flags, (3.0, 4.0)), [1.0, 0.5]);
        assert_eq!(extents(DecalLimits::REACH, flags, (3.0, 4.0)), [6.0, 4.0]);
        assert_eq!(extents(DecalLimits::REACH, flags, (0.0, 4.0)), [1.0, 4.0], "the radius stands in for one that is missing");
        assert_eq!(extents(DecalLimits::REACH, flags, (-3.0, -4.0)), [6.0, 4.0]);
        let mirrored = DecalSystemFlags { respects_negative_scale: [true, false], ..flags };
        assert_eq!(extents(DecalLimits::REACH, mirrored, (-3.0, -4.0)), [-6.0, 4.0]);
    }

    /// Halo 3's cylinder stands along the projection's `up`. There a sphere
    /// reaches further, and less far at the cylinder's edge.
    #[test]
    fn reach_takes_second_hits_in_a_sphere() {
        let up = [0.0, 0.0, -1.0];
        let holds = |offset| [SecondaryReach::Cylinder, SecondaryReach::Sphere].map(|reach| reach.holds(offset, up, 1.0));
        assert_eq!(holds([0.0, 0.0, -0.9]), [false, true]);
        assert_eq!(holds([0.95, 0.0, -0.45]), [true, false]);
        assert_eq!(holds([0.5, 0.0, 0.2]), [true, true]);
        assert_eq!(holds([1.1, 0.0, 0.0]), [false, false]);
        let meets = |offset| SecondaryReach::Sphere.meets(offset, 0.5, up, 1.0);
        assert!(meets([0.0, 0.0, -1.4]) && meets([1.3, 1.3, 0.0]));
        assert!(!meets([1.4, 1.4, 0.0]) && !meets([0.0, 1.6, 0.0]));
    }

    #[test]
    fn a_cast_at_an_instance_leans_along_the_normal() {
        let (offset, normal) = ([3.0, 0.0, 2.0], [0.0, 0.0, 1.0]);
        assert!((dot(instance_lean(offset, normal, 1.0), [0.6, 0.0, 0.8]) - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn odst_rejects_at_either_limit_for_the_combined_pieces() {
        let odst = DecalLimits::ODST;
        assert!(odst.permits(512, 512));
        assert!(odst.permits(1023, 1023));
        assert!(!odst.permits(512 + 512, 512));
        assert!(!odst.permits(512, 512 + 512));
        assert!(DecalLimits::HALO3.permits(1024, 1024));
    }

    #[test]
    fn the_test_point_moves_along_the_rotation_up() {
        let p = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        assert_eq!(runtime_decal_test_point(p, RealQuaternion::IDENTITY), RealPoint3d { x: 1.0, y: 2.0, z: 3.1 });
        // A quarter turn about +x: up becomes −y.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let q = RealQuaternion { i: h, j: 0.0, k: 0.0, w: h };
        let t = runtime_decal_test_point(p, q);
        assert!((t.y - 1.9).abs() < 1e-5 && (t.z - 3.0).abs() < 1e-5, "{t:?}");
    }

    #[test]
    fn a_segment_crosses_the_tile_only_through_it() {
        assert!(segment_crosses_unit_tile([-1.0, 0.5], [2.0, 0.5]));
        assert!(segment_crosses_unit_tile([0.5, 0.5], [0.6, 0.6]));
        assert!(!segment_crosses_unit_tile([-1.0, -1.0], [-0.5, 2.0]));
        assert!(!segment_crosses_unit_tile([1.5, -1.0], [3.0, 2.0]));
    }

    #[test]
    fn decalable_surfaces_skip_the_flagged_and_unmaterialed() {
        let mut s = CollisionSurface { material: 3, ..CollisionSurface::default() };
        assert!(decalable_surface(&s));
        s.flags = CollisionSurface::CLIMBABLE;
        assert!(decalable_surface(&s));
        for f in [CollisionSurface::TWO_SIDED, CollisionSurface::INVISIBLE, CollisionSurface::BREAKABLE, 0x10, 0x20] {
            s.flags = f;
            assert!(!decalable_surface(&s), "{f:#x}");
        }
        assert!(!decalable_surface(&CollisionSurface::default()));
    }

    #[test]
    fn a_fold_follows_the_mapped_edge_on_an_active_bsp() {
        let bsp = |bsp| SeamBspInput {
            bsp,
            seams: vec![SeamIdentifierInput { identifier: [1, 2, 3, 4], clusters: vec![(0, RealPoint3d::default())] }],
            ..SeamBspInput::default()
        };
        let both_active = SeamMap::build(&[bsp(0), bsp(3)], None);
        let only_source = SeamMap::build(&[bsp(0)], None);
        let floor = CollisionSurface { plane: 0, material: 0, ..CollisionSurface::default() };
        let seam = CollisionSurface { material: 1, ..floor };
        let source_model = CollisionBspModel { surfaces: vec![floor, seam], ..CollisionBspModel::default() };
        let target_model = CollisionBspModel {
            planes: vec![RealPlane3d { i: 0.6, j: 0.0, k: 0.8, d: 0.0 }],
            surfaces: vec![CollisionSurface { material: 2, ..floor }, seam, floor],
            edges: vec![
                CollisionEdge::default(),
                CollisionEdge { left_surface: 2, right_surface: 1, ..CollisionEdge::default() },
                CollisionEdge { left_surface: 1, right_surface: 0, ..CollisionEdge::default() },
            ],
            ..CollisionBspModel::default()
        };
        let source_edges = CollisionSeamEdges { to_seam: Box::new([[-1, -1], [0, 1]]), ..CollisionSeamEdges::default() };
        let target_edges = CollisionSeamEdges { to_structure: Box::new([Box::<[i32]>::from([-1, 2])]), ..CollisionSeamEdges::default() };
        let source_materials = [
            CollisionMaterialInfo { runtime_global_material: 7, ..CollisionMaterialInfo::default() },
            CollisionMaterialInfo { seam_mapping: Some(0), ..CollisionMaterialInfo::default() },
        ];
        let target_materials = [
            CollisionMaterialInfo { runtime_global_material: 7, ..CollisionMaterialInfo::default() },
            source_materials[1].clone(),
            CollisionMaterialInfo { runtime_global_material: 9, ..CollisionMaterialInfo::default() },
        ];
        let source = DecalReceiver { model: &source_model, materials: &source_materials, seam_edges: Some(&source_edges) };
        let target = DecalReceiver { model: &target_model, materials: &target_materials, seam_edges: Some(&target_edges) };
        let fold = Fold { bsp: 0, surface: 0, normal: [0.0, 0.0, 1.0], origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        let edge = SurfaceEdge { index: 1, vertex: 0, opposite: 1 };
        let ends = [arr_point([0.0, 2.0, 0.0]), arr_point([0.0, 3.0, 0.0])];
        let walk = |seams: &SeamMap, flags| opposing_fold(source, &fold, &edge, ends, flags, seams, |bsp| (bsp == 3).then_some(target));

        let next = walk(&both_active, DecalSystemFlags::default()).unwrap();
        assert_eq!((next.bsp, next.surface), (3, 0));
        assert_eq!(next.normal, [0.6, 0.0, 0.8]);
        assert_eq!(next.origin, [0.0, 2.0, 0.0]);
        assert_eq!(next.axis, [0.0, 1.0, 0.0]);
        assert!(walk(&only_source, DecalSystemFlags::default()).is_none());
        assert!(opposing_fold(source, &fold, &edge, ends, DecalSystemFlags::default(), &both_active, |_| None).is_none());
        let same_material = DecalSystemFlags { restrict_to_single_material: true, ..DecalSystemFlags::default() };
        assert!(walk(&both_active, same_material).is_none());
        let mut matching_materials = target_materials.clone();
        matching_materials[2].runtime_global_material = source_materials[0].runtime_global_material;
        let matching_target = DecalReceiver { materials: &matching_materials, ..target };
        assert!(opposing_fold(source, &fold, &edge, ends, same_material, &both_active, |_| Some(matching_target)).is_some());
        assert!(walk(&both_active, DecalSystemFlags { force_planar: true, ..DecalSystemFlags::default() }).is_none());
    }

    #[test]
    fn a_surface_facing_the_projection_builds_and_one_past_the_cull_angle_does_not() {
        let m = Projection { forward: [0.0, 0.0, -1.0], left: [0.0, 1.0, 0.0], up: [1.0, 0.0, 0.0], position: [0.0; 3], scale: 1.0 };
        let floor = Fold { bsp: 0, surface: 0, normal: [0.0, 0.0, 1.0], origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        let (cull, clamp) = (89f32.to_radians().cos(), 75f32.to_radians().cos());
        let p = build_projection(m, &floor, cull, clamp, false).unwrap();
        assert_eq!(p.forward, m.forward);
        // A wall at 80° folds the projection to the clamp angle.
        let n = [80f32.to_radians().sin(), 0.0, 80f32.to_radians().cos()];
        let wall = Fold { bsp: 0, surface: 1, normal: n, origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        let f = build_projection(m, &wall, cull, clamp, false).unwrap();
        let angle = (-dot(f.forward, n)).acos().to_degrees();
        assert!((angle - 75.0).abs() < 0.1, "{angle}");
        // The disagreeing case: a surface facing away is culled.
        let away = Fold { bsp: 0, surface: 2, normal: [0.0, 0.0, -1.0], origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        assert!(build_projection(m, &away, cull, clamp, false).is_none());
    }
}
