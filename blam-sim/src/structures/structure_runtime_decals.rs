//! Scenario decals in a level: the tools' bake into each BSP's `runtime
//! decals` and the decal mesh the game walks over collision surfaces (Ares
//! `structures/structure_runtime_decals.cpp`, `effects/decals.cpp`). Package
//! E-G.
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
//!
//! Not done: the secondary collisions (other instances inside the
//! decal's cylinder, and the structure behind an instance hit), seams into
//! another BSP (the walk stops at a seam edge), sprites (`has sprite`
//! decals keep the whole bitmap), and the weld's run-time vertex budget.
//! Random choices follow `c_decal_system::create_at_index` and
//! `c_decal::create` (MCC halo3.dll `0x1801C0380`, `0x1801C1E5C`): the game's
//! generator and maps, drawing rotation, u mirror, v mirror, then per decal
//! radius, decay and lifespan (and two sprite draws for a sprite decal). The
//! game draws from one seed set from the clock at startup, so its values cannot
//! be reproduced; the seed here, the scenario decal's index, is a stand-in.

use std::collections::HashMap;

use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::math::random_math::Random;
use crate::render_methods::render_method_definitions::{BlendModeOption, DecalBumpMapping, RenderMethodCategory as Category, RenderMethodOptions};
use blam_tags::render_method::{ParameterSource, RenderMethod, RenderMethodOption, ResolvedValue};
use blam_tags::{TagFile, TagStruct};

use crate::geometry::geometry_sampling::{LevelSampling, read_tag, resolve_render_method};
use blam_tags::math::real_math::{cross, dot, unit_or_unchanged};
use blam_tags::math::matrix_math::quaternion_basis;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionSurface, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{to_local, to_world};
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::BackendTags;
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
    /// ODST.
    pub draws_only_in_vision_mode: bool,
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

/// One decal of a system, with the runtime fields the tools derive
/// (`c_decal_definition` block postprocess, T `0x140A87A20`, 2-h3 §6.2).
#[derive(Debug, Clone, Default)]
pub struct DecalDefinition {
    pub name: String,
    /// `radius` after the postprocess (min ≤ max; a max at or below 0 is
    /// `(0.1, 0.1)`).
    pub radius: (f32, f32),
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
    /// The base map's width over height; 1 when it can't be read.
    pub bitmap_aspect: f32,
    /// The embedded render method's definition and option names, by
    /// category, for the shader.
    pub render_method_definition: String,
    pub options: Vec<(String, String)>,
}

/// A `decal_system` tag as the bake and the mesh read it.
#[derive(Debug, Clone, Default)]
pub struct DecalSystemDefinition {
    pub flags: DecalSystemFlags,
    pub max_overlapping: i32,
    pub overlapping_threshold: f32,
    /// `distance fade range`, `(0, 0)` → `(10, 15)` (1-h3 §11 row 12).
    pub distance_fade_range: (f32, f32),
    pub decals: Vec<DecalDefinition>,
    /// The largest decal radius (`runtime max radius`).
    pub runtime_max_radius: f32,
}

/// What [`runtime_decals`] reads beyond the level: each decal system the
/// scenario's decals use.
#[derive(Debug, Clone, Default)]
pub struct RuntimeDecalInputs {
    /// By lowercased tag path.
    pub systems: HashMap<String, DecalSystemDefinition>,
    pub warnings: Vec<String>,
}

impl RuntimeDecalInputs {
    pub fn system(&self, r: &TagReference) -> Option<&DecalSystemDefinition> {
        self.systems.get(&r.path.to_ascii_lowercase())
    }
}

/// One `decals[]` element with its runtime fields derived.
fn decal_definition(
    p: &BackendTags,
    e: &TagStruct<'_>,
    rmops: &mut HashMap<String, Option<RenderMethodOption>>,
    warnings: &mut Vec<String>,
) -> DecalDefinition {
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
        clamp_angle,
        cull_angle,
        bitmap_aspect: 1.0,
        ..DecalDefinition::default()
    };
    // The embedded render method (`actual shader?`), the element's one struct.
    let shader = e.fields().find(|f| f.field_type() == blam_tags::tag_files::tag_fields::TagFieldType::Struct).and_then(|f| f.as_struct());
    let Some(rm) = shader.and_then(|s| RenderMethod::from_struct(&s).ok()) else {
        return out;
    };
    out.render_method_definition.clone_from(&rm.definition_path);
    let Some((rmdf, resolved)) = resolve_render_method(p, &rm, rmops) else { return out };
    let indices: Vec<usize> = (0..rmdf.categories.len()).map(|i| rm.options.get(i).copied().unwrap_or(0).max(0) as usize).collect();
    let chosen = RenderMethodOptions::new(&rmdf, &indices);
    out.options = rmdf
        .categories
        .iter()
        .enumerate()
        .map(|(i, c)| (c.category_name.clone(), c.options.get(indices[i]).map(|o| o.option_name.clone()).unwrap_or_default()))
        .collect();
    out.pass = if chosen.after_lighting() { DecalPass::PostStaticLighting } else { DecalPass::PostAlbedo };
    out.bump_modulate = chosen.is(Category::BumpMapping, DecalBumpMapping::Standard);
    out.additive = matches!(
        chosen.get(Category::BlendMode),
        Some(BlendModeOption::Additive | BlendModeOption::AddSrcTimesSrcAlpha | BlendModeOption::AddSrcTimesDstAlpha)
    );
    if chosen.decal_modulates_specular() {
        out.specular_modulate = true;
        if let Some(ParameterSource::Inline(ResolvedValue::Real(v))) = resolved.find("specular_multiplier").map(|p| &p.source) {
            out.specular_multiplier = v.clamp(0.0, 1.0);
        }
    }
    // The base map: `alpha map` (queryable property 6), else `albedo base
    // map 0` (Ares `render_method_definitions.h:312`) `[inferred: the
    // parameters named alpha_map and base_map]`.
    let base = ["alpha_map", "base_map"].iter().find_map(|name| match resolved.find(name).map(|p| &p.source) {
        Some(ParameterSource::Inline(ResolvedValue::Bitmap(b))) => Some(b.bitmap_path.clone()),
        _ => None,
    });
    match base.and_then(|path| read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path }, warnings)) {
        Some(bitmap) => {
            let (aspect, sprite) = bitmap_aspect_and_sprite(&bitmap);
            out.bitmap_aspect = aspect;
            out.has_sprite = sprite;
        }
        None => warnings.push(format!("decal {}: no base map; aspect 1", out.name)),
    }
    out
}

/// `bitmaps[0].width / height` (1 when unreadable) and whether the bitmap has
/// sequences.
fn bitmap_aspect_and_sprite(tag: &TagFile) -> (f32, bool) {
    let root = tag.root();
    let first = root.field("bitmaps").and_then(|f| f.as_block()).and_then(|b| b.element(0));
    let aspect = first
        .and_then(|b| {
            let (w, h) = (b.read_int_any("width")?, b.read_int_any("height")?);
            (h > 0).then(|| w as f32 / h as f32)
        })
        .unwrap_or(1.0);
    let sprite = ["sequences", "manual_sequences"].iter().any(|n| root.field(n).and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()));
    (aspect, sprite)
}

fn decal_system_definition(p: &BackendTags, tag: &TagFile, rmops: &mut HashMap<String, Option<RenderMethodOption>>, warnings: &mut Vec<String>) -> DecalSystemDefinition {
    let root = tag.root();
    let names: Vec<String> = root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n).collect();
    let has = |prefix: &str| names.iter().any(|n| n.starts_with(prefix));
    let flags = DecalSystemFlags {
        random_rotation: has("random rotation"),
        random_u_mirror: has("random u mirror"),
        random_v_mirror: has("random v mirror"),
        force_quad: has("force quad"),
        force_planar: has("force planar"),
        restrict_to_single_material: has("restrict to single material"),
        use_primary_collision_only: has("use primary collision only"),
        no_structure_collision: has("don't collide with structure"),
        no_instance_collision: has("don't collide with instances"),
        draws_only_in_vision_mode: has("draws only in vision mode"),
    };
    let fade = root.read_real_bounds("distance fade range");
    let distance_fade_range = if fade.lower == 0.0 && fade.upper == 0.0 { (10.0, 15.0) } else { (fade.lower, fade.upper) };
    let decals: Vec<DecalDefinition> = root
        .field("decals")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| decal_definition(p, &e, rmops, warnings)).collect())
        .unwrap_or_default();
    let runtime_max_radius = decals.iter().map(|d| d.radius.1).fold(0.0f32, f32::max);
    DecalSystemDefinition {
        flags,
        max_overlapping: root.read_int_any("max overlapping").unwrap_or(0) as i32,
        overlapping_threshold: root.read_real("overlapping threshold").unwrap_or(0.0),
        distance_fade_range,
        decals,
        runtime_max_radius,
    }
}

/// Every decal system the level's scenario decals use, each read once.
pub fn runtime_decal_inputs_load(p: &BackendTags, level: &Level) -> RuntimeDecalInputs {
    let mut out = RuntimeDecalInputs::default();
    let mut rmops = HashMap::new();
    for d in &level.scenario.decals {
        let Some(r) = &d.definition else { continue };
        let key = r.path.to_ascii_lowercase();
        if out.systems.contains_key(&key) {
            continue;
        }
        let Some(tag) = read_tag(p, r, &mut out.warnings) else { continue };
        let system = decal_system_definition(p, &tag, &mut rmops, &mut out.warnings);
        out.systems.insert(key, system);
    }
    out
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

/// One decal's mesh: a triangle strip (degenerate joins between polygons).
#[derive(Debug, Clone, Default)]
pub struct DecalMesh {
    /// The scenario decal it came from.
    pub scenario_decal: u32,
    pub definition: TagReference,
    /// Its decal in the system's `decals[]`.
    pub decal_index: u16,
    pub bsp: BspIndex,
    /// The runtime decal's cluster in its listing BSP.
    pub cluster: u16,
    /// Primary collision location. An instance spanning a seam can be
    /// hit in a different BSP from the one that owns the geometry.
    pub hit_cluster: Option<ClusterReference>,
    pub vertices: Vec<DecalVertex>,
    pub indices: Vec<u16>,
    /// The four-vertex quad on the hit plane.
    pub floating: bool,
    /// Collision polygons walked.
    pub surfaces: usize,
    /// Half-extents `(scale.i, scale.j)`.
    pub texture_scale: [f32; 2],
    /// The hit, its normal and the instance it is on.
    pub hit_point: RealPoint3d,
    pub hit_normal: [f32; 3],
    /// Instance indices are local to the collision BSP, which can differ
    /// from the decal's listing BSP at a seam.
    pub hit_bsp: BspIndex,
    pub instance: Option<u16>,
    pub pass: DecalPass,
    pub sprite: [f32; 4],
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
fn surface_ring(model: &CollisionBspModel, s: u32) -> Vec<(u32, i32)> {
    let mut out = Vec::new();
    let Some(surface) = model.surfaces.get(s as usize) else { return out };
    let first = surface.first_edge;
    let mut e = first;
    for _ in 0..1024 {
        let Some(edge) = model.edges.get(e as usize) else { return Vec::new() };
        let reversed = edge.right_surface == s as i32;
        let (vertex, opposite, next) =
            if reversed { (edge.end_vertex, edge.left_surface, edge.reverse_edge) } else { (edge.start_vertex, edge.right_surface, edge.forward_edge) };
        out.push((vertex, opposite));
        if next == first {
            return out;
        }
        e = next;
    }
    Vec::new()
}

/// The primary collision of a decal (`c_decal_system::collide`, Ares
/// `decals.cpp:2763`): structure and instances (unless the system drops
/// one), front faces, invisible surfaces ignored; the hit must be on a
/// decalable surface, and an instance's definition must have no render BSP.
fn primary_collision(level: &Level, sampling: &LevelSampling, flags: DecalSystemFlags, origin: [f32; 3], forward: [f32; 3]) -> Option<Hit> {
    let start = RealPoint3d { x: origin[0] - 0.01 * forward[0], y: origin[1] - 0.01 * forward[1], z: origin[2] - 0.01 * forward[2] };
    let v = RealVector3d { i: forward[0], j: forward[1], k: forward[2] };
    let test = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let mut best: Option<Hit> = None;
    let mut best_t = 1.0f32;
    for b in level.collision.bsps.iter().filter(|b| level.active.contains(b.index)) {
        if !flags.no_structure_collision
            && let Some(h) = b.structure.test_vector(start, v, best_t, test)
            && best.is_none_or(|x| h.t < x.t)
        {
            best_t = h.t;
            best = Some(Hit { bsp: b.index, leaf: Some(h.leaf), instance: None, surface: h.surface, t: h.t, point: [h.point.x, h.point.y, h.point.z] });
        }
        if !flags.no_instance_collision
            && let Some(h) = b.instances.test_vector(start, v, best_t, test)
            && best.is_none_or(|x| h.local.t < x.t)
        {
            best_t = h.local.t;
            best = Some(Hit { bsp: b.index, leaf: None, instance: Some(h.instance), surface: h.local.surface, t: h.local.t, point: [h.point.x, h.point.y, h.point.z] });
        }
    }
    let hit = best?;
    let bsp = level.collision.bsp(hit.bsp)?;
    let model = match hit.instance {
        None => &bsp.structure,
        Some(i) => {
            let inst = bsp.instances.instances.iter().find(|x| x.instance == i)?;
            if sampling.bsp(hit.bsp).and_then(|s| s.definitions.get(inst.definition as usize)).is_some_and(|d| d.has_render_bsp) {
                return None;
            }
            bsp.instances.definitions.get(inst.definition as usize)?.as_ref()?
        }
    };
    decalable_surface(model.surfaces.get(hit.surface as usize)?).then_some(hit)
}

#[derive(Debug, Clone, Copy)]
struct Hit {
    bsp: BspIndex,
    leaf: Option<u32>,
    instance: Option<u16>,
    surface: u32,
    t: f32,
    point: [f32; 3],
}

/// One decal's mesh fragment over the hit's surface and its neighbours
/// (`c_decal::build_mesh_fragment` `0x18039CCC0` and
/// `build_mesh_fragment_recursive` `0x18039C2D0`), in the space of the
/// collision model hit (an instance's own space); then welded, the tangent
/// frame built, and carried to the world.
#[allow(clippy::too_many_arguments)]
fn build_mesh(
    level: &Level,
    sampling: &LevelSampling,
    system: &DecalSystemDefinition,
    decal: &DecalDefinition,
    hit: &Hit,
    projection: Projection,
    texture_scale: [f32; 2],
    left_handed: bool,
) -> Option<(Vec<DecalVertex>, Vec<u16>, bool, usize)> {
    let bsp = level.collision.bsp(hit.bsp)?;
    let (model, transform) = match hit.instance {
        None => (&bsp.structure, None),
        Some(i) => {
            let inst = bsp.instances.instances.iter().find(|x| x.instance == i)?;
            (bsp.instances.definitions.get(inst.definition as usize)?.as_ref()?, Some(inst.transform))
        }
    };
    let collision_materials = sampling.bsp(hit.bsp).map(|s| s.collision_materials.as_slice()).unwrap_or(&[]);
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
    let first = Fold { surface: hit.surface, normal, origin, axis };
    let first_projection = build_projection(desired, &first, cull_cos, clamp_cos, left_handed)?;

    // The walk: (fold, its projection), growing as edges cross the tile.
    let mut work: Vec<(Fold, Projection)> = vec![(first, first_projection)];
    let mut vertices: Vec<(u32, DecalVertex)> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let mut can_be_quad = true;
    let mut k = 0;
    if !system.flags.force_quad {
        while k < work.len() {
            let (fold, proj) = work[k];
            k += 1;
            let ring = surface_ring(model, fold.surface);
            if ring.len() < 3 {
                continue;
            }
            let start = vertices.len();
            if start + ring.len() > 1024 {
                break;
            }
            for &(v, _) in &ring {
                let p = model.vertices.get(v as usize)?;
                let tp = proj.inverse_point([p.x, p.y, p.z]);
                let texcoord = [tp[1] / (2.0 * texture_scale[0]) + 0.5, tp[2] / (2.0 * texture_scale[1]) + 0.5];
                vertices.push((v, DecalVertex { position: *p, texcoord, normal: fold.normal, binormal: proj.up, ..DecalVertex::default() }));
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
            let this_material = model.surfaces.get(fold.surface as usize).map_or(-1, |s| s.material);
            for (e, &(_, opposite)) in ring.iter().enumerate() {
                let a = vertices[start + e].1;
                let b = vertices[start + (e + 1) % n].1;
                if !segment_crosses_unit_tile(a.texcoord, b.texcoord) {
                    continue;
                }
                can_be_quad = false;
                let Some(next) = opposing_fold(model, collision_materials, hit.instance.is_some(), fold.surface, this_material, opposite, a.position, b.position, system.flags) else {
                    continue;
                };
                if work.len() >= 128 || work.iter().any(|(f, _)| f.surface == next.surface) {
                    continue;
                }
                if let Some(p) = build_projection(proj, &next, cull_cos, clamp_cos, left_handed) {
                    work.push((next, p));
                }
            }
        }
    }
    let to_world_point = |p: [f32; 3]| match &transform {
        Some(t) => to_world(t, p),
        None => p,
    };
    let to_world_normal = |n: [f32; 3]| match &transform {
        Some(t) => crate::geometry::geometry_sampling::transform_normal(t, n),
        None => n,
    };
    if can_be_quad {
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
            let n = to_world_normal(normal);
            let up = to_world_normal(first_projection.up);
            out.push(tangent_frame(DecalVertex { position: arr_point(to_world_point(p)), texcoord, normal: n, binormal: up, ..DecalVertex::default() }));
        }
        return Some((out, vec![0, 1, 2, 3], true, 1));
    }
    // The weld: the same collision vertex with UVs within 0.02 merge, their
    // normals and binormals averaged (Ares `decals.cpp:3724`).
    let mut welded: Vec<(u32, DecalVertex, u32)> = Vec::new();
    let mut remap = Vec::with_capacity(vertices.len());
    for (v, dv) in &vertices {
        let found = welded
            .iter()
            .position(|(w, x, _)| w == v && (x.texcoord[0] - dv.texcoord[0]).abs() < 0.02 && (x.texcoord[1] - dv.texcoord[1]).abs() < 0.02);
        match found {
            Some(i) => {
                let (_, x, count) = &mut welded[i];
                for k in 0..3 {
                    x.normal[k] += dv.normal[k];
                    x.binormal[k] += dv.binormal[k];
                }
                *count += 1;
                remap.push(i as u16);
            }
            None => {
                remap.push(welded.len() as u16);
                welded.push((*v, *dv, 1));
            }
        }
    }
    let out = welded
        .into_iter()
        .map(|(_, mut v, _)| {
            v.normal = to_world_normal(unit_or_unchanged(v.normal));
            v.binormal = to_world_normal(unit_or_unchanged(v.binormal));
            let p = to_world_point([v.position.x, v.position.y, v.position.z]);
            v.position = arr_point(p);
            tangent_frame(v)
        })
        .collect();
    let indices = indices.into_iter().map(|i| remap[i as usize]).collect();
    Some((out, indices, false, work.len()))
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
/// (`get_opposing_surface_fold`, Ares `decals.cpp:1700`): it must be
/// decalable; not across a seam (that walk is not done here); the same
/// global material under `restrict to single material`; the same plane under
/// `force planar`.
#[allow(clippy::too_many_arguments)]
fn opposing_fold(
    model: &CollisionBspModel,
    collision_materials: &[crate::geometry::geometry_sampling::CollisionMaterialInfo],
    instance: bool,
    surface: u32,
    material: i16,
    opposite: i32,
    start: RealPoint3d,
    end: RealPoint3d,
    flags: DecalSystemFlags,
) -> Option<Fold> {
    let opposite = u32::try_from(opposite).ok()?;
    let s = model.surfaces.get(opposite as usize)?;
    if s.material == -1 {
        return None;
    }
    let global = |m: i16| usize::try_from(m).ok().and_then(|m| collision_materials.get(m)).map(|c| c.runtime_global_material);
    if !instance && usize::try_from(s.material).ok().and_then(|m| collision_materials.get(m)).is_some_and(|c| c.seam_mapping.is_some()) {
        return None;
    }
    if !decalable_surface(s) || (flags.restrict_to_single_material && global(s.material) != global(material)) {
        return None;
    }
    let (normal, _) = surface_normal(model, opposite)?;
    if flags.force_planar {
        let (this, _) = surface_normal(model, surface)?;
        if (0..3).any(|k| (normal[k] - this[k]).abs() >= 0.0001) {
            return None;
        }
    }
    let a = [start.x, start.y, start.z];
    let axis = unit_or_unchanged([end.x - start.x, end.y - start.y, end.z - start.z]);
    Some(Fold { surface: opposite, normal, origin: a, axis })
}

/// Every active BSP's runtime decals and their meshes: what the level shows
/// once each decal's cluster has been in the PVS (1-h3 E.1.2; a preview
/// builds them all). One mesh per decal of each decal system that hits a
/// decalable surface.
pub fn runtime_decals(level: &Level, sampling: &LevelSampling, inputs: &RuntimeDecalInputs) -> Vec<DecalMesh> {
    let mut out: Vec<DecalMesh> = Vec::new();
    for bsp in level.active.iter() {
        for rd in structure_bsp_build_runtime_decals(level, bsp) {
            let Some(system) = inputs.system(&rd.definition) else { continue };
            let meshes = decal_meshes(level, sampling, system, &rd, &out);
            out.extend(meshes);
        }
    }
    out
}

/// The meshes of one runtime decal (`c_decal_system::create_at_index`, Ares
/// `decals.cpp:2425`).
pub fn decal_meshes(level: &Level, sampling: &LevelSampling, system: &DecalSystemDefinition, rd: &RuntimeDecal, placed: &[DecalMesh]) -> Vec<DecalMesh> {
    // A stand-in seed: the game's is set from the clock (see the module doc).
    let mut random = Random(rd.scenario_decal.wrapping_mul(0x9E37_79B9) | 1);
    let m = quaternion_basis(rd.rotation);
    let mut forward = [-m[2][0], -m[2][1], -m[2][2]];
    forward = if dot(forward, forward) > 0.0 { unit_or_unchanged(forward) } else { [1.0, 0.0, 0.0] };
    let up = unit_or_unchanged([-m[0][0], -m[0][1], -m[0][2]]);
    let left = unit_or_unchanged(cross(up, forward));
    let up = cross(forward, left);
    let mut projection = Projection { forward, left, up, position: [rd.position.x, rd.position.y, rd.position.z], scale: 1.0 };
    let rotation = if system.flags.random_rotation { random.real_random_range(0.0, std::f32::consts::TAU) } else { 0.0 };
    let u_mirror = system.flags.random_u_mirror && random.random_boolean();
    let v_mirror = system.flags.random_v_mirror && random.random_boolean();
    // The texture rotation about forward, then the mirrors.
    let (s, c) = rotation.sin_cos();
    let (l, u) = (projection.left, projection.up);
    projection.left = [0, 1, 2].map(|k| c * l[k] + s * u[k]);
    projection.up = [0, 1, 2].map(|k| -s * l[k] + c * u[k]);
    if u_mirror {
        projection.left = projection.left.map(|v| -v);
    }
    if v_mirror {
        projection.up = projection.up.map(|v| -v);
    }
    let left_handed = u_mirror != v_mirror;
    let Some(hit) = primary_collision(level, sampling, system.flags, projection.position, projection.forward) else { return Vec::new() };
    // `check_overlap`: systems of the same definition near the hit.
    if system.max_overlapping > 0 {
        let reach = 2.0 * system.runtime_max_radius - system.overlapping_threshold;
        let near = placed
            .iter()
            .filter(|d| d.decal_index == 0 && d.definition == rd.definition)
            .filter(|d| {
                let q = d.hit_point;
                let e = [q.x - hit.point[0], q.y - hit.point[1], q.z - hit.point[2]];
                dot(e, e).sqrt() < reach
            })
            .count();
        if near as i32 >= system.max_overlapping {
            return Vec::new();
        }
    }
    projection.position = hit.point;
    let hit_point = arr_point(hit.point);
    // collision_test_vector: the last leaf on a structure ray, the world
    // point location for an instance (Ares collisions.cpp:930,1136).
    let hit_cluster = match hit.leaf {
        Some(leaf) => level.collision.bsp(hit.bsp).and_then(|b| b.cluster_of_leaf(leaf))
            .map(|cluster| ClusterReference { bsp: hit.bsp, cluster }),
        None => level.collision.cluster_at(level.active, hit_point),
    };
    let hit_normal = level
        .collision
        .bsp(hit.bsp)
        .and_then(|b| match hit.instance {
            None => surface_normal(&b.structure, hit.surface).map(|(n, _)| n),
            Some(i) => {
                let inst = b.instances.instances.iter().find(|x| x.instance == i)?;
                let model = b.instances.definitions.get(inst.definition as usize)?.as_ref()?;
                surface_normal(model, hit.surface).map(|(n, _)| crate::geometry::geometry_sampling::transform_normal(&inst.transform, n))
            }
        })
        .unwrap_or([0.0, 0.0, 1.0]);
    let mut out = Vec::new();
    for (di, decal) in system.decals.iter().enumerate() {
        let sy = random.real_random_range(decal.radius.0, decal.radius.1);
        // decay period and lifespan, then `choose_sprite`'s sequence and sprite
        random.skip(if decal.has_sprite { 4 } else { 2 });
        let texture_scale = [sy * decal.bitmap_aspect, sy];
        let Some((vertices, indices, floating, surfaces)) = build_mesh(level, sampling, system, decal, &hit, projection, texture_scale, left_handed) else {
            continue;
        };
        if vertices.is_empty() {
            continue;
        }
        out.push(DecalMesh {
            scenario_decal: rd.scenario_decal,
            definition: rd.definition.clone(),
            decal_index: di as u16,
            bsp: rd.bsp,
            cluster: rd.cluster,
            hit_cluster,
            vertices,
            indices,
            floating,
            surfaces,
            texture_scale,
            hit_point,
            hit_normal,
            hit_bsp: hit.bsp,
            instance: hit.instance,
            pass: decal.pass,
            sprite: [0.0, 0.0, 1.0, 1.0],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_surface_facing_the_projection_builds_and_one_past_the_cull_angle_does_not() {
        let m = Projection { forward: [0.0, 0.0, -1.0], left: [0.0, 1.0, 0.0], up: [1.0, 0.0, 0.0], position: [0.0; 3], scale: 1.0 };
        let floor = Fold { surface: 0, normal: [0.0, 0.0, 1.0], origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        let (cull, clamp) = (89f32.to_radians().cos(), 75f32.to_radians().cos());
        let p = build_projection(m, &floor, cull, clamp, false).unwrap();
        assert_eq!(p.forward, m.forward);
        // A wall at 80° folds the projection to the clamp angle.
        let n = [80f32.to_radians().sin(), 0.0, 80f32.to_radians().cos()];
        let wall = Fold { surface: 1, normal: n, origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        let f = build_projection(m, &wall, cull, clamp, false).unwrap();
        let angle = (-dot(f.forward, n)).acos().to_degrees();
        assert!((angle - 75.0).abs() < 0.1, "{angle}");
        // The disagreeing case: a surface facing away is culled.
        let away = Fold { surface: 2, normal: [0.0, 0.0, -1.0], origin: [0.0; 3], axis: [0.0, 1.0, 0.0] };
        assert!(build_projection(m, &away, cull, clamp, false).is_none());
    }
}
