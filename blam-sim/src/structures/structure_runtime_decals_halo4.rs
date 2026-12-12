//! Halo 4's scenario decals: projected at load onto the level's geometry,
//! clipped to the decal's box and handed to the renderer as triangles
//! (package W1c). Halo 4 bakes nothing: the sbsp's `runtime decals` and
//! `preplaced decal*` blocks are empty in every kit BSP (1-h4 §9.1), and the
//! decal manager is new code (`blofeld\effects\decal_manager.cpp`), not
//! Halo 3's collision walk (`structure_runtime_decals`).
//!
//! Addresses: X = the 360 `midnight_tag_debug.xex` (2013-01-14, symbolled),
//! M = MCC `halo4_tag_test.exe`. Read for this package.
//!
//! # Placement (`DecalManager::CreateFromScenario` X `0x830BBED0`, M `sub_14025C250`)
//!
//! At most 2,048 static decals a level; a decal with no palette entry or a
//! palette entry with no tag is skipped. `ScenarioDecalToDecalInput` (X
//! `0x830BBDC0`) turns a `scenario.decals` element (60 bytes) into the
//! creation message: M = the rotation's 3×3 (forward, left, up), the origin
//! `position + 0.1·up`, the direction `−up`, the tangent `left`, the scale
//! (`scale x`, `scale y`), the `cull angle`, and the placement's flag bit 0
//! `force planar`. `CreateFromMessage` (X `0x830BAE80`) drops a decal whose
//! `manual bsp flags` are set and name no active BSP, and turns a direction
//! of exactly (0, 0, 1) into (0, 0, −1) with the origin 0.001 higher.
//!
//! # The hit (`DecalManager::ProcessProtoDecal` X `0x830BAF88`)
//!
//! A ray from the origin, 1 wu along the normalized direction
//! (`PhysicsRayCast`); with no hit the same ray reversed, which marks the
//! decal *reversed* (runtime flag 2). The scale is (1, 1) when either axis
//! is under 1e−4. Each decal of the system (`decals[i]`, a decal system of
//! its own in the manager) takes the radius `min_i + (max_0 − min_0)·(rand()
//! % 100)·0.01` (the range's span is decal 0's: `get_radius_max` and the
//! second `get_radius_min` read the definition fetched before the loop) and
//! the half-extents `radius · scale`, then `BuildDecalGeometry`.
//!
//! # The geometry (`DecalManager::BuildDecalGeometry` X `0x830BA518`)
//!
//! `up = safe_generate_orthogonal_vector_up(normal, left)` (X `0x82B09868`:
//! `normalize(normal × left)`, `normal × (−1, 0, 0)` when `|left · normal| ≥
//! 0.9`, world up when that fails). The cull angle is the placement's when
//! above 1e−4, else the decal definition's. A decal whose half-extents
//! multiply to under 0.0006, of a `force planar` system (system flag bit 1,
//! `get_force_planar` X `0x830BACB8`) or placed `force planar` is the
//! **cheap quad** (`BuildCheapQuadGeometry` X `0x830B7180`): four corners at
//! `±ex` along left and `±ey` along up, on the hit moved `depth bias` along
//! the normal; UVs (1, 0), (0, 0), (0, 1), (1, 1); triangles (0 1 2) (0 2 3).
//!
//! Otherwise `CollectHavokTriangles` (X `0x830B86F8`): the static
//! environment's triangles penetrating a sphere of radius `√(ex² + ey²)` at
//! the hit, each kept when the angle between its normal and the hit's is
//! under the cull angle, at most the system's ring buffer (X `0x82B2ADB8`:
//! the larger of the definition's and the static bucket's) and 3,333 points.
//! `ClipAndSubmitMesh` (X `0x830B9398`) clips each to the box `|d · left| ≤
//! ex`, `|d · up| ≤ ey`, `|d · normal| ≤ min(ex, ey)` about the hit;
//! `SubmitPolygonFan` (X `0x830B9F50`) fans the polygon. Each triangle
//! (`SetupTriangle` X `0x830B9858`): rejected under 1e−4 of area; `T =
//! normalize(n × up)` (`n × left` when that fails), `B = normalize(T × n)`;
//! a vertex at `d` from the hit takes `u = ½(d·T / ex + 1)`, `v = ½(d·B / ey
//! + 1)`, each clamped to the sprite rectangle (`GenerateUVCoords` X
//! `0x830B6FF8`: the whole bitmap, (0, 0)–(1, 1), without sprites), and moves
//! `bias` along the hit normal, where `bias` is decal 0's `depth bias`, the
//! scenario's `decal depth bias override` when above 0, negated for a
//! reversed decal. The vertex keeps the triangle's normal and `T` as its
//! tangent (`BuildTangentFrame` X `0x830B6EA0`).
//!
//! Definitions (`c_decal_definition::postprocess_block_proc` X
//! `0x831D1DF8`): the cull angle at least 1° (X `0x86DCA688`), the clamp
//! angle at most 89° (X `0x86DCA68C`) and the cull angle, the depth bias at
//! least 0.001, a radius whose upper bound is not above 0 is (0.1, 0.1). A
//! decal of the `render in transparents pass` flag (bit 0,
//! `getRenderTransparents` X `0x830B58F0`) draws in `RenderDecals(true)`,
//! after the lighting (M `0x14025EC50`); the rest in the albedo stage.
//!
//! # What the decals project onto
//!
//! `CollectHavokTriangles` (X `0x830B86F8`) walks the five static
//! environment bodies of the hit's BSP (`getHavokWorldStaticEnvironment
//! RigidBody(bsp, 0..4)`, X `0x82DDF580`: one per collision type), those of
//! collision types 0, 3 and 4 (`ShouldCheckBodyForDecalHit` X `0x830B8CF8`,
//! the body's property 0xFF00), each a `HaloStaticCompoundMeshShape` the
//! prefab builder made from the BSP's serialized Havok data: the level and
//! its instances through `AddHavokInstanceToBSP` (X `0x82DE5C90`), whose
//! warning says instances marked `render only` are kept out of the Havok
//! world. So render-only instances take no decal (kept out here too).
//!
//! # Visibility (`DecalManager::RenderDecals` X `0x82A46458`)
//!
//! The game draws every decal system of its two tables, with no cluster or
//! frustum test (`DecalSystem::Render` X `0x82ACCE48`). The renderer here
//! culls by cluster, so a mesh carries the cluster it is seen from: the one
//! holding a point 5 cm off the hit along its normal ([`decal_hit_cluster`]).
//! The hit itself lies on the surface, where the point test may answer the
//! cluster behind the wall or none (a mesh with no cluster is never drawn
//! by a cluster walk).
//!
//! **Deviations** (named):
//! - The triangles are the level's render geometry (clusters and every
//!   placed instance, prefab instances included, not `render only` or `not
//!   for render`, opaque parts), not the Havok static environment, which is
//!   built from collision the loose prefab bodies do not carry for the merged
//!   instances. Each triangle's normal is its geometric normal turned to
//!   agree with its vertex normals.
//! - The ray is the same triangle soup's, front faces only (`collision_test_
//!   flags_build(8, 1)` not decoded).
//! - `rand()` is a seeded MSVC generator per scenario decal, so a level's
//!   decals are the same at every load.
//! - Sprite rectangles are not read (the whole bitmap): no kit level decal
//!   system names a sprite sheet the scenario decals use [inferred].

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::{RealMatrix4x3, RealPoint3d};
use blam_tags::render_model::GeometryPartType;

use crate::geometry::geometry_definitions::LevelMesh;
use crate::geometry::geometry_sampling::{cross3, dot3, normalize3, quaternion_basis, transform_normal};
use crate::physics::collision_instanced_geometry::to_world;
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::ScenarioDecal;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::{TagProvider, TagRef};

/// `CreateFromScenario`'s limit on a level's static decals.
pub const MAXIMUM_STATIC_DECALS: usize = 2048;
/// The origin's lift along the rotation's up (`ScenarioDecalToDecalInput`).
pub const ORIGIN_LIFT: f32 = 0.1;
/// The ray's length (`ProcessProtoDecal`: `point_from_line3d(.., 1.0)`).
pub const RAY_LENGTH: f32 = 1.0;
/// Half-extents multiplying to less than this make the cheap quad.
pub const CHEAP_QUAD_AREA: f32 = 0.000_6;
/// `CollectHavokTriangles`' point stack (`c_static_stack<real_point3d, 3333>`).
pub const MAXIMUM_POINTS: usize = 3333;
/// How far off its surface, along the hit normal, a decal's cluster is
/// looked up (module doc, *Visibility*).
pub const HIT_CLUSTER_OFFSET: f32 = 0.05;
/// `SetupTriangle`'s smallest triangle area.
pub const MINIMUM_TRIANGLE_AREA: f32 = 0.000_1;
/// `x_cull_angle_min` (X `0x86DCA688`) and `x_clamp_angle_max` (X `0x86DCA68C`), degrees.
pub const CULL_ANGLE_MIN: f32 = 1.0;
pub const CLAMP_ANGLE_MAX: f32 = 89.0;
/// The definition's least depth bias and its default radius.
pub const DEPTH_BIAS_MIN: f32 = 0.001;
pub const RADIUS_DEFAULT: f32 = 0.1;

// ---------------------------------------------------------------- placement

/// What `scenario.decals` holds that the scenario model does not keep: the
/// placement's `force planar` flag and its `cull angle`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4DecalPlacementExtras {
    pub force_planar: bool,
    pub cull_angle: f32,
}

/// `s_create_decal_system`: one scenario decal's creation message.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4DecalInput {
    /// Its index in `level.scenario.decals`.
    pub scenario_decal: u32,
    pub definition: TagRef,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub left: [f32; 3],
    pub scale: [f32; 2],
    pub cull_angle: f32,
    pub force_planar: bool,
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// `ScenarioDecalToDecalInput` then `CreateFromMessage`'s direction rule
/// (module doc); `None` without a definition or rotation.
pub fn scenario_decal_to_decal_input(index: u32, decal: &ScenarioDecal, extras: Halo4DecalPlacementExtras) -> Option<Halo4DecalInput> {
    let definition = decal.definition.clone()?;
    let rotation = decal.rotation?;
    let [_, left, up] = quaternion_basis(rotation);
    let p = xyz(decal.position);
    let mut origin = [p[0] + ORIGIN_LIFT * up[0], p[1] + ORIGIN_LIFT * up[1], p[2] + ORIGIN_LIFT * up[2]];
    let mut direction = [-up[0], -up[1], -up[2]];
    if direction == [0.0, 0.0, 1.0] {
        origin[2] += 0.001;
        direction[2] = -1.0;
    }
    Some(Halo4DecalInput {
        scenario_decal: index,
        definition,
        origin,
        direction,
        left,
        scale: [decal.scale.0, decal.scale.1],
        cull_angle: extras.cull_angle,
        force_planar: extras.force_planar,
    })
}

/// `CreateFromMessage`'s BSP test: no manual BSPs, or one of them active.
pub fn manual_bsps_admit(manual: BspMask, active: BspMask) -> bool {
    manual.is_empty() || manual.0 & active.0 != 0
}

// ---------------------------------------------------------------- definitions

/// One `decals[]` element of a `decal_system`, postprocessed (module doc).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4DecalDefinition {
    pub name: String,
    /// Flag bit 0 `render in transparents pass`: drawn after the lighting.
    pub post_lighting: bool,
    pub radius: (f32, f32),
    /// Degrees.
    pub clamp_angle: f32,
    pub cull_angle: f32,
    pub depth_bias: f32,
}

/// `c_decal_definition::postprocess_block_proc` over one element.
pub fn halo4_decal_definition_read(e: &TagStruct<'_>) -> Halo4DecalDefinition {
    let flags = e.read_int_any("flags").unwrap_or(0);
    let bounds = e.read_real_bounds("radius");
    let (lower, upper) = (bounds.lower, bounds.upper.max(bounds.lower));
    let radius = if upper <= 0.0 { (RADIUS_DEFAULT, RADIUS_DEFAULT) } else { (lower, upper) };
    let cull_angle = e.read_real("cull angle").unwrap_or(90.0).max(CULL_ANGLE_MIN);
    let clamp_angle = e.read_real("clamp angle").unwrap_or(75.0).min(CLAMP_ANGLE_MAX).min(cull_angle);
    Halo4DecalDefinition {
        name: e.read_string_id("decal name").unwrap_or_default(),
        post_lighting: flags & 1 != 0,
        radius,
        clamp_angle,
        cull_angle,
        depth_bias: e.read_real("depth bias").unwrap_or(0.0).max(DEPTH_BIAS_MIN),
    }
}

/// A `decal_system` as the manager reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4DecalSystem {
    pub tag: TagRef,
    /// System flag bit 0 (`get_random_rotation` X `0x830BB7C8`).
    pub random_rotation: bool,
    /// System flag bit 1 (`get_force_planar` X `0x830BACB8`).
    pub force_planar: bool,
    /// `ring buffer size (in triangles)` (multiplayer) and the single
    /// player one (`c_decal_system_definition::GetRingBufferEntries` X
    /// `0x82B2AD68`).
    pub ring_buffer: (i32, i32),
    /// `material shader fade time`, at least 1e−4 (`GetShaderFadeTime` X
    /// `0x830B5918`): the vertex stage's `vsCurrentTimeLifetime.x`.
    pub shader_fade_time: f32,
    pub decals: Vec<Halo4DecalDefinition>,
}

impl Halo4DecalSystem {
    /// The system at `tag` from its root (`c_decal_system_definition::
    /// postprocess_proc` X `0x831D22C8`: a ring buffer under 2 is 16, over
    /// 21,845 is 21,844; a single-player one under 2 is the multiplayer one).
    pub fn read(tag: TagRef, root: &TagStruct<'_>) -> Self {
        let flags = root.read_int_any("flags").unwrap_or(0);
        let int = |needle: &str| root.field_containing(needle).and_then(|f| root.read_int_any(&f.clean_name())).unwrap_or(0) as i32;
        let mut mp = int("ring buffer size (in");
        if mp < 2 {
            mp = 16;
        }
        mp = mp.min(21_844);
        let mut sp = int("ring buffer size single player");
        if sp < 2 {
            sp = mp;
        }
        let decals = root.field("decals").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| halo4_decal_definition_read(&e)).collect()).unwrap_or_default();
        Self {
            tag,
            random_rotation: flags & 1 != 0,
            force_planar: flags & 2 != 0,
            ring_buffer: (mp, sp),
            shader_fade_time: root.read_real("material shader fade time").unwrap_or(0.0).max(0.000_1),
            decals,
        }
    }
}

/// What [`halo4_decals`] reads beyond the level.
#[derive(Debug, Clone, Default)]
pub struct Halo4DecalInputs {
    /// The creation messages, in scenario order, those the BSP test and the
    /// 2,048 limit admit.
    pub decals: Vec<Halo4DecalInput>,
    /// By lowercased tag path.
    pub systems: HashMap<String, Halo4DecalSystem>,
    /// `decal palette[].max static bucket size`, by lowercased path.
    pub bucket_sizes: HashMap<String, i32>,
    /// The scenario's `decal depth bias override` (0: none).
    pub depth_bias_override: f32,
    /// Decals the BSP test or the limit dropped, and those with no
    /// definition or rotation.
    pub gated_out: usize,
    pub unplaceable: usize,
    pub warnings: Vec<String>,
}

impl Halo4DecalInputs {
    pub fn system(&self, r: &TagRef) -> Option<&Halo4DecalSystem> {
        self.systems.get(&r.path.to_ascii_lowercase())
    }

    /// The triangle budget of one decal of `system` (module doc).
    pub fn triangle_budget(&self, system: &Halo4DecalSystem) -> usize {
        let bucket = self.bucket_sizes.get(&system.tag.path.to_ascii_lowercase()).copied().unwrap_or(0);
        let ring = system.ring_buffer.0.max(system.ring_buffer.1).max(bucket).max(0) as usize;
        ring.min(MAXIMUM_POINTS / 3)
    }
}

/// The scenario layers holding decals, in the scenario model's order: the
/// root, then each merged child whose `decals` it took.
fn decal_layers(level: &Level) -> Vec<String> {
    let mut paths = vec![level.scenario.path.clone()];
    paths.extend(level.scenario.merges.sources.iter().filter(|s| s.group == "scenario" && s.blocks.iter().any(|(b, n)| b == "decals" && *n > 0)).map(|s| s.path.clone()));
    paths
}

/// Every system the level's decals name, the placements' extras, the
/// palette's bucket sizes and the depth bias override, read over the
/// scenario layers; then the creation messages.
pub fn halo4_decal_inputs_load(p: &mut dyn TagProvider, level: &Level) -> Halo4DecalInputs {
    let mut out = Halo4DecalInputs::default();
    let mut extras: Vec<Halo4DecalPlacementExtras> = Vec::new();
    for (k, path) in decal_layers(level).into_iter().enumerate() {
        let tag = match p.read_tag_shared("scenario", &path) {
            Ok(t) => t,
            Err(e) => {
                out.warnings.push(format!("scenario {path}: {e}"));
                continue;
            }
        };
        let root = tag.root();
        if k == 0 {
            out.depth_bias_override = root.field_containing("decal depth bias override").and_then(|f| root.read_real(&f.clean_name())).unwrap_or(0.0);
        }
        if let Some(block) = root.field("decals").and_then(|f| f.as_block()) {
            extras.extend(block.iter().map(|e| Halo4DecalPlacementExtras { force_planar: e.read_int_any("flags").unwrap_or(0) & 1 != 0, cull_angle: e.read_real("cull angle").unwrap_or(0.0) }));
        }
        if let Some(block) = root.field("decal palette").and_then(|f| f.as_block()) {
            for e in block.iter() {
                if let Some(r) = e.read_tag_ref_path("reference").filter(|r| !r.is_empty()) {
                    let size = e.read_int_any("max static bucket size").unwrap_or(0) as i32;
                    out.bucket_sizes.entry(r.to_ascii_lowercase()).and_modify(|s| *s = (*s).max(size)).or_insert(size);
                }
            }
        }
    }
    if extras.len() != level.scenario.decals.len() {
        out.warnings.push(format!("decal extras: {} read over the layers for {} scenario decals; flags and cull angles left at 0", extras.len(), level.scenario.decals.len()));
        extras = vec![Halo4DecalPlacementExtras::default(); level.scenario.decals.len()];
    }
    for (i, (decal, extra)) in level.scenario.decals.iter().zip(extras).enumerate() {
        if !manual_bsps_admit(decal.manual_bsps, level.active) || out.decals.len() >= MAXIMUM_STATIC_DECALS {
            out.gated_out += 1;
            continue;
        }
        match scenario_decal_to_decal_input(i as u32, decal, extra) {
            Some(input) => out.decals.push(input),
            None => out.unplaceable += 1,
        }
    }
    for input in &out.decals {
        let key = input.definition.path.to_ascii_lowercase();
        if out.systems.contains_key(&key) {
            continue;
        }
        match p.read_tag_shared(&input.definition.group, &input.definition.path) {
            Ok(tag) => {
                let system = Halo4DecalSystem::read(input.definition.clone(), &tag.root());
                out.systems.insert(key, system);
            }
            Err(e) => out.warnings.push(format!("decal system {}: {e}", input.definition.path)),
        }
    }
    out
}

// ---------------------------------------------------------------- triangles

/// One triangle of the level, world space, with its normal (module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalSourceTriangle {
    pub points: [[f32; 3]; 3],
    pub normal: [f32; 3],
    pub bsp: BspIndex,
}

/// A mesh placed in the level: a cluster's (no transform) or an instance's.
#[derive(Debug, Clone, Copy)]
struct Chunk {
    bsp: BspIndex,
    mesh: u16,
    transform: Option<RealMatrix4x3>,
    centre: [f32; 3],
    radius: f32,
}

/// The level's render triangles, reached through each placed mesh's sphere.
pub struct Halo4DecalGeometry<'a> {
    level: &'a Level,
    chunks: Vec<Chunk>,
}

fn sphere_of(points: impl Iterator<Item = [f32; 3]>) -> Option<([f32; 3], f32)> {
    let points: Vec<[f32; 3]> = points.collect();
    if points.is_empty() {
        return None;
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in &points {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let r = points.iter().map(|p| distance(*p, c)).fold(0.0f32, f32::max);
    Some((c, r))
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub(a, b);
    dot3(d, d).sqrt()
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add_scaled(a: [f32; 3], v: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] + v[0] * k, a[1] + v[1] * k, a[2] + v[2] * k]
}

fn magnitude(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

/// Whether a part's triangles are in the decals' soup: drawn opaque parts.
fn decalable_part(part_type: GeometryPartType) -> bool {
    !matches!(part_type, GeometryPartType::Transparent | GeometryPartType::LightmapOnly)
}

impl<'a> Halo4DecalGeometry<'a> {
    /// Every active BSP's cluster meshes and placed instances (module doc).
    pub fn new(level: &'a Level) -> Self {
        let mut chunks = Vec::new();
        for bsp in level.bsps.iter().filter(|b| level.active.contains(b.index)) {
            let meshes = &bsp.geometry.meshes;
            for cluster in &bsp.structure.clusters {
                let Some(m) = cluster.mesh else { continue };
                let Some(mesh) = meshes.get(usize::from(m)) else { continue };
                let Some((centre, radius)) = sphere_of(mesh.vertices.iter().map(|v| xyz(v.position))) else { continue };
                chunks.push(Chunk { bsp: bsp.index, mesh: m, transform: None, centre, radius });
            }
            for instance in &bsp.structure.instances {
                if instance.flags.render_only || instance.flags.not_for_render {
                    continue;
                }
                let m = instance.mesh.or_else(|| instance.definition.and_then(|d| bsp.structure.definitions.get(usize::from(d))).and_then(|d| d.mesh));
                let Some(m) = m else { continue };
                let Some(mesh) = meshes.get(usize::from(m)) else { continue };
                let t = instance.transform;
                let (centre, radius) = if instance.world_sphere_radius > 0.0 {
                    (xyz(instance.world_sphere_center), instance.world_sphere_radius)
                } else {
                    let Some(s) = sphere_of(mesh.vertices.iter().map(|v| to_world(&t, xyz(v.position)))) else { continue };
                    s
                };
                chunks.push(Chunk { bsp: bsp.index, mesh: m, transform: Some(t), centre, radius });
            }
        }
        Self { level, chunks }
    }

    /// Placed meshes in the soup.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn mesh(&self, chunk: &Chunk) -> Option<&'a LevelMesh> {
        self.level.bsps.iter().find(|b| b.index == chunk.bsp)?.geometry.meshes.get(usize::from(chunk.mesh))
    }

    /// Each triangle of the meshes whose sphere reaches the sphere at
    /// `centre` of `radius`, handed to `visit` (world space).
    pub fn for_each_near(&self, centre: [f32; 3], radius: f32, visit: &mut dyn FnMut(&DecalSourceTriangle)) {
        for chunk in &self.chunks {
            if distance(chunk.centre, centre) > chunk.radius + radius {
                continue;
            }
            let Some(mesh) = self.mesh(chunk) else { continue };
            let point = |i: u32| -> Option<([f32; 3], [f32; 3])> {
                let v = mesh.vertices.get(i as usize)?;
                let (p, n) = (xyz(v.position), [v.normal.i, v.normal.j, v.normal.k]);
                Some(match &chunk.transform {
                    Some(t) => (to_world(t, p), transform_normal(t, n)),
                    None => (p, n),
                })
            };
            for part in mesh.parts.iter().filter(|p| decalable_part(p.part_type)) {
                let start = part.index_start as usize;
                let end = (start + part.index_count as usize).min(mesh.indices.len());
                let Some(indices) = mesh.indices.get(start..end) else { continue };
                for t in indices.as_chunks::<3>().0 {
                    let (Some(a), Some(b), Some(c)) = (point(t[0]), point(t[1]), point(t[2])) else { continue };
                    let Some(triangle) = source_triangle([a.0, b.0, c.0], [a.1, b.1, c.1], chunk.bsp) else { continue };
                    if closest_distance(&triangle.points, centre) <= radius {
                        visit(&triangle);
                    }
                }
            }
        }
    }
}

/// A triangle with its geometric normal turned to agree with its vertex
/// normals; `None` when degenerate.
pub fn source_triangle(points: [[f32; 3]; 3], normals: [[f32; 3]; 3], bsp: BspIndex) -> Option<DecalSourceTriangle> {
    let g = cross3(sub(points[1], points[0]), sub(points[2], points[0]));
    let length = magnitude(g);
    if length <= 1e-12 || !length.is_finite() {
        return None;
    }
    let mut normal = [g[0] / length, g[1] / length, g[2] / length];
    let s = [normals[0][0] + normals[1][0] + normals[2][0], normals[0][1] + normals[1][1] + normals[2][1], normals[0][2] + normals[1][2] + normals[2][2]];
    if dot3(normal, s) < 0.0 {
        normal = [-normal[0], -normal[1], -normal[2]];
    }
    Some(DecalSourceTriangle { points, normal, bsp })
}

/// The distance from `p` to the nearest point of triangle `t` (Ericson's
/// closest point on a triangle).
pub fn closest_distance(t: &[[f32; 3]; 3], p: [f32; 3]) -> f32 {
    let [a, b, c] = *t;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot3(ab, ap), dot3(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return distance(p, a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot3(ab, bp), dot3(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return distance(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return distance(p, add_scaled(a, ab, v));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot3(ab, cp), dot3(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return distance(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return distance(p, add_scaled(a, ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return distance(p, add_scaled(b, sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    distance(p, add_scaled(add_scaled(a, ab, v), ac, w))
}

/// Where along `origin + t·segment` (t in [0, 1]) the segment crosses the
/// front of `triangle` (its normal against the segment), if it does.
pub fn segment_hits_front(triangle: &DecalSourceTriangle, origin: [f32; 3], segment: [f32; 3]) -> Option<f32> {
    if dot3(triangle.normal, segment) >= 0.0 {
        return None;
    }
    let [a, b, c] = triangle.points;
    let (e1, e2) = (sub(b, a), sub(c, a));
    let h = cross3(segment, e2);
    let det = dot3(e1, h);
    if det.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / det;
    let s = sub(origin, a);
    let u = f * dot3(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = f * dot3(segment, q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * dot3(e2, q);
    (0.0..=1.0).contains(&t).then_some(t)
}

/// A ray's hit: the point, the triangle's normal, its BSP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalHit {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub bsp: BspIndex,
}

impl Halo4DecalGeometry<'_> {
    /// The nearest front-face hit along `origin + t·segment`.
    pub fn cast(&self, origin: [f32; 3], segment: [f32; 3]) -> Option<DecalHit> {
        let half = magnitude(segment) / 2.0;
        let middle = add_scaled(origin, segment, 0.5);
        let mut best: Option<(f32, DecalHit)> = None;
        self.for_each_near(middle, half, &mut |triangle| {
            if let Some(t) = segment_hits_front(triangle, origin, segment)
                && best.is_none_or(|(b, _)| t < b)
            {
                best = Some((t, DecalHit { point: add_scaled(origin, segment, t), normal: triangle.normal, bsp: triangle.bsp }));
            }
        });
        best.map(|(_, hit)| hit)
    }
}

// ---------------------------------------------------------------- the mesh

/// One decal vertex (`rasterizer_vertex_world` as the decal manager fills
/// it: position, UV, normal, tangent; the creation time in `position.w` is
/// the renderer's).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4DecalVertex {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
}

/// One decal of one scenario decal: its triangles (a list, three vertices
/// each) and how they came.
#[derive(Debug, Clone, Default)]
pub struct Halo4DecalMesh {
    pub scenario_decal: u32,
    pub definition: TagRef,
    /// Its decal in the system's `decals[]`.
    pub decal_index: u16,
    pub bsp: BspIndex,
    /// The active BSP and cluster holding the hit.
    pub hit_cluster: Option<(BspIndex, u16)>,
    pub hit_point: [f32; 3],
    pub hit_normal: [f32; 3],
    /// `(ex, ey)`.
    pub extents: [f32; 2],
    pub cheap_quad: bool,
    pub reversed: bool,
    pub post_lighting: bool,
    /// Triangles collected before clipping (0 for a cheap quad).
    pub gathered: usize,
    pub vertices: Vec<Halo4DecalVertex>,
}

/// MSVC's `rand()` (`214013·s + 2531011`, bits 16–30), seeded per decal.
#[derive(Debug, Clone, Copy)]
pub struct DecalRand(pub u32);

impl DecalRand {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
        (self.0 >> 16) & 0x7FFF
    }
}

/// `safe_generate_orthogonal_vector_up` (X `0x82B09868`).
pub fn safe_generate_orthogonal_vector_up(forward: [f32; 3], hint: [f32; 3]) -> [f32; 3] {
    let up = if dot3(hint, forward).abs() >= 0.9 { cross3(forward, [-1.0, 0.0, 0.0]) } else { cross3(forward, hint) };
    let up = normalize3(up);
    if magnitude(up) <= 0.995 || !up.iter().all(|v| v.is_finite()) { [0.0, 0.0, 1.0] } else { up }
}

/// The box a decal clips to: its centre, axes and half-sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalBox {
    pub centre: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    pub normal: [f32; 3],
    pub extents: [f32; 2],
}

impl DecalBox {
    /// `ClipAndSubmitMesh`'s six planes, as (axis, half-size).
    fn planes(&self) -> [([f32; 3], f32); 3] {
        let [ex, ey] = self.extents;
        [(self.left, ex), (self.up, ey), (self.normal, ex.min(ey))]
    }

    /// `ClipPolygon`: `polygon` inside the box (Sutherland–Hodgman), empty
    /// when nothing is.
    pub fn clip(&self, polygon: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let mut out: Vec<[f32; 3]> = polygon.to_vec();
        for (axis, half) in self.planes() {
            for sign in [1.0f32, -1.0] {
                // Keep `sign·(p − c)·axis ≤ half`.
                let side = |p: [f32; 3]| half - sign * dot3(sub(p, self.centre), axis);
                let input = std::mem::take(&mut out);
                for (i, &p) in input.iter().enumerate() {
                    let q = input[(i + 1) % input.len()];
                    let (sp, sq) = (side(p), side(q));
                    if sp >= 0.0 {
                        out.push(p);
                    }
                    if (sp >= 0.0) != (sq >= 0.0) {
                        let t = sp / (sp - sq);
                        out.push(add_scaled(p, sub(q, p), t));
                    }
                }
                if out.len() < 3 {
                    return Vec::new();
                }
            }
        }
        out
    }
}

/// `SetupTriangle` for one fanned triangle (module doc); `None` when it is
/// rejected.
pub fn setup_triangle(points: [[f32; 3]; 3], bx: &DecalBox, bias: f32) -> Option<[Halo4DecalVertex; 3]> {
    let [p0, p1, p2] = points;
    let c = cross3(sub(p2, p0), sub(p1, p0));
    if 0.5 * magnitude(c) < MINIMUM_TRIANGLE_AREA {
        return None;
    }
    // The fan keeps the source triangle's winding reversed (`CollectHavokTriangles`
    // pushes v2, v1, v0), so this cross product is the source's normal.
    let n = normalize3(c);
    let mut t = cross3(n, bx.up);
    if dot3(t, t) < 0.000_1 {
        t = cross3(n, bx.left);
        if dot3(t, t) < 0.000_1 {
            return None;
        }
    }
    let t = normalize3(t);
    let b = cross3(t, n);
    if dot3(b, b) < 0.000_1 {
        return None;
    }
    let b = normalize3(b);
    let [ex, ey] = bx.extents;
    let vertex = |p: [f32; 3]| {
        let d = sub(p, bx.centre);
        let u = (0.5 * (dot3(d, t) / ex + 1.0)).clamp(0.0, 1.0);
        let v = (0.5 * (dot3(d, b) / ey + 1.0)).clamp(0.0, 1.0);
        Halo4DecalVertex { position: add_scaled(p, bx.normal, bias), texcoord: [u, v], normal: n, tangent: t }
    };
    Some([vertex(p0), vertex(p1), vertex(p2)])
}

/// `BuildCheapQuadGeometry` (module doc): two triangles.
pub fn cheap_quad(bx: &DecalBox, bias: f32) -> Vec<Halo4DecalVertex> {
    let centre = add_scaled(bx.centre, bx.normal, bias);
    let [ex, ey] = bx.extents;
    // The matrix (forward = normal, up = up) has left = up × normal.
    let left = normalize3(cross3(bx.up, bx.normal));
    let tangent = normalize3(cross3(bx.normal, bx.up));
    let corner = |l: f32, u: f32, uv: [f32; 2]| Halo4DecalVertex { position: add_scaled(add_scaled(centre, left, l), bx.up, u), texcoord: uv, normal: bx.normal, tangent };
    let q = [corner(-ex, -ey, [1.0, 0.0]), corner(ex, -ey, [0.0, 0.0]), corner(ex, ey, [0.0, 1.0]), corner(-ex, ey, [1.0, 1.0])];
    vec![q[0], q[1], q[2], q[0], q[2], q[3]]
}

/// Why a scenario decal made no mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo4DecalMiss {
    NoSystem,
    NoHit,
}

/// A decal's radius (`ProcessProtoDecal` X `0x830BAF88`): decal `i`'s lower
/// bound plus decal 0's span times `(rand() % 100) · 0.01`.
pub fn decal_radius(lower: f32, span: f32, rand: u32) -> f32 {
    lower + span * (rand % 100) as f32 * 0.01
}

/// The cluster a decal is drawn with (module doc, *Visibility*): the one
/// holding a point [`HIT_CLUSTER_OFFSET`] off the hit along its normal, on
/// the side the decal faces; the hit's own, then the far side's, when that
/// point is in none.
pub fn decal_hit_cluster(level: &Level, point: [f32; 3], normal: [f32; 3]) -> Option<(BspIndex, u16)> {
    let at = |k: f32| {
        let p = add_scaled(point, normal, k);
        level.collision.cluster_at(level.active, RealPoint3d { x: p[0], y: p[1], z: p[2] }).map(|c| (c.bsp, c.cluster))
    };
    at(HIT_CLUSTER_OFFSET).or_else(|| at(0.0)).or_else(|| at(-HIT_CLUSTER_OFFSET))
}

/// The meshes of one creation message (`ProcessProtoDecal` and
/// `BuildDecalGeometry`, module doc).
pub fn halo4_decal_meshes(geometry: &Halo4DecalGeometry<'_>, inputs: &Halo4DecalInputs, input: &Halo4DecalInput) -> Result<Vec<Halo4DecalMesh>, Halo4DecalMiss> {
    let system = inputs.system(&input.definition).ok_or(Halo4DecalMiss::NoSystem)?;
    let direction = normalize3(input.direction);
    let forward = [direction[0] * RAY_LENGTH, direction[1] * RAY_LENGTH, direction[2] * RAY_LENGTH];
    let (hit, reversed) = match geometry.cast(input.origin, forward) {
        Some(hit) => (hit, false),
        None => (geometry.cast(input.origin, [-forward[0], -forward[1], -forward[2]]).ok_or(Halo4DecalMiss::NoHit)?, true),
    };
    let scale = if input.scale[0].abs() < 0.000_1 || input.scale[1].abs() < 0.000_1 { [1.0, 1.0] } else { input.scale };
    let left = if magnitude(input.left) > 0.000_1 { input.left } else { safe_generate_orthogonal_vector_up(hit.normal, [0.0, 1.0, 0.0]) };
    let up = safe_generate_orthogonal_vector_up(hit.normal, left);
    let hit_cluster = decal_hit_cluster(geometry.level, hit.point, hit.normal);
    let fan_bias = {
        let base = system.decals.first().map_or(DEPTH_BIAS_MIN, |d| d.depth_bias);
        let base = if inputs.depth_bias_override > 0.0 { inputs.depth_bias_override } else { base };
        if reversed { -base } else { base }
    };
    let budget = inputs.triangle_budget(system);
    let mut rand = DecalRand(input.scenario_decal);
    let mut out = Vec::new();
    // `ProcessProtoDecal` reads the radius range of decal 0 (the system's
    // first, fetched before the loop) and the lower bound of decal `i`.
    let span = system.decals.first().map_or(0.0, |d| d.radius.1 - d.radius.0);
    for (i, decal) in system.decals.iter().enumerate() {
        let radius = decal_radius(decal.radius.0, span, rand.next_u32());
        let extents = [radius * scale[0], radius * scale[1]];
        let bx = DecalBox { centre: hit.point, left, up, normal: hit.normal, extents };
        let cull = if input.cull_angle.abs() > 0.000_1 { input.cull_angle } else { decal.cull_angle };
        let cheap = extents[0] * extents[1] < CHEAP_QUAD_AREA || system.force_planar || input.force_planar;
        let (vertices, gathered) = if cheap {
            (cheap_quad(&bx, decal.depth_bias), 0)
        } else {
            let reach = (extents[0] * extents[0] + extents[1] * extents[1]).sqrt();
            let mut kept: Vec<DecalSourceTriangle> = Vec::new();
            geometry.for_each_near(hit.point, reach, &mut |triangle| {
                if kept.len() < budget && dot3(triangle.normal, hit.normal).clamp(-1.0, 1.0).acos().to_degrees() < cull {
                    kept.push(*triangle);
                }
            });
            let mut vertices = Vec::new();
            for triangle in &kept {
                // Stored v2, v1, v0 (`CollectHavokTriangles`), so that
                // `SetupTriangle`'s cross product is the source's normal:
                // here the order that gives the oriented normal.
                let [a, b, c] = triangle.points;
                let g = cross3(sub(b, a), sub(c, a));
                let polygon = if dot3(g, triangle.normal) >= 0.0 { bx.clip(&[c, b, a]) } else { bx.clip(&[a, b, c]) };
                for k in 2..polygon.len() {
                    if let Some(made) = setup_triangle([polygon[0], polygon[k - 1], polygon[k]], &bx, fan_bias) {
                        vertices.extend_from_slice(&made);
                    }
                }
            }
            (vertices, kept.len())
        };
        out.push(Halo4DecalMesh {
            scenario_decal: input.scenario_decal,
            definition: input.definition.clone(),
            decal_index: i as u16,
            bsp: hit.bsp,
            hit_cluster,
            hit_point: hit.point,
            hit_normal: hit.normal,
            extents,
            cheap_quad: cheap,
            reversed,
            post_lighting: decal.post_lighting,
            gathered,
            vertices,
        });
    }
    Ok(out)
}

/// What [`halo4_decals`] made, counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4DecalCounts {
    /// Creation messages, and those dropped before (BSP test, limit, no
    /// definition or rotation).
    pub placements: usize,
    pub gated_out: usize,
    pub no_system: usize,
    pub no_hit: usize,
    /// Hits found by the reversed ray.
    pub reversed: usize,
    pub cheap_quads: usize,
    pub clipped: usize,
    /// Meshes with no triangle left.
    pub empty: usize,
    pub post_lighting: usize,
    pub triangles: usize,
}

/// Every scenario decal's meshes.
#[derive(Debug, Clone, Default)]
pub struct Halo4Decals {
    /// Non-empty meshes only.
    pub meshes: Vec<Halo4DecalMesh>,
    pub counts: Halo4DecalCounts,
    pub warnings: Vec<String>,
}

/// Every creation message of `inputs` projected onto `level`.
pub fn halo4_decals(level: &Level, inputs: &Halo4DecalInputs) -> Halo4Decals {
    let geometry = Halo4DecalGeometry::new(level);
    let mut out = Halo4Decals { warnings: inputs.warnings.clone(), ..Halo4Decals::default() };
    out.counts.placements = inputs.decals.len();
    out.counts.gated_out = inputs.gated_out + inputs.unplaceable;
    for input in &inputs.decals {
        match halo4_decal_meshes(&geometry, inputs, input) {
            Ok(meshes) => {
                for mesh in meshes {
                    if mesh.vertices.is_empty() {
                        out.counts.empty += 1;
                        continue;
                    }
                    out.counts.reversed += usize::from(mesh.reversed);
                    out.counts.cheap_quads += usize::from(mesh.cheap_quad);
                    out.counts.clipped += usize::from(!mesh.cheap_quad);
                    out.counts.post_lighting += usize::from(mesh.post_lighting);
                    out.counts.triangles += mesh.vertices.len() / 3;
                    out.meshes.push(mesh);
                }
            }
            Err(Halo4DecalMiss::NoSystem) => out.counts.no_system += 1,
            Err(Halo4DecalMiss::NoHit) => out.counts.no_hit += 1,
        }
    }
    out
}

/// [`halo4_decal_inputs_load`] then [`halo4_decals`].
pub fn halo4_decals_load(p: &mut dyn TagProvider, level: &Level) -> (Halo4DecalInputs, Halo4Decals) {
    let inputs = halo4_decal_inputs_load(p, level);
    let decals = halo4_decals(level, &inputs);
    (inputs, decals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealQuaternion;

    fn floor_box(extents: [f32; 2]) -> DecalBox {
        DecalBox { centre: [0.0; 3], left: [0.0, 1.0, 0.0], up: [-1.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], extents }
    }

    /// The identity rotation's decal looks down: origin 0.1 above, direction
    /// −z, left +y; a decal turned to look straight up takes the engine's
    /// special case (the control: any other direction is kept).
    #[test]
    fn the_input_lifts_the_origin_and_looks_down_the_rotation() {
        let decal = ScenarioDecal {
            definition: Some(TagRef { group: "decal_system".into(), path: "d".into() }),
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            rotation: Some(RealQuaternion::IDENTITY),
            yaw_pitch: None,
            scale: (2.0, 3.0),
            manual_bsps: BspMask::EMPTY,
        };
        let input = scenario_decal_to_decal_input(7, &decal, Halo4DecalPlacementExtras { force_planar: true, cull_angle: 45.0 }).unwrap();
        assert!((input.origin[2] - 3.1).abs() < 1e-6 && input.direction == [0.0, 0.0, -1.0] && input.left == [0.0, 1.0, 0.0]);
        assert_eq!((input.scale, input.cull_angle, input.force_planar, input.scenario_decal), ([2.0, 3.0], 45.0, true, 7));
        // Half a turn about x: up is −z, so the direction is exactly +z.
        let flipped = ScenarioDecal { rotation: Some(RealQuaternion { i: 1.0, j: 0.0, k: 0.0, w: 0.0 }), ..decal.clone() };
        let input = scenario_decal_to_decal_input(0, &flipped, Halo4DecalPlacementExtras::default()).unwrap();
        assert_eq!(input.direction, [0.0, 0.0, -1.0], "(0, 0, 1) becomes (0, 0, −1)");
        assert!((input.origin[2] - (3.0 - 0.1 + 0.001)).abs() < 1e-5);
        assert!(scenario_decal_to_decal_input(0, &ScenarioDecal { rotation: None, ..decal }, Halo4DecalPlacementExtras::default()).is_none());
    }

    #[test]
    fn manual_bsps_gate_only_when_set() {
        assert!(manual_bsps_admit(BspMask::EMPTY, BspMask::single(0)));
        assert!(manual_bsps_admit(BspMask::single(1).with(2), BspMask::single(2)));
        assert!(!manual_bsps_admit(BspMask::single(1), BspMask::single(0)), "the control: a decal for another BSP");
    }

    /// The orthogonal up: perpendicular to the forward and the hint; a hint
    /// along the forward takes the backward axis instead.
    #[test]
    fn the_orthogonal_up_is_the_engines() {
        assert_eq!(safe_generate_orthogonal_vector_up([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]);
        let along = safe_generate_orthogonal_vector_up([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
        assert_eq!(along, [0.0, -1.0, 0.0], "z × −x");
        assert_eq!(safe_generate_orthogonal_vector_up([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], "x × −x fails: world up");
    }

    /// A floor triangle larger than the box clips to the box's square; one
    /// wholly outside clips to nothing (the control).
    #[test]
    fn the_box_clips_to_its_extents() {
        let bx = floor_box([1.0, 0.5]);
        let big = [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]];
        let clipped = bx.clip(&big);
        assert!(clipped.len() >= 4);
        for p in &clipped {
            assert!(p[1].abs() <= 1.0 + 1e-5 && p[0].abs() <= 0.5 + 1e-5, "{p:?}");
        }
        assert!(bx.clip(&[[5.0, 5.0, 0.0], [6.0, 5.0, 0.0], [5.0, 6.0, 0.0]]).is_empty());
        // Past the depth half-size (min(ex, ey) = 0.5) along the normal.
        assert!(bx.clip(&[[0.0, 0.0, 0.6], [0.1, 0.0, 0.6], [0.0, 0.1, 0.6]]).is_empty());
    }

    /// `SetupTriangle`'s UVs: the box's corners map to the unit square's,
    /// u running against left (T = n × up = −left), v along up; the vertex
    /// moves the bias along the normal; a sliver is rejected (the control).
    #[test]
    fn setup_maps_the_box_onto_the_unit_square() {
        let bx = floor_box([1.0, 2.0]);
        // Wound so that (p2 − p0) × (p1 − p0) is +z.
        let made = setup_triangle([[0.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &bx, 0.01).unwrap();
        assert_eq!(made[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(made[0].tangent, [0.0, -1.0, 0.0], "T = n × up = −left");
        assert_eq!(made[0].texcoord, [0.5, 0.5]);
        assert_eq!(made[1].texcoord, [0.5, 1.0], "a step along up (−x) raises v");
        assert_eq!(made[2].texcoord, [0.0, 0.5], "a step along left lowers u");
        assert!((made[0].position[2] - 0.01).abs() < 1e-7);
        assert!(setup_triangle([[0.0; 3], [0.001, 0.0, 0.0], [0.0, 0.001, 0.0]], &bx, 0.0).is_none());
    }

    /// The cheap quad: its corners at ±ex along left and ±ey along up with
    /// the engine's UVs, and the same UV rule `SetupTriangle` gives (the
    /// two paths agree on a point).
    #[test]
    fn the_cheap_quad_agrees_with_the_clipped_rule() {
        let bx = floor_box([1.0, 2.0]);
        let quad = cheap_quad(&bx, 0.0);
        assert_eq!(quad.len(), 6);
        assert_eq!(quad[0].position, [2.0, -1.0, 0.0], "−ex left, −ey up");
        assert_eq!(quad[0].texcoord, [1.0, 0.0]);
        let clipped = setup_triangle([quad[0].position, quad[2].position, quad[1].position], &bx, 0.0).unwrap();
        assert_eq!(clipped[0].texcoord, quad[0].texcoord);
        assert_eq!(clipped[0].tangent, quad[0].tangent);
    }

    /// A segment crosses a triangle's front only: the same segment from
    /// behind misses (the control).
    #[test]
    fn segments_hit_front_faces_only() {
        let t = source_triangle([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]; 3], 0).unwrap();
        assert_eq!(t.normal, [0.0, 0.0, 1.0]);
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, 0.5], [0.0, 0.0, -1.0]), Some(0.5));
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, -0.5], [0.0, 0.0, 1.0]), None);
        assert_eq!(segment_hits_front(&t, [0.0, 0.0, 2.0], [0.0, 0.0, -1.0]), None, "short of it");
        // The vertex normals turn a clockwise triangle's normal.
        let turned = source_triangle([[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0]], [[0.0, 0.0, 1.0]; 3], 0).unwrap();
        assert_eq!(turned.normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn closest_distance_reaches_faces_edges_and_corners() {
        let t = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!((closest_distance(&t, [0.2, 0.2, 3.0]) - 3.0).abs() < 1e-6);
        assert!((closest_distance(&t, [-1.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((closest_distance(&t, [1.0, 1.0, 0.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    /// MSVC's sequence from seed 1 (41, 18467, 6334): the radius draw is
    /// `rand() % 100`.
    #[test]
    fn the_radius_span_is_decal_zeros() {
        // rand() % 100 = 50: half of decal 0's span over decal i's lower bound.
        assert!((decal_radius(0.1, 0.2, 150) - 0.2).abs() < 1e-6);
        assert_eq!(decal_radius(0.3, 0.0, 77), 0.3, "no span: the lower bound alone");
        assert_ne!(decal_radius(0.1, 0.2, 150), decal_radius(0.1, 0.4, 150), "the span decides");
    }

    #[test]
        fn rand_is_msvcs() {
        let mut r = DecalRand(1);
        assert_eq!([r.next_u32(), r.next_u32(), r.next_u32()], [41, 18467, 6334]);
    }
}
