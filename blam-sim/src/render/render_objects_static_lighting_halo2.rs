//! Halo 2 object lighting in a level: the light on the surface that an
//! object's rays meet, mapped through the level's `chocolate_mountain` into
//! the 80-byte render lighting record the shaders read
//! (`objects\object_lights.cpp`). No Ares counterpart. Addresses with M are
//! `halo2_tag_test.exe`'s, the others Sapien's.
//!
//! # Which light an object gets (`0xA5DBC0`, M `0x8FF190`)
//!
//! 1. Where the BSP's lightmaps are not available (`render_lightmaps_available`
//!    `0xA86CB0`) the game writes nothing and reports success: the zeroed
//!    radiosity of a new render state is mapped.
//! 2. Rays from the center of its bounding sphere, begun 0.001 of themselves
//!    behind it (`0xA5C210`): one (0, 0, -10), or five for a definition with
//!    `search cardinal direction lightmaps on failure`, +-10 along x and y and
//!    40 down. The first that meets a surface decides. When all five fail the
//!    game casts the single one too and does not count what it finds.
//! 3. A ray meets the level ([`sample_ray`]) or another object, whichever is
//!    nearer (`Halo2ObjectLighter::met`).
//! 4. What flies, and found no light below, takes the sky's
//!    (`Halo2ObjectLighter::sky_light`).
//! 5. Else the record stays what a new render state holds,
//!    [`Halo2RenderLighting::render_default`].
//!
//! An object with `use static massive lightmap sample` that is created at map
//! load has the mean of 64 rays instead, and keeps it wherever it goes
//! (`mean_light`).
//!
//! The mapping (`object_lighting_from_radiosity` M `0x8FC300`,
//! `object_lighting_apply_global_lighting` M `0x8FCD70`,
//! `object_lighting_exclude_from_up` M `0x8FFBF0`) is ported as read; see
//! [`object_lighting_from_radiosity`].
//!
//! Not modelled: that a second and later sample of an object meets scenery
//! and machines alone (a still level shows the first), and the blend of a
//! moving object toward its newest sample, which an edit never starts.

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

use blam_tags::TagStruct;
use blam_tags::math::RealEulerAngles3d;
use blam_tags::math::color_math::{rgb_color_to_pixel32_halo2, rgb_luminance_halo2};
use blam_tags::math::matrix_math::{euler_basis, transform_point, transform_vector};
use blam_tags::math::real_math::{BoundingSphere, length, lerp_points, plus, plus_scaled, saturate, scaled, unit_by_reciprocal};
use blam_tags::render_geometry::{GeometryParams, GeometryPiece, RenderGeometry, RenderMeshView, TriangleHit, VertexStream};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::surroundings::SurroundingLight;
use crate::geometry::geometry_definitions_halo2::{H2Prt, h2_prt_lighting};
use crate::geometry::geometry_sampling::{StoredTexels, sampled_bsps, shade, vertices_of};
use crate::geometry::geometry_sampling_halo2::{
    Halo2Sampling, Halo2TriangleHit, RaySample, halo2_sampling_load, halo2_texel, lightmaps_available, sample_ray, shader_diffuse_map,
};
use crate::geometry::render_geometry::shown_meshes;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel};
use crate::objects::object_lighting_flags::ObjectLightmapMode;
use crate::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType, halo2_created_at_map_load};
use crate::objects::object_states::ObjectLight;
use crate::physics::collision_bsp::{CollisionSurface, CollisionTestFlags};
use crate::physics::collisions::{LeafLocator, LevelCollision, LevelHit};
use crate::render::chocolate_mountain_definitions::{ChocolateMountain, MappingFunction};
use crate::render::render_objects_static_lighting::{GameLighting, LightRay, LightingScene, MetObject, Subject, Unlit};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures_halo2::H2Probes;
use crate::tag_files::Tags;

// ---------------------------------------------------------------- the record

/// The 80-byte render lighting block (`render_lighting`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2RenderLighting {
    pub ambient: [f32; 3],
    pub shadow_direction: [f32; 3],
    /// The length of the sampled incident vector.
    pub accuracy: f32,
    pub shadow_opacity: f32,
    pub primary_color: [f32; 3],
    pub primary_direction: [f32; 3],
    pub secondary_color: [f32; 3],
    pub secondary_direction: [f32; 3],
}

impl Halo2RenderLighting {
    /// `render_lighting_default` (M `0x69DC80`): what a new render state
    /// holds before its first update, and what the sky and effects draw with.
    pub fn render_default() -> Self {
        let pitch = -1.256_637_f32;
        let primary = [pitch.cos(), 0.0, pitch.sin()];
        Halo2RenderLighting {
            ambient: [0.09; 3],
            shadow_direction: primary,
            accuracy: 0.4,
            shadow_opacity: 0.4,
            primary_color: [0.12; 3],
            primary_direction: primary,
            secondary_color: [0.09; 3],
            secondary_direction: [-primary[0], -primary[1], -primary[2]],
        }
    }

    /// The NULL record clusters draw with in lightmap mode 3: every color
    /// and vector black.
    pub fn null() -> Self {
        Halo2RenderLighting {
            ambient: [0.0; 3],
            shadow_direction: [0.0; 3],
            accuracy: 0.0,
            shadow_opacity: 0.0,
            primary_color: [0.0; 3],
            primary_direction: [0.0; 3],
            secondary_color: [0.0; 3],
            secondary_direction: [0.0; 3],
        }
    }
}

/// A 20-byte radiosity sample: incident vector (its length is the accuracy),
/// diffuse color and lightmap color, the two colors as pixel32.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo2Radiosity {
    pub incident: [f32; 3],
    pub diffuse: [f32; 3],
    pub lightmap: [f32; 3],
}

/// `real_rgb_color` → pixel32 → `real_rgb_color`: a byte a channel, after the
/// clamp the sampler applies (Sapien `0xA5C5A0`).
pub fn pixel32_round_trip(c: [f32; 3]) -> [f32; 3] {
    rgb_color_to_pixel32_halo2(c.map(|v| v.clamp(0.0, 1.0))).map(|byte| f32::from(byte) / 255.0)
}

// ---------------------------------------------------------------- chocolate mountain

fn evaluate(f: &MappingFunction, x: f32) -> f32 {
    // `c_function_definition::evaluate(x, 1.0)` then its output range
    // (M `0x5CF760`, `0x5D1010`); a missing function reads 0.
    f.as_ref().map_or(0.0, |f| f.evaluate_scalar(x, 1.0))
}

/// The global lighting a level maps with: the scenario's `global lighting`,
/// else the globals' `default global lighting` (M `0x8FC300`).
pub(crate) fn level_global_lighting(level: &Level, tags: &Tags) -> Option<Arc<ChocolateMountain>> {
    let lighting = level.scenario.settings.global_lighting.clone().or_else(|| {
        let globals = tags.noted(tags.tag((b"matg", r"globals\globals")))?;
        let root = globals.root();
        let lighting = root.reference("default global lighting")?;
        Some(TagReference { group: Some(lighting.group), path: lighting.name.to_owned() })
    })?;
    tags.noted(tags.runtime::<ChocolateMountain>(&lighting, &()))
}

// ---------------------------------------------------------------- the mapping

fn clamp3(c: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> [f32; 3] {
    // `lo <= c ? min(hi, c) : lo`, as the game's per-channel test.
    [0, 1, 2].map(|i| if lo[i] <= c[i] { hi[i].min(c[i]) } else { lo[i] })
}

/// `object_lighting_exclude_from_up` (M `0x8FFBF0`): `|z|` is limited to
/// `cos(angle)` (sign kept); the horizontal part is normalized (a vector with
/// no horizontal part, both components under 0.01, becomes +x) and scaled so
/// the result is unit length. `angle` in radians, taken by `cos` as given.
fn exclude_from_up(n: [f32; 3], angle: f32) -> [f32; 3] {
    let c = angle.cos();
    let mut z = n[2];
    if z.abs() > c {
        z = if n[2] < 0.0 { -c } else { c };
    }
    let (mut x, mut y) = (n[0], n[1]);
    let h = (x * x + y * y).sqrt();
    if (x.abs() < 0.01 && y.abs() < 0.01) || h < 1e-4 {
        x = 1.0;
        y = 0.0;
    } else {
        x /= h;
        y /= h;
    }
    let r = (1.0 - z * z).max(0.0).sqrt();
    [x * r, y * r, z]
}

/// A rotation of `v` about world up by `angle` radians `[inferred: the up
/// vector and the sense of M 0x421A90]`.
fn rotate_about_up(v: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = angle.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

/// `object_lighting_from_radiosity` (M `0x8FC300`) for Halo 2 object type
/// index `type_index` (biped 0 … creature 12). With an element of `global`
/// for the type, `object_lighting_apply_global_lighting` (M `0x8FCD70`):
///
/// - `L` = lightmap color + `Lightmap brightness offset`; `a` = accuracy;
///   `n̂` = the incident vector normalized;
/// - primary color = clamp(L, primary min, max) × f_primary(a); direction =
///   −exclude(n̂, exclusion angle × π/180);
/// - secondary color = (clamp(L, sec. lightmap) × clamp(D, sec. diffuse) ×
///   a² + clamp(L, primary) × (1 − a²)) × f_secondary(a); direction =
///   exclude(n̂) rotated about up by `z axis rotation` × π/180;
/// - ambient = clamp(L, ambient min, max) × f_ambient(lum L) × 1.4 ×
///   (1 − (0.1a + 0.6));
/// - shadow direction = −n̂ with z forced to at most −0.75, renormalized;
///   opacity = f_shadows(clamp01(2 lum D)).
///
/// Without one, the hard-coded fallback: exclusion 15 **radians** (passed to
/// `cos` unconverted), rotation 5°, `D' = clamp(D, 0.25, 0.75)`,
/// primary `L (0.4 + 0.05a)`, secondary `(L(1 − a²) + 2 clamp01(2 L D') a²)
/// (0.4 − 0.05a)`, ambient `L (1 − (0.1a + 0.6)) (0.7 + (k − 0.7) lum L)`
/// with k = 1.18 for biped, vehicle, weapon (type ≤ 2), else 0.75; shadow
/// direction `normalize(−n̂ with z doubled)`, opacity 1 `[inferred: the
/// scale factors after the decompiled part]`. The three colors
/// end clamped to [0, 1].
pub fn object_lighting_from_radiosity(r: &Halo2Radiosity, global: Option<&ChocolateMountain>, type_index: u32) -> Halo2RenderLighting {
    map_radiosity(r, global, type_index, true)
}

/// [`object_lighting_from_radiosity`]. `from_up`: whether the lights are kept
/// away from straight up and down ([`exclude_from_up`]).
fn map_radiosity(r: &Halo2Radiosity, global: Option<&ChocolateMountain>, type_index: u32, from_up: bool) -> Halo2RenderLighting {
    let a = length(r.incident);
    let n = unit_by_reciprocal(r.incident);
    let apart = |angle: f32| if from_up { exclude_from_up(n, angle) } else { n };
    let d = r.diffuse;
    let mut out = Halo2RenderLighting::null();
    out.accuracy = a;
    let a2 = a * a;
    if let Some(e) = global.and_then(|g| g.element_for(type_index)) {
        let l = r.lightmap.map(|c| c + e.brightness_offset);
        let primary = clamp3(l, e.primary_min, e.primary_max);
        let dir = apart(e.primary_exclusion_angle.to_radians());
        out.primary_direction = dir.map(|x| -x);
        let lm = clamp3(l, e.secondary_min_lightmap, e.secondary_max_lightmap);
        let df = clamp3(d, e.secondary_min_diffuse, e.secondary_max_diffuse);
        let secondary = [0, 1, 2].map(|i| lm[i] * df[i] * a2 + primary[i] * (1.0 - a2));
        out.secondary_direction = rotate_about_up(dir, e.secondary_z_rotation.to_radians());
        let ambient = clamp3(l, e.ambient_min, e.ambient_max);
        let mut shadow = n.map(|x| -x);
        if shadow[2] > -0.75 {
            shadow[2] = shadow[2].clamp(-1.0, -0.75);
            shadow = unit_by_reciprocal(shadow);
        }
        out.shadow_direction = shadow;
        out.shadow_opacity = evaluate(&e.shadow_function, (2.0 * rgb_luminance_halo2(d)).clamp(0.0, 1.0));
        let fp = evaluate(&e.primary_function, a);
        let fs = evaluate(&e.secondary_function, a);
        out.primary_color = scaled(primary, fp);
        out.secondary_color = scaled(secondary, fs);
        let fa = evaluate(&e.ambient_function, rgb_luminance_halo2(l)) * 1.4 * (1.0 - (0.1 * a + 0.6));
        out.ambient = scaled(ambient, fa);
    } else {
        let l = r.lightmap;
        let dir = apart(15.0);
        out.primary_direction = dir.map(|x| -x);
        let dd = d.map(|c| c.clamp(0.25, 0.75));
        let lit = [0, 1, 2].map(|i| (2.0 * (2.0 * l[i] * dd[i]).clamp(0.0, 1.0)).max(0.0));
        out.primary_color = scaled(l, 0.4 + 0.05 * a);
        out.secondary_color = [0, 1, 2].map(|i| (l[i] * (1.0 - a2) + lit[i] * a2) * (0.4 - 0.05 * a));
        out.secondary_direction = rotate_about_up(dir, 5.0f32.to_radians());
        let k = if type_index <= 2 { 1.18 } else { 0.75 };
        out.ambient = scaled(l, (1.0 - (0.1 * a + 0.6)) * (0.7 + (k - 0.7) * rgb_luminance_halo2(l)));
        out.shadow_direction = unit_by_reciprocal([-n[0], -n[1], -2.0 * n[2]]);
        out.shadow_opacity = 1.0;
    }
    out.primary_color = out.primary_color.map(|c| c.clamp(0.0, 1.0));
    out.secondary_color = out.secondary_color.map(|c| c.clamp(0.0, 1.0));
    out.ambient = out.ambient.map(|c| c.clamp(0.0, 1.0));
    out
}

/// Halo 2's object type index (M `0xEAB48C`): biped 0, vehicle 1, weapon 2,
/// equipment 3, garbage 4, projectile 5, scenery 6, machine 7, control 8,
/// light fixture 9, sound scenery 10, crate 11, creature 12. The kinds of the
/// other games count as scenery.
pub fn halo2_type_index(t: ObjectType) -> u32 {
    match t {
        ObjectType::Biped => 0,
        ObjectType::Vehicle => 1,
        ObjectType::Weapon => 2,
        ObjectType::Equipment => 3,
        ObjectType::Garbage => 4,
        ObjectType::Projectile => 5,
        ObjectType::Scenery
        | ObjectType::Terminal
        | ObjectType::Giant
        | ObjectType::EffectScenery
        | ObjectType::ArgDevice
        | ObjectType::Dispenser
        | ObjectType::Spawner
        | ObjectType::Placeholder => 6,
        ObjectType::Machine => 7,
        ObjectType::Control => 8,
        ObjectType::LightFixture => 9,
        ObjectType::SoundScenery => 10,
        ObjectType::Crate => 11,
        ObjectType::Creature => 12,
    }
}

// ---------------------------------------------------------------- the sample

/// Where an object's lighting came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo2LightingSource {
    /// A ray found a lightmapped render triangle.
    Lightmap,
    /// A ray met a transparent part first: the gray the game takes for an
    /// object that has no light yet (`0xA5C5A0`).
    Transparent,
    /// A ray met another object, whose radiance transfer gave the light.
    Object,
    /// The object flies: the light of the sky it is under.
    Sky,
    /// The mean of 64 rays, kept from the level's load on.
    Averaged,
    /// The level has lightmaps but no ray found light:
    /// `object_lights_get_radiosity` (M `0x8FF190`) returns false, so
    /// `render_object_update_cached_lighting` (M `0x6B5300`) never sets the
    /// state's "sampled" byte (+2) and never maps a radiosity: the record
    /// stays the new state's [`Halo2RenderLighting::render_default`].
    NoHit,
    /// The level has no lightmaps: the sampler writes nothing, the zeroed
    /// radiosity is mapped.
    NoLightmaps,
}

/// One object's lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2ObjectLight {
    pub lighting: Halo2RenderLighting,
    /// What [`Self::lighting`] was mapped from; zeros where nothing was.
    pub radiosity: Halo2Radiosity,
    pub source: Halo2LightingSource,
    pub mode: ObjectLightmapMode,
    /// The level's triangle the sample came from.
    pub hit: Option<Halo2TriangleHit>,
}

/// The light of an object opened alone: what a new render state holds.
pub(crate) fn studio_light() -> Halo2ObjectLight {
    Halo2ObjectLight {
        lighting: Halo2RenderLighting::render_default(),
        radiosity: Halo2Radiosity::default(),
        source: Halo2LightingSource::NoHit,
        mode: ObjectLightmapMode::Default,
        hit: None,
    }
}

/// The rotation of a placement's yaw, pitch, roll applied to `v` (object
/// space: forward, left, up). Halo 2 builds a placement's forward and up
/// through `matrix4x3_rotation_from_angles` (`0x5C3F60`, called by
/// `object_placement_data_new_from_scenario_object` `0x9DB180` through
/// `0x58A480`): yaw about world Z, then pitch about world Y, then roll about
/// world X, the same matrix as the later games' [`euler_basis`].
/// Forward is therefore not `(cy·cp, sy·cp, sp)` once roll and yaw are both
/// set: a truck placed at pitch 1.18, roll −π/2 lies on its side.
pub fn rotate_euler(e: RealEulerAngles3d, v: [f32; 3]) -> [f32; 3] {
    let [forward, left, up] = euler_basis(e);
    [0, 1, 2].map(|k| forward[k] * v[0] + left[k] * v[1] + up[k] * v[2])
}

/// The unit vector at `yaw` and `pitch`.
fn direction_of(yaw: f32, pitch: f32) -> [f32; 3] {
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

/// The mean of the records of the rays that found light (`0xA5DDD0`). The
/// directions are averaged by their angles, each a plain mean that does not see
/// where a circle closes. Without a record every color is black and the light
/// comes along x.
fn mean_light(samples: &[Halo2RenderLighting]) -> Halo2RenderLighting {
    type Pick<T> = fn(&Halo2RenderLighting) -> T;
    let share = 1.0 / samples.len().max(1) as f32;
    let color = |pick: Pick<[f32; 3]>| scaled(samples.iter().map(pick).fold([0.0; 3], plus), share);
    let direction = |pick: Pick<[f32; 3]>| {
        let yaw: f32 = samples.iter().map(pick).map(|[x, y, _]| y.atan2(x)).sum();
        let pitch: f32 = samples.iter().map(pick).map(|[x, y, z]| z.atan2((x * x + y * y).sqrt())).sum();
        direction_of(yaw * share, pitch * share)
    };
    let primary_direction = direction(|light| light.primary_direction);
    Halo2RenderLighting {
        ambient: color(|light| light.ambient),
        shadow_direction: direction(|light| light.shadow_direction),
        accuracy: 0.1,
        shadow_opacity: samples.iter().map(|light| light.shadow_opacity).sum::<f32>() * share,
        primary_color: color(|light| light.primary_color),
        primary_direction,
        secondary_color: color(|light| light.secondary_color),
        secondary_direction: primary_direction.map(|axis| -axis),
    }
}

/// The light a sky gives to what flies under it (`0xA5D470`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct SkyLight {
    /// Of length 1, unless its lights cancel each other out.
    direction: [f32; 3],
    /// Of its lights together. `None`: it has none.
    color: Option<[f32; 3]>,
    /// `outdoor ambient color`, where the sky's own surface is not in sight.
    outdoor: [f32; 3],
}

type SkyLightSource = ([f32; 3], Option<([f32; 3], f32)>);

impl SkyLight {
    /// Of a `.sky`.
    fn read(sky: &TagReference, tags: &Tags) -> Option<Self> {
        let tag = tags.noted(tags.tag(sky))?;
        let root = tag.root();
        let lights: Vec<_> = root
            .elements("lights")
            .iter()
            .map(|light| {
                let toward = light.read_euler2d("direction");
                let radiosity = light.elements("radiosity").first().map(|own| (own.rgb("color"), own.real("power")));
                (direction_of(toward.yaw, toward.pitch), radiosity)
            })
            .collect();
        Some(Self::of(root.rgb("outdoor ambient color"), &lights))
    }

    /// `lights`: the direction of each, then color and power of its
    /// `radiosity`. One without counts for its place alone. Each color is
    /// mixed over those before it by the powers so far.
    fn of(outdoor: [f32; 3], lights: &[SkyLightSource]) -> Self {
        if lights.is_empty() {
            return Self { direction: unit_by_reciprocal([-1.0; 3]), color: None, outdoor };
        }
        let (mut direction, mut color, mut sum) = ([0.0; 3], [0.0; 3], 0.0f32);
        for (place, (toward, radiosity)) in lights.iter().enumerate() {
            let Some((own, power)) = *radiosity else { continue };
            direction = plus(direction, *toward);
            if place == 0 {
                (color, sum) = (own, power);
            } else if power > 0.0 {
                color = lerp_points(color, own, saturate(1.0 - sum / power / (place as f32 + 2.0)));
                sum += power;
            }
        }
        Self { direction: unit_by_reciprocal(direction), color: Some(color), outdoor }
    }
}

// ---------------------------------------------------------------- other objects

/// A definition's group and its path in small letters.
type DefinitionName = (Option<u32>, String);

fn definition_name(tag: &TagReference) -> DefinitionName {
    (tag.group, tag.path.to_ascii_lowercase())
}

/// What the light of objects needs of a definition beyond its
/// [`ObjectDefinition`].
struct LitDefinition {
    /// Where no ray finds light its objects take the sky's.
    flies: bool,
    /// `None`: its objects have no light for a ray that meets them.
    model: Option<LitModel>,
}

/// The definitions of every placed object and of all that their variants make.
/// One that an edit brings in later neither flies nor gives light until the
/// level is loaded again.
fn lit_definitions(level: &Level, tags: &Tags) -> BTreeMap<DefinitionName, LitDefinition> {
    let mut ahead: Vec<TagReference> =
        level.objects.iter().filter_map(|created| level.scenario.placements.get(created.placement as usize)?.definition.clone()).collect();
    let mut found: BTreeMap<DefinitionName, Option<Arc<ObjectDefinition>>> = BTreeMap::new();
    while let Some(tag) = ahead.pop() {
        let name = definition_name(&tag);
        if tag.path.is_empty() || found.contains_key(&name) {
            continue;
        }
        let definition = tags.noted(tags.runtime::<ObjectDefinition>(&tag, &()));
        ahead.extend(definition.iter().flat_map(|definition| definition.variant_objects.iter().flatten()).map(|made| made.child.clone()));
        found.insert(name, definition);
    }
    let found: Vec<_> = found.into_iter().filter_map(|(name, definition)| Some((name, definition?))).collect();
    let lit = par_map(&found, 0, |(_, definition)| LitDefinition::read(definition, tags));
    found.into_iter().map(|(name, _)| name).zip(lit).collect()
}

impl LitDefinition {
    fn read(definition: &ObjectDefinition, tags: &Tags) -> Self {
        let flies = matches!(definition.kind, ObjectType::Vehicle | ObjectType::Biped | ObjectType::Creature)
            && tags.noted(tags.tag(&definition.tag)).is_some_and(|tag| flies(definition.kind, &tag.root()));
        Self { flies, model: LitModel::read(definition, tags) }
    }
}

/// Whether the sky lights what no ray does (`0xA5DCF2`): a vehicle by its
/// `type`, a creature by its `physics`, a biped in physics mode 2
/// (`0xA0C6E0`), the one that a flying biped is in at rest.
fn flies(kind: ObjectType, root: &TagStruct<'_>) -> bool {
    match kind {
        ObjectType::Vehicle => matches!(&*root.option("type"), "human plane" | "alien fighter"),
        ObjectType::Biped | ObjectType::Creature => root.descend("physics").is_some_and(|physics| physics.has_flag("flags", "flying")),
        _ => false,
    }
}

/// A scenery definition whose objects are lit by themselves. The others hold
/// their light in the lightmap, and a ray takes none from them.
fn is_lit_dynamically(definition: &ObjectDefinition) -> bool {
    definition.kind != ObjectType::Scenery || definition.lighting.lightmap_mode == ObjectLightmapMode::Dynamic
}

/// A model whose radiance transfer lights what stands on it.
struct LitModel {
    geometry: Arc<RenderGeometry>,
    prt: Arc<H2Prt>,
    /// The diffuse map of each material's shader.
    diffuse: Vec<Option<StoredTexels>>,
}

impl LitModel {
    /// `None` for a model that has no `PRT info`, no `section render leaves`
    /// or no collision model (`0x9CE0A0`).
    fn read(definition: &ObjectDefinition, tags: &Tags) -> Option<Self> {
        if definition.collision.is_none() || !is_lit_dynamically(definition) {
            return None;
        }
        let reference = &definition.model.as_ref()?.render_model;
        let tag = tags.noted(tags.tag(reference))?;
        let root = tag.root();
        if root.elements("PRT info").is_empty() || root.elements("section render leaves").is_empty() {
            return None;
        }
        let diffuse = |material: &TagStruct<'_>| {
            let shader = material.reference("shader")?;
            shader_diffuse_map(tags, &TagReference { group: Some(shader.group), path: shader.name.to_owned() })
        };
        Some(Self {
            geometry: tags.noted(tags.runtime::<RenderGeometry>(reference, &GeometryParams::model(64, false)))?,
            prt: tags.noted(tags.runtime::<H2Prt>(reference, &()))?,
            diffuse: root.elements("materials").iter().map(diffuse).collect(),
        })
    }

    /// The first triangle on a ray of the finest meshes `object` shows, the
    /// ray in the object's space.
    fn triangle(&self, model: &ObjectModel, permutations: &[Option<u16>], instances: u128, start: [f32; 3], along: [f32; 3]) -> Option<(RenderMeshView<'_>, TriangleHit)> {
        let mut nearest: Option<(RenderMeshView<'_>, TriangleHit)> = None;
        for &mesh in shown_meshes(model, permutations, instances, 1).iter() {
            let Some(mesh) = self.geometry.mesh(usize::from(mesh)) else { continue };
            for view in mesh.pieces.iter().map(GeometryPiece::view) {
                let longest = nearest.map_or(1.0, |(_, hit)| hit.t);
                if let Some(hit) = view.ray(start, along, longest, |_| true) {
                    nearest = Some((view, hit));
                }
            }
        }
        nearest
    }

    /// The light on a triangle (`0xA5C5A0`, `render_prt.cpp` `0x828360`,
    /// `0x829200`): what its corners' transfer makes of the level's probes, on
    /// the color of the part's texture.
    fn radiosity(&self, view: RenderMeshView<'_>, hit: &TriangleHit, probes: &H2Probes, transform: &[f32; 12], time: f64) -> Option<Halo2Radiosity> {
        /// What a part without a diffuse map has.
        const PLAIN: [f32; 3] = [192.0 / 255.0, 192.0 / 255.0, 208.0 / 255.0];
        let light = h2_prt_lighting(&self.prt, probes, transform, time)?;
        let transfer = view.piece.stream(VertexStream::Halo2Prt)?.bytes();
        let corners = vertices_of(view, hit.triangle)?;
        let [a, b, c] = corners.map(|vertex| transferred(transfer, vertex, &light.clusters));
        let (a, b, c) = (a?, b?, c?);
        let color = [0, 1, 2].map(|channel| shade(a[channel], b[channel], c[channel], hit.u, hit.v));
        let diffuse = || {
            let part = view.piece.parts.get(usize::from(view.part_of(hit.triangle)?))?;
            let map = self.diffuse.get(usize::from(part.material_index))?.as_ref()?;
            let [a, b, c] = corners.map(|vertex| view.texcoord(vertex));
            let [red, green, blue, _] = halo2_texel(map, [0, 1].map(|axis| shade(a[axis], b[axis], c[axis], hit.u, hit.v)))?;
            Some([red, green, blue])
        };
        Some(Halo2Radiosity {
            incident: scaled(light.light, 0.8),
            diffuse: pixel32_round_trip(diffuse().unwrap_or(PLAIN)),
            lightmap: pixel32_round_trip(color),
        })
    }
}

/// The color that the transfer data `bytes` give a vertex: its cluster's mean,
/// and each channel's four vectors by the vertex's weights.
fn transferred(bytes: &[u8], vertex: u32, clusters: &[[f32; 4]]) -> Option<[f32; 3]> {
    let start = (vertex as usize).checked_mul(20)?;
    let (reals, _) = bytes.get(start..start.checked_add(20)?)?.as_chunks::<4>();
    let [cluster, weights @ ..]: [f32; 5] = std::array::from_fn(|at| f32::from_le_bytes(reals[at]));
    let [mean, vectors @ ..] = clusters.get((cluster as usize).checked_mul(4)?..)?.first_chunk::<4>()?;
    Some([0, 1, 2].map(|channel| mean[channel] + vectors[channel].iter().zip(weights).map(|(vector, weight)| vector * weight).sum::<f32>()))
}

// ---------------------------------------------------------------- the lighter

/// What a ray of an object found.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Found {
    Light(Sample),
    /// A surface that has no light to give: the search ends.
    Dark,
    /// No surface, or none that counts: the next ray.
    Nothing,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Sample {
    radiosity: Halo2Radiosity,
    source: Halo2LightingSource,
    hit: Option<Halo2TriangleHit>,
}

impl Sample {
    fn without_triangle(radiosity: Halo2Radiosity, source: Halo2LightingSource) -> Self {
        Self { radiosity, source, hit: None }
    }
}

/// Whose rays look for light, and among what.
#[derive(Clone, Copy)]
struct Asking<'a> {
    scene: &'a LightingScene<'a>,
    object: ObjectIndex,
    /// The level is just loaded: no other object has light yet.
    at_load: bool,
}

/// The mean light of an object that was there when the level was loaded.
struct Averaged {
    definition: TagReference,
    variant: String,
    light: Halo2ObjectLight,
}

/// The stable creation index and the placement's `unique id`.
type PlacementName = (u32, u32);

/// Halo 2's part of [`ObjectLighter`](crate::render::render_objects_static_lighting::ObjectLighter).
pub(crate) struct Halo2ObjectLighter {
    sampling: Halo2Sampling,
    collision: Arc<LevelCollision>,
    global: Option<Arc<ChocolateMountain>>,
    /// By the scenario's skies.
    skies: Vec<Option<SkyLight>>,
    definitions: BTreeMap<DefinitionName, LitDefinition>,
    /// Filled once, when the objects of the level are first lit.
    averaged: OnceLock<BTreeMap<PlacementName, Averaged>>,
}

impl Halo2ObjectLighter {
    /// `collision`: what the rays meet of `level`.
    pub(crate) fn new(level: &Level, collision: Arc<LevelCollision>, tags: &Tags) -> Self {
        Self {
            sampling: halo2_sampling_load(sampled_bsps(level), tags),
            collision,
            global: level_global_lighting(level, tags),
            skies: level.scenario.skies.iter().map(|sky| SkyLight::read(sky.sky.as_ref()?, tags)).collect(),
            definitions: lit_definitions(level, tags),
            averaged: OnceLock::new(),
        }
    }

    /// The light of a root object by its own rays.
    fn sampled(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Halo2ObjectLight {
        let mode = self.lightmap_mode(scene, subject);
        let sample = if self.available(scene, subject.object) {
            let down = [[0.0, 0.0, -scene.rules.down_ray]];
            let rays: &[[f32; 3]] = if subject.flags.search_cardinal { scene.rules.sideways } else { &down };
            let asking = Asking { scene, object: subject.object, at_load: false };
            let cast = |along: &[f32; 3]| self.cast(scene.level, Some(asking), subject.sphere.center, *along);
            match rays.iter().map(cast).find(|found| *found != Found::Nothing) {
                Some(Found::Light(sample)) => Some(sample),
                Some(Found::Dark | Found::Nothing) | None => self.sky_light(scene, subject),
            }
        } else {
            Some(Sample::without_triangle(Halo2Radiosity::default(), Halo2LightingSource::NoLightmaps))
        };
        let Some(Sample { radiosity, source, hit }) = sample else { return Halo2ObjectLight { mode, ..studio_light() } };
        let lighting = object_lighting_from_radiosity(&radiosity, self.global.as_deref(), halo2_type_index(subject.kind));
        Halo2ObjectLight { lighting, radiosity, source, mode, hit }
    }

    /// Whether the BSPs `object` belongs to have lightmaps.
    fn available(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> bool {
        any_lightmaps(scene.level, scene.objects.get(object).map_or(BspMask::EMPTY, |object| object.bsps))
    }

    /// The lightmap layer `subject` draws with
    /// (`render_visible_section_get_lightmap_mode` M `0x6C2830`): scenery that
    /// is not lit dynamically and has a `scenery object info` entry draws per
    /// vertex `[inferred: the render model's checksum is not compared]`, other
    /// objects dynamic with lightmaps, default without.
    fn lightmap_mode(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> ObjectLightmapMode {
        if !self.available(scene, subject.object) {
            return ObjectLightmapMode::Default;
        }
        let baked = subject.placement.filter(|_| subject.kind == ObjectType::Scenery && subject.flags.lightmap_mode != ObjectLightmapMode::Dynamic);
        let entry = baked.zip(scene.objects.get(subject.object)).and_then(|(placement, object)| {
            let mut lightmaps = scene.level.bsps.iter().filter(|bsp| object.bsps.contains(bsp.index)).filter_map(|bsp| bsp.lightmap.as_deref());
            let origin = placement.origin_bsp.map(u16::from);
            lightmaps.find_map(|lightmap| {
                lightmap.scenery_probes.iter().position(|entry| entry.unique_id as u32 == placement.unique_id && entry.origin_bsp == origin)
            })
        });
        entry.and_then(|entry| u16::try_from(entry).ok()).map_or(ObjectLightmapMode::Dynamic, ObjectLightmapMode::PerVertex)
    }

    /// One ray `along` from `center` (`0x618D80`). `asking`: whose it is;
    /// without one it meets the level alone.
    ///
    /// A hit that gives nothing to sample ends the ray, but from a two-sided
    /// surface it goes on 0.02 of itself further, three casts in all.
    fn cast(&self, level: &Level, asking: Option<Asking<'_>>, center: [f32; 3], along: [f32; 3]) -> Found {
        let mut start = plus_scaled(center, along, -0.001);
        let mut objects = asking;
        for _ in 0..3 {
            let ray = LightRay { start, along };
            let ground = || self.collision.test_vector(level.active, ray.point(), ray.vector(), CollisionTestFlags::halo2_light_sample());
            let met = objects.and_then(|asking| Some((asking, asking.scene.met_object(asking.object, &ray)?)));
            if let Some((asking, met)) = met.filter(|(_, met)| ground().is_none_or(|ground| met.t < ground.t)) {
                match self.met(asking, &met, &ray) {
                    Some(found) => return found,
                    None => objects = None,
                }
            }
            match sample_ray(level, &self.sampling, ray.point(), ray.vector()) {
                RaySample::Hit(hit, radiosity) => return Found::Light(Sample { radiosity, source: Halo2LightingSource::Lightmap, hit: Some(hit) }),
                RaySample::Transparent => return Found::Light(Sample::without_triangle(TRANSPARENT, Halo2LightingSource::Transparent)),
                RaySample::Miss => {}
            }
            if !ground().is_some_and(|hit| self.is_two_sided(&hit)) {
                return Found::Nothing;
            }
            start = plus_scaled(start, along, 0.02);
        }
        Found::Nothing
    }

    /// What an object in a ray's way gives. `None`: it has no light of the
    /// kind a ray takes, and the same ray goes to the level alone.
    fn met(&self, asking: Asking<'_>, met: &MetObject, ray: &LightRay) -> Option<Found> {
        let Asking { scene, at_load, .. } = asking;
        let definition = scene.objects.definition_of(met.object)?;
        if !is_lit_dynamically(definition) {
            return Some(Found::Nothing);
        }
        let lit = self.definitions.get(&definition_name(&definition.tag))?.model.as_ref()?;
        if at_load {
            return Some(Found::Dark);
        }
        let (object, model, subject) = (scene.objects.get(met.object)?, scene.objects.model_of(met.object)?, scene.subject(met.object)?);
        // Sapien 0x617FA0 takes the collision hit back through its posed
        // node and the inverse bind before making the render lookup.
        let (from_world, permutations, instances) = scene.rest_geometry_at_hit(met)?;
        let (start, along) = (transform_point(&from_world, ray.start), transform_vector(&from_world, ray.along));
        let Some((view, hit)) = lit.triangle(model, permutations, instances, start, along) else { return Some(Found::Nothing) };
        let mut lightmaps = scene.level.bsps.iter().filter(|bsp| object.bsps.is_empty() || object.bsps.contains(bsp.index)).filter_map(|bsp| bsp.lightmap.as_deref());
        let probes = lightmaps.find_map(|lightmap| Some(&*lightmap.halo2_probes).filter(|probes| !probes.probes.is_empty()));
        let light = probes.and_then(|probes| lit.radiosity(view, &hit, probes, &subject.transform, scene.time));
        Some(light.map_or(Found::Dark, |light| Found::Light(Sample::without_triangle(light, Halo2LightingSource::Object))))
    }

    fn is_two_sided(&self, hit: &LevelHit) -> bool {
        let flags = || {
            let bsp = self.collision.bsp(hit.bsp)?;
            let model = match hit.instance {
                None => &*bsp.structure,
                Some(instance) => {
                    let placed = bsp.instances.instances.iter().find(|placed| placed.instance == instance)?;
                    bsp.instances.definitions.get(usize::from(placed.definition))?.as_ref()?
                }
            };
            Some(model.surfaces.get(hit.surface as usize)?.flags)
        };
        flags().is_some_and(|flags| flags & CollisionSurface::TWO_SIDED != 0)
    }

    /// The light of the sky for an object that flies (`0xA5D470`): its lights'
    /// color where a ray toward it meets a surface of the sky, else its
    /// `outdoor ambient color`. The game takes the sky that the view draws,
    /// whatever cluster the object is in; here it is the object's, so that no
    /// camera changes the light.
    fn sky_light(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Option<Sample> {
        let level = scene.level;
        let definition = scene.objects.definition_of(subject.object)?;
        if !self.definitions.get(&definition_name(&definition.tag))?.flies {
            return None;
        }
        let cluster = self.collision.cluster_at(level.active, subject.center()).or_else(|| scene.objects.get(subject.object)?.cluster);
        let visible = cluster.and_then(|cluster| usize::try_from(level.portals.visible_sky(cluster)?).ok());
        let sky = visible.or_else(|| level.scenario.settings.flags.always_draw_sky.then_some(0))?;
        let sky = self.skies.get(sky)?.as_ref()?;
        let up = LightRay { start: subject.sphere.center, along: scaled(sky.direction, 100.0) };
        let color = sky.color.filter(|_| self.meets_sky(level, &up)).unwrap_or(sky.outdoor);
        let radiosity = Halo2Radiosity { incident: sky.direction, diffuse: [85.0 / 255.0; 3], lightmap: pixel32_round_trip(color) };
        Some(Sample::without_triangle(radiosity, Halo2LightingSource::Sky))
    }

    /// Whether the first structure surface on `ray` is the sky's: one without
    /// a material.
    fn meets_sky(&self, level: &Level, ray: &LightRay) -> bool {
        let (mut nearest, mut sky) = (1.0, false);
        for (_, bsp) in self.collision.bsps.iter().filter(|(index, _)| level.active.contains(*index)) {
            if let Some(hit) = bsp.structure.test_vector(ray.point(), ray.vector(), nearest, CollisionTestFlags::front_facing()) {
                nearest = hit.t;
                sky = bsp.structure.surfaces.get(hit.surface as usize).is_some_and(|surface| surface.material == -1);
            }
        }
        sky
    }

    /// The light of an object with `use static massive lightmap sample`
    /// (`0xA5DDD0`): 64 rays around it, each four times its radius long and
    /// mapped as a biped's, their directions as they are.
    fn mean_of(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Halo2ObjectLight {
        let BoundingSphere { center, radius } = subject.sphere;
        let asking = Asking { scene, object: subject.object, at_load: true };
        let mut samples = Vec::new();
        if self.available(scene, subject.object) {
            for (row, column) in (0..8u8).flat_map(|row| (0..8u8).map(move |column| (row, column))) {
                let pitch = f32::from(row) / 7.0 * PI * 0.85 - 1.335_177;
                let yaw = f32::from(column) / 8.0 * TAU;
                if let Found::Light(sample) = self.cast(scene.level, Some(asking), center, scaled(direction_of(yaw, pitch), radius * 4.0)) {
                    samples.push(map_radiosity(&sample.radiosity, self.global.as_deref(), halo2_type_index(ObjectType::Biped), false));
                }
            }
        }
        Halo2ObjectLight {
            lighting: mean_light(&samples),
            source: Halo2LightingSource::Averaged,
            mode: self.lightmap_mode(scene, subject),
            ..studio_light()
        }
    }

    /// The mean light that `subject` keeps. An object whose definition or
    /// variant was changed is a new one to the game, and so are those added
    /// later: they are lit as all others.
    fn kept(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Option<Halo2ObjectLight> {
        let kept = self.averaged.get()?.get(&placement_name(scene, subject)?)?;
        let definition = scene.objects.definition_of(subject.object)?;
        let same = definition_name(&kept.definition) == definition_name(&definition.tag) && kept.variant == scene.objects.get(subject.object)?.variant;
        same.then_some(kept.light)
    }
}

/// The radiosity of a transparent part for an object without light (`0xA5C5A0`).
const TRANSPARENT: Halo2Radiosity = Halo2Radiosity { incident: [0.0, 0.0, -1.0], diffuse: [64.0 / 255.0; 3], lightmap: [64.0 / 255.0; 3] };

/// Whether one of `bsps`, or of all where that is empty, has lightmaps.
fn any_lightmaps(level: &Level, bsps: BspMask) -> bool {
    level.bsps.iter().any(|bsp| (bsps.is_empty() || bsps.contains(bsp.index)) && lightmaps_available(bsp.lightmap.as_deref()))
}

fn placement_name(scene: &LightingScene<'_>, subject: &Subject<'_>) -> Option<PlacementName> {
    let ObjectOrigin::Placed { created, .. } = scene.objects.get(subject.object)?.origin else { return None };
    Some((created, subject.placement?.unique_id))
}

/// Whether the mean light is worked out for an object: it is flagged, and it is
/// among those the game creates before it enters the first BSP (`0x9DD010`).
fn is_averaged(subject: &Subject<'_>) -> bool {
    subject.flags.averaged_at_load
        && subject.placement.is_some_and(|placement| {
            halo2_created_at_map_load(placement) || (subject.flags.model_has_damage_info && !placement.flags.not_automatically)
        })
}

/// No object waits for another: what a ray takes from one it meets is the
/// probes' light through that one's transfer data.
impl GameLighting for Halo2ObjectLighter {
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit> {
        let Some(subject) = scene.subject(object) else { return Ok(ObjectLight::None) };
        let light = self.kept(scene, &subject).unwrap_or_else(|| self.sampled(scene, &subject));
        Ok(ObjectLight::Halo2(Arc::new(light)))
    }

    /// Its root's, in its own lightmap layer; one with a mean light of its own
    /// asks no parent (`0x819C70`).
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let (ObjectLight::Halo2(root), Some(subject)) = (root_light, scene.subject(object)) else { return root_light.clone() };
        let light = self.kept(scene, &subject).unwrap_or_else(|| Halo2ObjectLight { mode: self.lightmap_mode(scene, &subject), ..**root });
        ObjectLight::Halo2(Arc::new(light))
    }

    /// The colors of the ground below a particle (`0x700B30`).
    fn point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight {
        /// Of a point with no light below it.
        const GRAY: [f32; 3] = [128.0 / 255.0; 3];
        let found = if any_lightmaps(level, BspMask::EMPTY) { self.cast(level, None, at, [0.0, 0.0, -10.0]) } else { Found::Nothing };
        let (ambient, diffuse) = match found {
            Found::Light(sample) => (sample.radiosity.lightmap, sample.radiosity.diffuse),
            Found::Dark | Found::Nothing => (GRAY, GRAY),
        };
        SurroundingLight { diffuse, ambient, probe: [[0.0; 4]; 10], intensity: None, color: None }
    }

    fn before_all(&self, scene: &LightingScene<'_>) {
        self.averaged.get_or_init(|| {
            let subjects: Vec<Subject<'_>> = scene.objects.iter().filter_map(|(object, _)| scene.subject(object)).filter(is_averaged).collect();
            let lights = par_map(&subjects, 0, |subject| self.mean_of(scene, subject));
            let named = subjects.iter().zip(lights).filter_map(|(subject, light)| {
                let definition = scene.objects.definition_of(subject.object)?.tag.clone();
                let variant = scene.objects.get(subject.object)?.variant.clone();
                Some((placement_name(scene, subject)?, Averaged { definition, variant, light }))
            });
            named.collect()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 0.3 as an `f32` is a hair over 76.5 of 255. The clamp comes first, so
    /// a color past 1 holds there where the bytes alone would wrap.
    #[test]
    fn a_sampled_color_is_clamped_and_then_rounded_as_the_game_does() {
        assert_eq!(pixel32_round_trip([1.5, -0.5, 0.3]), [1.0, 0.0, 77.0 / 255.0]);
    }

    /// Halo 2's placement rotation is Sapien `0x5C3F60`'s: with yaw 0,
    /// pitch 1.179, roll −π/2 (03a_oldmombasa's `e1_truck0`) forward stays
    /// level and up lies flat, the truck on its side. The control:
    /// yaw, then pitch, then a roll about forward stands the same truck on its
    /// nose (forward z = sin 1.179).
    #[test]
    fn placement_rotation_is_sapiens_matrix() {
        let e = RealEulerAngles3d { yaw: 0.0, pitch: 1.179, roll: -std::f32::consts::FRAC_PI_2 };
        let forward = rotate_euler(e, [1.0, 0.0, 0.0]);
        let up = rotate_euler(e, [0.0, 0.0, 1.0]);
        assert!(forward[2].abs() < 1e-4, "forward stays level: {forward:?}");
        assert!(up[2].abs() < 1e-4, "up lies flat: {up:?}");
        let (sp, cp) = e.pitch.sin_cos();
        assert!((forward[0] - cp).abs() < 1e-5 && (forward[1] - sp).abs() < 1e-5, "{forward:?}");
        // The control: forward from yaw and pitch alone, roll about it.
        let on_its_nose = [cp, 0.0, sp];
        assert!((on_its_nose[2] - forward[2]).abs() > 0.9, "the control's forward points up");
        // Yaw alone is unchanged.
        let y = rotate_euler(RealEulerAngles3d { yaw: 0.5, pitch: 0.0, roll: 0.0 }, [1.0, 0.0, 0.0]);
        assert!((y[0] - 0.5f32.cos()).abs() < 1e-6 && (y[1] - 0.5f32.sin()).abs() < 1e-6 && y[2] == 0.0);
    }

    #[test]
    fn exclusion_limits_z_and_keeps_unit_length() {
        let v = exclude_from_up([0.0, 0.6, 0.8], 60f32.to_radians());
        assert!((v[2] - 0.5).abs() < 1e-5, "{v:?}");
        assert!(((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 1e-5);
        assert!(v[1] > 0.8 && v[0].abs() < 1e-6);
        // Straight down with no horizontal part goes to +x.
        let d = exclude_from_up([0.0, 0.0, -1.0], 10f32.to_radians());
        assert!(d[0] > 0.17 && d[1] == 0.0 && d[2] < -0.98, "{d:?}");
        // Within the limit the vector is unchanged.
        let k = exclude_from_up([0.6, 0.0, 0.8], 10f32.to_radians());
        assert!((k[0] - 0.6).abs() < 1e-5 && (k[2] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn fallback_exclusion_is_fifteen_radians() {
        // cos(15) = −0.7597 < |z| always: z = 0.5 becomes cos(15) (sign of
        // z kept as the game's `z < 0 ? −c : c`), and the primary direction
        // negates it to +0.7597. A degree reading (cos 15° =
        // 0.966) would leave z = 0.5, negated to −0.5.
        let r = Halo2Radiosity { incident: [0.0, 0.866, 0.5], diffuse: [0.5; 3], lightmap: [0.5; 3] };
        let l = object_lighting_from_radiosity(&r, None, 0);
        assert!((l.primary_direction[2] - 0.7597).abs() < 1e-3, "{:?}", l.primary_direction);
        assert!((l.primary_direction[1] + 0.6503).abs() < 1e-3 && l.primary_direction[0].abs() < 1e-6, "{:?}", l.primary_direction);
        assert_eq!(l.shadow_opacity, 1.0);
    }

    #[test]
    fn zero_sample_with_no_element_is_black_and_dim() {
        let r = Halo2Radiosity::default();
        let l = object_lighting_from_radiosity(&r, None, 6);
        assert_eq!(l.primary_color, [0.0; 3]);
        assert_eq!(l.accuracy, 0.0);
        // No horizontal part: +x, negated.
        assert!((l.primary_direction[0] + 0.6503).abs() < 1e-3, "{:?}", l.primary_direction);
    }

    fn light(direction: [f32; 3], color: f32) -> Halo2RenderLighting {
        Halo2RenderLighting { primary_direction: direction, shadow_direction: direction, primary_color: [color; 3], shadow_opacity: color, ..Halo2RenderLighting::null() }
    }

    /// Between two records the mean of the light that averages 64 rays lies
    /// halfway in angle, not on the straight line, and has length 1.
    #[test]
    fn mean_light_averages_angles_and_colors() {
        let mean = mean_light(&[light([1.0, 0.0, 0.0], 0.2), light([0.0, 0.6, -0.8], 0.6)]);
        let half = (-0.8f32).atan2(0.6) / 2.0;
        let expected = [std::f32::consts::FRAC_1_SQRT_2 * half.cos(), std::f32::consts::FRAC_1_SQRT_2 * half.cos(), half.sin()];
        for axis in 0..3 {
            assert!((mean.primary_direction[axis] - expected[axis]).abs() < 1e-5, "{:?}", mean.primary_direction);
            assert_eq!(mean.secondary_direction[axis], -mean.primary_direction[axis]);
        }
        assert_eq!(mean.shadow_direction, mean.primary_direction);
        assert!((mean.primary_color[0] - 0.4).abs() < 1e-6 && (mean.shadow_opacity - 0.4).abs() < 1e-6);
        assert_eq!(mean.accuracy, 0.1);
    }

    /// No ray that found light: black, from along x.
    #[test]
    fn mean_light_of_nothing_is_black() {
        let mean = mean_light(&[]);
        assert_eq!((mean.ambient, mean.primary_color, mean.secondary_color, mean.shadow_opacity), ([0.0; 3], [0.0; 3], [0.0; 3], 0.0));
        assert_eq!((mean.primary_direction, mean.shadow_direction, mean.secondary_direction[0]), ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0));
    }

    /// The 64 rays keep the light where it is; an object's own ray turns it
    /// away from straight up.
    #[test]
    fn mean_samples_are_not_kept_from_up() {
        let straight = Halo2Radiosity { incident: [0.0, 0.0, 1.0], diffuse: [0.5; 3], lightmap: [0.5; 3] };
        assert_eq!(map_radiosity(&straight, None, 0, false).primary_direction, [-0.0, -0.0, -1.0]);
        assert!(object_lighting_from_radiosity(&straight, None, 0).primary_direction[0].abs() > 0.5);
    }

    #[test]
    fn a_sky_mixes_its_lights_by_power() {
        let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let (east, up) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let sky = SkyLight::of([0.25; 3], &[(east, Some((red, 2.0))), (up, Some((blue, 1.0)))]);
        // 1 - (2 / 1) / 3: a third of the way to the second color.
        let color = sky.color.unwrap();
        assert!((color[0] - 2.0 / 3.0).abs() < 1e-6 && (color[2] - 1.0 / 3.0).abs() < 1e-6, "{color:?}");
        assert!((sky.direction[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6 && (sky.direction[2] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        // A light without radiosity moves nothing, a dark one only the place.
        let one = SkyLight::of([0.25; 3], &[(east, Some((red, 2.0))), (up, None)]);
        assert_eq!((one.direction, one.color), (east, Some(red)));
        assert_eq!(SkyLight::of([0.25; 3], &[(east, Some((red, 2.0))), (up, Some((blue, 0.0)))]).color, Some(red));
        // Without lights it comes from below and has the ambient color.
        let bare = SkyLight::of([0.25; 3], &[]);
        assert!(bare.color.is_none() && bare.direction[2] < 0.0);
    }

    /// One cluster of four registers: its mean and the vectors by the weights.
    #[test]
    fn transfer_data_gives_a_vertex_its_cluster_color() {
        let mut clusters = vec![[9.0; 4]; 4];
        clusters.extend([[0.1, 0.2, 0.3, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
        let vertex = [1.0f32, 0.5, 0.25, 0.0, -0.1];
        let bytes: Vec<u8> = [0.0f32; 5].into_iter().chain(vertex).flat_map(f32::to_le_bytes).collect();
        let color = transferred(&bytes, 1, &clusters).unwrap();
        for (channel, expected) in color.into_iter().zip([0.6, 0.45, 0.2]) {
            assert!((channel - expected).abs() < 1e-6, "{color:?}");
        }
        assert!(transferred(&bytes, 2, &clusters).is_none());
    }
}
