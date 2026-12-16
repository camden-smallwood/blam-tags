//! Halo 2 object lighting in a level: the lightmap sample under an object
//! and its mapping through the level's `chocolate_mountain` into the 80-byte
//! render lighting record the shaders read (MCC `halo2_tag_test.exe`,
//! `objects\object_lights.cpp`). No Ares counterpart. Package H2-E.
//!
//! The sample (`object_lights_get_radiosity` M `0x8FF190`):
//!
//! 1. Only when the BSP's lightmaps are available (`render_lightmaps_available`
//!    M `0x91F550`); otherwise the function returns success without writing,
//!    and the zeroed radiosity of a new render state is mapped (3-h2 §5.1).
//! 2. Rays from the object's centre (datum +48), offset 0.001 against the
//!    ray (`object_lights_sample_lightmap_rays` M `0x8FD7E0`): one (0, 0, −10),
//!    or with the definition flag `search cardinal direction lightmaps on
//!    failure` five (±x, ±y 10 wu, then (0, 0, −40)), then the single down ray
//!    once more when those all fail.
//! 3. A ray hits the structure collision (`object_lights_cast_ray` M
//!    `0x52AF60`, flags `0x0480090D`); `structure_hit_find_render_triangle`
//!    (M `0x52A910`) walks the hit leaf's `surface references` (instance
//!    hits: the definition's `render leaves` and `surface references`), keeps
//!    those whose collision `bsp3d node` lies on the hit plane, and takes the
//!    first render triangle (`strip index`, three indices of the section)
//!    that holds the hit point (point-in-triangle on the dominant axis,
//!    M `0x41F0B0`), with its barycentric `(s, t)`.
//! 4. The surface (`object_lights_sample_surface` M `0x8FDB70`): a
//!    transparent part fails; the lightmap colour is the cluster's or a
//!    per-pixel instance's lightmap page texel at the triangle's
//!    interpolated lightmap UV (`lightmap triangle index` × 3,
//!    `section_triangle_interpolate_lightmap_texcoord` M `0x8FBF00`; texel
//!    fetch M `0x9288F0`: `trunc(size·uv − 0.5)` wrapped), or a per-vertex
//!    instance's interpolated bucket colour (M `0x8FFF90`); the diffuse
//!    colour is the part's shader's diffuse map (`runtime properties[0].
//!    diffuse map`, M `0x5D9EE0`) at the interpolated texcoord, (0.5, 0.5,
//!    0.5) when unavailable; the incident vector is the interpolated
//!    per-vertex incident radiosity (M `0x900A10`). Colours are stored as
//!    pixel32 (8 bits a channel).
//!
//! The mapping (`object_lighting_from_radiosity` M `0x8FC300`,
//! `object_lighting_apply_global_lighting` M `0x8FCD70`,
//! `object_lighting_exclude_from_up` M `0x8FFBF0`) is ported as read; see
//! [`object_lighting_from_radiosity`].
//!
//! Not modelled: objects are not in the level collision, so a ray never
//! hits another object (the object-on-object branch of M `0x8FDB70`); the
//! sky fallback (M `0x8FEA40`, aircraft, bipeds in state 2 and flagged
//! creatures only); the fake lightprobes of `use static massive lightmap
//! sample` (built from objects already alive at BSP activation, 2-h2 §2.5);
//! the over-time interpolation (a level at rest snaps to its first sample).

use std::collections::HashMap;

use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};
use blam_tags::tag_function::h2::H2Function;
use blam_tags::{TagFile, TagStruct};

use crate::geometry::geometry_definitions::LevelMesh;
use crate::geometry::geometry_sampling::{StoredTexels, object_struct};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::physics::collision_bsp::{BspHit, CollisionBspModel, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::to_local;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecordKind};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structures::{LightmappingPolicy, tag_ref_field};
use crate::tag_files::{BackendTags, TagRef};
use crate::math::real_math::length as length3;
use crate::math::real_math::scaled as scale3;

// ---------------------------------------------------------------- the record

/// The 80-byte render lighting block (`render_lighting`, 2-h2 §2.1).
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

    /// The NULL record clusters draw with in lightmap mode 3: every colour
    /// and vector black (2-h2 §2.7).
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
/// diffuse colour and lightmap colour, the two colours as pixel32.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo2Radiosity {
    pub incident: [f32; 3],
    pub diffuse: [f32; 3],
    pub lightmap: [f32; 3],
}

/// `real_rgb_color` → pixel32 → `real_rgb_color` (8 bits a channel, after
/// the clamp the sampler applies) `[inferred: rounding to nearest]`.
pub fn pixel32_round_trip(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0)
}

// ---------------------------------------------------------------- chocolate mountain

/// One mapping function (`mapping_function`: a byte block holding the
/// function).
pub type MappingFunction = Option<H2Function>;

fn evaluate(f: &MappingFunction, x: f32) -> f32 {
    // `c_function_definition::evaluate(x, 1.0)` then its output range
    // (M `0x5CF760`, `0x5D1010`); a missing function reads 0.
    f.as_ref().map_or(0.0, |f| f.evaluate_scalar(x, 1.0))
}

/// One `lighting variables` element (160 bytes).
#[derive(Debug, Clone, Default)]
pub struct LightingVariables {
    /// `object affected`: bit 0 `all`, bit `type + 1` for each type.
    pub object_affected: u32,
    pub brightness_offset: f32,
    pub primary_min: [f32; 3],
    pub primary_max: [f32; 3],
    /// Degrees.
    pub primary_exclusion_angle: f32,
    pub primary_function: MappingFunction,
    pub secondary_min_lightmap: [f32; 3],
    pub secondary_max_lightmap: [f32; 3],
    pub secondary_min_diffuse: [f32; 3],
    pub secondary_max_diffuse: [f32; 3],
    /// Degrees.
    pub secondary_z_rotation: f32,
    pub secondary_function: MappingFunction,
    pub ambient_min: [f32; 3],
    pub ambient_max: [f32; 3],
    pub ambient_function: MappingFunction,
    pub shadow_function: MappingFunction,
}

/// A `chocolate_mountain` (`gldf`) tag.
#[derive(Debug, Clone, Default)]
pub struct ChocolateMountain {
    pub tag: TagRef,
    pub elements: Vec<LightingVariables>,
}

impl ChocolateMountain {
    /// The element for Halo 2 object type index `type_index`: the **last**
    /// element whose `object affected` has bit `type + 1` or bit 0 (the
    /// loop keeps overwriting, asserting on a second match; M `0x8FCD70`).
    pub fn element_for(&self, type_index: u32) -> Option<&LightingVariables> {
        self.elements.iter().rev().find(|e| e.object_affected & (1 << (type_index + 1)) != 0 || e.object_affected & 1 != 0)
    }

    pub fn from_tag(r: &TagRef, tag: &TagFile) -> Self {
        let root = tag.root();
        let elements = root
            .field("lighting variables")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|e| lighting_variables(&e)).collect())
            .unwrap_or_default();
        ChocolateMountain { tag: r.clone(), elements }
    }
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

/// The bytes of a `mapping_function` struct's `data` byte block.
pub fn mapping_function_bytes(s: &TagStruct<'_>) -> Option<Vec<u8>> {
    let block = s.field("data")?.as_block()?;
    block.iter().map(|e| e.read_int_any("Value").map(|v| v as i8 as u8)).collect()
}

/// The function of a struct whose function is its struct field named `name`
/// (the custom editor field of the same name is skipped).
fn function_named(s: &TagStruct<'_>, name: &str) -> MappingFunction {
    let f = s
        .fields()
        .filter(|f| f.field_type() == TagFieldType::Struct)
        .find(|f| blam_tags::tag_files::tag_field_names::clean_field_name(f.name()).eq_ignore_ascii_case(name))?
        .as_struct()?;
    let bytes = mapping_function_bytes(&f)?;
    H2Function::parse(&bytes).ok()
}

fn lighting_variables(e: &TagStruct<'_>) -> LightingVariables {
    let mut out = LightingVariables {
        object_affected: e.read_int_any("object affected").unwrap_or(0) as u32,
        brightness_offset: e.read_real("Lightmap brightness offset").unwrap_or(0.0),
        ..LightingVariables::default()
    };
    if let Some(p) = e.field("primary light").and_then(|f| f.as_struct()) {
        out.primary_min = rgb(&p, "Min lightmap color");
        out.primary_max = rgb(&p, "Max lightmap color");
        out.primary_exclusion_angle = p.read_real("exclusion angle from up").unwrap_or(0.0);
        out.primary_function = function_named(&p, "function");
    }
    if let Some(s) = e.field("secondary light").and_then(|f| f.as_struct()) {
        out.secondary_min_lightmap = rgb(&s, "Min lightmap color");
        out.secondary_max_lightmap = rgb(&s, "Max lightmap color");
        out.secondary_min_diffuse = rgb(&s, "Min diffuse sample");
        out.secondary_max_diffuse = rgb(&s, "Max diffuse sample");
        out.secondary_z_rotation = s.read_real("z axis rotation").unwrap_or(0.0);
        out.secondary_function = function_named(&s, "function");
    }
    if let Some(a) = e.field("ambient light").and_then(|f| f.as_struct()) {
        out.ambient_min = rgb(&a, "Min lightmap sample");
        out.ambient_max = rgb(&a, "Max lightmap sample");
        out.ambient_function = function_named(&a, "function");
    }
    if let Some(sh) = e.field("lightmap shadows").and_then(|f| f.as_struct()) {
        out.shadow_function = function_named(&sh, "function 1");
    }
    out
}

/// Halo 2's `gldf` group by its own name (its tags' extension).
pub const CHOCOLATE_MOUNTAIN_GROUP: &str = "chocolate_mountain";

/// The global lighting a level maps with: `scenario.global lighting`, else
/// `globals.default global lighting` (M `0x8FC300`). Both fields reference
/// Halo 2's `gldf` group, whose tags are `.chocolate_mountain`: the
/// cross-game group table names `gldf` `cheap_light` (another game's group,
/// `blam-tags`' `the_cross_game_group_table_is_wrong_for_these_groups_only`),
/// so the group is named here (F16 H2-SENT: the tag never read and every
/// object took the hard-coded fallback).
pub fn chocolate_mountain_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Option<ChocolateMountain> {
    let mut r = level.scenario.global_lighting.clone().or_else(|| match p.read_tag_shared("globals", "globals\\globals") {
        Ok(t) => tag_ref_field(&t.root(), "default global lighting"),
        Err(e) => {
            warnings.push(format!("globals: {e}"));
            None
        }
    })?;
    CHOCOLATE_MOUNTAIN_GROUP.clone_into(&mut r.group);
    match p.read_tag_shared(&r.group, &r.path) {
        Ok(t) => Some(ChocolateMountain::from_tag(&r, &t)),
        Err(e) => {
            warnings.push(format!("global lighting {}: {e}", r.path));
            None
        }
    }
}

// ---------------------------------------------------------------- the mapping

fn luminance(c: [f32; 3]) -> f32 {
    c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11
}

fn clamp3(c: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> [f32; 3] {
    // `lo <= c ? min(hi, c) : lo`, as the game's per-channel test.
    [0, 1, 2].map(|i| if lo[i] <= c[i] { hi[i].min(c[i]) } else { lo[i] })
}

fn neg3(v: [f32; 3]) -> [f32; 3] {
    v.map(|x| -x)
}

/// `object_lighting_exclude_from_up` (M `0x8FFBF0`): `|z|` is limited to
/// `cos(angle)` (sign kept); the horizontal part is normalised (a vector with
/// no horizontal part, both components under 0.01, becomes +x) and scaled so
/// the result is unit length. `angle` in radians, taken by `cos` as given.
pub fn exclude_from_up(n: [f32; 3], angle: f32) -> [f32; 3] {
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
pub fn rotate_about_up(v: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = angle.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

fn normalize_or_keep(v: [f32; 3]) -> [f32; 3] {
    let l = length3(v);
    if l >= 1e-4 { scale3(v, 1.0 / l) } else { v }
}

/// `object_lighting_from_radiosity` (M `0x8FC300`) for Halo 2 object type
/// index `type_index` (biped 0 … creature 12). With an element of `global`
/// for the type, `object_lighting_apply_global_lighting` (M `0x8FCD70`):
///
/// - `L` = lightmap colour + `Lightmap brightness offset`; `a` = accuracy;
///   `n̂` = the incident vector normalised;
/// - primary colour = clamp(L, primary min, max) × f_primary(a); direction =
///   −exclude(n̂, exclusion angle × π/180);
/// - secondary colour = (clamp(L, sec. lightmap) × clamp(D, sec. diffuse) ×
///   a² + clamp(L, primary) × (1 − a²)) × f_secondary(a); direction =
///   exclude(n̂) rotated about up by `z axis rotation` × π/180;
/// - ambient = clamp(L, ambient min, max) × f_ambient(lum L) × 1.4 ×
///   (1 − (0.1a + 0.6));
/// - shadow direction = −n̂ with z forced to at most −0.75, renormalised;
///   opacity = f_shadows(clamp01(2 lum D)).
///
/// Without one, the hard-coded fallback: exclusion 15 **radians** (passed to
/// `cos` unconverted, 3-h2 §5.2), rotation 5°, `D' = clamp(D, 0.25, 0.75)`,
/// primary `L (0.4 + 0.05a)`, secondary `(L(1 − a²) + 2 clamp01(2 L D') a²)
/// (0.4 − 0.05a)`, ambient `L (1 − (0.1a + 0.6)) (0.7 + (k − 0.7) lum L)`
/// with k = 1.18 for biped, vehicle, weapon (type ≤ 2), else 0.75; shadow
/// direction `normalise(−n̂ with z doubled)`, opacity 1 `[inferred: the
/// scale factors after the decompiled part, 2-h2 §2.4]`. The three colours
/// end clamped to [0, 1].
pub fn object_lighting_from_radiosity(r: &Halo2Radiosity, global: Option<&ChocolateMountain>, type_index: u32) -> Halo2RenderLighting {
    let a = length3(r.incident);
    let n = normalize_or_keep(r.incident);
    let d = r.diffuse;
    let mut out = Halo2RenderLighting::null();
    out.accuracy = a;
    let a2 = a * a;
    if let Some(e) = global.and_then(|g| g.element_for(type_index)) {
        let l = r.lightmap.map(|c| c + e.brightness_offset);
        let primary = clamp3(l, e.primary_min, e.primary_max);
        let dir = exclude_from_up(n, e.primary_exclusion_angle.to_radians());
        out.primary_direction = neg3(dir);
        let lm = clamp3(l, e.secondary_min_lightmap, e.secondary_max_lightmap);
        let df = clamp3(d, e.secondary_min_diffuse, e.secondary_max_diffuse);
        let secondary = [0, 1, 2].map(|i| lm[i] * df[i] * a2 + primary[i] * (1.0 - a2));
        out.secondary_direction = rotate_about_up(dir, e.secondary_z_rotation.to_radians());
        let ambient = clamp3(l, e.ambient_min, e.ambient_max);
        let mut shadow = neg3(n);
        if shadow[2] > -0.75 {
            shadow[2] = shadow[2].clamp(-1.0, -0.75);
            shadow = normalize_or_keep(shadow);
        }
        out.shadow_direction = shadow;
        out.shadow_opacity = evaluate(&e.shadow_function, (2.0 * luminance(d)).clamp(0.0, 1.0));
        let fp = evaluate(&e.primary_function, a);
        let fs = evaluate(&e.secondary_function, a);
        out.primary_color = scale3(primary, fp);
        out.secondary_color = scale3(secondary, fs);
        let fa = evaluate(&e.ambient_function, luminance(l)) * 1.4 * (1.0 - (0.1 * a + 0.6));
        out.ambient = scale3(ambient, fa);
    } else {
        let l = r.lightmap;
        let dir = exclude_from_up(n, 15.0);
        out.primary_direction = neg3(dir);
        let dd = d.map(|c| c.clamp(0.25, 0.75));
        let lit = [0, 1, 2].map(|i| (2.0 * (2.0 * l[i] * dd[i]).clamp(0.0, 1.0)).max(0.0));
        out.primary_color = scale3(l, 0.4 + 0.05 * a);
        out.secondary_color = [0, 1, 2].map(|i| (l[i] * (1.0 - a2) + lit[i] * a2) * (0.4 - 0.05 * a));
        out.secondary_direction = rotate_about_up(dir, 5.0f32.to_radians());
        let k = if type_index <= 2 { 1.18 } else { 0.75 };
        out.ambient = scale3(l, (1.0 - (0.1 * a + 0.6)) * (0.7 + (k - 0.7) * luminance(l)));
        out.shadow_direction = normalize_or_keep([-n[0], -n[1], -2.0 * n[2]]);
        out.shadow_opacity = 1.0;
    }
    out.primary_color = out.primary_color.map(|c| c.clamp(0.0, 1.0));
    out.secondary_color = out.secondary_color.map(|c| c.clamp(0.0, 1.0));
    out.ambient = out.ambient.map(|c| c.clamp(0.0, 1.0));
    out
}

/// Halo 2's object type index (M `0xEAB48C`): biped 0, vehicle 1, weapon 2,
/// equipment 3, scenery 6, machine 7, control 8, light fixture 9, sound
/// scenery 10, crate 11, creature 12.
pub fn halo2_type_index(t: ObjectType) -> u32 {
    match t {
        ObjectType::Biped => 0,
        ObjectType::Vehicle => 1,
        ObjectType::Weapon => 2,
        ObjectType::Equipment => 3,
        ObjectType::Scenery => 6,
        ObjectType::Machine => 7,
        ObjectType::Control => 8,
        ObjectType::LightFixture => 9,
        ObjectType::SoundScenery => 10,
        ObjectType::Crate => 11,
        ObjectType::Creature => 12,
        _ => 6,
    }
}

// ---------------------------------------------------------------- the sample

/// A leaf's run of `surface references`: `(first, count)`.
#[derive(Debug, Clone, Default)]
pub struct RenderLeaves {
    pub leaves: Vec<(u32, u32)>,
    /// `(strip index, lightmap triangle index, bsp node index)`.
    pub references: Vec<(u16, u16, i32)>,
}

impl RenderLeaves {
    /// The sbsp's `leaves` and `surface references`, or an instance
    /// definition's `render leaves` and `surface references`.
    pub fn read(s: &TagStruct<'_>, leaves: &str) -> RenderLeaves {
        let leaves = s
            .field(leaves)
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|l| {
                        let first = l.read_int_any("first surface reference index").unwrap_or(0).max(0) as u32;
                        let count = l.read_int_any("surface reference count").unwrap_or(0).max(0) as u32;
                        (first, count)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let references = s
            .field("surface references")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|r| {
                        (
                            r.read_int_any("strip index").unwrap_or(0) as u16,
                            r.read_int_any("lightmap triangle index").unwrap_or(0) as u16,
                            r.read_int_any("bsp node index").unwrap_or(-1) as i32,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        RenderLeaves { leaves, references }
    }
}

/// One active BSP's render-surface lookup and lightmap pages.
#[derive(Debug, Default)]
pub struct Halo2BspSampling {
    pub index: BspIndex,
    pub structure: RenderLeaves,
    /// Per instance definition.
    pub definitions: Vec<RenderLeaves>,
    /// The lightmap `bitmap group`, read once.
    pub lightmap_bitmap: Option<TagFile>,
    /// Images decoded on first use.
    pages: HashMap<usize, Option<StoredTexels>>,
}

impl Halo2BspSampling {
    fn page(&mut self, image: usize) -> Option<&StoredTexels> {
        let bitmap = &self.lightmap_bitmap;
        self.pages.entry(image).or_insert_with(|| bitmap.as_ref().and_then(|b| StoredTexels::from_tag(b, image))).as_ref()
    }
}

/// What the sampler reads beyond the level: the render-surface lookups, the
/// lightmap pages and the shaders' diffuse maps.
#[derive(Debug, Default)]
pub struct Halo2Sampling {
    pub bsps: Vec<Halo2BspSampling>,
    /// By lowercased shader path: its diffuse map, image 0.
    diffuse: HashMap<String, Option<StoredTexels>>,
    pub warnings: Vec<String>,
}

impl Halo2Sampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&Halo2BspSampling> {
        self.bsps.iter().find(|b| b.index == index)
    }
}

/// Builds the lookups from each active BSP's sbsp tag (already read by the
/// caller) and reads each BSP's lightmap bitmap group.
pub fn halo2_sampling_load(p: &BackendTags, level: &Level, sbsps: &[(BspIndex, &TagFile)]) -> Halo2Sampling {
    let mut out = Halo2Sampling::default();
    for (index, tag) in sbsps {
        let root = tag.root();
        let structure = RenderLeaves::read(&root, "leaves");
        let definitions = root
            .field("instanced geometries definitions")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|d| RenderLeaves::read(&d, "render leaves")).collect())
            .unwrap_or_default();
        let bitmap = level.bsps.iter().find(|b| b.index == *index).and_then(|b| b.lightmap.as_ref()).and_then(|l| match &l.kind {
            LightmapKind::Halo2 { bitmaps, .. } if !bitmaps.path.is_empty() => Some(bitmaps.clone()),
            _ => None,
        });
        let lightmap_bitmap = bitmap.and_then(|r| match p.read_tag(&r.group, &r.path) {
            Ok(t) => Some(t),
            Err(e) => {
                out.warnings.push(format!("bsp {index} lightmap bitmaps {}: {e}", r.path));
                None
            }
        });
        out.bsps.push(Halo2BspSampling { index: *index, structure, definitions, lightmap_bitmap, pages: HashMap::new() });
    }
    out
}

/// Whether a BSP's lightmaps are available (`render_lightmaps_available` M
/// `0x91F550`): E-B's reader marks every cluster record per-pixel exactly
/// when the lightmap swapped in and names a bitmap group.
pub fn lightmaps_available(lightmap: Option<&LightmapBsp>) -> bool {
    lightmap.is_some_and(|l| l.clusters.iter().any(|c| c.kind == LightmapRecordKind::PerPixel))
}

/// The game's texel fetch (M `0x9288F0`): `trunc(size × uv − 0.5)`, wrapped,
/// mip 0.
pub fn halo2_texel(t: &StoredTexels, uv: [f32; 2]) -> Option<[f32; 4]> {
    if t.width == 0 || t.height == 0 || !uv[0].is_finite() || !uv[1].is_finite() {
        return None;
    }
    let pick = |c: f32, n: u32| -> u32 {
        let i = (n as f32 * c - 0.5) as i64;
        i.rem_euclid(i64::from(n)) as u32
    };
    t.texel(0, pick(uv[0], t.width), pick(uv[1], t.height))
}

/// A render triangle under a collision hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderTriangleHit {
    pub bsp: BspIndex,
    pub cluster: Option<u16>,
    pub instance: Option<u16>,
    /// The mesh in [`LoadedBsp::geometry`].
    pub mesh: u16,
    pub part: u16,
    /// The `strip index` (first of three indices) and the `lightmap triangle
    /// index`.
    pub strip_index: u32,
    pub lightmap_triangle: u32,
    /// Barycentric weights of vertices 1 and 2.
    pub s: f32,
    pub t: f32,
    /// The collision hit point, in the mesh's space (the instance
    /// definition's for an instance).
    pub point: [f32; 3],
}

/// The point-in-triangle test of M `0x41F0B0`: on the axis where the
/// triangle's normal is largest; `(s, t)` the weights of `b` and `c`.
/// `None` when the point lies outside (a 1e-4 tolerance) or the triangle is
/// degenerate.
pub fn point_in_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<(f32, f32)> {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
    let nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if nn <= 1e-12 {
        return None;
    }
    let axis = if n[2].abs() >= n[1].abs() && n[2].abs() >= n[0].abs() {
        2
    } else if n[1].abs() >= n[0].abs() {
        1
    } else {
        0
    };
    let (u, v) = match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    let det = ab[u] * ac[v] - ab[v] * ac[u];
    if det.abs() < 1e-12 {
        return None;
    }
    let s = (ap[u] * ac[v] - ap[v] * ac[u]) / det;
    let t = (ab[u] * ap[v] - ab[v] * ap[u]) / det;
    let eps = 1e-4;
    (s >= -eps && t >= -eps && s + t <= 1.0 + eps).then_some((s, t))
}

fn vertex_position(mesh: &LevelMesh, index: u32) -> Option<[f32; 3]> {
    let i = *mesh.indices.get(index as usize)? as usize;
    let p = mesh.vertices.get(i)?.position;
    Some([p.x, p.y, p.z])
}

/// The part whose index range holds `index` (M `0x4C3790`).
fn part_of(mesh: &LevelMesh, index: u32) -> Option<u16> {
    mesh.parts.iter().position(|p| index >= p.index_start && index < p.index_start + p.index_count).map(|p| p as u16)
}

/// `structure_hit_find_render_triangle` (M `0x52A910`) for one BSP hit:
/// `point` and `hit` in the space of `collision` (the instance definition's
/// for an instance hit); `cluster` is the hit leaf's cluster for a
/// structure hit.
pub fn find_render_triangle(
    bsp: &LoadedBsp,
    leaves: &RenderLeaves,
    collision: &CollisionBspModel,
    hit: &BspHit,
    point: [f32; 3],
    instance: Option<u16>,
    cluster: Option<u16>,
) -> Option<RenderTriangleHit> {
    let (first, count) = *leaves.leaves.get(hit.leaf as usize)?;
    let mesh_index = match instance {
        None => bsp.structure.clusters.get(usize::from(cluster?))?.mesh?,
        Some(i) => {
            let d = bsp.structure.instances.get(i as usize)?.definition?;
            bsp.structure.definitions.get(d as usize)?.mesh?
        }
    };
    let mesh = bsp.geometry.meshes.get(mesh_index as usize)?;
    for k in first..first + count {
        let Some(&(strip, triangle, node)) = leaves.references.get(k as usize) else { break };
        if node < 0 {
            continue;
        }
        let Some((plane, _, _)) = collision.nodes.node(node as usize) else { continue };
        if plane != hit.plane {
            continue;
        }
        let si = u32::from(strip);
        let (Some(a), Some(b), Some(c)) = (vertex_position(mesh, si), vertex_position(mesh, si + 1), vertex_position(mesh, si + 2)) else {
            continue;
        };
        if let Some((s, t)) = point_in_triangle(point, a, b, c) {
            return Some(RenderTriangleHit {
                bsp: bsp.index,
                cluster: if instance.is_none() { cluster } else { None },
                instance,
                mesh: mesh_index,
                part: part_of(mesh, si)?,
                strip_index: si,
                lightmap_triangle: u32::from(triangle),
                s,
                t,
                point,
            });
        }
    }
    None
}

/// The three vertices of the triangle at index `first` through `get`,
/// combined by `lerp`.
fn interpolate<T: Copy>(mesh: &LevelMesh, first: u32, get: impl Fn(usize) -> Option<T>, lerp: impl Fn(T, T, T) -> T) -> Option<T> {
    let i = |k: u32| mesh.indices.get((first + k) as usize).map(|&v| v as usize);
    let (a, b, c) = (get(i(0)?)?, get(i(1)?)?, get(i(2)?)?);
    Some(lerp(a, b, c))
}

fn bary3(a: [f32; 3], b: [f32; 3], c: [f32; 3], s: f32, t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * s + (c[k] - a[k]) * t)
}

/// What one ray found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RaySample {
    /// A render triangle with its radiosity.
    Hit(RenderTriangleHit, Halo2Radiosity),
    /// The ray hit a transparent part.
    Transparent,
    /// The ray hit nothing, or no render triangle held the hit.
    Miss,
}

/// Cast one ray (`start`, `v`) into the active BSPs and sample the surface
/// it hits (`object_lights_cast_ray` + `object_lights_sample_surface`).
pub fn sample_ray(level: &Level, sampling: &mut Halo2Sampling, diffuse: &mut dyn FnMut(&TagRef) -> Option<StoredTexels>, start: RealPoint3d, v: RealVector3d) -> RaySample {
    let flags = CollisionTestFlags::halo2_light_sample();
    // The nearest hit over the active BSPs, structure or instance.
    let mut best: Option<(BspIndex, Option<u16>, BspHit, [f32; 3])> = None;
    let mut best_t = 1.0f32;
    for c in level.collision.bsps.iter().filter(|c| level.active.contains(c.index)) {
        if let Some(h) = c.structure.test_vector(start, v, best_t, flags) {
            best_t = h.t;
            best = Some((c.index, None, h, [h.point.x, h.point.y, h.point.z]));
        }
        if let Some(h) = c.instances.test_vector(start, v, best_t, flags) {
            best_t = h.local.t;
            best = Some((c.index, Some(h.instance), h.local, [h.local.point.x, h.local.point.y, h.local.point.z]));
        }
    }
    let Some((bsp_index, instance, hit, point)) = best else { return RaySample::Miss };
    let (Some(bsp), Some(collision)) = (level.bsps.iter().find(|b| b.index == bsp_index), level.collision.bsp(bsp_index)) else {
        return RaySample::Miss;
    };
    let Some(bs) = sampling.bsps.iter().position(|b| b.index == bsp_index) else { return RaySample::Miss };
    let (leaves, model) = match instance {
        None => (&sampling.bsps[bs].structure, &collision.structure),
        Some(i) => {
            let Some(def) = collision.instances.instances.iter().find(|x| x.instance == i).map(|x| x.definition) else {
                return RaySample::Miss;
            };
            let (Some(l), Some(Some(m))) = (sampling.bsps[bs].definitions.get(def as usize), collision.instances.definitions.get(def as usize)) else {
                return RaySample::Miss;
            };
            (l, m)
        }
    };
    let cluster = if instance.is_none() { collision.cluster_of_leaf(hit.leaf) } else { None };
    let Some(tri) = find_render_triangle(bsp, leaves, model, &hit, point, instance, cluster) else { return RaySample::Miss };
    let Some(mesh) = bsp.geometry.meshes.get(tri.mesh as usize) else { return RaySample::Miss };
    let Some(part) = mesh.parts.get(tri.part as usize) else { return RaySample::Miss };
    if matches!(part.part_type, blam_tags::render_model::GeometryPartType::Transparent | blam_tags::render_model::GeometryPartType::LightmapOnly) {
        return RaySample::Transparent;
    }
    let (s, t) = (tri.s, tri.t);
    // The incident vector at the strip triangle.
    let incident = interpolate(mesh, tri.strip_index, |i| mesh.vertices.get(i).map(|v| [v.vert_color.i, v.vert_color.j, v.vert_color.k]), |a, b, c| bary3(a, b, c, s, t))
        .unwrap_or([0.0; 3]);
    // The lightmap colour.
    let lightmap = bsp.lightmap.as_ref();
    let lm_first = tri.lightmap_triangle * 3;
    let per_vertex = instance
        .and_then(|i| bsp.structure.instances.get(i as usize))
        .is_some_and(|i| i.lightmapping_policy == LightmappingPolicy::PerVertex);
    let lightmap_color = if per_vertex {
        // The bucket's colour at the instance's section offset.
        instance
            .and_then(|i| lightmap.and_then(|l| l.instances.get(i as usize)).and_then(|r| r.bucket))
            .and_then(|(bucket, offset)| {
                let block = lightmap?.per_vertex.get(bucket as usize)?;
                let color = |i: usize| {
                    let base = (usize::from(offset) + i) * 12;
                    let f = |k: usize| -> Option<f32> {
                        let lo = u32::from(*block.halves.get(base + 2 * k)?);
                        let hi = u32::from(*block.halves.get(base + 2 * k + 1)?);
                        Some(f32::from_bits(lo | (hi << 16)))
                    };
                    Some([f(0)?, f(1)?, f(2)?])
                };
                interpolate(mesh, tri.strip_index, color, |a, b, c| bary3(a, b, c, s, t))
            })
            .unwrap_or([0.0; 3])
    } else {
        let image = match instance {
            None => tri.cluster.and_then(|c| lightmap.and_then(|l| l.clusters.get(c as usize))).and_then(|r| r.bitmap_index),
            Some(i) => lightmap.and_then(|l| l.instances.get(i as usize)).and_then(|r| r.bitmap_index),
        };
        let uv = interpolate(
            mesh,
            lm_first,
            |i| mesh.vertices.get(i).map(|v| [v.lightmap_texcoord.x, v.lightmap_texcoord.y, 0.0]),
            |a, b, c| bary3(a, b, c, s, t),
        );
        match (image.filter(|&i| i >= 0), uv) {
            (Some(image), Some(uv)) => sampling.bsps[bs].page(image as usize).and_then(|p| halo2_texel(p, [uv[0], uv[1]])).map_or([0.0; 3], |c| [c[0], c[1], c[2]]),
            _ => [0.0; 3],
        }
    };
    // The diffuse colour: the part's shader's diffuse map at the texcoord.
    let shader = bsp.structure.materials.get(usize::from(part.material_index)).filter(|r| !r.path.is_empty());
    let texcoord = interpolate(mesh, tri.strip_index, |i| mesh.vertices.get(i).map(|v| [v.texcoord.x, v.texcoord.y, 0.0]), |a, b, c| bary3(a, b, c, s, t));
    let diffuse_color = shader
        .and_then(|r| {
            let texels = sampling.diffuse.entry(r.path.to_ascii_lowercase()).or_insert_with(|| diffuse(r)).as_ref()?;
            let uv = texcoord?;
            halo2_texel(texels, [uv[0], uv[1]]).map(|c| [c[0], c[1], c[2]])
        })
        .unwrap_or([0.5; 3]);
    RaySample::Hit(
        tri,
        Halo2Radiosity { incident, diffuse: pixel32_round_trip(diffuse_color), lightmap: pixel32_round_trip(lightmap_color) },
    )
}

/// A shader's diffuse map (`runtime properties[0].diffuse map`, else the
/// parameter named `base_map` `[inferred]`), image 0.
pub fn shader_diffuse_map(p: &BackendTags, shader: &TagRef) -> Option<StoredTexels> {
    let tag = p.read_tag_shared(&shader.group, &shader.path).ok()?;
    let root = tag.root();
    let from_runtime = root.field("runtime properties").and_then(|f| f.as_block()).and_then(|b| b.element(0)).and_then(|e| tag_ref_field(&e, "diffuse map"));
    let bitmap = from_runtime.or_else(|| {
        root.field("parameters")
            .and_then(|f| f.as_block())
            .and_then(|b| b.iter().find(|e| e.read_string_id("name").is_some_and(|n| n.eq_ignore_ascii_case("base_map"))))
            .and_then(|e| tag_ref_field(&e, "bitmap"))
    })?;
    let b = p.read_tag_shared(&bitmap.group, &bitmap.path).ok()?;
    StoredTexels::from_tag(&b, 0)
}

/// Where an object's lighting came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo2LightingSource {
    /// A ray found a lightmapped render triangle.
    Lightmap,
    /// The level has lightmaps but every ray failed (or met a transparent
    /// part): `object_lights_get_radiosity` (M `0x8FF190`) returns false,
    /// so `render_object_update_cached_lighting` (M `0x6B5300`) never sets
    /// the state's "sampled" byte (+2) and never maps a radiosity: the
    /// record stays the new state's [`Halo2RenderLighting::render_default`].
    NoHit,
    /// The level has no lightmaps: the sampler writes nothing, the zeroed
    /// radiosity is mapped (3-h2 §5.1).
    NoLightmaps,
}

/// Which lightmap-layer implementation an object draws with
/// (`render_visible_section_get_lightmap_mode` M `0x6C2830`, 2-h2 §2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo2ObjectLightmapMode {
    /// 1, per-vertex: a scenery with a `scenery object info` entry; the
    /// index into it.
    PerVertex(u16),
    /// 2, dynamic: the object's own record.
    Dynamic,
    /// 3, default lighting.
    Default,
}

/// One created object's lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2ObjectLight {
    pub lighting: Halo2RenderLighting,
    pub radiosity: Halo2Radiosity,
    pub source: Halo2LightingSource,
    pub mode: Halo2ObjectLightmapMode,
    /// The triangle the sample came from.
    pub hit: Option<RenderTriangleHit>,
}

/// An object definition as the lighting reads it.
#[derive(Debug, Clone, Default)]
pub struct Halo2ObjectDefinition {
    /// Flag `search cardinal direction lightmaps on failure`.
    pub search_cardinal: bool,
    pub bounding_offset: [f32; 3],
    /// A scenery's `lightmapping policy` is `Dynamic`.
    pub dynamic_lightmapping: bool,
}

/// Each placed definition read once.
pub fn halo2_object_definitions_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> HashMap<String, Halo2ObjectDefinition> {
    let mut out: HashMap<String, Halo2ObjectDefinition> = HashMap::new();
    for o in &level.objects {
        let Some(r) = level.scenario.placements.get(o.placement as usize).and_then(|pl| pl.definition.as_ref()) else { continue };
        let key = r.path.to_ascii_lowercase();
        if out.contains_key(&key) {
            continue;
        }
        let def = halo2_object_definition_read(p, r, warnings);
        out.insert(key, def);
    }
    out
}

/// One object definition as the lighting reads it (an entry of [`halo2_object_definitions_load`]);
/// the default when it will not read (a warning says why).
pub fn halo2_object_definition_read(p: &BackendTags, r: &TagRef, warnings: &mut Vec<String>) -> Halo2ObjectDefinition {
    match p.read_tag_shared(&r.group, &r.path) {
        Ok(t) => {
            let root = t.root();
            let mut d = Halo2ObjectDefinition::default();
            if let Some(obj) = object_struct(root, 0) {
                let flags = obj.read_flag_names("flags").unwrap_or_default();
                d.search_cardinal = flags.iter().any(|(_, n)| n.starts_with("search cardinal direction lightmaps"));
                let o = obj.read_point3d("bounding offset");
                d.bounding_offset = [o.x, o.y, o.z];
            }
            d.dynamic_lightmapping = root.read_enum_name("lightmapping policy").is_some_and(|n| n.eq_ignore_ascii_case("Dynamic"));
            d
        }
        Err(e) => {
            warnings.push(format!("definition {}: {e}", r.path));
            Halo2ObjectDefinition::default()
        }
    }
}

/// The rotation of a placement's yaw, pitch, roll applied to `v` (object
/// space: forward, left, up). Halo 2 builds a placement's forward and up
/// through `matrix4x3_rotation_from_angles` (Sapien `0x5C3F60`, called by
/// `object_placement_data_new_from_scenario_object` `0x9DB180` through
/// `0x58A480`): yaw about world Z, then pitch about world Y, then roll about
/// world X, the same matrix as the later games'
/// [`euler_basis`](crate::render::render_objects_static_lighting::euler_basis).
/// Forward is therefore not `(cy·cp, sy·cp, sp)` once roll and yaw are both
/// set: a truck placed at pitch 1.18, roll −π/2 lies on its side.
pub fn rotate_euler(e: RealEulerAngles3d, v: [f32; 3]) -> [f32; 3] {
    let [forward, left, up] = crate::render::render_objects_static_lighting::euler_basis(e);
    [0, 1, 2].map(|k| forward[k] * v[0] + left[k] * v[1] + up[k] * v[2])
}

/// The rays of `object_lights_sample_lightmap_rays`: five cardinal ones with
/// the search flag, else one down.
pub fn sample_directions(search_cardinal: bool) -> &'static [[f32; 3]] {
    const FIVE: [[f32; 3]; 5] = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, -40.0]];
    const ONE: [[f32; 3]; 1] = [[0.0, 0.0, -10.0]];
    if search_cardinal { &FIVE } else { &ONE }
}

/// One object's light (module doc).
pub fn halo2_object_light(
    level: &Level,
    sampling: &mut Halo2Sampling,
    diffuse: &mut dyn FnMut(&TagRef) -> Option<StoredTexels>,
    definitions: &HashMap<String, Halo2ObjectDefinition>,
    global: Option<&ChocolateMountain>,
    o: &CreatedObject,
) -> Halo2ObjectLight {
    halo2_object_light_at(level, &level.scenario.placements[o.placement as usize], sampling, diffuse, definitions, global, o)
}

/// The lighting of the object `o` creates from `placement` (an editor's copy, or the level's own:
/// [`halo2_object_light`]); only `o.bsps` is read of `o`.
pub fn halo2_object_light_at(
    level: &Level,
    placement: &crate::scenario::scenario::Placement,
    sampling: &mut Halo2Sampling,
    diffuse: &mut dyn FnMut(&TagRef) -> Option<StoredTexels>,
    definitions: &HashMap<String, Halo2ObjectDefinition>,
    global: Option<&ChocolateMountain>,
    o: &CreatedObject,
) -> Halo2ObjectLight {
    let def = placement.definition.as_ref().and_then(|r| definitions.get(&r.path.to_ascii_lowercase())).cloned().unwrap_or_default();
    let type_index = halo2_type_index(placement.kind);
    // The BSPs it belongs to decide whether lightmaps are available.
    let available = level.bsps.iter().any(|b| (o.bsps.contains(b.index) || o.bsps.is_empty()) && lightmaps_available(b.lightmap.as_ref()));
    let mode = object_lightmap_mode_at(level, placement, o, &def, available);
    let mut radiosity = Halo2Radiosity::default();
    let mut source = if available { Halo2LightingSource::NoHit } else { Halo2LightingSource::NoLightmaps };
    let mut hit = None;
    if available {
        let s = placement.scale_or_one();
        let off = rotate_euler(placement.rotation, def.bounding_offset);
        let centre = [placement.position.x + off[0] * s, placement.position.y + off[1] * s, placement.position.z + off[2] * s];
        let mut rays: Vec<[f32; 3]> = sample_directions(def.search_cardinal).to_vec();
        if def.search_cardinal {
            rays.push([0.0, 0.0, -10.0]);
        }
        for v in rays {
            let start = RealPoint3d { x: centre[0] - v[0] * 0.001, y: centre[1] - v[1] * 0.001, z: centre[2] - v[2] * 0.001 };
            let vv = RealVector3d { i: v[0], j: v[1], k: v[2] };
            match sample_ray(level, sampling, diffuse, start, vv) {
                RaySample::Hit(t, r) => {
                    radiosity = r;
                    hit = Some(t);
                    source = Halo2LightingSource::Lightmap;
                    break;
                }
                // A transparent surface ends the search (the sampler's
                // result is no longer "no hit").
                RaySample::Transparent => break,
                RaySample::Miss => {}
            }
        }
    }
    // Only a successful sample is mapped (M `0x6B5300`: the mapping runs
    // once the state's byte +2 is set, which a failed
    // `object_lights_get_radiosity` never sets); a level without lightmaps
    // counts as success and maps the zeroed radiosity.
    let lighting = match source {
        Halo2LightingSource::NoHit => Halo2RenderLighting::render_default(),
        Halo2LightingSource::Lightmap | Halo2LightingSource::NoLightmaps => object_lighting_from_radiosity(&radiosity, global, type_index),
    };
    Halo2ObjectLight { lighting, radiosity, source, mode, hit }
}

/// [`object_lightmap_mode_at`] for the level's own placement of `o`.
pub fn object_lightmap_mode(level: &Level, o: &CreatedObject, def: &Halo2ObjectDefinition, available: bool) -> Halo2ObjectLightmapMode {
    object_lightmap_mode_at(level, &level.scenario.placements[o.placement as usize], o, def, available)
}

/// The object's lightmap mode (2-h2 §2.6): a non-dynamic scenery whose
/// object id has a `scenery object info` entry draws per-vertex
/// `[inferred: the render-model checksum is not compared; E-B's reader does
/// not carry it]`; other objects dynamic with lightmaps, default without.
pub fn object_lightmap_mode_at(
    level: &Level,
    placement: &crate::scenario::scenario::Placement,
    o: &CreatedObject,
    def: &Halo2ObjectDefinition,
    available: bool,
) -> Halo2ObjectLightmapMode {
    if !available {
        return Halo2ObjectLightmapMode::Default;
    }
    if placement.kind == ObjectType::Scenery && !def.dynamic_lightmapping {
        for b in level.bsps.iter().filter(|b| o.bsps.contains(b.index)) {
            let Some(l) = &b.lightmap else { continue };
            if let Some(i) = l
                .scenery_probes
                .iter()
                .position(|s| s.unique_id as u32 == placement.unique_id && s.origin_bsp.map(|x| x as u8) == placement.origin_bsp)
            {
                return Halo2ObjectLightmapMode::PerVertex(i as u16);
            }
        }
    }
    Halo2ObjectLightmapMode::Dynamic
}

/// The to-local transform of a world point for instance collision, for
/// callers that test instances themselves.
pub fn instance_local(level: &Level, bsp: BspIndex, instance: u16, p: [f32; 3]) -> Option<[f32; 3]> {
    let c = level.collision.bsp(bsp)?;
    let i = c.instances.instances.iter().find(|x| x.instance == instance)?;
    let (q, _) = to_local(&i.transform, p, [0.0, 0.0, 1.0]);
    Some([q.x, q.y, q.z])
}

/// A Halo 2 level's object-lighting context (P3-F1, `Send`): each active
/// BSP's lightmap sampler (`halo2_sampling_load`, one BSP at a time as the
/// assembly builds it), the placed definitions as the lighting reads them
/// (one an edit brings in is read on demand), the global lighting
/// (`chocolate_mountain`), and the shaders' diffuse maps sampled
/// (`Halo2AssemblyOptions::default`). [`Self::sample`] is the engine's
/// `halo2_object_light` over them, so for the level the assembly built it
/// equals `object_lights[index]`.
pub struct H2ObjectLighting {
    sampling: Halo2Sampling,
    definitions: HashMap<String, Halo2ObjectDefinition>,
    global: Option<ChocolateMountain>,
    warnings: Vec<String>,
}

impl H2ObjectLighting {
    /// What `halo2_level_assembly_with` reads for the object lights of
    /// `level`, read again through `p`.
    pub fn new(level: &Level, p: &BackendTags) -> Self {
        let mut warnings = Vec::new();
        let mut sampling = Halo2Sampling::default();
        for b in &level.bsps {
            let Some(r) = level.scenario.bsps.get(usize::from(b.index)).and_then(|x| x.structure.clone()) else { continue };
            match p.read_tag(&r.group, &r.path) {
                Ok(tag) => {
                    let one = halo2_sampling_load(p, level, &[(b.index, &tag)]);
                    sampling.bsps.extend(one.bsps);
                    sampling.warnings.extend(one.warnings);
                }
                Err(e) => warnings.push(format!("bsp {} {}: {e}", b.index, r.path)),
            }
        }
        warnings.append(&mut sampling.warnings);
        let global = chocolate_mountain_load(p, level, &mut warnings);
        let definitions = halo2_object_definitions_load(p, level, &mut warnings);
        Self { sampling, definitions, global, warnings }
    }

    /// The lighting of the object `object` creates from `placement`
    /// (`halo2_object_light_at`): the lightmap sample under it through the
    /// global lighting. For the level's own
    /// (`level.scenario.placements[object.placement]`, `level.objects[i]`)
    /// it is the assembly's `object_lights[i]`.
    pub fn sample(&mut self, level: &Level, p: &BackendTags, placement: &crate::scenario::scenario::Placement, object: &CreatedObject) -> Halo2ObjectLight {
        if let Some(r) = placement.definition.as_ref() {
            let key = r.path.to_ascii_lowercase();
            if !self.definitions.contains_key(&key) {
                let read = halo2_object_definition_read(p, r, &mut self.warnings);
                self.definitions.insert(key, read);
            }
        }
        let mut diffuse = |r: &TagRef| shader_diffuse_map(p, r);
        halo2_object_light_at(level, placement, &mut self.sampling, &mut diffuse, &self.definitions, self.global.as_ref(), object)
    }

    /// [`Self::sample`] for the level's own object `index`; `None` past the
    /// level's objects or for an object whose placement is missing.
    #[cfg(any(test, feature = "test-support"))]
    pub fn sample_level_object(&mut self, level: &Level, p: &BackendTags, index: usize) -> Option<Halo2ObjectLight> {
        let object = level.objects.get(index)?;
        let placement = level.scenario.placements.get(object.placement as usize)?;
        Some(self.sample(level, p, placement, object))
    }

    /// What would not read (a BSP, a lightmap page, a definition).
    #[cfg(any(test, feature = "test-support"))]
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo 2's placement rotation is Sapien `0x5C3F60`'s: with yaw 0,
    /// pitch 1.179, roll −π/2 (03a_oldmombasa's `e1_truck0`) forward stays
    /// level and up lies flat, the truck on its side. The control: the
    /// yaw-then-pitch-then-roll-about-forward rule this replaced stands the
    /// same truck on its nose (forward z = sin 1.179).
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
        let old_forward = [cp, 0.0, sp];
        assert!((old_forward[2] - forward[2]).abs() > 0.9, "the old rule's forward points up");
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
        // negates it to +0.7597 (3-h2 §5.2). A degree reading (cos 15° =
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

    #[test]
    fn element_choice_takes_the_type_bit_or_all() {
        let e = |bits: u32| LightingVariables { object_affected: bits, ..LightingVariables::default() };
        let g = ChocolateMountain { tag: TagRef::default(), elements: vec![e(0b10 | 1 << 13), e(1 << 7)] };
        // biped (bit 1) → element 0; scenery (type 6, bit 7) → element 1;
        // vehicle (bit 2) → none.
        assert_eq!(g.element_for(0).map(|x| x.object_affected), Some(0b10 | 1 << 13));
        assert_eq!(g.element_for(6).map(|x| x.object_affected), Some(1 << 7));
        assert!(g.element_for(1).is_none());
    }

    #[test]
    fn point_in_triangle_weights() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let (s, t) = point_in_triangle([0.25, 0.5, 0.0], a, b, c).unwrap();
        assert!((s - 0.25).abs() < 1e-6 && (t - 0.5).abs() < 1e-6);
        assert!(point_in_triangle([0.75, 0.5, 0.0], a, b, c).is_none());
    }

    #[test]
    fn texel_fetch_truncates_and_wraps() {
        // trunc(4 × 0.1 − 0.5) = trunc(−0.1) = 0; trunc(4 × 1.2 − 0.5) = 4 → 0.
        let pick = |c: f32, n: u32| ((n as f32 * c - 0.5) as i64).rem_euclid(i64::from(n));
        assert_eq!(pick(0.1, 4), 0);
        assert_eq!(pick(1.2, 4), 0);
        assert_eq!(pick(0.9, 4), 3);
        // trunc(4 × −0.3 − 0.5) = trunc(−1.7) = −1; the game masks with
        // `& (size − 1)` (power of two) or `(size + a % size) % size`: 3.
        assert_eq!(pick(-0.3, 4), 3);
    }
}
