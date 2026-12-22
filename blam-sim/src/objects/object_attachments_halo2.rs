//! Halo 2 object attachments and the dynamic lights of a level: the
//! `light` tags placed by the scenario's `light volumes` and hung on objects
//! by their definitions' `attachments`, worked to what `render_lights`
//! hands the passes. Package W9d (no Ares counterpart: Halo 2's
//! `objects\lights.cpp`, `render\render_lights.cpp`,
//! `rasterizer\rasterizer_lights.cpp`, read in MCC `halo2_tag_test.exe`,
//! M addresses).
//!
//! - **What hangs on an object** ([`read_h2_attached_features`],
//!   [`read_h2_extension_weapon_features`]): its flares, lights, antennas,
//!   particles, light volumes, contrails, liquids, cloth and extension
//!   weapons, as the object preview loads them (from Baboon's `h2/attached`).
//! - **Attachments** (`object_new` → the attachments' creation, the model
//!   for which is CE's `object_attachments_halo1`): each element of the
//!   object definition's `attachments`: the tag (`type`), its `marker`, the
//!   change colour it is tinted by and the function (`primary scale`) whose
//!   value its colours and size interpolate by.
//! - **Object lights** (`sub_8EB720`, the object attachment light's
//!   `light_new`): none for a tag with `no illumination` and no `lens flare`,
//!   nor (outside game modes 4 and 5) for `default lightmap setting` =
//!   `lightmaps only`; the datum's "on" bit (bit 0) is `!no illumination`.
//! - **Scenario lights** (`light_new_from_scenario` M `0x8EB8E0`): created
//!   unless the tag has `no illumination` (a `lens flare` creates it anyway)
//!   or the placement's `lightmap type` is `lightmaps only` (outside game
//!   modes 4 and 5); the datum's "on" bit is always set and its value
//!   (datum +204 and +208) is 1.
//! - **Its value** (`sub_8ED2A0`, run at creation and each update): a
//!   scenario light takes the tag's upper bounds (diffuse +100, specular +76,
//!   brightness +116); an object's light interpolates the diffuse and
//!   specular bounds by its attachment function's value
//!   (`object_get_function_value`; the bounds' alphas are 1, so the change
//!   colour adds nothing) and lerps the brightness by it; every colour is
//!   clamped to 0..1, the brightness doubled and clamped to 0..4, the size
//!   `lerp(size modifier, value)`. The light is on when its datum's bit 0
//!   is set, its size is above 0 and any colour is not black.
//! - **Drawn** (`sub_6BBFE0`, the visible-light gate of `render_lights`):
//!   not `only render in first person` in a third-person view, bright enough
//!   ([`halo2_light_visible`]) and in a cluster (datum +72);
//!   `rasterizer_render_light` (M `0x6B9840`) then
//!   draws render layers 14 (albedo) and 12 (diffuse) per light, and 13
//!   (specular) only when the specular colour exceeds 0.01, which
//!   `rasterizer_light_begin` (M `0x947870`) zeroes for a sphere light
//!   outside a cinematic (`sub_4D3B00`: cinematic globals +10).
//!
//! The postprocess's defaults (as the GL preview reads tool's, `h2::lights`):
//! a `size modifer` with both bounds below 0.0001 reads 1..1, `brightness
//! bounds` 0..0 reads 1..1, unset diffuse bounds read white, unset specular
//! bounds the diffuse ones (`no specular`: black), and a `specular radius`
//! of 0 the `radius`.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::RealEulerAngles3d;

use crate::geometry::geometry_sampling::{object_struct, read_tag};
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo2};
use blam_tags::game::GameFamily;
use blam_tags::math::real_math::{BoundingSphere, cross, distance, distance_squared, dot, length, perpendicular, plus, plus_scaled, scaled, unit_or_unchanged};
use crate::objects::light_locations::{LightOwner, LightSearch, light_find_valid_point};
use crate::objects::object_edits::ObjectMove;
use crate::objects::lights::{LightGeometry, aim};
use crate::physics::collisions::LeafLocator;
use crate::render::render_objects_static_lighting_halo2::rotate_euler;
use crate::scenario::scenario_lights::{LightShape, light_definition};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::cluster_partitions::engine_point;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// One element of a Halo 2 object definition's `attachments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Halo2Attachment {
    /// `type`: a `light`, `light_volume`, `lens_flare`, `effect`,
    /// `contrail`, `particle_system` or `sound_looping`.
    pub tag: TagReference,
    /// `marker` as stored (an empty name is the object's origin).
    pub marker: String,
    /// `primary scale`: the object function its value reads; `None` reads 1.
    pub primary_scale: Option<String>,
    pub secondary_scale: Option<String>,
    /// `change color`: 0 = primary … 3 = quaternary; `None` for none.
    pub change_color: Option<u8>,
}

/// The change colour an attachment's `change color` option names.
pub fn halo2_change_color_slot(option: Option<&str>) -> Option<u8> {
    match option?.trim().to_ascii_lowercase().as_str() {
        "primary" => Some(0),
        "secondary" => Some(1),
        "tertiary" => Some(2),
        "quaternary" => Some(3),
        _ => None,
    }
}

/// An object struct's `attachments`, each naming a tag.
pub fn halo2_attachments_read(object: &TagStruct<'_>) -> Vec<Halo2Attachment> {
    let Some(block) = object.field("attachments").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .filter_map(|a| {
            let tag = tag_ref_field(&a, "type")?;
            let name = |field: &str| a.read_string_id(field).filter(|s| !s.is_empty());
            Some(Halo2Attachment {
                tag,
                marker: a.read_string_id("marker").or_else(|| a.read_string("marker")).unwrap_or_default(),
                primary_scale: name("primary scale"),
                secondary_scale: name("secondary scale"),
                change_color: halo2_change_color_slot(a.read_enum_option("change color").as_deref()),
            })
        })
        .collect()
}

/// Object definition `definition`'s attachments; none for a tag that does not
/// read.
pub fn halo2_definition_attachments(p: &BackendTags, definition: &TagReference, warnings: &mut Vec<String>) -> Vec<Halo2Attachment> {
    read_tag(p, definition, warnings).and_then(|tag| object_struct(tag.root(), 0).map(|object| halo2_attachments_read(&object))).unwrap_or_default()
}

/// Per [`Level::objects`] index, its definition's attachments, each
/// definition read once.
pub fn halo2_object_attachments(level: &Level, p: &BackendTags, warnings: &mut Vec<String>) -> Vec<Vec<Halo2Attachment>> {
    let mut by_definition: HashMap<String, Vec<Halo2Attachment>> = HashMap::new();
    level
        .objects
        .iter()
        .map(|o| {
            let Some(def) = level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()) else { return Vec::new() };
            let key = format!("{}|{}", crate::tag_files::reference_group_name(def), def.path.to_ascii_lowercase());
            if let Some(known) = by_definition.get(&key) {
                return known.clone();
            }
            let read = halo2_definition_attachments(p, def, warnings);
            by_definition.insert(key, read.clone());
            read
        })
        .collect()
}

/// A `light` tag's `type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Halo2LightType {
    #[default]
    Sphere,
    Orthogonal,
    Projective,
    Pyramid,
}

/// The `light` flags read here, by bit.
pub mod light_flags {
    pub const NO_ILLUMINATION: u32 = 1 << 0;
    pub const NO_SPECULAR: u32 = 1 << 1;
    pub const NO_SHADOW: u32 = 1 << 3;
    pub const ONLY_FIRST_PERSON: u32 = 1 << 5;
    pub const ONLY_THIRD_PERSON: u32 = 1 << 6;
    pub const ONLY_DYNAMIC_ENVMAP: u32 = 1 << 10;
    pub const IGNORE_PARENT_OBJECT: u32 = 1 << 11;
    pub const IGNORE_ALL_PARENTS: u32 = 1 << 13;
    pub const FRAMERATE_KILLER: u32 = 1 << 20;
}

/// What a `light` tag gives a dynamic light (the fields `sub_8ED2A0`,
/// `sub_8EB100` and `rasterizer_light_begin` read), with the postprocess's
/// defaults applied (module doc).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2LightDefinition {
    pub tag: TagReference,
    pub kind: Halo2LightType,
    /// `flags` as stored (bits in [`light_flags`]).
    pub flags: u32,
    /// `size modifer` lower and upper.
    pub size: [f32; 2],
    pub radius: f32,
    pub specular_radius: f32,
    /// `bounding radius`: the least radius its bounding sphere takes.
    pub bounding_radius: f32,
    /// The shape of any light but a sphere.
    pub frustum: Option<LightShape>,
    /// How far past its sphere it begins to fade out, by its `illumination
    /// fade`.
    pub fade_begins: f32,
    /// `interpolation flags`: `blend in hsv`, `...more colors`.
    pub hsv: bool,
    pub more_colors: bool,
    /// Lower and upper bounds, clamped to 0..1.
    pub diffuse: [[f32; 3]; 2],
    pub specular: [[f32; 3]; 2],
    /// `brightness bounds`.
    pub brightness: [f32; 2],
    /// `diffuse contrast`: 0 default (linear), 1 high, 2 low, 3 very low.
    pub diffuse_contrast: u8,
    /// `default lightmap setting` is `lightmaps only`.
    pub lightmaps_only: bool,
    /// It names a `lens flare`.
    pub has_lens_flare: bool,
}

/// What `sub_8ED2A0` leaves a light at one value: its diffuse and specular
/// colours scaled by its brightness (each at most 4, the GL preview's
/// `H2Light::shine`), its size and its radius (`max(radius, specular
/// radius) × size`, `sub_8EB100` as `light_new_from_scenario` takes it; a
/// frustum's is how far it reaches).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2LightShine {
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
    pub brightness: f32,
    pub size: f32,
    pub radius: f32,
}

/// The light's falloff texture (`LIGHT falloff`, texture extern 9:
/// `rasterizer_set_texture_extern` M `0x917510` binds `globals.rasterizer
/// data.distance attenuation` for every light).
pub const HALO2_DISTANCE_ATTENUATION: &str = "rasterizer\\distance_attenuation";

fn lerp(bounds: [f32; 2], t: f32) -> f32 {
    bounds[0] * (1.0 - t) + bounds[1] * t
}

/// The squared length one of a light's colours must pass for it to draw.
const LEAST_VISIBLE_COLOR: f32 = 0.05;

/// Whether a light of these colours (0 to 1, before its brightness) is
/// bright enough to draw (MCC Sapien `0x9F7580`). A view collects no dim
/// light (`0x673F70`), so its lens flare does not draw either.
pub fn halo2_light_visible(diffuse: [f32; 3], specular: [f32; 3]) -> bool {
    [diffuse, specular].iter().any(|&color| dot(color, color) > LEAST_VISIBLE_COLOR)
}

/// How far a light takes to fade out by its distance (MCC Sapien
/// `0x9F94D0`).
const LIGHT_FADE_LENGTH: f32 = 10.0;
/// The part of itself a light must keep, and the radius it must reach, for
/// a view to collect it (MCC Sapien `0x9F7580`).
const LEAST_COLLECTED: f32 = 0.0001;

/// How far past its sphere a light of this `illumination fade` begins to
/// fade out (MCC Sapien `0xE18BC4`).
fn light_fade_begins(option: Option<&str>) -> f32 {
    match option.map(|option| option.trim().to_ascii_lowercase()).as_deref() {
        Some("fade far") => 15.0,
        Some("fade medium") => 10.0,
        Some("fade close") => 5.0,
        Some("fade very close") => 0.0,
        _ => 20.0,
    }
}

/// The sphere round `points` (MCC Sapien `0xB5EC00`): its centre halfway
/// between the two farthest apart, out to the point farthest from there.
fn sphere_round(points: &[[f32; 3]]) -> BoundingSphere {
    let first = points.first().copied().unwrap_or_default();
    let mut ends = (first, first);
    for (index, &a) in points.iter().enumerate() {
        for &b in &points[index + 1..] {
            if distance_squared(a, b) > distance_squared(ends.0, ends.1) {
                ends = (a, b);
            }
        }
    }
    let center = scaled(plus(ends.0, ends.1), 0.5);
    BoundingSphere { center, radius: points.iter().map(|&point| distance(point, center)).fold(0.0, f32::max) }
}

/// A light as a view collects it, for itself and for its lens flare (MCC
/// Sapien `0x673F70`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2FlareLight {
    pub search: LightSearch,
    /// The sphere its fade is measured from.
    lit: BoundingSphere,
    fade_begins: f32,
}

impl Halo2FlareLight {
    /// How much of the light is left at its distance from an eye at `eye`
    /// (its datum's `+256`).
    pub fn fade(&self, eye: [f32; 3]) -> f32 {
        let past = distance(self.lit.center, eye) - self.lit.radius - self.fade_begins;
        1.0 - (past / LIGHT_FADE_LENGTH).clamp(0.0, 1.0)
    }

    /// Whether the light has not faded out for an eye at `eye`.
    pub fn reaches(&self, eye: [f32; 3]) -> bool {
        self.fade(eye) > LEAST_COLLECTED
    }

    /// The light after its object's move ([`LightSearch::moved`]).
    pub fn moved(&self, by: &ObjectMove) -> Self {
        Self { search: self.search.moved(by), lit: BoundingSphere { center: by.point(self.lit.center), ..self.lit }, ..*self }
    }
}

impl Halo2LightDefinition {
    /// The definition read from a `light` tag's root.
    pub fn read(tag: TagReference, root: &TagStruct<'_>) -> Self {
        let flags = root.read_flag_names("flags").unwrap_or_default().iter().fold(0u32, |m, (bit, _)| if *bit < 32 { m | (1 << bit) } else { m });
        let kind = match root.read_enum_option("type").as_deref().map(str::to_ascii_lowercase).as_deref() {
            Some("orthogonal") => Halo2LightType::Orthogonal,
            Some("projective") => Halo2LightType::Projective,
            Some("pyramid") => Halo2LightType::Pyramid,
            _ => Halo2LightType::Sphere,
        };
        let size = root.read_real_bounds("size modifer");
        let size = if size.lower < 0.0001 && size.upper < 0.0001 { [1.0, 1.0] } else { [size.lower, size.upper] };
        let rgb = |name: &str| {
            let c = root.read_rgb(name);
            [c.red, c.green, c.blue]
        };
        let unset = |colors: &[[f32; 3]; 2]| colors.iter().flatten().all(|c| *c < 0.0001);
        let mut diffuse = [rgb("diffuse lower bound"), rgb("diffuse upper bound")];
        if unset(&diffuse) {
            diffuse = [[1.0; 3]; 2];
        }
        let mut specular = [rgb("specular lower bound"), rgb("specular upper bound")];
        if flags & light_flags::NO_SPECULAR != 0 {
            specular = [[0.0; 3]; 2];
        } else if unset(&specular) {
            specular = diffuse;
        }
        let saturate = |colors: [[f32; 3]; 2]| colors.map(|c| c.map(|v| v.clamp(0.0, 1.0)));
        let brightness = root.read_real_bounds("brightness bounds");
        let brightness = if brightness.lower == 0.0 && brightness.upper == 0.0 { [1.0, 1.0] } else { [brightness.lower, brightness.upper] };
        let radius = root.read_real("radius").unwrap_or(0.0);
        let specular_radius = root.read_real("specular radius").filter(|r| *r != 0.0).unwrap_or(radius);
        let interpolation: Vec<String> = root.read_flag_names("interpolation flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
        let diffuse_contrast = match root.read_enum_option("diffuse contrast").as_deref().map(str::to_ascii_lowercase).as_deref() {
            Some("high") => 1,
            Some("low") => 2,
            Some("very low") => 3,
            _ => 0,
        };
        let frustum = match light_definition(GameFamily::Halo2, root).0 {
            LightShape::Sphere { .. } => None,
            // A pyramid's near end is a point (MCC Sapien `0x9F6640`).
            LightShape::Frustum { height_scale, field_of_view, falloff, cutoff, .. } if kind == Halo2LightType::Pyramid => {
                Some(LightShape::Frustum { near_width: 0.0, height_scale, field_of_view, falloff, cutoff })
            }
            shape => Some(shape),
        };
        Self {
            tag,
            kind,
            flags,
            size,
            radius,
            specular_radius,
            bounding_radius: root.read_real("bounding radius").unwrap_or(0.0),
            frustum,
            fade_begins: light_fade_begins(root.read_enum_option("illumination fade").as_deref()),
            hsv: interpolation.iter().any(|n| n.starts_with("blend in hsv")),
            more_colors: interpolation.iter().any(|n| n.starts_with("...more colors")),
            diffuse: saturate(diffuse),
            specular: saturate(specular),
            brightness,
            diffuse_contrast,
            lightmaps_only: root.read_enum_option("default lightmap setting").is_some_and(|o| o.eq_ignore_ascii_case("lightmaps only")),
            has_lens_flare: root.read_tag_ref_with_group("lens flare").is_some_and(|(_, path)| !path.is_empty()),
        }
    }

    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    /// Whether an object attachment makes this light (`sub_8EB720`, outside
    /// game modes 4 and 5 `[inferred: a game view]`), and whether it is
    /// on then (its datum's bit 0).
    pub fn object_light_created(&self) -> Option<bool> {
        let no_illumination = self.has(light_flags::NO_ILLUMINATION);
        if (no_illumination && !self.has_lens_flare) || self.lightmaps_only {
            return None;
        }
        Some(!no_illumination)
    }

    /// Whether a scenario placement makes this light
    /// (`light_new_from_scenario`, module doc): `placement_lightmaps_only`
    /// is the placement's `lightmap type` = `lightmaps only` (outside game
    /// modes 4 and 5). Its datum is always on.
    pub fn scenario_light_created(&self, placement_lightmaps_only: bool) -> bool {
        self.has_lens_flare || (!self.has(light_flags::NO_ILLUMINATION) && !placement_lightmaps_only)
    }

    /// `sub_8ED2A0` at `value` (module doc): `None` while the light is out
    /// (size not above 0), too dim to draw ([`halo2_light_visible`]) or
    /// reaches nothing.
    pub fn shine(&self, value: f32) -> Option<Halo2LightShine> {
        let flags = RgbInterpolation { hsv: self.hsv, long_way: self.more_colors };
        let diffuse = rgb_colors_interpolate_halo2(flags, self.diffuse[0], self.diffuse[1], value).map(|c| c.clamp(0.0, 1.0));
        let specular = rgb_colors_interpolate_halo2(flags, self.specular[0], self.specular[1], value).map(|c| c.clamp(0.0, 1.0));
        let brightness = (lerp(self.brightness, value) * 2.0).clamp(0.0, 4.0);
        let size = lerp(self.size, value);
        if size <= 0.0 || !halo2_light_visible(diffuse, specular) {
            return None;
        }
        let reach = self.frustum.as_ref().map_or(self.radius.max(self.specular_radius), LightShape::reach);
        let radius = reach * size;
        if radius <= 0.0001 {
            return None;
        }
        Some(Halo2LightShine { diffuse: diffuse.map(|c| (c * brightness).min(4.0)), specular: specular.map(|c| (c * brightness).min(4.0)), brightness, size, radius })
    }

    /// The light's bounding sphere (MCC Sapien `0x9F8120`): about `point`,
    /// the place it is looked for at, `offset` along the way to its target,
    /// and as large as its upper `size modifer` makes it. A frustum's
    /// reaches the corners of its far end, `offset` or not.
    pub fn bounding_sphere(&self, point: [f32; 3], offset: f32) -> BoundingSphere {
        let (offset, reach) = match &self.frustum {
            Some(frustum) => {
                let (width, height) = frustum.frustum_size(frustum.reach()).unwrap_or_default();
                (0.0, length([frustum.reach(), width * 0.5, height * 0.5]))
            }
            None if self.has(light_flags::NO_SPECULAR) => (offset, self.radius),
            None => (offset, self.radius.max(self.specular_radius)),
        };
        BoundingSphere { center: point, radius: offset + (reach * self.size[1]).max(self.bounding_radius) }
    }

    /// Where a light standing at `point` is looked for (MCC Sapien
    /// `0x9F7640`): one that casts no shadow falls back on its owner's
    /// location, an ownerless one on its bounding sphere's centre.
    pub fn search(&self, point: [f32; 3], offset: f32, owner: Option<LightOwner>) -> LightSearch {
        LightSearch { point, bounds: self.bounding_sphere(point, offset), falls_back: self.has(light_flags::NO_SHADOW), owner, end: None }
    }

    /// The light at `position` as a third-person view collects it for its
    /// lens flare, looked for at `marched` (a point toward its target and
    /// how far along that is) where it has one. None for a light no such
    /// view collects.
    pub fn flare_light(&self, position: [f32; 3], forward: [f32; 3], marched: Option<([f32; 3], f32)>, owner: Option<LightOwner>) -> Option<Halo2FlareLight> {
        let (point, offset) = marched.unwrap_or((position, 0.0));
        let search = self.search(point, offset, owner);
        if self.has(light_flags::ONLY_FIRST_PERSON) || search.bounds.radius <= LEAST_COLLECTED {
            return None;
        }
        // A frustum fades by the sphere round its eight corners. The roll
        // of an attached one is not kept with its flare.
        let lit = self.frustum.as_ref().map_or(search.bounds, |frustum| {
            let up = unit_or_unchanged(perpendicular(forward));
            let right = cross(forward, up);
            let corners: Vec<[f32; 3]> = [0.0, frustum.reach()]
                .into_iter()
                .flat_map(|along| {
                    let (width, height) = frustum.frustum_size(along).unwrap_or_default();
                    let middle = plus_scaled(position, forward, along);
                    [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(x, y)| plus_scaled(plus_scaled(middle, right, x * width), up, y * height))
                })
                .collect();
            sphere_round(&corners)
        });
        Some(Halo2FlareLight { search, lit, fade_begins: self.fade_begins })
    }

    /// Whether `rasterizer_render_light` draws its specular layer outside a
    /// cinematic: never for a sphere (module doc); a frustum's when its
    /// specular colour exceeds 0.01.
    pub fn draws_specular(&self, shine: &Halo2LightShine) -> bool {
        self.kind != Halo2LightType::Sphere && shine.specular.iter().any(|c| *c > 0.01)
    }
}

/// `path`'s light definition, read through `p`.
pub fn halo2_light_load(p: &BackendTags, tag: &TagReference, warnings: &mut Vec<String>) -> Option<Halo2LightDefinition> {
    let file = read_tag(p, tag, warnings)?;
    Some(Halo2LightDefinition::read(tag.clone(), &file.root()))
}

/// Where a dynamic light comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum Halo2LightSource {
    /// `scenario.light volumes[i]`.
    Scenario(usize),
    /// Object `object`'s attachment `attachment`.
    Object { object: usize, attachment: usize },
    /// Light `light` an effect running on object `object` makes
    /// (`effect_generate_part` → `sub_A861F0`, MCC halo2_mcc_tool).
    Effect { object: usize, light: usize },
}

impl Halo2LightSource {
    /// The object the light hangs on: an effect's is kept apart, and what
    /// goes by a light's object takes it for one of none (MCC Sapien
    /// `0x9F7250`).
    pub fn parent(&self) -> Option<usize> {
        match *self {
            Self::Object { object, .. } => Some(object),
            Self::Scenario(_) | Self::Effect { .. } => None,
        }
    }

    /// The object that made the light; a scenario light has none.
    pub fn owner_object(&self) -> Option<usize> {
        match *self {
            Self::Object { object, .. } | Self::Effect { object, .. } => Some(object),
            Self::Scenario(_) => None,
        }
    }
}

/// A scenario light placed (`light_new_from_scenario`): at the placement's
/// position, pointing along its rotation's forward with its up.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2ScenarioLight {
    pub index: usize,
    pub tag: TagReference,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The placement's `lightmap type` is `lightmaps only`
    /// ([`Halo2LightDefinition::scenario_light_created`]'s argument).
    pub lightmaps_only: bool,
    /// The placement's `target point`.
    pub target_point: [f32; 3],
    /// The shape its `custom geometry` gives in place of the tag's.
    pub custom_geometry: Option<LightShape>,
}

impl Halo2ScenarioLight {
    /// The light as placed (`sub_8EB100`, halo2_tag_test): `definition` with
    /// the placement's own type and radius where it gives custom geometry. A
    /// sphere's specular radius keeps its share of the tag's radius.
    pub fn as_placed(&self, definition: &Halo2LightDefinition) -> Halo2LightDefinition {
        let mut placed = definition.clone();
        match self.custom_geometry {
            Some(LightShape::Sphere { radius }) => {
                placed.kind = Halo2LightType::Sphere;
                placed.frustum = None;
                placed.radius = radius;
                placed.specular_radius = if definition.specular_radius != 0.0 { definition.specular_radius / definition.radius * radius } else { radius };
            }
            Some(shape @ LightShape::Frustum { .. }) => {
                if definition.kind == Halo2LightType::Sphere {
                    placed.kind = Halo2LightType::Projective;
                }
                placed.frustum = Some(shape);
            }
            None => {}
        }
        placed
    }

    /// Where the light `definition` ([`Self::as_placed`]) stands, and its
    /// target (`light_new_from_scenario`, halo2_tag_test `0x8EB8E0`): one
    /// that casts shadows stands 0.001 toward its target.
    pub fn aimed(&self, definition: &Halo2LightDefinition) -> ([f32; 3], [f32; 3]) {
        let geometry = match &definition.frustum {
            Some(frustum) => LightGeometry { frustum: true, cutoff: frustum.reach(), ..LightGeometry::default() },
            None => LightGeometry { radius: definition.radius.max(definition.specular_radius), ..LightGeometry::default() },
        };
        let steps_off = !definition.has(light_flags::NO_ILLUMINATION | light_flags::NO_SHADOW);
        aim(self.position, self.forward, self.target_point, &geometry, steps_off)
    }

    /// The light `definition` ([`Self::as_placed`]) as a view of `level`
    /// collects it for its lens flare; none for one that is never collected.
    pub fn flare_light(&self, level: &Level, definition: &Halo2LightDefinition) -> Option<Halo2FlareLight> {
        // A scenario light's value is 1.
        if !halo2_light_visible(definition.diffuse[1], definition.specular[1]) {
            return None;
        }
        let (position, target) = self.aimed(definition);
        let marched = light_find_valid_point(&|p| level.collision.cluster_at(level.active, engine_point(p)), position, target);
        definition.flare_light(position, self.forward, marched, None)
    }
}

/// A placement's forward and up (`rotate_euler`).
pub fn halo2_light_axes(rotation: RealEulerAngles3d) -> ([f32; 3], [f32; 3]) {
    (rotate_euler(rotation, [1.0, 0.0, 0.0]), rotate_euler(rotation, [0.0, 0.0, 1.0]))
}

/// The scenario's `light volumes` with a light tag, placed.
pub fn halo2_scenario_lights(level: &Level) -> Vec<Halo2ScenarioLight> {
    level
        .scenario
        .light_volumes
        .iter()
        .enumerate()
        .filter_map(|(index, light)| {
            let tag = light.definition.clone().filter(|d| !d.path.is_empty())?;
            let (forward, up) = halo2_light_axes(light.rotation);
            let position = light.position.to_array();
            Some(Halo2ScenarioLight {
                index,
                tag,
                position,
                forward,
                up,
                lightmaps_only: light.lightmaps_only,
                target_point: light.target_point.map_or(position, |target| target.to_array()),
                custom_geometry: light.custom_geometry,
            })
        })
        .collect()
}

/// What hangs on a Halo 2 object, its own or one attached to another: its
/// flares and lights, antennas (its own only), particle systems, light
/// volumes, contrails, liquids, cloth and extension weapons, at `cx`'s markers
/// as its frame places them. An attached object's carry its name, which its
/// owner's panel plays its event effects by.
pub fn read_h2_attached_features<F, R>(
    cx: &crate::tag_files::object_load::load_cx::LoadCx<'_, F, R>,
    preview: &mut crate::models::models::LoadedRenderModel,
) where
    F: Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (crate::objects::object_markers::MarkerFrame, usize),
    R: crate::objects::objects::ObjectReader + ?Sized,
{
    use crate::objects::object_attachments::named;
    let crate::tag_files::object_load::load_cx::LoadCx {
        reader,
        object,
        owner,
        markers,
        frame,
        name,
    } = *cx;
    let reader: &crate::tag_files::tag_loader::TagLoader = reader.borrow();
    // Without Game Shaders, the cloth alone (`TagLoader::game_shaders`).
    if !reader.game_shaders() {
        crate::objects::cloth::read_cloth(cx, preview, crate::objects::cloth::ClothGame::Halo2, [0.0; 3]);
        return;
    }
    extend_h2_flares(cx, preview);
    // `object_attach_antennas` runs for the object itself; what it holds
    // brings none.
    if name.is_none() {
        preview.antennas = crate::objects::antennas::read_antennas(reader, object, markers, frame, None);
        // The object's own effects' decal parts, which only a level places.
        preview.h2.effect_decals = crate::effects::decals_halo2::read_h2_effect_decals(reader, object, markers, frame);
    }
    // Particle systems carry the held object's event effects (`firing
    // effect` and the rest), which its owner's panel plays by name.
    let particles = crate::effects::particles::read_particles(reader, object, owner, markers, frame);
    preview.particles.extend(named(particles, name).map(std::sync::Arc::new));
    extend_h2_volumes_and_contrails(cx, preview);
    let liquids = crate::effects::liquid_halo2::read_h2_liquids(reader, object, owner, markers, frame);
    preview.h2.liquids.extend(named(liquids, name));
    crate::objects::cloth::read_cloth(cx, preview, crate::objects::cloth::ClothGame::Halo2, [0.0; 3]);
    crate::objects::objects::read_extension_weapons(cx, preview);
}

/// `cx`'s object's flares, point lights and gel lights, under its name.
fn extend_h2_flares<F, R>(
    cx: &crate::tag_files::object_load::load_cx::LoadCx<'_, F, R>,
    preview: &mut crate::models::models::LoadedRenderModel,
) where
    F: Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (crate::objects::object_markers::MarkerFrame, usize),
    R: std::borrow::Borrow<crate::tag_files::tag_loader::TagLoader> + ?Sized,
{
    use crate::objects::object_attachments::named;
    let crate::tag_files::object_load::load_cx::LoadCx {
        reader,
        object,
        owner,
        markers,
        frame,
        name,
    } = *cx;
    let crate::objects::lights_halo2::H2LightsFound {
        flares,
        points,
        gels,
    } = crate::objects::lights_halo2::read_h2_flares(reader.borrow(), object, owner, markers, frame);
    preview.h2.flares.extend(named(flares, name));
    preview.h2.point_lights.extend(named(points, name));
    preview.h2.gel_lights.extend(named(gels, name));
}

/// `cx`'s object's light volumes and contrails, under its name.
fn extend_h2_volumes_and_contrails<F, R>(
    cx: &crate::tag_files::object_load::load_cx::LoadCx<'_, F, R>,
    preview: &mut crate::models::models::LoadedRenderModel,
) where
    F: Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (crate::objects::object_markers::MarkerFrame, usize),
    R: std::borrow::Borrow<crate::tag_files::tag_loader::TagLoader> + ?Sized,
{
    use crate::objects::object_attachments::named;
    let crate::tag_files::object_load::load_cx::LoadCx {
        reader,
        object,
        owner,
        markers,
        frame,
        name,
    } = *cx;
    let reader: &crate::tag_files::tag_loader::TagLoader = reader.borrow();
    let volumes = crate::effects::light_volumes_halo2::read_h2_light_volumes(reader, object, owner, markers, frame);
    preview.h2.light_volumes.extend(named(volumes, name));
    let contrails = crate::effects::contrails_halo2::read_h2_contrails(reader, object, owner, markers, frame);
    preview.h2.contrails.extend(named(contrails, name));
}

/// What a Halo 2 unit's `extension of parent` weapon (`cx`'s object) plays at
/// the unit's markers: its particles, flares and lights, light volumes and
/// contrails, under the name `cx` gives.
pub fn read_h2_extension_weapon_features<F, R>(
    cx: &crate::tag_files::object_load::load_cx::LoadCx<'_, F, R>,
    preview: &mut crate::models::models::LoadedRenderModel,
) where
    F: Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (crate::objects::object_markers::MarkerFrame, usize),
    R: std::borrow::Borrow<crate::tag_files::tag_loader::TagLoader> + ?Sized,
{
    use crate::objects::object_attachments::named;
    let crate::tag_files::object_load::load_cx::LoadCx {
        reader,
        object: weapon,
        owner,
        markers,
        frame,
        name: within,
    } = *cx;
    let reader: &crate::tag_files::tag_loader::TagLoader = reader.borrow();
    // Game Shaders' alone (`TagLoader::game_shaders`).
    if !reader.game_shaders() {
        return;
    }
    let particles = crate::effects::particles::read_particles(reader, weapon, owner, markers, frame);
    preview.particles.extend(named(particles, within).map(std::sync::Arc::new));
    extend_h2_flares(cx, preview);
    extend_h2_volumes_and_contrails(cx, preview);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(diffuse: [[f32; 3]; 2]) -> Halo2LightDefinition {
        Halo2LightDefinition { size: [1.0, 1.0], radius: 4.0, specular_radius: 4.0, diffuse, specular: diffuse, brightness: [0.5, 1.0], ..Halo2LightDefinition::default() }
    }

    #[test]
    fn change_colour_slots_read_their_names() {
        assert_eq!(halo2_change_color_slot(Some("none")), None);
        assert_eq!(halo2_change_color_slot(Some("primary")), Some(0));
        assert_eq!(halo2_change_color_slot(Some("Quaternary")), Some(3));
        assert_eq!(halo2_change_color_slot(None), None);
    }

    /// The brightness doubles and lerps by the value; the colour follows the
    /// bounds; a black lower bound at value 0 is out (the control: value 1
    /// is lit).
    #[test]
    fn a_light_shines_by_its_value() {
        let l = light([[0.0; 3], [0.5, 0.25, 1.0]]);
        let full = l.shine(1.0).expect("lit at 1");
        assert_eq!(full.brightness, 2.0);
        assert_eq!(full.diffuse, [1.0, 0.5, 2.0]);
        assert_eq!(full.radius, 4.0);
        assert!(l.shine(0.0).is_none(), "black at value 0");
        let half = l.shine(0.5).expect("lit at 0.5");
        assert!((half.brightness - 1.5).abs() < 1e-6 && (half.diffuse[2] - 0.75).abs() < 1e-6, "{half:?}");
    }

    /// A light draws once either colour's squared length passes 0.05, however
    /// bright it is, in a level and on a previewed object alike, and its
    /// flare with it. The control: the dim one still has a colour.
    #[test]
    fn a_dim_light_draws_neither_itself_nor_its_flare() {
        use crate::objects::lights_halo2::H2Light;
        use crate::render::render_layers_dx9::Dx9Layer;
        for (diffuse, specular, drawn) in [(0.12, 0.0, false), (0.13, 0.0, true), (0.12, 0.12, false), (0.0, 0.13, true)] {
            let placed = Halo2LightDefinition { specular: [[specular; 3]; 2], brightness: [2.0; 2], ..light([[diffuse; 3]; 2]) };
            assert_eq!(placed.shine(1.0).is_some(), drawn, "placed, {diffuse} and {specular}");
            let attached = H2Light {
                interpolation: RgbInterpolation::default(),
                size: placed.size,
                specular: placed.specular,
                diffuse: placed.diffuse,
                brightness: placed.brightness,
                color_animation: None,
                brightness_animation: None,
                diffuse_layer: Dx9Layer::LightDiffuse,
                radius: placed.radius,
                specular_radius: placed.specular_radius,
                effect_duration: 0.0,
                effect_falloff: 0,
                path: String::new(),
            };
            assert_eq!(attached.shine(1.0, 0.0).is_some(), drawn, "attached, {diffuse} and {specular}");
            assert_eq!(attached.flare_color(1.0, 0.0), drawn.then_some([diffuse; 3]), "its flare, {diffuse} and {specular}");
            assert_eq!(attached.diffuse_at(1.0, 0.0), Some([diffuse; 3]));
        }
    }

    /// Each kind of light is gone 10 past where its `illumination fade`
    /// begins, a frustum measured from the sphere round its corners: here
    /// about the middle of its far end. One only the first person sees is
    /// never collected.
    #[test]
    fn a_light_with_a_flare_is_collected_until_it_has_faded_out() {
        let sphere = Halo2LightDefinition { fade_begins: light_fade_begins(Some("fade close")), ..light([[1.0; 3]; 2]) };
        let shape = LightShape::Frustum { near_width: 0.0, height_scale: 1.0, field_of_view: std::f32::consts::FRAC_PI_2, falloff: 1.0, cutoff: 3.0 };
        let frustum = Halo2LightDefinition { kind: Halo2LightType::Projective, frustum: Some(shape), fade_begins: light_fade_begins(Some("fade very close")), ..light([[1.0; 3]; 2]) };
        assert!((frustum.bounding_sphere([0.0; 3], 0.0).radius - 27.0f32.sqrt()).abs() < 1e-4);
        for (definition, gone) in [(&sphere, 4.0 + 5.0 + 10.0), (&frustum, 3.0 + 18.0f32.sqrt() + 10.0)] {
            let light = definition.flare_light([0.0; 3], [1.0, 0.0, 0.0], None, None).expect("collected");
            assert!(light.reaches([gone - 0.1, 0.0, 0.0]), "{:?}", definition.kind);
            assert!(!light.reaches([gone + 0.1, 0.0, 0.0]), "{:?}", definition.kind);
            assert_eq!(light.fade([gone - 10.1, 0.0, 0.0]), 1.0);
            assert!((light.fade([gone - 2.5, 0.0, 0.0]) - 0.25).abs() < 1e-4, "{:?}", definition.kind);
            let first_person = Halo2LightDefinition { flags: light_flags::ONLY_FIRST_PERSON, ..definition.clone() };
            assert_eq!(first_person.flare_light([0.0; 3], [1.0, 0.0, 0.0], None, None), None);
        }
        assert_eq!(light_fade_begins(None), 20.0);
    }

    fn scenario_light(position: [f32; 3], target_point: [f32; 3]) -> Halo2ScenarioLight {
        Halo2ScenarioLight {
            index: 0,
            tag: TagReference::default(),
            position,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            lightmaps_only: false,
            target_point,
            custom_geometry: None,
        }
    }

    /// A light standing under the floor and aimed up through it is looked for
    /// from where its way comes out, its sphere grown by how far that is. It
    /// stays where it stands. Control: one aimed down is looked for where it
    /// stands, which is in no cluster.
    #[test]
    fn a_light_under_the_floor_is_found_on_the_way_to_its_target() {
        use crate::objects::light_locations::light_find_valid_point;
        use crate::structures::structure_bsp_constants::ClusterReference;
        let above_floor = |p: [f32; 3]| (p[2] > 0.0).then_some(ClusterReference { bsp: 0, cluster: 3 });
        let definition = Halo2LightDefinition { flags: light_flags::NO_SHADOW, ..light([[1.0; 3]; 2]) };
        let up = scenario_light([0.0, 0.0, -0.5], [0.0, 0.0, 9.0]);
        let (position, target) = up.aimed(&definition);
        assert_eq!((position, target), ([0.0, 0.0, -0.5], [0.0, 0.0, 3.5]), "4 along the way: its radius");
        let (point, offset) = light_find_valid_point(&above_floor, position, target).expect("found above the floor");
        let search = definition.search(point, offset, None);
        assert!(above_floor(search.point).is_some());
        assert_eq!(search.bounds, BoundingSphere { center: point, radius: offset + 4.0 });
        let down = scenario_light([0.0, 0.0, -0.5], [0.0, 0.0, -9.0]);
        let (position, target) = down.aimed(&definition);
        assert_eq!(light_find_valid_point(&above_floor, position, target), None);
    }

    /// One that casts shadows stands 0.001 toward its target and gets no
    /// fallback; one that casts none stays put and gets it. With its target
    /// on itself it aims along its forward.
    #[test]
    fn a_shadow_casting_light_steps_off_and_does_not_fall_back() {
        let placed = scenario_light([0.0; 3], [0.0; 3]);
        for (flags, x, falls_back) in [(0, 0.001, false), (light_flags::NO_SHADOW, 0.0, true), (light_flags::NO_ILLUMINATION, 0.0, false)] {
            let definition = Halo2LightDefinition { flags, ..light([[1.0; 3]; 2]) };
            let (position, target) = placed.aimed(&definition);
            assert_eq!((position, target), ([x, 0.0, 0.0], [4.0, 0.0, 0.0]), "flags {flags:#x}");
            assert_eq!(definition.search(position, 0.0, None).falls_back, falls_back, "flags {flags:#x}");
        }
    }

    /// The sphere takes the upper size, leaves the specular radius out with
    /// `no specular`, and is never under the tag's bounding radius.
    #[test]
    fn a_light_s_bounding_sphere_follows_its_tag() {
        let base = Halo2LightDefinition { size: [1.0, 2.0], radius: 3.0, specular_radius: 5.0, ..light([[1.0; 3]; 2]) };
        assert_eq!(base.bounding_sphere([0.0; 3], 0.25).radius, 10.25);
        assert_eq!(Halo2LightDefinition { flags: light_flags::NO_SPECULAR, ..base.clone() }.bounding_sphere([0.0; 3], 0.0).radius, 6.0);
        assert_eq!(Halo2LightDefinition { bounding_radius: 20.0, ..base }.bounding_sphere([0.0; 3], 0.0).radius, 20.0);
    }

    /// A placement's custom geometry replaces the tag's type and radius, and
    /// scales the specular radius with it. Control: without it the tag's.
    #[test]
    fn custom_geometry_replaces_the_tag_s() {
        let definition = Halo2LightDefinition { specular_radius: 2.0, ..light([[1.0; 3]; 2]) };
        let mut placed = scenario_light([0.0; 3], [0.0; 3]);
        assert_eq!(placed.as_placed(&definition), definition);
        placed.custom_geometry = Some(LightShape::Sphere { radius: 1.0 });
        let small = placed.as_placed(&definition);
        assert_eq!((small.radius, small.specular_radius), (1.0, 0.5));
        assert_eq!(small.shine(1.0).map(|shine| shine.radius), Some(1.0));
        placed.custom_geometry = Some(LightShape::Frustum { near_width: 1.0, height_scale: 1.0, field_of_view: 0.5, falloff: 1.0, cutoff: 2.0 });
        let beam = placed.as_placed(&definition);
        assert_eq!((beam.kind, beam.frustum), (Halo2LightType::Projective, placed.custom_geometry));
        placed.custom_geometry = Some(LightShape::Sphere { radius: 1.0 });
        assert_eq!(placed.as_placed(&beam).frustum, None);
    }

    /// A sphere never draws specular outside a cinematic; a frustum does
    /// when its specular colour is above 0.01 (the control).
    #[test]
    fn spheres_draw_no_specular() {
        let mut l = light([[1.0; 3]; 2]);
        let shine = l.shine(1.0).unwrap();
        assert!(!l.draws_specular(&shine));
        l.kind = Halo2LightType::Projective;
        assert!(l.draws_specular(&shine));
    }

    /// Creation: `no illumination` makes no light unless it has a flare;
    /// `lightmaps only` makes no object light (the control: a plain light
    /// is made and on).
    #[test]
    fn creation_follows_the_flags() {
        let plain = light([[1.0; 3]; 2]);
        assert_eq!(plain.object_light_created(), Some(true));
        assert!(plain.scenario_light_created(false));
        assert!(!plain.scenario_light_created(true));
        let dark = Halo2LightDefinition { flags: light_flags::NO_ILLUMINATION, ..plain.clone() };
        assert_eq!(dark.object_light_created(), None);
        assert!(!dark.scenario_light_created(false));
        let flared = Halo2LightDefinition { has_lens_flare: true, ..dark };
        assert_eq!(flared.object_light_created(), Some(false));
        let baked = Halo2LightDefinition { lightmaps_only: true, ..plain };
        assert_eq!(baked.object_light_created(), None);
    }

    /// Coagulation's scenario lights: 20 of its 21 `light volumes` are
    /// placed `lightmaps only` (their light is in the lightmap), so
    /// `light_new_from_scenario` makes none of them; volume 12 is
    /// `dynamic only` (the control: read as not lightmaps only, and a plain
    /// definition makes it).
    #[test]
    fn coagulation_lightmaps_only_placements_make_no_light() {
        use blam_tags::game::GameId;
        use blam_tags::test_kits::{definitions_root, kit_tags};
        use crate::objects::object_placement::CreationOptions;
        use crate::scenario::scenario_zone_state::level_load;
        use crate::tag_files::BackendTags;
        let Some(tags) = kit_tags("BLAM_TEST_H2EK") else {
            eprintln!("BLAM_TEST_H2EK unset, skipped");
            return;
        };
        let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
        let level = level_load(&kit, "scenarios\\multi\\halo\\coagulation\\coagulation", None, &CreationOptions::default()).expect("coagulation loads");
        let placed = halo2_scenario_lights(&level);
        assert_eq!(placed.len(), 21);
        let baked: Vec<usize> = placed.iter().filter(|l| l.lightmaps_only).map(|l| l.index).collect();
        assert_eq!(baked.len(), 20, "{baked:?}");
        assert!(!placed[12].lightmaps_only, "volume 12 is dynamic only");
        let mut warnings = Vec::new();
        let made: Vec<usize> = placed
            .iter()
            .filter(|l| halo2_light_load(&kit, &l.tag, &mut warnings).is_some_and(|d| d.scenario_light_created(l.lightmaps_only)))
            .map(|l| l.index)
            .collect();
        assert_eq!(made, vec![12], "{warnings:?}");
    }
}
