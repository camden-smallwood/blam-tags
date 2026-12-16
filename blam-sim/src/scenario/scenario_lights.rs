//! Ares `scenario/scenario_lights`: the scenario's light volumes (their
//! shapes from the `light` definitions or the element's custom geometry,
//! their axes, and where their projection rays land on structure), its probe
//! points (cubemaps, their reference points, airprobes, Halo 2's SH lighting
//! points) and its skies, read for the debug views (`blam_render::objects::lights`
//! draws them). Orientation follows Halo 3: zero rotation points the light
//! along `euler_basis`'s third row, its up along the second (Ares
//! `lights.cpp:968–1039`); Halo 2 is taken to be the same **[U]**.
//!
//! The owning-tag readers ([`OwnerTags`], [`with_element`]) are shared with
//! `sound::sound_scenery`.

use std::collections::HashMap;

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::{TagFile, TagStruct};

use crate::math::real_math::{cross, length, minus as sub, plus as add, scaled as scale};
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::render::render_objects_static_lighting::euler_basis;
use crate::scenario::scenario::PlacementSource;
use crate::scenario::scenario_constants::LevelFamily;
use crate::scenario::scenario_resources::resource_references;
use crate::scenario::scenario_subjects::{
    SubjectBlock, SubjectBlockId, SubjectElement, SubjectOrientation, SubjectRef, SubjectSource, SubjectTable,
};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

// ---------------------------------------------------------------------------
// Data

/// A light's shape as placed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightShape {
    Sphere { radius: f32 },
    /// Distances from the near plane; `field_of_view` in radians (0: a
    /// parallel beam, Halo 2's `orthogonal`).
    Frustum { near_width: f32, height_scale: f32, field_of_view: f32, falloff: f32, cutoff: f32 },
}

impl LightShape {
    /// How far the light reaches: a sphere's radius, a frustum's cutoff.
    pub fn reach(&self) -> f32 {
        match *self {
            LightShape::Sphere { radius } => radius,
            LightShape::Frustum { cutoff, .. } => cutoff,
        }
    }

    /// The bounding sphere at `position` facing `forward`: the sphere's
    /// own, or the sphere round a frustum's cutoff length
    /// (`Halo3Light::sphere`).
    pub fn bounding_sphere(&self, position: [f32; 3], forward: [f32; 3]) -> ([f32; 3], f32) {
        match *self {
            LightShape::Sphere { radius } => (position, radius),
            LightShape::Frustum { near_width, field_of_view, cutoff, .. } => {
                let half = cutoff * 0.5;
                let spread = half * (field_of_view * 0.5).tan() + near_width * 0.5;
                (add(position, scale(forward, half)), (half * half + spread * spread).sqrt())
            }
        }
    }

    /// A frustum's width and height at `distance` from its near plane.
    pub fn frustum_size(&self, distance: f32) -> Option<(f32, f32)> {
        let LightShape::Frustum { near_width, height_scale, field_of_view, .. } = *self else { return None };
        let width = near_width + 2.0 * (field_of_view * 0.5).tan() * distance;
        let aspect = if height_scale == 0.0 { 1.0 } else { height_scale };
        Some((width, width * aspect))
    }
}

/// One scenario light volume.
#[derive(Debug, Clone, PartialEq)]
pub struct LightMarker {
    pub subject: SubjectRef,
    pub name: Option<String>,
    /// The palette entry's `light` tag path; `None` for a NONE entry.
    pub definition: Option<String>,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// `None`: no definition, or it did not read (the marker alone draws).
    pub shape: Option<LightShape>,
    /// The element's `light data` gave the shape (`custom geometry`).
    pub custom_geometry: bool,
    /// The definition's gel bitmap.
    pub gel: Option<String>,
    /// Where the projection rays hit structure, in ray order (a frustum:
    /// its cutoff corners, then its centre; a sphere: ±forward, ±up,
    /// ±right); `None` where a ray hit nothing.
    pub projection: Vec<Option<[f32; 3]>>,
}

impl LightMarker {
    pub fn right(&self) -> [f32; 3] {
        normalize(cross(self.forward, self.up))
    }

    /// One line for the card: the shape, or why there is none.
    pub fn summary(&self) -> String {
        let custom = if self.custom_geometry { " (custom)" } else { "" };
        match (self.shape, &self.definition) {
            (Some(LightShape::Sphere { radius }), _) => format!("sphere, radius {radius:.2}{custom}"),
            (Some(LightShape::Frustum { field_of_view, cutoff, .. }), _) => format!("frustum, cutoff {cutoff:.2}, fov {:.1}°{custom}", field_of_view.to_degrees()),
            (None, None) => "no definition".to_owned(),
            (None, Some(_)) => "definition did not read".to_owned(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeKind {
    Cubemap,
    /// A cubemap's reference point (Reach, Halo 4).
    ReferencePoint,
    Airprobe,
    /// Halo 2's spherical-harmonic lighting point.
    ShLightingPoint,
}

impl ProbeKind {
    pub fn label(self) -> &'static str {
        match self {
            ProbeKind::Cubemap => "Cubemaps",
            ProbeKind::ReferencePoint => "Cubemap reference points",
            ProbeKind::Airprobe => "Airprobes",
            ProbeKind::ShLightingPoint => "SH lighting points",
        }
    }

    /// The subject-table row its points are (cubemaps and airprobes).
    pub fn block(self) -> Option<SubjectBlockId> {
        match self {
            ProbeKind::Cubemap => Some(SubjectBlockId::Cubemap),
            ProbeKind::Airprobe => Some(SubjectBlockId::Airprobe),
            _ => None,
        }
    }
}

/// A probe point.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeMarker {
    pub kind: ProbeKind,
    /// Cubemaps and airprobes are subjects; the others are not.
    pub subject: Option<SubjectRef>,
    pub name: Option<String>,
    pub position: [f32; 3],
    /// A reference point's cubemap position.
    pub parent: Option<[f32; 3]>,
}

/// One of the scenario's skies.
#[derive(Debug, Clone, PartialEq)]
pub struct SkyRow {
    pub index: usize,
    pub name: Option<String>,
    pub sky: Option<String>,
    /// `active on bsp flags` (Halo 3 on).
    pub active_on_bsps: Vec<u8>,
}

/// What the lighting card and its overlays show of one level.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LightingData {
    pub lights: Vec<LightMarker>,
    pub probes: Vec<ProbeMarker>,
    pub skies: Vec<SkyRow>,
    /// Tags that did not read, and the like.
    pub warnings: Vec<String>,
}

impl LightingData {
    pub fn count(&self, kind: ProbeKind) -> usize {
        self.probes.iter().filter(|p| p.kind == kind).count()
    }
}

// ---------------------------------------------------------------------------
// Reading (shared with `sound::sound_scenery`)

/// The tags that hold the subject table's elements: the scenario (the
/// provider's document) and each merged source, each read once.
pub struct OwnerTags {
    scenario: String,
    tags: HashMap<SubjectSource, Option<TagFile>>,
}

impl OwnerTags {
    pub fn new(scenario: &str) -> Self {
        Self { scenario: scenario.to_owned(), tags: HashMap::new() }
    }

    /// The tag `source` names (`PlacementSource::Merged(i)` indexes
    /// `table.merges.sources`).
    pub fn get(&mut self, p: &BackendTags, table: &SubjectTable, source: PlacementSource) -> Option<&TagFile> {
        let scenario = &self.scenario;
        self.tags
            .entry(SubjectSource::from(source))
            .or_insert_with(|| match source {
                PlacementSource::Scenario => p.read_tag("scenario", scenario).ok(),
                PlacementSource::Merged(i) => table.merges.sources.get(usize::from(i)).and_then(|s| p.read_tag(&s.group, &s.path).ok()),
            })
            .as_ref()
    }
}

/// The name of `row`'s first hop inside the tag `source` names: the row's
/// own in the scenario or a child scenario, the resource's block in a
/// resource tag.
pub fn owner_block(table: &SubjectTable, row: &SubjectBlock, source: PlacementSource) -> Option<&'static str> {
    match source {
        PlacementSource::Scenario => row.block.first().copied(),
        PlacementSource::Merged(i) => {
            let group = &table.merges.sources.get(usize::from(i))?.group;
            if group == "scenario" { row.block.first().copied() } else { row.resource.map(|r| r.block) }
        }
    }
}

/// Element `index` of block `block` of `root`.
pub fn element_in<'a>(root: TagStruct<'a>, block: &str, index: u32) -> Option<TagStruct<'a>> {
    root.field(block)?.as_block()?.element(index as usize)
}

/// Every element of block `block` of `root`.
pub fn elements_of<'a>(root: &TagStruct<'a>, block: &str) -> Vec<TagStruct<'a>> {
    root.field(block).and_then(|f| f.as_block()).map(|b| (0..b.len()).filter_map(|i| b.element(i)).collect()).unwrap_or_default()
}

/// Whether flags field `field` of `s` has option `name` set (markup after
/// `#` ignored).
pub fn has_flag(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    s.read_flag_names(field).unwrap_or_default().iter().any(|(_, n)| n.split('#').next().is_some_and(|n| n.trim() == name))
}

/// `f` over a depth-one element's struct in the tag that owns it.
pub fn with_element<R>(owners: &mut OwnerTags, p: &BackendTags, table: &SubjectTable, row: &SubjectBlock, e: &SubjectElement, f: impl FnOnce(TagStruct<'_>) -> R) -> Option<R> {
    let block = owner_block(table, row, e.source)?;
    let tag = owners.get(p, table, e.source)?;
    element_in(tag.root(), block, e.index.own()).map(f)
}

/// A `light` tag's own geometry, by field name per family: Halo 2 `type`
/// (sphere / orthogonal / projective / pyramid), `radius`, `near width`,
/// `height stretch`, `field of view` (degrees), `falloff distance`, `cutoff
/// distance`, `gel map`; Halo 3 / ODST / Reach `type` (sphere / frustum),
/// `maximum distance` (Reach's clean name: `attenuation end distance`),
/// `frustum near width`, `frustum height scale`, `frustum field of view`
/// (degrees), `gel bitmap`, falloff = cutoff = maximum distance (Ares
/// `lights.cpp:968–1039`, `games::halo3::lights::tag_geometry`).
fn light_definition(family: LevelFamily, root: &TagStruct<'_>) -> (LightShape, Option<String>) {
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let kind = root.field("type");
    if matches!(family, LevelFamily::Halo2) {
        let gel = root.read_tag_ref_path("gel map").filter(|g| !g.is_empty());
        if kind.as_ref().is_none_or(|k| k.enum_is("sphere")) {
            return (LightShape::Sphere { radius: real("radius") }, gel);
        }
        let orthogonal = kind.as_ref().is_some_and(|k| k.enum_is("orthogonal"));
        let shape = LightShape::Frustum {
            near_width: real("near width"),
            height_scale: real("height stretch"),
            field_of_view: if orthogonal { 0.0 } else { real("field of view").to_radians() },
            falloff: real("falloff distance"),
            cutoff: real("cutoff distance"),
        };
        return (shape, gel);
    }
    let gel = root.read_tag_ref_path("gel bitmap").filter(|g| !g.is_empty());
    let maximum = root.read_real("maximum distance").or_else(|| root.read_real("attenuation end distance")).unwrap_or(0.0);
    if kind.as_ref().is_some_and(|k| k.enum_is("frustum")) {
        let shape = LightShape::Frustum {
            near_width: real("frustum near width"),
            height_scale: root.read_real("frustum height scale").unwrap_or(1.0),
            field_of_view: real("frustum field of view").to_radians(),
            falloff: maximum,
            cutoff: maximum,
        };
        return (shape, gel);
    }
    (LightShape::Sphere { radius: maximum }, gel)
}

/// The element's `light data` geometry when its `custom geometry` flag is
/// set (Halo 2, 3, ODST and Reach share the struct): `type`, `width`,
/// `height scale`, `field of view` (an angle: radians), `falloff distance`,
/// `cutoff distance`; a sphere's radius is the cutoff
/// (`games::halo3::lights`).
fn custom_geometry(element: &TagStruct<'_>) -> Option<LightShape> {
    let data = element.descend("light data")?;
    if !has_flag(&data, "flags", "custom geometry") {
        return None;
    }
    let real = |name: &str| data.read_real(name).unwrap_or(0.0);
    let kind = data.field("type");
    let cutoff = real("cutoff distance");
    if kind.as_ref().is_none_or(|k| k.enum_is("sphere")) {
        return Some(LightShape::Sphere { radius: cutoff });
    }
    Some(LightShape::Frustum {
        near_width: real("width").max(1e-4),
        height_scale: data.read_real("height scale").unwrap_or(1.0),
        field_of_view: if kind.as_ref().is_some_and(|k| k.enum_is("orthogonal")) { 0.0 } else { real("field of view") },
        falloff: real("falloff distance"),
        cutoff,
    })
}

/// Forward and up of an element's orientation (Halo 3's light convention:
/// `euler_basis` rows 2 and 1, `games::halo3::lights`).
fn light_axes(orientation: &SubjectOrientation) -> ([f32; 3], [f32; 3]) {
    match orientation {
        SubjectOrientation::Euler(angles) => {
            let [_, left, up] = euler_basis(*angles);
            (up, left)
        }
        SubjectOrientation::Basis { forward, up } => {
            let f = forward.to_array();
            (f, up.as_ref().map_or_else(|| any_perpendicular(f), |u| u.to_array()))
        }
        _ => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    }
}

/// The ends of a light's projection rays.
pub fn projection_targets(light: &LightMarker) -> Vec<[f32; 3]> {
    let Some(shape) = light.shape else { return Vec::new() };
    let p = light.position;
    match shape {
        LightShape::Sphere { radius } => {
            let r = light.right();
            [light.forward, scale(light.forward, -1.0), light.up, scale(light.up, -1.0), r, scale(r, -1.0)].into_iter().map(|d| add(p, scale(d, radius))).collect()
        }
        LightShape::Frustum { cutoff, .. } => {
            let mut out = frustum_quad(light, &shape, cutoff).to_vec();
            out.push(add(p, scale(light.forward, cutoff)));
            out
        }
    }
}

/// A frustum light's quadrilateral at `distance`, in loop order (Ares'
/// `itab = {0, 1, 3, 2}`).
pub fn frustum_quad(light: &LightMarker, shape: &LightShape, distance: f32) -> [[f32; 3]; 4] {
    let (w, h) = shape.frustum_size(distance).unwrap_or((0.0, 0.0));
    let centre = add(light.position, scale(light.forward, distance));
    let right = light.right();
    let up = light.up;
    [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(dx, dy)| add(add(centre, scale(right, dx * w)), scale(up, dy * h)))
}

/// Every lighting marker of the level: the subject table's light volumes,
/// cubemaps and airprobes (merged), the cubemaps' reference points, Halo
/// 2's SH lighting points (the structure lighting resource the scenario
/// names, else its inline block: the resource wins, as the engine merges),
/// and the skies. Reads the light definitions and the owning tags through
/// `p`; the projection rays go against `level`'s collision.
pub fn read_lighting(level: &Level, table: &SubjectTable, p: &BackendTags) -> LightingData {
    let game = table.game;
    let family = LevelFamily::of(game);
    let mut out = LightingData::default();
    let mut owners = OwnerTags::new(&level.scenario.path);
    let mut definitions: HashMap<String, Option<(LightShape, Option<String>)>> = HashMap::new();

    if let Some(block) = table.block(SubjectBlockId::LightVolume) {
        let row = block.row;
        for e in &block.elements {
            let (forward, up) = light_axes(&e.orientation);
            let definition = e.definition.as_ref();
            let read = match definition {
                Some(d) => {
                    if !definitions.contains_key(&d.path) {
                        let value = match (p.read_tag("light", &d.path), family) {
                            (Ok(tag), Some(family)) => Some(light_definition(family, &tag.root())),
                            (Ok(_), None) => None,
                            (Err(error), _) => {
                                out.warnings.push(format!("light {}: {error}", d.path));
                                None
                            }
                        };
                        definitions.insert(d.path.clone(), value);
                    }
                    definitions.get(&d.path).cloned().flatten()
                }
                None => None,
            };
            let custom = with_element(&mut owners, p, table, row, e, |s| custom_geometry(&s)).flatten();
            let mut light = LightMarker {
                subject: SubjectRef::element(e.source.into(), SubjectBlockId::LightVolume, e.index),
                name: e.name.clone(),
                definition: definition.map(|d| d.path.clone()),
                position: e.position.to_array(),
                forward: normalize(forward),
                up: normalize(up),
                shape: custom.or_else(|| read.as_ref().map(|(shape, _)| *shape)),
                custom_geometry: custom.is_some(),
                gel: read.and_then(|(_, gel)| gel),
                projection: Vec::new(),
            };
            light.projection = projection_targets(&light)
                .into_iter()
                .map(|target| {
                    let v = sub(target, light.position);
                    level
                        .collision
                        .test_vector(level.active, point(light.position), RealVector3d { i: v[0], j: v[1], k: v[2] }, CollisionTestFlags::front_facing())
                        .map(|hit| hit.point.to_array())
                })
                .collect();
            out.lights.push(light);
        }
    }

    for kind in [ProbeKind::Cubemap, ProbeKind::Airprobe] {
        let Some(id) = kind.block() else { continue };
        let Some(block) = table.block(id) else { continue };
        for e in &block.elements {
            let position = e.position.to_array();
            out.probes.push(ProbeMarker { kind, subject: Some(SubjectRef::element(e.source.into(), id, e.index)), name: e.name.clone(), position, parent: None });
            if kind == ProbeKind::Cubemap {
                let points = with_element(&mut owners, p, table, block.row, e, |s| reference_points(&s)).unwrap_or_default();
                out.probes.extend(points.into_iter().map(|at| ProbeMarker { kind: ProbeKind::ReferencePoint, subject: None, name: None, position: at, parent: Some(position) }));
            }
        }
    }

    if game == GameId::Halo2 {
        let points = sh_lighting_points(level, p, &mut out.warnings);
        out.probes.extend(points.into_iter().map(|at| ProbeMarker { kind: ProbeKind::ShLightingPoint, subject: None, name: None, position: at, parent: None }));
    }

    out.skies = level
        .scenario
        .skies
        .iter()
        .enumerate()
        .map(|(index, sky)| SkyRow {
            index,
            name: sky.name.and_then(|n| level.scenario.object_names.get(usize::from(n))).map(|n| n.name.clone()),
            sky: sky.sky.as_ref().map(|s| s.path.clone()),
            active_on_bsps: sky.active_on_bsps.iter().collect(),
        })
        .collect();
    out
}

/// A cubemap element's `reference points` (Reach, Halo 4).
fn reference_points(cubemap: &TagStruct<'_>) -> Vec<[f32; 3]> {
    elements_of(cubemap, "reference points").iter().map(|e| e.read_point3d("reference point").to_array()).collect()
}

/// Halo 2's SH lighting points: those of the
/// `scenario_structure_lighting_resource` the scenario names (`structure
/// lighting`), else its inline `structure bsp lighting`; each element's
/// `lighting points/position`.
fn sh_lighting_points(level: &Level, p: &BackendTags, warnings: &mut Vec<String>) -> Vec<[f32; 3]> {
    let Ok(scenario) = p.read_tag("scenario", &level.scenario.path) else { return Vec::new() };
    let resource = resource_references(scenario.root(), GameId::Halo2).into_iter().find(|(r, _)| r.group == "scenario_structure_lighting_resource");
    let from_resource = resource.and_then(|(r, _)| match p.read_tag(&r.group, &r.path) {
        Ok(tag) => Some(lighting_points(&tag.root(), "structure lighting")),
        Err(error) => {
            warnings.push(format!("{} {}: {error}", r.group, r.path));
            None
        }
    });
    from_resource.unwrap_or_else(|| lighting_points(&scenario.root(), "structure bsp lighting"))
}

fn lighting_points(root: &TagStruct<'_>, block: &str) -> Vec<[f32; 3]> {
    elements_of(root, block).iter().flat_map(|bsp| elements_of(bsp, "lighting points").into_iter().map(|e| e.read_point3d("position").to_array()).collect::<Vec<_>>()).collect()
}

/// `a` at unit length; `a` itself when it has none.
pub fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = length(a);
    if l > 1e-12 { scale(a, 1.0 / l) } else { a }
}

/// A unit vector perpendicular to `a`.
pub fn any_perpendicular(a: [f32; 3]) -> [f32; 3] {
    let other = if a[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    normalize(cross(cross(a, other), a))
}

fn point(a: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: a[0], y: a[1], z: a[2] }
}
