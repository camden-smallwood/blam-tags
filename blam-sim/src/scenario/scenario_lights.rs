//! Ares `scenario/scenario_lights`: the scenario's light volumes (their
//! shapes from the `light` definitions or the element's custom geometry,
//! their axes, and where their projection rays land on structure), its probe
//! points (cubemaps, their reference points, airprobes, Halo 2's SH lighting
//! points) and its skies, for the debug views (`blam_render::objects::lights`
//! draws them). The lights that shine are the assembly's
//! ([`LevelLights`](crate::scenario::scenario_level_assembly::LevelLights)).

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::euler_basis;
use blam_tags::math::real_math::{cross, minus as sub, plus as add, scaled as scale, unit_by_reciprocal_over_pico};
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::tag_image::TagImage;
use crate::objects::light_definitions::LightDefinition;
use crate::objects::lights::gel_aspect;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::scenario::scenario::{LightData, LightPlacement};
use crate::scenario::scenario_layers::{Category, ScenarioLayers};
use crate::scenario::scenario_subjects::{SubjectBlockId, SubjectElement, SubjectRef};
use crate::scenario::scenario_zone_state::{Level, LevelError, LoadedLevel};
use crate::tag_files::Tags;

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
    /// (`Halo3Light::size_sphere`).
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
    /// its cutoff corners, then its center; a sphere: ±forward, ±up,
    /// ±right); `None` where a ray hit nothing.
    pub projection: Vec<Option<[f32; 3]>>,
}

impl LightMarker {
    pub fn right(&self) -> [f32; 3] {
        unit_by_reciprocal_over_pico(cross(self.forward, self.up))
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
            ProbeKind::ReferencePoint | ProbeKind::ShLightingPoint => None,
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
// Shapes

/// What Halo 2 holds a cone's angle to (`0xA51670`), degrees.
const HALO2_CONE_DEGREES: [f32; 2] = [1.0, 120.0];
/// The narrowest a frustum starts (Ares `lights.cpp:2247`).
const LEAST_WIDTH: f32 = 1e-4;

fn halo2_cone(angle: f32) -> f32 {
    angle.clamp(HALO2_CONE_DEGREES[0].to_radians(), HALO2_CONE_DEGREES[1].to_radians())
}

/// A `light` tag's own geometry and gel, for the games whose scenarios place
/// lights. The gel's aspect is in the height already.
fn tag_shape(tags: &Tags, tag: &TagReference) -> Result<Option<(LightShape, Option<TagImage>)>, TagLoadError> {
    let definition = tags.runtime::<LightDefinition>(tag, &())?;
    Ok(match &*definition {
        LightDefinition::Halo1(_) | LightDefinition::Halo4(_) => None,
        LightDefinition::Halo2(light) => Some(match &light.frustum {
            Some(frustum) => {
                let shape = LightShape::Frustum {
                    near_width: frustum.near_width,
                    height_scale: frustum.stretch,
                    field_of_view: halo2_cone(frustum.half_view * 2.0),
                    falloff: frustum.falloff,
                    cutoff: frustum.cutoff,
                };
                (shape, frustum.gel.clone())
            }
            None => (halo2_unlit_frustum(tags, tag)?.unwrap_or(LightShape::Sphere { radius: light.radius }), None),
        }),
        LightDefinition::Halo3(light) => {
            let own = &light.shape;
            let shape = if own.frustum {
                LightShape::Frustum {
                    near_width: own.near_width,
                    height_scale: own.height_scale,
                    field_of_view: own.field_of_view,
                    falloff: own.falloff,
                    cutoff: own.cutoff,
                }
            } else {
                LightShape::Sphere { radius: own.radius }
            };
            Some((shape, light.gel.clone()))
        }
        LightDefinition::Reach(light) => {
            let shape = if light.frustum {
                LightShape::Frustum {
                    near_width: light.near_width,
                    height_scale: light.height_scale,
                    field_of_view: light.field_of_view,
                    falloff: light.start,
                    cutoff: light.end,
                }
            } else {
                LightShape::Sphere { radius: light.end }
            };
            Some((shape, light.gel.clone()))
        }
    })
}

/// The outline of a Halo 2 light whose type is a frustum and whose definition
/// has none, because it lights nothing that way: `orthogonal`, a parallel
/// beam, or one with a spherical falloff. `None`: a sphere.
fn halo2_unlit_frustum(tags: &Tags, tag: &TagReference) -> Result<Option<LightShape>, TagLoadError> {
    let light = tags.tag(tag)?;
    let root = light.root();
    let is = |option: &str| root.field("type").is_some_and(|kind| kind.enum_is(option));
    let orthogonal = is("orthogonal");
    if !orthogonal && !is("projective") && !is("pyramid") {
        return Ok(None);
    }
    Ok(Some(LightShape::Frustum {
        // A pyramid's near end is a point (`0x9F6640`).
        near_width: if is("pyramid") { 0.0 } else { root.real("near width") },
        height_scale: root.real("height stretch"),
        field_of_view: if orthogonal { 0.0 } else { halo2_cone(root.real("field of view").to_radians()) },
        falloff: root.real("falloff distance"),
        cutoff: root.real("cutoff distance"),
    }))
}

/// The shape a placement's `custom geometry` gives, taken whole in place of
/// the tag's (Halo 2 `0x8EB100`, Halo 3 `0x1409668E0`); a sphere's radius is
/// the cutoff. The tag's gel still stretches it (Halo 2 `0x9F3C98`, Halo 3
/// `0x140964730`).
fn custom_shape(game: GameId, data: &LightData, gel: Option<&TagImage>, tags: &Tags) -> LightShape {
    if !data.frustum {
        return LightShape::Sphere { radius: data.cutoff_distance };
    }
    // 0 is 1, as in `LightShape::frustum_size`.
    let stretch = if data.height_scale == 0.0 { 1.0 } else { data.height_scale };
    LightShape::Frustum {
        near_width: data.width.max(LEAST_WIDTH),
        height_scale: stretch * gel.map_or(1.0, |gel| gel_aspect(tags, gel)),
        field_of_view: if game == GameId::Halo2 { halo2_cone(data.field_of_view) } else { data.field_of_view },
        falloff: data.falloff_distance,
        cutoff: data.cutoff_distance,
    }
}

/// Which way a placed light points and its up: the third and the second row of
/// its rotation, all three angles counted, so that one without a turn points
/// along +Z with its up along +Y (Halo 2 `0x9F6E20`, Halo 3
/// `light_new_from_scenario`, Ares `lights.cpp:968`).
fn light_axes(rotation: RealEulerAngles3d) -> ([f32; 3], [f32; 3]) {
    let [_, left, up] = euler_basis(rotation);
    (up, left)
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
    let center = add(light.position, scale(light.forward, distance));
    let right = light.right();
    let up = light.up;
    [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(dx, dy)| add(add(center, scale(right, dx * w)), scale(up, dy * h)))
}

// ---------------------------------------------------------------------------
// The level's markers

/// Every lighting marker of the level: its light volumes, cubemaps and
/// airprobes with the rows they are edited by, the cubemaps' reference points,
/// Halo 2's SH lighting points, and the skies. Reads the light definitions;
/// the projection rays go against the level's collision. For a worker.
pub fn level_lighting(level: &LoadedLevel, tags: &Tags) -> LightingData {
    let level: &Level = &level.level;
    let scenario = &level.scenario;
    let mut out = LightingData::default();

    // The subject table and the model take their rows from the same tags in the
    // same order, so row and placement stand at the same place.
    if let Some(rows) = scenario.subjects.block(SubjectBlockId::LightVolume) {
        for (row, light) in rows.elements.iter().zip(scenario.light_volumes.iter()) {
            if tags.is_cancelled() {
                return out;
            }
            out.lights.push(light_marker(level, row, light, tags, &mut out.warnings));
        }
    }

    if let Some(rows) = scenario.subjects.block(SubjectBlockId::Cubemap) {
        for (row, cubemap) in rows.elements.iter().zip(scenario.cubemaps.iter()) {
            if tags.is_cancelled() {
                return out;
            }
            let position = row.position.to_array();
            out.probes.push(probe_of(ProbeKind::Cubemap, SubjectBlockId::Cubemap, row));
            out.probes.extend(cubemap.reference_points.iter().map(|at| ProbeMarker {
                kind: ProbeKind::ReferencePoint,
                subject: None,
                name: None,
                position: at.to_array(),
                parent: Some(position),
            }));
        }
    }
    if let Some(rows) = scenario.subjects.block(SubjectBlockId::Airprobe) {
        for row in &rows.elements {
            if tags.is_cancelled() {
                return out;
            }
            out.probes.push(probe_of(ProbeKind::Airprobe, SubjectBlockId::Airprobe, row));
        }
    }
    if scenario.game == GameId::Halo2 {
        match sh_lighting_points(level, tags) {
            Ok(points) => out.probes.extend(points.into_iter().map(|position| ProbeMarker {
                kind: ProbeKind::ShLightingPoint,
                subject: None,
                name: None,
                position,
                parent: None,
            })),
            Err(error) => warn(&mut out.warnings, error.to_string()),
        }
    }

    out.skies = scenario
        .skies
        .iter()
        .enumerate()
        .map(|(index, sky)| SkyRow {
            index,
            name: sky.name.and_then(|n| scenario.object_names.get(usize::from(n))).map(|n| n.name.clone()),
            sky: sky.sky.as_ref().map(|s| s.path.clone()),
            active_on_bsps: sky.active_on_bsps.iter().collect(),
        })
        .collect();
    out
}

/// One light volume, with where its rays land.
fn light_marker(level: &Level, row: &SubjectElement, light: &LightPlacement, tags: &Tags, warnings: &mut Vec<String>) -> LightMarker {
    let definition = light.definition.as_ref();
    let own = definition.and_then(|tag| match tag_shape(tags, tag) {
        Ok(own) => own,
        Err(error) => {
            warn(warnings, format!("light {}: {error}", tag.path));
            None
        }
    });
    let (own_shape, gel) = own.map_or((None, None), |(shape, gel)| (Some(shape), gel));
    let custom = light.data.custom_geometry;
    let (forward, up) = light_axes(light.rotation);
    let mut marker = LightMarker {
        subject: SubjectRef::element(row.source, SubjectBlockId::LightVolume, row.index),
        name: row.name.clone(),
        definition: definition.map(|tag| tag.path.clone()),
        position: light.position.to_array(),
        forward: unit_by_reciprocal_over_pico(forward),
        up: unit_by_reciprocal_over_pico(up),
        shape: if custom { Some(custom_shape(level.scenario.game, &light.data, gel.as_ref(), tags)) } else { own_shape },
        custom_geometry: custom,
        gel: gel.map(|gel| gel.bitmap.path),
        projection: Vec::new(),
    };
    marker.projection = projection_targets(&marker)
        .into_iter()
        .map(|target| {
            let [i, j, k] = sub(target, marker.position);
            let hit = level.collision.test_vector(level.active, point(marker.position), RealVector3d { i, j, k }, CollisionTestFlags::front_facing());
            hit.map(|hit| hit.point.to_array())
        })
        .collect();
    marker
}

fn probe_of(kind: ProbeKind, block: SubjectBlockId, row: &SubjectElement) -> ProbeMarker {
    ProbeMarker {
        kind,
        subject: Some(SubjectRef::element(row.source, block, row.index)),
        name: row.name.clone(),
        position: row.position.to_array(),
        parent: None,
    }
}

/// Each text once: twenty lights may share a tag that does not read.
fn warn(warnings: &mut Vec<String>, text: String) {
    if !warnings.contains(&text) {
        warnings.push(text);
    }
}

/// Halo 2's SH lighting points, from the tag that gives the level its structure
/// lighting: the resource the scenario names, else the scenario's own block.
/// None where the resource does not read.
fn sh_lighting_points(level: &Level, tags: &Tags) -> Result<Vec<[f32; 3]>, LevelError> {
    let layers = ScenarioLayers::open(tags, &level.scenario.path)?;
    let mut points = Vec::new();
    for layer in layers.sources(Category::StructureLighting) {
        let block = if layer.source.is_scenario() { "structure bsp lighting" } else { "structure lighting" };
        for bsp in layer.tag.root().elements(block) {
            if tags.is_cancelled() {
                return Err(LevelError::Cancelled);
            }
            points.extend(bsp.elements("lighting points").iter().map(|e| e.read_point3d("position").to_array()));
        }
    }
    Ok(points)
}

/// Every element of block `block` of `root`.
pub fn elements_of<'a>(root: &TagStruct<'a>, block: &str) -> Vec<TagStruct<'a>> {
    root.elements(block)
}

/// A unit vector perpendicular to `a`.
pub fn any_perpendicular(a: [f32; 3]) -> [f32; 3] {
    let other = if a[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    unit_by_reciprocal_over_pico(cross(cross(a, other), a))
}

fn point(a: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: a[0], y: a[1], z: a[2] }
}
