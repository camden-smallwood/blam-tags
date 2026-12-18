//! Ares `render/old_render_debug`: the client debug pass's lines for
//! game-data markers and volumes (`render_debug_trigger_volumes`,
//! `render_debug_scenario_comments`) and for objects (`render_debug_objects`,
//! `object_render_debug_internal`): bounding spheres, names, marker handles,
//! collision and physics models; and Only draw selected items' filter on
//! what objects draw.
//!
//! - Volumes follow the game: a trigger volume spans `0..extents` from its
//!   corner along forward, left (up × forward) and up, in red (Ares
//!   `trigger_volume_get_matrix`, `render_debug_trigger_volumes`); a spawn
//!   zone is the disc test's cylinder, `z − |lower| .. z + upper` (Ares
//!   `game_engine_point_within_disc`, `game_engine_spawn_influencer.cpp`'s
//!   `fabs(lower_height)`); comments draw their name in red and their text
//!   in salmon (Ares `render_debug_scenario_comments`).
//! - Point markers are schematic glyphs at [`MARKER_HALF`], not Sapien's
//!   `ui\editor\markers` models.
//! - Not resolved \[U\]: a trigger volume attached to an object's node draws
//!   where its stored corner is (world space); a sector volume draws its
//!   points' outline raised by `extents.k` (the engine's extrusion is not
//!   read); Halo CE trigger volumes take the subject table's reading of the
//!   unnamed 15-real array; Halo CE / Halo 2 decals' raw yaw/pitch chars are
//!   not converted (a cross, no plane); the camera points' field of view is
//!   not read (a nominal 70°).
//! - Objects: the name `"%s|n"` then the definition `"%s.%s|n"` (stripped
//!   path, group) at the object's origin, green; the bounding sphere
//!   (`render_debug_sphere`, `render/render_debug.cpp:1001`: three circles of
//!   16 segments) at the definition's offset, radius × scale, 0.25 where the
//!   radius is 0. Collision and physics are the object's own geometry placed
//!   at each placement; reading them is the host's.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::effects::effect_scenery::placement_transform_of;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::{transform_point, transform_vector};
use blam_sim::scenario::scenario::{Placement, PlacementSource};
use blam_sim::scenario::scenario_subjects::{SubjectBlockId, SubjectElement, SubjectOrientation, SubjectRef, SubjectShape};
use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::render::render_debug::OverlayLines;
use blam_tags::math::real_math::{cross, plus as add, scaled as scale, unit_by_reciprocal_above};
use crate::render::render_debug_commands::{
    DebugMarker, LabelRole, MARKER_HALF, OverlayOut, facing, glyph_arrow, glyph_cylinder, glyph_diamond, glyph_polygon,
};
use crate::render::render_instance::{DrawableTags, Instance};
use crate::render::render_picking::Picked as PickKind;
use crate::render::render_picking_placements::PlacementIndex;
use crate::render::render_scene::Scene;
use crate::render::render_stages::FrameDesc;
use crate::render::render_visibility::VisibleSet;

// ---------------------------------------------------------------------------
// Game-data markers and volumes

/// One marker family: its block and look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Marker {
    PlayerStart,
    NetgameFlag,
    NetgameEquipment,
    RespawnZone,
    InitialSpawnZone,
    TriggerVolume,
    NamedVolume,
    CutsceneFlag,
    CameraPoint,
    Decal,
    Comment,
}

/// Ares `global_real_argb_red` / `_salmon`.
pub const RED: [u8; 4] = [255, 0, 0, 255];
pub const SALMON: [u8; 4] = [250, 128, 114, 255];

impl Marker {
    pub const ALL: [Marker; 11] = [
        Marker::PlayerStart,
        Marker::NetgameFlag,
        Marker::NetgameEquipment,
        Marker::RespawnZone,
        Marker::InitialSpawnZone,
        Marker::TriggerVolume,
        Marker::NamedVolume,
        Marker::CutsceneFlag,
        Marker::CameraPoint,
        Marker::Decal,
        Marker::Comment,
    ];

    pub fn block(self) -> SubjectBlockId {
        match self {
            Marker::PlayerStart => SubjectBlockId::PlayerStartingLocation,
            Marker::NetgameFlag => SubjectBlockId::NetgameFlag,
            Marker::NetgameEquipment => SubjectBlockId::NetgameEquipment,
            Marker::RespawnZone => SubjectBlockId::StaticRespawnZone,
            Marker::InitialSpawnZone => SubjectBlockId::StaticInitialSpawnZone,
            Marker::TriggerVolume => SubjectBlockId::TriggerVolume,
            Marker::NamedVolume => SubjectBlockId::NamedLocationVolume,
            Marker::CutsceneFlag => SubjectBlockId::CutsceneFlag,
            Marker::CameraPoint => SubjectBlockId::CutsceneCameraPoint,
            Marker::Decal => SubjectBlockId::Decal,
            Marker::Comment => SubjectBlockId::Comment,
        }
    }

    pub fn colour(self) -> [u8; 4] {
        match self {
            Marker::PlayerStart => [64, 220, 96, 255],
            Marker::NetgameFlag => [255, 140, 0, 255],
            Marker::NetgameEquipment => [170, 110, 255, 255],
            Marker::RespawnZone => [80, 200, 255, 255],
            Marker::InitialSpawnZone => [255, 100, 200, 255],
            Marker::TriggerVolume | Marker::Comment => RED,
            Marker::NamedVolume => [255, 170, 60, 255],
            Marker::CutsceneFlag => [255, 225, 60, 255],
            Marker::CameraPoint => [255, 255, 255, 255],
            Marker::Decal => [200, 200, 200, 200],
        }
    }

    /// An unnamed element's label prefix.
    fn prefix(self) -> &'static str {
        match self {
            Marker::PlayerStart => "start",
            Marker::NetgameFlag => "flag",
            Marker::NetgameEquipment => "equipment",
            Marker::RespawnZone => "respawn",
            Marker::InitialSpawnZone => "initial spawn",
            Marker::TriggerVolume => "trigger volume",
            Marker::NamedVolume => "location",
            Marker::CutsceneFlag => "cutscene flag",
            Marker::CameraPoint => "camera point",
            Marker::Decal => "decal",
            Marker::Comment => "comment",
        }
    }
}

fn point(p: blam_tags::math::RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

fn vector(v: blam_tags::math::RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

/// An element's forward, left and up, where its orientation gives them.
pub fn basis(orientation: &SubjectOrientation) -> Option<[[f32; 3]; 3]> {
    match orientation {
        SubjectOrientation::Euler(e) => {
            let forward = facing(e.yaw, e.pitch);
            let left0 = [-e.yaw.sin(), e.yaw.cos(), 0.0];
            let up0 = cross(forward, left0);
            let (s, c) = e.roll.sin_cos();
            let left = add(scale(left0, c), scale(up0, s));
            let up = add(scale(up0, c), scale(left0, -s));
            Some([forward, left, up])
        }
        SubjectOrientation::Quaternion(q) => {
            let (x, y, z, w) = (q.i, q.j, q.k, q.w);
            let n = (x * x + y * y + z * z + w * w).sqrt();
            if n < 1e-6 {
                return None;
            }
            let (x, y, z, w) = (x / n, y / n, z / n, w / n);
            let forward = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)];
            let left = [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)];
            let up = [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)];
            Some([forward, left, up])
        }
        SubjectOrientation::Basis { forward, up } => {
            let forward = unit_by_reciprocal_above(vector(*forward), 1e-6)?;
            let up = up.map(vector).and_then(|up| unit_by_reciprocal_above(up, 1e-6)).unwrap_or([0.0, 0.0, 1.0]);
            let left = unit_by_reciprocal_above(cross(up, forward), 1e-6)?;
            Some([forward, left, cross(forward, left)])
        }
        SubjectOrientation::None | SubjectOrientation::DecalYawPitch { .. } => None,
    }
}

/// Where a trigger volume's box is: its corner `origin`, the axes, and
/// the extents along each (Ares `matrix4x3_from_point_and_vectors`: the
/// stored vectors; left = up × forward).
/// A box as `(corner, axes, extents)`.
type VolumeBox = ([f32; 3], [[f32; 3]; 3], [f32; 3]);

fn volume_box(element: &SubjectElement, extents: [f32; 3]) -> Option<VolumeBox> {
    let axes = basis(&element.orientation).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    Some((point(element.position), axes, extents))
}

/// The element's label: its name, else the family's prefix and its index.
fn label_text(marker: Marker, element: &SubjectElement) -> (String, LabelRole) {
    match element.name.as_deref().filter(|n| !n.is_empty()) {
        Some(name) => (name.to_owned(), LabelRole::Name),
        None => (format!("{} {}", marker.prefix(), element.index.own()), LabelRole::Index),
    }
}

/// The document's element of a scenario-sourced top-level element, at the
/// same index (`None` for merged ones: their own tag holds them).
fn document_element<'a>(document: Option<TagStruct<'a>>, block: &str, element: &SubjectElement) -> Option<TagStruct<'a>> {
    if element.source != PlacementSource::Scenario || element.index.as_slice().len() != 1 {
        return None;
    }
    document?.field_path(block)?.as_block()?.element(element.index.own() as usize)
}

/// A comment's text, from the document (Halo CE `data`, later games a long
/// string).
pub fn comment_text(element: TagStruct<'_>) -> Option<String> {
    let field = element.field("comment")?;
    let text = match field.as_data() {
        Some(bytes) => {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        }
        None => element.read_string("comment")?,
    };
    let text = text.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// Draw `marker`'s elements that `hides` keeps into `out`. `document` is
/// the scenario's root (comment text, netgame flag types); `None` leaves
/// those out.
pub fn draw<M: DebugMarker>(marker: Marker, elements: &[SubjectElement], hides: &dyn Fn(&SubjectRef) -> bool, document: Option<TagStruct<'_>>, out: &mut OverlayOut<M>) {
    let colour = marker.colour();
    let id = marker.block();
    for element in elements {
        let subject = SubjectRef::element(element.source.into(), id, element.index);
        if hides(&subject) {
            continue;
        }
        let p = point(element.position);
        let forward = basis(&element.orientation).map(|b| b[0]);
        let (text, role) = label_text(marker, element);
        let doc = |block: &str| document_element(document, block, element);
        let point_marker = |out: &mut OverlayOut<M>, radius: f32| out.markers.push(M::point(subject, p, radius));
        match marker {
            Marker::PlayerStart => {
                glyph_diamond(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), MARKER_HALF, colour);
                glyph_arrow(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), forward.unwrap_or([1.0, 0.0, 0.0]), MARKER_HALF * 3.0, colour);
                point_marker(out, MARKER_HALF * 1.5);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 3.0]), text, colour, role, Some(subject));
            }
            Marker::NetgameFlag | Marker::CutsceneFlag => {
                let top = flag(&mut out.lines, p, forward.unwrap_or([1.0, 0.0, 0.0]), colour);
                point_marker(out, MARKER_HALF * 1.5);
                let text = match (marker, doc("netgame flags").and_then(|e| e.read_enum_option("type"))) {
                    (Marker::NetgameFlag, Some(kind)) => format!("{text} · {kind}"),
                    _ => text,
                };
                out.label(add(top, [0.0, 0.0, MARKER_HALF]), text, colour, role, Some(subject));
            }
            Marker::NetgameEquipment => {
                let c = add(p, [0.0, 0.0, MARKER_HALF]);
                out.lines.aabb(&Aabb { min: add(c, [-MARKER_HALF; 3]), max: add(c, [MARKER_HALF; 3]) }, colour);
                glyph_arrow(&mut out.lines, c, forward.unwrap_or([1.0, 0.0, 0.0]), MARKER_HALF * 3.0, colour);
                point_marker(out, MARKER_HALF * 1.5);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 3.0]), text, colour, role, Some(subject));
            }
            Marker::RespawnZone | Marker::InitialSpawnZone => {
                let SubjectShape::Cylinder { radius, lower, upper } = element.shape else { continue };
                let lower = -lower.abs();
                glyph_cylinder(&mut out.lines, p, radius, lower, upper, colour);
                glyph_diamond(&mut out.lines, p, MARKER_HALF * 0.5, colour);
                out.markers.push(M::cylinder(subject, p, radius, lower, upper));
                out.label(add(p, [0.0, 0.0, upper]), text, colour, role, Some(subject));
            }
            Marker::TriggerVolume => match &element.shape {
                SubjectShape::OrientedBox { extents } => {
                    let Some((corner, axes, e)) = volume_box(element, [extents.x, extents.y, extents.z]) else { continue };
                    let transform = [
                        axes[0][0], axes[0][1], axes[0][2], axes[1][0], axes[1][1], axes[1][2], axes[2][0], axes[2][1], axes[2][2], corner[0], corner[1], corner[2],
                    ];
                    let local = Aabb { min: std::array::from_fn(|k| e[k].min(0.0)), max: std::array::from_fn(|k| e[k].max(0.0)) };
                    out.lines.oriented_box(&transform, &local, colour);
                    let centre = (0..3).fold(corner, |c, k| add(c, scale(axes[k], e[k] * 0.5)));
                    out.markers.push(M::oriented_box(subject, centre, e.map(|v| v.abs() * 0.5), axes));
                    out.label(centre, text, colour, role, Some(subject));
                }
                SubjectShape::Sector { extents, points, .. } => {
                    let points: Vec<[f32; 3]> = points.iter().map(|q| point(*q)).collect();
                    let height = extents.z.max(0.0);
                    glyph_polygon(&mut out.lines, &points, height, colour);
                    let centre = Aabb::from_points(points.iter().copied());
                    let at = if centre.is_empty() { p } else { centre.center() };
                    out.markers.push(M::polygon(subject, at, points, height));
                    out.label(at, text, colour, role, Some(subject));
                }
                _ => {}
            },
            Marker::NamedVolume => {
                let SubjectShape::Polygon { points, height } = &element.shape else { continue };
                let points: Vec<[f32; 3]> = points.iter().map(|q| point(*q)).collect();
                glyph_polygon(&mut out.lines, &points, height.max(0.0), colour);
                let b = Aabb::from_points(points.iter().copied());
                let at = if b.is_empty() { p } else { b.center() };
                out.markers.push(M::polygon(subject, at, points, height.max(0.0)));
                out.label(at, text, colour, role, Some(subject));
            }
            Marker::CameraPoint => {
                let axes = basis(&element.orientation).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                frustum(&mut out.lines, p, axes, colour);
                point_marker(out, MARKER_HALF * 2.0);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 2.0]), text, colour, role, Some(subject));
            }
            Marker::Decal => {
                match basis(&element.orientation) {
                    Some([forward, left, up]) => {
                        let h = MARKER_HALF * 1.2;
                        let corner = |a: f32, b: f32| add(p, add(scale(left, a * h), scale(up, b * h)));
                        let square = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
                        glyph_polygon(&mut out.lines, &square, 0.0, colour);
                        out.lines.line(p, add(p, scale(forward, h)), colour);
                    }
                    None => out.lines.cross(p, MARKER_HALF, colour),
                }
                point_marker(out, MARKER_HALF);
            }
            Marker::Comment => {
                glyph_diamond(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), MARKER_HALF, colour);
                point_marker(out, MARKER_HALF * 1.5);
                let top = add(p, [0.0, 0.0, MARKER_HALF * 3.0]);
                out.label(top, text, colour, role, Some(subject));
                if let Some(body) = doc("comments").and_then(comment_text) {
                    out.label(top, body, SALMON, LabelRole::Body, Some(subject));
                }
            }
        }
    }
}

/// A flag: a pole up from `p` and a pennant toward `dir`. Its top.
fn flag(lines: &mut OverlayLines, p: [f32; 3], dir: [f32; 3], colour: [u8; 4]) -> [f32; 3] {
    let pole = MARKER_HALF * 5.0;
    let top = add(p, [0.0, 0.0, pole]);
    let along = unit_by_reciprocal_above([dir[0], dir[1], 0.0], 1e-6).unwrap_or([1.0, 0.0, 0.0]);
    let tip = add(add(top, [0.0, 0.0, -pole * 0.2]), scale(along, pole * 0.5));
    let foot = add(top, [0.0, 0.0, -pole * 0.4]);
    lines.line(p, top, colour);
    lines.line(top, tip, colour);
    lines.line(tip, foot, colour);
    glyph_diamond(lines, p, MARKER_HALF * 0.4, colour);
    top
}

/// The camera's nominal field of view (horizontal), its frustum's length
/// and aspect: the camera points' own field of view is not read [U].
const FRUSTUM_FOV: f32 = 70.0 * std::f32::consts::PI / 180.0;
const FRUSTUM_LENGTH: f32 = 0.6;
const FRUSTUM_ASPECT: f32 = 16.0 / 9.0;

/// A frustum from `apex` along the axes' forward, its up edge marked.
fn frustum(lines: &mut OverlayLines, apex: [f32; 3], [forward, left, up]: [[f32; 3]; 3], colour: [u8; 4]) {
    let w = FRUSTUM_LENGTH * (FRUSTUM_FOV * 0.5).tan();
    let h = w / FRUSTUM_ASPECT;
    let centre = add(apex, scale(forward, FRUSTUM_LENGTH));
    let corner = |a: f32, b: f32| add(centre, add(scale(left, a * w), scale(up, b * h)));
    let corners = [corner(1.0, 1.0), corner(-1.0, 1.0), corner(-1.0, -1.0), corner(1.0, -1.0)];
    for k in 0..4 {
        lines.line(apex, corners[k], colour);
        lines.line(corners[k], corners[(k + 1) % 4], colour);
    }
    // The up side: a small triangle over the top edge.
    let peak = add(centre, scale(up, h * 1.6));
    lines.line(corners[0], peak, colour);
    lines.line(peak, corners[1], colour);
}

// ---------------------------------------------------------------------------
// Objects

/// `render_debug_sphere`'s segments per circle (`CIRCLE_DIVISIONS`, Ares
/// `render/render_debug.cpp:112`).
pub const CIRCLE_DIVISIONS: usize = 16;
/// The radius drawn for an object whose bounding radius is 0 (Ares
/// `objects.cpp:10093`).
pub const BARE_SPHERE_RADIUS: f32 = 0.25;
/// The bounding spheres' colour: `global_real_argb_blue`, the colour of an
/// active object that needs no motion and is asleep, as every object of a
/// level with no simulation is (\[U\]: the census does not read Sapien's flags
/// at rest).
pub const SPHERE_COLOUR: [u8; 4] = [0, 0, 255, 255];
/// The names' colour (`global_real_argb_green`).
pub const NAME_COLOUR: [u8; 4] = [0, 255, 0, 255];
/// Collision models: the object preview's collision colour (Sapien draws
/// each collision BSP its own way, `render_debug_collision_bsp`).
pub const COLLISION_COLOUR: [u8; 4] = [0xED, 0x5E, 0xBE, 255];
/// Physics models: the object preview's physics colour (Sapien's is black,
/// `render_debug_physics_model(.., global_real_argb_black)`, which a dark
/// level hides).
pub const PHYSICS_COLOUR: [u8; 4] = [0xFF, 0x56, 0x56, 255];
/// The handle axes' colours: forward, left, up.
pub const HANDLE_COLOURS: [[u8; 4]; 3] = [[255, 64, 64, 255], [64, 255, 64, 255], [64, 128, 255, 255]];

/// Whether `game`'s tool page has Show all marker handles (ODST's template
/// added it: `halo3odst.md` §3.4, control 1052; Reach, Halo 4, H2AMP keep it).
pub fn has_marker_handles(game: GameId) -> bool {
    matches!(game, GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

/// Whether scene instance `instance` is an object's: it carries an object
/// pick (the object, its attachments, children, lights, flares and shadow
/// copies all do) and is not a sky (the sky is its own layer).
pub fn is_object_instance(instance: &Instance) -> bool {
    matches!(instance.pick.decode(), PickKind::Object(_)) && !instance.tags.intersects(DrawableTags::SKY)
}

/// Only draw selected items: what it keeps of a scene's instances.
pub struct ObjectFilter<'a> {
    scene: &'a Scene,
    index: &'a PlacementIndex,
    /// Whether a subject is selected.
    selected: &'a dyn Fn(&SubjectRef) -> bool,
}

impl<'a> ObjectFilter<'a> {
    pub fn new(scene: &'a Scene, index: &'a PlacementIndex, selected: &'a dyn Fn(&SubjectRef) -> bool) -> Self {
        Self { scene, index, selected }
    }

    /// Whether instance `i` goes: an object's instance whose placement is not
    /// selected (an object no placement made, a boid, goes too).
    pub fn hides(&self, i: u32) -> bool {
        let Some(instance) = self.scene.instances.get(i as usize) else { return false };
        if !is_object_instance(instance) {
            return false;
        }
        self.index.subject_of_pick(instance.pick).is_none_or(|subject| !(self.selected)(&subject))
    }

    /// Drop the hidden instances from `visible`.
    pub fn filter_visible(&self, visible: &mut VisibleSet) {
        visible.instances.retain(|&(i, _)| !self.hides(i));
    }

    /// Drop them from every per-view stage's own set too (a shadow map
    /// would still draw a hidden object's shadow).
    pub fn filter_frame(&self, frame: &mut FrameDesc) {
        for stage in &mut frame.stages {
            let Some(view) = &stage.view else { continue };
            let Some(visible) = &view.visible else { continue };
            if !visible.instances.iter().any(|&(i, _)| self.hides(i)) {
                continue;
            }
            let mut own = (**view).clone();
            if let Some(visible) = own.visible.as_mut() {
                self.filter_visible(visible);
            }
            stage.view = Some(Arc::new(own));
        }
    }
}

/// What the object overlays read: the shown level's placements, which of
/// them to draw, its game.
pub struct ObjectScope<'a> {
    pub game: GameId,
    pub placements: &'a [Placement],
    pub index: &'a PlacementIndex,
    /// Whether a subject is selected (Only draw selected items).
    pub selected: &'a dyn Fn(&SubjectRef) -> bool,
    pub only_selected: bool,
    /// The hierarchy hides it (P1-D).
    pub hides: &'a dyn Fn(&SubjectRef) -> bool,
}

impl ObjectScope<'_> {
    /// The created placements to draw, with their placements.
    pub fn shown(&self) -> impl Iterator<Item = (SubjectRef, &Placement)> + '_ {
        self.index.subjects().copied().filter_map(move |subject| {
            if (self.hides)(&subject) || (self.only_selected && !(self.selected)(&subject)) {
                return None;
            }
            let placement = self.index.placement_of(&subject).and_then(|p| self.placements.get(p as usize))?;
            Some((subject, placement))
        })
    }
}

/// Every shown placement's handle.
pub fn marker_handles(lines: &mut OverlayLines, scope: &ObjectScope<'_>) {
    if !has_marker_handles(scope.game) {
        return;
    }
    for (_, placement) in scope.shown() {
        marker_handle(lines, scope.game, placement);
    }
}

/// Every shown placement's bounding sphere.
pub fn bounding_spheres(lines: &mut OverlayLines, scope: &ObjectScope<'_>) {
    for (_, placement) in scope.shown() {
        let (centre, radius) = bounding_sphere(scope.game, placement);
        debug_sphere(lines, centre, radius, SPHERE_COLOUR);
    }
}

/// Every shown placement's debug name, at its origin (Sapien's node 0).
pub fn names<M>(out: &mut OverlayOut<M>, scope: &ObjectScope<'_>, object_names: &[blam_sim::scenario::scenario::ObjectName]) {
    for (subject, placement) in scope.shown() {
        let name = placement.name.and_then(|n| object_names.get(usize::from(n))).map(|n| n.name.as_str());
        let definition = placement.definition.as_ref().map(|d| (blam_sim::tag_files::reference_group_name(d), d.path.as_str()));
        if let Some(text) = object_label_text(name, definition) {
            out.label(placement.position.to_array(), text, NAME_COLOUR, LabelRole::Name, Some(subject));
        }
    }
}

/// A sphere as `render_debug_sphere` draws it: circles of
/// [`CIRCLE_DIVISIONS`] segments in the XY, XZ and YZ planes.
pub fn debug_sphere(lines: &mut OverlayLines, centre: [f32; 3], radius: f32, colour: [u8; 4]) {
    let point = |k: usize| {
        let a = k as f32 * std::f32::consts::TAU / CIRCLE_DIVISIONS as f32;
        [radius * a.cos(), radius * a.sin()]
    };
    let [x, y, z] = centre;
    for k in 0..CIRCLE_DIVISIONS {
        let (p0, p1) = (point(k), point(k + 1));
        lines.line([x + p0[0], y + p0[1], z], [x + p1[0], y + p1[1], z], colour);
        lines.line([x + p0[1], y, z + p0[0]], [x + p1[1], y, z + p1[0]], colour);
        lines.line([x, y + p0[0], z + p0[1]], [x, y + p1[0], z + p1[1]], colour);
    }
}

/// A placement's bounding sphere: the definition's offset placed by the
/// placement's matrix, its radius × scale ([`BARE_SPHERE_RADIUS`] where
/// the definition gives none).
pub fn bounding_sphere(game: GameId, placement: &Placement) -> ([f32; 3], f32) {
    let transform = placement_transform_of(game, placement);
    match placement.bounds {
        Some((offset, radius)) if radius > 0.0 => (transform_point(&transform, offset.to_array()), radius * placement.scale_or_one()),
        Some((offset, _)) => (transform_point(&transform, offset.to_array()), BARE_SPHERE_RADIUS),
        None => (placement.position.to_array(), BARE_SPHERE_RADIUS),
    }
}

/// A placement's handle: its three axes from its origin, as long as its
/// bounding radius (within 0.25 and 2 wu).
pub fn marker_handle(lines: &mut OverlayLines, game: GameId, placement: &Placement) {
    let transform = placement_transform_of(game, placement);
    let origin = placement.position.to_array();
    let length = bounding_sphere(game, placement).1.clamp(0.25, 2.0);
    for (axis, colour) in HANDLE_COLOURS.iter().enumerate() {
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let d = transform_vector(&transform, unit);
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
        lines.line(origin, std::array::from_fn(|k| origin[k] + d[k] / norm * length), *colour);
    }
}

/// An object's debug name as `object_render_debug_internal` writes it: its
/// name (`"%s|n"`) when it has one, then its definition's stripped path and
/// group (`"%s.%s|n"`).
pub fn object_label_text(name: Option<&str>, definition: Option<(&str, &str)>) -> Option<String> {
    let mut lines = Vec::new();
    if let Some(name) = name.filter(|n| !n.is_empty()) {
        lines.push(name.to_owned());
    }
    if let Some((group, path)) = definition {
        let stripped = path.rsplit(['\\', '/']).next().unwrap_or(path);
        lines.push(format!("{stripped}.{group}"));
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// One definition's collision and physics edges, in object space.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelLines {
    pub collision: Vec<[[f32; 3]; 2]>,
    pub physics: Vec<[[f32; 3]; 2]>,
}

/// Which model of a definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelPart {
    Collision,
    Physics,
}

impl ModelPart {
    pub fn colour(self) -> [u8; 4] {
        match self {
            ModelPart::Collision => COLLISION_COLOUR,
            ModelPart::Physics => PHYSICS_COLOUR,
        }
    }

    fn edges(self, model: &ModelLines) -> &[[[f32; 3]; 2]] {
        match self {
            ModelPart::Collision => &model.collision,
            ModelPart::Physics => &model.physics,
        }
    }
}

/// The debug models of a level's definitions, by `(group, lower-case path)`.
#[derive(Clone, Debug, Default)]
pub struct DebugModels {
    by_definition: HashMap<(String, String), ModelLines>,
    /// What could not be read, for the log.
    pub notes: Vec<String>,
}

impl DebugModels {
    /// No models, only `note` (a read that failed as a whole).
    pub fn with_note(note: String) -> Self {
        Self { notes: vec![note], ..Self::default() }
    }

    pub fn of(&self, group: &str, path: &str) -> Option<&ModelLines> {
        self.by_definition.get(&(group.to_owned(), path.to_ascii_lowercase()))
    }

    pub fn insert(&mut self, group: &str, path: &str, lines: ModelLines) {
        self.by_definition.insert((group.to_owned(), path.to_ascii_lowercase()), lines);
    }

    pub fn len(&self) -> usize {
        self.by_definition.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

}

/// Every shown placement's `part` edges, placed.
pub fn model_lines(lines: &mut OverlayLines, scope: &ObjectScope<'_>, models: &DebugModels, part: ModelPart) {
    for (_, placement) in scope.shown() {
        let Some(model) = placement.definition.as_ref().and_then(|d| models.of(blam_sim::tag_files::reference_group_name(d), &d.path)) else { continue };
        let edges = part.edges(model);
        if edges.is_empty() {
            continue;
        }
        let transform = placement_transform_of(scope.game, placement);
        for [a, b] in edges {
            lines.line(transform_point(&transform, *a), transform_point(&transform, *b), part.colour());
        }
    }
}

/// The placements' definitions, each once (paths compared without case).
pub fn distinct_definitions(placements: &[Placement]) -> Vec<(String, String)> {
    let mut seen = HashSet::new();
    placements
        .iter()
        .filter_map(|p| p.definition.as_ref())
        .filter(|d| seen.insert((d.group, d.path.to_ascii_lowercase())))
        .map(|d| (blam_sim::tag_files::reference_group_name(d).to_owned(), d.path.clone()))
        .collect()
}

/// A derived preview's edges: each triangle batch's edges once (one
/// permutation per region: `default` where it has one, else the first), each
/// line batch's pairs; faces another batch outlines are skipped.
pub fn preview_edges(preview: &blam_sim::models::models::LoadedRenderModel) -> Vec<[[f32; 3]; 2]> {
    use blam_sim::models::models::BatchOutline;
    let mut chosen: HashMap<&str, &str> = HashMap::new();
    for batch in &preview.batches {
        let entry = chosen.entry(batch.region_name.as_str()).or_insert(batch.permutation_name.as_str());
        if batch.permutation_name == "default" {
            *entry = "default";
        }
    }
    let position = |i: u32| preview.vertices.get(i as usize).map(|v| v.position);
    let key = |p: [f32; 3]| p.map(|v| (v * 1.0e4).round() as i64);
    let mut seen: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
    let mut edges = Vec::new();
    let mut push = |a: [f32; 3], b: [f32; 3], edges: &mut Vec<[[f32; 3]; 2]>| {
        let (ka, kb) = (key(a), key(b));
        if ka == kb {
            return;
        }
        if seen.insert(if ka <= kb { (ka, kb) } else { (kb, ka) }) {
            edges.push([a, b]);
        }
    };
    for batch in &preview.batches {
        if chosen.get(batch.region_name.as_str()) != Some(&batch.permutation_name.as_str()) {
            continue;
        }
        let start = batch.index_start as usize;
        let end = (start + batch.index_count as usize).min(preview.indices.len());
        let Some(indices) = preview.indices.get(start..end) else { continue };
        match batch.outline {
            BatchOutline::Hidden => {}
            BatchOutline::Lines => {
                for pair in indices.as_chunks::<2>().0 {
                    if let (Some(a), Some(b)) = (position(pair[0]), position(pair[1])) {
                        push(a, b, &mut edges);
                    }
                }
            }
            BatchOutline::Triangles => {
                for tri in indices.as_chunks::<3>().0 {
                    let [Some(a), Some(b), Some(c)] = [position(tri[0]), position(tri[1]), position(tri[2])] else { continue };
                    push(a, b, &mut edges);
                    push(b, c, &mut edges);
                    push(c, a, &mut edges);
                }
            }
        }
    }
    edges
}

#[cfg(test)]
mod marker_tests {
    use super::*;
    use crate::render::render_debug_commands::TestMarker;
    use blam_sim::scenario::scenario_subjects::ElementIndex;
    use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};

    fn element(i: u32, at: [f32; 3], orientation: SubjectOrientation, shape: SubjectShape, name: Option<&str>) -> SubjectElement {
        SubjectElement {
            source: PlacementSource::Scenario,
            index: ElementIndex::new(&[i]),
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            orientation,
            shape,
            name: name.map(str::to_owned),
            palette_index: None,
            definition: None,
            defaulted: Vec::new(),
        }
    }

    fn near(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
    }

    /// Every family draws at its element and labels it; no elements draw
    /// nothing (the control).
    #[test]
    fn each_family_draws_at_its_elements_and_none_without_them() {
        for marker in Marker::ALL {
            let shape = match marker {
                Marker::RespawnZone | Marker::InitialSpawnZone => SubjectShape::Cylinder { radius: 2.0, lower: 1.0, upper: 3.0 },
                Marker::TriggerVolume => SubjectShape::OrientedBox { extents: RealPoint3d { x: 2.0, y: 4.0, z: 6.0 } },
                Marker::NamedVolume => SubjectShape::Polygon {
                    points: vec![RealPoint3d { x: 10.0, y: 20.0, z: 30.0 }, RealPoint3d { x: 12.0, y: 20.0, z: 30.0 }, RealPoint3d { x: 12.0, y: 22.0, z: 30.0 }],
                    height: 1.0,
                },
                _ => SubjectShape::Point,
            };
            let e = element(3, [10.0, 20.0, 30.0], SubjectOrientation::Euler(RealEulerAngles3d::default()), shape, None);
            let mut out = OverlayOut::<TestMarker>::default();
            draw(marker, std::slice::from_ref(&e), &|_| false, None, &mut out);
            assert!(!out.lines.is_empty(), "{marker:?} draws lines");
            assert_eq!(out.markers.len(), 1, "{marker:?} one pickable shape");
            assert!(out.lines.vertices.iter().any(|v| (v.position[0] - 10.0).abs() < 8.0 && (v.position[2] - 30.0).abs() < 8.0), "{marker:?} near its element");
            if marker != Marker::Decal {
                assert_eq!(out.labels.len(), 1, "{marker:?} one label");
                assert!(out.labels[0].text.ends_with(" 3"), "{marker:?}: unnamed label carries the index: {}", out.labels[0].text);
            }
            let mut none = OverlayOut::<TestMarker>::default();
            draw(marker, &[], &|_| false, None, &mut none);
            assert!(none.is_empty(), "control: {marker:?} without elements draws nothing");
            let mut hidden = OverlayOut::<TestMarker>::default();
            draw(marker, std::slice::from_ref(&e), &|_| true, None, &mut hidden);
            assert!(hidden.is_empty(), "control: {marker:?} hidden by the hierarchy draws nothing");
        }
    }

    /// A trigger volume spans 0..extents from its corner along forward,
    /// left (up × forward) and up: rotated 90° about z, extents (2, 4, 6)
    /// from (1, 1, 1) reach (1 − 4, 1 + 2, 7) (Ares
    /// `scenario_trigger_volume_test_point`).
    #[test]
    fn a_trigger_volume_spans_its_extents_from_its_corner() {
        let e = element(
            0,
            [1.0, 1.0, 1.0],
            SubjectOrientation::Basis { forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 }, up: Some(RealVector3d { i: 0.0, j: 0.0, k: 1.0 }) },
            SubjectShape::OrientedBox { extents: RealPoint3d { x: 2.0, y: 4.0, z: 6.0 } },
            Some("tv_door"),
        );
        let mut out = OverlayOut::<TestMarker>::default();
        draw(Marker::TriggerVolume, &[e], &|_| false, None, &mut out);
        assert_eq!(out.lines.len(), 12);
        let points: Vec<[f32; 3]> = out.lines.vertices.iter().map(|v| v.position).collect();
        assert!(points.iter().any(|&q| near(q, [1.0, 1.0, 1.0])), "the corner");
        assert!(points.iter().any(|&q| near(q, [-3.0, 3.0, 7.0])), "the far corner: {points:?}");
        assert!(!points.iter().any(|&q| near(q, [5.0, -1.0, 7.0])), "control: not the other way round");
        assert_eq!(out.labels[0].text, "tv_door");
        assert!(out.labels[0].role == LabelRole::Name);
        let TestMarker::Box { half, .. } = out.markers[0] else { panic!("a box") };
        assert!(near(half, [1.0, 2.0, 3.0]));
        assert!(near(out.markers[0].origin(), [-1.0, 2.0, 4.0]), "the centre: {:?}", out.markers[0].origin());
    }

    /// A spawn zone's cylinder runs from z − |lower| to z + upper (Ares
    /// `game_engine_point_within_disc`), whichever sign `lower` is stored with.
    #[test]
    fn a_spawn_zone_spans_lower_below_and_upper_above() {
        for lower in [2.0, -2.0] {
            let e = element(0, [0.0, 0.0, 10.0], SubjectOrientation::None, SubjectShape::Cylinder { radius: 1.0, lower, upper: 3.0 }, None);
            let mut out = OverlayOut::<TestMarker>::default();
            draw(Marker::RespawnZone, &[e], &|_| false, None, &mut out);
            let zs: Vec<f32> = out.lines.vertices.iter().map(|v| v.position[2]).collect();
            let (lo, hi) = zs.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &z| (lo.min(z), hi.max(z)));
            assert!((lo - 8.0).abs() < 1e-4 && (hi - 13.0).abs() < 1e-4, "lower {lower}: {lo}..{hi}");
        }
    }

    #[test]
    fn a_quaternion_basis_is_a_rotation() {
        // 90° about z: forward becomes +y, left becomes −x.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let b = basis(&SubjectOrientation::Quaternion(blam_tags::math::RealQuaternion { i: 0.0, j: 0.0, k: s, w: s })).expect("a basis");
        assert!(near(b[0], [0.0, 1.0, 0.0]) && near(b[1], [-1.0, 0.0, 0.0]) && near(b[2], [0.0, 0.0, 1.0]), "{b:?}");
        assert!(basis(&SubjectOrientation::DecalYawPitch { yaw: 3, pitch: 4 }).is_none(), "control: raw decal angles give none");
    }
}

#[cfg(test)]
mod object_tests {
    use super::*;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::{InstanceLighting, PickId};
    use crate::render::render_mesh::MeshId;
    use crate::render::render_debug_commands::TestMarker;
    use crate::render::render_stages::{StageDesc, StageView};
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::objects::object_placement::CreatedObject;
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_tags::math::RealPoint3d;

    fn placement(kind: ObjectType, block_index: u32, at: [f32; 3]) -> Placement {
        Placement {
            kind,
            definition: None,
            name: None,
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            rotation: Default::default(),
            scale: 1.0,
            flags: Default::default(),
            stored_can_attach: Default::default(),
            manual_bsps: Default::default(),
            origin_bsp: None,
            unique_id: 0,
            source: PlacementSource::Scenario,
            editor_folder: None,
            parent: None,
            variant: None,
            change_colors: None,
            device: None,
            multiplayer: None,
            id_source: None,
            bsp_policy: Default::default(),
            block_index,
            bounds: None,
        }
    }

    fn instance(tags: DrawableTags, pick: PickId) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick,
        }
    }

    /// Three scenery placements, their objects 0..3; the scene: a structure
    /// instance (0), object 0's mesh (1) and shadow copy (2), object 1 (3),
    /// object 2 (4), a boid no placement made (5), a sky with an object pick
    /// (6).
    fn fixture() -> (Vec<Placement>, Scene, PlacementIndex) {
        let placements: Vec<Placement> = (0..3).map(|i| placement(ObjectType::Scenery, i, [i as f32 * 10.0, 0.0, 0.0])).collect();
        let created: Vec<CreatedObject> = (0..3).map(|i| CreatedObject { placement: i, bsps: Default::default(), device_position: None }).collect();
        let scene = Scene {
            instances: vec![
                instance(DrawableTags::STRUCTURE, PickId::instance(0)),
                instance(DrawableTags::OBJECT, PickId::object(0)),
                instance(DrawableTags::SHADOW_CASTER, PickId::object(0)),
                instance(DrawableTags::OBJECT, PickId::object(1)),
                instance(DrawableTags::OBJECT, PickId::object(2)),
                instance(DrawableTags::OBJECT, PickId::object(3)),
                instance(DrawableTags::SKY, PickId::object(4)),
            ],
            ..Scene::default()
        };
        let by_placement = vec![Some(0), Some(1), Some(2), None, None];
        let index = PlacementIndex::from_parts(&created, &placements, &by_placement, &scene);
        (placements, scene, index)
    }

    fn all_visible(scene: &Scene) -> VisibleSet {
        VisibleSet { instances: (0..scene.instances.len() as u32).map(|i| (i, 1.0)).collect(), objects: Vec::new() }
    }

    fn object_instances(scene: &Scene, visible: &VisibleSet) -> Vec<u32> {
        visible.instances.iter().map(|&(i, _)| i).filter(|&i| is_object_instance(&scene.instances[i as usize])).collect()
    }

    fn no_hiding(_: &SubjectRef) -> bool {
        false
    }

    /// Only draw selected items leaves exactly the selection's object
    /// instances (its shadow copy too) and every non-object instance; an
    /// empty selection draws no objects (the control), and nothing selected
    /// changes structure or the sky.
    #[test]
    fn only_selected_leaves_exactly_the_selections_instances() {
        let (placements, scene, index) = fixture();
        let first = SubjectRef::of_placement(&placements[0]);
        let selected = |s: &SubjectRef| *s == first;
        let mut visible = all_visible(&scene);
        ObjectFilter::new(&scene, &index, &selected).filter_visible(&mut visible);
        let mut expected: Vec<u32> = index.instances_of(&first).to_vec();
        expected.sort();
        assert_eq!(object_instances(&scene, &visible), expected);
        assert_eq!(expected, vec![1, 2]);
        let kept: Vec<u32> = visible.instances.iter().map(|&(i, _)| i).collect();
        assert_eq!(kept, vec![0, 1, 2, 6], "structure and the sky stay");

        // Control: nothing selected, no object drawn; structure and sky stay.
        let mut visible = all_visible(&scene);
        ObjectFilter::new(&scene, &index, &|_: &SubjectRef| false).filter_visible(&mut visible);
        assert!(object_instances(&scene, &visible).is_empty());
        assert_eq!(visible.instances.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![0, 6]);

        // Two selected: both their instances, not the third's.
        let two = [SubjectRef::of_placement(&placements[1]), SubjectRef::of_placement(&placements[2])];
        let selected = |s: &SubjectRef| two.contains(s);
        let mut visible = all_visible(&scene);
        ObjectFilter::new(&scene, &index, &selected).filter_visible(&mut visible);
        assert_eq!(object_instances(&scene, &visible), vec![3, 4]);
    }

    /// A per-view stage's own set loses the hidden objects too; a stage
    /// without its own set is untouched.
    #[test]
    fn only_selected_filters_the_stage_views() {
        let (placements, scene, index) = fixture();
        let chosen = SubjectRef::of_placement(&placements[1]);
        let selected = |s: &SubjectRef| *s == chosen;
        let own = StageView { view: Default::default(), visible: Some(all_visible(&scene)), viewport: None };
        let mut frame = FrameDesc { stages: vec![StageDesc { name: "shadow", view: Some(Arc::new(own)), ..StageDesc::default() }, StageDesc::default()], ..FrameDesc::default() };
        ObjectFilter::new(&scene, &index, &selected).filter_frame(&mut frame);
        let kept: Vec<u32> = frame.stages[0].view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.iter().map(|&(i, _)| i).collect()).unwrap_or_default();
        assert_eq!(kept, vec![0, 3, 6]);
        assert!(frame.stages[1].view.is_none());
    }

    /// The bounding sphere sits at the definition's offset placed by the
    /// placement and grows with its scale; a radius of 0 draws Sapien's
    /// 0.25 (the control), and the drawn circles lie at that radius.
    #[test]
    fn bounding_spheres_take_the_definition_offset_and_scale() {
        let mut p = placement(ObjectType::Scenery, 0, [10.0, 0.0, 5.0]);
        p.scale = 2.0;
        p.bounds = Some((RealPoint3d { x: 1.0, y: 0.0, z: 0.0 }, 3.0));
        let (centre, radius) = bounding_sphere(GameId::Halo3, &p);
        assert!((centre[0] - 12.0).abs() < 1e-4 && centre[1].abs() < 1e-4 && (centre[2] - 5.0).abs() < 1e-4, "{centre:?}");
        assert_eq!(radius, 6.0);
        p.bounds = Some((RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, 0.0));
        assert_eq!(bounding_sphere(GameId::Halo3, &p).1, BARE_SPHERE_RADIUS);
        let mut lines = OverlayLines::default();
        debug_sphere(&mut lines, [1.0, 2.0, 3.0], 4.0, SPHERE_COLOUR);
        assert_eq!(lines.len(), 3 * CIRCLE_DIVISIONS);
        for v in &lines.vertices {
            let d: f32 = (0..3).map(|k| (v.position[k] - [1.0, 2.0, 3.0][k]).powi(2)).sum::<f32>().sqrt();
            assert!((d - 4.0).abs() < 1e-4);
        }
    }

    /// The overlays skip what the hierarchy hides and follow Only draw
    /// selected items; marker handles draw on ODST and not on Halo 3 (the
    /// control: Halo 3's page lacks it).
    #[test]
    fn overlays_follow_the_hierarchy_and_the_selection() {
        let (placements, _, index) = fixture();
        let chosen = SubjectRef::of_placement(&placements[2]);
        let selected = |s: &SubjectRef| *s == chosen;
        let hide_scenery = |s: &SubjectRef| matches!(s, SubjectRef::Placement { kind: ObjectType::Scenery, .. });
        let scope = |game, only_selected, hides: &'static dyn Fn(&SubjectRef) -> bool| ObjectScope { game, placements: &placements, index: &index, selected: &selected, only_selected, hides };
        let spheres = |scope: &ObjectScope<'_>| {
            let mut lines = OverlayLines::default();
            bounding_spheres(&mut lines, scope);
            lines.len()
        };
        assert_eq!(spheres(&scope(GameId::Halo3, false, &no_hiding)), 3 * 3 * CIRCLE_DIVISIONS);
        let hidden = ObjectScope { hides: &hide_scenery, ..scope(GameId::Halo3, false, &no_hiding) };
        assert_eq!(spheres(&hidden), 0, "the hierarchy hides scenery");
        assert_eq!(spheres(&scope(GameId::Halo3, true, &no_hiding)), 3 * CIRCLE_DIVISIONS);
        let handles = |scope: &ObjectScope<'_>| {
            let mut lines = OverlayLines::default();
            marker_handles(&mut lines, scope);
            lines.len()
        };
        assert_eq!(handles(&scope(GameId::Halo3Odst, false, &no_hiding)), 9);
        assert_eq!(handles(&scope(GameId::Halo3, false, &no_hiding)), 0);
    }

    /// Collision edges are placed by the placement; physics are their own.
    #[test]
    fn debug_models_are_placed_at_their_placements() {
        let (mut placements, _, _) = fixture();
        placements[0].definition = Some(blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "a\\Rock".into() });
        let created = vec![CreatedObject { placement: 0, bsps: Default::default(), device_position: None }];
        let index = PlacementIndex::from_parts(&created, &placements, &[Some(0)], &Scene::default());
        let mut models = DebugModels::default();
        models.insert("scenery", "a\\rock", ModelLines { collision: vec![[[0.0; 3], [1.0, 0.0, 0.0]]], physics: vec![[[0.0; 3], [0.0, 0.0, 1.0]], [[0.0; 3], [0.0, 1.0, 0.0]]] });
        let scope = ObjectScope { game: GameId::Halo3, placements: &placements, index: &index, selected: &|_: &SubjectRef| false, only_selected: false, hides: &no_hiding };
        let mut lines = OverlayLines::default();
        model_lines(&mut lines, &scope, &models, ModelPart::Collision);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(lines.vertices[0].colour, COLLISION_COLOUR);
        let mut physics = OverlayLines::default();
        model_lines(&mut physics, &scope, &models, ModelPart::Physics);
        assert_eq!(physics.len(), 2);
        assert_eq!(physics.vertices[0].colour, PHYSICS_COLOUR);
    }

    /// Sapien's name text: the name, then the stripped definition and group;
    /// an unnamed object shows only its definition. The labels are the
    /// shown placements', at their origins.
    #[test]
    fn names_read_as_sapien_writes_them() {
        assert_eq!(object_label_text(Some("hog_1"), Some(("vehicle", "objects\\vehicles\\warthog\\warthog"))).as_deref(), Some("hog_1\nwarthog.vehicle"));
        assert_eq!(object_label_text(None, Some(("scenery", "a\\b\\rock"))).as_deref(), Some("rock.scenery"));
        assert_eq!(object_label_text(Some(""), None), None);
        let (mut placements, _, index) = fixture();
        placements[1].definition = Some(blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: "a\\rock".into() });
        placements[1].name = Some(0);
        let object_names = vec![blam_sim::scenario::scenario::ObjectName { name: "rock_a".into(), placement: Some(1) }];
        let scope = ObjectScope { game: GameId::Halo3, placements: &placements, index: &index, selected: &|_: &SubjectRef| false, only_selected: false, hides: &no_hiding };
        let mut out = OverlayOut::<TestMarker>::default();
        names(&mut out, &scope, &object_names);
        assert_eq!(out.labels.len(), 1, "the two without a name or definition have no text");
        assert_eq!((out.labels[0].text.as_str(), out.labels[0].at), ("rock_a\nrock.scenery", [10.0, 0.0, 0.0]));
    }

    /// A triangle batch gives its three edges once each though two
    /// triangles share one; a second permutation of the region is left out.
    #[test]
    fn preview_edges_are_unique_and_one_permutation() {
        use blam_sim::models::models::LoadedRenderModel;
        use blam_sim::models::models::{RenderModelBatch, RenderModelVertex};
        let mut preview = LoadedRenderModel::default();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]] {
            preview.vertices.push(RenderModelVertex { position: p, ..Default::default() });
        }
        preview.indices = vec![0, 1, 2, 1, 3, 2, 0, 1, 3];
        preview.batches.push(RenderModelBatch { region_name: "r".into(), permutation_name: "default".into(), index_start: 0, index_count: 6, ..Default::default() });
        preview.batches.push(RenderModelBatch { region_name: "r".into(), permutation_name: "broken".into(), index_start: 6, index_count: 3, ..Default::default() });
        assert_eq!(preview_edges(&preview).len(), 5);
    }

    /// Marker handles only in the games whose page has them.
    #[test]
    fn marker_handles_follow_the_games_page() {
        assert!(has_marker_handles(GameId::Halo3Odst) && !has_marker_handles(GameId::Halo3));
    }
}
