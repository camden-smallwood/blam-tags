//! Ares `render/old_render_debug`: the client debug pass's lines for
//! game-data markers and volumes (`render_debug_trigger_volumes`,
//! `render_debug_scenario_comments`) and for objects (`render_debug_objects`,
//! `object_render_debug_internal`): bounding spheres, names, marker handles,
//! collision and physics models; and Halo CE's marker models
//! ([`marker_model`]).
//!
//! - Volumes follow the game: a trigger volume spans `0..extents` from its
//!   corner along forward, left (up × forward) and up, in red (Ares
//!   `trigger_volume_get_matrix`, `render_debug_trigger_volumes`); a spawn
//!   zone is the disc test's cylinder, `z − |lower| .. z + upper` (Ares
//!   `game_engine_point_within_disc`, `game_engine_spawn_influencer.cpp`'s
//!   `fabs(lower_height)`); comments draw their name in red and their text
//!   in salmon (Ares `render_debug_scenario_comments`).
//! - Point markers are schematic glyphs at [`MARKER_HALF`]. Where a Halo CE
//!   kit has Sapien's models of them, the host draws those instead.
//! - A camera point is its three axes, 0.5 long, and its name (Halo 2
//!   `0x477094`, Halo 3 `0x1400C6B00`): Sapien shows no view cone.
//! - Halo CE's and Halo 2's decals store a yaw (x π / 127) and a pitch (x π /
//!   254), the direction they are cast in (Halo CE `0x420971`); they show as a
//!   cross.
//! - A trigger volume attached to an object's node uses its supplied corner.
//!   A sector volume draws its points' outline raised by `extents.k`.
//! - Objects: the name `"%s|n"` then the definition `"%s.%s|n"` (stripped
//!   path, group) at the object's origin, green; the bounding sphere
//!   (`render_debug_sphere`, `render/render_debug.cpp:1001`:
//!   [`OverlayLines::sphere`]) at the definition's offset, radius × scale, 0.25
//!   where the radius is 0. Collision and physics are the object's own geometry placed
//!   at each placement; reading them is the host's.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use blam_sim::bitmaps::bitmap_images::TexelReader;
use blam_sim::objects::object_definitions::ObjectModel;
use blam_sim::scenario::scenario::{Placement, PlacementSource, Placements};
use blam_sim::scenario::scenario_subjects::{EulerRule, SubjectBlockId, SubjectElement, SubjectOrientation, SubjectRef, SubjectShape};
use blam_sim::tag_files::Tags;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::{euler_basis, frame, transform_point, transform_vector};
use blam_tags::math::real_math::{Aabb, cross, plus as add, scaled as scale, unit_by_reciprocal_above};
use blam_tags::render_geometry::{GeometryMeshes, GeometryParams, RenderGeometry};
use blam_tags::render_method::BitmapAddressMode;
use blam_tags::{TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_debug::{OverlayLines, OverlayVertex};
use crate::render::render_debug_commands::{
    DebugMarker, LabelRole, MARKER_HALF, OverlayOut, glyph_arrow, glyph_cylinder, glyph_diamond, glyph_polygon,
};
use crate::render::render_picking_placements::PlacementIndex;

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

    pub fn color(self) -> [u8; 4] {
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
        SubjectOrientation::Euler(e) => Some(EulerRule::Facing.axes(*e)),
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
    let color = marker.color();
    let id = marker.block();
    for element in elements {
        let subject = SubjectRef::element(element.source, id, element.index);
        if hides(&subject) {
            continue;
        }
        let p = point(element.position);
        let forward = match (marker, &element.orientation) {
            // Halo 2 Sapien 0x4765D1 uses the placement matrix for equipment.
            (Marker::NetgameEquipment, SubjectOrientation::Euler(e)) => Some(EulerRule::Placement.axes(*e)[0]),
            _ => basis(&element.orientation).map(|b| b[0]),
        };
        let (text, role) = label_text(marker, element);
        let doc = |block: &str| document_element(document, block, element);
        let point_marker = |out: &mut OverlayOut<M>, radius: f32| out.markers.push(M::point(subject, p, radius));
        match marker {
            Marker::PlayerStart => {
                glyph_diamond(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), MARKER_HALF, color);
                glyph_arrow(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), forward.unwrap_or([1.0, 0.0, 0.0]), MARKER_HALF * 3.0, color);
                point_marker(out, MARKER_HALF * 1.5);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 3.0]), text, color, role, Some(subject));
            }
            Marker::NetgameFlag | Marker::CutsceneFlag => {
                let top = flag(&mut out.lines, p, forward.unwrap_or([1.0, 0.0, 0.0]), color);
                point_marker(out, MARKER_HALF * 1.5);
                let text = match (marker, doc("netgame flags").and_then(|e| e.read_enum_option("type"))) {
                    (Marker::NetgameFlag, Some(kind)) => format!("{text} · {kind}"),
                    _ => text,
                };
                out.label(add(top, [0.0, 0.0, MARKER_HALF]), text, color, role, Some(subject));
            }
            Marker::NetgameEquipment => {
                let c = add(p, [0.0, 0.0, MARKER_HALF]);
                out.lines.aabb(&Aabb { min: add(c, [-MARKER_HALF; 3]), max: add(c, [MARKER_HALF; 3]) }, color);
                glyph_arrow(&mut out.lines, c, forward.unwrap_or([1.0, 0.0, 0.0]), MARKER_HALF * 3.0, color);
                point_marker(out, MARKER_HALF * 1.5);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 3.0]), text, color, role, Some(subject));
            }
            Marker::RespawnZone | Marker::InitialSpawnZone => {
                let SubjectShape::Cylinder { radius, lower, upper } = element.shape else { continue };
                let lower = -lower.abs();
                glyph_cylinder(&mut out.lines, p, radius, lower, upper, color);
                glyph_diamond(&mut out.lines, p, MARKER_HALF * 0.5, color);
                out.markers.push(M::cylinder(subject, p, radius, lower, upper));
                out.label(add(p, [0.0, 0.0, upper]), text, color, role, Some(subject));
            }
            Marker::TriggerVolume => match &element.shape {
                SubjectShape::OrientedBox { extents } => {
                    let Some((corner, axes, e)) = volume_box(element, [extents.x, extents.y, extents.z]) else { continue };
                    let transform = [
                        axes[0][0], axes[0][1], axes[0][2], axes[1][0], axes[1][1], axes[1][2], axes[2][0], axes[2][1], axes[2][2], corner[0], corner[1], corner[2],
                    ];
                    let local = Aabb { min: std::array::from_fn(|k| e[k].min(0.0)), max: std::array::from_fn(|k| e[k].max(0.0)) };
                    out.lines.oriented_box(&transform, &local, color);
                    let center = (0..3).fold(corner, |c, k| add(c, scale(axes[k], e[k] * 0.5)));
                    out.markers.push(M::oriented_box(subject, center, e.map(|v| v.abs() * 0.5), axes));
                    out.label(center, text, color, role, Some(subject));
                }
                SubjectShape::Sector { extents, points, .. } => {
                    let points: Vec<[f32; 3]> = points.iter().map(|q| point(*q)).collect();
                    let height = extents.z.max(0.0);
                    glyph_polygon(&mut out.lines, &points, height, color);
                    let center = Aabb::from_points(points.iter().copied());
                    let at = if center.is_empty() { p } else { center.center() };
                    out.markers.push(M::polygon(subject, at, points, height));
                    out.label(at, text, color, role, Some(subject));
                }
                _ => {}
            },
            Marker::NamedVolume => {
                let SubjectShape::Polygon { points, height } = &element.shape else { continue };
                let points: Vec<[f32; 3]> = points.iter().map(|q| point(*q)).collect();
                glyph_polygon(&mut out.lines, &points, height.max(0.0), color);
                let b = Aabb::from_points(points.iter().copied());
                let at = if b.is_empty() { p } else { b.center() };
                out.markers.push(M::polygon(subject, at, points, height.max(0.0)));
                out.label(at, text, color, role, Some(subject));
            }
            Marker::CameraPoint => {
                let axes = basis(&element.orientation).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                for axis in axes {
                    out.lines.line(p, add(p, scale(axis, CAMERA_POINT_AXIS)), color);
                }
                point_marker(out, MARKER_HALF * 2.0);
                out.label(add(p, [0.0, 0.0, MARKER_HALF * 2.0]), text, color, role, Some(subject));
            }
            Marker::Decal => {
                match basis(&element.orientation) {
                    Some([forward, left, up]) => {
                        let h = MARKER_HALF * 1.2;
                        let corner = |a: f32, b: f32| add(p, add(scale(left, a * h), scale(up, b * h)));
                        let square = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
                        glyph_polygon(&mut out.lines, &square, 0.0, color);
                        out.lines.line(p, add(p, scale(forward, h)), color);
                    }
                    None => out.lines.cross(p, MARKER_HALF, color),
                }
                point_marker(out, MARKER_HALF);
            }
            Marker::Comment => {
                glyph_diamond(&mut out.lines, add(p, [0.0, 0.0, MARKER_HALF]), MARKER_HALF, color);
                point_marker(out, MARKER_HALF * 1.5);
                let top = add(p, [0.0, 0.0, MARKER_HALF * 3.0]);
                out.label(top, text, color, role, Some(subject));
                if let Some(body) = doc("comments").and_then(comment_text) {
                    out.label(top, body, SALMON, LabelRole::Body, Some(subject));
                }
            }
        }
    }
}

/// A flag: a pole up from `p` and a pennant toward `dir`. Its top.
fn flag(lines: &mut OverlayLines, p: [f32; 3], dir: [f32; 3], color: [u8; 4]) -> [f32; 3] {
    let pole = MARKER_HALF * 5.0;
    let top = add(p, [0.0, 0.0, pole]);
    let along = unit_by_reciprocal_above([dir[0], dir[1], 0.0], 1e-6).unwrap_or([1.0, 0.0, 0.0]);
    let tip = add(add(top, [0.0, 0.0, -pole * 0.2]), scale(along, pole * 0.5));
    let foot = add(top, [0.0, 0.0, -pole * 0.4]);
    lines.line(p, top, color);
    lines.line(top, tip, color);
    lines.line(tip, foot, color);
    glyph_diamond(lines, p, MARKER_HALF * 0.4, color);
    top
}

/// A camera point's axes (Halo 2 `0x477094`).
const CAMERA_POINT_AXIS: f32 = 0.5;

// ---------------------------------------------------------------------------
// Halo CE's marker models

/// One of Halo CE's editor markers, `ui\editor\markers\<name>\<name>` (Sapien
/// loads them in `0x430560` and draws them in `0x430C90`), at its own size, its
/// node at the origin. Region 0 of the best level of detail alone: the other
/// six are Sapien's handles.
///
/// A vertex's color is the mean of the shader's base map over the face's own
/// coordinates (the picture as a whole mixes six fields of color with a
/// checkerboard), so no two faces share a vertex. No light and no direction:
/// Sapien fills in ambient light only (`0x434D60`). What is drawn is this x
/// [`OverlayMesh::fill`](crate::render::render_debug::OverlayMesh::fill).
#[derive(Debug, Clone)]
pub struct MarkerModel {
    pub vertices: Arc<[OverlayVertex]>,
    pub indices: Arc<[u32]>,
}

/// The nodes a draw of a Halo CE model can take.
const MODEL_NODES: u8 = 44;

/// Reads the marker `name`; for a worker thread. `None`: the kit has no such
/// model, glyphs then.
pub fn marker_model(tags: &Tags, name: &str) -> Option<Arc<MarkerModel>> {
    if !matches!(name, "normal" | "move") {
        return None;
    }
    let path = format!(r"ui\editor\markers\{name}\{name}");
    let address = (b"mod2", path.as_str());
    if !tags.exists(address) {
        return None;
    }
    let model = tags.noted(tags.runtime::<ObjectModel>(address, &()))?;
    let levels = &model.regions.first()?.permutations.first()?.sections;
    // From the coarsest to the finest.
    let mesh = levels.iter().rev().find_map(|&section| u16::try_from(section).ok())?;
    let params = GeometryParams { meshes: GeometryMeshes::Of(Arc::from([mesh])), ..GeometryParams::model(MODEL_NODES, false) };
    let geometry = tags.noted(tags.runtime::<RenderGeometry>(address, &params))?;
    let tag = tags.noted(tags.tag(address))?;
    let root = tag.root();
    let size = [or_one(root.real("base map u-scale")), or_one(root.real("base map v-scale"))];
    let shaders = root.elements("shaders");
    // By material, those of this mesh alone.
    let mut maps: BTreeMap<u16, Option<BaseMap>> = BTreeMap::new();

    let mut vertices = Vec::new();
    for piece in geometry.mesh(usize::from(mesh))?.pieces.iter() {
        let view = piece.view();
        for triangle in 0..view.triangle_count() {
            let material = view.part_of(triangle).and_then(|part| piece.parts.get(usize::from(part))).map(|part| part.material_index);
            let map = material.and_then(|material| {
                let read = || BaseMap::read(tags, shaders.get(usize::from(material))?.reference("shader")?, size);
                maps.entry(material).or_insert_with(read).as_ref()
            });
            let corners = view.triangle(triangle);
            // A face whose map cannot be read is white: the kind's color alone.
            let [red, green, blue] = map.map_or([1.0; 3], |map| map.mean(corners.map(|corner| view.texcoord(corner))));
            let color = [red, green, blue, 1.0].map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            vertices.extend(corners.map(|corner| OverlayVertex { position: view.position(corner), color }));
        }
    }
    let indices = (0..vertices.len() as u32).collect();
    (!vertices.is_empty()).then(|| Arc::new(MarkerModel { vertices: vertices.into(), indices }))
}

/// A scale as Halo CE stores it: 0 is 1.
fn or_one(scale: f32) -> f32 {
    if scale == 0.0 { 1.0 } else { scale }
}

/// The picture a face of a marker takes its color from.
struct BaseMap {
    texels: TexelReader,
    /// The model's scale of its maps x the shader's.
    scale: [f32; 2],
}

impl BaseMap {
    /// Of a `shader_model`. `None` where a part of it cannot be read, which is
    /// noted.
    fn read(tags: &Tags, shader: TagReferenceAt<'_>, model_scale: [f32; 2]) -> Option<Self> {
        let tag = tags.noted(tags.tag(shader))?;
        let root = tag.root();
        let header = tags.noted(tags.runtime::<BitmapHeader>(root.reference("base map")?, &()))?;
        let texels = tags.noted(TexelReader::load(tags, &header, 0, 0))?;
        let scale = [model_scale[0] * or_one(root.real("map u-scale")), model_scale[1] * or_one(root.real("map v-scale"))];
        Some(Self { texels, scale })
    }

    /// The mean over a face with the coordinates `uv`.
    fn mean(&self, uv: [[f32; 2]; 3]) -> [f32; 3] {
        let uv = uv.map(|corner| [corner[0] * self.scale[0], corner[1] * self.scale[1]]);
        face_mean(uv, self.texels.size(), |at| {
            let [red, green, blue, _] = self.texels.texel(at, [BitmapAddressMode::Wrap; 2]);
            [red, green, blue]
        })
    }
}

/// The mean of `texel` over the triangle `uv` of a picture of `size` texels: cut
/// into equal small triangles, about one a texel along its longest side, each
/// read at its middle.
fn face_mean(uv: [[f32; 2]; 3], size: [u32; 2], texel: impl Fn([f32; 2]) -> [f32; 3]) -> [f32; 3] {
    let [a, b, c] = uv;
    let span = |p: [f32; 2], q: [f32; 2]| (0..2).map(|axis| (p[axis] - q[axis]).abs() * size[axis] as f32).fold(0.0, f32::max);
    let steps = span(a, b).max(span(b, c)).max(span(c, a)).ceil().clamp(1.0, 64.0) as u32;
    let mut sum = [0.0_f32; 3];
    // `row` along a to b, `column` along a to c, in thirds of a step.
    let mut read = |row: u32, column: u32| {
        let (u, v) = (row as f32 / (3 * steps) as f32, column as f32 / (3 * steps) as f32);
        let found = texel(std::array::from_fn(|axis| a[axis] + (b[axis] - a[axis]) * u + (c[axis] - a[axis]) * v));
        sum = std::array::from_fn(|channel| sum[channel] + found[channel]);
    };
    for row in 0..steps {
        for column in 0..steps - row {
            read(row * 3 + 1, column * 3 + 1);
            if row + column + 1 < steps {
                read(row * 3 + 2, column * 3 + 2);
            }
        }
    }
    sum.map(|channel| channel / (steps * steps) as f32)
}

// ---------------------------------------------------------------------------
// Objects

/// The radius drawn for an object whose bounding radius is 0 (Ares
/// `objects.cpp:10093`).
pub const BARE_SPHERE_RADIUS: f32 = 0.25;
/// The bounding spheres' color: `global_real_argb_blue`, the color of an
/// active object that needs no motion and is asleep, as every object of a
/// level with no simulation is (\[U\]: the census does not read Sapien's flags
/// at rest).
pub const SPHERE_COLOR: [u8; 4] = [0, 0, 255, 255];
/// The names' color (`global_real_argb_green`).
pub const NAME_COLOR: [u8; 4] = [0, 255, 0, 255];
/// Collision models: the object preview's collision color (Sapien draws
/// each collision BSP its own way, `render_debug_collision_bsp`).
pub const COLLISION_COLOR: [u8; 4] = [0xED, 0x5E, 0xBE, 255];
/// Physics models: the object preview's physics color (Sapien's is black,
/// `render_debug_physics_model(.., global_real_argb_black)`, which a dark
/// level hides).
pub const PHYSICS_COLOR: [u8; 4] = [0xFF, 0x56, 0x56, 255];
/// The handle axes' colors: forward, left, up.
pub const HANDLE_COLORS: [[u8; 4]; 3] = [[255, 64, 64, 255], [64, 255, 64, 255], [64, 128, 255, 255]];

/// Whether `game`'s tool page has Show all marker handles (ODST's template
/// added it: `halo3odst.md` §3.4, control 1052; Reach, Halo 4, H2AMP keep it).
pub fn has_marker_handles(game: GameId) -> bool {
    matches!(game, GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

/// What the object overlays read: the shown level's placements, which of
/// them to draw, its game.
pub struct ObjectScope<'a> {
    pub game: GameId,
    pub placements: &'a Placements,
    pub index: &'a PlacementIndex,
    /// Whether a subject is selected (Only draw selected items).
    pub selected: &'a dyn Fn(&SubjectRef) -> bool,
    pub only_selected: bool,
    /// The hierarchy hides it.
    pub hides: &'a dyn Fn(&SubjectRef) -> bool,
}

impl ObjectScope<'_> {
    /// The created placements to draw, in the order of their creation.
    pub fn shown(&self) -> impl Iterator<Item = (SubjectRef, &Placement)> + '_ {
        self.placements.living().filter_map(move |(_, placement)| {
            let subject = SubjectRef::of_placement(placement);
            let wanted = !(self.hides)(&subject) && (!self.only_selected || (self.selected)(&subject));
            // The index knows the placements that objects were made of.
            (wanted && self.index.position_of(&subject).is_some()).then_some((subject, &**placement))
        })
    }
}

/// A definition's group as Sapien writes it (`scenery` for `scen`); empty for
/// a group no game names.
fn group_name(definition: &TagReference) -> &'static str {
    definition.group.and_then(blam_tags::paths::group_tag_to_extension).unwrap_or_default()
}

/// A placement's world matrix. Every game turns a placed object the same way
/// (Halo 3 `0x1800A1540`, Halo 2 `0x5C3F60`).
fn placement_transform(placement: &Placement) -> [f32; 12] {
    frame(euler_basis(placement.rotation), placement.position.to_array(), placement.scale_or_one())
}

/// Every shown placement's handle.
pub fn marker_handles(lines: &mut OverlayLines, scope: &ObjectScope<'_>) {
    if !has_marker_handles(scope.game) {
        return;
    }
    for (_, placement) in scope.shown() {
        marker_handle(lines, placement);
    }
}

/// Every shown placement's bounding sphere.
pub fn bounding_spheres(lines: &mut OverlayLines, scope: &ObjectScope<'_>) {
    for (_, placement) in scope.shown() {
        let (center, radius) = bounding_sphere(placement);
        lines.sphere(center, radius, SPHERE_COLOR);
    }
}

/// Every shown placement's debug name, at its origin (Sapien's node 0).
pub fn names<M>(out: &mut OverlayOut<M>, scope: &ObjectScope<'_>, object_names: &[blam_sim::scenario::scenario::ObjectName]) {
    for (subject, placement) in scope.shown() {
        let name = placement.name.and_then(|n| object_names.get(usize::from(n))).map(|n| n.name.as_str());
        let definition = placement.definition.as_ref().map(|d| (group_name(d), d.path.as_str()));
        if let Some(text) = object_label_text(name, definition) {
            out.label(placement.position.to_array(), text, NAME_COLOR, LabelRole::Name, Some(subject));
        }
    }
}

/// A placement's bounding sphere: the definition's offset placed by the
/// placement's matrix, its radius × scale ([`BARE_SPHERE_RADIUS`] where
/// the definition gives none).
pub fn bounding_sphere(placement: &Placement) -> ([f32; 3], f32) {
    placed_sphere(&placement_transform(placement), placement.scale_or_one(), placement.bounds)
}

fn placed_sphere(transform: &[f32; 12], scale: f32, bounds: Option<(RealPoint3d, f32)>) -> ([f32; 3], f32) {
    let (offset, radius) = bounds.map_or(([0.0; 3], 0.0), |(offset, radius)| (offset.to_array(), radius));
    (transform_point(transform, offset), if radius > 0.0 { radius * scale } else { BARE_SPHERE_RADIUS })
}

/// A placement's handle: its three axes from its origin, as long as its
/// bounding radius (within 0.25 and 2 wu).
pub fn marker_handle(lines: &mut OverlayLines, placement: &Placement) {
    let transform = placement_transform(placement);
    let origin = placement.position.to_array();
    let length = bounding_sphere(placement).1.clamp(0.25, 2.0);
    for (axis, color) in HANDLE_COLORS.iter().enumerate() {
        let mut unit = [0.0; 3];
        unit[axis] = 1.0;
        let d = transform_vector(&transform, unit);
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
        lines.line(origin, std::array::from_fn(|k| origin[k] + d[k] / norm * length), *color);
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
    pub fn color(self) -> [u8; 4] {
        match self {
            ModelPart::Collision => COLLISION_COLOR,
            ModelPart::Physics => PHYSICS_COLOR,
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
        let Some(model) = placement.definition.as_ref().and_then(|d| models.of(group_name(d), &d.path)) else { continue };
        let edges = part.edges(model);
        if edges.is_empty() {
            continue;
        }
        let transform = placement_transform(placement);
        for [a, b] in edges {
            lines.line(transform_point(&transform, *a), transform_point(&transform, *b), part.color());
        }
    }
}

/// The placements' definitions, each once (paths compared without case).
pub fn distinct_definitions(placements: &Placements) -> Vec<(String, String)> {
    let mut seen = HashSet::new();
    placements
        .living()
        .filter_map(|(_, p)| p.definition.as_ref())
        .filter(|d| seen.insert((d.group, d.path.to_ascii_lowercase())))
        .map(|d| (group_name(d).to_owned(), d.path.clone()))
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
    use blam_tags::math::{RealEulerAngles3d, RealVector3d};

    fn element(i: u32, at: [f32; 3], orientation: SubjectOrientation, shape: SubjectShape, name: Option<&str>) -> SubjectElement {
        SubjectElement {
            source: PlacementSource::Scenario,
            index: ElementIndex::new(&[i]),
            position: RealPoint3d { x: at[0], y: at[1], z: at[2] },
            orientation,
            shape,
            field_of_view: None,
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
        assert!(near(out.markers[0].origin(), [-1.0, 2.0, 4.0]), "the center: {:?}", out.markers[0].origin());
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

    /// A camera point is its three axes, 0.5 long, along its own angles.
    #[test]
    fn a_camera_point_is_three_axes() {
        let angles = RealEulerAngles3d { yaw: std::f32::consts::FRAC_PI_2, ..Default::default() };
        let e = element(0, [1.0, 2.0, 3.0], SubjectOrientation::Euler(angles), SubjectShape::Frustum, Some("cam"));
        let mut out = OverlayOut::<TestMarker>::default();
        draw(Marker::CameraPoint, &[e], &|_| false, None, &mut out);
        let ends: Vec<[f32; 3]> = out.lines.vertices.iter().skip(1).step_by(2).map(|v| v.position).collect();
        assert_eq!(ends.len(), 3);
        assert!(near(ends[0], [1.0, 2.5, 3.0]) && near(ends[1], [0.5, 2.0, 3.0]) && near(ends[2], [1.0, 2.0, 3.5]), "{ends:?}");
    }

    /// A face takes the mean of its own part of the picture: here the left half
    /// is white and the right half black.
    #[test]
    fn a_face_takes_the_mean_of_its_own_coordinates() {
        let picture = |at: [f32; 2]| [if at[0] < 0.5 { 1.0 } else { 0.0 }; 3];
        let left = [[0.0, 0.0], [0.4, 0.0], [0.0, 1.0]];
        let right = [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let whole = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        assert_eq!(face_mean(left, [32, 32], picture), [1.0; 3]);
        assert_eq!(face_mean(right, [32, 32], picture), [0.0; 3]);
        assert!((face_mean(whole, [32, 32], picture)[0] - 0.5).abs() < 0.05);
        assert_eq!(face_mean([[0.25, 0.25]; 3], [32, 32], picture), [1.0; 3], "one point is one texel");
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

    /// The bounding sphere sits at the definition's offset placed by the
    /// placement and grows with its scale; a radius of 0 and a missing sphere
    /// draw Sapien's 0.25 (the control).
    #[test]
    fn bounding_spheres_take_the_definition_offset_and_scale() {
        let transform = frame(euler_basis(Default::default()), [10.0, 0.0, 5.0], 2.0);
        let offset = |x: f32| RealPoint3d { x, y: 0.0, z: 0.0 };
        assert_eq!(placed_sphere(&transform, 2.0, Some((offset(1.0), 3.0))), ([12.0, 0.0, 5.0], 6.0));
        assert_eq!(placed_sphere(&transform, 2.0, Some((offset(0.0), 0.0))), ([10.0, 0.0, 5.0], BARE_SPHERE_RADIUS));
        assert_eq!(placed_sphere(&transform, 2.0, None), ([10.0, 0.0, 5.0], BARE_SPHERE_RADIUS));
    }

    #[test]
    fn debug_models_are_found_whatever_their_case() {
        let mut models = DebugModels::default();
        models.insert("scenery", "a\\Rock", ModelLines { collision: vec![[[0.0; 3], [1.0, 0.0, 0.0]]], ..Default::default() });
        assert_eq!(models.of("scenery", "A\\rock").map(|lines| lines.collision.len()), Some(1));
        assert!(models.of("vehicle", "a\\rock").is_none(), "control: another group");
    }

    /// Sapien's name text: the name, then the stripped definition and group;
    /// an unnamed object shows only its definition.
    #[test]
    fn names_read_as_sapien_writes_them() {
        assert_eq!(object_label_text(Some("hog_1"), Some(("vehicle", "objects\\vehicles\\warthog\\warthog"))).as_deref(), Some("hog_1\nwarthog.vehicle"));
        assert_eq!(object_label_text(None, Some(("scenery", "a\\b\\rock"))).as_deref(), Some("rock.scenery"));
        assert_eq!(object_label_text(Some(""), None), None);
    }

    /// A triangle batch gives its three edges once each though two
    /// triangles share one; a second permutation of the region is left out.
    #[test]
    fn preview_edges_are_unique_and_one_permutation() {
        use blam_sim::models::models::LoadedRenderModel;
        use blam_sim::models::models::{RenderModelBatch, RenderModelVertex};
        let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let mut preview = LoadedRenderModel {
            vertices: corners.map(|position| RenderModelVertex { position, ..Default::default() }).into(),
            indices: [0, 1, 2, 1, 3, 2, 0, 1, 3].into(),
            ..Default::default()
        };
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
