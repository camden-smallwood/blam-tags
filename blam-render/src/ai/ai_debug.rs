//! The AI layout overlays (plan §1.5 "AI", C11 / C12; P2-B): firing
//! positions, areas, squads and their starting / spawn points with names,
//! patrol points, squad patrols, hints, flocks, script point sets, cues and
//! performances (Reach / Halo 4), the AI Objectives window's "Render Firing
//! Points", and Halo CE's encounters (move and fake start positions, command
//! lists, the `M` labels). View only: placements, no AI run.
//!
//! **Sources.**
//! - Points the engine's subject table reads (P1-E, `scenario_subjects`:
//!   firing positions, starting / spawn points, spawn formations, script
//!   points, flock sources / sinks / destinations, CE encounter points,
//!   command list points) come from the level's merged table
//!   (the host's `OverlayCx::subjects`) and are pickable (`AnalyticSubject`).
//! - Zones, areas, hints and squad patrols come from the engine's AI shape
//!   reader (P2-F, `scenario_ai_shapes`), kept on the loaded level
//!   (`LoadedLevel::ai_shapes`, a lead line).
//! - What neither reads (patrol points through point sets, cues,
//!   performances, CE squad and actor palette names) is read from the
//!   document (the host's `OverlayCx::document`); a shot without a document draws none
//!   of it.
//!
//! **Rendering.** Hints follow the engine's debug render (Ares
//! `ai_hint_definitions.cpp`: `user_hint_render_line_segment`,
//! `user_hint_render_parallelogram`, `render_well_hint`, `render_flight_hint`,
//! `render_sector_hint`, and its colour table `color_math.cpp`). Sapien's
//! look for every other AI marker is not in the census or Ares **\[U\]**: the
//! glyphs and colours there are Baboon's, from P2-A's shared glyphs.
//!
//! **\[U\] and choices.**
//! - Area kinds (Reach / Halo 4 "Render Ground / Vehicle / Aerial Areas",
//!   tool window 228) are P2-F's `AreaKind` rule; Halo 4's "Decal Areas" is
//!   not classified \[U\] and has no toggle (no dead toggle).
//! - Halo 2 / Halo 3 areas have no outline in the tag: an area draws as
//!   spokes from the mean of its firing positions to each (Baboon's). Reach /
//!   Halo 4 areas draw their sector outline as a prism from `sink` below to
//!   `extrusion` above the points [U: the engine's use of the two].
//! - A point with a reference frame is drawn at its stored (frame-local)
//!   value in a dim colour: frames are not resolved (P2-F `AiPoint`).
//! - Halo CE's `M` labels (`haloce.md` §3.2, "partly inferred"): for the
//!   selected encounter (an encounter whose point is selected, else the one
//!   the AI card pins) each squad starting location shows its squad's name
//!   and the actor palette entry it spawns (the location's own actor type,
//!   else its squad's), `NONE` for none and `BAD` for an index out of range.
//! - Patrol points: the owner's point set's points in order, from the owner's
//!   position where it has one (starting locations, spawn points); closed
//!   when the `patrol mode` is `loop` (Baboon's drawing of the patrol).

//!
//! The draw half (Ares `ai/ai_debug` `ai_debug_render`, `ai_hint_definitions`
//! `ai_render_user_hints`); the toggles, kinds and per-tab state are the host's.

use std::collections::{BTreeSet, HashSet};

use blam_tags::math::real_math::minus as sub;
use blam_tags::math::real_math::unit_above;
use blam_tags::math::real_math::plus as add;
use blam_tags::math::real_math::scaled as scale;
use blam_sim::scenario::scenario::PlacementSource;
use blam_sim::scenario::scenario_ai_shapes::{AiHint, AiShapes, AiZone, AreaKind, HintKind, HintShape, block_elements, patrol_paths, text_of};
use blam_sim::scenario::scenario_subjects::{
    SubjectBlockId, SubjectElement, SubjectOrientation, SubjectRef, SubjectShape, SubjectSource, SubjectTable,
};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::TagStruct;

use crate::render::render_debug::OverlayLines;
use crate::render::render_debug_commands::{
    LabelRole, MARKER_HALF, OverlayOut, WorldLabel, facing, glyph_arrow, glyph_circle, glyph_diamond, glyph_polygon, glyph_sphere,
};
use crate::render::render_picking::{AnalyticSubject, MarkerShape, ray_prism};

// ---------------------------------------------------------------- colours

/// The engine's debug colours (Ares `color_math.cpp` `private_real_argb_colors`), as sRGB bytes.
pub mod colour {
    pub const WHITE: [u8; 4] = [255, 255, 255, 255];
    pub const RED: [u8; 4] = [255, 0, 0, 255];
    pub const GREEN: [u8; 4] = [0, 255, 0, 255];
    pub const BLUE: [u8; 4] = [0, 0, 255, 255];
    pub const CYAN: [u8; 4] = [0, 255, 255, 255];
    pub const YELLOW: [u8; 4] = [255, 255, 0, 255];
    pub const MAGENTA: [u8; 4] = [255, 0, 255, 255];
    pub const PINK: [u8; 4] = [255, 105, 179, 255];
    pub const LIGHTBLUE: [u8; 4] = [99, 148, 237, 255];
    pub const ORANGE: [u8; 4] = [255, 128, 0, 255];
    pub const PURPLE: [u8; 4] = [112, 13, 110, 255];
    pub const AQUA: [u8; 4] = [128, 255, 212, 255];
    pub const DARKGREEN: [u8; 4] = [0, 100, 0, 255];
    pub const SALMON: [u8; 4] = [255, 161, 122, 255];
    pub const VIOLET: [u8; 4] = [207, 33, 143, 255];
    /// A point whose reference frame is not resolved (Baboon's).
    pub const UNRESOLVED: [u8; 4] = [150, 150, 150, 200];
}

/// Baboon's colour per AI marker kind (\[U\]: Sapien's are not in the census).
pub const FIRING_POSITION_COLOUR: [u8; 4] = colour::ORANGE;
pub const STARTING_POINT_COLOUR: [u8; 4] = colour::GREEN;
pub const SPAWN_FORMATION_COLOUR: [u8; 4] = colour::DARKGREEN;
pub const MOVE_POSITION_COLOUR: [u8; 4] = colour::CYAN;
pub const FAKE_START_COLOUR: [u8; 4] = colour::WHITE;
pub const COMMAND_LIST_COLOUR: [u8; 4] = colour::MAGENTA;
pub const PATROL_COLOUR: [u8; 4] = colour::CYAN;
pub const WAYPOINT_COLOUR: [u8; 4] = colour::MAGENTA;
pub const SCRIPT_POINT_COLOUR: [u8; 4] = colour::AQUA;
pub const FLOCK_SOURCE_COLOUR: [u8; 4] = colour::AQUA;
pub const FLOCK_SINK_COLOUR: [u8; 4] = colour::SALMON;
pub const CUE_COLOUR: [u8; 4] = colour::YELLOW;
pub const QUICK_CUE_COLOUR: [u8; 4] = colour::ORANGE;
pub const PERFORMANCE_COLOUR: [u8; 4] = colour::PINK;
/// The AI Objectives window's "Render Firing Points".
pub const OBJECTIVE_FIRING_COLOUR: [u8; 4] = colour::WHITE;

/// An area's colour while a task is edited, as Sapien draws it: white when
/// the task does not use it, else by the area type the task gives it
/// (`zone_set_type_enum`): normal green, search blue, core red.
pub fn task_area_colour(area_type: Option<i16>) -> [u8; 4] {
    match area_type {
        None => colour::WHITE,
        Some(1) => colour::BLUE,
        Some(2) => colour::RED,
        Some(_) => colour::GREEN,
    }
}

/// An area's colour by its kind.
pub fn area_colour(kind: AreaKind) -> [u8; 4] {
    match kind {
        AreaKind::Ground => colour::GREEN,
        AreaKind::Vehicle => colour::ORANGE,
        AreaKind::Aerial => colour::LIGHTBLUE,
    }
}

/// How long a facing arrow is (world units).
pub const ARROW_LENGTH: f32 = 0.5;
/// The engine's hint end-point sphere radius (`render_debug_sphere(.., 0.06f, ..)`).
pub const HINT_POINT_RADIUS: f32 = 0.06;
/// The engine's flight hint point size (`render_debug_point(.., 0.1f, ..)`).
pub const FLIGHT_POINT_SIZE: f32 = 0.1;
/// "Render Firing Points" draws its points this much larger than a marker.
pub const OBJECTIVE_GROWTH: f32 = 1.6;

// ---------------------------------------------------------------- the pure core

/// What the AI kinds draw from: the host builds one (its hierarchy's hidden
/// nodes and its selection become `hides_*` and `encounters`).
pub struct AiInput<'a> {
    pub game: GameId,
    /// The level's merged subject table (P1-E).
    pub subjects: Option<&'a SubjectTable>,
    /// The engine's AI shapes (P2-F).
    pub shapes: Option<&'a AiShapes>,
    /// The document's root, for what neither reader has.
    pub document: Option<TagStruct<'a>>,
    /// Whether the host's hierarchy hides node `key` (it, or a node above it): a hidden node and all under it draw nothing.
    pub hides_node: Box<dyn Fn(&str) -> bool + 'a>,
    /// Whether the host's hierarchy hides `subject` (its row is hidden).
    pub hides_subject: Box<dyn Fn(&SubjectRef) -> bool + 'a>,
    /// The encounters the `M` labels show: those with a selected point, else the pinned one (the host decides).
    pub encounters: BTreeSet<u32>,
    /// "Render Firing Points": `(zone, area)` pairs.
    pub objective_areas: &'a [(u16, u16)],
    /// Draw only this scenario zone's areas and firing positions (the AI
    /// Objectives window's objective's zone, while it picks areas).
    pub area_zone: Option<u32>,
    /// The task being edited: the `(zone, area)` pairs it uses and the area
    /// type it gives each. While set, every area takes its colour from it
    /// ([`task_area_colour`]).
    pub task_areas: Option<&'a [((u16, u16), i16)]>,
}

impl<'a> AiInput<'a> {
    /// Whether the hierarchy hides node `key` (it, or a node above it).
    pub fn node_hidden(&self, key: &str) -> bool {
        (self.hides_node)(key)
    }

    /// Whether the hierarchy hides `subject`.
    pub fn subject_hidden(&self, subject: &SubjectRef) -> bool {
        (self.hides_subject)(subject)
    }

    /// The type the edited task gives scenario area `(zone, area)`, if it
    /// uses it.
    pub fn task_area_type(&self, zone: u32, area: u32) -> Option<i16> {
        let at = (u16::try_from(zone).ok()?, u16::try_from(area).ok()?);
        self.task_areas?.iter().find(|(used, _)| *used == at).map(|(_, kind)| *kind)
    }

    /// The subject table's elements of `id`, or none.
    pub fn elements(&self, id: SubjectBlockId) -> &'a [SubjectElement] {
        self.subjects.and_then(|table| table.block(id)).map_or(&[], |block| block.elements.as_slice())
    }
}

/// An element's subject (always through `SubjectRef::element`).
pub fn subject_of(id: SubjectBlockId, element: &SubjectElement) -> SubjectRef {
    SubjectRef::element(SubjectSource::from(element.source), id, element.index)
}

fn p3(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// An element's facing, if its orientation gives one.
fn element_facing(element: &SubjectElement) -> Option<[f32; 3]> {
    match &element.orientation {
        SubjectOrientation::Euler(e) => Some(facing(e.yaw, e.pitch)),
        SubjectOrientation::Basis { forward, .. } => unit_above([forward.i, forward.j, forward.k], 1e-6),
        _ => None,
    }
}

fn mean(points: &[[f32; 3]]) -> Option<[f32; 3]> {
    if points.is_empty() {
        return None;
    }
    let sum = points.iter().fold([0.0; 3], |acc, &p| add(acc, p));
    Some(scale(sum, 1.0 / points.len() as f32))
}

fn label(out: &mut OverlayOut, at: [f32; 3], text: String, colour: [u8; 4], role: LabelRole, subject: Option<SubjectRef>) {
    if !text.is_empty() {
        out.labels.push(WorldLabel { at, text, colour, role, subject });
    }
}

/// Every element of `id`: a diamond (and a facing arrow when `arrow`),
/// pickable as a point. How many it drew.
pub fn point_markers(input: &AiInput<'_>, out: &mut OverlayOut, id: SubjectBlockId, colour: [u8; 4], arrow: bool) -> usize {
    let mut drawn = 0;
    for element in input.elements(id) {
        let subject = subject_of(id, element);
        if input.subject_hidden(&subject) {
            continue;
        }
        let at = p3(element.position);
        glyph_diamond(&mut out.lines, at, MARKER_HALF, colour);
        if arrow && let Some(dir) = element_facing(element) {
            glyph_arrow(&mut out.lines, at, dir, ARROW_LENGTH, colour);
        }
        out.markers.push(AnalyticSubject { subject, origin: at, shape: MarkerShape::Point { radius: MARKER_HALF } });
        drawn += 1;
    }
    drawn
}

/// The firing positions whose point has a reference frame, by (source, zone, firing position).
fn framed_firing_positions(shapes: Option<&AiShapes>) -> HashSet<(SubjectSource, u32, u32)> {
    let mut framed = HashSet::new();
    for zone in shapes.map_or(&[][..], |s| s.zones.as_slice()) {
        for fp in &zone.firing_positions {
            if fp.point.reference_frame.is_some() {
                framed.insert((SubjectSource::from(zone.source), zone.index, fp.index));
            }
        }
    }
    framed
}

/// Firing positions: Halo CE's encounters', Halo 2 on the zones'. A point
/// relative to a reference frame draws dim at its stored value.
pub fn draw_firing_positions(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    if input.game == GameId::HaloCe {
        return point_markers(input, out, SubjectBlockId::EncounterFiringPosition, FIRING_POSITION_COLOUR, false);
    }
    let framed = framed_firing_positions(input.shapes);
    let mut drawn = 0;
    for element in input.elements(SubjectBlockId::FiringPosition) {
        let subject = subject_of(SubjectBlockId::FiringPosition, element);
        if input.subject_hidden(&subject) {
            continue;
        }
        let hops = element.index.as_slice();
        // The AI Objectives window's zone, as for the areas.
        if let Some(only) = input.area_zone
            && (element.source != PlacementSource::Scenario || hops.first() != Some(&only))
        {
            continue;
        }
        let relative = hops.len() == 2 && framed.contains(&(SubjectSource::from(element.source), hops[0], hops[1]));
        let colour = if relative { colour::UNRESOLVED } else { FIRING_POSITION_COLOUR };
        let at = p3(element.position);
        glyph_diamond(&mut out.lines, at, MARKER_HALF, colour);
        out.markers.push(AnalyticSubject { subject, origin: at, shape: MarkerShape::Point { radius: MARKER_HALF } });
        drawn += 1;
    }
    drawn
}

/// Areas of the kinds in `kinds` (every kind in Halo 2 / 3 / ODST): Reach /
/// Halo 4 outlines as prisms, Halo 2 / 3 areas as spokes to their firing
/// positions; the name at the centre. How many areas it drew.
pub fn draw_areas(input: &AiInput<'_>, out: &mut OverlayOut, kinds: &[AreaKind]) -> usize {
    let Some(shapes) = input.shapes else { return 0 };
    if input.node_hidden("area") {
        return 0;
    }
    let mut drawn = 0;
    // While the AI Objectives window picks areas, only its objective's zone
    // (the scenario's own) draws.
    let shown = |zone: &AiZone| input.area_zone.is_none_or(|only| zone.source == PlacementSource::Scenario && zone.index == only);
    for zone in shapes.zones.iter().filter(|zone| shown(zone)) {
        for area in &zone.areas {
            if !kinds.contains(&area.kind) {
                continue;
            }
            let colour = match input.task_areas {
                Some(_) => task_area_colour(
                    (zone.source == PlacementSource::Scenario).then(|| input.task_area_type(zone.index, area.index)).flatten(),
                ),
                None => area_colour(area.kind),
            };
            let centre = if area.polygon.len() >= 2 {
                let base: Vec<[f32; 3]> = area.polygon.iter().map(|p| add(p3(p.position), [0.0, 0.0, -area.sink])).collect();
                glyph_polygon(&mut out.lines, &base, area.extrusion + area.sink, colour);
                mean(&area.polygon.iter().map(|p| p3(p.position)).collect::<Vec<_>>())
            } else {
                let points: Vec<[f32; 3]> =
                    area.firing_positions.iter().filter_map(|&i| zone.firing_positions.get(i as usize)).map(|fp| p3(fp.point.position)).collect();
                let centre = mean(&points);
                if let Some(c) = centre {
                    glyph_diamond(&mut out.lines, c, MARKER_HALF * 0.5, colour);
                    for &p in &points {
                        out.lines.line(c, p, colour);
                    }
                }
                centre
            };
            let Some(centre) = centre else { continue };
            label(out, add(centre, [0.0, 0.0, 0.25]), format!("{}/{}", zone.name, area.name), colour, LabelRole::Name, None);
            drawn += 1;
        }
    }
    drawn
}

/// Squads: starting locations (CE: the encounters' squads'; H2 / H3), spawn
/// points and spawn formations (ODST on), each with its facing.
pub fn draw_squads(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    match input.game {
        GameId::HaloCe => point_markers(input, out, SubjectBlockId::EncounterSquadStartingLocation, STARTING_POINT_COLOUR, true),
        GameId::Halo2 | GameId::Halo3 => point_markers(input, out, SubjectBlockId::SquadStartingLocation, STARTING_POINT_COLOUR, true),
        _ => {
            point_markers(input, out, SubjectBlockId::SquadSpawnPoint, STARTING_POINT_COLOUR, true)
                + point_markers(input, out, SubjectBlockId::SquadSpawnFormation, SPAWN_FORMATION_COLOUR, true)
        }
    }
}

/// A squad's name in the document.
fn squad_name(document: Option<TagStruct<'_>>, squad: u32) -> Option<String> {
    let squads = document?.field("squads")?.as_block()?;
    text_of(squads.element(squad as usize)?, "name")
}

/// Sapien's "squad starting point names": each starting / spawn point's
/// name, else its squad's name and its index.
pub fn draw_squad_names(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let id = match input.game {
        GameId::Halo2 | GameId::Halo3 => SubjectBlockId::SquadStartingLocation,
        GameId::HaloCe => return 0,
        _ => SubjectBlockId::SquadSpawnPoint,
    };
    let mut drawn = 0;
    for element in input.elements(id) {
        let subject = subject_of(id, element);
        if input.subject_hidden(&subject) {
            continue;
        }
        let hops = element.index.as_slice();
        let text = element.name.clone().filter(|n| !n.is_empty()).or_else(|| {
            let squad = element.source == PlacementSource::Scenario && !hops.is_empty();
            let name = if squad { squad_name(input.document, hops[0]) } else { None };
            Some(format!("{}/{}", name.unwrap_or_else(|| format!("squad {}", hops.first().copied().unwrap_or(0))), element.index.own()))
        });
        let at = add(p3(element.position), [0.0, 0.0, MARKER_HALF * 2.0]);
        label(out, at, text.unwrap_or_default(), STARTING_POINT_COLOUR, LabelRole::Name, Some(subject));
        drawn += 1;
    }
    drawn
}

/// Patrol points: each patrol's path.
pub fn draw_patrol_points(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(root) = input.document else { return 0 };
    let mut drawn = 0;
    for (key, path) in patrol_paths(root, input.game) {
        if input.node_hidden(key) {
            continue;
        }
        let mut chain: Vec<[f32; 3]> = path.origin.into_iter().collect();
        chain.extend_from_slice(&path.points);
        for pair in chain.windows(2) {
            out.lines.line(pair[0], pair[1], PATROL_COLOUR);
        }
        if path.closed && path.points.len() > 2 {
            out.lines.line(path.points[path.points.len() - 1], path.points[0], PATROL_COLOUR);
        }
        for &p in &path.points {
            glyph_diamond(&mut out.lines, p, MARKER_HALF * 0.6, PATROL_COLOUR);
        }
        drawn += 1;
    }
    drawn
}

/// Squad patrols (ODST on): each transition's waypoints as a path.
pub fn draw_squad_patrols(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(shapes) = input.shapes else { return 0 };
    if input.node_hidden("sptp") {
        return 0;
    }
    let mut drawn = 0;
    for patrol in &shapes.patrols {
        let mut named = false;
        for transition in &patrol.transitions {
            let points: Vec<[f32; 3]> = transition.waypoints.iter().map(|w| p3(w.position)).collect();
            for pair in points.windows(2) {
                out.lines.line(pair[0], pair[1], WAYPOINT_COLOUR);
            }
            for &p in &points {
                glyph_diamond(&mut out.lines, p, MARKER_HALF * 0.6, WAYPOINT_COLOUR);
            }
            if !named && let Some(&first) = points.first() {
                label(out, add(first, [0.0, 0.0, 0.25]), patrol.name.clone(), WAYPOINT_COLOUR, LabelRole::Name, None);
                named = true;
            }
            drawn += usize::from(!points.is_empty());
        }
    }
    drawn
}

/// The hierarchy node that lists a hint kind (P1-D's keys).
pub fn hint_node(kind: HintKind) -> &'static str {
    match kind {
        HintKind::Jump => "jmht",
        HintKind::Climb => "clht",
        HintKind::Well => "well",
        HintKind::Flight => "fly!",
        HintKind::CookieCutter => "lame",
        HintKind::GiantSector => "gsec",
        HintKind::GiantRail => "grlh",
        HintKind::FloodSector => "fsec",
        HintKind::VolumeAvoidance => "vaht",
        HintKind::Spline => "spli",
        HintKind::NavmeshArea => "_nmsh",
        HintKind::Point | HintKind::Ray | HintKind::LineSegment | HintKind::Parallelogram | HintKind::Polygon => "ptht",
    }
}

/// Ares `render_arrow` as a line with a head (the engine's spheres along the
/// shaft become P2-A's arrow head); both ways when `bidirectional`.
fn arrow_between(lines: &mut OverlayLines, a: [f32; 3], b: [f32; 3], colour: [u8; 4], bidirectional: bool) {
    let d = sub(b, a);
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let Some(dir) = unit_above(d, 1e-6) else { return };
    glyph_arrow(lines, a, dir, length, colour);
    if bidirectional {
        glyph_arrow(lines, b, scale(dir, -1.0), length, colour);
    }
}

/// Ares `user_hint_render_line_segment`: blue end spheres, the yellow line,
/// and a white guide up from the lower end to the higher's height.
fn line_segment(lines: &mut OverlayLines, a: [f32; 3], b: [f32; 3]) {
    glyph_diamond(lines, a, HINT_POINT_RADIUS, colour::BLUE);
    glyph_diamond(lines, b, HINT_POINT_RADIUS, colour::BLUE);
    lines.line(a, b, colour::YELLOW);
    let (low, high) = if a[2] < b[2] { (a, b) } else { (b, a) };
    lines.line(low, [low[0], low[1], high[2]], colour::WHITE);
}

/// Ares `user_hint_render_parallelogram`: blue corners, blue edges 0–1 and
/// 2–3, yellow arrows 0→2 and 1→3.
fn parallelogram(lines: &mut OverlayLines, p: [[f32; 3]; 4], bidirectional: bool) {
    for &corner in &p {
        glyph_diamond(lines, corner, HINT_POINT_RADIUS, colour::BLUE);
    }
    lines.line(p[0], p[1], colour::BLUE);
    lines.line(p[2], p[3], colour::BLUE);
    arrow_between(lines, p[0], p[2], colour::YELLOW, bidirectional);
    arrow_between(lines, p[1], p[3], colour::YELLOW, bidirectional);
}

/// One hint, as the engine renders its kind. False when its geometry did not resolve.
pub fn draw_hint(lines: &mut OverlayLines, hint: &AiHint) -> bool {
    match &hint.shape {
        HintShape::Point(p) => glyph_diamond(lines, p3(p.position), HINT_POINT_RADIUS, colour::BLUE),
        HintShape::Ray { origin, vector } => {
            let o = p3(origin.position);
            arrow_between(lines, o, add(o, [vector.i, vector.j, vector.k]), colour::YELLOW, false);
        }
        HintShape::Polyline { points, closed } => {
            let p: Vec<[f32; 3]> = points.iter().map(|q| p3(q.position)).collect();
            match hint.kind {
                HintKind::LineSegment | HintKind::GiantRail if p.len() == 2 => line_segment(lines, p[0], p[1]),
                // `render_well_hint` (full): blue arrows point to point.
                HintKind::Well => {
                    for pair in p.windows(2) {
                        arrow_between(lines, pair[0], pair[1], colour::BLUE, hint.bidirectional);
                    }
                }
                // `render_flight_hint`: yellow lines, a point at each.
                HintKind::Flight => {
                    for pair in p.windows(2) {
                        lines.line(pair[0], pair[1], colour::YELLOW);
                    }
                    for &q in &p {
                        lines.cross(q, FLIGHT_POINT_SIZE * 0.5, colour::YELLOW);
                    }
                }
                // `render_sector_hint`: blue edges, the closing edge light blue.
                _ => {
                    for pair in p.windows(2) {
                        lines.line(pair[0], pair[1], colour::BLUE);
                    }
                    if *closed && p.len() > 2 {
                        lines.line(p[p.len() - 1], p[0], colour::LIGHTBLUE);
                    }
                }
            }
        }
        HintShape::Parallelogram(points) => parallelogram(lines, std::array::from_fn(|i| p3(points[i].position)), hint.bidirectional),
        HintShape::Box { corner, forward, up, extents } => {
            // From the corner along forward, left (up × forward) and up, as a trigger volume spans.
            let f = [forward.i, forward.j, forward.k];
            let u = [up.i, up.j, up.k];
            let l = [u[1] * f[2] - u[2] * f[1], u[2] * f[0] - u[0] * f[2], u[0] * f[1] - u[1] * f[0]];
            let c = p3(*corner);
            let at = |k: usize| {
                let mut p = c;
                if k & 1 != 0 {
                    p = add(p, scale(f, extents.x));
                }
                if k & 2 != 0 {
                    p = add(p, scale(l, extents.y));
                }
                if k & 4 != 0 {
                    p = add(p, scale(u, extents.z));
                }
                p
            };
            for a in 0..8usize {
                for axis in 0..3 {
                    let b = a | (1 << axis);
                    if b != a {
                        lines.line(at(a), at(b), colour::VIOLET);
                    }
                }
            }
        }
        HintShape::Prism { points, height, sink } => {
            let colour = if matches!(hint.kind, HintKind::NavmeshArea) { colour::PURPLE } else { colour::VIOLET };
            // ODST's sector cookie cutters store no height [U]: the outline and its sink only.
            let base: Vec<[f32; 3]> = points.iter().map(|q| add(p3(q.position), [0.0, 0.0, -sink])).collect();
            glyph_polygon(lines, &base, height.unwrap_or(0.0) + sink, colour);
        }
        HintShape::Sphere { center, radius } => glyph_sphere(lines, p3(*center), *radius, colour::RED),
        HintShape::Pill { center, radius, facing: axis, height } => {
            let c = p3(*center);
            let top = add(c, scale([axis.i, axis.j, axis.k], *height));
            glyph_sphere(lines, c, *radius, colour::RED);
            glyph_sphere(lines, top, *radius, colour::RED);
            lines.line(c, top, colour::RED);
        }
        HintShape::Unresolved { .. } => return false,
    }
    true
}

/// Every user hint the hierarchy shows. (drawn, unresolved).
pub fn draw_hints(input: &AiInput<'_>, out: &mut OverlayOut) -> (usize, usize) {
    let Some(shapes) = input.shapes else { return (0, 0) };
    let (mut drawn, mut unresolved) = (0, 0);
    for hint in &shapes.hints {
        if input.node_hidden(hint_node(hint.kind)) {
            continue;
        }
        if draw_hint(&mut out.lines, hint) {
            drawn += 1;
            if let Some(name) = hint.name.clone().filter(|n| !n.is_empty())
                && let Some(at) = hint_anchor(hint)
            {
                label(out, add(at, [0.0, 0.0, 0.25]), name, colour::VIOLET, LabelRole::Name, None);
            }
        } else {
            unresolved += 1;
        }
    }
    (drawn, unresolved)
}

fn hint_anchor(hint: &AiHint) -> Option<[f32; 3]> {
    match &hint.shape {
        HintShape::Point(p) => Some(p3(p.position)),
        HintShape::Ray { origin, .. } => Some(p3(origin.position)),
        HintShape::Polyline { points, .. } | HintShape::Prism { points, .. } => points.first().map(|p| p3(p.position)),
        HintShape::Parallelogram(points) => Some(p3(points[0].position)),
        HintShape::Box { corner, .. } => Some(p3(*corner)),
        HintShape::Sphere { center, .. } | HintShape::Pill { center, .. } => Some(p3(*center)),
        HintShape::Unresolved { .. } => None,
    }
}

/// Flocks: sources (with their starting facing) and sinks / destinations,
/// spheres of their radius, pickable as spheres.
pub fn draw_flocks(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let mut drawn = 0;
    for (id, colour) in
        [(SubjectBlockId::FlockSource, FLOCK_SOURCE_COLOUR), (SubjectBlockId::FlockSink, FLOCK_SINK_COLOUR), (SubjectBlockId::FlockDestination, FLOCK_SINK_COLOUR)]
    {
        for element in input.elements(id) {
            let subject = subject_of(id, element);
            if input.subject_hidden(&subject) {
                continue;
            }
            let at = p3(element.position);
            let radius = match element.shape {
                SubjectShape::Sphere { radius } if radius > 0.0 => radius,
                _ => MARKER_HALF,
            };
            glyph_sphere(&mut out.lines, at, radius, colour);
            glyph_diamond(&mut out.lines, at, MARKER_HALF, colour);
            if let Some(dir) = element_facing(element) {
                glyph_arrow(&mut out.lines, at, dir, ARROW_LENGTH, colour);
            }
            out.markers.push(AnalyticSubject { subject, origin: at, shape: MarkerShape::Sphere { radius } });
            drawn += 1;
        }
    }
    drawn
}

/// Script point sets: each point with its facing; the set's name at its first point.
pub fn draw_point_sets(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let drawn = point_markers(input, out, SubjectBlockId::ScriptPoint, SCRIPT_POINT_COLOUR, true);
    if let Some(root) = input.document
        && !input.node_hidden("cspt")
        && let Some(data) = root.field("scripting data").and_then(|f| f.as_block()).and_then(|b| b.element(0))
    {
        for set in block_elements(data, "point sets") {
            let Some(first) = block_elements(set, "points").first().map(|p| p3(p.read_point3d("position"))) else { continue };
            label(out, add(first, [0.0, 0.0, 0.3]), text_of(set, "name").unwrap_or_default(), SCRIPT_POINT_COLOUR, LabelRole::Name, None);
        }
    }
    drawn
}

/// Halo CE command lists: each list's points as a path, its name at the first.
pub fn draw_command_lists(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let id = SubjectBlockId::CommandListPoint;
    let drawn = point_markers(input, out, id, COMMAND_LIST_COLOUR, false);
    // Group by list, in point order (the table reads them in that order).
    let mut lists: Vec<(PlacementSource, u32, Vec<[f32; 3]>)> = Vec::new();
    for element in input.elements(id) {
        if input.subject_hidden(&subject_of(id, element)) {
            continue;
        }
        let list = element.index.as_slice().first().copied().unwrap_or(0);
        match lists.last_mut() {
            Some((source, at, points)) if *source == element.source && *at == list => points.push(p3(element.position)),
            _ => lists.push((element.source, list, vec![p3(element.position)])),
        }
    }
    let names = input.document.map(|root| block_elements(root, "command lists")).unwrap_or_default();
    for (source, list, points) in &lists {
        for pair in points.windows(2) {
            out.lines.line(pair[0], pair[1], COMMAND_LIST_COLOUR);
        }
        let name = if *source == PlacementSource::Scenario { names.get(*list as usize).and_then(|l| text_of(*l, "name")) } else { None };
        if let (Some(name), Some(&first)) = (name, points.first()) {
            label(out, add(first, [0.0, 0.0, 0.3]), name, COMMAND_LIST_COLOUR, LabelRole::Name, None);
        }
    }
    drawn
}


/// An actor palette entry's label: its tag's name, `NONE` for no index, `BAD` past the palette.
pub fn actor_label(palette: &[Option<String>], index: i16) -> String {
    if index < 0 {
        return "NONE".to_owned();
    }
    match palette.get(index as usize) {
        Some(Some(path)) => path.rsplit(['\\', '/']).next().unwrap_or(path).to_owned(),
        Some(None) => "NONE".to_owned(),
        None => "BAD".to_owned(),
    }
}

/// Halo CE's `M` labels (see the module doc). How many it wrote.
pub fn draw_encounter_labels(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(root) = input.document else { return 0 };
    if input.node_hidden("_esq") {
        return 0;
    }
    let palette: Vec<Option<String>> = block_elements(root, "actor palette").into_iter().map(|e| e.read_tag_ref_path("reference").filter(|p| !p.is_empty())).collect();
    let encounters = block_elements(root, "encounters");
    let mut drawn = 0;
    for &encounter in &input.encounters {
        let Some(element) = encounters.get(encounter as usize) else { continue };
        for (s, squad) in block_elements(*element, "squads").into_iter().enumerate() {
            let name = text_of(squad, "name").unwrap_or_else(|| format!("squad {s}"));
            let squad_actor = squad.read_block_index("actor type");
            for (l, location) in block_elements(squad, "starting locations").into_iter().enumerate() {
                let own = location.read_block_index("actor type");
                let actor = actor_label(&palette, if own >= 0 { own } else { squad_actor });
                let at = add(p3(location.read_point3d("position")), [0.0, 0.0, MARKER_HALF * 2.0]);
                let subject = SubjectRef::element(
                    SubjectSource::Scenario,
                    SubjectBlockId::EncounterSquadStartingLocation,
                    blam_sim::scenario::scenario_subjects::ElementIndex::new(&[encounter, s as u32, l as u32]),
                );
                label(out, at, format!("{name} {actor}"), STARTING_POINT_COLOUR, LabelRole::Name, Some(subject));
                drawn += 1;
            }
        }
    }
    drawn
}

/// "Render Firing Points": the firing positions of the highlighted areas, larger.
pub fn draw_objective_firing_points(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(shapes) = input.shapes else { return 0 };
    let mut drawn = 0;
    for zone in shapes.zones.iter().filter(|z| z.source == PlacementSource::Scenario) {
        for area in &zone.areas {
            if !input.objective_areas.contains(&(zone.index as u16, area.index as u16)) {
                continue;
            }
            for &i in &area.firing_positions {
                let Some(fp) = zone.firing_positions.get(i as usize) else { continue };
                glyph_diamond(&mut out.lines, p3(fp.point.position), MARKER_HALF * OBJECTIVE_GROWTH, OBJECTIVE_FIRING_COLOUR);
                drawn += 1;
            }
        }
    }
    drawn
}

/// The scenario's own area a click is on, as `(zone, area)`, for the AI
/// Objectives window's area picking: the area of a firing position the
/// click picked (`picked`), else the nearest Reach / Halo 4 area volume the
/// ray `(origin, direction)` enters before it meets the level's meshes
/// (`mesh`, the distance to them). Only volumes of the kinds drawn
/// (`kinds`) and in zone `zone` count, as only those are drawn while the
/// window picks: hidden ones, such as the big aerial volumes over a level,
/// would catch clicks meant for what is shown. Merged zones are not the
/// scenario's, so they are passed over.
pub fn area_at(
    shapes: &AiShapes,
    picked: Option<SubjectRef>,
    origin: [f32; 3],
    direction: [f32; 3],
    mesh: Option<f32>,
    kinds: &[AreaKind],
    zone: Option<u32>,
) -> Option<(u16, u16)> {
    let scenario_zone = |index: u32| shapes.zones.iter().find(|zone| zone.source == PlacementSource::Scenario && zone.index == index);
    if let Some(SubjectRef::Element { source: SubjectSource::Scenario, block: SubjectBlockId::FiringPosition, index }) = picked
        && let [zone, position] = index.as_slice()
        && let Some(zone) = scenario_zone(*zone)
        && let Some(area) = zone.firing_positions.iter().find(|fp| fp.index == *position).and_then(|fp| fp.area)
    {
        return u16::try_from(zone.index).ok().map(|zone| (zone, area));
    }
    let only = zone?;
    let mut best: Option<(f32, (u16, u16))> = None;
    for z in shapes.zones.iter().filter(|z| z.source == PlacementSource::Scenario && z.index == only) {
        for area in z.areas.iter().filter(|area| area.polygon.len() >= 3 && kinds.contains(&area.kind)) {
            let base: Vec<[f32; 3]> = area.polygon.iter().map(|p| add(p3(p.position), [0.0, 0.0, -area.sink])).collect();
            // Corners follow the ground, so they are at different heights;
            // `ray_prism` stands the volume on the lowest one. Make it tall
            // enough to clear the highest, or on a slope its top sits under
            // the ground and the ground takes the click.
            let (low, high) = base.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| (lo.min(p[2]), hi.max(p[2])));
            let height = (high - low) + area.extrusion + area.sink;
            let Some(t) = ray_prism(&base, height, origin, direction) else {
                continue;
            };
            if mesh.is_some_and(|mesh| t > mesh) {
                continue;
            }
            let (Ok(zi), Ok(ai)) = (u16::try_from(z.index), u16::try_from(area.index)) else { continue };
            if best.is_none_or(|(nearest, _)| t < nearest) {
                best = Some((t, (zi, ai)));
            }
        }
    }
    best.map(|(_, area)| area)
}

/// Reach / Halo 4 cues: full cues and quick cues with their facing and name.
pub fn draw_cues(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(root) = input.document else { return 0 };
    let mut drawn = 0;
    for (path, key, colour) in [("full cues", "fcue", CUE_COLOUR), ("quick cues", "qcue", QUICK_CUE_COLOUR)] {
        if input.node_hidden(key) {
            continue;
        }
        for cue in block_elements(root, path) {
            let at = p3(cue.read_point3d("position"));
            let f = cue.read_euler2d("facing");
            glyph_diamond(&mut out.lines, at, MARKER_HALF, colour);
            glyph_arrow(&mut out.lines, at, facing(f.yaw, f.pitch), ARROW_LENGTH, colour);
            label(out, add(at, [0.0, 0.0, 0.3]), text_of(cue, "name").unwrap_or_default(), colour, LabelRole::Name, None);
            drawn += 1;
        }
    }
    drawn
}

/// Reach / Halo 4 performances (`thespian`): the origin with its facing, the
/// performance and attraction radii as circles, the name.
pub fn draw_performances(input: &AiInput<'_>, out: &mut OverlayOut) -> usize {
    let Some(root) = input.document else { return 0 };
    if input.node_hidden("prfr") {
        return 0;
    }
    let mut drawn = 0;
    for performance in block_elements(root, "thespian") {
        let at = p3(performance.read_point3d("position"));
        let f = performance.read_euler2d("template facing");
        glyph_diamond(&mut out.lines, at, MARKER_HALF, PERFORMANCE_COLOUR);
        glyph_arrow(&mut out.lines, at, facing(f.yaw, f.pitch), ARROW_LENGTH, PERFORMANCE_COLOUR);
        for radius in [performance.read_real("thespian radius"), performance.read_real("attraction radius")].into_iter().flatten() {
            if radius > 0.0 {
                glyph_circle(&mut out.lines, at, radius, PERFORMANCE_COLOUR);
            }
        }
        label(out, add(at, [0.0, 0.0, 0.3]), text_of(performance, "name").unwrap_or_default(), PERFORMANCE_COLOUR, LabelRole::Name, None);
        drawn += 1;
    }
    drawn
}
