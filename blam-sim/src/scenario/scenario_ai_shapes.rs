//! The scenario's AI shapes beyond the subject table
//! ([`crate::scenario::scenario_subjects`]): zones with their areas and
//! firing positions grouped, area outlines, every user hint by kind, and
//! squad patrol waypoints. No Ares counterpart as a file: an editor's
//! overlays draw these (Ares `ai_render_user_hints`,
//! `ai/ai_hint_definitions.cpp`), and nothing here simulates AI.
//!
//! Every block and field is named by its schema name and resolved through
//! the tag's own layout; options and flags are tested by their names.
//!
//! Where the blocks live:
//!
//! - zones (`zones/firing positions`, `zones/areas`): Halo 2 on, the
//!   scenario root. The AI resource (`scenario_ai_resource`) is not in the
//!   engine's resource table ([`crate::scenario::scenario_resources`]), so
//!   the root is what the level loads, as the subject table reads it.
//! - user hints: Halo 2 `ai pathfinding data[i]/user-placed hints[0]`, one
//!   pathfinding element per BSP; Halo 3 on `ai user hint data[0]` (Ares
//!   `global_scenario_get()->ai_user_hints`, element 0); Halo 4 also the
//!   `pathfinding` tag's `hints[]` ([`read_ai_shapes_merged`]).
//! - a jump hint's `geometry index` names a `parallelogram geometry`
//!   element, a climb hint's and a giant rail's a `line segment geometry`
//!   element (the definitions' block-index targets, checked by the tests;
//!   Ares `user_hint_render_jump`, `render_giant_rail_hints`).
//!
//! Points are as stored: world space when the point has no reference frame
//! (Ares `c_ai_point3d`, `ai_point_get_position`). A reference frame's
//! object transform is not resolved here.

use std::collections::BTreeMap;

use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::{TagBlock, TagFieldData, TagStruct};

use crate::scenario::scenario::{MergeLog, MergeSource, PlacementSource, ScenarioError, tag_ref};
use blam_tags::game::GameFamily;
use crate::tag_files::BackendTags;

// ---------------------------------------------------------------------------
// Types

/// A point as the tag stores it: world space when `reference_frame` is
/// `None`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AiPoint {
    pub position: RealPoint3d,
    /// The point's `reference frame` (a scenario `reference frames`
    /// index), when set.
    pub reference_frame: Option<u16>,
    /// The point's `structure bsp`, when the layout stores one.
    pub bsp: Option<u16>,
}

impl AiPoint {
    pub fn world(position: RealPoint3d) -> AiPoint {
        AiPoint { position, reference_frame: None, bsp: None }
    }
}

/// Every AI shape of a scenario.
#[derive(Debug, Clone)]
pub struct AiShapes {
    pub game: GameId,
    /// Halo 2 on (`zones`). Halo CE has none: its AI is encounters (the
    /// subject table's rows).
    pub zones: Vec<AiZone>,
    pub hints: Vec<AiHint>,
    /// ODST on (`squad patrols`).
    pub patrols: Vec<AiPatrol>,
    /// The tags read beside the root ([`read_ai_shapes_merged`]); empty for
    /// [`read_ai_shapes`].
    pub merges: MergeLog,
    /// A block the tag's own layout lacks (an older layout): no elements,
    /// informational. `path` is from the tag root.
    pub absent_in_layout: Vec<String>,
    /// A field a present element should have and does not, or that holds
    /// another type: a genuine miss.
    pub unresolved: Vec<String>,
}

impl AiShapes {
    fn new(game: GameId) -> AiShapes {
        AiShapes { game, zones: Vec::new(), hints: Vec::new(), patrols: Vec::new(), merges: MergeLog::default(), absent_in_layout: Vec::new(), unresolved: Vec::new() }
    }

    /// No zone, area, firing position, hint or patrol.
    pub fn is_empty(&self) -> bool {
        let c = self.counts();
        c.zones == 0 && c.areas == 0 && c.firing_positions == 0 && c.hints.is_empty() && c.patrols == 0
    }

    pub fn counts(&self) -> AiShapeCounts {
        let mut c = AiShapeCounts { zones: self.zones.len(), patrols: self.patrols.len(), ..Default::default() };
        for z in &self.zones {
            c.areas += z.areas.len();
            c.area_polygons += z.areas.iter().filter(|a| !a.polygon.is_empty()).count();
            c.firing_positions += z.firing_positions.len();
        }
        for h in &self.hints {
            *c.hints.entry(h.kind).or_default() += 1;
        }
        c.waypoints = self.patrols.iter().flat_map(|p| &p.transitions).map(|t| t.waypoints.len()).sum();
        c
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AiShapeCounts {
    pub zones: usize,
    pub areas: usize,
    /// Areas with an outline (ODST on).
    pub area_polygons: usize,
    pub firing_positions: usize,
    pub hints: BTreeMap<HintKind, usize>,
    pub patrols: usize,
    pub waypoints: usize,
}

#[derive(Debug, Clone, Default)]
pub struct AiZone {
    pub source: PlacementSource,
    pub index: u32,
    pub name: String,
    /// `manual bsp` when the `manual bsp index` flag is set.
    pub manual_bsp: Option<u16>,
    pub firing_positions: Vec<AiFiringPosition>,
    pub areas: Vec<AiArea>,
}

#[derive(Debug, Clone, Default)]
pub struct AiFiringPosition {
    /// Index in the zone's `firing positions`.
    pub index: u32,
    /// `position (local)` with its `reference frame`.
    pub point: AiPoint,
    /// Index into the zone's `areas`.
    pub area: Option<u16>,
}

/// Sapien's area kinds (Reach on: "render ground / vehicle / aerial
/// areas"). Sapien's own rule is not read: see [`AiArea::kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum AreaKind {
    #[default]
    Ground,
    Vehicle,
    Aerial,
}

#[derive(Debug, Clone, Default)]
pub struct AiArea {
    pub index: u32,
    pub name: String,
    /// Vehicle: `area flags` "vehicle area"; Aerial: `flags` "airborne" or
    /// a `preset` of airborne, dogfight, dropship or orbital; else Ground.
    /// \[U\] Sapien's own classification.
    pub kind: AreaKind,
    /// `area flags` "vehicle area".
    pub vehicle: bool,
    /// ODST on: the area's `points` (its outline); empty in Halo 2 and 3.
    pub polygon: Vec<AiPoint>,
    /// ODST on (0 when the layout has none).
    pub extrusion: f32,
    pub sink: f32,
    /// Indices into the zone's firing positions whose `area` is this one.
    pub firing_positions: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HintKind {
    /// Halo 2 `point geometry`.
    Point,
    /// Halo 2 `ray geometry`.
    Ray,
    LineSegment,
    Parallelogram,
    /// Halo 2 `polygon geometry`.
    Polygon,
    Jump,
    Climb,
    Well,
    Flight,
    CookieCutter,
    GiantSector,
    GiantRail,
    FloodSector,
    VolumeAvoidance,
    Spline,
    /// Halo 4 `navmesh areas`.
    NavmeshArea,
}

#[derive(Debug, Clone)]
pub struct AiHint {
    pub kind: HintKind,
    pub source: PlacementSource,
    /// Index in its own block.
    pub index: u32,
    /// Halo 2: the `ai pathfinding data` element (one per BSP) the hint
    /// sits in. Reach on: a volume avoidance or spline hint's `bsp`.
    pub structure: Option<u16>,
    /// `Flags`/`flags` "bidirectional".
    pub bidirectional: bool,
    /// A cookie cutter's or spline's `name`.
    pub name: Option<String>,
    pub shape: HintShape,
}

#[derive(Debug, Clone)]
pub enum HintShape {
    Point(AiPoint),
    Ray { origin: AiPoint, vector: RealVector3d },
    /// Line segment (two points), well, flight, spline control points;
    /// sector hints and closed geometry are `closed`.
    Polyline { points: Vec<AiPoint>, closed: bool },
    /// A parallelogram, or a jump hint's parallelogram.
    Parallelogram([AiPoint; 4]),
    /// Halo 3 / ODST cookie cutter box: the box spans `0..extents` from the
    /// corner along forward, left (up × forward) and up, as a trigger volume.
    Box { corner: RealPoint3d, forward: RealVector3d, up: RealVector3d, extents: RealPoint3d },
    /// An outline extruded up by `height` and down by `sink`: Reach / Halo 4
    /// cookie cutters (`z height`, `z sink`), Halo 4 navmesh areas; ODST
    /// sector cookie cutters (`sector points`, `z sink`), whose height is
    /// \[U\] (`None`).
    Prism { points: Vec<AiPoint>, height: Option<f32>, sink: f32 },
    Sphere { center: RealPoint3d, radius: f32 },
    Pill { center: RealPoint3d, radius: f32, facing: RealVector3d, height: f32 },
    /// A geometry index out of range (or NONE).
    Unresolved { geometry_index: Option<u16> },
}

#[derive(Debug, Clone, Default)]
pub struct AiPatrol {
    pub index: u32,
    pub name: String,
    pub transitions: Vec<AiPatrolTransition>,
}

#[derive(Debug, Clone, Default)]
pub struct AiPatrolTransition {
    /// Indices into the patrol's `points` (which carry no position: each
    /// names an objective).
    pub point1: Option<u16>,
    pub point2: Option<u16>,
    pub waypoints: Vec<AiPoint>,
}

// ---------------------------------------------------------------------------
// The blocks, per game

const H2: &[GameId] = &[GameId::Halo2];
const H3_ON: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const H2_ON: &[GameId] = &[GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const OD_ON: &[GameId] = &[GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const R_ON: &[GameId] = &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
const H4: &[GameId] = &[GameId::Halo4, GameId::Halo2Amp];

/// The user hint blocks: `(block in the hint data element, kind, games)`.
/// Halo 2's are under `user-placed hints[0]`, the rest under `ai user hint
/// data[0]`.
pub const HINT_BLOCKS: &[(&str, HintKind, &[GameId])] = &[
    ("point geometry", HintKind::Point, H2),
    ("ray geometry", HintKind::Ray, H2),
    ("line segment geometry", HintKind::LineSegment, H2_ON),
    ("parallelogram geometry", HintKind::Parallelogram, H2_ON),
    ("polygon geometry", HintKind::Polygon, H2),
    ("jump hints", HintKind::Jump, H2_ON),
    ("climb hints", HintKind::Climb, H2_ON),
    ("well hints", HintKind::Well, H2_ON),
    ("flight hints", HintKind::Flight, H2_ON),
    ("volume avoidance hints", HintKind::VolumeAvoidance, R_ON),
    ("spline hints", HintKind::Spline, R_ON),
    ("cookie cutters", HintKind::CookieCutter, H3_ON),
    ("navmesh areas", HintKind::NavmeshArea, H4),
    ("giant hints", HintKind::GiantSector, H3_ON),
    ("flood hints", HintKind::FloodSector, H3_ON),
];

/// The geometry block a hint's `geometry index` names (the definitions'
/// block-index targets).
pub const GEOMETRY_TARGETS: &[(&str, &str)] =
    &[("jump hints", "parallelogram geometry"), ("climb hints", "line segment geometry"), ("giant hints/giant rail hints", "line segment geometry")];

fn in_game(games: &[GameId], game: GameId) -> bool {
    games.contains(&game)
}

// ---------------------------------------------------------------------------
// Reading

/// The scenario tag's own blocks (the document: unsaved edits included).
pub fn read_ai_shapes(root: TagStruct<'_>, game: GameId) -> AiShapes {
    let mut out = AiShapes::new(game);
    let mut r = Notes::default();
    read_root(root, game, PlacementSource::Scenario, &mut out, &mut r);
    out.absent_in_layout = r.absent;
    out.unresolved = r.unresolved;
    out
}

/// The level as the engine merges it: Halo 4's child scenarios appended
/// (their zones and hints keep their own tag's indices; `source` says
/// which tag) and Halo 4's `ai pathfinding data` (`pathfinding`) tag's
/// `hints[]`. The other games: the same as [`read_ai_shapes`].
pub fn read_ai_shapes_merged(p: &BackendTags, path: &str) -> Result<AiShapes, ScenarioError> {
    let game = p.game();
    let family = game.family().ok_or(ScenarioError::UnsupportedGame(game))?;
    let root_tag = p.read_tag_shared("scenario", path)?;
    let root = root_tag.root();
    let mut out = AiShapes::new(game);
    let mut r = Notes::default();
    read_root(root, game, PlacementSource::Scenario, &mut out, &mut r);
    if family == GameFamily::Halo4 {
        let mut merges = MergeLog::default();
        let children = crate::scenario::scenario_children_halo4::load_children(p, root, &mut merges);
        for (tag, source) in &children {
            read_root(tag.root(), game, *source, &mut out, &mut r);
        }
        if let Some(pf) = root.field("ai pathfinding data").and_then(|f| f.value()).and_then(tag_ref_of) {
            match p.read_reference_shared(&pf) {
                Ok(tag) => {
                    let source = PlacementSource::Merged(merges.sources.len() as u16);
                    merges.sources.push(MergeSource { group: crate::tag_files::reference_group_name(&pf).to_owned(), path: pf.path.clone(), blocks: Vec::new() });
                    out.hints.extend(read_pathfinding_tag_hints(tag.root(), game, source, &mut r));
                }
                Err(e) => merges.missing.push((crate::tag_files::reference_group_name(&pf).to_owned(), pf.path, e.to_string())),
            }
        }
        out.merges = merges;
    }
    out.absent_in_layout = r.absent;
    out.unresolved = r.unresolved;
    Ok(out)
}

/// The hints of a Halo 4 `pathfinding` tag (`hints[]`).
pub(crate) fn read_pathfinding_tag_hints(pfnd_root: TagStruct<'_>, game: GameId, source: PlacementSource, r: &mut Notes) -> Vec<AiHint> {
    let mut out = Vec::new();
    if let Some(hints) = r.block(pfnd_root, "hints", "hints") {
        for (i, data) in hints.iter().enumerate() {
            read_hint_data(data, game, source, None, &format!("hints[{i}]"), &mut out, r);
        }
    }
    out
}

fn read_root(root: TagStruct<'_>, game: GameId, source: PlacementSource, out: &mut AiShapes, r: &mut Notes) {
    if !in_game(H2_ON, game) {
        return;
    }
    if let Some(zones) = r.block(root, "zones", "zones") {
        for (zi, z) in zones.iter().enumerate() {
            out.zones.push(read_zone(z, zi as u32, source, r));
        }
    }
    if game == GameId::Halo2 {
        if let Some(pf) = r.block(root, "ai pathfinding data", "ai pathfinding data") {
            for (bi, e) in pf.iter().enumerate() {
                let Some(hints) = r.block(e, "user-placed hints", "ai pathfinding data/user-placed hints") else { continue };
                for data in hints.iter() {
                    read_hint_data(data, game, source, Some(bi as u16), "ai pathfinding data/user-placed hints", &mut out.hints, r);
                }
            }
        }
    } else if let Some(hints) = r.block(root, "ai user hint data", "ai user hint data") {
        // The engine reads element 0 (Ares `ai_render_user_hints`).
        if let Some(data) = hints.element(0) {
            read_hint_data(data, game, source, None, "ai user hint data", &mut out.hints, r);
        }
    }
    if in_game(OD_ON, game)
        && let Some(patrols) = r.block(root, "squad patrols", "squad patrols")
    {
        for (pi, p) in patrols.iter().enumerate() {
            out.patrols.push(read_patrol(p, pi as u32, r));
        }
    }
}

fn read_zone(z: TagStruct<'_>, index: u32, source: PlacementSource, r: &mut Notes) -> AiZone {
    let name = r.text(z, "name", "zones/name").unwrap_or_default();
    let manual = z.field("flags").and_then(|f| f.flag("manual bsp index")).is_some_and(|f| f.is_set());
    let manual_bsp = if manual { r.index(z, "manual bsp", "zones/manual bsp") } else { None };
    let mut zone = AiZone { source, index, name, manual_bsp, ..Default::default() };
    if let Some(fps) = r.block(z, "firing positions", "zones/firing positions") {
        for (i, f) in fps.iter().enumerate() {
            let point = r.point(f, "position (local)", "zones/firing positions/position (local)");
            let area = r.index(f, "area", "zones/firing positions/area");
            zone.firing_positions.push(AiFiringPosition { index: i as u32, point, area });
        }
    }
    if let Some(areas) = r.block(z, "areas", "zones/areas") {
        for (i, a) in areas.iter().enumerate() {
            let flag = |field: &str, name: &str| a.field(field).and_then(|f| f.flag(name)).is_some_and(|f| f.is_set());
            let vehicle = flag("area flags", "vehicle area");
            let airborne_preset = a.field("preset").is_some_and(|f| ["airborne", "dogfight", "dropship", "orbital"].iter().any(|o| f.enum_is(o)));
            let kind = if vehicle {
                AreaKind::Vehicle
            } else if flag("flags", "airborne") || airborne_preset {
                AreaKind::Aerial
            } else {
                AreaKind::Ground
            };
            // ODST on: the outline and its extrusion. Older games have none.
            let polygon = match a.field("points").and_then(|f| f.as_block()) {
                Some(points) => points.iter().map(|p| r.point(p, "point", "zones/areas/points/point")).collect(),
                None => Vec::new(),
            };
            let real = |name: &str| a.read_real(name).unwrap_or(0.0);
            let firing_positions = zone.firing_positions.iter().filter(|f| f.area == Some(i as u16)).map(|f| f.index).collect();
            zone.areas.push(AiArea {
                index: i as u32,
                name: r.text(a, "name", "zones/areas/name").unwrap_or_default(),
                kind,
                vehicle,
                polygon,
                extrusion: real("extrusion"),
                sink: real("sink"),
                firing_positions,
            });
        }
    }
    zone
}

fn read_patrol(p: TagStruct<'_>, index: u32, r: &mut Notes) -> AiPatrol {
    let mut patrol = AiPatrol { index, name: r.text(p, "name", "squad patrols/name").unwrap_or_default(), ..Default::default() };
    if let Some(transitions) = r.block(p, "transitions", "squad patrols/transitions") {
        for t in transitions.iter() {
            let waypoints = match r.block(t, "waypoints", "squad patrols/transitions/waypoints") {
                Some(w) => w.iter().map(|w| r.point(w, "position", "squad patrols/transitions/waypoints/position")).collect(),
                None => Vec::new(),
            };
            patrol.transitions.push(AiPatrolTransition {
                point1: r.index(t, "point1", "squad patrols/transitions/point1"),
                point2: r.index(t, "point2", "squad patrols/transitions/point2"),
                waypoints,
            });
        }
    }
    patrol
}

/// One user hint data element (`ai user hint data[0]`, Halo 2 `user-placed
/// hints[0]`, Halo 4 `hints[i]`).
fn read_hint_data(data: TagStruct<'_>, game: GameId, source: PlacementSource, structure: Option<u16>, at: &str, out: &mut Vec<AiHint>, r: &mut Notes) {
    let path = |block: &str| format!("{at}/{block}");
    // Geometry the jump, climb and rail hints index.
    let mut lines: Vec<Vec<AiPoint>> = Vec::new();
    let mut parallelograms: Vec<[AiPoint; 4]> = Vec::new();
    for &(block, kind, games) in HINT_BLOCKS {
        if !in_game(games, game) {
            continue;
        }
        let Some(elements) = r.block(data, block, &path(block)) else { continue };
        let push = |out: &mut Vec<AiHint>, kind: HintKind, index: usize, bidirectional: bool, name: Option<String>, structure: Option<u16>, shape: HintShape| {
            out.push(AiHint { kind, source, index: index as u32, structure, bidirectional, name, shape });
        };
        for (i, e) in elements.iter().enumerate() {
            let p = |field: &str| format!("{at}/{block}/{field}");
            let bidirectional = bidirectional(e);
            match kind {
                HintKind::Point => {
                    let pt = r.point(e, "Point", &p("Point"));
                    push(out, kind, i, bidirectional, None, structure, HintShape::Point(pt));
                }
                HintKind::Ray => {
                    let origin = r.point(e, "Point", &p("Point"));
                    let vector = r.vector(e, "Vector", &p("Vector"));
                    push(out, kind, i, bidirectional, None, structure, HintShape::Ray { origin, vector });
                }
                HintKind::LineSegment => {
                    let points = vec![r.point(e, "Point 0", &p("Point 0")), r.point(e, "Point 1", &p("Point 1"))];
                    lines.push(points.clone());
                    push(out, kind, i, bidirectional, None, structure, HintShape::Polyline { points, closed: closed(e) });
                }
                HintKind::Parallelogram => {
                    let quad = [0, 1, 2, 3].map(|k| r.point(e, &format!("Point {k}"), &p(&format!("Point {k}"))));
                    parallelograms.push(quad);
                    push(out, kind, i, bidirectional, None, structure, HintShape::Parallelogram(quad));
                }
                HintKind::Polygon => {
                    let points = r.points(e, "Points", "Point", &p("Points"));
                    push(out, kind, i, bidirectional, None, structure, HintShape::Polyline { points, closed: true });
                }
                HintKind::Jump => {
                    let g = r.index(e, "geometry index", &p("geometry index"));
                    let shape = match g.and_then(|g| parallelograms.get(g as usize)) {
                        Some(q) => HintShape::Parallelogram(*q),
                        None => HintShape::Unresolved { geometry_index: g },
                    };
                    push(out, kind, i, bidirectional, None, structure, shape);
                }
                HintKind::Climb => {
                    let g = r.index(e, "geometry index", &p("geometry index"));
                    let shape = line_shape(&lines, g);
                    push(out, kind, i, bidirectional, None, structure, shape);
                }
                HintKind::Well => {
                    let points = r.points(e, "points", "point", &p("points"));
                    push(out, kind, i, bidirectional, None, structure, HintShape::Polyline { points, closed: false });
                }
                HintKind::Flight => {
                    let points = r.points(e, "points", "point", &p("points"));
                    push(out, kind, i, bidirectional, None, structure, HintShape::Polyline { points, closed: false });
                }
                HintKind::VolumeAvoidance => {
                    let center = r.point(e, "origin", &p("origin")).position;
                    let radius = r.real(e, "radius", &p("radius"));
                    let bsp = r.index(e, "bsp", &p("bsp"));
                    let shape = if e.field("type").is_some_and(|f| f.enum_is("pill")) {
                        HintShape::Pill { center, radius, facing: r.vector(e, "facing vector", &p("facing vector")), height: r.real(e, "height", &p("height")) }
                    } else {
                        HintShape::Sphere { center, radius }
                    };
                    push(out, kind, i, bidirectional, None, bsp, shape);
                }
                HintKind::Spline => {
                    let points = r.points(e, "control points", "point", &p("control points"));
                    let bsp = r.index(e, "bsp", &p("bsp"));
                    let name = r.text(e, "name", &p("name"));
                    push(out, kind, i, bidirectional, name, bsp, HintShape::Polyline { points, closed: false });
                }
                HintKind::CookieCutter => {
                    let name = e.field("name").and_then(|f| f.value()).and_then(text).filter(|s| !s.is_empty());
                    let shape = cookie_cutter(e, &p(""), r);
                    push(out, kind, i, bidirectional, name, structure, shape);
                }
                HintKind::NavmeshArea => {
                    let points = r.points(e, "points", "point", &p("points"));
                    let shape = HintShape::Prism { points, height: Some(r.real(e, "z height", &p("z height"))), sink: r.real(e, "z sink", &p("z sink")) };
                    push(out, kind, i, bidirectional, None, structure, shape);
                }
                HintKind::GiantSector => {
                    // `giant hints[i]`: sector hints, then rails over line segments.
                    if let Some(sectors) = r.block(e, "giant sector hints", &p("giant sector hints")) {
                        for (k, s) in sectors.iter().enumerate() {
                            let points = r.points(s, "points", "point", &p("giant sector hints/points"));
                            push(out, HintKind::GiantSector, k, false, None, structure, HintShape::Polyline { points, closed: true });
                        }
                    }
                    if let Some(rails) = r.block(e, "giant rail hints", &p("giant rail hints")) {
                        for (k, rail) in rails.iter().enumerate() {
                            let g = r.index(rail, "geometry index", &p("giant rail hints/geometry index"));
                            push(out, HintKind::GiantRail, k, false, None, structure, line_shape(&lines, g));
                        }
                    }
                }
                HintKind::FloodSector => {
                    if let Some(sectors) = r.block(e, "flood sector hints", &p("flood sector hints")) {
                        for (k, s) in sectors.iter().enumerate() {
                            let points = r.points(s, "points", "point", &p("flood sector hints/points"));
                            push(out, HintKind::FloodSector, k, false, None, structure, HintShape::Polyline { points, closed: true });
                        }
                    }
                }
                HintKind::GiantRail => {}
            }
        }
    }
}

fn line_shape(lines: &[Vec<AiPoint>], g: Option<u16>) -> HintShape {
    match g.and_then(|g| lines.get(g as usize)) {
        Some(points) => HintShape::Polyline { points: points.clone(), closed: false },
        None => HintShape::Unresolved { geometry_index: g },
    }
}

/// A cookie cutter: Halo 3 a box; ODST a box or, `type` sector, its sector
/// points; Reach on an outline with `z height` / `z sink`.
fn cookie_cutter(e: TagStruct<'_>, at: &str, r: &mut Notes) -> HintShape {
    let at = at.trim_end_matches('/');
    let p = |field: &str| format!("{at}/{field}");
    if e.field("z height").is_some() {
        let points = r.points(e, "points", "point", &p("points"));
        return HintShape::Prism { points, height: Some(r.real(e, "z height", &p("z height"))), sink: r.real(e, "z sink", &p("z sink")) };
    }
    if e.field("type").is_some_and(|f| f.enum_is("sector")) {
        let points = r.points(e, "sector points", "position", &p("sector points"));
        return HintShape::Prism { points, height: None, sink: r.real(e, "z sink", &p("z sink")) };
    }
    HintShape::Box {
        corner: r.point(e, "position", &p("position")).position,
        forward: r.vector(e, "forward", &p("forward")),
        up: r.vector(e, "up", &p("up")),
        extents: r.point(e, "extents", &p("extents")).position,
    }
}

fn bidirectional(e: TagStruct<'_>) -> bool {
    ["Flags", "flags"].iter().any(|n| e.field(n).and_then(|f| f.flag("bidirectional")).is_some_and(|f| f.is_set()))
}

fn closed(e: TagStruct<'_>) -> bool {
    ["Flags", "flags"].iter().any(|n| e.field(n).and_then(|f| f.flag("closed")).is_some_and(|f| f.is_set()))
}

// ---------------------------------------------------------------------------
// Field access with the misses kept

/// Misses while reading: absent blocks (older layouts) and genuine misses.
#[derive(Debug, Default)]
pub(crate) struct Notes {
    pub(crate) absent: Vec<String>,
    pub(crate) unresolved: Vec<String>,
}

fn note(list: &mut Vec<String>, path: &str) {
    if !list.iter().any(|m| m == path) {
        list.push(path.to_owned());
    }
}

impl Notes {
    /// The block `name` of `e`, noted as absent (by `path`) when the layout
    /// lacks it.
    pub(crate) fn block<'a>(&mut self, e: TagStruct<'a>, name: &str, path: &str) -> Option<TagBlock<'a>> {
        let b = e.field(name).and_then(|f| f.as_block());
        if b.is_none() {
            note(&mut self.absent, path);
        }
        b
    }

    fn miss(&mut self, path: &str) {
        note(&mut self.unresolved, path);
    }

    /// A point field and the `reference frame…` / `structure bsp…` fields
    /// that follow it (every layout keeps them right after the point; Halo 2
    /// names several `reference frame`).
    pub(crate) fn point(&mut self, e: TagStruct<'_>, name: &str, path: &str) -> AiPoint {
        let fields: Vec<_> = e.fields().collect();
        let Some(at) = fields.iter().position(|f| f.clean_name() == name) else {
            self.miss(path);
            return AiPoint::default();
        };
        let position = match fields[at].value() {
            Some(TagFieldData::RealPoint3d(p)) => p,
            Some(TagFieldData::RealVector3d(v)) => RealPoint3d { x: v.i, y: v.j, z: v.k },
            _ => {
                self.miss(path);
                RealPoint3d::default()
            }
        };
        let mut point = AiPoint::world(position);
        for f in &fields[at + 1..] {
            let n = f.clean_name();
            let v = f.value().as_ref().and_then(int).and_then(|v| u16::try_from(v).ok());
            if n.starts_with("reference frame") {
                point.reference_frame = v;
            } else if n.starts_with("structure bsp") {
                point.bsp = v;
            } else {
                break;
            }
        }
        point
    }

    /// The points of the block `block`, each at `field`.
    pub(crate) fn points(&mut self, e: TagStruct<'_>, block: &str, field: &str, path: &str) -> Vec<AiPoint> {
        match e.field(block).and_then(|f| f.as_block()) {
            Some(b) => b.iter().map(|p| self.point(p, field, &format!("{path}/{field}"))).collect(),
            None => {
                self.miss(path);
                Vec::new()
            }
        }
    }

    pub(crate) fn vector(&mut self, e: TagStruct<'_>, name: &str, path: &str) -> RealVector3d {
        match e.field(name).and_then(|f| f.value()) {
            Some(TagFieldData::RealVector3d(v)) => v,
            Some(TagFieldData::RealPoint3d(p)) => RealVector3d { i: p.x, j: p.y, k: p.z },
            _ => {
                self.miss(path);
                RealVector3d::default()
            }
        }
    }

    pub(crate) fn real(&mut self, e: TagStruct<'_>, name: &str, path: &str) -> f32 {
        match e.read_real(name) {
            Some(x) => x,
            None => {
                self.miss(path);
                0.0
            }
        }
    }

    /// A block index or integer field; NONE (negative) is `None`.
    pub(crate) fn index(&mut self, e: TagStruct<'_>, name: &str, path: &str) -> Option<u16> {
        match e.field(name).and_then(|f| f.value()).as_ref().and_then(int) {
            Some(v) => u16::try_from(v).ok(),
            None => {
                self.miss(path);
                None
            }
        }
    }

    pub(crate) fn text(&mut self, e: TagStruct<'_>, name: &str, path: &str) -> Option<String> {
        match e.field(name).and_then(|f| f.value()) {
            Some(v) => text(v),
            None => {
                self.miss(path);
                None
            }
        }
    }
}

fn int(v: &TagFieldData) -> Option<i64> {
    match *v {
        TagFieldData::CharInteger(x) | TagFieldData::CharBlockIndex(x) | TagFieldData::CustomCharBlockIndex(x) => Some(i64::from(x)),
        TagFieldData::ShortInteger(x) | TagFieldData::ShortBlockIndex(x) | TagFieldData::CustomShortBlockIndex(x) => Some(i64::from(x)),
        TagFieldData::LongInteger(x) | TagFieldData::LongBlockIndex(x) | TagFieldData::CustomLongBlockIndex(x) => Some(i64::from(x)),
        _ => None,
    }
}

fn text(v: TagFieldData) -> Option<String> {
    match v {
        TagFieldData::String(s) | TagFieldData::LongString(s) => Some(s),
        TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => Some(s.string),
        _ => None,
    }
}

fn tag_ref_of(v: TagFieldData) -> Option<blam_tags_definitions::runtime::TagReference> {
    let TagFieldData::TagReference(r) = v else { return None };
    let (group, path) = r.group_tag_and_name?;
    tag_ref(&blam_tags_definitions::runtime::TagReference { group: Some(group), path })
}

// ---------------------------------------------------------------- document readers the AI debug draw uses

use blam_tags::TagField;

fn p3(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// A text field (string, long string or string id); `None` when empty.
pub fn field_text(field: TagField<'_>) -> Option<String> {
    match field.value()? {
        TagFieldData::String(text) | TagFieldData::LongString(text) => Some(text),
        TagFieldData::StringId(id) | TagFieldData::OldStringId(id) => Some(id.string),
        _ => None,
    }
    .filter(|text| !text.is_empty())
}

pub fn text_of(element: TagStruct<'_>, name: &str) -> Option<String> {
    element.field(name).and_then(field_text)
}

/// A block's elements under `root`, or none.
pub fn block_elements<'a>(root: TagStruct<'a>, path: &str) -> Vec<TagStruct<'a>> {
    root.field_path(path).and_then(|field| field.as_block()).map(|block| block.iter().collect()).unwrap_or_default()
}

/// The document's script point sets: per set, its points' positions.
pub fn point_set_positions(root: TagStruct<'_>) -> Vec<Vec<[f32; 3]>> {
    let Some(data) = root.field("scripting data").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return Vec::new() };
    block_elements(data, "point sets")
        .into_iter()
        .map(|set| block_elements(set, "points").into_iter().map(|p| p3(p.read_point3d("position"))).collect())
        .collect()
}

/// One patrol: its owner's position (if it has one), the points in order,
/// closed for a `loop` patrol.
#[derive(Debug, Clone, PartialEq)]
pub struct PatrolPath {
    pub origin: Option<[f32; 3]>,
    pub points: Vec<[f32; 3]>,
    pub closed: bool,
}

fn patrol_of(owner: TagStruct<'_>, sets: &[Vec<[f32; 3]>], origin: Option<[f32; 3]>) -> Option<PatrolPath> {
    let set = owner.read_block_index("point set");
    let set = sets.get(usize::try_from(set).ok()?)?;
    let points: Vec<[f32; 3]> =
        block_elements(owner, "points").into_iter().filter_map(|p| usize::try_from(p.read_block_index("point")).ok()).filter_map(|i| set.get(i).copied()).collect();
    if points.is_empty() {
        return None;
    }
    let closed = owner.read_enum_name("patrol mode").as_deref() == Some("loop");
    Some(PatrolPath { origin, points, closed })
}

/// Every patrol in the document, with the node key that lists its points:
/// Halo 3 fire teams and their starting locations, ODST on cells and spawn
/// points.
pub fn patrol_paths(root: TagStruct<'_>, game: GameId) -> Vec<(&'static str, PatrolPath)> {
    let sets = point_set_positions(root);
    let mut out = Vec::new();
    for squad in block_elements(root, "squads") {
        if game == GameId::Halo3 {
            for team in block_elements(squad, "fire-teams") {
                out.extend(patrol_of(team, &sets, None).map(|p| ("ftpp", p)));
                for location in block_elements(team, "starting locations") {
                    out.extend(patrol_of(location, &sets, Some(p3(location.read_point3d("position")))).map(|p| ("ftpp", p)));
                }
            }
        } else {
            for cell in block_elements(squad, "designer/cells") {
                out.extend(patrol_of(cell, &sets, None).map(|p| ("ftpp", p)));
            }
            for spawn in block_elements(squad, "spawn points") {
                out.extend(patrol_of(spawn, &sets, Some(p3(spawn.read_point3d("position")))).map(|p| ("sppp", p)));
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::{Path, PathBuf};

    use blam_tags::test_kits::{definition, definitions_root, kit_tags};
    use blam_tags::{TagFieldDefinition, TagFile, TagStructDefinition, clean_field_name};

    use super::*;
    use crate::tag_files::BackendTags;

    const GAMES: [GameId; 7] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    pub(crate) const KITS: [(&str, GameId); 7] = [
        ("BLAM_TEST_HCEEK", GameId::HaloCe),
        ("BLAM_TEST_H2EK", GameId::Halo2),
        ("BLAM_TEST_H3EK", GameId::Halo3),
        (blam_tags::test_kits::ODST_KIT, GameId::Halo3Odst),
        ("BLAM_TEST_HREK", GameId::HaloReach),
        ("BLAM_TEST_H4EK", GameId::Halo4),
        ("BLAM_TEST_H2AMPEK", GameId::Halo2Amp),
    ];

    fn schema(game: GameId, group: &str) -> Option<TagFile> {
        let path = definition(&format!("{}/{group}.json", game.as_str()));
        path.exists().then(|| TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    }

    pub(crate) fn kit(var: &str, game: GameId) -> Option<BackendTags> {
        kit_tags(var).map(|tags| BackendTags::kit_folder(game, tags, definitions_root()))
    }

    /// Every `.scenario` under `dir`, as tag paths (`\`, no extension).
    pub(crate) fn scenarios(tags: &Path) -> Vec<String> {
        fn visit(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(&path, out);
                } else if path.extension().is_some_and(|e| e == "scenario") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        visit(tags, &mut files);
        let mut out: Vec<String> = files
            .iter()
            .filter_map(|f| f.strip_prefix(tags).ok())
            .map(|r| r.with_extension("").components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\\"))
            .collect();
        out.sort();
        out
    }

    fn def_field<'a>(root: TagStructDefinition<'a>, path: &str) -> Option<TagFieldDefinition<'a>> {
        let mut at = root;
        let mut segments = path.split('/').peekable();
        while let Some(segment) = segments.next() {
            let last = segments.peek().is_none();
            let field = at.fields().find(|f| clean_field_name(f.name()) == segment && (last || f.as_block().is_some()))?;
            if last {
                return Some(field);
            }
            at = field.as_block()?.struct_definition();
        }
        None
    }

    /// The hint data element's definition: Halo 2 `ai pathfinding
    /// data/user-placed hints`, later `ai user hint data`.
    fn hint_data(game: GameId, root: TagStructDefinition<'_>) -> Option<TagStructDefinition<'_>> {
        let path = if game == GameId::Halo2 { "ai pathfinding data/user-placed hints" } else { "ai user hint data" };
        Some(def_field(root, path)?.as_block()?.struct_definition())
    }

    /// The hint blocks a game's definitions have, and the jump / climb /
    /// rail geometry targets, are the reader's tables.
    #[test]
    fn hint_blocks_and_geometry_targets_follow_the_definitions() {
        let mut failures = Vec::new();
        for game in GAMES {
            let tag = schema(game, "scenario").expect("scenario.json");
            let root = tag.definitions().root_struct();
            let Some(data) = hint_data(game, root) else {
                assert_eq!(game, GameId::HaloCe, "{}: no hint data block", game.as_str());
                assert!(HINT_BLOCKS.iter().all(|(_, _, g)| !g.contains(&game)));
                continue;
            };
            let mut have = 0;
            for &(block, _, games) in HINT_BLOCKS {
                let present = def_field(data, block).and_then(|f| f.as_block()).is_some();
                if present != games.contains(&game) {
                    failures.push(format!("{} {block}: in definitions {present}, in table {}", game.as_str(), games.contains(&game)));
                }
                have += usize::from(present);
            }
            for &(hint, target) in GEOMETRY_TARGETS {
                let Some(field) = def_field(data, &format!("{hint}/geometry index")) else {
                    if game != GameId::Halo2 || !hint.starts_with("giant") {
                        failures.push(format!("{} {hint}/geometry index missing", game.as_str()));
                    }
                    continue;
                };
                let named = field.block_index_target().map(|b| b.index());
                let block = def_field(data, target).and_then(|f| f.as_block()).map(|b| b.index());
                if named.is_none() || named != block {
                    failures.push(format!("{} {hint}: geometry index names block {named:?}, {target} is {block:?}", game.as_str()));
                }
            }
            for path in ["zones/firing positions/position (local)", "zones/firing positions/area", "zones/areas/area flags"] {
                if def_field(root, path).is_none() {
                    failures.push(format!("{} {path}", game.as_str()));
                }
            }
            eprintln!("{}: {have} hint blocks", game.as_str());
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Controls: Reach's volume avoidance hints are not Halo 3's, and a
    /// misspelt geometry target names no block.
    #[test]
    fn another_games_hint_block_or_a_misspelt_target_fails() {
        let tag = schema(GameId::Halo3, "scenario").expect("halo3 scenario.json");
        let data = hint_data(GameId::Halo3, tag.definitions().root_struct()).expect("hint data");
        assert!(def_field(data, "volume avoidance hints").is_none());
        assert!(def_field(data, "parallelogram geometry").is_some());
        let jump = def_field(data, "jump hints/geometry index").and_then(|f| f.block_index_target()).map(|b| b.index());
        let lines = def_field(data, "line segment geometry").and_then(|f| f.as_block()).map(|b| b.index());
        assert_ne!(jump, lines, "a jump hint's geometry is not a line segment");
        assert!(def_field(data, "parallelogram geometri").is_none());
    }

    /// AI as counted straight from the tag, for the kit test: zones, their
    /// firing positions and areas, and every element under each hint block.
    fn direct_counts(root: TagStruct<'_>, game: GameId) -> (usize, usize, usize, usize) {
        let count = |e: TagStruct<'_>, name: &str| e.field(name).and_then(|f| f.as_block()).map_or(0, |b| b.len());
        let (mut zones, mut fps, mut areas, mut hints) = (0, 0, 0, 0);
        if let Some(z) = root.field("zones").and_then(|f| f.as_block()) {
            zones = z.len();
            for e in z.iter() {
                fps += count(e, "firing positions");
                areas += count(e, "areas");
            }
        }
        let mut data: Vec<TagStruct<'_>> = Vec::new();
        if game == GameId::Halo2 {
            for e in root.field("ai pathfinding data").and_then(|f| f.as_block()).iter().flat_map(|b| b.iter()) {
                data.extend(e.field("user-placed hints").and_then(|f| f.as_block()).iter().flat_map(|b| b.iter()));
            }
        } else {
            data.extend(root.field("ai user hint data").and_then(|f| f.as_block()).and_then(|b| b.element(0)));
        }
        for d in data {
            for f in d.fields() {
                let Some(b) = f.as_block() else { continue };
                // Giant and flood hints hold their hints one level down.
                match &*f.clean_name() {
                    "giant hints" | "flood hints" => {
                        for e in b.iter() {
                            for inner in e.fields() {
                                hints += inner.as_block().map_or(0, |b| b.len());
                            }
                        }
                    }
                    _ => hints += b.len(),
                }
            }
        }
        (zones, fps, areas, hints)
    }

    /// Every kit scenario: the shapes read with nothing unresolved, counts
    /// equal to a direct count; a level with AI reads shapes, **a level
    /// with none reads none**.
    #[test]
    fn every_kit_scenario_reads_its_ai_shapes() {
        let mut failures = Vec::new();
        for (var, game) in KITS {
            let Some(k) = kit(var, game) else {
                eprintln!("{}: {var} unset, skipped", game.as_str());
                continue;
            };
            let paths = scenarios(k.tags());
            let (mut with_ai, mut without) = (0, 0);
            let mut totals = AiShapeCounts::default();
            let mut absent = BTreeMap::<String, usize>::new();
            for path in &paths {
                let Ok(tag) = k.read_tag_shared("scenario", path) else { continue };
                let s = read_ai_shapes(tag.root(), game);
                let c = s.counts();
                let (zones, fps, areas, hints) = direct_counts(tag.root(), game);
                let has_ai = zones + fps + areas + hints > 0 || !s.patrols.is_empty();
                if has_ai {
                    with_ai += 1;
                } else {
                    without += 1;
                }
                if has_ai == s.is_empty() {
                    failures.push(format!("{} {path}: direct AI {has_ai}, shapes empty {}", game.as_str(), s.is_empty()));
                }
                let hint_total: usize = c.hints.values().sum();
                if (c.zones, c.firing_positions, c.areas, hint_total) != (zones, fps, areas, hints) {
                    failures.push(format!(
                        "{} {path}: read (zones, fps, areas, hints) {:?}, direct {:?}",
                        game.as_str(),
                        (c.zones, c.firing_positions, c.areas, hint_total),
                        (zones, fps, areas, hints)
                    ));
                }
                for u in &s.unresolved {
                    failures.push(format!("{} {path}: unresolved {u}", game.as_str()));
                }
                for a in &s.absent_in_layout {
                    *absent.entry(a.clone()).or_default() += 1;
                }
                totals.zones += c.zones;
                totals.areas += c.areas;
                totals.area_polygons += c.area_polygons;
                totals.firing_positions += c.firing_positions;
                totals.patrols += c.patrols;
                totals.waypoints += c.waypoints;
                for (kind, n) in c.hints {
                    *totals.hints.entry(kind).or_default() += n;
                }
                let unresolved_shapes = s.hints.iter().filter(|h| matches!(h.shape, HintShape::Unresolved { .. })).count();
                if unresolved_shapes > 0 {
                    eprintln!("    {path}: {unresolved_shapes} hints with an unresolved geometry index");
                }
            }
            eprintln!(
                "{}: {} scenarios, {with_ai} with AI, {without} without; zones {} areas {} (outlined {}) firing positions {} patrols {} waypoints {}",
                game.as_str(),
                paths.len(),
                totals.zones,
                totals.areas,
                totals.area_polygons,
                totals.firing_positions,
                totals.patrols,
                totals.waypoints
            );
            for (kind, n) in &totals.hints {
                eprintln!("    {kind:?}: {n}");
            }
            for (a, n) in &absent {
                eprintln!("    absent in layout: {a} ({n} tags)");
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// Known levels: 040_voi has AI with areas and hints; guardian (a
    /// multiplayer level) has none and reads none.
    #[test]
    fn known_levels_with_and_without_ai() {
        let Some(k) = kit("BLAM_TEST_H3EK", GameId::Halo3) else {
            eprintln!("BLAM_TEST_H3EK unset, skipped");
            return;
        };
        let voi = read_ai_shapes_merged(&k, "levels\\solo\\040_voi\\040_voi").expect("040_voi");
        let c = voi.counts();
        eprintln!("040_voi: {c:?}");
        assert!(c.zones > 0 && c.firing_positions > 0 && c.areas > 0);
        // Every firing position with an area is listed under that area.
        for z in &voi.zones {
            let listed: usize = z.areas.iter().map(|a| a.firing_positions.len()).sum();
            let with_area = z.firing_positions.iter().filter(|f| f.area.is_some_and(|a| (a as usize) < z.areas.len())).count();
            assert_eq!(listed, with_area, "zone {}", z.name);
        }
        let guardian = read_ai_shapes_merged(&k, "levels\\multi\\guardian\\guardian").expect("guardian");
        eprintln!("guardian: {:?}", guardian.counts());
        assert!(guardian.zones.is_empty());
    }

    /// Halo 4: the merged read adds the `pathfinding` tag's hints.
    #[test]
    fn halo4_merged_read_adds_the_pathfinding_tags_hints() {
        let Some(k) = kit("BLAM_TEST_H4EK", GameId::Halo4) else {
            eprintln!("BLAM_TEST_H4EK unset, skipped");
            return;
        };
        for path in ["levels\\multi\\ca_warhouse\\ca_warhouse", "environments\\solo\\m10_crash\\m10_crash"] {
            let Ok(tag) = k.read_tag_shared("scenario", path) else {
                eprintln!("{path}: not in the kit");
                continue;
            };
            let own = read_ai_shapes(tag.root(), GameId::Halo4);
            let merged = read_ai_shapes_merged(&k, path).expect("merged");
            eprintln!("{path}: own {:?}\n  merged {:?}\n  sources {:?} missing {:?}", own.counts(), merged.counts(), merged.merges.sources.iter().map(|s| &s.path).collect::<Vec<_>>(), merged.merges.missing);
            assert!(merged.hints.len() >= own.hints.len());
            assert!(merged.unresolved.is_empty(), "{:?}", merged.unresolved);
        }
    }
}
