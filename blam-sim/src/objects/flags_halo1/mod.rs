//! Halo CE's `flag` widget: a sheet of points hung from the object's
//! markers, each moved by `point_physics_update` and pulled back to its
//! neighbours, drawn as a mesh of its own with the red or blue shader. Read
//! from the Xbox 360 build's symbols: `flag_new`, `flag_set_attachment_shape`,
//! `flag_set_trailing_shape`, `flag_tesselate_region`, `flag_update_attachment`,
//! `flag_update`, `flags_update`, `flag_render` and `flag_render_proper`.

use blam_tags::math::real_math::{cross, length};
use crate::effects::surroundings::Surroundings;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::antennas::spring::{POINT_RADIUS, step_point};
use crate::objects::cloth::ClothVertex;
use crate::physics::point_physics::{PhysicsConstants, PointPhysicsDefinition};
use crate::tag_files::tag_options_halo1::ce_options;
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

pub(crate) mod geometry;

pub(crate) const SETTLE: f32 = 5.0;
/// World units a tick, each tick, of the 1999 build (0x4B9C34).
pub(crate) const SPEARTEST_GRAVITY: f32 = 0.003_565_179_2;
const NEIGHBOURS: [(isize, isize); 3] = [(-1, 0), (0, 1), (0, -1)];

#[derive(Debug, Clone, PartialEq)]
pub struct CeFlagShape {
    pub width: u16,
    pub height: u16,
    pub cell: [f32; 2],
    pub physics: FlagPhysics,
    pub wind_noise: f32,
    pub attachments: Vec<(i32, String)>,
    pub attached_edge: AttachedEdge,
    pub trailing_edge: TrailingEdge,
    pub shaders: [Option<TagReference>; 2],
}

/// What moves a point of a flag before its neighbours pull it back.
#[derive(Debug, Clone, PartialEq)]
pub enum FlagPhysics {
    Points(Arc<PointPhysicsDefinition>),
    /// The 1999 build's own (`blambeta.exe` 0x443BF0), a tick at a time.
    Speartest { air_friction: f32 },
}

impl CeFlagShape {
    /// `seconds` as [`RunningFlag::update`] counts time.
    pub(crate) fn time(&self, seconds: f64) -> f32 {
        match self.physics {
            FlagPhysics::Points(_) => seconds as f32,
            FlagPhysics::Speartest { .. } => (seconds * crate::game::game_rules::HALO1_TICK_RATE as f64) as f32,
        }
    }
}

ce_options! {
    /// A flag's `attached edge shape`.
    pub enum AttachedEdge {
        Flat = "flat",
        ConcaveTriangular = "concave triangular",
    }
}

ce_options! {
    /// A flag's `trailing edge shape`.
    pub enum TrailingEdge {
        Flat = "flat",
        ConcaveTriangular = "concave triangular",
        ConvexTriangular = "convex triangular",
        TrapezoidShortTop = "trapezoid, short top",
        TrapezoidShortBottom = "trapezoid, short bottom",
    }
}
/// A point of the sheet: `p` and `v`.
#[derive(Debug, Clone, Copy, Default)]
struct FlagPoint {
    pub place: [f32; 3],
    pub velocity: [f32; 3],
}

/// A flag as `flag_datum` keeps it.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunningFlag {
    points: Vec<FlagPoint>,
    pub first_attachment: [f32; 3],
    pub random: CeRandom,
    pins: Vec<Option<usize>>,
    pulled_to: Vec<Option<[f32; 3]>>,
}

impl RunningFlag {
    pub(crate) fn new(count: usize, seed: usize) -> Self {
        Self {
            // 0x732530 starts every position and velocity at zero.
            points: vec![FlagPoint::default(); count],
            first_attachment: [0.0; 3],
            random: CeRandom::for_slot(seed),
            pins: Vec::new(),
            pulled_to: Vec::new(),
        }
    }

    /// `flag_update`: every point moved, then set where its neighbours,
    /// and down the attached edge the markers, would have it.
    pub(crate) fn update(&mut self, flag: &CeFlagShape, attached: &[[f32; 3]], around: &dyn Surroundings, time: f64, dt: f32) {
        let (width, height) = (usize::from(flag.width), usize::from(flag.height));
        // `flag_update_attachment`: rows between two attachment points are
        // drawn toward the line between them; each one's own row is pinned.
        let (pinned, force_points) = (&mut self.pins, &mut self.pulled_to);
        pinned.clear();
        pinned.resize(height, None);
        force_points.clear();
        force_points.resize(height, None);
        let mut row = 0i32;
        for (index, attachment) in flag.attachments.iter().enumerate() {
            if row >= height as i32 {
                break;
            }
            let span = attachment.0.clamp(0, height as i32 - row) & !1;
            let end = row + span;
            pinned[row as usize] = Some(index);
            let next = attached[(index + 1).min(attached.len() - 1)];
            for at in row..end {
                let t = (at - row) as f32 / (end - row) as f32;
                force_points[at as usize] = Some(std::array::from_fn(|axis| {
                    next[axis] * t + attached[index][axis] * (1.0 - t)
                }));
            }
            row = end;
        }
        // A jump of the first marker carries the sheet with it.
        let jump: [f32; 3] =
            std::array::from_fn(|axis| attached[0][axis] - self.first_attachment[axis]);
        if jump.iter().any(|axis| (*axis as i32).abs() > 1) {
            for point in &mut self.points {
                point.place = std::array::from_fn(|axis| point.place[axis] + jump[axis]);
            }
        }
        self.first_attachment = attached[0];
        let rest: [f32; 3] = NEIGHBOURS.map(|(dx, dy)| {
            ((dx as f32 * flag.cell[0]).powi(2) + (dy as f32 * flag.cell[1]).powi(2)).sqrt()
        });
        let constants = PhysicsConstants::of(blam_tags::game::GameId::HaloCe);
        for x in 0..width {
            for y in 0..height {
                let index = x * height + y;
                let FlagPoint {
                    place: old,
                    mut velocity,
                } = self.points[index];
                let mut place = old;
                match &flag.physics {
                    FlagPhysics::Points(physics) => {
                        // `flag_update` (HCEX) draws each point's push with
                        // `seed_random_direction3d`.
                        let noise = physics.air_friction * flag.wind_noise * 0.0004;
                        let force = self.random.direction3d().map(|axis| axis * noise);
                        physics.push(&mut velocity, force, POINT_RADIUS, around.medium(place), constants, dt);
                        step_point(physics, &mut place, &mut velocity, around, constants, time, dt);
                    }
                    // Toward the wind, which without weather is its noise, and
                    // down at twice the usual weight.
                    FlagPhysics::Speartest { air_friction } => {
                        let share = (air_friction * dt).min(1.0);
                        for axis in &mut velocity {
                            *axis += (self.random.range(-flag.wind_noise, flag.wind_noise) - *axis) * share;
                        }
                        velocity[2] -= 2.0 * SPEARTEST_GRAVITY * dt;
                        place = std::array::from_fn(|axis| place[axis] + velocity[axis] * dt);
                    }
                }
                if x != 0 || pinned[y].is_none() {
                    let mut total = 0.0;
                    let mut sum = [0.0f32; 3];
                    let mut found = 0;
                    for (&(dx, dy), &length) in NEIGHBOURS.iter().zip(&rest) {
                        let (nx, ny) = (x as isize + dx, y as isize + dy);
                        if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                            continue;
                        }
                        let neighbour = self.points[nx as usize * height + ny as usize].place;
                        let mut away: [f32; 3] =
                            std::array::from_fn(|axis| place[axis] - neighbour[axis]);
                        let distance = blam_tags::math::real_math::length(away);
                        if distance.abs() >= 0.0001 {
                            away = away.map(|axis| axis / distance);
                        }
                        let weight = if x != 0 && found == 0 { 4.0 } else { 1.0 };
                        found += 1;
                        total += weight;
                        for axis in 0..3 {
                            sum[axis] += (neighbour[axis] + away[axis] * length) * weight;
                        }
                    }
                    // The rows the attachments leave out have no point to
                    // pull toward; the game reads what its stack holds there.
                    if x == 0
                        && let Some(force_point) = force_points[y]
                    {
                        total += 4.0;
                        for axis in 0..3 {
                            sum[axis] += force_point[axis] * 4.0;
                        }
                    }
                    if total > 0.0 {
                        place = sum.map(|axis| axis / total);
                    }
                } else if let Some(pin) = pinned[y] {
                    place = attached[pin];
                }
                self.points[index] = FlagPoint {
                    place,
                    velocity: std::array::from_fn(|axis| (place[axis] - old[axis]) / dt),
                };
            }
        }
    }
}

/// `flag_render_proper`'s vertices: each point with the normal of the cell
/// it starts, the last row and column taking the one before.
pub(crate) fn mesh<'a>(flag: &CeFlagShape, running: &'a RunningFlag) -> impl Iterator<Item = ClothVertex> + 'a {
    let (width, height) = (usize::from(flag.width), usize::from(flag.height));
    let place = move |x: usize, y: usize| running.points[x * height + y].place;
    (0..width)
        .flat_map(move |x| (0..height).map(move |y| (x, y)))
        .map(move |(x, y)| {
            let (cx, cy) = (x.min(width - 2), y.min(height - 2));
            let origin = place(cx, cy);
            let down: [f32; 3] = std::array::from_fn(|axis| place(cx, cy + 1)[axis] - origin[axis]);
            let across: [f32; 3] =
                std::array::from_fn(|axis| place(cx + 1, cy)[axis] - origin[axis]);
            let mut normal = cross(across, down);
            let length = length(normal);
            if length.abs() >= 0.0001 {
                normal = normal.map(|axis| axis / length);
            }
            ClothVertex { position: place(x, y), normal, tangent: [1.0, 0.0, 0.0] }
        })
}

