//! Halo CE's `flag` widget: a sheet of points hung from the object's
//! markers, each moved by `point_physics_update` and pulled back to its
//! neighbours, drawn as a mesh of its own with the red or blue shader. Read
//! from the Xbox 360 build's symbols: `flag_new`, `flag_set_attachment_shape`,
//! `flag_set_trailing_shape`, `flag_tesselate_region`, `flag_update_attachment`,
//! `flag_update`, `flags_update`, `flag_render` and `flag_render_proper`.

use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::length;

use crate::render::render_view::posed_on;
use crate::game::game_clock::SimClock;
use crate::game::game_clock::frame_steps;
#[allow(unused_imports)]
use crate::objects::object_markers_halo1::CeObjectMarkers;
use crate::physics::point_physics::PointPhysics;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::ce_options;
use crate::math::random_math_halo1::CeRandom;

pub mod geometry;

/// The time `flag_render` gives the update that settles a flag first.
pub const SETTLE: f32 = 5.0;
/// The radius `flag_update` gives each point.
pub const POINT_RADIUS: f32 = 0.02;
/// The neighbours each point is pulled toward: left, below and above.
pub const NEIGHBOURS: [(isize, isize); 3] = [(-1, 0), (0, 1), (0, -1)];

/// One of the tag's `attachment points`.
#[derive(Debug, Clone, Copy)]
pub struct FlagAttachment {
    pub height_to_next: i32,
    pub node: usize,
    pub position: [f32; 3],
}

/// A `flag` on the opened object, with the vertices it adds to the model.
#[derive(Debug, Clone)]
pub struct CeFlagAt {
    pub width: usize,
    pub height: usize,
    pub cell: [f32; 2],
    pub physics: PointPhysics,
    pub wind_noise: f32,
    pub attachments: Vec<FlagAttachment>,
    /// The first of its vertices in the preview's.
    pub first_vertex: usize,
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







/// Each flag's first vertex and its vertices' places and normals.
pub type FlagMeshes = Vec<(usize, Vec<([f32; 3], [f32; 3])>)>;

/// A point of the sheet: `p` and `v`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlagPoint {
    pub place: [f32; 3],
    pub velocity: [f32; 3],
}

/// A flag as `flag_datum` keeps it.
#[derive(Debug, Clone, Default)]
pub struct RunningFlag {
    pub points: Vec<FlagPoint>,
    pub first_attachment: [f32; 3],
    pub random: CeRandom,
}

/// The flags of the opened object, as they move.
#[derive(Debug, Clone, Default)]
pub struct CeFlagField {
    pub clock: SimClock,
    pub ticks: crate::game::game_time_halo1::CeTicks,
    pub running: Vec<RunningFlag>,
}

impl RunningFlag {
    /// `flag_update`: every point moved, then set where its neighbours,
    /// and down the attached edge the markers, would have it.
    pub fn update(&mut self, flag: &CeFlagAt, attached: &[[f32; 3]], ground: f32, dt: f32) {
        let (width, height) = (flag.width, flag.height);
        // `flag_update_attachment`: rows between two attachment points are
        // drawn toward the line between them; each one's own row is pinned.
        let mut pinned: Vec<Option<usize>> = vec![None; height];
        let mut force_points: Vec<Option<[f32; 3]>> = vec![None; height];
        let mut row = 0i32;
        for (index, attachment) in flag.attachments.iter().enumerate() {
            if row >= height as i32 {
                break;
            }
            let span = attachment.height_to_next.clamp(0, height as i32 - row) & !1;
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
        let noise = flag.physics.air_friction() * flag.wind_noise * 0.0004;
        for x in 0..width {
            for y in 0..height {
                let index = x * height + y;
                // `flag_update` (HCEX) draws each point's push with
                // `seed_random_direction3d`.
                let force = self.random.direction3d().map(|axis| axis * noise);
                let FlagPoint {
                    place: old,
                    mut velocity,
                } = self.points[index];
                let mut place = old;
                flag.physics.step_with_force(
                    &mut place,
                    &mut velocity,
                    force,
                    POINT_RADIUS,
                    ground,
                    dt,
                );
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

impl CeFlagField {
    /// The flags brought up to `time`: settled once, as `flag_render` does on
    /// the first frame, then a `flags_update` on each frame ticks ran, by
    /// them, as `game_frame` runs `widgets_update`. Returns each flag's
    /// first vertex and its vertices as they now stand.
    pub fn advance(
        &mut self,
        flags: &[CeFlagAt],
        bones: Option<&[[f32; 4]]>,
        ground: f32,
        time: f32,
        load: u64,
    ) -> FlagMeshes {
        let attached_of = |flag: &CeFlagAt| -> Vec<[f32; 3]> {
            flag.attachments
                .iter()
                .map(|attachment| posed_on(attachment.node, attachment.position, [0.0; 3], bones).0)
                .collect()
        };
        if self.clock.needs_reset(time, load) {
            self.running = flags
                .iter()
                .enumerate()
                .map(|(at, flag)| {
                    let mut running = RunningFlag {
                        points: vec![FlagPoint::default(); flag.width * flag.height],
                        first_attachment: [0.0; 3],
                        random: CeRandom::for_slot(at),
                    };
                    running.update(flag, &attached_of(flag), ground, SETTLE);
                    running
                })
                .collect();
            // Settled is where the game starts it, so there is nothing to
            // simulate before now.
            self.clock.start(time);
            self.ticks = Default::default();
        }
        let now = self.clock.resume(time, 0.0);
        for dt in frame_steps(now, time) {
            let ticks = self.ticks.run(dt);
            if ticks == 0 {
                continue;
            }
            let dt = ticks as f32 * crate::game::game_time_halo1::STEP;
            for (flag, running) in flags.iter().zip(&mut self.running) {
                running.update(flag, &attached_of(flag), ground, dt);
            }
        }
        self.clock.record(time);
        flags
            .iter()
            .zip(&self.running)
            .map(|(flag, running)| (flag.first_vertex, mesh(flag, running)))
            .collect()
    }
}

/// `flag_render_proper`'s vertices: each point with the normal of the cell
/// it starts, the last row and column taking the one before.
pub fn mesh(flag: &CeFlagAt, running: &RunningFlag) -> Vec<([f32; 3], [f32; 3])> {
    let (width, height) = (flag.width, flag.height);
    let place = |x: usize, y: usize| running.points[x * height + y].place;
    (0..width)
        .flat_map(|x| (0..height).map(move |y| (x, y)))
        .map(|(x, y)| {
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
            (place(x, y), normal)
        })
        .collect()
}

