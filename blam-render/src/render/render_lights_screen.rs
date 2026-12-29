//! Lights that are drawn over the finished picture: the volume a light can
//! reach, the pixels that volume covers, which lights a view draws, and the
//! stage that draws them. One for all games; what a light looks like is its
//! own game's shader.
//!
//! A light is drawn as the back faces of a closed volume, behind the surfaces
//! it lights, inside a rectangle of pixels. Both only leave out pixels the
//! shader would have given 0.

use std::f32::consts::PI;
use std::sync::Arc;

use blam_sim::objects::object_placement::{LevelObject, ObjectIndex, ObjectOrigin};
use blam_sim::render::rasterizer_performance_throttles::{BudgetRules, BudgetState, DistanceRange};
use blam_sim::render::render_lights::{LightChoiceRules, LightOrder};
use blam_sim::render::render_view::{Mat4, View, mat_row};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::math::real_math::{BoundingSphere, Plane, cross, distance, dot, length, minus, nonzero_unit, perpendicular, plane_distance, plus_scaled};

use crate::render::views::render_view_frame::Out;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::render::render_frame_ids::StageId;
use crate::render::render_game_frame::ViewContext;
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawOrder, DrawStage, PassFilter, Select, StageDesc, StageView, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::EntryName;

// ---------------------------------------------------------------------------
// The volume

/// The whole angle of a spot is held between these (`0x140C5C150`).
const OUTER_ANGLES: (f32, f32) = (0.005_56, 3.136_0);

/// Outside this volume the light's shader returns 0. World units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightVolume {
    Sphere { center: [f32; 3], reach: f32 },
    /// The cone cut by the sphere of `reach` round its apex. `half_angle` in
    /// radians, of the *outer* angle.
    Cone { apex: [f32; 3], axis: [f32; 3], reach: f32, half_angle: f32 },
}

impl LightVolume {
    /// `None`: no reach (0, negative, not finite): the light is black and is
    /// not listed at all.
    pub fn sphere(center: [f32; 3], reach: f32) -> Option<Self> {
        (reach.is_finite() && reach > 0.0 && center.iter().all(|c| c.is_finite())).then_some(Self::Sphere { center, reach })
    }

    /// `outer_angle` (radians, the whole angle) is held to 0.00556..=3.1360
    /// (`0x140C5C150`); at or over pi it becomes a sphere, and so does a cone
    /// without a direction.
    pub fn cone(apex: [f32; 3], axis: [f32; 3], reach: f32, outer_angle: f32) -> Option<Self> {
        let Self::Sphere { center, reach } = Self::sphere(apex, reach)? else { return None };
        let whole = !outer_angle.is_finite() || outer_angle >= PI;
        Some(match nonzero_unit(axis).filter(|_| !whole) {
            Some(axis) => Self::Cone { apex: center, axis, reach, half_angle: outer_angle.clamp(OUTER_ANGLES.0, OUTER_ANGLES.1) / 2.0 },
            None => Self::Sphere { center, reach },
        })
    }

    /// Every side moved outward by `by`. Halo 2: half a texel of the falloff
    /// map level in use (H2-Q3), whose filter carries light past the edge.
    pub fn grown(self, by: f32) -> Self {
        match self {
            Self::Sphere { center, reach } => Self::Sphere { center, reach: reach + by },
            Self::Cone { apex, axis, reach, half_angle } => {
                // The sides stay parallel to the old ones, `by` away from them,
                // when the apex moves back by this.
                let back = by / half_angle.sin();
                Self::Cone { apex: plus_scaled(apex, axis, -back), axis, reach: reach + back + by, half_angle }
            }
        }
    }

    pub fn bounds(&self) -> BoundingSphere {
        match *self {
            Self::Sphere { center, reach } => BoundingSphere { center, radius: reach },
            Self::Cone { apex, axis, reach, half_angle } => {
                // Up to a right angle the smallest ball goes through the apex
                // and the rim; past it the rim itself is the widest part.
                let (sin, cos) = half_angle.sin_cos();
                let (along, radius) = if half_angle <= PI / 4.0 { (reach / (2.0 * cos), reach / (2.0 * cos)) } else { (reach * cos, reach * sin) };
                BoundingSphere { center: plus_scaled(apex, axis, along), radius }
            }
        }
    }

    /// Whether `point` is inside, or no farther outside than `margin`.
    pub fn holds(&self, point: [f32; 3], margin: f32) -> bool {
        match *self {
            Self::Sphere { center, reach } => distance(point, center) <= reach + margin,
            Self::Cone { apex, axis, reach, half_angle } => {
                let from = minus(point, apex);
                let away = length(from);
                let along = dot(from, axis);
                let beside = (away * away - along * along).max(0.0).sqrt();
                let (sin, cos) = half_angle.sin_cos();
                // Behind the apex it is the nearest place of the cone.
                let outside = if along * cos + beside * sin < 0.0 { away } else { beside * cos - along * sin };
                away <= reach + margin && outside <= margin
            }
        }
    }

    /// Instance transform for `light_sphere_mesh` / `light_cone_mesh`: the
    /// three axes, then the place.
    pub fn transform(&self) -> [f32; 12] {
        let columns = match *self {
            Self::Sphere { center, reach } => [[reach, 0.0, 0.0], [0.0, reach, 0.0], [0.0, 0.0, reach], center],
            Self::Cone { apex, axis, reach, half_angle } => {
                let side = nonzero_unit(perpendicular(axis)).unwrap_or([0.0, 1.0, 0.0]);
                let up = cross(axis, side);
                let across = reach * half_angle.tan();
                [axis.map(|v| v * reach), side.map(|v| v * across), up.map(|v| v * across), apex]
            }
        };
        std::array::from_fn(|i| columns[i / 3][i % 3])
    }

    /// Where the light stands: what its distance to the camera is measured to.
    fn origin(&self) -> [f32; 3] {
        match *self {
            Self::Sphere { center, .. } => center,
            Self::Cone { apex, .. } => apex,
        }
    }
}

// ---------------------------------------------------------------------------
// The pixels

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightBounds {
    /// Pixels `[x, y, width, height]`, inside the view, never empty.
    pub scissor: [u32; 4],
    /// Share of the view's pixels: for statistics and the choice by budget.
    pub covered: f32,
}

/// `None`: not a pixel can be lit (wholly behind the eye, beside the view). A
/// volume round the eye or across the near plane gives the full view. Works from
/// the projected sphere (closed form) cut with the cone's own rectangle.
pub fn light_bounds(view: &View, volume: &LightVolume) -> Option<LightBounds> {
    Projector::of(view).bounds(volume)
}

/// Sides of the ring round a cone in [`Projector::cone`].
const RING: usize = 8;

/// The parts of a view that [`light_bounds`] reads, worked out once for a
/// whole list of lights. In `f64`: the closed form takes differences of
/// squares of world coordinates.
struct Projector {
    /// The clip rows of x, y and w.
    x: [f64; 4],
    y: [f64; 4],
    w: [f64; 4],
    near: [f64; 4],
    size: [u32; 2],
    planes: Vec<Plane>,
}

/// Lowest and highest x, then y, in clip units (-1 to 1 is the view).
type ClipRectangle = [[f64; 2]; 2];

impl Projector {
    fn of(view: &View) -> Self {
        let m: Mat4 = view.view_projection();
        let row = |r: usize| mat_row(&m, r).map(f64::from);
        let w = row(3);
        let z = row(2);
        let near = std::array::from_fn(|i| w[i] - z[i]);
        Self { x: row(0), y: row(1), w, near, size: view.size, planes: view.frustum() }
    }

    fn bounds(&self, volume: &LightVolume) -> Option<LightBounds> {
        let round = match volume {
            LightVolume::Sphere { center, reach } => BoundingSphere { center: *center, radius: *reach },
            LightVolume::Cone { .. } => volume.bounds(),
        };
        let rectangle = match *volume {
            LightVolume::Sphere { .. } => self.sphere(&round)?,
            LightVolume::Cone { apex, axis, reach, half_angle } => {
                let (cone, crosses_near) = self.cone(apex, axis, reach, half_angle)?;
                let ball = self.sphere(&round)?;
                // The ball about the apex is another bound of the same cone.
                let reach = self.sphere(&BoundingSphere { center: apex, radius: reach })?;
                if crosses_near { [[-1.0, 1.0]; 2] } else { cut(cut(ball, reach), cone) }
            }
        };
        self.pixels(rectangle)
    }

    /// The rectangle round a sphere; the whole view where it reaches behind
    /// the eye.
    fn sphere(&self, sphere: &BoundingSphere) -> Option<ClipRectangle> {
        if self.planes.iter().any(|plane| plane_distance(plane, sphere.center) > sphere.radius) {
            return None;
        }
        let radius = f64::from(sphere.radius);
        let w = at(&self.w, sphere.center);
        let turn = norm(&self.w) * radius;
        if w + turn <= 0.0 {
            return None;
        }
        if w - turn <= 0.0 || at(&self.near, sphere.center) <= norm(&self.near) * radius {
            return Some([[-1.0, 1.0]; 2]);
        }
        // The plane through the eye that stands at `s` on the screen is
        // `row - s w`; it touches the sphere where its distance to the middle
        // is the radius: `(X - s W)^2 = r^2 |row - s w|^2`.
        let span = |row: &[f64; 4]| {
            let x = at(row, sphere.center);
            let a = w * w - turn * turn;
            let b = x * w - radius * radius * (row[0] * self.w[0] + row[1] * self.w[1] + row[2] * self.w[2]);
            let c = x * x - (norm(row) * radius).powi(2);
            let root = (b * b - a * c).max(0.0).sqrt();
            [(b - root) / a, (b + root) / a]
        };
        Some([span(&self.x), span(&self.y)])
    }

    /// The rectangle round a cone: that of an outline that holds it, the apex
    /// and two rings, one at the rim and one where the tangents of the rim and
    /// of the cap's middle meet. The whole view where a corner is not in front
    /// of the eye.
    fn cone(&self, apex: [f32; 3], axis: [f32; 3], reach: f32, half_angle: f32) -> Option<(ClipRectangle, bool)> {
        let side = nonzero_unit(perpendicular(axis)).unwrap_or([0.0, 1.0, 0.0]);
        let up = cross(axis, side);
        // A ring of straight sides that holds a circle is wider by this.
        let wider = 1.0 / (PI / RING as f32).cos();
        let (sin, cos) = half_angle.sin_cos();
        let rings = [(reach * cos, reach * sin * wider), (reach, reach * (half_angle / 2.0).tan() * wider)];
        let mut corners = [apex; 1 + 2 * RING];
        for (k, corner) in corners.iter_mut().skip(1).enumerate() {
            let (along, across) = rings[k / RING];
            let (turn_sin, turn_cos) = (2.0 * PI * (k % RING) as f32 / RING as f32).sin_cos();
            *corner = std::array::from_fn(|i| apex[i] + axis[i] * along + (side[i] * turn_cos + up[i] * turn_sin) * across);
        }
        // All on the outer side of one plane: so is everything between them.
        if self.planes.iter().any(|plane| corners.iter().all(|&corner| plane_distance(plane, corner) > 0.0)) {
            return None;
        }
        let mut out = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
        let mut crosses_near = false;
        for corner in corners {
            crosses_near |= at(&self.near, corner) <= 0.0;
            let w = at(&self.w, corner);
            if w <= 0.0 {
                return Some(([[-1.0, 1.0]; 2], true));
            }
            for (range, row) in out.iter_mut().zip([&self.x, &self.y]) {
                let s = at(row, corner) / w;
                *range = [range[0].min(s), range[1].max(s)];
            }
        }
        Some((out, crosses_near))
    }

    /// Every pixel whose middle may lie in `rectangle`. Row 0 of a target is
    /// the lowest one: vertex stages turn y.
    fn pixels(&self, rectangle: ClipRectangle) -> Option<LightBounds> {
        let mut scissor = [0; 4];
        for (axis, [low, high]) in rectangle.into_iter().enumerate() {
            let side = f64::from(self.size[axis]);
            let pixel = |s: f64| (s + 1.0) * 0.5 * side;
            let start = pixel(low).floor().clamp(0.0, side) as u32;
            let end = pixel(high).ceil().clamp(0.0, side) as u32;
            if end <= start {
                return None;
            }
            scissor[axis] = start;
            scissor[axis + 2] = end - start;
        }
        let share = |axis: usize| scissor[axis + 2] as f32 / self.size[axis] as f32;
        Some(LightBounds { scissor, covered: share(0) * share(1) })
    }
}

fn at(row: &[f64; 4], p: [f32; 3]) -> f64 {
    row[0] * f64::from(p[0]) + row[1] * f64::from(p[1]) + row[2] * f64::from(p[2]) + row[3]
}

fn norm(row: &[f64; 4]) -> f64 {
    (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt()
}

fn cut(a: ClipRectangle, b: ClipRectangle) -> ClipRectangle {
    std::array::from_fn(|i| [a[i][0].max(b[i][0]), a[i][1].min(b[i][1])])
}

// ---------------------------------------------------------------------------
// What a view holds

/// One light drawn over the picture, chosen for one view, in draw order.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenLight {
    /// Index in the game's own light list (`H4ScreenLights::lights`,
    /// `ReachLights::lights`, ...).
    pub light: u32,
    pub instance: u32,
    pub bounds: LightBounds,
    /// Camera fade times budget scale, 0..=1.
    pub fade: f32,
    /// Halo 4: drawn after every adding light of every kind. The others never
    /// subtract.
    pub subtract: bool,
    /// Slot of its shadow map, `None`: no shadow.
    pub shadow: Option<u32>,
}

/// Constants of the lights materials take inline: Reach and Halo 3 / ODST rows
/// of 5 (`simple light`), by receiver; row 0 is the view's own.
#[derive(Default)]
pub struct InlineLights {
    pub rows: Vec<[[f32; 4]; 5]>,
    /// By instance slot, sorted: first row and count, at most 8.
    pub by_slot: Vec<(u32, u32, u8)>,
}

/// Halo CE: the lights that reach each cluster, object and first-person model
/// (specular, gel, dynamic).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClassicLights {
    /// Every light that took one of the view's places, in the order they were
    /// gathered. Dark lights and those with a lens flare only take one too:
    /// flares go by this list.
    pub listed: Vec<u32>,
    /// Those of `listed` that shine, in the same order.
    pub drawn: Vec<ClassicLight>,
}

/// One light of [`ClassicLights::drawn`] and what it reaches this frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassicLight {
    pub light: u32,
    /// Reach of its gel and dynamic light.
    pub dynamic: BoundingSphere,
    /// Reach of its specular light; `None`: the light makes none.
    pub specular: Option<BoundingSphere>,
    /// The clusters the light is listed in, where alone it lights the
    /// structure. `None`: a preview, which has no clusters.
    pub clusters: Option<Arc<[ClusterReference]>>,
}

// ---------------------------------------------------------------------------
// The stage

/// Additive or subtractive, back faces, depth test "volume's back behind the
/// surface", nothing written but color.
pub fn screen_light_state(subtract: bool) -> PassState {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        // Picture less light (`ONE, ONE, REV_SUBTRACT`, `0x140C5F5C7`).
        operation: if subtract { wgpu::BlendOperation::ReverseSubtract } else { wgpu::BlendOperation::Add },
    };
    PassState {
        // Depth is reversed: a smaller value is farther.
        depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
        cull: CullKey::FRONT,
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        ..PassState::blended(BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component })))
    }
}

/// One draw per light in the order of `lights`; scissor and blend come from
/// the material (`BindingWriter::scissor`). The depth target is attached for
/// the test only, so the material may read it; the targets it samples are the
/// caller's to name in `StageDesc::reads`.
pub fn screen_light_stage(id: StageId, entry: EntryName, view: &View, lights: &[ScreenLight], targets: TargetSet) -> StageDesc {
    let mut visible = VisibleSet::default();
    visible.instances.extend(lights.iter().map(|light| (light.instance, light.fade)));
    let mut stage = StageDesc::draw(
        id,
        DrawStage {
            select: Select { tags: DrawableTags::LIGHT_VOLUME, pass: PassFilter::All },
            entry,
            order: DrawOrder::AsListed,
            ..DrawStage::default()
        },
    );
    stage.targets = targets;
    stage.view = Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None }));
    stage.depth_read_only = true;
    stage
}

// ---------------------------------------------------------------------------
// The choice

/// A light as the choosers see it, whatever the game.
pub struct LightCandidate {
    pub light: u32,
    pub volume: LightVolume,
    /// By the distance of the camera; both 0: never fades.
    pub fade: DistanceRange,
    /// Highest first where the game goes by priority.
    pub priority: f32,
    /// `None`: a light of the level, or of an effect that belongs to nobody.
    pub owner: Option<ObjectIndex>,
    /// Above 0 marks a cheap light: from this distance to twice as far it
    /// comes in, `clamp(distance / near - 1, 0, 1)`. One that does not fade
    /// near the camera has `SMALLEST_NEAR_FADE`, 1e-4. All other lights: 0.
    pub near_fade: f32,
}

/// Up to this a near fade is none (`EffectsSubmitCheapAttachment`).
pub(crate) const SMALLEST_NEAR_FADE: f32 = 1e-4;

/// Most steps the budget of a view takes before its first frame.
const SETTLE_FRAMES: usize = 600;

/// A light whose tag gives no fade takes this one while a budget is exceeded
/// (Halo 4 `0x140C5BCBC`).
const BUDGET_FADE: DistanceRange = DistanceRange { start: 130.0, end: 150.0 };

impl LightCandidate {
    fn is_cheap(&self) -> bool {
        self.near_fade > 0.0
    }

    /// How bright it still is, 0..=1, for a camera `distance` away. The
    /// budget's scale and the field of view count for the lights of `light`
    /// tags (Halo 4 `0x140C5BB20`), whose fade distances, the budget's own too,
    /// are times `fade_scale`; a cheap light has distances of its own.
    fn alpha(&self, distance: f32, fov_scale: f32, budget: Option<f32>, fade_scale: f32) -> f32 {
        if self.is_cheap() {
            let near = if self.near_fade > SMALLEST_NEAR_FADE { (distance / self.near_fade - 1.0).clamp(0.0, 1.0) } else { 1.0 };
            let alpha = near * self.fade.alpha(distance);
            return if alpha > SMALLEST_NEAR_FADE { alpha } else { 0.0 };
        }
        let scale = budget.unwrap_or(1.0);
        let authored = self.fade != DistanceRange::default();
        let fade = if !authored && scale > 1.0 { BUDGET_FADE } else { self.fade };
        fade.scaled(fade_scale).alpha(distance * fov_scale * scale)
    }
}

/// A candidate that can light a pixel of the view.
struct Seen<'a> {
    candidate: &'a LightCandidate,
    distance: f32,
    bounds: LightBounds,
    strength: f32,
}

impl Seen<'_> {
    fn alpha(&self, view: &View, budget: Option<f32>, fade_scale: f32) -> f32 {
        self.strength * self.candidate.alpha(self.distance, view.fov_scale, budget, fade_scale)
    }
}

/// Listed for the view's region, not hidden, not black, in view, not faded
/// out; then the game's cap. What is listed and shines is the caller's part:
/// `candidates` holds nothing else, in the order of the game's list.
///
/// Gives light, brightness (0..=1, never 0) and pixels, in draw order.
pub fn choose_lights(candidates: &[LightCandidate], cx: &ViewContext<'_>, rules: &LightChoiceRules, scale: &mut BudgetState) -> Vec<(u32, f32, LightBounds)> {
    choose_lights_with(candidates, cx, rules, scale, |_, _| 1.0)
}

/// [`choose_lights`] with a fade of the caller's by light and distance, which the
/// budget does not touch: a cheap light's own.
pub(crate) fn choose_lights_with(
    candidates: &[LightCandidate],
    cx: &ViewContext<'_>,
    rules: &LightChoiceRules,
    scale: &mut BudgetState,
    strength: impl Fn(u32, f32) -> f32,
) -> Vec<(u32, f32, LightBounds)> {
    let view = &cx.input.view;
    let projector = Projector::of(view);
    let mut cheap = 0;
    let mut seen = Vec::new();
    for candidate in candidates {
        if !candidate.owner.is_none_or(|owner| object_shows(cx, owner)) {
            continue;
        }
        if candidate.is_cheap() && rules.cheap_cap > 0 {
            // The first of the list, seen or not (Reach `0x140B95610`).
            cheap += 1;
            if cheap > rules.cheap_cap {
                continue;
            }
        }
        let distance = distance(view.position, candidate.volume.origin());
        if candidate.owner.is_none() && rules.cut.is_some_and(|cut| distance > cut) {
            continue;
        }
        let strength = strength(candidate.light, distance);
        if strength > 0.0 && let Some(bounds) = projector.bounds(&candidate.volume) {
            seen.push(Seen { candidate, distance, bounds, strength });
        }
    }
    match rules.order {
        LightOrder::Listed => {}
        // Of two alike the one listed first stays first.
        LightOrder::Fading | LightOrder::Priority => seen.sort_by(|a, b| b.candidate.priority.total_cmp(&a.candidate.priority)),
    }
    let budget = rules.budget.as_ref().filter(|budget| budget.limit > 0);
    let settled = budget.is_some_and(|budget| settle(scale, budget, |scale| seen.iter().filter(|light| light.alpha(view, Some(scale), rules.fade_scale) > 0.0).count()));
    let by = budget.map(|_| scale.scale);
    let chosen: Vec<(u32, f32, LightBounds)> = seen
        .iter()
        .filter_map(|light| {
            let fade = light.alpha(view, by, rules.fade_scale);
            (fade > 0.0).then_some((light.candidate.light, fade, light.bounds))
        })
        .collect();
    // The number drawn moves the scale of the next frame.
    if let Some(budget) = budget
        && !settled
        && scale.gate.due(cx.dt)
    {
        scale.step(chosen.len(), budget);
    }
    chosen
}

/// Before the first frame of a view the scale runs until it stands still, so
/// that no light goes out while one looks. `true`: this was that frame.
fn settle(scale: &mut BudgetState, rules: &BudgetRules, count: impl FnMut(f32) -> usize) -> bool {
    if scale.started {
        return false;
    }
    scale.settle(SETTLE_FRAMES, rules, count);
    scale.started = true;
    true
}

/// Whether `object` is in the world and its type is not hidden, by the rule of
/// [`ViewInput::shows`](crate::render::views::render_view_frame::ViewInput::shows).
/// "Only selected items" does not count: the lights an object carries stay on.
pub(crate) fn object_shows(cx: &ViewContext<'_>, object: ObjectIndex) -> bool {
    let states = cx.world.objects;
    if object.at() >= states.len() || !states.row(object).shown {
        return false;
    }
    let out = Out::of(cx.input);
    if cx.input.only.is_some() || out.is_empty() {
        return true;
    }
    // What a variant or a unit brought along goes with it: the type that counts
    // is the placement's.
    let objects = states.objects();
    let brought_by = |&(_, row): &(ObjectIndex, &LevelObject)| match row.origin {
        ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } => {
            let parent = row.parent?;
            Some((parent, objects.get(parent)?))
        }
        ObjectOrigin::Placed { .. } | ObjectOrigin::Made | ObjectOrigin::Opened | ObjectOrigin::Sky { .. } => None,
    };
    let placement = std::iter::successors(objects.get(object).map(|row| (object, row)), brought_by).last();
    placement.is_none_or(|(at, row)| !matches!(row.origin, ObjectOrigin::Placed { .. }) || !out.leaves_out(row.kind, at))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// A small, repeatable source of numbers 0..1.
    struct Numbers(u32);

    impl Numbers {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn between(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * self.next()
        }

        fn point(&mut self, by: f32) -> [f32; 3] {
            std::array::from_fn(|_| self.between(-by, by))
        }
    }

    fn view() -> View {
        FlyingCamera { position: RealPoint3d { x: 3.0, y: -2.0, z: 1.0 }, yaw: 0.6, pitch: 0.2, field_of_view: 78.0, speed: 0.0 }.view(&CameraRules::HALO4, [96, 64])
    }

    /// Points strewn through the volume land inside its rectangle wherever
    /// they are in view, whether it stands in front of the eye, round it or
    /// behind it; and a volume without a rectangle has no such point.
    #[test]
    fn the_rectangle_holds_every_lit_pixel() {
        let view = view();
        let mut numbers = Numbers(7);
        let (mut lit, mut none, mut smaller) = (0, 0, 0);
        for round in 0..1000 {
            let center: [f32; 3] = plus_scaled(view.position, numbers.point(12.0), 1.0);
            let reach = numbers.between(0.2, 6.0);
            let volume = if round % 2 == 0 {
                LightVolume::sphere(center, reach)
            } else {
                LightVolume::cone(center, numbers.point(1.0), reach, numbers.between(0.05, 3.3))
            }
            .expect("a light with a reach");
            let bounds = light_bounds(&view, &volume);
            none += usize::from(bounds.is_none());
            smaller += usize::from(bounds.is_some_and(|b| b.covered < 0.5));
            for _ in 0..200 {
                let point = plus_scaled(center, numbers.point(reach), 1.0);
                if !volume.holds(point, 0.0) {
                    continue;
                }
                let clip = view.clip(point);
                if clip[3] <= 0.0 || clip[2] > clip[3] || clip[..2].iter().any(|c| c.abs() >= clip[3]) {
                    continue;
                }
                let pixel: [u32; 2] = std::array::from_fn(|i| ((clip[i] / clip[3] + 1.0) * 0.5 * view.size[i] as f32) as u32);
                let [x, y, width, height] = bounds.expect("a lit point in view has a rectangle").scissor;
                assert!(pixel[0] >= x && pixel[0] < x + width && pixel[1] >= y && pixel[1] < y + height, "{volume:?}: {pixel:?} outside {bounds:?}");
                lit += 1;
            }
        }
        assert!(lit > 1000 && none > 20 && smaller > 20, "{lit} points, {none} unseen, {smaller} small");
    }

    #[test]
    fn a_volume_behind_the_eye_has_no_pixel_and_one_round_it_has_all() {
        let view = view();
        let behind = plus_scaled(view.position, view.forward, -5.0);
        assert_eq!(light_bounds(&view, &LightVolume::Sphere { center: behind, reach: 4.0 }), None);
        let all = light_bounds(&view, &LightVolume::Sphere { center: behind, reach: 6.0 }).expect("round the eye");
        assert_eq!((all.scissor, all.covered), ([0, 0, 96, 64], 1.0));
        assert_eq!(LightVolume::sphere([0.0; 3], 0.0), None);
        assert_eq!(LightVolume::cone([0.0; 3], [1.0, 0.0, 0.0], f32::NAN, 1.0), None);
        assert_eq!(LightVolume::cone([0.0; 3], [1.0, 0.0, 0.0], 2.0, 3.5), LightVolume::sphere([0.0; 3], 2.0));
    }

    #[test]
    fn a_volume_across_the_near_plane_uses_the_whole_view() {
        let view = view().with_planes(1.0, Some(200.0));
        let center = plus_scaled(view.position, view.forward, 1.25);
        let crossing = LightVolume::sphere(center, 0.3).expect("a positive reach");
        let clear = LightVolume::sphere(center, 0.1).expect("a positive reach");
        assert_eq!(light_bounds(&view, &crossing).map(|bounds| bounds.scissor), Some([0, 0, 96, 64]));
        assert!(light_bounds(&view, &clear).is_some_and(|bounds| bounds.covered < 1.0));
    }

    /// `holds`, `bounds` and `grown` speak of one cone: what is no farther
    /// away than the margin is in the grown one, and all of it in its ball.
    #[test]
    fn a_grown_cone_holds_the_margin() {
        let mut numbers = Numbers(3);
        for _ in 0..100 {
            let cone = LightVolume::cone(numbers.point(3.0), numbers.point(1.0), 4.0, numbers.between(0.2, 3.0)).expect("a cone");
            let grown = cone.grown(0.25);
            for _ in 0..100 {
                let point = plus_scaled(cone.origin(), numbers.point(4.5), 1.0);
                if cone.holds(point, 0.25) {
                    assert!(grown.holds(point, 1e-3), "{cone:?} at {point:?}");
                }
                if cone.holds(point, 0.0) {
                    let ball = cone.bounds();
                    assert!(distance(point, ball.center) <= ball.radius + 1e-3);
                }
            }
        }
    }

    #[test]
    fn the_budget_gives_lights_without_a_fade_one() {
        let light = |fade, near_fade| LightCandidate { light: 0, volume: LightVolume::Sphere { center: [0.0; 3], reach: 1.0 }, fade, priority: 0.0, owner: None, near_fade };
        let plain = light(DistanceRange::default(), 0.0);
        assert_eq!(plain.alpha(1000.0, 1.0, Some(1.0), 1.0), 1.0);
        assert_eq!(plain.alpha(1000.0, 1.0, Some(1.01), 1.0), 0.0);
        assert_eq!(plain.alpha(70.0, 1.0, Some(2.0), 1.0), 0.5);
        let authored = light(DistanceRange { start: 10.0, end: 20.0 }, 0.0);
        assert_eq!(authored.alpha(15.0, 1.0, None, 1.0), 0.5);
        assert_eq!(authored.alpha(10.0, 1.0, Some(1.5), 1.0), 0.5);
        // The throttle's scale moves both ends, the budget's own fade too, and
        // gives no fade to a light without one.
        assert_eq!([0.5, 2.0].map(|scale| authored.alpha(15.0, 1.0, None, scale)), [0.0, 1.0]);
        assert_eq!(authored.alpha(30.0, 1.0, None, 2.0), 0.5);
        assert_eq!(plain.alpha(35.0, 1.0, Some(2.0), 0.5), 0.5);
        assert_eq!(plain.alpha(1000.0, 1.0, Some(1.0), 0.5), 1.0);
        let cheap = light(DistanceRange { start: 8.0, end: 10.0 }, 2.0);
        assert_eq!([1.0, 3.0, 4.0, 9.0, 10.0].map(|d| cheap.alpha(d, 0.785, Some(3.0), 0.1)), [0.0, 0.5, 1.0, 0.5, 0.0]);
    }

    /// A light adds `ONE, ONE`; one whose color is below zero takes away by
    /// the reverse subtract (H4 Sapien 0x140C5F58F sets blend mode 0x12 for
    /// it, 0x140C5F5C2 mode 1 for the others). Only red, green and blue are
    /// written (0x140C5F5D3 writes mask 7): alpha stays as it is, and depth is
    /// never written.
    #[test]
    fn the_light_state_adds_or_takes_away_colour_alone() {
        let ones = |operation| wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation };
        let add = screen_light_state(false);
        let subtract = screen_light_state(true);
        assert_eq!(add.blend[0].state().map(|state| state.color), Some(ones(wgpu::BlendOperation::Add)));
        assert_eq!(subtract.blend[0].state().map(|state| state.color), Some(ones(wgpu::BlendOperation::ReverseSubtract)));
        for state in [&add, &subtract] {
            assert!(!state.depth_write);
            assert_eq!(state.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
            assert_ne!(state.write_mask[0] & wgpu::ColorWrites::ALPHA.bits() as u8, wgpu::ColorWrites::ALPHA.bits() as u8);
        }
    }
}
