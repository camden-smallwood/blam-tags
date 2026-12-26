//! Shadows of objects: which objects cast one in a view, how strongly, the box
//! each fills, the light's camera over it and the size of its map
//! (`c_lightmap_shadows_view::render`, Ares
//! `render/render_lightmap_shadows.cpp:1313`; Halo 3 Sapien `0x140829740`).
//!
//! One set of rules for Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary;
//! what differs between them is data ([`ObjectShadowRules`]). Whether an object
//! casts at all is `ObjectShadow::kind`. The renderer draws the maps and lays
//! them over the picture.

use blam_tags::math::real_math::{
    BoundingSphere, Plane, SphereTest, cross, distance, dot, length, minus, plus_scaled, scaled, sphere_test, unit_above,
    unit_or_unchanged as normalize,
};

use blam_tags::{TagStruct, game::GameId};

use crate::effects::effect_world::ByteAdds;
use crate::objects::object_definitions::{LightmapShadowMode, ObjectShadow, ShadowKind};
use crate::objects::object_lod_halo4::shadow_under_fade;
use crate::objects::object_placement::{ObjectIndex, ObjectType};
use crate::objects::object_states::{ObjectLight, ObjectStates};
use crate::objects::placed_state::Life;
use crate::render::rasterizer_performance_throttles::{BudgetRules, BudgetState, DistanceRange, LevelThrottles};
use crate::render::render_objects_static_lighting_halo4::Halo4ObjectLight;
use crate::render::render_objects_static_lighting_reach::ReachObjectLight;
use crate::render::render_view::{Mat4, View, look_along};

/// `k_lightmap_shadow_falloff_scale`, `k_lightmap_shadow_cutoff_scale`
/// (Ares `:176–177`).
const FALLOFF_SCALE: f32 = 2.0;
const CUTOFF_SCALE: f32 = 1.0;
/// `k_fade_interpolation_distance` (Ares `visibility_render_objects.cpp:382`):
/// radii over which a shadow fades, Halo 2 too.
const FADE_INTERPOLATION: f32 = 7.0;
/// `k_shadow_alpha_min_cutoff`; Halo 2's is higher.
const ALPHA_MIN_CUTOFF: f32 = 0.03;
const HALO2_ALPHA_MIN_CUTOFF: f32 = 0.095;
/// What a level's `shadow quality lod` is a share of: a caster this many
/// pixels wide has a map of the full side.
const FULL_MAP_PIXELS: f32 = 512.0;
/// Steps a new view's budget takes at most before it stands still.
const SETTLE_FRAMES: usize = 1000;
/// A direction shorter than this is none: the light falls straight down
/// (Reach Sapien `0x140B77C30`, Halo 4 `0x140BD6120`).
const LEAST_DIRECTION: f32 = 0.01;

/// The box a caster's shadow fills (`object_shadow_visible`, Ares `:266`):
/// axes, center and half extents (along forward, left, up). `forward` is the
/// way the light travels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowBox {
    pub forward: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    pub center: [f32; 3],
    pub extents: [f32; 3],
}

impl ShadowBox {
    /// A point of the box's own space (each axis -1..1 of its extent) in the
    /// world.
    pub fn world(&self, local: [f32; 3]) -> [f32; 3] {
        let along = plus_scaled(self.center, self.forward, local[0] * self.extents[0]);
        let across = plus_scaled(along, self.left, local[1] * self.extents[1]);
        plus_scaled(across, self.up, local[2] * self.extents[2])
    }

    /// [`Self::world`] as a 4x3 matrix, column major: places the prism's mesh.
    pub fn transform(&self) -> [f32; 12] {
        let [f, l, u] = [scaled(self.forward, self.extents[0]), scaled(self.left, self.extents[1]), scaled(self.up, self.extents[2])];
        let c = self.center;
        [f[0], f[1], f[2], l[0], l[1], l[2], u[0], u[1], u[2], c[0], c[1], c[2]]
    }

    /// The 14 faces of the prism ([`OCTAGON_QUADS`]) in box units, `(normal,
    /// distance)`, facing out: a point is inside where every
    /// `dot(normal, p) <= distance`.
    pub fn planes() -> [[f32; 4]; 14] {
        std::array::from_fn(|face| {
            let [p, q, r] = [0, 1, 2].map(|corner| OCTAGON_QUADS[face * 4 + corner].map(|c| f32::from(c) / 32767.0));
            let normal = normalize(cross(minus(q, p), minus(r, p)));
            // The box's center lies inside the prism.
            let normal = if dot(normal, p) < 0.0 { normal.map(|axis| -axis) } else { normal };
            [normal[0], normal[1], normal[2], dot(normal, p)]
        })
    }

    /// The light's camera (`setup_camera`, Ares `:470`): orthographic over the
    /// box and nothing more, `side` texels each way. The eye stands two half
    /// lengths before the box's center, so the near plane is one half length
    /// away and the far plane three. Depth is 1 at the light's side and 0 at
    /// the far end, as every view's.
    ///
    /// The camera follows the box without a step to whole texels (Halo 3 Sapien
    /// `0x1408276D0`, ODST `0x1408B4AD0`).
    pub fn camera(&self, side: u32) -> View {
        let half = self.extents[0].max(1e-4);
        let eye = plus_scaled(self.center, self.forward, -2.0 * half);
        let (near, far) = (half, 3.0 * half);
        let projection: Mat4 = [
            [1.0 / self.extents[1].max(1e-6), 0.0, 0.0, 0.0],
            [0.0, 1.0 / self.extents[2].max(1e-6), 0.0, 0.0],
            [0.0, 0.0, 1.0 / (far - near), 0.0],
            [0.0, 0.0, far / (far - near), 1.0],
        ];
        View {
            position: eye,
            view: look_along(eye, self.forward, self.up),
            projection,
            size: [side, side],
            forward: self.forward,
            ..View::default()
        }
    }
}

/// Whether the ground under `b` can be in the picture. The part of each of the
/// box's 12 edges that lies before the near plane is projected, and the bounds of
/// them all have to meet the picture's (Halo 3 Sapien `0x140827A40`, ODST
/// `0x1408B4AD0`, Reach `0x140BA61D0`).
pub fn shadow_box_in_view(view: &View, b: &ShadowBox) -> bool {
    let corners: [[f32; 4]; 8] =
        std::array::from_fn(|corner| view.clip(b.world(std::array::from_fn(|axis| if corner & (1 << axis) == 0 { -1.0 } else { 1.0 }))));
    // Depth is 1 on the near plane.
    let before = |point: &[f32; 4]| point[3] - point[2];
    let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
    for (corner, start) in corners.iter().enumerate() {
        for end in (0..3).map(|axis| corner | (1 << axis)).filter(|&end| end != corner).map(|end| &corners[end]) {
            let (from, to) = (before(start), before(end));
            if from < 0.0 && to < 0.0 {
                continue;
            }
            for (own, other, point, opposite) in [(from, to, start, end), (to, from, end, start)] {
                let across = if own < 0.0 { own / (own - other) } else { 0.0 };
                let clipped: [f32; 4] = std::array::from_fn(|axis| point[axis] + (opposite[axis] - point[axis]) * across);
                for axis in 0..2 {
                    let place = clipped[axis] / clipped[3];
                    low[axis] = low[axis].min(place);
                    high[axis] = high[axis].max(place);
                }
            }
        }
    }
    (0..2).all(|axis| low[axis] <= 1.0 && high[axis] >= -1.0)
}

/// How a game chooses who casts and what the shadow is like.
#[derive(Debug, Clone, Copy)]
pub struct ObjectShadowRules {
    /// The least a shadow falls: `z` of its direction is turned down and held to
    /// at most this (Halo 3 Sapien `0x140814F30`, ODST `0x1408B16EB`, Reach
    /// `0x140B77C30`, Halo 4 `0x140BD6120`). The object's own light keeps its
    /// direction.
    pub direction_floor: Option<f32>,
    /// A caster out of view counts while a ball of this many radii meets it.
    /// `None`: its shadow's box alone decides (Halo 4 Sapien `0x140C398A0`,
    /// Halo 2 Anniversary `0x140C33750`, called for every caster).
    pub sphere_scale: Option<f32>,
    /// How the distances of the fade change while too many cast. `limit` stands
    /// in for the level's `shadow generate count`.
    pub budget: BudgetRules,
    pub alpha: ShadowAlpha,
    pub side: ShadowSide,
    pub dead: DeadShadow,
}

impl ObjectShadowRules {
    /// Whether a caster with this sphere is near enough to the view of `planes`
    /// for its box to be asked.
    pub fn near_view(&self, planes: &[Plane], sphere: &BoundingSphere) -> bool {
        self.sphere_scale.is_none_or(|scale| {
            sphere_test(planes, &BoundingSphere { radius: sphere.radius * scale, ..*sphere }) != SphereTest::Outside
        })
    }
}

/// How a shadow fades with distance. The distance is the camera's from the
/// middle of the caster's sphere, times the view's field-of-view scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowAlpha {
    /// By the caster's size on the screen, and by how dark its light makes the
    /// shadow ([`ShadowCandidate::contrast`]).
    Halo1,
    /// Full to `fade.start`, gone 7 radii later.
    Halo2,
    /// The same, times the light's contrast.
    Halo3,
    /// Gone at a distance of its own, less the caster's radius.
    Reach,
    /// Full to `fade.start`, gone a quarter farther than twice that.
    Halo4,
}

/// Texels of a map: `clamp(int(surface x resolution), least, most)`, never
/// rounded to a multiple of 8.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowSide {
    pub surface: f32,
    pub least: u32,
    pub most: u32,
    /// Reach: twice the side.
    pub high_quality: bool,
}

/// What death changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeadShadow {
    /// Casts nothing.
    None,
    /// Gone at this share of its distance.
    Reach(f32),
    /// The camera counts as this many times as far away (Halo 4 Sapien
    /// `0x140ADEA43`).
    Distance(f32),
}

/// One object that may cast.
#[derive(Debug, Clone, Copy)]
pub struct ShadowCandidate {
    pub object: ObjectIndex,
    /// Halo 3 and ODST: how camouflage takes its shadow down.
    pub kind: ObjectType,
    /// Of the object and everything it carries.
    pub sphere: BoundingSphere,
    pub bounds: ShadowBox,
    /// Where its shadow starts to fade and where it is gone, the tag's own; both
    /// 0: the game's rule for its radius. Halo 2, 3 and ODST take the end from
    /// the radius, Halo 4 and Halo 2 Anniversary from the start, Reach has only
    /// an end.
    pub fade: DistanceRange,
    /// Of its light: 2 casts nothing, 8 fully (Halo 3, ODST). Halo CE: how dark
    /// the shadow is, 0 to 1.
    pub contrast: f32,
    pub dead: bool,
    pub blob: bool,
    /// What camouflage does to its shadow ([`CasterCamo`]).
    pub camo: CasterCamo,
    /// Halo 4 and Halo 2 Anniversary: the alphas of its model and of its
    /// imposter, which cap the shadow before the camouflage does anything
    /// (`shadow_under_fade`). Both 0 cap nothing; the other games read none.
    pub seen: [f32; 2],
}

/// Reach's shadow byte under camouflage. The object's own active camo takes
/// the fade down, gone at a fifth camouflaged (Reach Sapien 0x140AE722F into
/// the render state's shadow byte, 0x140AE7327); then the running effects'
/// camo parts add their shadow amounts to the byte (0x1405C8BC5), and the
/// shadow is cast, at byte / 255, only above 10 (0x140BA8FAE, 0x140BA90DD).
///
/// Halo 4's and Halo 2 Anniversary's object prepare clears the render info
/// (Halo 4 Sapien memset at 0x140ADF62E), writes the fade into the shadow byte
/// +0x118 (0x140ADEAA4, from 0x140ADF981), the object's own camo as a byte
/// into +0xE7 (0x140ADDE60), and with that byte not 0 scales the shadow byte
/// by (255 − it) / 255 in floats, truncated (Halo 4 0x140ADFA2C..0x140ADFA71,
/// H2A 0x140ADE15D..0x140ADE1A2). The view's render later in the frame
/// (0x140743BA5, then 0x140743D0B → 0x140C707CF) submits the effects' camo
/// parts, which add to the byte (0x140648552, H2A 0x140646442).
///
/// Halo 3 and ODST: the object's own alone, on a unit (`halo3_camouflaged`).
/// Halo CE and Halo 2: none.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CasterCamo {
    /// The object's own active camo, 0 to 1, before what effects add.
    pub own: f32,
    /// What the effects' camo parts do to the shadow byte.
    pub shadow: ByteAdds,
}

/// One that does, in this view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChosenShadow {
    /// Index in the candidates.
    pub candidate: u32,
    /// Above 0; whole steps of 1/255, as the game keeps it.
    pub alpha: f32,
    pub side: u32,
}

/// What the tags say about an object's shadow, read once per definition. How
/// each game reads it stands in `render_lightmap_shadows_reach` and `_halo4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowCasterRules {
    /// Halo 4 and Halo 2 Anniversary: a soft blot under it. Reach: false.
    pub blob: bool,
    /// Constant (a share of the map's whole depth) and slope.
    pub bias: [f32; 2],
}

impl ShadowCasterRules {
    /// The non-cinematic lightmap shadow (Halo 4 Sapien `0x140BD48B0`).
    /// Standalone dynamic casters, such as machines, have no lightmap map.
    pub fn halo4(kind: ObjectType, object: &TagStruct<'_>) -> Option<Self> {
        let object = object.holder_of("lightmap shadow mode")?;
        let shadow = ObjectShadow {
            mode: LightmapShadowMode::read(&object),
            does_not_cast: object.has_flag("flags", "does not cast shadow"),
            caster: None,
        };
        let blob = match shadow.kind(kind, false, Life::Alive, GameId::Halo4) {
            ShadowKind::Lightmap => false,
            ShadowKind::Blob => true,
            ShadowKind::None | ShadowKind::Map | ShadowKind::Volume => return None,
        };
        use super::render_lightmap_shadows_halo4::{DEPTH_BIAS, SLOPE_BIAS};
        Some(Self { blob, bias: [DEPTH_BIAS, SLOPE_BIAS] })
    }
}

/// The way an object's shadow falls: its light's, turned down and with the
/// game's least slope.
pub fn shadow_direction(light: &ObjectLight, rules: &ObjectShadowRules) -> [f32; 3] {
    const DOWN: [f32; 3] = [0.0, 0.0, -1.0];
    let direction = match light {
        ObjectLight::None => DOWN,
        ObjectLight::Halo1(light) => light.lighting.shadow_vector,
        ObjectLight::Halo2(light) => light.lighting.shadow_direction,
        ObjectLight::Halo3(light) => light.sample.dominant_direction.map(|axis| -axis),
        ObjectLight::Reach(light) => reach_direction(light),
        ObjectLight::Halo4(light) => halo4_direction(light),
    };
    let Some(direction) = unit_above(direction, LEAST_DIRECTION) else { return DOWN };
    match rules.direction_floor {
        Some(floor) => normalize([direction[0], direction[1], (-direction[2].abs()).min(floor)]),
        None => direction,
    }
}

/// How bright a color looks, as the light code of Reach and Halo 4 weighs it.
fn brightness(color: [f32; 4]) -> f32 {
    0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
}

/// The two lobes of a light, each a direction (rows 0 and 2) toward its light by
/// its color's brightness (rows 1 and 3): `s_dual_vmf_basis::GetLobeDirection`.
fn lobe_direction(lobes: &[[f32; 4]; 4]) -> [f32; 3] {
    let (first, second) = (brightness(lobes[1]), brightness(lobes[3]));
    std::array::from_fn(|axis| lobes[0][axis] * first + lobes[2][axis] * second)
}

/// `calculate_shadow_direction` (Reach Sapien `0x140B793A0`): away from the
/// sum of both lobes, each by its color's brightness, and the analytical light
/// by its color's brightness times the first lobe's mask (`terms[0][3]`).
fn reach_direction(light: &ReachObjectLight) -> [f32; 3] {
    let lobes = lobe_direction(&light.terms);
    let (toward, color) = light.analytical.unwrap_or(([0.0; 3], [0.0; 3]));
    let weight = brightness([color[0], color[1], color[2], 0.0]) * light.terms[0][3];
    let sum: [f32; 3] = std::array::from_fn(|axis| lobes[axis] + toward[axis] * weight);
    sum.map(|axis| -axis)
}

/// `calculate_shadow_direction` (Halo 4 Sapien `0x140BD6120`, H2A Sapien
/// `0x140BD5630`): the lobes mixed with the light that shines on the object by
/// itself, by how much of it arrives, and where the sun is seen nearly whole
/// the sun's own direction.
fn halo4_direction(light: &Halo4ObjectLight) -> [f32; 3] {
    /// Of the sun: seen less than this it does not count; from the second on it
    /// begins to win, and it has won the third farther.
    const SUN_COUNTS: f32 = 0.2;
    const SUN_BEGINS: f32 = 0.85;
    const SUN_SPAN: f32 = 0.1;
    let sample = light.sample.as_ref();
    let lobes = sample.map_or(light.vmf, |sample| sample.vmf);
    let lobe = lobe_direction(&lobes);
    let analytic = sample.and_then(|sample| {
        let analytic = sample.analytic?;
        let toward = if analytic.is_sun {
            unit_above(analytic.vector, 1e-6)?
        } else {
            unit_above(minus(analytic.vector, [sample.position.x, sample.position.y, sample.position.z]), 1e-6)?
        };
        // One below the object lights it from above for this purpose.
        let toward = if toward[2] < 0.0 { [0.0, 0.0, 1.0] } else { toward };
        let [r, g, b] = analytic.colour;
        Some(scaled(toward, brightness([r, g, b, 0.0])))
    });
    let analytic = analytic.unwrap_or_default();
    let toward: [f32; 3] = std::array::from_fn(|axis| lobe[axis] + (analytic[axis] - lobe[axis]) * lobes[1][3]);
    let Some(direction) = unit_above(toward, LEAST_DIRECTION) else { return [0.0, 0.0, -1.0] };
    let direction = direction.map(|axis| -axis);
    let seen = sample.and_then(|sample| sample.sun_visibility).unwrap_or(0.0);
    match light.sun {
        Some((sun, _)) if seen > SUN_COUNTS => {
            let share = ((seen - SUN_BEGINS) / SUN_SPAN).clamp(0.0, 1.0);
            std::array::from_fn(|axis| direction[axis] + (sun[axis] - direction[axis]) * share)
        }
        _ => direction,
    }
}

/// `render_lightmap_shadow_calculate_radius` (Ares `:1409`, G
/// `0x1806BDD40`) over `spheres` (the root and its descendants): the
/// largest perpendicular offset + radius (the frustum's radius) and the
/// largest axial offset + radius (the projected radius), each at least the
/// starting `radius`.
pub fn shadow_radii(center: [f32; 3], direction: [f32; 3], radius: f32, spheres: &[BoundingSphere]) -> (f32, f32) {
    let start = radius.max(2.0 * 1e-4);
    let (mut frustum, mut projected) = (start, start);
    for s in spheres {
        let delta: [f32; 3] = std::array::from_fn(|i| s.center[i] - center[i]);
        let along = dot(delta, direction);
        let across = length(std::array::from_fn(|i| delta[i] - direction[i] * along));
        frustum = frustum.max(across + s.radius);
        projected = projected.max(along.abs() + s.radius);
    }
    (frustum, projected)
}

/// The caster's box: from `center − f·Rp`, falloff `2Rp + max(|f.x|, |f.y|)`,
/// cutoff `falloff + Rp`, near width `2Rf`; the box is the cutoff long and
/// `Rf` either side `[inferred: the 0.0056-radian frustum's widening over
/// the cutoff is not added]`. Up is `f × left` (or `f × backward` when `f`
/// is within 0.9 of left), the box's left `up × f`.
pub fn shadow_box(center: [f32; 3], direction: [f32; 3], frustum_radius: f32, projected_radius: f32) -> ShadowBox {
    let mut forward = normalize(direction);
    if length(forward) == 0.0 {
        forward = [0.0, 0.0, 1.0];
    }
    let falloff = FALLOFF_SCALE * projected_radius + forward[0].abs().max(forward[1].abs());
    let cutoff = falloff + CUTOFF_SCALE * projected_radius;
    let start: [f32; 3] = std::array::from_fn(|i| center[i] - forward[i] * projected_radius);
    let global_left = [0.0, 1.0, 0.0];
    let global_backward = [-1.0, 0.0, 0.0];
    let mut up = if dot(global_left, forward).abs() < 0.9 { cross(forward, global_left) } else { cross(forward, global_backward) };
    up = normalize(up);
    if length(forward) <= 0.995 || length(up) <= 0.995 {
        forward = [0.0, 0.0, -1.0];
        up = [1.0, 0.0, 0.0];
    }
    let half = cutoff * 0.5;
    ShadowBox {
        forward,
        left: cross(up, forward),
        up,
        center: std::array::from_fn(|i| start[i] + forward[i] * half),
        extents: [half, frustum_radius, frustum_radius],
    }
}

/// The box of the shadow of `root` and everything it carries, along `direction`
/// ([`shadow_direction`]): [`shadow_radii`] over the family, then
/// [`shadow_box`].
pub fn caster_box(objects: &ObjectStates, root: ObjectIndex, direction: [f32; 3]) -> ShadowBox {
    caster_box_for(objects, root, direction, objects.objects().family(root))
}

/// The same hull from a family already indexed by the renderer.
pub fn caster_box_for(
    objects: &ObjectStates, root: ObjectIndex, direction: [f32; 3], members: impl IntoIterator<Item = ObjectIndex>,
) -> ShadowBox {
    let row = objects.row(root);
    // A root's own row holds the family's sphere: the start is its own radius.
    let own = objects.objects().definition_of(root).map_or(row.sphere.radius, |definition| definition.cull_bounds.world(&row.transform).radius);
    let center = row.sphere.center;
    let family: Vec<BoundingSphere> = members.into_iter().filter(|&member| member != root).map(|member| objects.row(member).sphere).collect();
    let forward = normalize(direction);
    let (across, along) = shadow_radii(center, forward, own, &family);
    shadow_box(center, forward, across, along)
}

/// Halo 2's, Halo 3's and ODST's fade
/// (`visibility_render_objects_compute_lod_transparency`, Ares `:383–404`): 1 up
/// to `full`, then linear to 0 over 7 radii; `cutoff` or less is 0.
fn fade_over_radii(distance: f32, full: f32, radius: f32, cutoff: f32) -> f32 {
    let span = radius * FADE_INTERPOLATION;
    let alpha = if distance <= full {
        1.0
    } else if distance < full + span {
        1.0 - (distance - full) / span
    } else {
        0.0
    };
    if alpha <= cutoff { 0.0 } else { alpha }
}

/// Halo 3's shadow alpha: the fade in a byte, times `(clamp(contrast, 2, 8) − 2)
/// / 6` in a byte again (`render_object_calculate_lod_transparency`,
/// `render_objects_static_lighting.cpp:765`).
fn halo3_alpha(distance: f32, full: f32, radius: f32, contrast: f32) -> u8 {
    let byte = (fade_over_radii(distance, full, radius, ALPHA_MIN_CUTOFF) * 255.0) as u8;
    ((contrast.clamp(2.0, 8.0) - 2.0) * (1.0 / 6.0) * f32::from(byte)) as u8
}

/// Halo 3's shadow byte of an object that is camouflaged by `own`, 0 to 1. A
/// biped's is scaled by what is left of it, and then any unit's by its
/// `active_camouflage` function, which is the same amount: a biped's goes down
/// twice, each time cut to a byte (Halo 3 Sapien `0x140815A10`, ODST
/// `0x1408B19F0`).
fn halo3_camouflaged(byte: u8, own: f32, kind: ObjectType) -> u8 {
    let times = match kind {
        ObjectType::Biped => 2,
        ObjectType::Vehicle | ObjectType::Giant => 1,
        _ => 0,
    };
    let left = 1.0 - own.clamp(0.0, 1.0);
    (0..times).fold(byte, |byte, _| (left * f32::from(byte)) as u8)
}

/// Reach's, by the distance from the caster's edge: gone at `end` world units,
/// full until the last 15 % of that, at least 1.5 units; then camouflage
/// ([`CasterCamo`]); a byte of 10 or less is nothing.
fn reach_alpha(distance: f32, end: f32, camo: &CasterCamo) -> u8 {
    let left = (end - distance) / (0.15 * end).max(1.5);
    let own = f32::from((camo.own.clamp(0.0, 1.0) * 255.0) as u8) / 255.0;
    let unseen = 1.0 - (own * 5.0).clamp(0.0, 1.0);
    let byte = camo.shadow.apply((left.clamp(0.0, 1.0) * unseen * 255.0) as u8);
    if byte <= 10 { 0 } else { byte }
}

/// Halo 4's and Halo 2 Anniversary's (`0x140ADEA2A`), capped by the object's
/// own fade `seen` before it is cut to a byte (`0x140ADEA7A` to `0x140ADEA9F`;
/// H2A Sapien `0x140ADD13A` to `0x140ADD15F`).
/// The shadow pass draws a byte above 0 (`0x140C3C245`, `0x140C3C281`).
fn halo4_alpha(distance: f32, full: f32, seen: [f32; 2]) -> u8 {
    let left = (1.0 - (distance - full) / (1.25 * full).max(3.0)).clamp(0.0, 1.0);
    (shadow_under_fade(left, seen) * 255.0) as u8
}

/// Halo 4's and Halo 2 Anniversary's shadow byte under camouflage
/// ([`CasterCamo`]): the own camo's byte scales it, then the effects add.
fn halo4_camouflaged(byte: u8, camo: &CasterCamo) -> u8 {
    let own = (camo.own.clamp(0.0, 1.0) * 255.0) as u8;
    let byte = if own == 0 { byte } else { (f32::from(byte) * ((255.0 - f32::from(own)) / 255.0)) as u8 };
    camo.shadow.apply(byte)
}

/// Halo CE's, by the caster's width in pixels and the darkness of its shadow.
fn halo1_alpha(pixels: f32, darkness: f32) -> u8 {
    let by_size = ((pixels - 30.0) / 15.0).clamp(0.0, 1.0);
    let by_light = ((darkness - 0.19) / 0.11).clamp(0.0, 1.0);
    (by_size * by_light * 255.0) as u8
}

/// The distance Reach, Halo 4 and Halo 2 Anniversary give a caster whose tag
/// names none.
fn default_reach(radius: f32) -> f32 {
    0.6 * (100.0 * radius).max(25.0)
}

/// `caster`'s alpha under the budget's `scale`.
fn alpha_of(view: &View, caster: &ShadowCandidate, rules: &ObjectShadowRules, scale: f32) -> u8 {
    let radius = caster.sphere.radius;
    let ShadowCandidate { fade, dead, .. } = *caster;
    let (mut near, mut reach) = (1.0, 1.0);
    if dead {
        match rules.dead {
            DeadShadow::None => return 0,
            DeadShadow::Reach(share) => reach = share,
            DeadShadow::Distance(times) => near = times,
        }
    }
    let unnamed = fade.start == 0.0 && fade.end == 0.0;
    let away = distance(caster.sphere.center, view.position);
    let distance = away * view.fov_scale * near;
    match rules.alpha {
        ShadowAlpha::Halo1 => halo1_alpha(view.sphere_pixels(&caster.sphere), caster.contrast),
        ShadowAlpha::Halo2 => (fade_over_radii(distance * scale, fade.start, radius, HALO2_ALPHA_MIN_CUTOFF) * 255.0) as u8,
        ShadowAlpha::Halo3 => {
            halo3_camouflaged(halo3_alpha(distance * scale, fade.start, radius, caster.contrast), caster.camo.own, caster.kind)
        }
        ShadowAlpha::Reach => {
            let end = if unnamed { default_reach(radius) } else { fade.end.max(fade.start) };
            reach_alpha((away - radius).max(0.0) * view.fov_scale, end * reach * scale, &caster.camo)
        }
        ShadowAlpha::Halo4 => {
            let full = if unnamed { default_reach(radius) } else { fade.start };
            halo4_camouflaged(halo4_alpha(distance * scale, full, caster.seen), &caster.camo)
        }
    }
}

/// The casters of a view in the order of `candidates`: near enough to it, their
/// box in it, not faded out, under the level's `shadow generate count` (0: no
/// shadows at all).
///
/// `scale` belongs to the view: it changes the fade's distances while too many
/// cast. A view's first frame takes it where it comes to rest, so a still
/// picture is right at once; then it takes one step a drawn frame, paced by its
/// own gate, which gets `dt`.
pub fn choose_shadows(
    view: &View,
    candidates: &[ShadowCandidate],
    rules: &ObjectShadowRules,
    throttles: &LevelThrottles,
    scale: &mut BudgetState,
    dt: f32,
) -> Vec<ChosenShadow> {
    if throttles.shadow_casters == 0 {
        return Vec::new();
    }
    let budget = BudgetRules { limit: throttles.shadow_casters, ..rules.budget };
    let planes = view.frustum();
    let near: Vec<(u32, &ShadowCandidate)> = (0..)
        .zip(candidates)
        .filter(|(_, caster)| {
            // Reach first tests the caster itself (Sapien 0x140A53F80).
            // Its wider sphere and box tests apply to off-screen casters.
            (rules.alpha == ShadowAlpha::Reach && sphere_test(&planes, &caster.sphere) != SphereTest::Outside)
                || (rules.near_view(&planes, &caster.sphere) && shadow_box_in_view(view, &caster.bounds))
        })
        .collect();
    let count = |scale: f32| near.iter().filter(|(_, caster)| alpha_of(view, caster, rules, scale) > 0).count();
    if !scale.started {
        scale.settle(SETTLE_FRAMES, &budget, count);
        scale.started = true;
    } else if scale.gate.due(dt) {
        let cast = count(scale.scale);
        scale.step(cast, &budget);
    }
    near.iter()
        .filter_map(|&(candidate, caster)| {
            let alpha = alpha_of(view, caster, rules, scale.scale);
            let resolution = sphere_pixels(view, caster.sphere).trunc() * throttles.shadow_quality / FULL_MAP_PIXELS;
            (alpha > 0).then(|| ChosenShadow { candidate, alpha: f32::from(alpha) / 255.0, side: map_side(rules.side, resolution) })
        })
        .collect()
}

fn map_side(rules: ShadowSide, resolution: f32) -> u32 {
    let side = ((rules.surface * resolution) as i64).clamp(i64::from(rules.least), i64::from(rules.most)) as u32;
    if rules.high_quality { side * 2 } else { side }
}

/// A sphere's width in pixels: `2 x radius x projection scale / max(depth, 0.1)`.
pub fn sphere_pixels(view: &View, sphere: BoundingSphere) -> f32 {
    view.sphere_pixels(&sphere)
}

/// `shadow_octagon_quad_vertices` (Ares `:178`, `0x180EC14D0`): 14 quads in
/// box-local shorts, which `shadow_geometry` scales by the extents and
/// places by the box (`render_mesh_submit_rigid_matrix`, compression scale
/// = extents).
pub const OCTAGON_QUADS: [[i16; 3]; 56] = [
    [32767, 32767, 13573], [32767, 13573, 32767], [32767, 13573, -32767], [32767, 32767, -13573],
    [32767, 13573, 32767], [32767, -13573, 32767], [32767, -13573, -32767], [32767, 13573, -32767],
    [32767, -13573, 32767], [32767, -32767, 13573], [32767, -32767, -13573], [32767, -13573, -32767],
    [-21845, 32767, 13573], [-21845, 32767, -13573], [-32767, 13573, -32767], [-32767, 13573, 32767],
    [-32767, 13573, 32767], [-32767, 13573, -32767], [-32767, -13573, -32767], [-32767, -13573, 32767],
    [-32767, -13573, 32767], [-32767, -13573, -32767], [-21845, -32767, -13573], [-21845, -32767, 13573],
    [32767, 32767, 13573], [32767, 32767, -13573], [-21845, 32767, -13573], [-21845, 32767, 13573],
    [32767, -32767, 13573], [-21845, -32767, 13573], [-21845, -32767, -13573], [32767, -32767, -13573],
    [32767, 13573, 32767], [-32767, 13573, 32767], [-32767, -13573, 32767], [32767, -13573, 32767],
    [32767, 13573, -32767], [32767, -13573, -32767], [-32767, -13573, -32767], [-32767, 13573, -32767],
    [32767, 13573, 32767], [32767, 32767, 13573], [-21845, 32767, 13573], [-32767, 13573, 32767],
    [32767, -13573, -32767], [32767, -32767, -13573], [-21845, -32767, -13573], [-32767, -13573, -32767],
    [32767, 32767, -13573], [32767, 13573, -32767], [-32767, 13573, -32767], [-21845, 32767, -13573],
    [32767, -13573, 32767], [-32767, -13573, 32767], [-21845, -32767, 13573], [32767, -32767, 13573],
];

/// The prism's 56 corners (14 quads) in the world.
#[cfg(any(test, feature = "test-support"))]
pub fn shadow_prism(b: &ShadowBox) -> Vec<[f32; 3]> {
    OCTAGON_QUADS.iter().map(|v| b.world(v.map(|c| f32::from(c) / 32767.0))).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use blam_tags::math::real_math::plane_distance;
    use crate::geometry::geometry_sampling::Sh9Light;
    use crate::render::rasterizer_performance_throttles::BudgetRestore;
    use crate::render::render_objects_static_lighting::Halo3ObjectLight;
    use crate::render::render_view::reversed_projection;

    const RULES: ObjectShadowRules = ObjectShadowRules {
        direction_floor: Some(-0.1),
        sphere_scale: Some(3.0),
        budget: BudgetRules {
            limit: 5,
            over_twice: 1.1,
            over: 1.01,
            restore: BudgetRestore::Blend { keep: 0.99, add: 0.01 },
            least: 1.0,
            most: f32::MAX,
            dead_band: 1,
        },
        alpha: ShadowAlpha::Halo3,
        side: ShadowSide { surface: 512.0, least: 16, most: 512, high_quality: false },
        dead: DeadShadow::None,
    };

    #[test]
    fn halo_3s_alpha_follows_the_lod_rule_and_the_contrast() {
        // Full to 10, radius 1: gone at 17.
        assert_eq!(halo3_alpha(5.0, 10.0, 1.0, 8.0), 255);
        assert_eq!(halo3_alpha(13.5, 10.0, 1.0, 8.0), 127, "half way down the 7-radius ramp");
        assert_eq!(halo3_alpha(17.0, 10.0, 1.0, 8.0), 0);
        assert_eq!(halo3_alpha(16.9, 10.0, 1.0, 8.0), 0, "0.014 is under the 0.03 cutoff");
        // Flat lighting casts nothing; contrast 5 halves it.
        assert_eq!(halo3_alpha(5.0, 10.0, 1.0, 2.0), 0);
        assert_eq!(halo3_alpha(5.0, 10.0, 1.0, 5.0), 127);
    }

    #[test]
    fn the_later_games_fade_by_their_own_distances() {
        // Halo 4: full to 10, gone 12.5 farther; at least 3.
        let alpha = |distance, full| halo4_alpha(distance, full, [0.0; 2]);
        assert_eq!([alpha(10.0, 10.0), alpha(16.25, 10.0), alpha(22.5, 10.0)], [255, 127, 0]);
        assert_eq!([alpha(1.0, 1.0), alpha(2.5, 1.0), alpha(4.0, 1.0)], [255, 127, 0]);
        // Reach: gone at 20, the last 3 units a ramp.
        let none = CasterCamo::default();
        assert_eq!([reach_alpha(17.0, 20.0, &none), reach_alpha(18.5, 20.0, &none), reach_alpha(20.0, 20.0, &none)], [255, 127, 0]);
        assert_eq!(reach_alpha(19.9, 20.0, &none), 0, "a byte of 8 is nothing");
    }

    /// Reach Sapien 0x140AE722F: the own camo takes the fade down by five
    /// times itself; 0x1405C8BC5: the effects' shadow amounts add to the byte
    /// after; 0x140BA8FAE: 10 or less casts nothing.
    #[test]
    fn reach_camouflage_takes_the_shadow_down_and_effects_add_to_it() {
        let camo = |own: f32, adds: &[i32]| CasterCamo { own, shadow: adds.iter().fold(ByteAdds::NONE, |shadow, add| shadow.then(*add)) };
        assert_eq!(reach_alpha(0.0, 20.0, &camo(0.0, &[])), 255, "control");
        assert!((129..=130).contains(&reach_alpha(0.0, 20.0, &camo(0.1, &[]))), "a tenth camouflaged (byte 25): about half");
        assert_eq!(reach_alpha(0.0, 20.0, &camo(0.2, &[])), 0, "a fifth: none");
        assert_eq!(reach_alpha(0.0, 20.0, &camo(0.0, &[-200])), 55);
        assert_eq!(reach_alpha(0.0, 20.0, &camo(0.0, &[-250])), 0, "a byte of 5 is nothing");
        assert_eq!(reach_alpha(0.0, 20.0, &camo(1.0, &[100])), 100, "an effect gives a camouflaged object its shadow back");
        assert_eq!(reach_alpha(20.0, 20.0, &camo(0.0, &[300, -100])), 155, "held at 255 before the next add");
    }

    /// Halo 4 Sapien 0x140ADFA2C..0x140ADFA71 (H2A 0x140ADE15D..0x140ADE1A2):
    /// the own camo's byte scales the shadow byte by (255 − it) / 255, nothing
    /// at all for full camo; 0x140648552: the effects' shadow amounts add
    /// after, held to 0..255.
    #[test]
    fn halo4_camouflage_scales_the_shadow_and_effects_add_to_it() {
        let camo = |own: f32, adds: &[i32]| CasterCamo { own, shadow: adds.iter().fold(ByteAdds::NONE, |shadow, add| shadow.then(*add)) };
        assert_eq!(halo4_camouflaged(255, &camo(0.0, &[])), 255, "control");
        // 0.5 is byte 127: 200 · 128 / 255 = 100.4, truncated.
        assert_eq!(halo4_camouflaged(200, &camo(0.5, &[])), 100);
        assert_eq!(halo4_camouflaged(200, &camo(1.0, &[])), 0, "full camo: none");
        assert_eq!(halo4_camouflaged(200, &camo(1.0, &[60])), 60, "an effect gives a camouflaged object its shadow back");
        assert_eq!(halo4_camouflaged(100, &camo(0.0, &[-150])), 0);
        assert_eq!(halo4_camouflaged(200, &camo(0.0, &[100, -50])), 205, "held at 255 before the next add");
    }

    /// Halo 4 Sapien 0x140ADEA7A..0x140ADEA9F caps the shadow by the object's
    /// fade before the byte is cut, the camouflage scales it and the effects
    /// add to it: an effect's add lifts a faded object's shadow past its fade.
    #[test]
    fn halo4_caps_the_shadow_by_its_fade_before_camouflage() {
        let camo = |own: f32, adds: &[i32]| CasterCamo { own, shadow: adds.iter().fold(ByteAdds::NONE, |shadow, add| shadow.then(*add)) };
        let byte = |seen, own, adds: &[i32]| halo4_camouflaged(halo4_alpha(0.0, 10.0, seen), &camo(own, adds));
        assert_eq!(byte([0.0; 2], 0.0, &[]), 255, "control");
        assert_eq!(byte([0.4, 0.0], 0.0, &[]), 102);
        assert_eq!(byte([0.4, 0.0], 0.0, &[100]), 202, "the effect adds over the fade");
        assert_eq!(byte([0.4, 0.0], 0.5, &[]), 51, "the camouflage scales what the fade left");
        assert_eq!(byte([0.3, 0.7], 0.0, &[]), 255, "a hand-over is whole");
    }

    /// Reach Sapien `0x140B793A0` weighs the analytical light in, by its
    /// brightness times the first lobe's mask: the lobes alone are not the way.
    #[test]
    fn a_reach_shadow_falls_away_from_the_lobes_and_the_analytical_light() {
        use crate::render::render_objects_static_lighting::studio_light;
        use crate::render::render_objects_static_lighting_reach::reach_shadow_direction_at;
        let free = ObjectShadowRules { direction_floor: None, ..RULES };
        for angle in [0.0, 1.0, -2.5] {
            let got = shadow_direction(&studio_light(GameId::HaloReach, angle), &free);
            let told = reach_shadow_direction_at(angle);
            assert!((0..3).all(|axis| (got[axis] - told[axis]).abs() < 1e-5), "{got:?} {told:?}");
        }
        let ObjectLight::Reach(light) = studio_light(GameId::HaloReach, 0.0) else { unreachable!() };
        let mut dark_lobes = *light;
        for row in [1, 3] {
            dark_lobes.terms[row] = [0.0; 4];
        }
        dark_lobes.terms[0][3] = 1.0;
        dark_lobes.analytical = Some(([0.6, 0.0, 0.8], [1.0; 3]));
        let got = shadow_direction(&ObjectLight::Reach(Arc::new(dark_lobes)), &free);
        assert!((got[0] + 0.6).abs() < 1e-5 && got[1].abs() < 1e-5 && (got[2] + 0.8).abs() < 1e-5, "{got:?}");
    }

    #[test]
    fn the_side_follows_the_resolution() {
        assert_eq!([1.5, 0.5, 0.1, 0.001].map(|resolution| map_side(RULES.side, resolution)), [512, 256, 51, 16]);
        assert_eq!(map_side(ShadowSide { high_quality: true, ..RULES.side }, 0.5), 512);
    }

    /// Lit from straight above, the box hangs below the object: the camera
    /// sits above it looking down, the object's center lands mid-map in
    /// depth 0..1, and its whole sphere fits the map.
    #[test]
    fn a_caster_lit_from_above_gets_a_box_below_and_a_camera_above() {
        let center = [10.0, 20.0, 5.0];
        let down = [0.0, 0.0, -1.0];
        let (rf, rp) = shadow_radii(center, down, 1.0, &[BoundingSphere { center, radius: 1.0 }]);
        assert_eq!((rf, rp), (1.0, 1.0));
        let b = shadow_box(center, down, rf, rp);
        // From 1 above the center, 3 long (2·1 + 0 + 1): its center 0.5 below.
        assert!((b.extents[0] - 1.5).abs() < 1e-5);
        assert!((b.center[2] - 4.5).abs() < 1e-5, "{:?}", b.center);
        assert!(dot(b.up, b.forward).abs() < 1e-5 && dot(b.left, b.forward).abs() < 1e-5);
        let v = b.camera(128);
        assert!(v.position[2] > center[2], "the camera is above");
        let clip = v.clip(center);
        assert!(clip[0].abs() < 1e-4 && clip[1].abs() < 1e-4);
        assert!((0.0..=1.0).contains(&(clip[2] / clip[3])));
        for edge in [[11.0, 20.0, 5.0], [10.0, 21.0, 5.0], [9.0, 19.0, 5.0]] {
            let c = v.clip(edge);
            assert!(c[0].abs() <= 1.0 + 1e-4 && c[1].abs() <= 1.0 + 1e-4, "{edge:?} → {c:?}");
        }
        // The ground 1.9 below the center is still in front of the far plane;
        // 4 below is past it.
        let ground = v.clip([10.0, 20.0, 3.1]);
        assert!(ground[2] / ground[3] > 0.0);
        let past = v.clip([10.0, 20.0, 1.0]);
        assert!(past[2] / past[3] < 0.0);
        // A sideways light pushes the box out by max(|f.x|, |f.y|).
        let side = shadow_box(center, normalize([1.0, 0.0, -1.0]), rf, rp);
        assert!(side.extents[0] > b.extents[0]);
    }

    /// The camera's picture is the box, corner for corner: left and up are the
    /// edges of the map, depth is 1 where the light comes in and 0 at the end.
    #[test]
    fn a_boxs_camera_covers_exactly_the_box() {
        let b = ShadowBox {
            forward: [0.0, 0.0, -1.0],
            left: [0.0, 1.0, 0.0],
            up: [1.0, 0.0, 0.0],
            center: [4.0, -2.0, 7.0],
            extents: [3.0, 2.0, 1.5],
        };
        let v = b.camera(256);
        assert_eq!(v.size, [256, 256]);
        let at = |local| {
            let c = v.clip(b.world(local));
            [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
        };
        let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5);
        assert!(near(at([0.0, 0.0, 0.0]), [0.0, 0.0, 0.5]), "{:?}", at([0.0, 0.0, 0.0]));
        assert!(near(at([-1.0, 0.0, 1.0]), [0.0, 1.0, 1.0]), "{:?}", at([-1.0, 0.0, 1.0]));
        assert!(near(at([1.0, 0.0, -1.0]), [0.0, -1.0, 0.0]), "{:?}", at([1.0, 0.0, -1.0]));
        let across = at([0.0, 1.0, 0.0]);
        assert!((across[0].abs() - 1.0).abs() < 1e-5 && across[1].abs() < 1e-5, "{across:?}");
        // The matrix that places the prism says the same as `world`.
        let placed = blam_tags::math::matrix_math::transform_point(&b.transform(), [0.5, -0.25, 1.0]);
        assert!(near(placed, b.world([0.5, -0.25, 1.0])));
    }

    #[test]
    fn a_childs_sphere_widens_the_box() {
        let center = [0.0; 3];
        let child = BoundingSphere { center: [3.0, 0.0, 0.0], radius: 0.5 };
        let (rf, rp) = shadow_radii(center, [0.0, 0.0, -1.0], 1.0, &[BoundingSphere { center, radius: 1.0 }, child]);
        assert_eq!((rf, rp), (3.5, 1.0), "across the direction it widens, along it not");
    }

    #[test]
    fn the_prism_stays_inside_the_box() {
        let b = shadow_box([0.0; 3], [0.0, 0.0, -1.0], 2.0, 1.0);
        let prism = shadow_prism(&b);
        assert_eq!(prism.len(), 56);
        for p in prism {
            let d = minus(p, b.center);
            assert!(dot(d, b.forward).abs() <= b.extents[0] + 1e-4);
            assert!(dot(d, b.left).abs() <= b.extents[1] + 1e-4);
            assert!(dot(d, b.up).abs() <= b.extents[2] + 1e-4);
        }
    }

    /// Every corner of the prism lies on or behind each of its faces, and the
    /// box's own corner is cut off.
    #[test]
    fn the_prisms_planes_face_out() {
        let planes = ShadowBox::planes();
        let ahead = |p: [f32; 3]| planes.iter().map(|plane| plane_distance(plane, p)).fold(f32::MIN, f32::max);
        for corner in OCTAGON_QUADS {
            assert!(ahead(corner.map(|c| f32::from(c) / 32767.0)) <= 2e-4, "{corner:?}");
        }
        assert!(ahead([0.0; 3]) < 0.0 && ahead([1.0, 1.0, 1.0]) > 0.1);
    }

    /// A light from below throws the shadow down, and never flatter than the
    /// game's least slope; without a light it falls straight down.
    #[test]
    fn a_shadow_falls_at_least_the_games_slope() {
        assert_eq!(shadow_direction(&ObjectLight::None, &RULES), [0.0, 0.0, -1.0]);
        let light = |falls: [f32; 3]| {
            let sample = Sh9Light { dominant_direction: falls.map(|axis| -axis), ..Sh9Light::default() };
            ObjectLight::Halo3(Arc::new(Halo3ObjectLight::new(sample)))
        };
        let up = shadow_direction(&light([0.6, 0.0, 0.8]), &RULES);
        assert!((up[0] - 0.6).abs() < 1e-6 && (up[2] + 0.8).abs() < 1e-6, "{up:?}");
        let flat = shadow_direction(&light([1.0, 0.0, 0.0]), &RULES);
        assert!((flat[2] / flat[0] + 0.1).abs() < 1e-6 && (length(flat) - 1.0).abs() < 1e-6, "{flat:?}");
        let short = shadow_direction(&light([0.001, 0.0, 0.0]), &RULES);
        assert_eq!(short, [0.0, 0.0, -1.0]);
    }

    /// Looks along +X from the origin.
    fn camera() -> View {
        View {
            position: [0.0; 3],
            view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 1.0, 0.01, None),
            size: [512, 512],
            forward: [1.0, 0.0, 0.0],
            fov_scale: 1.0,
            ..View::default()
        }
    }

    /// The box of an object behind the camera whose shadow reaches in front of
    /// it is in view; one that stays behind is not.
    #[test]
    fn a_box_counts_by_itself() {
        let forward = normalize([1.0, 0.0, -0.1]);
        let b = shadow_box([-6.0, 0.0, 0.5], forward, 1.0, 1.0);
        assert!(!shadow_box_in_view(&camera(), &b));
        let long = ShadowBox { extents: [6.0, 1.0, 1.0], ..b };
        assert!(shadow_box_in_view(&camera(), &long));
    }

    /// One across the camera's plane, all of whose part before the camera lies to
    /// the left of the picture, is out of view. Its corners behind the camera are
    /// inside the plane of the left side, so no single plane parts the two.
    #[test]
    fn a_box_beside_the_camera_is_out_of_view() {
        let eye = camera();
        let beside = ShadowBox {
            forward: normalize([1.0, 1.0, 0.0]),
            left: normalize([-1.0, 1.0, 0.0]),
            up: [0.0, 0.0, 1.0],
            center: [-2.0, 0.0, 0.0],
            extents: [4.0, 0.2, 0.5],
        };
        let parted = eye.frustum().iter().any(|plane| {
            (0..8).all(|corner| plane_distance(plane, beside.world(std::array::from_fn(|axis| if corner & (1 << axis) == 0 { -1.0 } else { 1.0 }))) > 0.0)
        });
        assert!(!parted, "control: the planes alone keep it");
        assert!(!shadow_box_in_view(&eye, &beside));
    }

    #[test]
    fn reach_keeps_a_visible_caster_even_when_its_shadow_box_misses() {
        let eye = camera();
        let caster = ShadowCandidate {
            object: ObjectIndex(0),
            kind: ObjectType::Biped,
            sphere: BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 },
            bounds: shadow_box([-6.0, 0.0, 0.0], [0.0, 0.0, -1.0], 1.0, 1.0),
            fade: DistanceRange { start: 20.0, end: 20.0 },
            contrast: 8.0,
            dead: false,
            blob: false,
            camo: CasterCamo::default(),
            seen: [0.0; 2],
        };
        let throttles = LevelThrottles {
            set: Default::default(),
            shadow_casters: 5,
            shadow_quality: 1.0,
            screen_lights: 0,
            rerender_lights: 0,
            inline_lights: 0,
            forward_lights: 0,
        };
        let choose = |alpha, caster| choose_shadows(
            &eye, &[caster], &ObjectShadowRules { alpha, ..RULES }, &throttles, &mut BudgetState::default(), 0.0,
        );
        assert!(!shadow_box_in_view(&eye, &caster.bounds));
        assert_eq!(choose(ShadowAlpha::Reach, caster).len(), 1);
        assert!(choose(ShadowAlpha::Halo3, caster).is_empty());
        let off_screen = ShadowCandidate { sphere: BoundingSphere { center: [-2.0, 0.0, 0.0], radius: 1.0 }, ..caster };
        assert!(choose(ShadowAlpha::Reach, off_screen).is_empty());
    }

    /// Halo 4 asks the box alone: a caster whose own ball, three times as large,
    /// is still out of view casts while its shadow's box shows.
    #[test]
    fn halo_4_goes_by_the_box_without_a_ball_around_the_caster() {
        let eye = camera();
        // 3.5 radii behind the camera, its shadow falling forward 7 radii.
        let caster = ShadowCandidate {
            object: ObjectIndex(0),
            kind: ObjectType::Vehicle,
            sphere: BoundingSphere { center: [-3.5, 0.0, 0.0], radius: 1.0 },
            bounds: ShadowBox { forward: [1.0, 0.0, 0.0], left: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0], center: [0.0; 3], extents: [3.5, 1.0, 1.0] },
            fade: DistanceRange { start: 20.0, end: 20.0 },
            contrast: 8.0,
            dead: false,
            blob: false,
            camo: CasterCamo::default(),
            seen: [0.0; 2],
        };
        let throttles = LevelThrottles {
            set: Default::default(),
            shadow_casters: 5,
            shadow_quality: 1.0,
            screen_lights: 0,
            rerender_lights: 0,
            inline_lights: 0,
            forward_lights: 0,
        };
        let count = |sphere_scale| {
            let rules = ObjectShadowRules { alpha: ShadowAlpha::Halo4, sphere_scale, ..RULES };
            choose_shadows(&eye, &[caster], &rules, &throttles, &mut BudgetState::default(), 0.0).len()
        };
        assert_eq!(count(None), 1);
        assert_eq!(count(Some(3.0)), 0, "control: the older games' ball leaves it out");
    }

    #[test]
    fn halo_3_camouflage_takes_a_bipeds_shadow_down_twice() {
        let of = |own, kind| halo3_camouflaged(255, own, kind);
        assert_eq!(of(0.0, ObjectType::Biped), 255, "control");
        assert_eq!(of(0.5, ObjectType::Biped), 63, "255 to 127 to 63");
        assert_eq!(of(0.5, ObjectType::Vehicle), 127);
        assert_eq!(of(0.5, ObjectType::Giant), 127);
        assert_eq!(of(1.0, ObjectType::Biped), 0);
        assert_eq!(of(1.0, ObjectType::Crate), 255, "no unit");
        let caster = ShadowCandidate {
            object: ObjectIndex(0),
            kind: ObjectType::Biped,
            sphere: BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 },
            bounds: shadow_box([10.0, 0.0, 0.0], [0.0, 0.0, -1.0], 1.0, 1.0),
            fade: DistanceRange { start: 12.0, end: 0.0 },
            contrast: 8.0,
            dead: false,
            blob: false,
            camo: CasterCamo { own: 0.5, shadow: ByteAdds::NONE },
            seen: [0.0; 2],
        };
        assert_eq!(alpha_of(&camera(), &caster, &RULES, 1.0), 63);
    }

    #[test]
    fn a_dead_objects_shadow_goes_by_the_games_rule() {
        let caster = ShadowCandidate {
            object: ObjectIndex(0),
            kind: ObjectType::Biped,
            sphere: BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 },
            bounds: shadow_box([10.0, 0.0, 0.0], [0.0, 0.0, -1.0], 1.0, 1.0),
            fade: DistanceRange { start: 12.0, end: 12.0 },
            contrast: 8.0,
            dead: true,
            blob: false,
            camo: CasterCamo::default(),
            seen: [0.0; 2],
        };
        let of = |alpha, dead| alpha_of(&camera(), &caster, &ObjectShadowRules { alpha, dead, ..RULES }, 1.0);
        assert_eq!(of(ShadowAlpha::Halo3, DeadShadow::None), 0);
        assert_eq!(of(ShadowAlpha::Reach, DeadShadow::Reach(1.0)), 255);
        assert_eq!(of(ShadowAlpha::Reach, DeadShadow::Reach(0.3)), 0, "gone at 3.6 from its edge");
        assert_eq!(of(ShadowAlpha::Halo4, DeadShadow::Distance(1.0)), 255);
        assert_eq!(of(ShadowAlpha::Halo4, DeadShadow::Distance(3.0)), 0, "30 away is past 12 and 15 more");
    }

    #[test]
    fn halo4_lightmap_rules_distinguish_blob_and_dynamic_only_objects() {
        let tag = |group| blam_tags::TagFile::new(blam_tags::test_kits::definition(&format!("halo4_mcc/{group}.json"))).expect("object definition");
        let machine = tag("device_machine");
        let crate_tag = tag("crate");
        let biped = tag("biped");
        assert!(ShadowCasterRules::halo4(ObjectType::Machine, &machine.root()).is_none());
        assert!(ShadowCasterRules::halo4(ObjectType::Crate, &crate_tag.root()).is_some_and(|rules| rules.blob));
        assert!(ShadowCasterRules::halo4(ObjectType::Biped, &biped.root()).is_some_and(|rules| !rules.blob));
    }

    /// With the Halo 4 kit: `ca_gore_valley`'s casting roots (crates and
    /// vehicles, 89 by the census) take their light from the level's samples,
    /// so their shadows fall by them: each a unit vector, some not straight
    /// down. The control: an object without light falls straight down.
    /// (Ported from Baboon `next/games/halo4/shadows.rs`.)
    #[test]
    fn gore_valley_casters_follow_their_samples() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::CreationOptions;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let scenario = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
        let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
        let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
        let mut states = ObjectStates::new(Arc::clone(&loaded.objects), &ObjectClips::new(&tags));
        loaded.lighter.light_all(&mut states);
        // Halo 4 falls at least 0.4 down (Halo 4 Sapien 0x140BD6120).
        let rules = ObjectShadowRules { direction_floor: Some(-0.4), ..RULES };
        let casting: Vec<ObjectIndex> = loaded.objects.iter().filter(|(_, object)| object.parent.is_none() && object.casts_shadow).map(|(index, _)| index).collect();
        let lit = casting.iter().filter(|&&index| matches!(states.row(index).light, ObjectLight::Halo4(_))).count();
        let directions: Vec<[f32; 3]> = casting.iter().map(|&index| shadow_direction(&states.row(index).light, &rules)).collect();
        let slanted = directions.iter().filter(|direction| direction[2] > -0.999).count();
        eprintln!("ca_gore_valley: {} casting roots, {lit} lit by samples, {slanted} not straight down", casting.len());
        assert!(casting.len() >= 50, "the census counts 89 casters");
        assert!(lit > 0, "no caster is lit by the samples");
        assert!(directions.iter().all(|d| ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - 1.0).abs() < 1e-3));
        assert!(slanted > 0, "every direction straight down: the samples did not reach the casters");
        assert_eq!(shadow_direction(&ObjectLight::None, &rules), [0.0, 0.0, -1.0], "the control: no light, straight down");
    }
}
