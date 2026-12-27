//! How far an object is drawn, and as what: its fade, its levels of detail,
//! the model or imposter that stands in for it far away, its shadow, and the
//! small parts and placed pieces that leave before it does.
//!
//! [`ObjectDistances::read`] takes the distances of a `.model` (Halo CE: the
//! gbxmodel) and fills in what the tag leaves open, as the game's load step
//! does; most models store nothing. [`ObjectDistances::lod`] answers for one
//! object in one view. [`DistanceScales`] has every factor there is between
//! the two; nothing else scales a distance.
//!
//! The retail games multiply the fades by their video settings (3 at the
//! highest). Sapien has no such settings: the step that would do it is never
//! reached (Reach Sapien 0x1403EE580, ODST Sapien 0x140028520 return 0).

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::BoundingSphere;

use crate::objects::object_bounds::ObjectBounds;
use crate::objects::object_lod_halo4;
use crate::render::render_view::View;
use crate::visibility::visibility_collection::{center_lod_distance, collection_lod_scale, object_lod_distance};

/// `ε` of the load steps and the ramps, from Halo 3 on.
pub(super) const LOD_EPSILON: f32 = 0.000_1;

/// The distances of an object's model after the game's load step, in world
/// units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObjectDistances {
    /// Drawn whole at any distance.
    None,
    /// Halo CE: sizes in pixels, `super low` to `super high`. Below the first
    /// the object is not drawn; the others are where a finer level starts.
    Pixels { cutoffs: [f32; 5] },
    /// Halo 2. `levels`: `reduce to L1` to `L5`, farthest first. `fade`: begin
    /// and disappear, 0 for a model that never leaves. `shadow`: where the
    /// shadow starts to fade, one of `levels` or infinite.
    Halo2 { levels: [f32; 5], fade: [f32; 2], shadow: f32 },
    /// Halo 3 and ODST. `reduce_to_l1`: from here the far model is drawn where
    /// there is one (`far_model`), and the shadow fades. `instances`: `instance
    /// disappear distance` as stored, 0 for the default.
    Halo3 { begin: f32, disappear: f32, reduce_to_l1: f32, instances: f32, far_model: bool },
    /// Reach, Halo 4 and Halo 2 Anniversary.
    Reach(ReachModelLod),
}

/// The only factors applied after the load: what the view and the level say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceScales {
    /// The view's distance multiplier: [`collection_lod_scale`] for Reach,
    /// [`View::fov_scale`] elsewhere.
    pub fov: f32,
    /// The `object fade modifier` of the level's performance throttle, 1
    /// without one.
    pub throttle: f32,
    /// Reach's `object detail fade modifier`, 1 without one.
    pub detail: f32,
    /// Reach's `object imposter cutoff offset`, 0 without one.
    pub cutoff_offset: f32,
    /// `DeadRules::fade_distance` for a unit placed dead, else 1.
    pub dead: f32,
    /// The scale that keeps the number of shadows in its budget, else 1. In
    /// Reach a factor on how far a shadow reaches, times
    /// `DeadRules::shadow_reach` for a dead unit; in the other games one on the
    /// distance to it, times `DeadRules::shadow_fade`.
    pub shadow: f32,
}

impl Default for DistanceScales {
    fn default() -> Self {
        Self { fov: 1.0, throttle: 1.0, detail: 1.0, cutoff_offset: 0.0, dead: 1.0, shadow: 1.0 }
    }
}

/// What one view shows of one object by distance alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectLod {
    /// Alpha of the model; 0: not drawn. Halo CE, Halo 2 and Reach draw it
    /// whole or not at all, so there it is 1 or 0.
    pub near: f32,
    /// Alpha of the far model or imposter. Both 0: the object is gone.
    pub far: f32,
    pub shadow: f32,
    /// Halo CE 0 to 4, Halo 2 1 to 5 (`L5` to `L1`), Halo 3 and ODST 0 for
    /// the near model or 1 for the far model, else 0.
    /// For Halo CE and Halo 2, the slot of `ModelPermutation::sections` is
    /// the last less this one.
    pub level: u8,
    /// Reach on: alphas of the parts flagged `draw cull distance medium` and
    /// `draw cull distance close`. A part leaves whole at 0; until then it has
    /// the model's alpha.
    pub detail: [f32; 2],
}

impl ObjectLod {
    const WHOLE: Self = Self { near: 1.0, far: 0.0, shadow: 1.0, level: 0, detail: [1.0; 2] };
}

impl ObjectDistances {
    /// The distances in the root struct of a `.model`, or in that of Halo CE's
    /// gbxmodel. From Reach on `bounds` is the model's runtime sphere, that of
    /// its render model's compression bounds, from which the unset ones are
    /// made; the older games take none of it.
    ///
    /// Campaign Evolved and Halo 5 draw objects by rules of their own, which
    /// were not read.
    pub fn read(model: &TagStruct<'_>, bounds: &ObjectBounds, game: GameId) -> Self {
        match game {
            GameId::HaloCe => Self::halo1(model),
            GameId::Halo2 => Self::halo2(model),
            GameId::Halo3 | GameId::Halo3Odst => {
                let [begin, disappear] = fade_or_radii(model);
                Self::Halo3 {
                    begin,
                    disappear,
                    reduce_to_l1: model.real("reduce to L1"),
                    instances: model.real("instance disappear distance"),
                    far_model: model.reference("lod_render_model").is_some(),
                }
            }
            GameId::HaloReach => Self::Reach(ReachModelLod::read(model, bounds.radius, LodRule::Reach)),
            GameId::Halo4 | GameId::Halo2Amp => Self::Reach(ReachModelLod::read(model, bounds.radius, LodRule::Halo4)),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::None,
        }
    }

    /// `render_model` (Sapien 0x580EE0): a model smaller than its `super-low
    /// cutoff` is not drawn, and every one is drawn at its finest level but the
    /// one with this checksum of its nodes, a10's cryotube.
    fn halo1(model: &TagStruct<'_>) -> Self {
        const PICKS_ITS_LEVEL: i64 = 0x0206_A16D;
        let own = |name: &str| if model.int("node list checksum") == PICKS_ITS_LEVEL { model.real(name) } else { 0.0 };
        // The file has them the other way round (0x5A0C18).
        Self::Pixels {
            cutoffs: [
                model.real("super-low cutoff"),
                own("low detail cutoff"),
                own("medium detail cutoff"),
                own("high detail cutoff"),
                own("super-high detail cutoff"),
            ],
        }
    }

    /// The step of Halo 2's `model` (0x6BA600): distances that do not start
    /// above 0 or do not descend are replaced (0x6BA6AC to 0x6BA73C).
    fn halo2(model: &TagStruct<'_>) -> Self {
        let stored = ["reduce to L1", "reduce to L2", "reduce to L3", "reduce to L4", "reduce to L5"].map(|name| model.real(name));
        let levels = if stored[0] > 0.0 && stored.is_sorted_by(|farther, nearer| farther >= nearer) { stored } else { [10.0, 8.0, 6.0, 4.0, 2.0] };
        let shadow = match &*model.option("shadow fade distance") {
            "fade at super high detail level" => levels[4],
            "fade at high detail level" => levels[3],
            "fade at medium detail level" => levels[2],
            "fade at low detail level" => levels[1],
            // `fade at super low detail level` and `fade never`.
            _ => f32::INFINITY,
        };
        Self::Halo2 { levels, fade: fade_or_radii(model), shadow }
    }

    /// Without a model or imposter for far away, whatever the tag names: it did
    /// not load, or does not fit.
    pub(super) fn without_far_model(self) -> Self {
        match self {
            Self::Halo3 { begin, disappear, reduce_to_l1, instances, far_model: _ } => {
                Self::Halo3 { begin, disappear, reduce_to_l1, instances, far_model: false }
            }
            Self::Reach(lod) => Self::Reach(ReachModelLod { imposter_model: false, ..lod }),
            Self::None | Self::Pixels { .. } | Self::Halo2 { .. } => self,
        }
    }

    /// Where the pieces a model places as instances are gone, as
    /// `FadeRange::object_instance` takes it; 0 is its default. ODST Sapien
    /// 0x14085DFE0, Reach Sapien 0x140AE6EF0.
    pub fn instance_disappear(&self) -> f32 {
        match self {
            Self::Halo3 { instances, .. } => *instances,
            Self::Reach(lod) => lod.instance_disappear,
            Self::None | Self::Pixels { .. } | Self::Halo2 { .. } => 0.0,
        }
    }

    /// What `view` shows of an object whose sphere is `sphere`. Up to ODST a
    /// family goes by its root's distances and sphere; from Reach on each of
    /// its objects by its own (Reach Sapien 0x140A541B0, Halo 4 0x140B46CA0,
    /// Halo 2 Anniversary 0x140B4B3A0).
    ///
    /// `previous`: the level the view showed last, which it leaves only a
    /// little past the border. `None` in a still picture.
    pub fn lod(&self, sphere: &BoundingSphere, view: &View, scales: &DistanceScales, previous: Option<u8>) -> ObjectLod {
        let to_center = || center_lod_distance(view, sphere.center) * scales.fov;
        match self {
            Self::None => ObjectLod::WHOLE,
            Self::Pixels { cutoffs } => halo1_lod(cutoffs, view.sphere_pixels(sphere), previous),
            Self::Halo2 { levels, fade, shadow } => {
                let distance = to_center();
                // The byte in between is never read as a blend (0x82B690).
                let near = if alpha_byte(linear_fade(distance, *fade)) == 0 { 0.0 } else { 1.0 };
                ObjectLod {
                    near,
                    shadow: halo2_shadow_alpha(distance * scales.shadow, *shadow, sphere.radius),
                    level: halo2_level(levels, distance, previous),
                    ..ObjectLod::WHOLE
                }
            }
            Self::Halo3 { begin, disappear, reduce_to_l1, instances: _, far_model } => {
                let distance = to_center();
                let alpha = halo3_alpha([*begin, *disappear], distance * scales.dead, scales.throttle, || view.sphere_pixels(sphere));
                // `render_object_compute_lod` (Sapien 0x14067E8E0, 0x14067DD80)
                // counts a dead object's distance 1.7 times.
                let to_model = if scales.dead > 1.0 { distance * 1.7 } else { distance };
                let to_model = if scales.throttle > LOD_EPSILON { to_model / scales.throttle } else { to_model };
                let margin = match previous {
                    Some(0) => 0.5,
                    Some(1) => -0.5,
                    _ => 0.0,
                };
                let shows_far = *far_model && *reduce_to_l1 != 0.0 && to_model > *reduce_to_l1 + margin;
                let (near, far) = if shows_far { (0.0, alpha) } else { (alpha, 0.0) };
                ObjectLod {
                    near,
                    far,
                    level: u8::from(shows_far),
                    shadow: halo3_shadow_alpha(distance * scales.shadow, *reduce_to_l1, sphere.radius),
                    ..ObjectLod::WHOLE
                }
            }
            Self::Reach(lod) => lod.lod(object_lod_distance(view, sphere.center, sphere.radius) * scales.fov, scales),
        }
    }
}

/// `begin fade distance` and `disappear distance`. Where both are 0, 60 and 80
/// radii of the first `model object data` (Halo 2 0x6BA741, Halo 3
/// 0x1405B3870, ODST 0x140638960); a model without one keeps the zeros.
fn fade_or_radii(model: &TagStruct<'_>) -> [f32; 2] {
    let stored = [model.real("begin fade distance"), model.real("disappear distance")];
    if stored != [0.0; 2] {
        return stored;
    }
    model.elements("model object data").first().map_or(stored, |data| {
        let radius = data.real("radius");
        [60.0 * radius, 80.0 * radius]
    })
}

/// An alpha as the games store it: a byte, cut.
pub(super) fn alpha_byte(alpha: f32) -> u8 {
    (alpha * 255.0) as u8
}

/// `alpha`, 0 where its byte is: what draws nothing.
fn seen(alpha: f32) -> f32 {
    if alpha_byte(alpha) == 0 { 0.0 } else { alpha }
}

/// 1 to `begin`, 0 from `disappear`; 1 for a model without a `disappear`.
fn linear_fade(distance: f32, [begin, disappear]: [f32; 2]) -> f32 {
    if disappear <= 0.0 || distance <= begin && distance < disappear {
        1.0
    } else if distance >= disappear {
        0.0
    } else {
        1.0 - (distance - begin) / (disappear - begin)
    }
}

/// `compute_alpha_fade_from_distance` (haloreach.dll 0x18014EA48, Halo 4
/// tag_test 0x140495D10): 0 from `distance` times `scale` on, 1 before a band
/// of that times `share`, `widest` at most.
pub(super) fn fade_ramp(from: f32, distance: f32, share: f32, widest: f32, scale: f32) -> f32 {
    let end = distance * scale;
    ((end - from) / (widest.min(end * share) + LOD_EPSILON)).clamp(0.0, 1.0)
}

//================================================================================
// Halo CE
//================================================================================

fn halo1_lod(cutoffs: &[f32; 5], pixels: f32, previous: Option<u8>) -> ObjectLod {
    // From `super high` down to `super low`, which every size reaches.
    let slot = |pixels: f32| (1..5_u8).rev().find(|&slot| pixels >= cutoffs[usize::from(slot)]).unwrap_or(0);
    let slot = match previous {
        None => slot(pixels),
        // Held until the size is a tenth past the border.
        Some(level) => 4_u8.saturating_sub(level).clamp(slot(pixels / 1.1), slot(pixels / 0.9)),
    };
    ObjectLod {
        near: if pixels < cutoffs[0] { 0.0 } else { 1.0 },
        // The shadow map is drawn whatever the model's cutoff says (0x5E6F80).
        shadow: ((pixels - 30.0) / 15.0).clamp(0.0, 1.0),
        level: 4 - slot,
        ..ObjectLod::WHOLE
    }
}

//================================================================================
// Halo 2
//================================================================================

/// `render_lod_from_distance` (Sapien 0x81B600): the first of `levels` the
/// distance is over. The option `LevelOfDetail` allows no finer one than `L5`
/// (0x800E40), which in every model of the kit is `L6` too.
fn halo2_level(levels: &[f32; 5], distance: f32, previous: Option<u8>) -> u8 {
    let step = levels.iter().position(|&level| distance > level).unwrap_or(5);
    let last = previous.map(|level| 5_usize.saturating_sub(usize::from(level)));
    let step = match last {
        // The next step is taken a fifth of its own length past the border. The
        // farthest has no end to measure from.
        Some(last) if last.abs_diff(step) == 1 && step > 0 => {
            let near = levels.get(step).copied().unwrap_or(0.0);
            let share = (distance - near) / (levels[step - 1] - near);
            let entered = if step < last { share > 0.2 } else { share < 0.8 };
            if entered { step } else { last }
        }
        Some(_) | None => step,
    };
    5 - step.min(4) as u8
}

/// The shadow's alpha of `render_object_compute_fade` (Sapien 0x81B3F0): from
/// `begin` to 0 over seven radii, 0.095 and less gone.
fn halo2_shadow_alpha(distance: f32, begin: f32, radius: f32) -> f32 {
    let alpha = shadow_over_radii(distance, begin, radius);
    if alpha <= 0.095 { 0.0 } else { f32::from(alpha_byte(alpha)) / 255.0 }
}

/// 1 to `begin`, then linear to 0 over seven radii.
fn shadow_over_radii(distance: f32, begin: f32, radius: f32) -> f32 {
    if distance <= begin {
        return 1.0;
    }
    let past = (distance - begin) / (7.0 * radius);
    if past < 1.0 { 1.0 - past } else { 0.0 }
}

//================================================================================
// Halo 3 and ODST
//================================================================================

/// `visibility_render_objects_compute_lod_transparency` (Ares, Sapien
/// 0x14067E2F0): by distance, or by the size on the screen where the model has
/// no range. A model that begins at 0 fades by its plain distances.
fn halo3_alpha([begin, disappear]: [f32; 2], distance: f32, throttle: f32, pixels: impl FnOnce() -> f32) -> f32 {
    if disappear > 0.0 && disappear - begin > LOD_EPSILON {
        let scale = if begin > 0.0 { throttle.clamp(0.001, 3.0) } else { 1.0 };
        seen(linear_fade(distance, [begin * scale, disappear * scale]))
    } else {
        seen(((pixels() - 30.0) / 6.0).clamp(0.0, 1.0))
    }
}

/// The shadow's alpha of the same function, 0.03 and less gone. The strength
/// that an object's light gives its shadow is the shadow's own matter.
fn halo3_shadow_alpha(distance: f32, reduce_to_l1: f32, radius: f32) -> f32 {
    let alpha = shadow_over_radii(distance, reduce_to_l1, radius);
    if alpha <= 0.03 { 0.0 } else { f32::from(alpha_byte(alpha)) / 255.0 }
}

//================================================================================
// Reach and later
//================================================================================

/// A model's `imposter policy`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImposterPolicy {
    #[default]
    Default,
    Never,
    Always,
}

impl ImposterPolicy {
    fn read(model: &TagStruct<'_>) -> Self {
        match &*model.option("imposter policy") {
            "never" => Self::Never,
            "always" => Self::Always,
            _ => Self::Default,
        }
    }
}

/// Which game's shadow distance and hand-over to the imposter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodRule {
    Reach,
    /// Halo 4 and Halo 2 Anniversary.
    Halo4,
}

/// The distances `model_postprocess_lod` leaves in a `.model` (reach_tag_test
/// 0x140285BD0, Reach Sapien 0x140604F00, Halo 4 Sapien 0x1406BAB60).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachModelLod {
    pub begin: f32,
    pub disappear: f32,
    pub shadow_fade: f32,
    pub imposter_render: f32,
    pub instance_disappear: f32,
    pub midrange_detail: f32,
    pub close_detail: f32,
    pub policy: ImposterPolicy,
    /// The `imposter model` is there and fits the render model.
    pub imposter_model: bool,
    pub rule: LodRule,
}

/// What a model hands over to its imposter.
pub(super) enum HandOver {
    /// It keeps everything: no imposter, or the policy `never`.
    Nothing,
    /// The policy `always`.
    Everything,
    /// What is past the `imposter render distance`.
    From(f32),
}

impl ReachModelLod {
    /// Whether pieces instanced by a Reach model draw while its body is visible.
    /// Sapien 0x140AE6EF0 tests the unboosted distance and the `instance fade
    /// modifier`. The renderer draws the pieces whole if the fade byte is nonzero.
    pub fn reach_pieces_drawn(&self, sphere: &BoundingSphere, view: &View, scale: f32) -> f32 {
        let distance = object_lod_distance(view, sphere.center, sphere.radius) * collection_lod_scale(view);
        let alpha = fade_ramp(distance, self.instance_disappear, 0.7, 4.0, scale);
        if alpha_byte(alpha) == 0 { 0.0 } else { 1.0 }
    }

    /// `radius`: that of the model's runtime sphere.
    fn read(model: &TagStruct<'_>, radius: f32, rule: LodRule) -> Self {
        Self {
            begin: model.real("begin fade distance"),
            disappear: model.real("disappear distance"),
            shadow_fade: model.real("shadow fade distance"),
            imposter_render: model.real("imposter render distance"),
            instance_disappear: model.real("instance disappear distance"),
            midrange_detail: model.real("midrange detail disappear distance"),
            close_detail: model.real("close detail disappear distance"),
            policy: ImposterPolicy::read(model),
            imposter_model: model.reference("imposter model").is_some(),
            rule,
        }
        .postprocess(radius)
    }

    /// `model_postprocess_lod`: what the tag leaves open, from the others and
    /// the radius of the model.
    pub(super) fn postprocess(self, radius: f32) -> Self {
        let set = |distance: f32| distance > LOD_EPSILON;
        let (begin, disappear) = match (set(self.begin), set(self.disappear)) {
            (true, true) => (self.begin, self.disappear),
            (true, false) => (self.begin, 1.2 * self.begin),
            (false, true) => (0.8 * self.disappear, self.disappear),
            (false, false) if radius < LOD_EPSILON => (2.0, 2.5),
            (false, false) => {
                let disappear = (100.0 * radius).max(25.0);
                (0.8 * disappear, disappear)
            }
        };
        let imposter_render = if set(self.imposter_render) { self.imposter_render } else { (0.4 * begin).min(25.0 * radius).max(6.0) };
        // The small parts are gone before the imposter stands in.
        let detail = |distance: f32, share: f32| if set(distance) { distance.min(imposter_render) } else { share * imposter_render };
        Self {
            begin,
            disappear: disappear.max(begin).max(LOD_EPSILON),
            shadow_fade: match self.rule {
                LodRule::Reach if set(self.shadow_fade) => self.shadow_fade,
                LodRule::Reach => 0.75 * begin,
                LodRule::Halo4 if set(self.shadow_fade) => self.shadow_fade.min(begin),
                LodRule::Halo4 => begin,
            },
            imposter_render,
            instance_disappear: if set(self.instance_disappear) { self.instance_disappear } else { (0.7 * begin).min(50.0 * radius).max(10.0) },
            midrange_detail: detail(self.midrange_detail, 0.25),
            close_detail: detail(self.close_detail, 0.08),
            ..self
        }
    }

    pub(super) fn hand_over(&self) -> HandOver {
        if !self.imposter_model {
            return HandOver::Nothing;
        }
        match self.policy {
            ImposterPolicy::Default => HandOver::From(self.imposter_render),
            ImposterPolicy::Never => HandOver::Nothing,
            ImposterPolicy::Always => HandOver::Everything,
        }
    }

    /// `compute_lod_and_alpha` (haloreach.dll 0x18024B84C, Reach Sapien
    /// 0x140AE6EF0; Halo 4 Sapien 0x140ADE5F0, Halo 2 Anniversary 0x140ADCCB0)
    /// for an object `distance` from the eye. A dead unit's own distance counts
    /// more, its shadow's does not.
    fn lod(&self, distance: f32, scales: &DistanceScales) -> ObjectLod {
        let own = distance * scales.dead;
        let ([near, far], shadow) = match self.rule {
            LodRule::Reach => (
                self.alphas(own, scales.throttle, scales.cutoff_offset),
                self.shadow_alpha(distance, scales.shadow),
            ),
            LodRule::Halo4 => {
                let alphas = object_lod_halo4::alphas(self, own, scales.throttle);
                (alphas, object_lod_halo4::shadow_under_fade(object_lod_halo4::shadow_alpha(self.shadow_fade, distance * scales.shadow), alphas))
            }
        };
        let detail = |distance: f32| seen(fade_ramp(own, distance, 0.5, 1.0, scales.detail) * near);
        ObjectLod {
            // Reach's renderer sets no stipple for an object: the byte only
            // says whether it is drawn (haloreach.dll 0x18029A960).
            near: if self.rule == LodRule::Reach && alpha_byte(near) != 0 { 1.0 } else { seen(near) },
            far: seen(far),
            shadow: seen(shadow),
            level: 0,
            detail: [detail(self.midrange_detail), detail(self.close_detail)],
        }
    }

    /// Reach's model and imposter. The model stays whole under the imposter
    /// that comes in over it, and leaves when that is complete. The cutoff
    /// offset changes the model's fade before scaling (Sapien 0x140AE70AB).
    fn alphas(&self, distance: f32, scale: f32, offset: f32) -> [f32; 2] {
        let (begin, end) = ((self.begin + offset) * scale, (self.disappear + offset) * scale);
        let alpha = ((end - distance) / (end - begin).max(LOD_EPSILON)).clamp(0.0, 1.0);
        match self.hand_over() {
            HandOver::Nothing => [alpha, 0.0],
            HandOver::Everything => [0.0, alpha],
            HandOver::From(imposter) => {
                let left = fade_ramp(distance, imposter, 1.0, 2.0, scale);
                [if left <= 0.0 { 0.0 } else { alpha }, (1.0 - left) * alpha]
            }
        }
    }

    /// Reach's shadow: gone at its distance times `scale`, over the last 15
    /// percent, two units at least (Sapien `0x140AE7203`).
    fn shadow_alpha(&self, distance: f32, scale: f32) -> f32 {
        let end = scale * self.shadow_fade;
        ((end - distance) / (0.15 * end).max(2.0)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const PLAIN: DistanceScales = DistanceScales { fov: 1.0, throttle: 1.0, detail: 1.0, cutoff_offset: 0.0, dead: 1.0, shadow: 1.0 };

    /// A model that sets nothing.
    pub(in crate::objects) fn unset(rule: LodRule) -> ReachModelLod {
        ReachModelLod {
            begin: 0.0,
            disappear: 0.0,
            shadow_fade: 0.0,
            imposter_render: 0.0,
            instance_disappear: 0.0,
            midrange_detail: 0.0,
            close_detail: 0.0,
            policy: ImposterPolicy::Default,
            imposter_model: false,
            rule,
        }
    }

    fn reach(policy: ImposterPolicy, imposter_model: bool) -> ReachModelLod {
        ReachModelLod {
            begin: 40.0,
            disappear: 50.0,
            shadow_fade: 30.0,
            imposter_render: 10.0,
            instance_disappear: 20.0,
            midrange_detail: 8.0,
            close_detail: 4.0,
            policy,
            imposter_model,
            ..unset(LodRule::Reach)
        }
    }

    /// The sphere of an object of radius 1 that is `distance` from the origin.
    fn at(distance: f32) -> BoundingSphere {
        BoundingSphere { center: [distance, 0.0, 0.0], radius: 1.0 }
    }

    #[test]
    fn the_load_step_fills_what_reach_leaves_open() {
        let lod = unset(LodRule::Reach).postprocess(0.5);
        assert_eq!((lod.begin, lod.disappear, lod.shadow_fade), (40.0, 50.0, 30.0));
        assert_eq!((lod.imposter_render, lod.instance_disappear, lod.midrange_detail, lod.close_detail), (12.5, 25.0, 3.125, 1.0));
        let small = unset(LodRule::Reach).postprocess(0.05);
        assert_eq!((small.begin, small.disappear, small.imposter_render, small.instance_disappear), (20.0, 25.0, 6.0, 10.0));
        let empty = unset(LodRule::Reach).postprocess(0.0);
        assert_eq!((empty.begin, empty.disappear, empty.shadow_fade), (2.0, 2.5, 1.5));

        let begin = ReachModelLod { begin: 30.0, ..unset(LodRule::Reach) }.postprocess(1.0);
        assert_eq!((begin.begin, begin.disappear), (30.0, 36.0));
        let disappear = ReachModelLod { disappear: 23.0, shadow_fade: 99.0, ..unset(LodRule::Reach) }.postprocess(1.0);
        assert!((disappear.begin - 18.4).abs() < 1e-4);
        assert_eq!((disappear.disappear, disappear.shadow_fade), (23.0, 99.0), "a set shadow distance stays as it is");
        let set = ReachModelLod { imposter_render: 9.0, midrange_detail: 20.0, close_detail: 5.0, ..unset(LodRule::Reach) }.postprocess(0.5);
        assert_eq!((set.imposter_render, set.midrange_detail, set.close_detail), (9.0, 9.0, 5.0), "no part outlasts the model");
    }

    /// `always` draws the imposter alone, `never` none; `default` keeps the
    /// model whole until the imposter is complete.
    #[test]
    fn the_policy_hands_the_model_over() {
        let alphas = |policy, imposter, distance| reach(policy, imposter).alphas(distance, 1.0, 0.0);
        assert_eq!(alphas(ImposterPolicy::Default, false, 45.0), [0.5, 0.0]);
        assert_eq!(alphas(ImposterPolicy::Never, true, 20.0), [1.0, 0.0]);
        assert_eq!(alphas(ImposterPolicy::Always, true, 45.0), [0.0, 0.5]);
        assert_eq!(alphas(ImposterPolicy::Default, true, 5.0), [1.0, 0.0]);
        let [near, far] = alphas(ImposterPolicy::Default, true, 9.0);
        assert!(near == 1.0 && (far - 0.5).abs() < 1e-3, "{near} {far}");
        assert_eq!(alphas(ImposterPolicy::Default, true, 20.0), [0.0, 1.0]);
        for policy in [ImposterPolicy::Default, ImposterPolicy::Never, ImposterPolicy::Always] {
            assert_eq!(alphas(policy, true, 51.0), [0.0, 0.0]);
        }
    }

    /// Reach's objects are drawn whole or not at all; the small parts and the
    /// shadow leave at their own distances.
    #[test]
    fn a_reach_object_leaves_in_parts() {
        let view = View::default();
        let distances = ObjectDistances::Reach(reach(ImposterPolicy::Default, false));
        // The distance counts from the sphere, one unit nearer than its center.
        let lod = |distance: f32, scales: DistanceScales| distances.lod(&at(distance + 1.0), &view, &scales, None);
        assert_eq!(lod(2.0, PLAIN), ObjectLod::WHOLE);
        assert_eq!(lod(6.0, PLAIN).detail, [1.0, 0.0]);
        assert_eq!(lod(45.0, PLAIN), ObjectLod { shadow: 0.0, detail: [0.0; 2], ..ObjectLod::WHOLE }, "half faded is whole");
        assert_eq!(lod(50.0, PLAIN).near, 0.0);
        assert_eq!(lod(75.0, DistanceScales { throttle: 2.0, ..PLAIN }).near, 1.0);
        assert_eq!(lod(75.0, DistanceScales { fov: 0.5, ..PLAIN }).near, 1.0);
        assert_eq!(lod(6.0, DistanceScales { detail: 2.0, ..PLAIN }).detail, [1.0, 1.0]);
        assert_eq!(lod(120.0, DistanceScales { cutoff_offset: 80.0, ..PLAIN }).near, 1.0);
        assert_eq!(lod(130.0, DistanceScales { cutoff_offset: 80.0, ..PLAIN }).near, 0.0);
        // A body goes at two thirds of the distance; its shadow by its own scale.
        let dead = DistanceScales { dead: 1.5, shadow: 0.3, ..PLAIN };
        assert_eq!((lod(34.0, dead).near, lod(33.0, dead).near), (0.0, 1.0));
        assert_eq!((lod(9.0, dead).shadow, lod(8.0, dead).shadow, lod(7.0, dead).shadow, lod(25.0, PLAIN).shadow), (0.0, 0.5, 1.0, 1.0));
        assert!((lod(27.75, PLAIN).shadow - 0.5).abs() < 1e-4);
    }

    #[test]
    fn reach_model_pieces_use_their_own_throttle_and_unboosted_distance() {
        let lod = ReachModelLod { instance_disappear: 20.0, ..reach(ImposterPolicy::Default, false) };
        let view = View { fov_scale: 2.0, ..View::default() };

        let pieces = |edge: f32, scale| lod.reach_pieces_drawn(&at(edge + 1.0), &view, scale);
        assert_eq!(pieces(9.5, 1.0), 1.0);
        assert_eq!(pieces(9.995, 1.0), 0.0, "the fade truncates to a zero byte before the endpoint");
        assert_eq!(pieces(10.5, 1.0), 0.0, "the collection scale of 2 halves the world-space cutoff");
        assert_eq!(pieces(10.5, 1.5), 1.0, "the model-piece modifier extends its cutoff to 30 scaled units");
        assert_eq!(pieces(5.0, 0.0), 0.0, "an authored zero disables the pieces");

        let dead = DistanceScales { dead: 1.5, ..PLAIN };
        assert_eq!(lod.lod(19.0, &dead).near, 1.0);
        assert_eq!(pieces(9.5, 1.0), 1.0, "the body's death boost does not apply to its pieces");
    }

    /// Only the first cutoff counts for most models; the cryotube has four
    /// more, which it leaves a tenth late.
    #[test]
    fn halo1_drops_small_objects_and_one_model_steps_down() {
        let plain = [5.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!((halo1_lod(&plain, 4.9, None).near, halo1_lod(&plain, 5.0, None).near), (0.0, 1.0));
        assert_eq!(halo1_lod(&plain, 5.0, None).level, 0);
        assert_eq!(halo1_lod(&[60.0, 0.0, 0.0, 0.0, 0.0], 50.0, None).shadow, 1.0, "no cutoff in the shadow map");
        assert_eq!([30.0, 37.5, 45.0].map(|pixels| halo1_lod(&plain, pixels, None).shadow), [0.0, 0.5, 1.0]);

        let steps = [5.0, 50.0, 120.0, 250.0, 400.0];
        assert_eq!([401.0, 300.0, 130.0, 60.0, 10.0].map(|pixels| halo1_lod(&steps, pixels, None).level), [0, 1, 2, 3, 4]);
        assert_eq!(halo1_lod(&steps, 370.0, Some(0)).level, 0, "less than a tenth under 400");
        assert_eq!(halo1_lod(&steps, 350.0, Some(0)).level, 1);
        assert_eq!(halo1_lod(&steps, 430.0, Some(1)).level, 1);
        assert_eq!(halo1_lod(&steps, 450.0, Some(1)).level, 0);
        assert_eq!(halo1_lod(&steps, 10.0, Some(0)).level, 4);
    }

    #[test]
    fn halo2_steps_down_by_distance_and_holds_a_level() {
        let levels = [10.0, 8.0, 6.0, 4.0, 2.0];
        assert_eq!([1.0, 3.0, 5.0, 7.0, 9.0, 11.0].map(|distance| halo2_level(&levels, distance, None)), [1, 1, 2, 3, 4, 5]);
        // 6 to 8 is `L3`, level 3: entered from the near side past 6.4, from
        // the far side under 7.6.
        assert_eq!((halo2_level(&levels, 6.3, Some(2)), halo2_level(&levels, 6.5, Some(2))), (2, 3));
        assert_eq!((halo2_level(&levels, 7.7, Some(4)), halo2_level(&levels, 7.5, Some(4))), (4, 3));
        assert_eq!(halo2_level(&levels, 11.0, Some(1)), 5, "a jump takes the level at once");
    }

    /// Halo 2 fades nothing: an object is there until its byte is 0.
    #[test]
    fn a_halo2_object_is_cut_and_its_shadow_fades() {
        let view = View::default();
        let distances = ObjectDistances::Halo2 { levels: [10.0, 8.0, 6.0, 4.0, 2.0], fade: [30.0, 40.0], shadow: 6.0 };
        let near = |distance: f32| distances.lod(&at(distance), &view, &PLAIN, None).near;
        assert_eq!((near(39.9), near(40.0)), (1.0, 0.0));
        let shadow = |distance: f32| distances.lod(&at(distance), &view, &PLAIN, None).shadow;
        assert_eq!((shadow(6.0), shadow(12.5), shadow(13.0)), (1.0, 0.0, 0.0), "0.07 is under the cut");
        assert!((shadow(9.5) - 0.5).abs() < 0.01);
        let forever = ObjectDistances::Halo2 { levels: [10.0, 8.0, 6.0, 4.0, 2.0], fade: [0.0; 2], shadow: f32::INFINITY };
        let far = forever.lod(&at(5_000.0), &view, &PLAIN, None);
        assert_eq!((far.near, far.shadow, far.level), (1.0, 1.0, 5));
    }

    #[test]
    fn a_halo3_object_fades_between_its_distances() {
        let pixels = || -> f32 { panic!("this one goes by its distance") };
        let alpha = |fade, distance, throttle| halo3_alpha(fade, distance, throttle, pixels);
        assert_eq!([30.0, 35.0, 40.0].map(|distance| alpha([30.0, 40.0], distance, 1.0)), [1.0, 0.5, 0.0]);
        assert_eq!(alpha([30.0, 40.0], 70.0, 2.0), 0.5);
        assert_eq!(alpha([0.0, 100.0], 50.0, 2.0), 0.5, "from 0 on the throttle does nothing");
        assert_eq!([30.0, 33.0, 36.0].map(|size| halo3_alpha([0.0; 2], 1_000.0, 1.0, || size)), [0.0, 0.5, 1.0]);
        assert_eq!(halo3_shadow_alpha(12.0, 12.0, 1.0), 1.0);
        assert!((halo3_shadow_alpha(15.5, 12.0, 1.0) - 0.5).abs() < 0.01);
        assert_eq!(halo3_shadow_alpha(18.9, 12.0, 1.0), 0.0, "0.03 is the cut");
    }

    /// Past `reduce to L1` the far model has the object's alpha; one that did
    /// not load leaves the near one.
    #[test]
    fn a_halo3_far_model_takes_over() {
        let view = View::default();
        let distances = ObjectDistances::Halo3 { begin: 30.0, disappear: 40.0, reduce_to_l1: 10.0, instances: 0.0, far_model: true };
        let lod = |distances: ObjectDistances, distance: f32, scales: DistanceScales| {
            let lod = distances.lod(&at(distance), &view, &scales, None);
            (lod.near, lod.far)
        };
        assert_eq!(lod(distances, 10.0, PLAIN), (1.0, 0.0));
        assert_eq!(lod(distances, 35.0, PLAIN), (0.0, 0.5));
        assert_eq!(lod(distances.without_far_model(), 35.0, PLAIN), (0.5, 0.0));
        // A corpse: the far model from 5.9 on, gone at 12.8.
        let dead = DistanceScales { dead: 3.125, ..PLAIN };
        assert_eq!((lod(distances, 5.0, dead), lod(distances, 6.0, dead), lod(distances, 13.0, dead)), ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)));
        let level = |distance, previous| distances.lod(&at(distance), &view, &PLAIN, previous).level;
        assert_eq!((level(10.4, Some(0)), level(10.6, Some(0))), (0, 1));
        assert_eq!((level(9.6, Some(1)), level(9.4, Some(1))), (1, 0));
        assert_eq!(lod(distances, 11.0, DistanceScales { throttle: 2.0, ..PLAIN }), (1.0, 0.0));
    }
}
