//! Reach's object fade: the model's distances as `model_postprocess_lod`
//! leaves them and the LOD-distance rule (M haloreach.dll), beside Halo 3's
//! ([`render_objects`](super::render_objects)).

use super::render_objects::ObjectFade;
use blam_tags::math::real_math::BoundingSphere;

/// A Reach model's `(begin fade distance, disappear distance)` as
/// `model_postprocess_lod` (X `0x831EA968`) leaves them, `radius` the
/// model's runtime bounding radius (`model_postprocess_bounding_sphere`: half
/// the diagonal of the render model's compression bounds): with only one
/// set, disappear = 1.2·begin or begin = 0.8·disappear; with neither,
/// disappear = max(100·radius, 25) and begin = 0.8 of it (2 and 2.5 without
/// a radius); then disappear = max(disappear, begin, 1e-4).
pub fn reach_model_lod_postprocess(begin: f32, disappear: f32, radius: f32) -> (f32, f32) {
    const SET: f32 = 0.000_1;
    let (mut b, mut d) = (begin, disappear);
    match (b > SET, d > SET) {
        (true, true) => {}
        (true, false) => d = 1.2 * b,
        (false, true) => b = 0.8 * d,
        (false, false) => {
            if radius >= SET {
                d = (100.0 * radius).max(25.0);
                b = 0.8 * d;
            } else {
                (b, d) = (2.0, 2.5);
            }
        }
    }
    (b, d.max(b).max(SET))
}

/// MCC Reach's `object fade modifier`: the throttle's (1 in
/// `globals\defaults\default.performance_throttles`) times 0.5, 1 or 3 for
/// video setting 0, 1 or 2, clamped to [0.1, 8] (`sub_18003AEF8`, M
/// haloreach.dll, field +20); `sub_18024B84C` reads it unclamped.
pub fn reach_object_fade_modifier(tag: f32, setting: u8) -> f32 {
    let scale = match setting {
        0 => 0.5,
        2 => 3.0,
        _ => 1.0,
    };
    (scale * tag).clamp(0.1, 8.0)
}

/// The modifier Reach objects draw at: the tag's 1 at MCC's default video
/// setting 2 (`sub_1800062C4` writes `0x02020202`).
pub const REACH_OBJECT_FADE_MODIFIER: f32 = 3.0;

/// A Reach object's fade (`sub_18024B84C`, M haloreach.dll, from the object
/// visibility `sub_18024A588`): with `D = (bias + disappear)·m` and `B =
/// (bias + begin)·m` (bias the throttle's `object imposter cutoff offset`,
/// 0 in the tags), alpha = `clamp((d − D) / w, 0, 1)` with `w = B − D` when
/// below −1e-4, else −1e-4 (a cut at `D`); `d` the object's LOD distance,
/// `max(0, |centre − eye| − radius)` times the collection's LOD
/// (`sub_18024B2F4` → `sub_18014E9E0`), `sphere` the object's own, a carried
/// one's too ([`object_fades_from_itself`](super::render_objects::object_fades_from_itself)).
/// This matches the game (`ida_q_reach.md` §4).
///
/// Its other outputs are [`reach_compute_lod_and_alpha`]'s; the drawn
/// coverage, the model's alpha or its imposter's where an imposter stands in,
/// is this one ([`ReachLodAlphas::coverage`]).
///
/// Reach has no discrete model LOD; `model_postprocess_lod` is a tag-build
/// step not in haloreach.dll ([`reach_model_lod_postprocess`], X360 cite).
pub fn reach_object_fade(begin: f32, disappear: f32, m: f32, sphere: &BoundingSphere) -> ObjectFade {
    let (b, d) = (begin * m, disappear * m);
    ObjectFade::Reach {
        center: sphere.center,
        radius: sphere.radius,
        begin: b.min(d - 0.000_1),
        disappear: d,
        midrange: f32::INFINITY,
        close: f32::INFINITY,
        imposter: ReachImposterSwap::None,
        instance: f32::INFINITY,
    }
}

/// `fade` with the midrange and close detail distances of `lod` (the
/// object's own model's); another rule unchanged.
pub fn with_reach_details(fade: ObjectFade, lod: Option<&ReachModelLod>) -> ObjectFade {
    match (fade, lod) {
        (ObjectFade::Reach { center, radius, begin, disappear, imposter, .. }, Some(lod)) => ObjectFade::Reach {
            center,
            radius,
            begin,
            disappear,
            midrange: lod.midrange_detail,
            close: lod.close_detail,
            imposter,
            instance: lod.instance_disappear,
        },
        _ => fade,
    }
}

/// How an object's model hands over to its imposter (`sub_18024B84C`, M
/// haloreach.dll; [`reach_compute_lod_and_alpha`]), where an imposter is
/// drawn for it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum ReachImposterSwap {
    /// No imposter: the model keeps its distance fade.
    #[default]
    None,
    /// Policy `always`: the imposter takes the model's alpha, the model 0.
    Always,
    /// Policy `default`: `far` the imposter render distance times the
    /// throttle's object fade modifier (`R·g1`). With `t = clamp((far − d) /
    /// (min(1.5, far) + 1e-4), 0, 1)` the imposter is `(1 − t)·α` and the
    /// model `α` while `t > 0`, 0 from there.
    Past { far: f32 },
}

impl ReachImposterSwap {
    /// The hand-over of `lod` at the throttle's object fade modifier `m`,
    /// when its imposter `drawn` (an imposter model that loaded and a policy
    /// other than `never`); none otherwise.
    pub fn of(lod: &ReachModelLod, m: f32, drawn: bool) -> Self {
        if !drawn || !lod.has_imposter() {
            return Self::None;
        }
        match lod.policy {
            ReachImposterPolicy::Always => Self::Always,
            _ => Self::Past { far: lod.imposter_render * m },
        }
    }

    /// `t` of the `default` ramp at LOD distance `d` (1 near, 0 past `far`);
    /// 1 for [`Self::None`], 0 for [`Self::Always`].
    fn ramp(self, d: f32) -> f32 {
        match self {
            Self::None => 1.0,
            Self::Always => 0.0,
            // `reach_fade_ramp(d, R, 1, 1.5, g1)` with `far = R·g1`.
            Self::Past { far } => ((far - d) / (1.5_f32.min(far) + LOD_EPSILON)).clamp(0.0, 1.0),
        }
    }

    /// The model's alpha under the hand-over, `alpha` its distance fade.
    pub fn model(self, d: f32, alpha: f32) -> f32 {
        if self.ramp(d) <= 0.0 { 0.0 } else { alpha }
    }

    /// The imposter's alpha (no camouflage: `v = 1`), `alpha` the model's
    /// distance fade; 0 without an imposter.
    pub fn imposter(self, d: f32, alpha: f32) -> f32 {
        match self {
            Self::None => 0.0,
            _ => (1.0 - self.ramp(d)) * alpha,
        }
    }
}

/// The instance placements' alpha (`sub_18024B84C`'s instance byte):
/// `min(model, ramp(d, instance disappear, 0.7, 4, g0))`, `model` the model
/// alpha after the imposter hand-over, `d` unboosted, `g0` MCC's.
pub fn reach_instance_alpha(d: f32, instance_disappear: f32, model: f32) -> f32 {
    model.min(reach_fade_ramp(d, instance_disappear, 0.7, 4.0, ReachFadeThrottle::MCC.instance))
}

/// An alpha as `sub_18024B84C` stores it: `(int)(alpha · 255)`, truncated
/// (`cvttss2si`, the model's at `0x18024BC04`).
pub fn reach_lod_byte(alpha: f32) -> u8 {
    (alpha * 255.0) as u8
}

/// How much of an object draw an alpha of the model, its instance groups or
/// a detail-culled part covers: whole while its byte ([`reach_lod_byte`]) is
/// not 0, nothing once it is, so the cut is at `alpha < 1/255`. MCC sets no
/// stipple on any object draw: `setup_per_object_render_state`
/// (`sub_1802993E8`, M haloreach.dll) always sets the fade byte 255
/// (`rasterizer_stipple_set_fade_byte` `sub_180298840(255, …)`, level 4,
/// which passes everywhere), and the byte only gates the draw
/// (`s_render_type_default_opaque::render_object`, `sub_18029A960`: the
/// model when `+137 ≠ 0`, the instances when `+138 ≠ 0`).
pub fn reach_object_drawn(alpha: f32) -> f32 {
    if reach_lod_byte(alpha) != 0 { 1.0 } else { 0.0 }
}

/// The midrange or close detail alpha at LOD distance `d` (unboosted)
/// under the drawn model alpha `model`: `ramp(d, detail, 0.5, 1, g2) ·
/// model` ([`reach_compute_lod_and_alpha`]'s, the throttle MCC's).
pub fn reach_detail_alpha(d: f32, detail: f32, model: f32) -> f32 {
    reach_fade_ramp(d, detail, 0.5, 1.0, ReachFadeThrottle::MCC.detail) * model
}

/// Whether a model part whose flags `cull` names draws (MCC reach_tag_test
/// `sub_140882B90`, the object renderer's part loop): with the midrange
/// alpha's byte 0 the parts flagged `draw cull distance medium` (`0x10`)
/// are skipped, with the close alpha's byte 0 those flagged `draw cull
/// distance close` (`0x20`). A drawn part takes the object's own fade (the
/// model alpha's byte, `c_object_renderer::setup_per_object_render_state`),
/// not its detail alpha.
pub fn reach_detail_part_draws(midrange: f32, close: f32, cull: crate::models::models::DetailCull) -> bool {
    !(cull.medium && reach_lod_byte(midrange) == 0) && !(cull.close && reach_lod_byte(close) == 0)
}

/// `ε` of `sub_18024B84C` and its ramp.
const LOD_EPSILON: f32 = 0.000_1;

/// A Reach model's `imposter policy` (`hlmt +0x6E`): `default` 0, `never`
/// 1, `always` 2.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReachImposterPolicy {
    #[default]
    Default,
    Never,
    Always,
}

impl ReachImposterPolicy {
    /// The tag's option name (others default).
    pub fn from_name(name: Option<&str>) -> Self {
        match name {
            Some("never") => Self::Never,
            Some("always") => Self::Always,
            _ => Self::Default,
        }
    }
}

/// The `.model` (`hlmt`) distances `sub_18024B84C` and `sub_18024A810`
/// read (M haloreach.dll, `ida_q2_reach_fade.md`), by offset: `disappear
/// distance` +0x58, `begin fade distance` +0x5C, `shadow fade distance`
/// +0x64, `imposter render distance` +0x68, `imposter policy` +0x6E,
/// `instance disappear distance` +0x74, `midrange detail disappear
/// distance` +0x78, `close detail disappear distance` +0x7C, `tessellation
/// max draw distance` +0x80 (`animation lod distance` +0x60 and `imposter
/// quality` +0x6C are not read). Every one is as `model_postprocess_lod`
/// leaves it (MCC reach_tag_test `0x140285BD0`, the last call of
/// `model_postprocess`; X `0x831EA968`): [`reach_model_lod_postprocess`],
/// [`reach_model_shadow_fade_distance`] and
/// [`reach_model_detail_postprocess`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachModelLod {
    pub begin: f32,
    pub disappear: f32,
    pub shadow_fade: f32,
    pub imposter_render: f32,
    pub instance_disappear: f32,
    pub midrange_detail: f32,
    pub close_detail: f32,
    pub tessellation_max: f32,
    pub policy: ReachImposterPolicy,
    /// The `imposter model` (+0x40, its index at +0x4C) is set.
    pub imposter_model: bool,
    /// The `render model` (+0, index +0x0C) is set and its render geometry
    /// has meshes (`render_model +0x68` > 0, `sub_18024A9F0`): with none
    /// every alpha stays 0.
    pub render_model: bool,
}

impl ReachModelLod {
    /// The fields of a `.model`'s root, `radius` the model's runtime
    /// bounding radius (`model_postprocess_bounding_sphere`).
    pub fn read(model: blam_tags::TagStruct<'_>, radius: f32, render_model: bool) -> Self {
        let real = |name: &str| model.read_real(name).unwrap_or(0.0);
        let (begin, disappear) = reach_model_lod_postprocess(real("begin fade distance"), real("disappear distance"), radius);
        let set = |name: &str| model.read_tag_ref_path(name).is_some_and(|path| !path.trim().is_empty());
        let detail = reach_model_detail_postprocess(
            ReachModelDetailFields {
                imposter_render: real("imposter render distance"),
                instance_disappear: real("instance disappear distance"),
                midrange_detail: real("midrange detail disappear distance"),
                close_detail: real("close detail disappear distance"),
                tessellation_max: real("tessellation max draw distance"),
            },
            begin,
            radius,
        );
        Self {
            begin,
            disappear,
            shadow_fade: reach_model_shadow_fade_distance(real("disappear distance"), real("begin fade distance"), real("shadow fade distance"), radius),
            imposter_render: detail.imposter_render,
            instance_disappear: detail.instance_disappear,
            midrange_detail: detail.midrange_detail,
            close_detail: detail.close_detail,
            tessellation_max: detail.tessellation_max,
            policy: ReachImposterPolicy::from_name(model.read_enum_option("imposter policy").as_deref()),
            imposter_model: set("imposter model"),
            render_model,
        }
    }

    /// "Has an imposter" (`sub_18024B84C`): an `imposter model` and a policy
    /// other than `never`.
    pub fn has_imposter(&self) -> bool {
        self.imposter_model && self.policy != ReachImposterPolicy::Never
    }
}

/// `model_postprocess_lod` (X `0x831EA968`) for the shadow fade distance:
/// with neither `disappear distance` nor `begin fade distance` set, the
/// disappear is `max(100 · runtime bounding radius, 25)` (2.5 with no
/// radius, the begin 2) and the begin 0.8 of it; with one set, the other
/// from it (begin 0.8 · disappear, disappear 1.2 · begin); a `shadow fade
/// distance` of 0 is 0.75 · begin.
pub fn reach_model_shadow_fade_distance(disappear: f32, begin: f32, shadow: f32, runtime_radius: f32) -> f32 {
    let (has_begin, has_disappear) = (begin > LOD_EPSILON, disappear > LOD_EPSILON);
    let begin = match (has_begin, has_disappear) {
        (true, _) => begin,
        (false, true) => 0.8 * disappear,
        (false, false) if runtime_radius >= LOD_EPSILON => 0.8 * (100.0 * runtime_radius).max(25.0),
        (false, false) => 2.0,
    };
    if shadow <= LOD_EPSILON { begin * 0.75 } else { shadow }
}

/// The `.model` distances past the fade's that `model_postprocess_lod`
/// fills in (as stored in, as it leaves them out).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachModelDetailFields {
    pub imposter_render: f32,
    pub instance_disappear: f32,
    pub midrange_detail: f32,
    pub close_detail: f32,
    pub tessellation_max: f32,
}

/// The rest of `model_postprocess_lod` (MCC reach_tag_test `0x140285BD0`,
/// read in the disassembly), each field "unset" at `≤ 1e-4`, `begin` the
/// postprocessed begin fade distance, `radius` the runtime bounding radius
/// (`hlmt +0x210`):
/// - imposter render: unset, `max(min(0.4·begin, 25·radius), 6)`;
/// - instance disappear: unset, `max(min(0.7·begin, 50·radius), 10)`;
/// - midrange detail: `min(imposter render, it)`, unset `0.25 ·` imposter
///   render; close detail likewise with `0.08`;
/// - tessellation max draw distance: unset, `3·radius`.
///
/// Halo 4's is the same ([`crate::objects::object_lod_halo4`]).
pub fn reach_model_detail_postprocess(fields: ReachModelDetailFields, begin: f32, radius: f32) -> ReachModelDetailFields {
    let unset = |v: f32| v <= LOD_EPSILON;
    let imposter_render = if unset(fields.imposter_render) { (0.4 * begin).min(25.0 * radius).max(6.0) } else { fields.imposter_render };
    let detail = |set: f32, share: f32| imposter_render.min(if unset(set) { share * imposter_render } else { set });
    ReachModelDetailFields {
        imposter_render,
        instance_disappear: if unset(fields.instance_disappear) { (0.7 * begin).min(50.0 * radius).max(10.0) } else { fields.instance_disappear },
        midrange_detail: detail(fields.midrange_detail, 0.25),
        close_detail: detail(fields.close_detail, 0.08),
        tessellation_max: if unset(fields.tessellation_max) { 3.0 * radius } else { fields.tessellation_max },
    }
}

/// The performance throttle's fade terms `sub_18024B84C` reads
/// (`xmmword_180CA0250`, copied from `performance_throttles` +16..+28 by
/// `sub_180270258`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachFadeThrottle {
    /// `g0`, `instance fade modifier`.
    pub instance: f32,
    /// `g1`, `object fade modifier`.
    pub object: f32,
    /// `g2`, `object detail fade modifier`.
    pub detail: f32,
    /// `g3`, `object imposter cutoff offset`.
    pub imposter_cutoff: f32,
}

impl ReachFadeThrottle {
    /// MCC's at its default video setting: the object fade modifier
    /// [`REACH_OBJECT_FADE_MODIFIER`]; the tags' 1 for the instance and
    /// detail modifiers and 0 offset \[unverified: whether the video
    /// setting scales those two was not read\].
    pub const MCC: Self = Self { instance: 1.0, object: REACH_OBJECT_FADE_MODIFIER, detail: 1.0, imposter_cutoff: 0.0 };
}

/// What one object's view brings to [`reach_compute_lod_and_alpha`] beside
/// its model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachLodView {
    /// The LOD distance `max(0, |centre − eye| − radius) · K`
    /// (`sub_18014E9E0`), unboosted.
    pub distance: f32,
    /// Render-info byte 8 over 255: the active camouflage (`sub_18024B1E8`).
    pub camo: f32,
    /// The shadow scale `dword_180B44634`, which `sub_18028B3D0` adapts to
    /// the casters each frame (1.0 at the start).
    pub shadow_scale: f32,
    /// A dead biped's, vehicle's or giant's ticks since it died (`game time
    /// − unit.time_of_death`, unit `+0x320`, set by `unit_died`
    /// `sub_180489AAC`, NONE from the unit's `new` `sub_18047D900`, never
    /// reset; `ida_q3.md` §2); none for a living unit or another object.
    /// A level preview has no deaths, so its callers pass none.
    pub ticks_since_death: Option<u32>,
}

/// The dead unit's distance boost (`sub_18024B2F4` → `sub_18024B84C`):
/// render-info byte 6 = `clamp(ticks, 0, 255)`, the scale `clamp(3 · byte
/// / 255, 1, 1.5)`: 1 up to tick 85, 1.5 from tick 128. 1 with no death.
pub fn reach_death_distance_boost(ticks_since_death: Option<u32>) -> f32 {
    ticks_since_death.map_or(1.0, |ticks| (3.0 * ticks.min(255) as f32 / 255.0).clamp(1.0, 1.5))
}

/// The shadow scale's factor for a dead unit (render-info bit 0x20:
/// `0.3`), 1 otherwise.
const DEAD_SHADOW_SCALE: f32 = 0.3;

/// `sub_18024B84C`'s alphas (output bytes `+0x89..+0x8E` over 255, kept as
/// reals here), with `sub_18024A810`'s tessellation fade.
///
/// Where the object renderer reads them (MCC haloreach.dll, the visibility
/// record's bytes at `+137..+142`; `ida_q4_reach_imposters.md`), and what
/// the renderer here does with each:
/// - **model** (`+137`): the object draws only with it above 0
///   (`sub_18029A960`). MCC sets no stipple on any object draw
///   (`setup_per_object_render_state` `sub_1802993E8` always passes fade
///   byte 255); the model's fade here is [`reach_object_fade`]'s, with the
///   imposter's hand-over where an imposter is drawn
///   ([`ReachImposterSwap::model`]: 0 under `always`, and past the
///   imposter ramp under `default`), drawn whole or not at all
///   ([`reach_object_drawn`], `FadeRange::drawn`).
/// - **instance** (`+138`, `min(model, instance groups')`): the object's
///   chosen instance placements draw only with it above 0
///   (`sub_18029A960` → `sub_18029A238`). Drawn: the placements' own mesh
///   gated by [`reach_instance_alpha`] (`DistanceFade::ObjectInstances`),
///   each on its node (`models::render_models::reach_instance_placement_node`).
/// - **imposter** (`+139`): whole (255) in the single-pass lighting pass,
///   blended over the model below that in the static-lighting pass
///   (`sub_18029A73C`). Drawn: [`ReachImposterSwap::imposter`]
///   (`DistanceFade::ObjectImposter`, blam-render
///   `render_objects_reach::imposters`).
/// - **shadow** (`+140`): the lightmap shadow's fade
///   (`render_lightmap_shadows_reach`).
/// - **midrange / close** (`+141`, `+142`): a byte of 0 skips the parts
///   flagged `draw cull distance medium` / `close` (`sub_140882B90`,
///   [`reach_detail_part_draws`]); the parts that draw take the model's
///   fade. Drawn: `DistanceFade::ObjectDetail`.
/// - **tessellation** (`out+0x48`, written by `sub_18024A810`; MCC
///   reach_tag_test `sub_1406EE6D0` → render info `+0x48`): computed but
///   unused. MCC Reach does not tessellate objects: reach_tag_test's shader
///   profiles are only `vs/ps/cs_5_0` (`0x142059F00`), it makes no HS/DS
///   context calls, its topology table (`0x142058FE8`) has no patch lists
///   and `render_tessellated_mesh` (`0x1420579E8`) is unreferenced
///   (`ida_q4_reach_tessellation.md`). Nothing reads it here.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachLodAlphas {
    pub model: f32,
    /// `min(model, instance groups' fade)`.
    pub instance: f32,
    pub imposter: f32,
    pub shadow: f32,
    pub midrange: f32,
    pub close: f32,
    pub tessellation: f32,
}

impl ReachLodAlphas {
    /// What is drawn of the object: its model's alpha, or its imposter's
    /// where that stands in. Without camouflage it is the distance fade
    /// alone, [`reach_object_fade`]'s.
    pub fn coverage(&self) -> f32 {
        self.model.max(self.imposter)
    }
}

/// `sub_18014EA48`, `compute_alpha_fade_from_distance`: `clamp((D·g − d) /
/// (min(b, D·g·a) + 1e-4), 0, 1)`.
pub fn reach_fade_ramp(d: f32, distance: f32, a: f32, b: f32, g: f32) -> f32 {
    let far = distance * g;
    ((far - d) / (b.min(far * a) + LOD_EPSILON)).clamp(0.0, 1.0)
}

/// The shadow's fade (`sub_18024B84C`): `clamp((S − d) / max(0.15·S, 1.5),
/// 0, 1)` with `S = scale · shadow fade distance` and `d` the unboosted LOD
/// distance, times `1 − clamp(5·camo, 0, 1)`. The floor is 1.5
/// (`0x3FC00000` in the disassembly; Hex-Rays prints 2.0, `ida_q2_reach_fade.md`).
pub fn reach_shadow_fade(d: f32, shadow_fade: f32, scale: f32, camo: f32) -> f32 {
    let s = scale * shadow_fade;
    let width = (0.15 * s).max(1.5);
    ((s - d) / width).clamp(0.0, 1.0) * (1.0 - (5.0 * camo).clamp(0.0, 1.0))
}

/// `compute_lod_and_alpha` for a Reach object (`sub_18024B84C` M
/// haloreach.dll, from `sub_18024A588`; `ida_q_reach.md` §4 and
/// `ida_q2_reach_fade.md`), with `ramp` = [`reach_fade_ramp`]:
/// - **boost**: a dead unit's `d' = d ·` [`reach_death_distance_boost`]
///   for the model, imposter and detail ramps; `d' = d` otherwise;
/// - **model**: `D = (g3 + disappear)·g1`, `B = (g3 + begin)·g1`, `α =
///   clamp((d' − D) / w, 0, 1)`, `w = B − D` below −1e-4, else −1e-4;
/// - **imposter** (an `imposter model` and policy not `never`), `v =
///   min(1.25 − 1.25·camo, 1)`: `always`, `imp = α·v` and the model alpha 0
///   (the jump to `xorps xmm9` at `0x18024BA7A`); `default`, `t =
///   ramp(d', imposter render, 1, 1.5, g1)`, `imp = (1 − t)·α·v`, and the
///   model alpha 0 when `t ≤ 0`;
/// - **instance**: `min(model, ramp(d, instance disappear, 0.7, 4, g0))`
///   (unboosted);
/// - **midrange / close detail**: `ramp(d', midrange|close, 0.5, 1, g2)` ×
///   the final model alpha;
/// - **shadow**: [`reach_shadow_fade`] at the unboosted `d`, its scale × 0.3
///   for a dead unit;
/// - **tessellation** (`sub_18024A810`): `1 − clamp((d − 0.6T) / (0.4T), 0,
///   1)` when `T > 1e-4 && T > d`, else 0;
/// - with no render model (or one without meshes) every alpha is 0.
///
/// Left out: the `flag` argument (its source untraced: it zeroes the model
/// and makes the imposter whole); `sub_1800D4F4C`'s forced shadow
/// (unidentified).
pub fn reach_compute_lod_and_alpha(lod: &ReachModelLod, throttle: &ReachFadeThrottle, view: &ReachLodView) -> ReachLodAlphas {
    if !lod.render_model {
        return ReachLodAlphas::default();
    }
    let d = view.distance;
    let boosted = d * reach_death_distance_boost(view.ticks_since_death);
    let g = throttle;
    let far = (g.imposter_cutoff + lod.disappear) * g.object;
    let near = (g.imposter_cutoff + lod.begin) * g.object;
    let width = if near - far < -LOD_EPSILON { near - far } else { -LOD_EPSILON };
    let alpha = ((boosted - far) / width).clamp(0.0, 1.0);
    let mut model = alpha;
    let mut imposter = 0.0;
    if lod.has_imposter() {
        let v = (1.25 - 1.25 * view.camo).min(1.0);
        if lod.policy == ReachImposterPolicy::Always {
            imposter = alpha * v;
            model = 0.0;
        } else {
            let t = reach_fade_ramp(boosted, lod.imposter_render, 1.0, 1.5, g.object);
            imposter = (1.0 - t) * alpha * v;
            if t <= 0.0 {
                model = 0.0;
            }
        }
    }
    let instance = model.min(reach_fade_ramp(d, lod.instance_disappear, 0.7, 4.0, g.instance));
    let detail = |distance: f32| reach_fade_ramp(boosted, distance, 0.5, 1.0, g.detail) * model;
    let shadow_scale = if view.ticks_since_death.is_some() { view.shadow_scale * DEAD_SHADOW_SCALE } else { view.shadow_scale };
    let t = lod.tessellation_max;
    let tessellation = if t > LOD_EPSILON && t > d { 1.0 - ((d - 0.6 * t) / (0.4 * t)).clamp(0.0, 1.0) } else { 0.0 };
    ReachLodAlphas {
        model,
        instance,
        imposter,
        shadow: reach_shadow_fade(d, lod.shadow_fade, shadow_scale, view.camo),
        midrange: detail(lod.midrange_detail),
        close: detail(lod.close_detail),
        tessellation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lod(policy: ReachImposterPolicy, imposter_model: bool) -> ReachModelLod {
        ReachModelLod {
            begin: 40.0,
            disappear: 50.0,
            shadow_fade: 30.0,
            imposter_render: 10.0,
            instance_disappear: 20.0,
            midrange_detail: 8.0,
            close_detail: 4.0,
            tessellation_max: 10.0,
            policy,
            imposter_model,
            render_model: true,
        }
    }

    const PLAIN: ReachFadeThrottle = ReachFadeThrottle { instance: 1.0, object: 1.0, detail: 1.0, imposter_cutoff: 0.0 };

    fn at(d: f32) -> ReachLodView {
        ReachLodView { distance: d, camo: 0.0, shadow_scale: 1.0, ticks_since_death: None }
    }

    /// A dead unit's boost: 1 until 85 ticks after death, then up to 1.5 at
    /// 128 and on; the model, imposter and detail ramps read `1.5 d`, the
    /// instance ramp and the shadow the plain `d`, the shadow at 0.3 of its
    /// distance. Control: no death, no boost.
    #[test]
    fn a_dead_unit_fades_by_its_boosted_distance() {
        assert_eq!([None, Some(0), Some(85), Some(128), Some(10_000)].map(reach_death_distance_boost), [1.0, 1.0, 1.0, 1.5, 1.5]);
        assert!((reach_death_distance_boost(Some(100)) - 300.0 / 255.0).abs() < 1e-6, "the ramp between");
        let lod = lod(ReachImposterPolicy::Never, false);
        let dead = |ticks| ReachLodView { ticks_since_death: Some(ticks), ..at(30.0) };
        let living = reach_compute_lod_and_alpha(&lod, &PLAIN, &at(30.0));
        assert_eq!(living.model, 1.0, "control: 30 is inside the begin fade");
        let fresh = reach_compute_lod_and_alpha(&lod, &PLAIN, &dead(10));
        assert_eq!(fresh, ReachLodAlphas { shadow: reach_shadow_fade(30.0, 30.0, 0.3, 0.0), ..living }, "before tick 85 only the shadow scale");
        let settled = reach_compute_lod_and_alpha(&lod, &PLAIN, &dead(200));
        assert!((settled.model - 0.5).abs() < 1e-4, "45 = 1.5 · 30, halfway down 40..50: {settled:?}");
        assert_eq!(settled.instance, settled.model.min(reach_fade_ramp(30.0, 20.0, 0.7, 4.0, 1.0)), "the instance ramp unboosted");
        assert_eq!(settled.shadow, reach_shadow_fade(30.0, 30.0, 0.3, 0.0));
    }

    /// The model fades linearly from begin to disappear; `always` hands the
    /// whole of it to the imposter and draws the model at 0; `default` keeps
    /// the model until the imposter ramp runs out, then the imposter alone.
    /// Either way the coverage is the distance fade's. Control: `never`, or
    /// no imposter model, keeps the model.
    #[test]
    fn the_imposter_policy_hands_the_model_over() {
        let plain = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Default, false), &PLAIN, &at(45.0));
        assert!((plain.model - 0.5).abs() < 1e-4 && plain.imposter == 0.0, "{plain:?}");
        let always = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Always, true), &PLAIN, &at(45.0));
        assert_eq!(always.model, 0.0, "`always` draws no model");
        assert!((always.imposter - 0.5).abs() < 1e-4);
        let near = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Default, true), &PLAIN, &at(5.0));
        assert_eq!((near.model, near.imposter), (1.0, 0.0), "inside the imposter distance, the model");
        let far = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Default, true), &PLAIN, &at(20.0));
        assert_eq!((far.model, far.imposter), (0.0, 1.0), "past it, the imposter");
        let never = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Never, true), &PLAIN, &at(20.0));
        assert_eq!((never.model, never.imposter), (1.0, 0.0), "control: `never`");
    }

    /// The instance groups, details and tessellation fade by their own
    /// distances under the model; the shadow by its own, its floor 1.5.
    /// Control: no render model, nothing.
    #[test]
    fn the_other_alphas_take_their_own_distances() {
        let a = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Never, false), &PLAIN, &at(7.5));
        assert_eq!(a.model, 1.0);
        assert_eq!(a.instance, 1.0, "instance: 20 with a 4 band");
        assert!((a.midrange - 0.5 / (1.0 + LOD_EPSILON)).abs() < 1e-5, "midrange: 8 with a 1 band: {a:?}");
        assert_eq!(a.close, 0.0, "past the close detail");
        assert!((a.tessellation - 0.625).abs() < 1e-5, "a 0.375 of the way down the 0.4 T band: {}", a.tessellation);
        let near = reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Never, false), &PLAIN, &at(5.0));
        assert_eq!(near.tessellation, 1.0, "below 0.6 T");
        assert_eq!(reach_compute_lod_and_alpha(&lod(ReachImposterPolicy::Never, false), &PLAIN, &at(11.0)).tessellation, 0.0, "past T");
        assert_eq!(a.shadow, 1.0);
        assert!((reach_shadow_fade(29.25, 30.0, 1.0, 0.0) - 0.75 / 4.5).abs() < 1e-5, "the 0.15 · S band");
        assert!((reach_shadow_fade(4.25, 5.0, 1.0, 0.0) - 0.5).abs() < 1e-5, "the 1.5 floor");
        assert_eq!(reach_shadow_fade(4.0, 5.0, 1.0, 0.2), 0.0, "camouflage takes it out at 0.2");
        let none = ReachModelLod { render_model: false, ..lod(ReachImposterPolicy::Default, true) };
        assert_eq!(reach_compute_lod_and_alpha(&none, &PLAIN, &at(1.0)), ReachLodAlphas::default(), "control");
    }

    /// `model_postprocess_lod`'s rest (reach_tag_test `0x140285BD0`): unset
    /// distances take their defaults from the begin fade and the radius,
    /// the details never past the imposter render distance; set ones stay.
    /// The detail cull: a flagged part goes once its alpha's byte is 0.
    #[test]
    fn the_postprocess_fills_the_detail_distances() {
        let unset = reach_model_detail_postprocess(ReachModelDetailFields::default(), 100.0, 0.5);
        assert_eq!(unset, ReachModelDetailFields { imposter_render: 12.5, instance_disappear: 25.0, midrange_detail: 3.125, close_detail: 1.0, tessellation_max: 1.5 });
        let floors = reach_model_detail_postprocess(ReachModelDetailFields::default(), 10.0, 0.01);
        assert_eq!((floors.imposter_render, floors.instance_disappear), (6.0, 10.0), "the floors");
        let set = ReachModelDetailFields { imposter_render: 9.0, instance_disappear: 15.0, midrange_detail: 20.0, close_detail: 5.0, tessellation_max: 7.0 };
        let kept = reach_model_detail_postprocess(set, 100.0, 0.5);
        assert_eq!(kept, ReachModelDetailFields { midrange_detail: 9.0, ..set }, "set values stay, the details at most the imposter's");
        let medium = crate::models::models::DetailCull { medium: true, close: false };
        assert!(reach_detail_part_draws(1.0 / 255.0, 0.0, medium), "a byte of 1 draws; the close alpha does not cull a medium part");
        assert!(!reach_detail_part_draws(0.99 / 255.0, 1.0, medium), "a byte of 0 culls");
        assert!(reach_detail_part_draws(0.0, 0.0, crate::models::models::DetailCull::default()), "control: no flag, no cull");
    }

    /// The hand-over the renderer draws ([`ReachImposterSwap`] over the
    /// distance fade, the instance alpha after it) gives
    /// `reach_compute_lod_and_alpha`'s model, imposter and instance alphas
    /// at every distance, for each policy at MCC's throttle. Control: an
    /// imposter not drawn hands nothing over.
    #[test]
    fn the_drawn_hand_over_is_the_games() {
        let m = REACH_OBJECT_FADE_MODIFIER;
        for policy in [ReachImposterPolicy::Default, ReachImposterPolicy::Never, ReachImposterPolicy::Always] {
            let own = lod(policy, true);
            let swap = ReachImposterSwap::of(&own, m, true);
            for d in [0.0, 5.0, 28.0, 29.2, 29.9, 30.1, 45.0, 59.0, 61.0, 121.0, 135.0, 149.0, 151.0] {
                let game = reach_compute_lod_and_alpha(&own, &ReachFadeThrottle::MCC, &at(d));
                let (b, far) = (own.begin * m, own.disappear * m);
                let alpha = if d >= far { 0.0 } else { ((far - d) / (far - b)).clamp(0.0, 1.0) };
                let model = swap.model(d, alpha);
                assert!((model - game.model).abs() < 1e-4, "{policy:?} model at {d}: {model} vs {game:?}");
                assert!((swap.imposter(d, alpha) - game.imposter).abs() < 1e-4, "{policy:?} imposter at {d}");
                assert!((reach_instance_alpha(d, own.instance_disappear, model) - game.instance).abs() < 1e-4, "{policy:?} instance at {d}");
            }
        }
        assert_eq!(ReachImposterSwap::of(&lod(ReachImposterPolicy::Always, true), m, false), ReachImposterSwap::None, "control");
        assert_eq!(ReachImposterSwap::None.model(1000.0, 0.5), 0.5);
    }

    /// The coverage is `reach_object_fade`'s distance fade, whatever the
    /// policy.
    #[test]
    fn the_coverage_is_the_distance_fade() {
        for policy in [ReachImposterPolicy::Default, ReachImposterPolicy::Never, ReachImposterPolicy::Always] {
            for d in [0.0, 12.0, 41.0, 45.0, 49.0, 51.0] {
                let alphas = reach_compute_lod_and_alpha(&lod(policy, true), &PLAIN, &at(d));
                let linear = if d >= 50.0 { 0.0 } else { ((50.0 - d) / 10.0).clamp(0.0, 1.0) };
                assert!((alphas.coverage() - linear).abs() < 1e-4, "{policy:?} at {d}: {alphas:?}");
            }
        }
    }
}
