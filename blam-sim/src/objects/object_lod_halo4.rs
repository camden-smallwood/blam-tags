//! Halo 4's object draw distances, model / imposter alphas and fades
//! (2-h4-placed.md §12, helper-derived `[read]`): what a previewer needs to
//! cut an object where the game does and to swap in its `imposter_model`.
//!
//! - [`Halo4ModelLod::postprocess`]: `model_postprocess_lod` (X `0x82D92F60`
//!   / M `0x1401E0A80`) fills each unset distance (≤ ε) of the `.model`
//!   from the others and the runtime radius `R`
//!   (`model_postprocess_bounding_sphere` X `0x82D97EE8` / M `0x1401DEFC0`:
//!   half the diagonal of `render_model.compression info[0]`'s position
//!   bounds, [`halo4_model_bounding_radius`]).
//! - [`halo4_lod_distance`]: `bounding_sphere_compute_lod_distance` (X
//!   `0x82A66560` / M `0x140495580`): `max(0, |centre − camera| − radius) × S`.
//! - [`halo4_fade`]: X `0x82A936C0` / M `0x140495D10`.
//! - [`Halo4ModelLod::alphas`]: `compute_lod_and_alpha` (X `0x839D7378` / M
//!   `0x140657DB0`): the model's and the imposter's alpha (the bytes at
//!   render info +277 and +279), the imposter policy (`model +162`) after.
//!
//! The game draws these alphas as a 16-level stencil stipple, not blended
//! (`rasterizer_stipple_set_fade_byte` X `0x82A7D800` / M `0x140909740`:
//! a pixel kept iff `(α >> 4) ≥ p`, the imposter's the complement):
//! [`halo4_stipple_level`].

/// ε of the postprocess and the fade.
pub const EPSILON: f32 = 1e-4;

/// `imposter policy` (`model +162`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Halo4ImposterPolicy {
    #[default]
    Default,
    Never,
    Always,
}

impl Halo4ImposterPolicy {
    /// The tag's enum value (0 default, 1 never, 2 always; others default).
    pub fn from_index(index: i64) -> Self {
        match index {
            1 => Self::Never,
            2 => Self::Always,
            _ => Self::Default,
        }
    }
}

/// A `.model`'s distances after `model_postprocess_lod`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4ModelLod {
    pub begin_fade: f32,
    pub disappear: f32,
    pub shadow_fade: f32,
    pub imposter_render: f32,
    pub instance_disappear: f32,
    pub midrange_detail: f32,
    pub close_detail: f32,
    pub tessellation_max: f32,
    /// The `imposter model` survived the postprocess (an `impo` with a
    /// mesh whose buffers exist and whose regions, permutations and mesh
    /// indices equal the render model's).
    pub has_imposter: bool,
    pub policy: Halo4ImposterPolicy,
}

/// The `.model` fields `model_postprocess_lod` reads, as stored.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4ModelLodFields {
    /// `begin fade distance` (+144), `disappear distance` (+140).
    pub begin_fade: f32,
    pub disappear: f32,
    /// `shadow fade distance` (+152).
    pub shadow_fade: f32,
    /// `imposter render distance` (+156).
    pub imposter_render: f32,
    /// `instance disappear distance` (+168).
    pub instance_disappear: f32,
    /// `midrange detail disappear distance` (+172), `close detail
    /// disappear distance` (+176).
    pub midrange_detail: f32,
    pub close_detail: f32,
    /// `tessellation max draw distance` (+180).
    pub tessellation_max: f32,
}

/// `R`: half the diagonal of the position bounds `x0, x1, y0, y1, z0, z1`.
pub fn halo4_model_bounding_radius(bounds: [f32; 6]) -> f32 {
    let [x0, x1, y0, y1, z0, z1] = bounds;
    0.5 * ((x1 - x0).powi(2) + (y1 - y0).powi(2) + (z1 - z0).powi(2)).sqrt()
}

impl Halo4ModelLod {
    /// `model_postprocess_lod` over `fields` with the runtime radius
    /// `radius`.
    pub fn postprocess(fields: &Halo4ModelLodFields, radius: f32, has_imposter: bool, policy: Halo4ImposterPolicy) -> Self {
        let unset = |v: f32| v <= EPSILON;
        let (mut begin, mut disappear) = (fields.begin_fade, fields.disappear);
        match (unset(begin), unset(disappear)) {
            (false, true) => disappear = 1.2 * begin,
            (true, false) => begin = 0.8 * disappear,
            (true, true) => {
                if radius < EPSILON {
                    (begin, disappear) = (2.0, 2.5);
                } else {
                    disappear = (100.0 * radius).max(25.0);
                    begin = 0.8 * disappear;
                }
            }
            (false, false) => {}
        }
        disappear = disappear.max(begin).max(EPSILON);
        let shadow_fade = if unset(fields.shadow_fade) { begin } else { fields.shadow_fade.min(begin) };
        let imposter_render = if unset(fields.imposter_render) { (0.4 * begin).min(25.0 * radius).max(6.0) } else { fields.imposter_render };
        let instance_disappear = if unset(fields.instance_disappear) { (0.7 * begin).min(50.0 * radius).max(10.0) } else { fields.instance_disappear };
        let detail = |set: f32, share: f32| if unset(set) { share * imposter_render } else { set.min(imposter_render) };
        let tessellation_max = if unset(fields.tessellation_max) { 3.0 * radius } else { fields.tessellation_max };
        Self {
            begin_fade: begin,
            disappear,
            shadow_fade,
            imposter_render,
            instance_disappear,
            midrange_detail: detail(fields.midrange_detail, 0.25),
            close_detail: detail(fields.close_detail, 0.08),
            tessellation_max,
            has_imposter,
            policy,
        }
    }

    /// `compute_lod_and_alpha`'s model and imposter alphas (0..1) at the
    /// LOD distance `dd` (already × the death scale for bipeds, vehicles
    /// and giants) under the throttle's `object fade modifier` `s`.
    ///
    /// Policy `never` keeps the model whole wherever the hand-over leaves
    /// any of it, or the imposter would stand whole, and fades it only with
    /// the imposter's far fade (Halo 4 Sapien 0x140ADE5F0, H2AMP Sapien
    /// 0x140ADCCB0).
    pub fn alphas(&self, dd: f32, s: f32) -> (f32, f32) {
        let (begin, disappear) = (self.begin_fade, self.disappear);
        let far_fade = || halo4_fade(dd, disappear, (disappear - begin) / disappear, disappear - begin, s);
        let (model, imposter) = if dd <= begin * s {
            if self.has_imposter {
                let model = halo4_fade(dd, self.imposter_render, 1.0, 2.0, s);
                (model, 1.0 - model)
            } else {
                (1.0, 0.0)
            }
        } else if self.has_imposter {
            (0.0, far_fade())
        } else {
            (far_fade(), 0.0)
        };
        match self.policy {
            Halo4ImposterPolicy::Default => (model, imposter),
            Halo4ImposterPolicy::Never => (if model > 0.0 { 1.0 } else { imposter }, 0.0),
            Halo4ImposterPolicy::Always => (0.0, if model > 0.0 { 1.0 } else { imposter }),
        }
    }
}

/// `bounding_sphere_compute_lod_distance`: `max(0, |centre − camera| −
/// radius) × scale` (`S` of 2-h4 §12: 1 at the reference field of view).
pub fn halo4_lod_distance(center: [f32; 3], radius: f32, camera: [f32; 3], scale: f32) -> f32 {
    let d = ((0..3).map(|k| (center[k] - camera[k]).powi(2)).sum::<f32>()).sqrt();
    (d - radius).max(0.0) * scale
}

/// The fade (X `0x82A936C0` / M `0x140495D10`): `D' = D·s`, `w' = min(D'·pct,
/// w) + ε`; 1 below `D' − w'`, 0 from `D'`, linear between.
pub fn halo4_fade(d: f32, distance: f32, percent: f32, width: f32, s: f32) -> f32 {
    let end = distance * s;
    let w = (end * percent).min(width) + EPSILON;
    if d >= end {
        0.0
    } else if d <= end - w {
        1.0
    } else {
        (end - d) / w
    }
}

/// An alpha's stipple byte level: `α × 255` truncated, `>> 4` (0..=15), the
/// pattern levels it keeps (`rasterizer_stipple_set_fade_byte`).
pub fn halo4_stipple_level(alpha: f32) -> u8 {
    ((alpha.clamp(0.0, 1.0) * 255.0) as u8) >> 4
}

/// Whether the `impo`'s regions and permutations lie as the render
/// model's, with equal mesh indices (`model_postprocess_lod`): each list
/// holds per region its permutations' `(mesh index, mesh count)`.
pub fn impo_matches(render: &[Vec<(i64, i64)>], impo: &[Vec<(i64, i64)>]) -> bool {
    render.len() == impo.len() && render.iter().zip(impo).all(|(r, i)| r.len() == i.len() && r.iter().zip(i).all(|(a, b)| a.0 == b.0))
}

/// Each region's permutations' `(mesh index, mesh count)` of a geometry's
/// owner (`regions` of a `render_model` or an `impo`).
pub fn region_meshes(tag: &blam_tags::TagFile) -> Vec<Vec<(i64, i64)>> {
    crate::tag_files::tag_fields::elements(tag.root(), "regions")
        .into_iter()
        .map(|region| {
            crate::tag_files::tag_fields::elements(region, "permutations")
                .into_iter()
                .map(|p| (p.read_int_any("mesh index").map_or(-1, |v| v as i64), p.read_int_any("mesh count").map_or(0, |v| v as i64)))
                .collect()
        })
        .collect()
}

/// A `.model`'s LOD inputs: the distances, the radius from its render
/// model, the policy, its `imposter model` path.
#[derive(Debug, Clone, Default)]
pub struct H4ModelLodRead {
    pub fields: Halo4ModelLodFields,
    pub radius: f32,
    pub policy: Halo4ImposterPolicy,
    pub imposter: Option<String>,
}

/// `model`'s LOD inputs (`render` its render model, for the radius).
pub fn read_model_lod(model: &blam_tags::TagFile, render: Option<&blam_tags::TagFile>) -> H4ModelLodRead {
    let m = model.root();
    let real = |name: &str| m.read_real(name).unwrap_or(0.0);
    let fields = Halo4ModelLodFields {
        begin_fade: real("begin fade distance"),
        disappear: real("disappear distance"),
        shadow_fade: real("shadow fade distance"),
        imposter_render: real("imposter render distance"),
        instance_disappear: real("instance disappear distance"),
        midrange_detail: real("midrange detail disappear distance"),
        close_detail: real("close detail disappear distance"),
        tessellation_max: real("tessellation max draw distance"),
    };
    // By the option's name (the policy enum's `default` / `never` / `always`).
    let policy = match m.read_enum_option("imposter policy").as_deref() {
        Some("never") => Halo4ImposterPolicy::Never,
        Some("always") => Halo4ImposterPolicy::Always,
        _ => Halo4ImposterPolicy::Default,
    };
    let radius = render.map_or(0.0, |render| {
        let b = blam_tags::geometry::read_compression_bounds_at_path(&render.root(), "render geometry", 0);
        halo4_model_bounding_radius([b.px_min, b.px_max, b.py_min, b.py_max, b.pz_min, b.pz_max])
    });
    let imposter = m.read_tag_ref_with_group("imposter model").map(|(_, path)| path.trim().to_owned()).filter(|path| !path.is_empty());
    H4ModelLodRead { fields, radius, policy, imposter }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The postprocess fills the defaults of 2-h4 §12: neither distance set
    /// gives disappear `max(100R, 25)` and begin 0.8 of it, the imposter at
    /// `max(min(0.4·begin, 25R), 6)`; one set derives the other (controls:
    /// set values are kept, the shadow fade capped at begin).
    #[test]
    fn the_postprocess_fills_the_defaults() {
        let lod = Halo4ModelLod::postprocess(&Halo4ModelLodFields::default(), 0.5, true, Halo4ImposterPolicy::Default);
        assert_eq!((lod.disappear, lod.begin_fade), (50.0, 40.0));
        assert!((lod.imposter_render - 12.5).abs() < 1e-6, "{lod:?}");
        assert!((lod.instance_disappear - 25.0).abs() < 1e-6);
        assert!((lod.midrange_detail - 0.25 * 12.5).abs() < 1e-6 && (lod.close_detail - 0.08 * 12.5).abs() < 1e-6);
        assert_eq!((lod.shadow_fade, lod.tessellation_max), (40.0, 1.5));
        let small = Halo4ModelLod::postprocess(&Halo4ModelLodFields::default(), 0.05, false, Halo4ImposterPolicy::Default);
        assert_eq!((small.disappear, small.begin_fade, small.imposter_render), (25.0, 20.0, 6.0), "the 25 and 6 floors");
        let begin_only = Halo4ModelLod::postprocess(&Halo4ModelLodFields { begin_fade: 30.0, shadow_fade: 99.0, ..Default::default() }, 1.0, false, Halo4ImposterPolicy::Default);
        assert_eq!((begin_only.begin_fade, begin_only.disappear, begin_only.shadow_fade), (30.0, 36.0, 30.0));
        let set = Halo4ModelLod::postprocess(&Halo4ModelLodFields { begin_fade: 30.0, disappear: 20.0, imposter_render: 7.0, ..Default::default() }, 1.0, true, Halo4ImposterPolicy::Default);
        assert_eq!((set.begin_fade, set.disappear, set.imposter_render), (30.0, 30.0, 7.0), "disappear raised to begin; a set imposter distance kept");
        assert_eq!(halo4_model_bounding_radius([-1.0, 1.0, -2.0, 2.0, 0.0, 0.0]), 0.5 * 20f32.sqrt());
    }

    /// The fade: 1 short of `D' − w'`, 0 from `D'`, linear between; `s`
    /// scales the distance.
    #[test]
    fn the_fade_ramps_to_the_distance() {
        assert_eq!(halo4_fade(5.0, 10.0, 1.0, 2.0, 1.0), 1.0);
        assert_eq!(halo4_fade(10.0, 10.0, 1.0, 2.0, 1.0), 0.0);
        assert!((halo4_fade(9.0, 10.0, 1.0, 2.0, 1.0) - 1.0 / (2.0 + EPSILON)).abs() < 1e-5);
        assert_eq!(halo4_fade(15.0, 10.0, 1.0, 2.0, 2.0), 1.0, "the modifier moves the fade out");
    }

    /// The model hands over to its imposter at the imposter distance and
    /// the imposter fades out to the disappear distance; a model without an
    /// imposter stays whole to begin and fades out to disappear (the
    /// control); the policies override.
    #[test]
    fn alphas_swap_the_model_for_its_imposter() {
        let lod = Halo4ModelLod::postprocess(&Halo4ModelLodFields::default(), 0.5, true, Halo4ImposterPolicy::Default);
        assert_eq!(lod.alphas(5.0, 1.0), (1.0, 0.0), "near: the model");
        assert_eq!(lod.alphas(20.0, 1.0), (0.0, 1.0), "past the imposter distance (12.5): the imposter");
        let (m, i) = lod.alphas(11.5, 1.0);
        assert!(m > 0.0 && i > 0.0 && (m + i - 1.0).abs() < 1e-6, "in the 2 wu band both: {m} {i}");
        assert_eq!(lod.alphas(45.0, 1.0).0, 0.0);
        assert!(lod.alphas(45.0, 1.0).1 > 0.0 && lod.alphas(45.0, 1.0).1 < 1.0, "the imposter fades from begin to disappear");
        assert_eq!(lod.alphas(50.0, 1.0), (0.0, 0.0), "gone at disappear");
        let plain = Halo4ModelLod { has_imposter: false, ..lod };
        assert_eq!(plain.alphas(20.0, 1.0), (1.0, 0.0), "no imposter: the model to begin");
        assert!(plain.alphas(45.0, 1.0).0 > 0.0 && plain.alphas(45.0, 1.0).1 == 0.0);
        let never = Halo4ModelLod { policy: Halo4ImposterPolicy::Never, ..lod };
        for dd in [5.0, 11.5, 20.0, 40.0] {
            assert_eq!(never.alphas(dd, 1.0), (1.0, 0.0), "whole through the hand-over band at {dd}");
        }
        assert_eq!(never.alphas(45.0, 1.0), (lod.alphas(45.0, 1.0).1, 0.0), "it fades out where the imposter would");
        let always = Halo4ModelLod { policy: Halo4ImposterPolicy::Always, ..lod };
        assert_eq!(always.alphas(5.0, 1.0), (0.0, 1.0));
        assert_eq!(halo4_stipple_level(1.0), 15);
        assert_eq!(halo4_stipple_level(0.05), 0);
        assert_eq!(halo4_lod_distance([10.0, 0.0, 0.0], 2.0, [0.0; 3], 1.0), 8.0);
    }
}
