//! Reach's lens flares: where they are and what each is, drawn through
//! Halo 3's flare layer (the occlusion resolve, a texel per flare, and every
//! reflection's draw).
//!
//! The sources are Reach's (3-reach §3, read in X):
//!
//! - every created `stli` light with a `lens flare reference`, bake-only
//!   lights included (`light_submit_lens_flares`, X `0x82B7AED0`, runs over
//!   the visible-light list with no "produces light" test), at R-E's
//!   `lens_flare_position` (a spot's moved along its forward by the near
//!   attenuation minimum), facing its forward, tinted by the light's colour;
//!   a light is out of the list once the eye is past its `fade out
//!   distance` (X `0x82B75BB0`), so its flare is too;
//! - every active `light` an object attaches whose tag has a `Lens Flare`
//!   (`light_submit_lens_flares`' object branch, reach_tag_test
//!   0x140D61250), at the first marker of its attachment's name with no
//!   offset, tinted and scaled by the light's colour
//!   ([`reach_object_light_flares`]), while the light is in the view's
//!   visible-light list ([`ListedLight`]);
//! - objects' and the skies' `lens_flare` attachments, and the `lens_flare`
//!   parts of the effects objects' attachments start (G-FL), as Halo 3's
//!   [`halo3_flare_sources`] finds them (Reach Sapien 0x140BDC940). A sky's
//!   are submitted with the sky (0x140BB2AC0 to 0x140BDC8B0), so only the
//!   one the view draws has any ([`flare_drawn`]).
//!
//! The tag is read and evaluated by Reach's rules
//! ([`FlareRules::REACH`](crate::effects::lens_flares::FlareRules::REACH)).

use crate::game::game_rules::SimRules;
use crate::objects::lights::Halo3Lights;
use crate::objects::object_lights_reach::reach_object_light_flares;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares, halo3_flare_sources};
use crate::scenario::scenario_level_assembly_reach::ReachLevelAssembly;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use crate::render::render_view::View;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

/// What hangs a flare on an `stli` light: the light's origin and fade out
/// distance (the flare is dropped with the light).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightFlare {
    pub origin: [f32; 3],
    pub fade_out: f32,
}

/// `light_prepare_for_window`'s priority tables (reach_tag_test
/// 0x141A0B8A0 near, 0x141A0B8D0 far), by `light_priority_enumeration`
/// option: Reach's `default` is 4 near and −0.5 far (Halo 3's 5 and 0,
/// `render_lights::PRIORITY_NEAR`).
pub const REACH_PRIORITY_NEAR: [f32; 12] = [4.0, 20.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -5.0];
pub const REACH_PRIORITY_FAR: [f32; 12] = [-0.5, 10.0, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0, -10.0];
/// Halo 4's priority has no tag fields (halo4_tag_test 0x140E5EC90): 5 near,
/// 0 far.
pub const HALO4_PRIORITY: (f32, f32) = (5.0, 0.0);

/// What keeps an object's light in a view's visible-light list, the list
/// `light_submit_lens_flares` walks (Reach 0x140830D30, Halo 4
/// `c_lights_view::submit_attachments` 0x1408B0100). The list is filled by
/// the visibility collection (Reach 0x140471220, Halo 4 0x140780550, from
/// the lights of each visible cluster, `collect_objects_and_lights_from_regions`
/// 0x140470F10): a light goes in when
///
/// - `light_visible` holds (Reach 0x140D61670, Halo 4 0x140E60A90): the
///   light is active, its bounding radius above 1e-4 and its colour bright
///   enough (Reach: a channel above 0.01; Halo 4: the channels' sum of
///   magnitudes above 1e-4), the tag's first-person and splitscreen flags
///   aside;
/// - its priority weight is above 0 (Reach 0x140D5EBF0, Halo 4
///   0x140E5EC90): `size = saturate(radius / (max(d, 0.1) · 2 · fov
///   scale))`, `d` from the eye to the sphere's centre, the priority `(1 −
///   size)·far + size·near`, the weight `saturate((priority − 0.3) / 0.2)`;
///   `never priority cull` keeps the weight 1;
/// - the sphere meets the view (a cluster's portal-clipped volume, Reach
///   0x1406A3560, Halo 4 0x14079FA10, for the cluster the light was found
///   in) `[not followed: the whole view frustum stands for the cluster's
///   volumes]`.
///
/// The sphere is the light's bounds (Reach 0x140D619A0, Halo 4 0x140E60E30):
/// a point light's position and its reach; a cone's centre moved along its
/// forward ([`cone_bounds`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListedLight {
    pub sphere: BoundingSphere,
    /// `(near, far)` priority; `None` for `never priority cull`.
    pub priority: Option<(f32, f32)>,
}

impl ListedLight {
    /// The priority `light_prepare_for_window` gives the light from `eye`;
    /// none for `never priority cull`.
    pub fn priority_from(&self, eye: [f32; 3], fov_scale: f32) -> Option<f32> {
        let (near, far) = self.priority?;
        let d = (0..3).map(|k| (self.sphere.center[k] - eye[k]).powi(2)).sum::<f32>().sqrt().max(0.1);
        let size = (self.sphere.radius / (d * 2.0 * fov_scale)).clamp(0.0, 1.0);
        Some((1.0 - size) * far + size * near)
    }

    /// The weight that priority gives it.
    pub fn priority_weight(&self, eye: [f32; 3], fov_scale: f32) -> f32 {
        self.priority_from(eye, fov_scale).map_or(1.0, |priority| ((priority - 0.3) / 0.2).clamp(0.0, 1.0))
    }

    /// Whether `view` lists the light.
    pub fn listed(&self, view: &View) -> bool {
        let fov_scale = crate::decorators::decorator_draw::camera_fov_scale(view);
        self.priority_weight(view.position, fov_scale) > 0.0 && sphere_test(&view.frustum(), &self.sphere) != SphereTest::Outside
    }
}

/// A cone light's bounding sphere (Reach 0x140D619A0, Halo 4 0x140E60E30):
/// the cone `length` long from its apex, of full angle `angle`, its apex
/// `behind` the light's position along `forward`. Under 120° (Reach) the
/// sphere through the cone's far rim, `length / (2 cos(angle / 2))` about
/// that far along, when it is smaller than the length; else the length
/// about the apex.
pub fn cone_bounds(position: [f32; 3], forward: [f32; 3], angle: f32, length: f32, behind: f32) -> BoundingSphere {
    let (mut radius, mut along) = (length, 0.0);
    if angle < 2.094_395_2 {
        let rim = 0.5 * length / (angle * 0.5).cos();
        if length > rim {
            radius = rim;
            along = rim;
        }
    }
    let at = along - behind;
    BoundingSphere { center: std::array::from_fn(|k| position[k] + forward[k] * at), radius }
}

/// What a flare source rides: an `stli` light (dropped past its fade out
/// distance) or an object's light (dropped while out of the view's
/// visible-light list).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlareRide {
    Light(LightFlare),
    ObjectLight(ListedLight),
}

/// The level's flares: Halo 3's sources, every `stli` light's, and those of
/// the `light`s objects attach ([`reach_object_light_flares`]), and per
/// source what it rides (`None` for an attachment); `sim` is the kit's
/// game's simulation rules.
pub fn reach_flare_sources(
    level: &Level,
    objects: &LevelObjects,
    assembly: &ReachLevelAssembly,
    p: &BackendTags,
    reader: &TagLoader,
    sim: &SimRules,
) -> (Halo3Flares, Vec<Option<FlareRide>>) {
    let mut flares = halo3_flare_sources(level, objects, &Halo3Lights::default(), 0.0, p, sim);
    let mut riding: Vec<Option<FlareRide>> = vec![None; flares.sources.len()];
    let mut light_index = 0u32;
    for bsp in &assembly.bsps {
        for light in &bsp.lights {
            let index = light_index;
            light_index += 1;
            let Some(reference) = &light.lens_flare else { continue };
            let Some(tag) = flares.tag(p, &reference.path) else { continue };
            let at = light.lens_flare_position;
            flares.sources.push(FlareSource {
                owner: FlareOwner::Light(index),
                tag,
                position: [at.x, at.y, at.z],
                forward: [light.forward.i, light.forward.j, light.forward.k],
                tint: [light.color.red, light.color.green, light.color.blue],
                scale: 1.0,
                sky_follow: None,
                live: None,
                functions: None,
            });
            riding.push(Some(FlareRide::Light(LightFlare {
                origin: [light.origin.x, light.origin.y, light.origin.z],
                fade_out: light.fade_out_distance,
            })));
        }
    }
    // The objects' lights, each while the view lists it. The scale is the
    // light's own (datum `+176`, `light_update_state`, reach_tag_test
    // 0x140D61E60).
    for light in reach_object_light_flares(objects, reader) {
        let Some(tag) = flares.tag(p, &light.lens_flare) else { continue };
        flares.sources.push(FlareSource {
            owner: FlareOwner::ObjectLight { object: light.object, light: light.light },
            tag,
            position: light.position,
            forward: light.forward,
            tint: light.color,
            scale: light.scale,
            sky_follow: None,
            live: light.live,
            functions: None,
        });
        riding.push(Some(FlareRide::ObjectLight(light.listed)));
    }
    (flares, riding)
}

/// Whether a source draws for `view`, which draws `sky`
/// (`ScenarioModel::skies` index): a sky's attachment with its sky (Reach
/// Sapien 0x140BB2AC0), another attachment always, an `stli` light's while
/// the eye is inside its fade out distance, an object light's while the view
/// lists the light ([`ListedLight::listed`]).
pub fn flare_drawn(owner: FlareOwner, riding: Option<&FlareRide>, view: &View, sky: Option<u16>) -> bool {
    if !owner.shown_under(sky) {
        return false;
    }
    match riding {
        None => true,
        Some(FlareRide::Light(l)) => (0..3).map(|i| (l.origin[i] - view.position[i]).powi(2)).sum::<f32>().sqrt() < l.fade_out,
        Some(FlareRide::ObjectLight(listed)) => listed.listed(view),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view at `eye` looking down +x, 90° wide.
    fn view_from(eye: [f32; 3]) -> View {
        use crate::render::render_view::{look_along, reversed_infinite_projection};
        View {
            position: eye,
            view: look_along(eye, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.05),
            size: [1280, 720],
            forward: [1.0, 0.0, 0.0],
            depth: Default::default(),
        }
    }

    /// An attachment's flare always draws; a light's only inside its fade
    /// out distance (the control: the same light from past it).
    #[test]
    fn a_lights_flare_goes_with_the_light() {
        let lamp = FlareRide::Light(LightFlare { origin: [0.0; 3], fade_out: 50.0 });
        let light = FlareOwner::Light(0);
        assert!(flare_drawn(FlareOwner::Object { object: 0, attachment: 0 }, None, &view_from([-1000.0, 0.0, 0.0]), None));
        assert!(flare_drawn(light, Some(&lamp), &view_from([-49.0, 0.0, 0.0]), None));
        assert!(!flare_drawn(light, Some(&lamp), &view_from([-50.0, 0.0, 0.0]), None));
    }

    /// m45 has several skies with a sun flare each: only the sky the view
    /// draws has its flares, and a view that draws none has none.
    #[test]
    fn a_skys_flare_draws_only_with_its_sky() {
        let view = view_from([0.0; 3]);
        let sun = |sky| FlareOwner::Sky { sky, attachment: 0 };
        assert!(flare_drawn(sun(1), None, &view, Some(1)));
        assert!(!flare_drawn(sun(0), None, &view, Some(1)), "another sky's");
        assert!(!flare_drawn(sun(0), None, &view, None), "no sky drawn");
    }

    /// An object light's flare draws while its sphere meets the view and its
    /// priority weight is above 0: a light behind the eye is out of the list
    /// (the control: the same light ahead), and a `default`-priority light
    /// (near 4, far −0.5) drops out once it is small on screen, its
    /// priority under 0.3, while `never priority cull` keeps it.
    #[test]
    fn an_object_lights_flare_needs_the_light_listed() {
        let view = view_from([0.0; 3]);
        let drawn = |x: f32, priority| {
            let lamp = FlareRide::ObjectLight(ListedLight { sphere: BoundingSphere { center: [x, 0.0, 0.0], radius: 1.0 }, priority });
            flare_drawn(FlareOwner::ObjectLight { object: 0, light: 0 }, Some(&lamp), &view, None)
        };
        let default = Some((REACH_PRIORITY_NEAR[0], REACH_PRIORITY_FAR[0]));
        // size = 1 / (d · 2 · fov scale): the priority crosses 0.3 where
        // size = 0.8 / 4.5.
        let fov_scale = crate::decorators::decorator_draw::camera_fov_scale(&view);
        let crossing = 1.0 / (0.8 / 4.5 * 2.0 * fov_scale);
        assert!(drawn(crossing * 0.5, default), "ahead, near");
        assert!(!drawn(-crossing * 0.5, default), "behind the eye");
        assert!(drawn(crossing * 0.9, default), "just inside the crossing");
        assert!(!drawn(crossing * 1.1, default), "past it the weight is 0");
        assert!(drawn(crossing * 10.0, None), "never priority cull");
    }

    /// A narrow cone's sphere sits through its far rim, a wide one's about
    /// its apex with the whole length (Reach 0x140D619A0's two cases).
    #[test]
    fn cone_bounds_follow_the_cones_angle() {
        let narrow = cone_bounds([0.0; 3], [1.0, 0.0, 0.0], 60f32.to_radians(), 10.0, 0.0);
        let rim = 5.0 / 30f32.to_radians().cos();
        assert!((narrow.radius - rim).abs() < 1e-4 && (narrow.center[0] - rim).abs() < 1e-4, "{narrow:?}");
        let wide = cone_bounds([0.0; 3], [1.0, 0.0, 0.0], 150f32.to_radians(), 10.0, 2.0);
        assert_eq!(wide.radius, 10.0);
        assert!((wide.center[0] + 2.0).abs() < 1e-5, "back by the apex: {wide:?}");
    }

    /// Kit (M10-LAMPS): m10's farm lamps' flares read their fades as the
    /// game's `lens_flare_evaluate_parameters` takes them (reach_tag_test
    /// 0x14085B27A: `+1C` near fade distance, `+20` far fade distance), so
    /// from the user's camera 30 wu off the lamps keep none of their
    /// brightness, at their near fade distance all of it. The cone keeps the lamp seen head on
    /// and puts out one seen from past the cutoff (the control).
    #[test]
    fn kit_m10_lamp_flares_fade_with_distance() {
        use crate::effects::lens_flares::FlareFade;
        use crate::render::render_lens_flares::Halo3FlareTag;
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let kit = BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, tags, blam_tags::test_kits::definitions_root());
        let cases = [("objects\\levels\\shared\\lights\\fx\\flare_m10_large_a", [3.0, 12.0]), ("objects\\levels\\shared\\lights\\fx\\flare_m10_small_a", [2.0, 6.0])];
        for (path, far_fade) in cases {
            let tag = Halo3FlareTag::load(&kit, path).unwrap_or_else(|e| panic!("{e}"));
            let lens = tag.lens.unwrap_or_else(|| panic!("{path}: draws nothing"));
            let fade = FlareFade { cones: [lens.falloff, lens.cutoff], near_fade: lens.near_fade, far_fade: lens.far_fade };
            println!("{path}: {fade:?}, {} reflections", lens.reflections.len());
            assert_eq!(fade.far_fade, far_fade, "{path}");
            let [near, far] = far_fade;
            assert_eq!(fade.at(30.0, 0.0), 0.0, "{path}: from 30 wu");
            assert_eq!(fade.at(near, 0.0), 1.0, "{path}: at its near fade distance");
            let between = fade.at((near + far) * 0.5, 0.0);
            assert!(between > 0.0 && between < 1.0, "{path}: between ({between})");
            assert!(lens.falloff < lens.cutoff, "{path}: a cone");
            assert_eq!(fade.at(near, lens.cutoff + 0.01), 0.0, "{path}: control, past the cutoff");
        }
    }
}
