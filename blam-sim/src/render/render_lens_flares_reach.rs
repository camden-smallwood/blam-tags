//! Reach's lens flares: where they are and what each is, drawn through
//! Halo 3's flare layer (the occlusion resolve, a texel per flare, and
//! reflection 0's draw).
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
//! - objects' and the sky's `lens_flare` attachments (the sky's at
//!   `sun_flare`), and the `lens_flare` parts of the effects objects'
//!   attachments start (G-FL), as Halo 3's [`halo3_flare_sources`] finds them
//!   `[inferred: Reach keeps Halo 3's three lens_flares_create callers]`.
//!
//! The tag is Reach's: a reflection's `radius` and `brightness` bounds are
//! runtime fields the kit leaves 0 (every kit flare read so far); Reach
//! takes the `radius curve` and `brightness curve` at the flare's scale
//! instead (`lens_flare_evaluate_parameters`, X `0x826A9978`), and its `occlusion inner
//! radius scale` is a real fraction where Halo 3's is an enum, and its
//! occlusion box grows from that fraction toward the whole flare as the flare
//! shrinks on screen (`reach_occlusion_share`).
//! [`reach_flare_tag_at`] reads both into Halo 3's tag at the flare's scale:
//! an `stli` light's is its colour's brightest channel past 1
//! (`lens_flares_create_internal`, X `0x826A8950`; the light's own scale 1),
//! an attachment's 1; the colour over that channel tints the reflection's
//! colour unless it ignores external colour. The near and far fades and the
//! falloff / cutoff cone are the tag's [`FlareFade`](crate::effects::lens_flares::FlareFade),
//! which Halo 3's draw applies.
//!
//! What is Halo 3's and not read for Reach (`lens_flares_create` and
//! occlusion are open, 3-reach §9.11) `[inferred: Reach descends from it]`:
//! the patch, the resolve's count (G-FL's shared taps, passed over the
//! whole area as Ares' `expected_pixel_count`), `k_minimum_visible_lens_flare`,
//! the falloff function and the single reflection drawn. The kit's `lens_flare`
//! carries the fields Halo 3's reader names.

use crate::effects::lens_flares_gen3::light_flare_scale_and_tint;
use crate::game::game_rules::SimRules;
use crate::tag_files::tag_fields::has_flag;
use crate::objects::lights::Halo3Lights;
use crate::objects::object_lights_reach::{ObjectLightFlare, reach_object_light_flares};
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lens_flares::{FlareOwner, FlareSource, Halo3FlareTag, Halo3Flares, halo3_flare_sources};
use crate::scenario::scenario_level_assembly_reach::ReachLevelAssembly;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use crate::render::render_view::View;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

/// A `lens_flare` as Halo 3's flare layer draws it, Reach's fields in place
/// of Halo 3's (module doc): the radius and brightness from their curves at
/// scale 1, the inner share as Reach's fraction.
pub fn reach_flare_tag(path: &str, root: &blam_tags::TagStruct<'_>) -> Halo3FlareTag {
    reach_flare_tag_at(path, root, 1.0)
}

/// [`reach_flare_tag`] with the curves taken at `scale`.
pub fn reach_flare_tag_at(path: &str, root: &blam_tags::TagStruct<'_>, scale: f32) -> Halo3FlareTag {
    use crate::math::function_definitions::tag_function_at;
    let mut tag = Halo3FlareTag::read(path, root);
    let reflection = root.field("reflections").and_then(|f| f.as_block()).and_then(|b| b.iter().next());
    if let Some(reflection) = reflection {
        let curve = |name: &str| reflection.descend(name).and_then(|c| tag_function_at(&c, "function"));
        if let (Some(radius), Some(brightness)) = (curve("radius curve"), curve("brightness curve")) {
            let r = radius.evaluate(scale, 0.0);
            let b = brightness.evaluate(scale, 0.0);
            tag.radius = [r, r];
            tag.brightness = [b, b];
            // Reach's occlusion box (`lens_flare_render_internal`, X
            // `0x826A8CE0`): the patch is `inner + (1 − inner)(1 −
            // saturate((width + height in pixels) / 600))` of the flare, or
            // `inner` alone with `use simple occlusion box test` (Halo 3's
            // fixed share). A negative share asks Halo 3's resolve for the
            // former (the flare resolve's lead).
            let inner = root.read_real("occlusion inner radius scale").unwrap_or(1.0).clamp(0.0, 1.0);
            let simple = root.read_flag_names("flags").unwrap_or_default().iter().any(|(_, n)| n.starts_with("use simple occlusion box test"));
            tag.inner_share = if simple { inner } else { -inner };
        }
    }
    tag
}

/// Reach's occlusion share for a flare `pixels` wide plus high on screen
/// (the CPU twin of the resolve's rule): `inner + (1 − inner)(1 −
/// saturate(pixels / 600))`.
#[cfg(test)]
pub fn reach_occlusion_share(inner: f32, pixels: f32) -> f32 {
    inner + (1.0 - inner) * (1.0 - (pixels / 600.0).clamp(0.0, 1.0))
}

/// What hangs a flare on an `stli` light: the light's origin and fade out
/// distance (the flare is dropped with the light).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightFlare {
    pub origin: [f32; 3],
    pub fade_out: f32,
    /// The light's colour (definition colour × intensity) and the flare
    /// scale it gives ([`light_flare_scale_and_tint`]).
    pub colour: [f32; 3],
    pub scale: f32,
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
    /// The weight `light_prepare_for_window` gives the light from `eye`.
    pub fn priority_weight(&self, eye: [f32; 3], fov_scale: f32) -> f32 {
        let Some((near, far)) = self.priority else { return 1.0 };
        let d = (0..3).map(|k| (self.sphere.center[k] - eye[k]).powi(2)).sum::<f32>().sqrt().max(0.1);
        let size = (self.sphere.radius / (d * 2.0 * fov_scale)).clamp(0.0, 1.0);
        let priority = (1.0 - size) * far + size * near;
        ((priority - 0.3) / 0.2).clamp(0.0, 1.0)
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
    // The attachments' tags, read again as Reach's.
    for tag in &mut flares.tags {
        if let Ok(read) = p.read_tag("lens_flare", &tag.path) {
            *tag = reach_flare_tag(&tag.path, &read.root());
        }
    }
    let mut riding: Vec<Option<FlareRide>> = vec![None; flares.sources.len()];
    let mut light_index = 0u32;
    for bsp in &assembly.bsps {
        for light in &bsp.lights {
            let index = light_index;
            light_index += 1;
            let Some(reference) = &light.lens_flare else { continue };
            let colour = [light.color.red, light.color.green, light.color.blue];
            let Some((tag, scale)) = light_flare_tag(&mut flares, p, &reference.path, 1.0, colour, reach_flare_tag_at) else { continue };
            let at = light.lens_flare_position;
            flares.sources.push(FlareSource {
                owner: FlareOwner::Light(index),
                tag,
                position: [at.x, at.y, at.z],
                forward: [light.forward.i, light.forward.j, light.forward.k],
                tint: colour,
                scale: 1.0,
            });
            riding.push(Some(FlareRide::Light(LightFlare {
                origin: [light.origin.x, light.origin.y, light.origin.z],
                fade_out: light.fade_out_distance,
                colour,
                scale,
            })));
        }
    }
    // The objects' lights, each while the view lists it.
    push_object_light_flares(&mut flares, &mut riding, reach_object_light_flares(objects, reader), p, reach_flare_tag_at);
    (flares, riding)
}

/// Adds the flares of objects' lights (Reach's [`reach_object_light_flares`],
/// Halo 4's `h4_object_light_flares`) to `flares`, their tags read by `read`
/// at the light's flare scale, each riding its light's listing.
pub fn push_object_light_flares(
    flares: &mut Halo3Flares,
    riding: &mut Vec<Option<FlareRide>>,
    lights: Vec<ObjectLightFlare>,
    p: &BackendTags,
    read: fn(&str, &blam_tags::TagStruct<'_>, f32) -> Halo3FlareTag,
) {
    riding.resize(flares.sources.len(), None);
    for light in lights {
        let Some((tag, _)) = light_flare_tag(flares, p, &light.lens_flare, light.scale, light.color, read) else { continue };
        flares.sources.push(FlareSource {
            owner: FlareOwner::ObjectLight { object: light.object, light: light.light },
            tag,
            position: light.position,
            forward: light.forward,
            tint: light.color,
            scale: 1.0,
        });
        riding.push(Some(FlareRide::ObjectLight(light.listed)));
    }
}

/// A light's flare tag in `flares`' table (added when new) and the scale it
/// was read at: the light's colour sets the flare's scale, at which its
/// curves are read (`read`, the game's), and tints it
/// (`lens_flare_evaluate_parameters` multiplies the reflection's colour by
/// the instance's, reach_tag_test 0x14085B69E, unless the reflection is
/// `ignore external color`): a tag per (path, scale, tint).
/// `lens_flares_create_internal` (0x14085C5E0) takes the light's own
/// `scale`: 1 for an `stli` light, an attached light's primary scale (datum
/// `+176`, `light_update_state` 0x140D61E60). The instance keeps the tint as
/// a `pixel32` (`+0x1C`, read back by 0x14040D310), so in steps of 1/255.
/// None for a first-person flare or one that does not read.
fn light_flare_tag(
    flares: &mut Halo3Flares,
    p: &BackendTags,
    path: &str,
    scale: f32,
    colour: [f32; 3],
    read: fn(&str, &blam_tags::TagStruct<'_>, f32) -> Halo3FlareTag,
) -> Option<(u32, f32)> {
    let (scale, tint) = light_flare_scale_and_tint(scale, colour);
    let tint = tint.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() / 255.0);
    let flare = match p.read_tag("lens_flare", path) {
        Ok(read_tag) => {
            let root = read_tag.root();
            let mut flare = read(path, &root, scale);
            let ignores = root
                .field("reflections")
                .and_then(|f| f.as_block())
                .and_then(|b| b.iter().next())
                .is_some_and(|r| has_flag(r, "flags", "ignore external color"));
            if !ignores {
                (0..3).for_each(|k| flare.color[k] *= tint[k]);
            }
            flare
        }
        Err(error) => {
            flares.warnings.push(format!("lens_flare {path}: {error}"));
            return None;
        }
    };
    if flare.first_person_only {
        return None;
    }
    let tag = match flares.tags.iter().position(|t| *t == flare) {
        Some(known) => known as u32,
        None => {
            flares.tags.push(flare);
            (flares.tags.len() - 1) as u32
        }
    };
    Some((tag, scale))
}

/// Whether a source draws for `view`: an attachment always, an `stli`
/// light's while the eye is inside its fade out distance, an object light's
/// while the view lists the light ([`ListedLight::listed`]).
pub fn flare_drawn(riding: Option<&FlareRide>, view: &View) -> bool {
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
        let lamp = FlareRide::Light(LightFlare { origin: [0.0; 3], fade_out: 50.0, colour: [1.0; 3], scale: 1.0 });
        assert!(flare_drawn(None, &view_from([-1000.0, 0.0, 0.0])));
        assert!(flare_drawn(Some(&lamp), &view_from([-49.0, 0.0, 0.0])));
        assert!(!flare_drawn(Some(&lamp), &view_from([-50.0, 0.0, 0.0])));
    }

    /// An object light's flare draws while its sphere meets the view and its
    /// priority weight is above 0: a light behind the eye is out of the list
    /// (the control: the same light ahead), and a `default`-priority light
    /// (near 4, far −0.5) drops out once it is small on screen, its
    /// priority under 0.3, while `never priority cull` keeps it.
    #[test]
    fn an_object_lights_flare_needs_the_light_listed() {
        let lamp = |x: f32, priority| FlareRide::ObjectLight(ListedLight { sphere: BoundingSphere { center: [x, 0.0, 0.0], radius: 1.0 }, priority });
        let default = Some((REACH_PRIORITY_NEAR[0], REACH_PRIORITY_FAR[0]));
        let view = view_from([0.0; 3]);
        // size = 1 / (d · 2 · fov scale): the priority crosses 0.3 where
        // size = 0.8 / 4.5.
        let fov_scale = crate::decorators::decorator_draw::camera_fov_scale(&view);
        let crossing = 1.0 / (0.8 / 4.5 * 2.0 * fov_scale);
        assert!(flare_drawn(Some(&lamp(crossing * 0.5, default)), &view), "ahead, near");
        assert!(!flare_drawn(Some(&lamp(-crossing * 0.5, default)), &view), "behind the eye");
        assert!(flare_drawn(Some(&lamp(crossing * 0.9, default)), &view), "just inside the crossing");
        assert!(!flare_drawn(Some(&lamp(crossing * 1.1, default)), &view), "past it the weight is 0");
        assert!(flare_drawn(Some(&lamp(crossing * 10.0, None)), &view), "never priority cull");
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

    /// A small flare tests nearly its whole radius, a big one its inner
    /// share (the control: Halo 3's rule keeps the inner share at any size).
    #[test]
    fn reachs_occlusion_box_grows_as_the_flare_shrinks() {
        assert_eq!(reach_occlusion_share(0.125, 0.0), 1.0);
        assert_eq!(reach_occlusion_share(0.125, 600.0), 0.125);
        assert_eq!(reach_occlusion_share(0.125, 1200.0), 0.125);
        assert!((reach_occlusion_share(0.125, 300.0) - 0.5625).abs() < 1e-6);
        assert_ne!(reach_occlusion_share(0.125, 60.0), 0.125, "Halo 3's fixed share must disagree for a small flare");
    }

    /// Kit (M10-LAMPS): m10's farm lamps' flares read their fades as the
    /// game's `lens_flare_evaluate_parameters` takes them (reach_tag_test
    /// 0x14085B27A: `+1C` near fade distance, `+20` far fade distance), so
    /// from the user's camera 30 wu off the lamps keep none of their
    /// brightness, at their near fade distance all of it. The cone keeps the lamp seen head on
    /// and puts out one seen from past the cutoff (the control).
    #[test]
    fn kit_m10_lamp_flares_fade_with_distance() {
        use crate::tag_files::BackendTags;
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let kit = BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, tags, blam_tags::test_kits::definitions_root());
        let cases = [("objects\\levels\\shared\\lights\\fx\\flare_m10_large_a", [3.0, 12.0]), ("objects\\levels\\shared\\lights\\fx\\flare_m10_small_a", [2.0, 6.0])];
        for (path, far_fade) in cases {
            let read = kit.read_tag("lens_flare", path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let tag = reach_flare_tag_at(path, &read.root(), 1.48);
            println!("{path}: fade {:?}, radius {:?}, brightness {:?}, by distance {}", tag.fade, tag.radius, tag.brightness, tag.radius_by_distance);
            assert_eq!(tag.fade.far_fade, far_fade, "{path}");
            let [near, far] = far_fade;
            assert_eq!(tag.fade.at(30.0, 0.0), 0.0, "{path}: from 30 wu");
            assert_eq!(tag.fade.at(near, 0.0), 1.0, "{path}: at its near fade distance");
            let between = tag.fade.at((near + far) * 0.5, 0.0);
            assert!(between > 0.0 && between < 1.0, "{path}: between ({between})");
            let [falloff, cutoff] = tag.fade.cones;
            assert!(falloff < cutoff, "{path}: a cone");
            assert_eq!(tag.fade.at(near, cutoff + 0.01), 0.0, "{path}: control, past the cutoff");
        }
    }

    /// A light brighter than 1 scales its flare by its brightest channel and
    /// tints it by its colour over that; a dim one keeps scale 1 and its
    /// colour (the control).
    #[test]
    fn a_bright_light_scales_its_flare() {
        assert_eq!(light_flare_scale_and_tint(1.0, [8.0, 4.0, 2.0]), (8.0, [1.0, 0.5, 0.25]));
        assert_eq!(light_flare_scale_and_tint(1.0, [0.5, 0.9, 0.2]), (1.0, [0.5, 0.9, 0.2]));
    }
}
