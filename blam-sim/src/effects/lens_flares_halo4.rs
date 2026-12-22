//! The gen3 games' lens flares: their flags, curves and reflections, read off the tag by each game's rules
//! ([`FlareRules`]) into Halo 4's shape, the widest; and Halo 4's placed on an object.

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::bitmaps::bitmap_images::Gen3Bitmap;
use crate::objects::object_markers::MarkerFrame;
use crate::objects::object_attachments::{ObjectAttachment, attached, object_attachments};
use crate::effects::lens_flares::OcclusionOffset;
use blam_tags::bitmap::SamplerKind;
use crate::tag_files::tag_fields::{elements, has_flag};
use crate::effects::lens_flares_gen3::flare_attachment_markers;
use crate::math::function_definitions::tag_function_at;
use blam_tags::{TagFile, TagFunction, TagStruct};
use crate::objects::object_attachments::MemoByPath;
use crate::effects::lens_flares::CoronaRotation;
use crate::effects::lens_flares::FlareColorCurve;
use crate::effects::lens_flares::{FlareBounds, FlareCurve, FlarePass, FlareRules};
use crate::effects::lens_flares::block_function;
use crate::effects::lens_flares::image_aspect;
use crate::effects::lens_flares::occlusion_inner_scale;
use crate::render::render_view::ViewFrame;
use std::sync::Arc;

pub const SMALLEST: f32 = 1e-4;

/// `lens_flares_render`'s least visible share that draws.
#[cfg(any(test, feature = "test-support"))]
pub const MINIMUM_VISIBLE: f32 = 0.05;

/// The fewest samples `lens_flares_render` counts a patch as, seen or expected.
#[cfg(any(test, feature = "test-support"))]
pub const FEWEST_SAMPLES: f32 = 10.0;

/// Width plus height, in pixels, past which a patch tests its inner share alone.
pub const OCCLUSION_PIXELS: f32 = 600.0;

/// The `lens_flare` `flags` the preview reads.
#[derive(Debug, Clone, Copy)]
pub struct H4FlareFlags {
    pub rotate_occlusion_box: bool,
    pub no_occlusion_test: bool,
    pub first_person_only: bool,
    pub simple_occlusion_box: bool,
    pub no_opacity_feedback: bool,
    /// Not `don't autofade`: an effect's flare fades with its age.
    pub autofades: bool,
}

impl H4FlareFlags {
    fn read(root: TagStruct<'_>) -> Self {
        let flagged = |wanted: &str| has_flag(root, "flags", wanted);
        Self {
            rotate_occlusion_box: flagged("rotate occlusion testing box with lens flare"),
            no_occlusion_test: flagged("no occlusion test"),
            first_person_only: flagged("only render in first person"),
            simple_occlusion_box: flagged("use simple occlusion box test"),
            no_opacity_feedback: flagged("no reflection opacity feedback"),
            autofades: !flagged("don't autofade"),
        }
    }
}

/// A reflection's `flags` the preview reads.
#[derive(Debug, Clone, Copy)]
pub struct H4ReflectionFlags {
    pub rotate_from_center: bool,
    pub radius_by_distance: bool,
    pub radius_by_occlusion: bool,
    pub ignore_external_color: bool,
    pub lock_x: bool,
    pub lock_y: bool,
    pub proximity_input: bool,
    pub mirror: bool,
    pub flip_u: bool,
    pub flip_v: bool,
}

impl H4ReflectionFlags {
    fn read(reflection: TagStruct<'_>) -> Self {
        let flagged = |wanted: &str| has_flag(reflection, "flags", wanted);
        Self {
            rotate_from_center: flagged("rotate from center of screen"),
            radius_by_distance: flagged("radius scaled by distance"),
            radius_by_occlusion: flagged("radius scaled by occlusion factor"),
            ignore_external_color: flagged("ignore external color"),
            lock_x: flagged("lock to flare X"),
            lock_y: flagged("lock to flare Y"),
            proximity_input: flagged("proximity to center as function input"),
            mirror: flagged("mirror across flare"),
            flip_u: flagged("flip U coordinate"),
            flip_v: flagged("flip V coordinate"),
        }
    }
}

/// One of a flare's `reflections` (148 bytes at run time).
#[derive(Debug, Clone)]
pub struct H4Reflection {
    pub flags: H4ReflectionFlags,
    pub pass: FlarePass,
    /// Into the flare's images.
    pub image: usize,
    /// `lens_flare_get_bitmap_aspect_ratio`.
    pub aspect: [f32; 2],
    /// Degrees.
    pub rotation_offset: f32,
    pub axis_offset: f32,
    pub offset_bounds: [f32; 2],
    pub radius: FlareCurve,
    /// Its width's and its height's share of the radius.
    pub scale: [FlareCurve; 2],
    pub brightness: FlareCurve,
    pub color: H4ReflectionColor,
    pub modulation: f32,
    pub tint_power: f32,
}

#[derive(Debug, Clone)]
pub enum H4ReflectionColor {
    Curve(Arc<TagFunction>),
    /// A Reach-era tag's constant, where it has no curve.
    Constant([f32; 3]),
}

/// A `lens_flare` tag, by field name: the kits hold several reflection
/// layouts. Halo 3's, ODST's and Reach's are read into it too, each by its
/// own [`FlareRules`].
#[derive(Debug, Clone)]
pub struct H4LensFlare {
    pub rules: &'static FlareRules,
    pub flags: H4FlareFlags,
    /// Radians.
    pub falloff: f32,
    pub cutoff: f32,
    pub near_fade: [f32; 2],
    /// `near fade distance`, `far fade distance`.
    pub far_fade: [f32; 2],
    /// The reflection the occlusion patch is sized by, as an index into
    /// the reflections kept; `None` when the tag's own was left out.
    pub occlusion_reflection: Option<usize>,
    pub occlusion_offset: f32,
    pub offset_direction: OcclusionOffset,
    pub inner_scale: f32,
    pub falloff_function: u8,
    pub rotation_function: CoronaRotation,
    pub rotation_scale: f32,
    pub time_brightness: Option<Arc<TagFunction>>,
    pub age_brightness: Option<Arc<TagFunction>>,
    pub time_rotation: Option<Arc<TagFunction>>,
    pub age_rotation: Option<Arc<TagFunction>>,
    pub time_color: Option<FlareColorCurve>,
    pub age_color: Option<FlareColorCurve>,
    pub reflections: Vec<H4Reflection>,
    /// Each reflection's bitmap image, by `image`; none for a flare whose
    /// caller keeps its maps itself ([`H4LensFlare::read`]).
    pub images: Vec<Gen3Bitmap>,
}

/// The kept reflection a tag reflection index names: a negative index is the
/// first, one past the tag's reflections stays past them (the draw then takes
/// the last, as the game does), and one that was left out names none.
pub fn kept_reflection(kept: &[Option<usize>], index: i128) -> Option<usize> {
    let index = usize::try_from(index.max(0)).unwrap_or(usize::MAX);
    match kept.get(index) {
        Some(place) => *place,
        None => Some(usize::MAX),
    }
}

/// The curves one reflection draws by.
struct ReflectionCurves {
    radius: FlareCurve,
    scale: [FlareCurve; 2],
    brightness: FlareCurve,
    /// They are the tag's bounds: Halo 3's legacy pass and ODST's draw them.
    by_bounds: bool,
}

impl ReflectionCurves {
    /// None for a reflection that lacks a curve its game reads.
    fn read(reflection: TagStruct<'_>, rules: &FlareRules) -> Option<Self> {
        let whole = || FlareCurve::Bounds([1.0; 2]);
        let radius = reflection.read_real_bounds("radius");
        let brightness = reflection.read_fraction_bounds("brightness");
        let (radius, brightness) = ([radius.lower, radius.upper], [brightness.lower, brightness.upper]);
        let any_set = radius.iter().chain(&brightness).any(|bound| *bound != 0.0);
        let brightness = match rules.bounds {
            FlareBounds::Only => Some(FlareCurve::Fraction(brightness)),
            // The upgrade clamps each bound, not the value between them.
            FlareBounds::BeforeCurves if any_set => Some(FlareCurve::Bounds(brightness.map(|bound| bound.clamp(0.0, 1.0)))),
            FlareBounds::BeforeCurves | FlareBounds::Unread => None,
        };
        if let Some(brightness) = brightness {
            return Some(Self { radius: FlareCurve::Bounds(radius), scale: [whole(), whole()], brightness, by_bounds: true });
        }
        let curve = |name: &str| reflection_function(reflection, name).map(FlareCurve::Function);
        let stretch = |name: &str| if rules.stretch_curves { curve(name) } else { Some(whole()) };
        Some(Self {
            radius: curve("radius curve")?,
            scale: [stretch("scale curve X")?, stretch("scale curve Y")?],
            brightness: curve("brightness curve")?,
            by_bounds: false,
        })
    }
}

/// The function of a reflection's curve `name`.
fn reflection_function(reflection: TagStruct<'_>, name: &str) -> Option<Arc<TagFunction>> {
    tag_function_at(&reflection.descend(name)?, "function").map(Arc::new)
}

/// `path`'s flare by the rules of the reader's game, its maps decoded; none
/// for one that cannot be read or has nothing to draw.
pub fn read_h4_lens_flare(reader: &TagLoader, path: &str) -> Option<H4LensFlare> {
    let tag = reader.load(path, "lens_flare", *b"lens").ok()?;
    let mut images: Vec<(String, i16, Gen3Bitmap)> = Vec::new();
    let mut flare = H4LensFlare::read(tag.root(), FlareRules::of_game(reader.game()), &mut |path, index| {
        let known = images.iter().position(|(known, at, _)| known == path && *at == index);
        let image = match known {
            Some(image) => image,
            None => {
                images.push((path.to_owned(), index, reader.read_gen3_bitmap(path, index, SamplerKind::Texture2D)?));
                images.len() - 1
            }
        };
        Some((image, image_aspect(&images[image].2.0)))
    })?;
    flare.images = images.into_iter().map(|(_, _, image)| image).collect();
    Some(flare)
}

/// Gives a reflection's bitmap and image index its place among the caller's
/// maps and its aspect; none where the caller knows no such map.
pub type ImageOf<'a> = dyn FnMut(&str, i16) -> Option<(usize, [f32; 2])> + 'a;

impl H4LensFlare {
    /// A `lens_flare` tag's root by `rules`, with no images. `image_of` gives
    /// each reflection's bitmap and image index its place among the caller's
    /// maps and its aspect; a reflection it knows no map for is left out.
    /// None with no reflection left.
    pub fn read(
        root: TagStruct<'_>,
        rules: &'static FlareRules,
        image_of: &mut ImageOf<'_>,
    ) -> Option<Self> {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let own_bitmap = |holder: TagStruct<'_>, field: &str| {
            holder.read_tag_ref_path(field).filter(|path| !path.is_empty())
        };
        let bitmap = own_bitmap(root, "bitmap");
        let mut reflections = Vec::new();
        // Each tag reflection's place among those kept, so the tag's occlusion
        // index still names the reflection it meant once some are left out.
        let mut kept: Vec<Option<usize>> = Vec::new();
        for reflection in elements(root, "reflections") {
            if !rules.every_reflection && !kept.is_empty() {
                break;
            }
            // Gone before the occlusion index is read (H3 Sapien 0x1405C8070).
            if rules.drops_disabled && has_flag(reflection, "flags", "disabled for debugging") {
                continue;
            }
            let asks_for_legacy = has_flag(reflection, "flags", "use legacy H3 flares system");
            kept.push(None);
            let override_map = rules.bitmap_override.and_then(|field| own_bitmap(reflection, field));
            let Some(path) = override_map.or_else(|| bitmap.clone()) else {
                continue;
            };
            // The curves first, so a reflection left out for want of one leaves
            // no bitmap behind that nothing draws.
            let Some(curves) = ReflectionCurves::read(reflection, rules) else {
                continue;
            };
            let Ok(index) = i16::try_from(reflection.read_int_any("bitmap index").unwrap_or(0)) else {
                continue;
            };
            let Some((image, aspect)) = image_of(&path, index) else {
                continue;
            };
            let color = match reflection_function(reflection, "color curve") {
                Some(curve) => H4ReflectionColor::Curve(curve),
                None => {
                    let color = reflection.read_rgb("color");
                    H4ReflectionColor::Constant([color.red, color.green, color.blue])
                }
            };
            let bounds = reflection.read_real_bounds("offset bounds");
            let mut flags = H4ReflectionFlags::read(reflection);
            flags.proximity_input &= !curves.by_bounds;
            let legacy = asks_for_legacy || curves.by_bounds;
            let tint_power = reflection.read_real("tint power").unwrap_or(0.0);
            reflections.push(H4Reflection {
                flags,
                pass: if legacy { FlarePass::Legacy } else { rules.pass },
                image,
                aspect,
                rotation_offset: reflection.read_real("rotation offset").unwrap_or(0.0),
                axis_offset: reflection.read_real("axis offset").unwrap_or(0.0),
                offset_bounds: [bounds.lower, bounds.upper],
                radius: curves.radius,
                scale: curves.scale,
                brightness: curves.brightness,
                color,
                modulation: reflection.read_real("modulation factor").unwrap_or(0.0),
                tint_power: rules.default_tint_power.filter(|_| tint_power <= SMALLEST).unwrap_or(tint_power),
            });
            if let Some(place) = kept.last_mut() {
                *place = Some(reflections.len() - 1);
            }
        }
        if reflections.is_empty() {
            return None;
        }
        // Halo 3 and ODST name the inner share, the others store it.
        let inner_scale = match root.read_enum_option("occlusion inner radius scale") {
            Some(_) => occlusion_inner_scale(root).unwrap_or(1.0),
            None => real("occlusion inner radius scale"),
        };
        Some(Self {
            rules,
            flags: H4FlareFlags::read(root),
            falloff: real("falloff angle"),
            cutoff: real("cutoff angle"),
            near_fade: [
                real("near fade begin distance"),
                real("near fade end distance"),
            ],
            far_fade: [real("near fade distance"), real("far fade distance")],
            occlusion_reflection: kept_reflection(
                &kept,
                root.read_int_any("occlusion reflection index").unwrap_or(0),
            ),
            occlusion_offset: real("occlusion offset distance"),
            offset_direction: OcclusionOffset::read(root, OcclusionOffset::TowardViewer),
            inner_scale,
            falloff_function: root
                .read_int_any("falloff function")
                .and_then(|at| u8::try_from(at).ok())
                .unwrap_or(0),
            rotation_function: CoronaRotation::read(root),
            rotation_scale: real("rotation function scale"),
            time_brightness: block_function(root, "time brightness"),
            age_brightness: block_function(root, "age brightness"),
            time_rotation: block_function(root, "time rotation"),
            age_rotation: block_function(root, "age rotation"),
            time_color: FlareColorCurve::read(root, "time color"),
            age_color: FlareColorCurve::read(root, "age color"),
            reflections,
            images: Vec::new(),
        })
    }
}

/// A flare at a marker of the object it is attached to.
#[derive(Debug, Clone)]
pub struct H4FlareAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    pub secondary_by: String,
    pub change_color: Option<usize>,
    pub flare: Arc<H4LensFlare>,
}

/// A point's normalized device x and y and the projection's scale there, or none
/// behind the eye.
pub type Projection<'a> = &'a dyn Fn([f32; 3]) -> Option<([f32; 2], [f32; 2])>;

/// The camera, as the flares read it.
pub struct H4FlareView<'a> {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub viewport: [f32; 2],
    /// A point's normalized device x and y, and the projection's x and y
    /// scale there (`P[0][0]`, `P[1][1]` for a point at its depth), or none
    /// behind the eye.
    pub project: Projection<'a>,
}

impl H4FlareView<'_> {
    /// The eye and its axes, without the viewport and projection.
    pub fn frame(&self) -> ViewFrame {
        ViewFrame {
            eye: self.eye,
            forward: self.forward,
            right: self.right,
            up: self.up,
        }
    }
}

/// `lens_flare_render_occlusion`'s world quad, and how many samples it would
/// pass seen whole.
#[derive(Debug, Clone, PartialEq)]
pub struct H4OcclusionPatch {
    pub corners: [[f32; 3]; 4],
    pub expected: f32,
}

/// One reflection's draw: explicit 46's constants.
#[derive(Debug, Clone, PartialEq)]
pub struct H4FlareDraw {
    pub image: usize,
    pub pass: FlarePass,
    /// `centerRotation`, `flareScale`, `flareOrigin_offsetBounds`,
    /// `transformedAxes`.
    pub center_rotation: [f32; 4],
    pub scale: [f32; 4],
    pub origin_bounds: [f32; 4],
    pub axes: [f32; 4],
    pub mirror: bool,
    /// `modulationFactor`, `tintColor`.
    pub modulation: [f32; 4],
    pub tint: [f32; 4],
    pub flip: [bool; 2],
}

/// What OF-H4's GPU resolve needs of a flare's occlusion: its falloff
/// transition, whether each reflection eases the last one's opacity, how
/// many times it runs between two, and whether the flare tests at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H4OcclusionRule {
    pub falloff_function: u8,
    pub feedback: bool,
    pub transitions: u32,
    pub tests: bool,
}

impl H4OcclusionRule {
    /// How many times the transition runs for reflection `reflection`: each
    /// eases the last's opacity, the first the visibility; once from the
    /// visibility without that feedback.
    pub fn steps(self, reflection: usize) -> u32 {
        if self.feedback { (reflection as u32 + 1) * self.transitions } else { 1 }
    }
}

/// One reflection's draw before its occlusion (OF-H4): its place among the
/// flare's reflections, its draw at opacity 1, and how many times its radius
/// is scaled by the opacity ([`FlareRules::radius_scalings`]; 0: never).
#[derive(Debug, Clone, PartialEq)]
pub struct H4ReflectionDraw {
    pub reflection: usize,
    pub draw: H4FlareDraw,
    pub radius_scalings: u32,
}

/// An object's attached `lens_flare`s, at every marker of each name; none
/// that draw only in first person.
pub fn read_h4_flares(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<H4FlareAt> {
    let mut flares = Vec::new();
    let lens_group = u32::from_be_bytes(*b"lens");
    let mut read: MemoByPath<Option<Arc<H4LensFlare>>> = MemoByPath::default();
    for attachment in object_attachments(object, &[lens_group]) {
        let ObjectAttachment {
            path,
            marker: name,
            scale_by,
            secondary_by,
            change_color,
            ..
        } = attachment;
        let flare = read.get_or_read(&path, |path| read_h4_lens_flare(reader, path).map(Arc::new));
        let Some(flare) = flare.filter(|flare| !flare.flags.first_person_only) else {
            continue;
        };
        for marker in flare_attachment_markers(markers, &name) {
            let (place, node) = frame(&marker);
            flares.push(H4FlareAt {
                object: owner,
                node,
                position: place.position,
                forward: place.axes[0],
                only_under: marker.only_under,
                scale_by: scale_by.clone(),
                secondary_by: secondary_by.clone(),
                change_color,
                flare: Arc::clone(&flare),
            });
        }
    }
    flares
}

attached!(H4FlareAt);
