//! Halo 4's lens flares: their flags, curves and reflections, read off the tag and placed on an object.

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::bitmaps::bitmap_images::Gen3Bitmap;
use crate::objects::object_markers::MarkerFrame;
use crate::objects::object_attachments::{ObjectAttachment, attached, object_attachments};
use crate::effects::lens_flares::OcclusionOffset;
use blam_tags::bitmap::SamplerKind;
use crate::tag_files::tag_fields::{elements, has_flag};
use crate::effects::lens_flares_gen3::rotation_function;
use crate::math::function_definitions::tag_function_at;
use blam_tags::{TagFile, TagFunction, TagStruct};
use crate::objects::object_attachments::MemoByPath;
use crate::objects::object_attachments::Placement;
use crate::objects::object_attachments::placed_at_markers;
use crate::effects::lens_flares::CoronaRotation;
use crate::effects::lens_flares::FlareColorCurve;
use crate::effects::lens_flares::bitmap_aspect;
use crate::effects::lens_flares::block_function;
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
    /// Into the flare's images.
    pub image: usize,
    /// `lens_flare_get_bitmap_aspect_ratio`.
    pub aspect: [f32; 2],
    /// Degrees.
    pub rotation_offset: f32,
    pub axis_offset: f32,
    pub offset_bounds: [f32; 2],
    pub radius: Arc<TagFunction>,
    pub scale: [Arc<TagFunction>; 2],
    pub brightness: Arc<TagFunction>,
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

/// A `lens_flare` tag, by field name: the kit holds two reflection layouts.
#[derive(Debug, Clone)]
pub struct H4LensFlare {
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
    /// Each reflection's bitmap image, by `image`.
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

pub fn read_h4_lens_flare(reader: &TagLoader, path: &str) -> Option<H4LensFlare> {
    let tag = reader.load(path, "lens_flare", *b"lens").ok()?;
    let root = tag.root();
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let flags = H4FlareFlags::read(root);
    let bitmap = root
        .read_tag_ref_path("bitmap")
        .filter(|path| !path.is_empty());
    let mut images: Vec<(String, i16, Gen3Bitmap)> = Vec::new();
    let mut reflections = Vec::new();
    // Each tag reflection's place among those kept, so the tag's occlusion
    // index still names the reflection it meant once some are left out.
    let mut kept: Vec<Option<usize>> = Vec::new();
    for reflection in elements(root, "reflections") {
        kept.push(None);
        let curve = |name: &str| {
            reflection
                .descend(name)
                .and_then(|holder| tag_function_at(&holder, "function"))
                .map(Arc::new)
        };
        let override_map = reflection
            .read_tag_ref_path("bitmap override")
            .filter(|path| !path.is_empty());
        let Some(path) = override_map.or_else(|| bitmap.clone()) else {
            continue;
        };
        // The curves first, so a reflection left out for want of one leaves
        // no bitmap behind that nothing draws.
        let (Some(radius), Some(scale_x), Some(scale_y), Some(brightness)) = (
            curve("radius curve"),
            curve("scale curve X"),
            curve("scale curve Y"),
            curve("brightness curve"),
        ) else {
            continue;
        };
        let Ok(index) = i16::try_from(reflection.read_int_any("bitmap index").unwrap_or(0)) else {
            continue;
        };
        let image = match images
            .iter()
            .position(|(known, at, _)| *known == path && *at == index)
        {
            Some(image) => image,
            None => {
                let Some(read) = reader.read_gen3_bitmap(&path, index, SamplerKind::Texture2D)
                else {
                    continue;
                };
                images.push((path, index, read));
                images.len() - 1
            }
        };
        let color = match curve("color curve") {
            Some(curve) => H4ReflectionColor::Curve(curve),
            None => {
                let color = reflection.read_rgb("color");
                H4ReflectionColor::Constant([color.red, color.green, color.blue])
            }
        };
        let bounds = reflection.read_real_bounds("offset bounds");
        reflections.push(H4Reflection {
            flags: H4ReflectionFlags::read(reflection),
            image,
            aspect: bitmap_aspect(&images[image].2.0),
            rotation_offset: reflection.read_real("rotation offset").unwrap_or(0.0),
            axis_offset: reflection.read_real("axis offset").unwrap_or(0.0),
            offset_bounds: [bounds.lower, bounds.upper],
            radius,
            scale: [scale_x, scale_y],
            brightness,
            color,
            modulation: reflection.read_real("modulation factor").unwrap_or(0.0),
            tint_power: reflection.read_real("tint power").unwrap_or(0.0),
        });
        if let Some(place) = kept.last_mut() {
            *place = Some(reflections.len() - 1);
        }
    }
    if reflections.is_empty() {
        return None;
    }
    Some(H4LensFlare {
        flags,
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
        inner_scale: real("occlusion inner radius scale"),
        falloff_function: root
            .read_int_any("falloff function")
            .and_then(|at| u8::try_from(at).ok())
            .unwrap_or(0),
        rotation_function: rotation_function(root),
        rotation_scale: real("rotation function scale"),
        time_brightness: block_function(root, "time brightness"),
        age_brightness: block_function(root, "age brightness"),
        time_rotation: block_function(root, "time rotation"),
        age_rotation: block_function(root, "age rotation"),
        time_color: FlareColorCurve::read(root, "time color"),
        age_color: FlareColorCurve::read(root, "age color"),
        reflections,
        images: images.into_iter().map(|(_, _, image)| image).collect(),
    })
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
/// transition, whether each reflection eases the last one's opacity, and
/// whether it tests at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H4OcclusionRule {
    pub falloff_function: u8,
    pub feedback: bool,
    pub tests: bool,
}

/// One reflection's draw before its occlusion (OF-H4): its place among the
/// flare's reflections, its draw at opacity 1, and whether its radius
/// follows the opacity.
#[derive(Debug, Clone, PartialEq)]
pub struct H4ReflectionDraw {
    pub reflection: usize,
    pub draw: H4FlareDraw,
    pub radius_by_occlusion: bool,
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
        for Placement {
            place,
            node,
            only_under,
        } in placed_at_markers(markers, &name, &frame)
        {
            flares.push(H4FlareAt {
                object: owner,
                node,
                position: place.position,
                forward: place.axes[0],
                only_under,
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
