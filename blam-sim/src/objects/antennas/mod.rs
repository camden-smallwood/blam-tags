//! Antennas: the lines of sprites a `widget` hangs from a marker, and the
//! sprite sizing and quads every game's share. Halo 2's and Halo 3's are read
//! here; Reach's (and so Halo 4's), whose far end its [`spring`] moves, in
//! [`antenna_reach`]; Halo CE's own in `ce::antennas`.

use crate::objects::object_markers::markers_named;
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::bitmap::BitmapDefinition;

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::object_block;
use crate::bitmaps::bitmap_images::Image;
use crate::bitmaps::bitmap_images::Sampler;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::length as vector_length;
use blam_tags::math::real_math::rotate_about_axis_first;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::bitmaps::bitmap_images::Gen3Bitmap;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_attachments::attached;
use crate::tag_files::tag_fields::argb;
use blam_tags::math::real_math::UNSET;
use crate::render::render_quads::AntennaQuad;
use blam_tags::bitmap::SamplerKind;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
pub use spring::AntennaSpring;
use spring::posed_marker;

pub mod spring;
pub mod antenna_halo1;
pub mod antenna_reach;

/// The first sprite of an antenna vertex's sequence, as `antenna_new` and
/// `get_vertex_scale_by_distance` size it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntennaSprite {
    /// Left, right, top and bottom, across the bitmap.
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    /// The image of the bitmap it is cut from.
    pub index: usize,
    /// What of the bitmap's width a sprite runs along.
    pub covered: f32,
    /// That image's width, in texels.
    pub width: f32,
}

/// What Halo CE, 2 and 3 take off a sprite's pixels besides its spacing.
pub const ANTENNA_TRIM: f32 = 1.0;

/// `antenna_new`'s scale for a sprite, or none where a bitmap has no such
/// sprite to draw: its `pixels`, `width · (right - left) - 2 · spacing -
/// trim`, must be more than none.
pub fn antenna_sprite(
    bitmap: &TagFile,
    sequence: usize,
    trim: f32,
) -> Option<AntennaSprite> {
    let definition = BitmapDefinition::from_tag(bitmap);
    let sprite = definition.sequences.get(sequence)?.sprites.first()?;
    let index = sprite.bitmap_index.max(0) as usize;
    let width = f32::from(definition.images.get(index)?.width);
    let spacing = f32::from(definition.sprite_spacing);
    let rect = sprite.rect();
    let pixels = (rect[1] - rect[0]) * width - spacing * 2.0 - trim;
    (pixels > 0.0).then_some(AntennaSprite {
        rect,
        registration: sprite.registration_point,
        index,
        covered: pixels / width,
        width,
    })
}

#[derive(Debug, Clone)]
pub struct AntennaVertex {
    /// `sub_A63CD0`: where the next vertex lies, with +Z the way this one points.
    pub offset: [f32; 3],
    pub color: [f32; 4],
    /// Left, right, top and bottom of the sprite, across the bitmap.
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    /// World units per width of the bitmap: `antenna_new` runs the sprite the
    /// length of the link.
    pub scale: f32,
    /// What of the bitmap's width a sprite runs along.
    pub covered: f32,
    /// Where along the curve this link ends, for an antenna that has one.
    pub hermite_t: f32,
    /// Reach's: how wide the sprite is, in world units, as `build_sprite`
    /// scales its `texel to world width scale` by the bitmap's width; none
    /// where the sprite has no pixels to draw.
    pub width: Option<f32>,
}

/// Halo 3's antenna: one curve through two points, with each link a stretch of
/// it, as `antenna_get_hermite_vectors` sets it up.
#[derive(Debug, Clone, Copy)]
pub struct AntennaCurve {
    pub total_length: f32,
    pub point_of_bend: f32,
    pub starting_bend: f32,
    pub ending_bend: f32,
}

impl AntennaCurve {
    /// Where `antenna_update`'s spring rests the far end: straight out of the
    /// marker, with no gravity or motion on it.
    pub fn rest(&self, origin: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|axis| origin[axis] + direction[axis] * self.total_length)
    }

    /// `c_hermite::evaluate` from `origin` to the far end at `end`, as
    /// `antenna_get_hermite_vectors` sets it up.
    pub fn points(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        end: [f32; 3],
        at: impl Iterator<Item = f32>,
    ) -> Vec<[f32; 3]> {
        let along = |distance: f32| -> [f32; 3] {
            std::array::from_fn(|axis| origin[axis] + direction[axis] * distance)
        };
        let bend = along(self.total_length * self.point_of_bend);
        let start_tangent = direction.map(|axis| axis * self.starting_bend);
        let end_tangent: [f32; 3] =
            std::array::from_fn(|axis| (end[axis] - bend[axis]) * self.ending_bend);
        let mut points = vec![origin];
        points.extend(at.map(|t| -> [f32; 3] {
            let (square, cube) = (t * t, t * t * t);
            let h1 = 2.0 * cube - 3.0 * square + 1.0;
            let h2 = -2.0 * cube + 3.0 * square;
            let h3 = cube - 2.0 * square + t;
            let h4 = cube - square;
            std::array::from_fn(|axis| {
                h1 * origin[axis]
                    + h2 * end[axis]
                    + h3 * start_tangent[axis]
                    + h4 * end_tangent[axis]
            })
        }));
        points
    }
}

/// A `widget` that hangs a line of sprites from a marker.
#[derive(Debug, Clone)]
pub struct Antenna {
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub vertices: Vec<AntennaVertex>,
    pub curve: Option<AntennaCurve>,
    /// The spring that moves the far end, as Reach's has; the others rest it.
    pub spring: Option<AntennaSpring>,
    /// The region and permutation its marker belongs to, if only one.
    pub only_under: Option<(String, String)>,
    /// Halo 3 and Reach read their bitmap as the card would.
    pub gen3_bitmap: Option<Gen3Bitmap>,
    pub image: Arc<Image>,
}

/// A vertex's rest offset from its `angles` and `length`, as a vector of the
/// link's own frame (+Z toward the next vertex at a pitch of 0). Halo CE's
/// tool fills the vertex's runtime offset this way in the vertex block's
/// postprocess (MCC `haloce_mcc_tool` 0x525120: `cos(yaw) · length ·
/// sin(pitch)`, `sin(yaw) · length · sin(pitch)`, `cos(pitch) · length`, in
/// that order), and Halo 2's and Halo 3's links take the same.
pub fn vertex_rest_offset(
    angles: blam_tags::math::RealEulerAngles2d,
    length: f32,
) -> [f32; 3] {
    [
        angles.yaw.cos() * length * angles.pitch.sin(),
        angles.yaw.sin() * length * angles.pitch.sin(),
        angles.pitch.cos() * length,
    ]
}

/// `offset`, with its +Z swung onto `direction`, as `antenna_update_points`
/// lays out a link.
pub fn aimed(offset: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
    let length = vector_length(direction);
    if length < UNSET {
        return offset;
    }
    let [x, y, z] = direction.map(|axis| axis / length);
    let axis = [-y, x, 0.0];
    let width = vector_length(axis);
    let axis = if width < UNSET {
        [0.0, 1.0, 0.0]
    } else {
        axis.map(|a| a / width)
    };
    rotate_about_axis_first(offset, axis, width, z)
}

impl Antenna {
    /// Whether it has a spring of its own, as Reach's do.
    pub fn has_spring(&self) -> bool {
        self.spring.is_some()
    }

    /// How its gen3 bitmap samples, from `build_sprite`. Reach's
    /// `draw_textured_transparent_quad` sets address mode 1 and filter mode
    /// 2, taken to be clamped and trilinear. \[inferred\]
    pub fn sampler(&self) -> Sampler {
        let filter = if self.has_spring() {
            BitmapFilterMode::Trilinear
        } else {
            BitmapFilterMode::Bilinear
        };
        Sampler {
            address: [BitmapAddressMode::Clamp; 2],
            filter,
            mips: [None; 2],
        }
    }

    pub fn spring(&self) -> Option<&AntennaSpring> {
        self.spring.as_ref()
    }

    /// Where its marker is posed, and the unit way it faces.
    pub fn marker(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        posed_marker(self.node, self.position, self.forward, bones)
    }

    /// `antenna_render`. Halo 2's and 3's rest: the spring has every link at
    /// the place it pulls toward, with no wind or motion to sway it. Reach's
    /// far end is at `tip`, where its spring has it, or at rest before it has
    /// run.
    pub fn quads(
        &self,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        tip: Option<[f32; 3]>,
    ) -> Vec<AntennaQuad> {
        if let (Some(_), Some(curve)) = (&self.spring, &self.curve) {
            return self.spring_quads(curve, bones, view, tip);
        }
        let (mut origin, mut direction) = posed_on(self.node, self.position, self.forward, bones);
        let mut points = vec![origin];
        if let Some(curve) = &self.curve {
            // The curve's length is the tag's, so it runs along the marker's
            // unit direction: a node posed with scale moves the antenna but
            // does not grow it, as Halo 2's links and Reach's spring do not.
            let (origin, direction) = self.marker(bones);
            let end = curve.rest(origin, direction);
            points = curve.points(
                origin,
                direction,
                end,
                self.vertices.iter().map(|vertex| vertex.hermite_t),
            );
        } else {
            for vertex in &self.vertices {
                let link = aimed(vertex.offset, direction);
                origin = std::array::from_fn(|axis| origin[axis] + link[axis]);
                direction = link;
                points.push(origin);
            }
        }
        let quad = |(index, vertex): (usize, &AntennaVertex)| {
            let (start, end) = (points[index], points[index + 1]);
            let link: [f32; 3] = std::array::from_fn(|axis| end[axis] - start[axis]);
            let length = vector_length(link).max(UNSET);
            let link = link.map(|axis| axis / length);
            // `get_vertex_scale_by_distance`: a short link is a thin one too.
            let scale = if self.curve.is_some() {
                length / vertex.covered
            } else {
                vertex.scale
            };
            let across = cross(view.forward, link);
            let width = vector_length(across).max(UNSET);
            // Its side runs the other way from the spring's, so negated:
            // adding a negated product is subtracting it, bit for bit.
            let across = across.map(|axis| -(axis / width));
            AntennaQuad {
                corners: sprite_corners(start, link, across, vertex, [scale; 2], STRIP_ORDER),
                color: vertex.color,
            }
        };
        self.vertices.iter().enumerate().map(quad).collect()
    }

    /// Reach's `antenna_render_proper` (the 360's 0x82C93C68): each vertex's
    /// sprite along the link to its point on the curve, from the last.
    /// `get_vertex_scale_by_distance` stretches it the link's length over
    /// its pixels; `build_sprite` (0x84BFF6B8) scales both ways by the
    /// bitmap's width, and turns its width across the ray from the eye.
    pub fn spring_quads(
        &self,
        curve: &AntennaCurve,
        bones: Option<&[[f32; 4]]>,
        view: &ViewFrame,
        tip: Option<[f32; 3]>,
    ) -> Vec<AntennaQuad> {
        let (origin, forward) = self.marker(bones);
        let end = tip.unwrap_or_else(|| curve.rest(origin, forward));
        let points = curve.points(
            origin,
            forward,
            end,
            self.vertices.iter().map(|vertex| vertex.hermite_t),
        );
        let mut quads = Vec::with_capacity(self.vertices.len());
        for (index, vertex) in self.vertices.iter().enumerate() {
            let (start, next) = (points[index], points[index + 1]);
            let link: [f32; 3] = std::array::from_fn(|axis| next[axis] - start[axis]);
            let length = vector_length(link);
            let (along_scale, width) = (length / vertex.covered, vertex.width.unwrap_or(0.0));
            if !(along_scale > 0.0 && width > 0.0) {
                continue;
            }
            let link = link.map(|axis| axis / length);
            // `build_sprite_compute_basis`, case 1, in view space: across the
            // ray from the eye, which is the world's turned. Which side it
            // lies on rests on the view matrix keeping its handedness.
            // [inferred]
            let from_eye: [f32; 3] = std::array::from_fn(|axis| start[axis] - view.eye[axis]);
            let across = cross(from_eye, link);
            let breadth = vector_length(across).max(UNSET);
            let across = across.map(|axis| axis / breadth);
            // `real_argb_color_to_pixel32`: the tag's color, held to what a
            // byte can carry.
            let color = vertex.color.map(|channel| channel.clamp(0.0, 1.0));
            quads.push(AntennaQuad {
                corners: sprite_corners(
                    start,
                    link,
                    across,
                    vertex,
                    [along_scale, width],
                    BUILD_SPRITE_ORDER,
                ),
                color,
            });
        }
        quads
    }
}

/// Which of a sprite's `rect` edges (left, right, top, bottom) each corner
/// takes, u then v: left bottom, right bottom, left top, right top.
pub const STRIP_ORDER: [[usize; 2]; 4] = [[0, 3], [1, 3], [0, 2], [1, 2]];

/// `build_sprite`'s strip: right top, right bottom, left top, left bottom.
pub const BUILD_SPRITE_ORDER: [[usize; 2]; 4] = [[1, 2], [1, 3], [0, 2], [0, 3]];

/// A link's sprite: its corners from `start`, along `link` and to `across`,
/// each texel of `vertex`'s rect off its registration point scaled by
/// `scales` (along, across), in `order`, as place then texel.
pub fn sprite_corners(
    start: [f32; 3],
    link: [f32; 3],
    across: [f32; 3],
    vertex: &AntennaVertex,
    [along_scale, side_scale]: [f32; 2],
    order: [[usize; 2]; 4],
) -> [[f32; 5]; 4] {
    let [left, _, top, _] = vertex.rect;
    let [x, y] = vertex.registration;
    order.map(|[u, v]| {
        let (u, v) = (vertex.rect[u], vertex.rect[v]);
        let along = (u - (left + x)) * along_scale;
        let side = (top + y - v) * side_scale;
        let place: [f32; 3] =
            std::array::from_fn(|axis| start[axis] + link[axis] * along + across[axis] * side);
        [place[0], place[1], place[2], u, v]
    })
}

/// The antenna at `path`, on the first marker of its name, placed by
/// `frame` (an attached object's lands on its parent).
pub fn read_antenna<F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize)>(
    reader: &TagLoader,
    path: &str,
    markers: &[RenderModelPreviewMarker],
    frame: &F,
) -> Option<Antenna> {
    /// The pixels `antenna_render` takes an antenna to cover, whatever it does.
    const PIXELS: f32 = 100.0;
    let tag = reader.load(path, "antenna", *b"ant!").ok()?;
    let root = tag.root();
    let name = root
        .read_string_id("attachment marker name")
        .or_else(|| root.read_string("attachment marker name"))?;
    let marker = markers_named(markers, &name)
        .next()?;
    let bitmap_path = root
        .read_tag_ref_path("bitmaps")
        .filter(|path| !path.is_empty())?;
    let bitmap = reader.load(&bitmap_path, "bitmap", *b"bitm").ok()?;
    let falloff = root.read_real("falloff pixels").unwrap_or(0.0);
    let cutoff = root.read_real("cutoff pixels").unwrap_or(0.0);
    // Halo 3 bakes these out of the tags it ships.
    let alpha = if falloff == cutoff {
        1.0
    } else {
        ((PIXELS - cutoff) / (falloff - cutoff)).clamp(0.0, 1.0)
    };
    let curve = root.field("point of bend").is_some().then(|| AntennaCurve {
        total_length: root.read_real("runtime total length").unwrap_or(0.0),
        point_of_bend: root.read_real("point of bend").unwrap_or(0.0),
        starting_bend: root.read_real("starting bend").unwrap_or(0.0),
        ending_bend: root.read_real("ending bend").unwrap_or(0.0),
    });
    let mut vertices = Vec::new();
    let mut image_index = None;
    for vertex in elements(root, "vertices") {
        let sequence = vertex.read_int_any("sequence index").unwrap_or(0).max(0) as usize;
        // A sprite with no pixels draws nothing, but its link still runs on
        // so the vertices after it hang where they should: its rect is empty,
        // which folds its quad onto the link's start.
        let sprite = antenna_sprite(&bitmap, sequence, ANTENNA_TRIM);
        if let Some(sprite) = &sprite {
            image_index.get_or_insert(sprite.index);
        }
        let (rect, registration, covered) = sprite.map_or(([0.0; 4], [0.0; 2], 1.0), |sprite| {
            (sprite.rect, sprite.registration, sprite.covered)
        });
        let length = vertex.read_real("length").unwrap_or(0.0);
        let angles = vertex.read_euler2d("angles");
        let [red, green, blue, own_alpha] = argb(vertex, "color");
        // `antenna_render_proper` hands `build_sprite` the color as it stands.
        let alpha = if curve.is_some() { own_alpha } else { alpha };
        vertices.push(AntennaVertex {
            offset: vertex_rest_offset(angles, length),
            color: [red, green, blue, alpha],
            rect,
            registration,
            scale: if sprite.is_some() { length / covered } else { 0.0 },
            covered,
            hermite_t: vertex.read_real("hermite t").unwrap_or(0.0),
            width: None,
        });
    }
    // Each sprite's rect is across its own image, so the image decoded is
    // the one the sprites are cut from, as Reach's reader takes it.
    let image_index = image_index.unwrap_or(0);
    let image = reader.decode_image(&bitmap_path, SamplerKind::Texture2D, image_index)?;
    let gen3_bitmap = curve.and_then(|_| {
        reader.read_gen3_bitmap(&bitmap_path,
            i16::try_from(image_index).ok()?,
            SamplerKind::Texture2D,
        )
    });
    let (place, node) = frame(marker);
    Some(Antenna {
        node,
        position: place.position,
        forward: place.axes[0],
        vertices,
        curve,
        spring: None,
        only_under: marker.only_under.clone(),
        gen3_bitmap,
        image: Arc::new(image),
    })
}

/// The antennas among `object`'s widgets, at its `markers` as `frame` places
/// them, named after the attached object they hang on (`name`), if any.
pub fn read_antennas<
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
>(
    reader: &TagLoader,
    object: &TagFile,
    markers: &[RenderModelPreviewMarker],
    frame: &F,
    name: Option<&str>,
) -> Vec<Antenna> {
    let Some(block) = object_block(object, "widgets") else {
        return Vec::new();
    };
    let antenna_group = u32::from_be_bytes(*b"ant!");
    let found = elements(block, "widgets")
        .iter()
        .filter_map(|widget| widget.read_tag_ref_with_group("type"))
        .filter(|(group, _)| *group == antenna_group)
        .filter_map(|(_, path)| read_antenna(reader, &path, markers, frame))
        .collect::<Vec<_>>();
    crate::objects::object_attachments::named(found, name).collect()
}

attached!(keeps function: Antenna);


#[cfg(test)]
mod antenna_halo1_tests;
