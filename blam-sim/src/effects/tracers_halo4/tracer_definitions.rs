//! A tracer definition: its shape, level of detail and path, as read off the tag.

use std::sync::Arc;

use blam_tags::render_method::GlobalSortLayer;
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::particles::property::nudge_opposite_ends;
use crate::effects::particles::seeds::{SeedRule, allocate_seeds};
use crate::effects::particles::shader::SpriteShader;
use crate::effects::sort_bias::SortBias;
use crate::effects::tracer_properties_halo4::ANGLE_FADED;
use crate::effects::tracer_properties_halo4::EDGE_FADED;
use crate::effects::tracer_properties_halo4::ORIGIN_FADED;
use crate::effects::tracer_properties_halo4::PROPERTY_NAMES;
use crate::effects::tracer_properties_halo4::RADIANS;
use crate::effects::tracer_properties_halo4::TracerProperty;
use crate::effects::tracer_properties_halo4::read_appearance_flags;
use crate::render_methods::render_method_forms::MethodPlace;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

#[derive(Debug)]
pub struct TracerDefinition {
    pub tag: TagReference,
    pub tracers: Vec<TracerElement>,
    /// Selects the point-to-point vertex input instead of a historical trail.
    pub point_to_point: bool,
    /// `draw in first person pass`: drawn with the first person, over the
    /// distorted picture (Halo 4 Sapien `0x1409BF380`).
    pub first_person_pass: bool,
}

impl RuntimeTag for TracerDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let lod = TracerLod::read(root);
        let tracers = root.elements("tracers").into_iter().enumerate()
            .filter_map(|(at, element)| read_tracer(cx, at, element, lod)).collect();
        Ok(Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.to_string() },
            tracers,
            point_to_point: root.has_flag("tracer system flags", "point-to-point"),
            first_person_pass: root.has_flag("tracer system flags", "draw in first person pass (dangerous)"),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.tag.path.capacity() + self.tracers.capacity() * (size_of::<TracerElement>() + size_of::<SpriteShader>() + 14 * 96)
    }
}

/// One of a `tracer_system`'s `tracers` as `PostprocessBlockCallback`
/// (X 0x831FC270) leaves it, but for its material.
#[derive(Debug)]
pub struct TracerElement {
    /// `profile shape`.
    pub shape: TracerShape,
    pub ngon_sides: u32,
    /// The tag's appearance flags and the runtime fade bits.
    pub appearance: u32,
    /// `1/origin range, origin cutoff, 1/edge range, edge cutoff`, the edge
    /// pair in radians.
    pub fade: [f32; 4],
    /// `origin fade cutoff` and `range`, when it fades from its origin:
    /// trailing profiles are split at both ends (`Tracer::Extend`).
    pub origin_fade: Option<[f32; 2]>,
    pub lifespan: TracerProperty,
    pub acceleration: TracerProperty,
    pub length: TracerProperty,
    pub offset: TracerProperty,
    pub density: TracerProperty,
    pub size: TracerProperty,
    pub profile_offset: TracerProperty,
    pub rotation: TracerProperty,
    pub color: TracerProperty,
    pub alpha: TracerProperty,
    pub alpha2: TracerProperty,
    pub black_point: TracerProperty,
    pub palette: TracerProperty,
    pub intensity: TracerProperty,
    pub uv_tiling: [f32; 2],
    pub uv_scroll: [f32; 2],
    pub sort: SortBias,
    /// `m_maxProfileCount`: none draws at 0.
    pub most_profiles: i32,
    pub lod: Option<TracerLod>,
    pub shader: Arc<SpriteShader>,
}

/// `tracerProfileShapeEnum`, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TracerShape {
    /// `aligned ribbon`.
    #[default]
    Ribbon,
    Cross,
    NGon,
    Horizontal,
    Vertical,
}

impl TracerShape {
    /// The option named `name`; an unknown one reads as the first, a ribbon.
    pub fn named(name: &str) -> Self {
        match name {
            "cross" => Self::Cross,
            "n-gon" => Self::NGon,
            "horizontal" => Self::Horizontal,
            "vertical" => Self::Vertical,
            _ => Self::Ribbon,
        }
    }

    /// The shape as the tracer shader reads it: the option's place in
    /// `tracerProfileShapeEnum`.
    pub fn shader_index(self) -> f32 {
        match self {
            Self::Ribbon => 0.0,
            Self::Cross => 1.0,
            Self::NGon => 2.0,
            Self::Horizontal => 3.0,
            Self::Vertical => 4.0,
        }
    }
}

fn read_tracer(
    cx: &BuildContext<'_>,
    at: usize,
    element: TagStruct<'_>,
    lod: TracerLod,
) -> Option<TracerElement> {
    if element.has_flag("flags", "disabled for debugging") {
        return None;
    }
    let place = MethodPlace::Embedded(format!("tracers[{at}]/actual material?").into());
    let mut shader = SpriteShader::read(cx, element.descend("actual material?")?, &place)?;
    shader.sort_layer = shader.sort_layer.clamp(GlobalSortLayer::PrePass, GlobalSortLayer::PostPass);
    let mut properties = Vec::with_capacity(PROPERTY_NAMES.len());
    for name in PROPERTY_NAMES {
        properties.push(TracerProperty::unallocated(element.descend(name)?)?);
    }
    // The used states, then each property's seeds in turn.
    allocate_seeds(&mut properties.iter_mut().collect::<Vec<_>>(), SeedRule::AfterHighest, 0);
    let [
        lifespan,
        mut acceleration,
        length,
        offset,
        size,
        density,
        profile_offset,
        rotation,
        _rotation_rate,
        color,
        alpha,
        alpha2,
        black_point,
        palette,
        intensity,
    ]: [TracerProperty; 15] = properties.try_into().ok()?;
    let real = |name: &str| element.read_real(name).unwrap_or(0.0);
    let (origin_range, origin_cutoff) = (real("origin fade range"), real("origin fade cutoff"));
    let (edge_range, edge_cutoff) = (real("edge fade range"), real("edge fade cutoff"));
    let mut appearance = read_appearance_flags(element);
    if origin_range != 0.0 || origin_cutoff != 0.0 {
        appearance |= ORIGIN_FADED;
    }
    if edge_range != 0.0 || edge_cutoff != 0.0 {
        appearance |= EDGE_FADED;
    }
    if real("angle fade range") != 0.0 || real("angle fade begin") != 0.0 {
        appearance |= ANGLE_FADED;
    }
    let vector = |name: &str| {
        let vector = element.read_vec2(name);
        [vector.i, vector.j]
    };
    // `uv tiling` of 0 is 1, each way.
    let uv_tiling = vector("uv tiling").map(|tiling| if tiling == 0.0 { 1.0 } else { tiling });
    let most_profiles = (length.range_most() * density.range_most()) as i32;
    finish_acceleration(&mut acceleration);
    Some(TracerElement {
        shape: TracerShape::named(
            &element
                .read_enum_option("profile shape")
                .unwrap_or_default(),
        ),
        ngon_sides: element
            .read_int_any("number of n-gon sides")
            .unwrap_or(0)
            .max(0) as u32,
        appearance,
        fade: [
            origin_range.recip(),
            origin_cutoff,
            (edge_range * RADIANS).recip(),
            edge_cutoff * RADIANS,
        ],
        origin_fade: (appearance & ORIGIN_FADED != 0).then_some([origin_cutoff, origin_range]),
        lifespan,
        acceleration,
        length,
        offset,
        density,
        size,
        profile_offset,
        rotation,
        color,
        alpha,
        alpha2,
        black_point,
        palette,
        intensity,
        uv_tiling,
        uv_scroll: vector("uv scrolling"),
        sort: SortBias::steps(element.int("sort bias") as i32),
        most_profiles,
        lod: Some(lod),
        shader: Arc::new(shader),
    })
}

pub(super) fn finish_acceleration(acceleration: &mut TracerProperty) {
    // Halo 4 0x1406D7F10 and H2A 0x1406D6600 nudge only self acceleration.
    let [start, end] = acceleration.ends;
    acceleration.ends[1] = nudge_opposite_ends(start, end);
}

impl TracerElement {
    /// Ribbons, horizontals and verticals are one strip, a cross two, an
    /// n-gon one a side.
    pub fn strips(&self) -> u32 {
        match self.shape {
            TracerShape::Cross => 2,
            TracerShape::NGon => self.ngon_sides,
            TracerShape::Ribbon | TracerShape::Horizontal | TracerShape::Vertical => 1,
        }
    }
}

/// A `far lod` distance of no more than this is not set.
#[allow(clippy::excessive_precision, reason = "the float as the engine binary stores it")]
const LEAST_LOD_DISTANCE: f32 = 0.000_099_999_997;

/// A system's `far lod` pair and the values at each end, as the postprocess
/// leaves them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TracerLod {
    pub start: f32,
    pub end: f32,
    pub start_value: f32,
    pub end_value: f32,
}

impl TracerLod {
    /// `PostprocessCallback`: with neither value set, 1 near and 0 far.
    pub fn read(root: TagStruct<'_>) -> Self {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let [start_value, end_value] =
            Self::defaulted(real("far lod start value"), real("far lod end value"));
        Self {
            start: real("far lod start"),
            end: real("far lod end"),
            start_value,
            end_value,
        }
    }

    /// The start and end values, or 1 near and 0 far when neither is set.
    pub fn defaulted(start_value: f32, end_value: f32) -> [f32; 2] {
        if start_value < 1e-4 && end_value < 1e-4 {
            [1.0, 0.0]
        } else {
            [start_value, end_value]
        }
    }

    /// The `system lod` at `distance`, already scaled by the observer
    /// (Halo 4 Sapien 0x1409BD4D0, Halo 2 Anniversary 0x1409BBA70): 0 for a
    /// system with neither distance set.
    pub fn at(&self, distance: f32) -> f32 {
        if self.start <= LEAST_LOD_DISTANCE && self.end <= LEAST_LOD_DISTANCE {
            return 0.0;
        }
        let span = self.end - self.start;
        let t = if span == 0.0 {
            0.0
        } else {
            ((distance - self.start) / span).clamp(0.0, 1.0)
        };
        self.start_value + t * (self.end_value - self.start_value)
    }
}
