//! Reading beams and contrails: their properties, shapes, looks and definitions, and the strips on an object.

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::effects::strips::{
    EffectTimes, MarkerFrame, SpriteShader, elements, for_each_attached_part, has_flag,
    part_frame, read_part_placement,
};
use crate::effects::particles::{EditableProperty, PropertyInput};
use crate::math::random_math::indexed_seeds;
use crate::effects::effects::part_is_made;
use crate::render::render_view::{PartFollow, PlacementTurn};
use blam_tags::TagStruct;
use std::sync::Arc;

/// `beams.inl`'s limit, and what a contrail's rows hold.
pub const MOST_PROFILES: usize = 128;

pub const FEWEST_PROFILES: f32 = 2.0;

/// `k_real_epsilon`.
pub const EPSILON: f32 = 0.0001;

/// Reach's beam uv scroll clock, `g_render_time+0x10`: the frames' time,
/// wrapped at a minute (`c_beam_gpu::set_shader_state<render>`, the 360's
/// 0x826B2F98, MCC sub_14088B5B0).
pub const BEAM_SCROLL_PERIOD: f32 = 60.0;

/// Reach's contrail's, `get_game_time_seconds_repeat_arbitrary(0x830000)`:
/// a count of 1/65536 seconds wrapped at 0x830000, 131 seconds
/// (`c_contrail_gpu::set_shader_state<render>`, MCC sub_14085A3D0).
pub const CONTRAIL_SCROLL_PERIOD: f32 = 0x83_0000 as f32 / 65_536.0;

/// What Reach's `c_contrail::pulse` (the 360's 0x82ECB188) holds a
/// contrail's emission rate to before it accumulates.
pub const MOST_PULSED_EMISSION_RATE: f32 = 100_000.0;

/// `get_sort_bias` (beam 0x82EA2548, contrail 0x82ECB7D8): world units a step
/// of `sort bias`.
const SORT_BIAS_STEP: f32 = 0.05;

pub const OWN_SEEDS: usize = 2;

pub const PROFILE_SEEDS: usize = 4;

/// The two systems' state inputs, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripInput {
    Position,
    UncappedPosition,
    ProfileAge,
    ProfileRandom,
    ProfileSeed(usize),
    GameTime,
    Age,
    Random,
    Seed(usize),
    Length,
    Speed,
    Lod,
    EffectA,
    EffectB,
    Invalid,
}

impl StripInput {
    fn named(name: &str) -> Self {
        match name {
            "profile position" => Self::Position,
            "profile uncapped position" => Self::UncappedPosition,
            "profile age" => Self::ProfileAge,
            "profile random" => Self::ProfileRandom,
            "profile correlation 1" => Self::ProfileSeed(0),
            "profile correlation 2" => Self::ProfileSeed(1),
            "profile correlation 3" => Self::ProfileSeed(2),
            "profile correlation 4" => Self::ProfileSeed(3),
            "game time" => Self::GameTime,
            "beam age" | "contrail age" => Self::Age,
            "beam random" | "contrail random" => Self::Random,
            "beam correlation 1" | "contrail correlation 1" => Self::Seed(0),
            "beam correlation 2" | "contrail correlation 2" => Self::Seed(1),
            "beam length" => Self::Length,
            "contrail speed" => Self::Speed,
            "beam lod" | "contrail lod" => Self::Lod,
            "effect a scale" => Self::EffectA,
            "effect b scale" => Self::EffectB,
            _ => Self::Invalid,
        }
    }

    fn of(self, state: &StripState) -> f32 {
        match self {
            Self::Position => state.position,
            Self::UncappedPosition => state.uncapped_position,
            Self::ProfileAge => state.profile_age,
            Self::ProfileSeed(at) => state.profile_seeds[at],
            Self::GameTime => state.game_time,
            Self::Age => state.age,
            Self::Seed(at) => state.seeds[at],
            Self::Length => state.length,
            Self::Speed => state.speed,
            Self::EffectA => state.effect_a,
            Self::EffectB => state.effect_b,
            Self::ProfileRandom | Self::Random | Self::Lod | Self::Invalid => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StripState {
    pub position: f32,
    pub uncapped_position: f32,
    pub profile_age: f32,
    pub profile_seeds: [f32; PROFILE_SEEDS],
    pub game_time: f32,
    pub age: f32,
    pub seeds: [f32; OWN_SEEDS],
    pub length: f32,
    pub speed: f32,
    pub effect_a: f32,
    pub effect_b: f32,
}

impl PropertyInput for StripInput {
    type State = StripState;
    const UNSET: Self = Self::Invalid;

    fn named(name: &str) -> Self {
        Self::named(name)
    }

    fn of(self, state: &StripState) -> f32 {
        self.of(state)
    }
}

/// A beam's or contrail's property ([`EditableProperty`]).
pub type StripProperty = EditableProperty<StripInput>;

impl StripProperty {
    fn read(holder: TagStruct<'_>, name: &str) -> Option<Self> {
        Self::unallocated(holder.descend(name)?)
    }

    /// `allocate_random_seed`: a virtual random takes the next free correlation.
    fn allocate(&mut self, own: &mut usize, profile: &mut usize) {
        for input in [&mut self.input, &mut self.range, &mut self.modifier] {
            match *input {
                StripInput::Random => {
                    *input = StripInput::Seed(*own % OWN_SEEDS);
                    *own += 1;
                }
                StripInput::ProfileRandom => {
                    *input = StripInput::ProfileSeed(*profile % PROFILE_SEEDS);
                    *profile += 1;
                }
                _ => {}
            }
        }
    }

    /// `map_to_vector3d_range`: a direction goes around, not across.
    pub fn vector(&self, state: &StripState) -> [f32; 3] {
        self.around(state)
    }
}

/// `profile shape`, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripShape {
    Ribbon,
    Cross,
    Ngon(usize),
}

impl StripShape {
    pub fn strips(self) -> usize {
        match self {
            Self::Ribbon => 1,
            Self::Cross => 2,
            Self::Ngon(sides) => sides,
        }
    }

    /// `strip_and_offset_to_cross_sectional_offset`.
    pub fn across(self, strip: usize, offset: usize) -> [f32; 2] {
        match self {
            Self::Ribbon | Self::Cross => {
                let side = offset as f32 - 0.5;
                if strip == 0 { [side, 0.0] } else { [0.0, side] }
            }
            Self::Ngon(sides) => {
                let (sin, cos) =
                    (std::f32::consts::TAU * (strip + offset) as f32 / sides as f32).sin_cos();
                [0.5 * cos, -0.5 * sin]
            }
        }
    }

    /// `profile_offset_to_texcoord`'s `v_shift`.
    pub fn v_shift(self, strip: usize, offset: usize) -> f32 {
        match self {
            Self::Ribbon | Self::Cross => offset as f32 - 0.5,
            Self::Ngon(sides) => (strip + offset) as f32 / sides as f32 - 0.5,
        }
    }
}

/// What a beam and a contrail share of their looks.
#[derive(Debug)]
pub struct StripLook {
    pub shape: StripShape,
    pub double_sided: bool,
    pub tiling: [f32; 2],
    pub scroll: [f32; 2],
    /// `1 / range` and the cutoff, world units.
    pub origin_fade: Option<[f32; 2]>,
    /// The same in radians.
    pub edge_fade: Option<[f32; 2]>,
    /// Reach's beams' `m_angle_range` and `m_angle_cutoff`: the range and the
    /// begin angle in radians, the range not inverted.
    pub angle_fade: Option<[f32; 2]>,
    /// `get_sort_bias`, in world units nearer the camera; Reach's.
    pub sort_bias: f32,
    /// Reach's: its own exposure, scroll clocks, emission limit and fades.
    pub own_terms: bool,
    pub shader: Arc<SpriteShader>,
}

/// HLSL's `saturate`, which takes a NaN to 0 where Rust's `clamp` passes it
/// through [inferred: the DirectX 10+ rule].
pub fn saturate(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

impl StripLook {
    /// A fade's `saturate`. Reach's step fades (a range of 0) meet a NaN at
    /// the cutoff, which comes out 0.
    pub fn fade(&self, value: f32) -> f32 {
        if self.own_terms {
            saturate(value)
        } else {
            value.clamp(0.0, 1.0)
        }
    }

    /// The uv scroll's clock: Reach's wraps at `period`, Halo 3's runs on.
    pub fn scroll_time(&self, period: f32, time: f32) -> f32 {
        if self.own_terms {
            time.rem_euclid(period)
        } else {
            time
        }
    }
}

/// An origin or edge fade's `1 / range` and cutoff, `scale` to the shader's
/// units, if its postprocess turns it on: with a cutoff, or with a range too
/// where `by_range` (Reach's beams, tool sub_140DD25D0, the 360's
/// 0x833B3460). Reach's contrails' (tool 0x140DCFCE0) go by the cutoff, as
/// Halo 3's.
pub fn strip_fade(range: f32, cutoff: f32, scale: f32, by_range: bool) -> Option<[f32; 2]> {
    (cutoff != 0.0 || (by_range && range != 0.0)).then(|| [(range * scale).recip(), cutoff * scale])
}

/// `beam` is a `beam_system`'s, else a `contrail_system`'s.
pub fn read_strip_look(
    reader: &dyn TagLoader,
    element: TagStruct<'_>,
    beam: bool,
) -> Option<StripLook> {
    let own_terms = reader.rules().strip_terms;
    let mut shader = reader.read_sprite_shader(element.descend("actual shader?")?)?;
    if own_terms && beam {
        // `effects__beam.hlsl`'s `sample_diffuse` (l.373–458): the strip's one
        // texcoord, a `particle_alpha` of 1, and no palette shift.
        shader.palette_shift = None;
        shader.plasma_second_sprite = false;
        shader.unit_particle_alpha = true;
    }
    let shape = match element.read_enum_option("profile shape").as_deref() {
        Some("cross") => StripShape::Cross,
        Some("n-gon") => {
            let sides = element
                .read_int_any("number of n-gon sides")
                .unwrap_or(0)
                .max(0) as usize;
            StripShape::Ngon(sides.max(3))
        }
        _ => StripShape::Ribbon,
    };
    let tiling = element.read_vec2("uv tiling");
    let scroll = element.read_vec2("uv scrolling");
    let real = |name: &str| element.read_real(name).unwrap_or(0.0);
    let by_range = own_terms && beam;
    let fade = |range: f32, cutoff: f32, scale: f32| strip_fade(range, cutoff, scale, by_range);
    let degrees = std::f32::consts::PI / 180.0;
    let [angle_range, angle_begin] = [real("angle fade range"), real("angle fade begin")];
    Some(StripLook {
        shape,
        double_sided: has_flag(element, "appearance flags", "double-sided"),
        // The postprocess's: no tiling is one tile.
        tiling: [tiling.i, tiling.j].map(|rate| if rate == 0.0 { 1.0 } else { rate }),
        scroll: [scroll.i, scroll.j],
        origin_fade: fade(real("origin fade range"), real("origin fade cutoff"), 1.0),
        edge_fade: fade(real("edge fade range"), real("edge fade cutoff"), degrees),
        angle_fade: (by_range && (angle_range != 0.0 || angle_begin != 0.0))
            .then_some([angle_range * degrees, angle_begin * degrees]),
        sort_bias: if own_terms {
            element.read_int_any("sort bias").unwrap_or(0) as f32 * SORT_BIAS_STEP
        } else {
            0.0
        },
        own_terms,
        shader: Arc::new(shader),
    })
}

#[derive(Debug)]
pub struct BeamDefinition {
    pub length: StripProperty,
    pub offset: StripProperty,
    pub density: StripProperty,
    pub rotation: StripProperty,
    pub thickness: StripProperty,
    pub color: StripProperty,
    pub alpha: StripProperty,
    pub black_point: StripProperty,
    pub palette: StripProperty,
    pub intensity: StripProperty,
}

fn read_beam(element: TagStruct<'_>) -> Option<BeamDefinition> {
    let read = |name: &str| StripProperty::read(element, name);
    let mut beam = BeamDefinition {
        length: read("length")?,
        offset: read("offset")?,
        density: read("profile_density")?,
        rotation: read("profile_rotation")?,
        thickness: read("profile_thickness")?,
        color: read("profile_color")?,
        alpha: read("profile_alpha")?,
        black_point: read("profile_black_point")?,
        palette: read("profile_palette")?,
        intensity: read("profile_intensity")?,
    };
    let (mut own, mut profile) = (0, 0);
    let properties = [
        &mut beam.length,
        &mut beam.offset,
        &mut beam.density,
        &mut beam.rotation,
        &mut beam.thickness,
        &mut beam.color,
        &mut beam.alpha,
        &mut beam.black_point,
        &mut beam.palette,
        &mut beam.intensity,
    ];
    properties
        .into_iter()
        .for_each(|property| property.allocate(&mut own, &mut profile));
    Some(beam)
}

#[derive(Debug)]
pub struct ContrailDefinition {
    pub emission_rate: StripProperty,
    pub lifespan: StripProperty,
    pub acceleration: StripProperty,
    pub size: StripProperty,
    pub offset: StripProperty,
    pub rotation: StripProperty,
    pub color: StripProperty,
    pub alpha: StripProperty,
    pub secondary_alpha: StripProperty,
    pub black_point: StripProperty,
    pub palette: StripProperty,
    pub intensity: StripProperty,
    pub tint_from_lightmap: bool,
    pub opacity_from_a: bool,
    pub random_u: bool,
    pub random_v: bool,
}

fn read_contrail(element: TagStruct<'_>) -> Option<ContrailDefinition> {
    let read = |name: &str| StripProperty::read(element, name);
    let flagged = |wanted: &str| has_flag(element, "appearance flags", wanted);
    let mut contrail = ContrailDefinition {
        emission_rate: read("emission rate")?,
        lifespan: read("profile lifespan")?,
        acceleration: read("profile self acceleration")?,
        size: read("profile size")?,
        offset: read("profile offset")?,
        rotation: read("profile rotation")?,
        color: read("profile color")?,
        alpha: read("profile alpha")?,
        secondary_alpha: read("profile secondary alpha").or_else(|| StripProperty::fixed(1.0))?,
        black_point: read("profile black point")?,
        palette: read("profile palette")?,
        intensity: read("profile intensity")?,
        tint_from_lightmap: flagged("tint from lightmap"),
        opacity_from_a: flagged("profile opacity from scale a"),
        random_u: flagged("random u offset"),
        random_v: flagged("random v offset"),
    };
    let (mut own, mut profile) = (0, 0);
    let properties = [
        &mut contrail.emission_rate,
        &mut contrail.lifespan,
        &mut contrail.acceleration,
        &mut contrail.size,
        &mut contrail.offset,
        &mut contrail.rotation,
        &mut contrail.color,
        &mut contrail.alpha,
        &mut contrail.secondary_alpha,
        &mut contrail.black_point,
        &mut contrail.palette,
        &mut contrail.intensity,
    ];
    properties
        .into_iter()
        .for_each(|property| property.allocate(&mut own, &mut profile));
    Some(contrail)
}

#[derive(Debug)]
// Both kinds are thousands of bytes (3,272 and 2,720); boxing one would save little,
// and one is built per strip definition at load, not per frame.
#[allow(clippy::large_enum_variant)]
pub enum StripKind {
    Beam(BeamDefinition),
    Contrail(ContrailDefinition),
}

/// A beam or a contrail at a marker of the object it is attached to.
#[derive(Debug, Clone)]
pub struct Gen3StripAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// How it follows its node: `use parent position but world orientation`
    /// keeps its forward still ([`PartFollow`]).
    pub follow: PartFollow,
    /// Started by a particle: it follows them, not a marker.
    pub carried: bool,
    /// `secondary location (beams)`: where a beam runs to, instead of its
    /// length: its node, place, and how it follows ([`PartFollow`]), as the
    /// start's.
    pub end: Option<(usize, [f32; 3], PartFollow)>,
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    pub secondary_by: String,
    pub seeds: [f32; OWN_SEEDS],
    pub times: Arc<EffectTimes>,
    pub event: usize,
    pub look: Arc<StripLook>,
    pub kind: Arc<StripKind>,
}

impl Gen3StripAt {
    /// Itself on an object placed with `turn`, if it kept the world's axes
    /// when its effect was made ([`PartFollow::placed_by`]); none if it
    /// turns with its object. A beam's `end` follows its own location's
    /// rule.
    pub fn placed_by(&self, turn: &PlacementTurn) -> Option<Self> {
        let start = self.follow.placed_by(turn);
        let end = self.end.map(|(node, end, follow)| {
            (node, follow.placed_by(turn).map_or(end, |placed| placed.point(end)), follow)
        });
        if start.is_none() && end == self.end {
            return None;
        }
        let (position, forward) = start.map_or((self.position, self.forward), |placed| {
            (placed.point(self.position), placed.direction(self.forward))
        });
        Some(Self { position, forward, end, ..self.clone() })
    }
}

/// The beams and contrails of an object's attached effects, one at each marker
/// of a location.
pub fn read_h3_strips(
    reader: &dyn TagLoader,
    object: &blam_tags::TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3StripAt> {
    let mut strips = Vec::new();
    let beam_group = u32::from_be_bytes(*b"beam");
    let contrail_group = u32::from_be_bytes(*b"cntl");
    for_each_attached_part(reader, object, |part| {
        type Read = fn(TagStruct<'_>) -> Option<StripKind>;
        let beam = part.group == beam_group;
        let (blocks, group_name, code, read): (&str, &str, &[u8; 4], Read) = if beam {
            ("beams", "beam_system", b"beam", |element| {
                read_beam(element).map(StripKind::Beam)
            })
        } else if part.group == contrail_group {
            ("contrails", "contrail_system", b"cntl", |element| {
                read_contrail(element).map(StripKind::Contrail)
            })
        } else {
            return;
        };
        let Ok(tag) = reader.load(&part.path, group_name, *code) else {
            return;
        };
        let (offset, yaw, pitch) = read_part_placement(part.part);
        for element in elements(tag.root(), blocks) {
            let (Some(look), Some(kind)) = (read_strip_look(reader, element, beam), read(element))
            else {
                continue;
            };
            let (look, kind) = (Arc::new(look), Arc::new(kind));
            for marker in &part.effect.locations(markers, &part.marker, &frame) {
                let (place, node) = frame(marker);
                let (place, node, follow) = part.placed(place, node);
                let place = part_frame(&place, offset, yaw, pitch);
                let end = part.secondary_marker.as_ref().and_then(|name| {
                    let ends = part.effect.locations(markers, name, &frame);
                    let (far, node) = frame(beam_end(&ends, marker)?);
                    let (far, node, follow) = part.placed_on(far, node, name);
                    Some((node, far.position, follow))
                });
                strips.push(Gen3StripAt {
                    object: owner,
                    node,
                    position: place.position,
                    forward: place.axes[0],
                    follow,
                    carried: false,
                    end,
                    only_under: marker.only_under.clone(),
                    scale_by: part.effect.scale_by.clone(),
                    secondary_by: part.effect.secondary_by.clone(),
                    seeds: indexed_seeds(strips.len()),
                    times: Arc::clone(&part.times),
                    event: part.event,
                    look: Arc::clone(&look),
                    kind: Arc::clone(&kind),
                });
            }
        }
    });
    strips
}

/// Where a beam that starts at `start` runs to, of the markers its
/// `secondary location (beams)` lands on (`locations`, so `root` and the named
/// vectors answer as they do for a start): the one under the same region and
/// permutation as the start, else one under any, else the first. A first
/// marker by name alone could be under a permutation that is hidden while the
/// start's shows (WP16-a-S4-04).
pub fn beam_end<'a>(
    ends: &'a [RenderModelPreviewMarker],
    start: &RenderModelPreviewMarker,
) -> Option<&'a RenderModelPreviewMarker> {
    let under = |wanted: Option<&(String, String)>| {
        ends.iter().find(move |end| end.only_under.as_ref() == wanted)
    };
    start
        .only_under
        .as_ref()
        .and_then(|start| under(Some(start)))
        .or_else(|| under(None))
        .or_else(|| ends.first())
}

/// The contrails an effect holds, as a particle starts them.
pub fn read_carried_strips(
    reader: &dyn TagLoader,
    path: &str,
) -> Vec<Gen3StripAt> {
    let mut strips = Vec::new();
    let Ok(effect) = reader.load(path, "effect", *b"effe") else {
        return strips;
    };
    let baked = reader.rules().particles.bakes_event_durations;
    let scrubbed = reader.rules().particles.scrubs_disabled;
    let times = Arc::new(EffectTimes::read_scrubbed(effect.root(), baked, scrubbed));
    let contrail_group = u32::from_be_bytes(*b"cntl");
    for (at, event) in crate::effects::effects::effect_events(effect.root(), scrubbed).into_iter().enumerate() {
        for part in elements(event, "parts") {
            let Some((group, path)) = part.read_tag_ref_with_group("type") else {
                continue;
            };
            // Filtered as every other part reader filters: environment,
            // violence, camera and the debugging drop.
            if group != contrail_group || path.is_empty() || !part_is_made(part, group) {
                continue;
            }
            let Ok(tag) = reader.load(&path, "contrail_system", *b"cntl") else {
                continue;
            };
            for element in elements(tag.root(), "contrails") {
                let (Some(look), Some(contrail)) = (
                    read_strip_look(reader, element, false),
                    read_contrail(element),
                ) else {
                    continue;
                };
                strips.push(Gen3StripAt {
                    object: 0,
                    node: 0,
                    position: [0.0; 3],
                    forward: [1.0, 0.0, 0.0],
                    follow: PartFollow::Turned,
                    carried: true,
                    end: None,
                    only_under: None,
                    scale_by: String::new(),
                    secondary_by: String::new(),
                    seeds: indexed_seeds(strips.len()),
                    times: Arc::clone(&times),
                    event: at,
                    look: Arc::new(look),
                    kind: Arc::new(StripKind::Contrail(contrail)),
                });
            }
        }
    }
    strips
}
