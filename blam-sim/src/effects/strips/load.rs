//! The form of a `beam_system` and a `contrail_system`: properties, shapes and
//! looks, with the load step that finishes them.

use std::sync::Arc;

use blam_tags::{TagLoadError, TagStruct};

use crate::effects::particles::property::{EditableProperty, PropertyInput, nudge_opposite_ends};
use crate::effects::particles::seeds::{RandomInput, SeedRule, SeededInput, allocate_seeds};
use crate::effects::particles::shader::SpriteShader;
use crate::effects::sort_bias::SortBias;
use crate::effects::trail_world::TrailDefinition;
use crate::render_methods::render_method_forms::MethodPlace;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};

/// `beams.inl`'s limit, and what a contrail's rows hold.
pub(super) const MOST_PROFILES: usize = 128;

pub(super) const FEWEST_PROFILES: f32 = 2.0;

/// `k_real_epsilon`.
pub(super) const EPSILON: f32 = 0.0001;

/// Reach's beam uv scroll clock, `g_render_time+0x10`: the frames' time,
/// wrapped at a minute (`c_beam_gpu::set_shader_state<render>`, the 360's
/// 0x826B2F98, MCC sub_14088B5B0).
pub(super) const BEAM_SCROLL_PERIOD: f64 = 60.0;

/// Reach's contrail's, `get_game_time_seconds_repeat_arbitrary(0x830000)`:
/// a count of 1/65536 seconds wrapped at 0x830000, 131 seconds
/// (`c_contrail_gpu::set_shader_state<render>`, MCC sub_14085A3D0).
pub(super) const CONTRAIL_SCROLL_PERIOD: f64 = 0x83_0000 as f64 / 65_536.0;

/// What Reach's `c_contrail::pulse` (the 360's 0x82ECB188) holds a
/// contrail's emission rate to before it accumulates.
pub(super) const MOST_PULSED_EMISSION_RATE: f32 = 100_000.0;

/// Random numbers a running beam or contrail holds, states 5 and 6 of a
/// beam, 9 and 10 of a contrail.
pub(super) const OWN_SEEDS: usize = 2;

/// Random numbers a contrail's profile holds, states 2 to 5. A beam's
/// profiles have none.
pub(super) const PROFILE_SEEDS: usize = 4;

/// The two systems' state inputs, by option name. `Lod` is always 0: a
/// contrail's `lod in` and `lod out` are read by nobody (Halo 3 0x1405BD640,
/// ODST 0x1406431F0, Reach 0x140639860).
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

/// What a property's inputs read: a strip's `state list`.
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

/// The seed after the highest one taken (Halo 3 0x1406E00D0, ODST 0x14076F9A0,
/// Reach tool 0x14106F5E0); when they run out, one counter goes round them.
impl SeededInput for StripInput {
    const RANDOMS: &'static [RandomInput<Self>] = {
        use StripInput::{ProfileRandom, ProfileSeed, Random, Seed};
        &[
            RandomInput {
                random: ProfileRandom,
                seeds: &[ProfileSeed(0), ProfileSeed(1), ProfileSeed(2), ProfileSeed(3)],
                reuse: &[ProfileSeed(0), ProfileSeed(1), ProfileSeed(2), ProfileSeed(3)],
            },
            RandomInput { random: Random, seeds: &[Seed(0), Seed(1)], reuse: &[Seed(0), Seed(1)] },
        ]
    };
}

/// A beam's or contrail's property ([`EditableProperty`]).
pub type StripProperty = EditableProperty<StripInput>;

impl StripProperty {
    fn read(holder: TagStruct<'_>, name: &str) -> Option<Self> {
        Self::unallocated(holder.descend(name)?)
    }

    /// Whether its value depends on an input that `is_one` of those asked for.
    fn reads(&self, is_one: impl Fn(StripInput) -> bool) -> bool {
        is_one(self.input) || (self.function.is_ranged() && is_one(self.range)) || (self.adds.is_some() && is_one(self.modifier))
    }

    /// Whether it reads where along a beam it is asked for, so that each
    /// profile has a value of its own.
    pub(super) fn varies_along(&self) -> bool {
        self.reads(|input| matches!(input, StripInput::Position | StripInput::UncappedPosition))
    }

    /// `map_to_vector3d_range`: a direction goes around, not across.
    pub(super) fn vector(&self, state: &StripState) -> [f32; 3] {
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
    pub(super) fn strips(self) -> usize {
        match self {
            Self::Ribbon => 1,
            Self::Cross => 2,
            Self::Ngon(sides) => sides,
        }
    }

    /// `strip_and_offset_to_cross_sectional_offset`.
    pub(super) fn across(self, strip: usize, offset: usize) -> [f32; 2] {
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
    pub(super) fn v_shift(self, strip: usize, offset: usize) -> f32 {
        match self {
            Self::Ribbon | Self::Cross => offset as f32 - 0.5,
            Self::Ngon(sides) => (strip + offset) as f32 / sides as f32 - 0.5,
        }
    }
}

/// What a beam and a contrail share of their looks.
#[derive(Debug, Clone)]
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
    /// `get_sort_bias` (Reach beam 0x82EA2548, contrail 0x82ECB7D8), which
    /// only Reach's have.
    pub sort: SortBias,
    /// Reach's: its own exposure, scroll clocks, emission limit and fades.
    pub own_terms: bool,
    pub shader: Arc<SpriteShader>,
}

/// HLSL's `saturate`, which takes a NaN to 0 where Rust's `clamp` passes it
/// through [inferred: the DirectX 10+ rule].
pub(super) fn saturate(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

impl StripLook {
    /// A fade's `saturate`. Reach's step fades (a range of 0) meet a NaN at
    /// the cutoff, which comes out 0.
    pub(super) fn fade(&self, value: f32) -> f32 {
        if self.own_terms {
            saturate(value)
        } else {
            value.clamp(0.0, 1.0)
        }
    }

    /// How far the texture has scrolled at `time`: Reach's clock wraps at
    /// `period`, Halo 3's runs on.
    pub(super) fn scrolled(&self, period: f64, time: f64) -> [f32; 2] {
        let time = if self.own_terms { time.rem_euclid(period) } else { time };
        self.scroll.map(|speed| (time * f64::from(speed)) as f32)
    }
}

/// Halo 3's, ODST's and Reach's beam: worked out whole from its origin.
#[derive(Debug, Clone)]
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

/// An inline Halo 2 effect beam, drawn with its `shader` tag.
#[derive(Debug)]
pub struct H2BeamDefinition {
    pub shader: crate::render_methods::surface_shader::SurfaceShader,
    pub(super) color: blam_tags::TagFunction,
    pub(super) alpha: blam_tags::TagFunction,
    pub(super) width: blam_tags::TagFunction,
    pub(super) length: blam_tags::TagFunction,
    pub(super) yaw: blam_tags::TagFunction,
    pub(super) pitch: blam_tags::TagFunction,
}

impl H2BeamDefinition {
    /// The inline `beams` block of a Halo 2 effect event (0x6FCC20).
    /// Its location is resolved alongside the effect's other parts.
    pub fn read(tags: &crate::tag_files::Tags, beam: TagStruct<'_>) -> Option<Self> {
        use crate::math::function_definitions::function_of;
        use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
        let shader = surface_shader(tags, Some(beam.reference("shader")?));
        if !matches!(shader, SurfaceShader::Halo2(_)) { return None; }
        Some(Self {
            shader,
            color: function_of(beam, "color")?,
            alpha: function_of(beam, "alpha")?,
            width: function_of(beam, "width")?,
            length: function_of(beam, "length")?,
            yaw: function_of(beam, "yaw")?,
            pitch: function_of(beam, "pitch")?,
        })
    }
}

impl BeamDefinition {
    fn read(element: TagStruct<'_>) -> Option<Self> {
        let read = |name: &str| StripProperty::read(element, name);
        Some(Self {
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
        })
    }
}

/// Halo 3's, ODST's and Reach's contrail: profiles let go as it moves.
#[derive(Debug, Clone)]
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
    /// The texture starts at the contrail's first own seed, its second.
    pub random_u: bool,
    pub random_v: bool,
}

impl ContrailDefinition {
    fn read(element: TagStruct<'_>) -> Option<Self> {
        let read = |name: &str| StripProperty::read(element, name);
        let flag = |option: &str| element.has_flag("appearance flags", option);
        Some(Self {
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
            tint_from_lightmap: flag("tint from lightmap"),
            opacity_from_a: flag("profile opacity from scale a"),
            random_u: flag("random u offset"),
            random_v: flag("random v offset"),
        })
    }
}

#[derive(Debug, Clone)]
// Both kinds are thousands of bytes; boxing one would save little, and one is
// built per definition at load, not per frame.
#[allow(clippy::large_enum_variant)]
pub enum StripKind {
    Beam(BeamDefinition),
    Contrail(ContrailDefinition),
}

/// One beam of a `beam_system` or one contrail of a `contrail_system`.
#[derive(Debug, Clone)]
pub struct StripDefinition {
    pub kind: StripKind,
    pub look: StripLook,
    /// Numbers of its own it reads, at most two.
    pub own_seeds: u8,
    pub most_profiles: u16,
    /// The tag's further elements, each a strip that runs beside this one.
    /// Empty in an element.
    pub others: Vec<Arc<TrailDefinition>>,
}

impl StripDefinition {
    pub(in crate::effects) fn is_beam(&self) -> bool {
        matches!(self.kind, StripKind::Beam(_))
    }

    /// Whether a beam that stands still changes by itself: it reads the time,
    /// or its texture runs. A contrail's profiles age whatever it reads.
    pub(in crate::effects) fn animates(&self) -> bool {
        let StripKind::Beam(beam) = &self.kind else { return true };
        let timed = |property: &StripProperty| property.reads(|input| matches!(input, StripInput::GameTime | StripInput::Age));
        self.look.scroll != [0.0; 2]
            || [&beam.length, &beam.offset, &beam.density, &beam.rotation, &beam.thickness].into_iter().any(timed)
            || [&beam.color, &beam.alpha, &beam.black_point, &beam.palette, &beam.intensity].into_iter().any(timed)
    }

    /// Heap bytes, for the form's budget: the functions and the further
    /// elements. The shader's pictures are counted by whoever holds them.
    pub(in crate::effects) fn heap_bytes(&self) -> usize {
        // A mapping function's data, as most tags have it.
        const FUNCTION: usize = 96;
        let functions = match &self.kind {
            StripKind::Beam(_) => 10,
            StripKind::Contrail(_) => 12,
        };
        let others = self.others.iter().map(|other| size_of::<TrailDefinition>() + other.heap_bytes());
        functions * FUNCTION + size_of::<SpriteShader>() + others.sum::<usize>()
    }
}

/// The tag's elements: a `beam_system`'s (`beam`) or a `contrail_system`'s.
/// One without a property or a shader the game needs is left out.
pub(in crate::effects) fn read_strips(cx: &BuildContext<'_>, beam: bool) -> Result<StripDefinition, TagLoadError> {
    let tag = cx.own()?;
    let block = if beam { "beams" } else { "contrails" };
    let elements = tag.root().elements(block).into_iter().enumerate();
    let mut strips = elements.filter_map(|(at, element)| {
        let place = MethodPlace::Embedded(format!("{block}[{at}]/actual shader?").into());
        read_strip(cx, element, beam, &place)
    });
    let Some(first) = strips.next() else {
        let extension = if beam { "beam_system" } else { "contrail_system" };
        return Err(TagLoadError::NotUsable {
            file: format!("{}.{extension}", cx.key().name),
            why: format!("none of its {block} can be drawn").into(),
        });
    };
    let others = strips.map(|strip| Arc::new(TrailDefinition::Strip(strip))).collect();
    Ok(StripDefinition { others, ..first })
}

fn read_strip(cx: &BuildContext<'_>, element: TagStruct<'_>, beam: bool, place: &MethodPlace) -> Option<StripDefinition> {
    let own_terms = cx.rules().effects.strip_terms;
    let kind = if beam {
        StripKind::Beam(BeamDefinition::read(element)?)
    } else {
        StripKind::Contrail(ContrailDefinition::read(element)?)
    };
    let mut shader = SpriteShader::read(cx, element.descend("actual shader?")?, place)?;
    if own_terms && beam {
        // `effects__beam.hlsl`'s `sample_diffuse` (l.373–458): the strip's one
        // texcoord, a `particle_alpha` of 1, and no palette shift.
        shader.palette_shift = None;
        shader.plasma_second_sprite = false;
        shader.unit_particle_alpha = true;
    }
    let shape = match &*element.option("profile shape") {
        "cross" => StripShape::Cross,
        "n-gon" => StripShape::Ngon(element.int("number of n-gon sides").max(3) as usize),
        _ => StripShape::Ribbon,
    };
    let (tiling, scroll) = (element.read_vec2("uv tiling"), element.read_vec2("uv scrolling"));
    let mut strip = StripDefinition {
        kind,
        look: StripLook {
            shape,
            double_sided: element.has_flag("appearance flags", "double-sided"),
            tiling: [tiling.i, tiling.j],
            scroll: [scroll.i, scroll.j],
            origin_fade: None,
            edge_fade: None,
            angle_fade: None,
            sort: if own_terms { SortBias::steps(element.int("sort bias") as i32) } else { SortBias::default() },
            own_terms,
            shader: Arc::new(shader),
        },
        own_seeds: 0,
        most_profiles: MOST_PROFILES as u16,
        others: Vec::new(),
    };
    trail_postprocess(&mut strip, element);
    Some(strip)
}

/// What the games' load step does to an element: no tiling becomes one tile,
/// the fades that do something are turned on, opposite ends of a contrail's
/// `profile self acceleration` are moved apart (Halo 3 0x1405BDCB0, ODST
/// 0x140643880, Reach 0x140639EE0), and each random input gets its number.
///
/// Contrails: Halo 3 0x1405BD640 and 0x1405BDEC0, ODST 0x1406431F0 and
/// 0x140643A90, Reach 0x140639860 and 0x14063A0F0. Beams: Halo 3 0x1405BEFF0
/// and 0x1405BF5F0, ODST 0x1406450C0 and 0x1406456E0, Reach 0x14063C150 and
/// 0x14063C7C0.
fn trail_postprocess(strip: &mut StripDefinition, element: TagStruct<'_>) {
    let StripDefinition { kind, look, own_seeds, .. } = strip;
    look.tiling = look.tiling.map(|tiles| if tiles == 0.0 { 1.0 } else { tiles });
    // A fade is on by its cutoff; Reach's beams' also by its range (tool
    // 0x140DD25D0 against the contrails' 0x140DCFCE0).
    let by_range = look.own_terms && matches!(kind, StripKind::Beam(_));
    let fade = |range: &str, cutoff: &str, scale: f32| {
        let (range, cutoff) = (element.real(range), element.real(cutoff));
        (cutoff != 0.0 || (by_range && range != 0.0)).then(|| [(range * scale).recip(), cutoff * scale])
    };
    let degrees = std::f32::consts::PI / 180.0;
    look.origin_fade = fade("origin fade range", "origin fade cutoff", 1.0);
    look.edge_fade = fade("edge fade range", "edge fade cutoff", degrees);
    look.angle_fade = Some(["angle fade range", "angle fade begin"].map(|name| element.real(name) * degrees))
        .filter(|angles| by_range && *angles != [0.0; 2]);

    // In the order the step goes through them. What no strip reads after it
    // (`unread`) takes numbers all the same.
    let mut unread;
    let (mut properties, offsets): (Vec<&mut StripProperty>, [bool; OWN_SEEDS]) = match kind {
        StripKind::Beam(beam) => {
            unread = StripProperty::read(element, "profile_offset");
            let mut list = vec![&mut beam.length, &mut beam.offset, &mut beam.density];
            list.extend(unread.as_mut());
            list.extend([&mut beam.rotation, &mut beam.thickness, &mut beam.color, &mut beam.alpha]);
            list.extend([&mut beam.black_point, &mut beam.palette, &mut beam.intensity]);
            (list, [false; OWN_SEEDS])
        }
        StripKind::Contrail(contrail) => {
            let ends = &mut contrail.acceleration.ends;
            ends[1] = nudge_opposite_ends(ends[0], ends[1]);
            unread = StripProperty::read(element, "profile rotation rate");
            let mut list = vec![&mut contrail.emission_rate, &mut contrail.lifespan, &mut contrail.acceleration];
            list.extend([&mut contrail.size, &mut contrail.offset, &mut contrail.rotation]);
            list.extend(unread.as_mut());
            list.extend([&mut contrail.color, &mut contrail.alpha, &mut contrail.secondary_alpha]);
            list.extend([&mut contrail.black_point, &mut contrail.palette, &mut contrail.intensity]);
            (list, [contrail.random_u, contrail.random_v])
        }
    };
    let taken = allocate_seeds(&mut properties, SeedRule::AfterHighest, 0);
    let reads = |at: usize| offsets[at] || taken & StripInput::Seed(at).state_bit() != 0;
    *own_seeds = (0..OWN_SEEDS).rev().find(|at| reads(*at)).map_or(0, |highest| highest as u8 + 1);
}
