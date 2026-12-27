//! The shield over an object: a `shield_impact` tag of Halo 3, ODST, Reach,
//! Halo 4 or Halo 2 Anniversary as the game leaves it after its load step,
//! the constants `c_render_shield::render_object_internal` submits from it at
//! one moment, which damage section's tag an object takes, and which parts of
//! its model draw it. What Halo 4 has of its own is in
//! [`render_shield_halo4`].

use std::sync::{Arc, LazyLock};

use blam_tags::game::GameId;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use blam_tags::{BlobFunction, FunctionType, TagFunction, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::bitmaps::bitmap_images::Sampler;
use crate::effects::tag_image::TagImage;
use crate::math::function_definitions::NamedFunction;
use crate::math::random_math::hashed_real;
use crate::objects::object_functions::{FunctionName, FunctionsAt};
use crate::objects::object_states::ObjectState;
use crate::objects::placed_state::Life;
use crate::render::render_shield_halo4;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `shield_impact` `flags`.
const PROCEDURAL_UV: &str = "use procedural uv generation";
const RENDER_ALWAYS: &str = "render always";
/// Bit 3 of the flags word: `add_effect_object_to_transparency_list` (the
/// 360's 0x82790A40) submits no third person effect shield when it is set
/// (`(*(_WORD *)params & 8) == 0`).
const NOT_THIRD_PERSON: &str = "dont render third person";
/// `render_object_internal`'s gate (0x82790E30): it sets the pass up and
/// draws only when the brightest channel of the edge glow, plasma center
/// and plasma edge colors passes this.
const SHOWN_COLOR: f32 = 1e-4;
/// The scale `render_object_internal` (the 360's 0x82790E30, Reach's Sapien
/// 0x140B9C110) puts on the hit color of a cached impact:
/// `scale_real_rgb_color(.., flt_852145D0)`. Halo 4 takes its tag's `Hit
/// Intensity` instead.
const HIT_COLOR_SCALE: f32 = 4.0;
/// `s_shield_parameters::postprocess`'s floor under a range it divides by.
const SMALLEST: f32 = 1e-4;
/// Halo 3's and ODST's `shield_impact` of a model that names none of its own.
const GLOBAL_SHIELD_IMPACT: &str = "globals\\global_shield_impact_settings";

/// The object functions behind a shield: its damage, 0 to 1, and its
/// overshield, 0 to 5.
const SHIELD_DAMAGE: &str = "current_shield_damage";
const OVERSHIELD: &str = "object_overshield_amount";

/// The vertex stage's two noise maps, which the source names as the pixel
/// stage's but the game binds the oscillation textures to.
pub const OSCILLATION: [&str; 2] = ["ReachShieldOscillation_texture1", "ReachShieldOscillation_texture2"];
pub const PLASMA: [&str; 2] = ["GlobalTexture_shield_impact_noise_texture1", "GlobalTexture_shield_impact_noise_texture2"];

/// The sampler every gen3 shield pass sets on its noise maps: wrapped,
/// `_sampler_filter_bilinear` (linear within a level, the nearest level, no
/// blend between levels: D3D11 `MIN_MAG_LINEAR_MIP_POINT`), no LOD clamp, no
/// bias, over the bitmap's own stored levels.
/// - Halo 3 / ODST: `c_object_renderer::render_shield_impact_mesh_part`
///   (Ares `render/render_objects.cpp`, MCC 0x1806E43C0) sets samplers 0
///   and 1 to wrap and `_sampler_filter_bilinear`; Ares'
///   `d3d11_sampler_state_cache` maps that to `MIN_MAG_LINEAR_MIP_POINT`
///   with `D3D11_DEFAULT`'s LOD range.
/// - Reach: `c_render_shield::render_object_internal` (X360 0x82790E30,
///   MCC `haloreach.dll` 0x180280334) calls `setup_texture(.., wrap, 2)`
///   on samplers 0, 1 and the oscillation maps' 20, 21; the 360's filter
///   2 sets MIN and MAG linear, MIP point; MCC's filter table
///   (0x180A34370) gives 2 `0x14`, `MIN_MAG_LINEAR_MIP_POINT`, and the
///   sampler cache (0x1802A19C4) leaves the LOD range open.
/// - Halo 4: `render_object_internal` (X360 0x83AE5FD8, MCC
///   `halo4_tag_test` 0x1408EE840) the same on 0, 1, 23, 24; MCC's table
///   (0x141B87880) gives 2 `0x14` too.
pub const NOISE_SAMPLER: Sampler = Sampler {
    address: [BitmapAddressMode::Wrap; 2],
    address_w: BitmapAddressMode::Wrap,
    filter: BitmapFilterMode::Bilinear,
    mips: [None; 2],
};

// ---------------------------------------------------------------- functions

/// A `shield_impact` function: `shield_color_function_struct` and
/// `shield_scalar_function_struct`.
#[derive(Debug, Clone)]
pub struct ShieldChannel(pub NamedFunction);

impl std::ops::Deref for ShieldChannel {
    type Target = NamedFunction;

    fn deref(&self) -> &NamedFunction {
        &self.0
    }
}

/// What `render_object_internal` knows by name before it asks the object.
struct ShieldNames {
    recent_damage: FunctionName,
    current_damage: FunctionName,
    intensity: FunctionName,
    render_time: FunctionName,
    event_time: FunctionName,
    vitality: FunctionName,
    object_overshield: FunctionName,
}

static NAMES: LazyLock<ShieldNames> = LazyLock::new(|| ShieldNames {
    recent_damage: FunctionName::of("recent_shield_damage"),
    current_damage: FunctionName::of(SHIELD_DAMAGE),
    intensity: FunctionName::of("shield_intensity"),
    render_time: FunctionName::of("render_time"),
    event_time: FunctionName::of("event_time"),
    vitality: FunctionName::of("shield_vitality"),
    object_overshield: FunctionName::of(OVERSHIELD),
});

/// What `render_object_internal` reads its functions against.
struct ShieldMoment<'a> {
    /// `state[1]`, the recent impact.
    recent: f32,
    /// `state[2]`, the current impact.
    current: f32,
    /// `state[3]`.
    intensity: f32,
    /// `shield_vitality`: the vitality of the object's shield section for its
    /// own shield, what the effect says for an effect's.
    vitality: f32,
    /// `state[6]`: 0 for the object's own shield (`render_object_callback`
    /// passes 0), the event's age for an effect's
    /// (`render_effect_object_callback`).
    event_time: f32,
    time: f32,
    functions: FunctionsAt<'a>,
}

impl ShieldMoment<'_> {
    /// `eval_string_id`: what the draw knows by name, then the object's own
    /// functions. `None`: no name.
    fn by_name(&self, name: FunctionName) -> Option<f32> {
        if name.is_none() {
            return None;
        }
        let known = &*NAMES;
        Some(if name == known.recent_damage {
            self.recent
        } else if name == known.current_damage {
            self.current
        } else if name == known.intensity {
            self.intensity
        } else if name == known.render_time {
            self.time
        } else if name == known.event_time {
            self.event_time
        } else if name == known.vitality {
            self.vitality
        } else {
            self.functions.get(name).or_zero()
        })
    }
}

impl ShieldChannel {
    pub(super) fn read(root: TagStruct<'_>, name: &str) -> Option<Self> {
        NamedFunction::read(root, name).map(Self)
    }

    /// `function` under the names the tag has at `name`.
    pub(super) fn replaced(root: &TagStruct<'_>, name: &str, function: TagFunction) -> Self {
        let named = |field: &str| root.descend(name).map_or(FunctionName::NONE, |holder| FunctionName::of(holder.string_id(field)));
        Self(NamedFunction { input: named("Input Variable"), range: named("Range Variable"), function: Arc::new(function) })
    }

    /// `eval_scalar_function`'s input and range (0x827918E0). `unnamed`: the
    /// input when none is named, the render time for every function but the
    /// hit's, which take the impact's age. An unnamed range is a fresh random
    /// number on every call, here one of `salt` and the time.
    fn sample(&self, moment: &ShieldMoment<'_>, salt: u32, unnamed: f32) -> (f32, f32) {
        let input = moment.by_name(self.input).unwrap_or(unnamed);
        let range = moment.by_name(self.range).unwrap_or_else(|| hashed_real(moment.time, salt));
        (input, range)
    }

    fn scalar(&self, moment: &ShieldMoment<'_>, salt: u32, unnamed: f32) -> f32 {
        let (input, range) = self.sample(moment, salt, unnamed);
        self.function.evaluate(input, range)
    }

    fn color(&self, moment: &ShieldMoment<'_>, salt: u32, unnamed: f32) -> [f32; 3] {
        let (input, range) = self.sample(moment, salt, unnamed);
        let color = self.function.evaluate_color(input, range);
        [color.red, color.green, color.blue]
    }

    fn heap_bytes(&self) -> usize {
        self.function.to_bytes().len()
    }
}

// ---------------------------------------------------------------- the constants

/// The 13 constants of a Reach, Halo 4 or Halo 2 Anniversary shield draw, in
/// the order of [`Self::NAMES`]: a material looks the names up once when it is
/// built, a frame writes by index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShieldValues(pub [[f32; 4]; 13]);

/// Where [`ShieldValues`] keeps what is read back.
const EDGE_GLOW: usize = 1;
const PLASMA_COLOR: usize = 2;
const PLASMA_EDGE_COLOR: usize = 3;
const IMPACT_PARAMS: usize = 11;
const IMPACT_COLOR: usize = 12;

impl ShieldValues {
    pub const NAMES: [&'static str; 13] = [
        "plasma_offsets",
        "edge_glow",
        "plasma_color",
        "plasma_edge_color",
        "edge_scales",
        "edge_offsets",
        "plasma_scales",
        "depth_fade_params",
        "depth_constants",
        "vertex_params",
        "vertex_params2",
        "impact0_params",
        "impact0_color",
    ];

    /// `render_object_internal`'s draw gate (`SHOWN_COLOR`): the brightest
    /// channel of the edge glow, the plasma center and the plasma edge color
    /// (`plasma_edge_color` holds the edge less the center, so the edge is the
    /// two summed back).
    pub fn glows(&self) -> bool {
        let (edge, plasma, edge_less) = (self.0[EDGE_GLOW], self.0[PLASMA_COLOR], self.0[PLASMA_EDGE_COLOR]);
        let brightest = (0..3).map(|c| edge[c].max(plasma[c]).max(edge_less[c] + plasma[c])).fold(f32::MIN, f32::max);
        brightest > SHOWN_COLOR
    }
}

/// The constants of Halo 3's and ODST's `shield_impact.hlsl`, which hold still
/// as long as the tag does, in the order of [`Self::NAMES`]. What moves in that
/// shader is [`shield_quantities`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo3ShieldImpact(pub [[f32; 4]; 11]);

impl Halo3ShieldImpact {
    pub const NAMES: [&'static str; 11] = [
        "extrusion_distance",
        "texture_quantities",
        "shield_impact_edge_fade",
        "plasma1_settings",
        "plasma2_settings",
        "overshield_color1",
        "overshield_color2",
        "overshield_ambient_color",
        "shield_impact_color1",
        "shield_impact_color2",
        "shield_impact_ambient_color",
    ];

    /// As `render_object_shield_impact` submits them.
    fn read(root: &TagStruct<'_>) -> Self {
        let real = |name: &str| root.real(name);
        let tinted = |color: &str, intensity: &str| {
            let ([red, green, blue], intensity) = (root.rgb(color), real(intensity));
            [red * intensity, green * intensity, blue * intensity, 0.0]
        };
        let plasma = |sharpness: &str, scale: &str, threshold: &str| [real(sharpness), real(scale), real(threshold), 0.0];
        // ODST's second noise may have a scale of its own.
        let secondary = if root.has_flag("flags", "use secondary (non-uniform) texture scale") { "Secondary texture scale" } else { "Texture Scale" };
        Self([
            [real("Extrusion Distance"); 4],
            [real("Texture Scale"), real("Scroll Speed"), real(secondary), 0.0],
            [real("Edge Fade"); 4],
            plasma("Plasma Sharpness 1", "Plasma Scale 1", "Plasma Threshold 1"),
            plasma("Plasma Sharpness 2", "Plasma Scale 2", "Plasma Threshold 2"),
            tinted("Overshield Color 1", "Overshield Intensity 1"),
            tinted("Overshield Color 2", "Overshield Intensity 2"),
            tinted("Overshield Ambient Color", "Overshield Ambient Intensity"),
            tinted("Impact Color 1", "Impact Intensity 1"),
            tinted("Impact Color 2", "Impact Intensity 2"),
            tinted("Impact Ambient Color", "Impact Ambient Intensity 2"),
        ])
    }
}

// ---------------------------------------------------------------- the form

/// One `shield_impact` tag after its load step (Reach 0x14064CF80, Halo 4
/// 0x1406E81A0, Halo 2 Anniversary 0x1406E6890; Halo 3 and ODST write
/// nothing).
#[derive(Debug, Clone)]
pub struct ShieldImpactDefinition {
    pub tag: TagReference,
    /// The version the tag is stored in; everything below is of the newest.
    pub version: u8,
    pub procedural: bool,
    pub render_always: bool,
    /// Not `dont render third person`: an effect may submit it there.
    pub third_person: bool,
    /// `1 / max(Hit Time, 1e-4)`, as `postprocess` (0x833B17A0) leaves
    /// `+0x164`.
    pub inverse_hit_time: f32,
    pub hit_color: Option<ShieldChannel>,
    pub hit_radius: Option<ShieldChannel>,
    /// Halo 4's and Halo 2 Anniversary's scale of `hit_color`. `None`: the
    /// game's constant 4.
    pub hit_intensity: Option<ShieldChannel>,
    pub recent_intensity: f32,
    pub current_intensity: f32,
    pub scroll_speed: f32,
    pub oscillation_tiling: f32,
    pub oscillation_scroll: f32,
    pub edge_scales: [f32; 4],
    pub edge_offsets: [f32; 4],
    pub plasma_scales: [f32; 4],
    pub depth_fade_params: [f32; 4],
    /// The procedural pass's single fade, in `depth_constants.w`.
    pub inverse_depth_fade: f32,
    pub edge_glow: Option<(ShieldChannel, ShieldChannel)>,
    pub plasma_center: Option<(ShieldChannel, ShieldChannel)>,
    pub plasma_edge: Option<(ShieldChannel, ShieldChannel)>,
    pub extrusion: Option<ShieldChannel>,
    pub oscillation_amplitude: Option<ShieldChannel>,
    /// Halo 3's and ODST's constants; the functions above are Reach's and
    /// later games', and empty there. `None` in every other game.
    pub halo3: Option<Halo3ShieldImpact>,
    /// The shader's name for it, the picture, how it is sampled. Halo 3's two
    /// noise maps, Reach's oscillation and plasma pairs.
    pub textures: Vec<(&'static str, TagImage, Sampler)>,
}

/// Whose `shield_impact` a tag is: three layouts under one group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShieldLayout {
    Halo3,
    Reach,
    Halo4,
}

impl ShieldLayout {
    fn of(game: Option<GameId>) -> Option<Self> {
        match game? {
            GameId::Halo3 | GameId::Halo3Odst => Some(Self::Halo3),
            GameId::HaloReach | GameId::CampaignEvolved => Some(Self::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(Self::Halo4),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

impl RuntimeTag for ShieldImpactDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let own = TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() };
        match ShieldLayout::of(cx.game()) {
            Some(ShieldLayout::Halo3) => Ok(Self::of_halo3(own, &root)),
            Some(layout @ (ShieldLayout::Reach | ShieldLayout::Halo4)) => Ok(shield_impact_postprocess(own, &root, layout)),
            None => Err(TagLoadError::NotUsable { file: format!("{}.shield_impact", own.path), why: "the game has no shield impact".into() }),
        }
    }

    fn heap_bytes(&self) -> usize {
        let pairs = [&self.edge_glow, &self.plasma_center, &self.plasma_edge].into_iter().flatten().flat_map(|(color, intensity)| [color, intensity]);
        let single = [&self.hit_color, &self.hit_radius, &self.hit_intensity, &self.extrusion, &self.oscillation_amplitude].into_iter().flatten();
        let names: usize = self.textures.iter().map(|(_, image, _)| image.bitmap.path.len()).sum();
        pairs.chain(single).map(ShieldChannel::heap_bytes).sum::<usize>()
            + names
            + self.tag.path.len()
            + self.textures.capacity() * size_of::<(&'static str, TagImage, Sampler)>()
    }
}

/// The noise maps of `fields` that are set, each under the shader's name for
/// it. An empty one leaves its sampler to the placeholder, as other unbound
/// maps are.
fn noise_maps(root: &TagStruct<'_>, fields: &[(&str, &'static str)]) -> Vec<(&'static str, TagImage, Sampler)> {
    fields
        .iter()
        .filter_map(|&(field, name)| {
            let bitmap = root.reference(field)?;
            let bitmap = TagReference { group: Some(bitmap.group), path: bitmap.name.to_owned() };
            Some((name, TagImage { bitmap, image: 0 }, NOISE_SAMPLER))
        })
        .collect()
}

/// The edge radii as `postprocess` turns them into scales and offsets: each
/// `1 - radius`, and the line through outer→0, center→1 and center→1, inner→0.
fn edge_lines(outer: f32, center: f32, inner: f32) -> ([f32; 2], [f32; 2]) {
    let (o, c, i) = (1.0 - outer, 1.0 - center, 1.0 - inner);
    ([1.0 / (c - o), 1.0 / (c - i)], [-o / (c - o), -i / (c - i)])
}

/// The numbers of a tag that its load step may write over, as stored.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ShieldNumbers {
    recent_intensity: f32,
    current_intensity: f32,
    /// Outer, center, inner.
    radii: [f32; 3],
    plasma_radii: [f32; 3],
    depth_fade: f32,
    plasma_depth_fade: f32,
    tiling: f32,
    scroll_speed: f32,
    edge_sharpness: f32,
    center_sharpness: f32,
    oscillation_tiling: f32,
    oscillation_scroll: f32,
    hit_time: f32,
}

impl ShieldNumbers {
    /// What the load step writes into a tag of version 0 or 1 (Halo 4
    /// 0x1406E84A0, Reach 0x14064D220, the same numbers).
    const OF_THE_FIRST_VERSIONS: Self = Self {
        recent_intensity: 0.4,
        current_intensity: 0.6,
        radii: [1.0, 0.5, 0.1],
        plasma_radii: [1.0, 0.5, 0.1],
        depth_fade: 0.6,
        plasma_depth_fade: 0.6,
        tiling: 1.0,
        scroll_speed: 0.5,
        edge_sharpness: 4.0,
        center_sharpness: 80.0,
        oscillation_tiling: 2.0,
        oscillation_scroll: 0.1,
        hit_time: 1.0,
    };

    fn read(root: &TagStruct<'_>) -> Self {
        Self {
            recent_intensity: root.real("Recent Damage Intensity"),
            current_intensity: root.real("Current Damage Intensity"),
            radii: [root.real("Outer Fade Radius"), root.real("Center Radius"), root.real("Inner Fade Radius")],
            plasma_radii: [root.real("Plasma Outer Fade Radius"), root.real("Plasma Center Radius"), root.real("Plasma Inner Fade Radius")],
            depth_fade: root.real("Depth Fade Range"),
            plasma_depth_fade: root.real("Plasma Depth Fade Range"),
            tiling: root.real("Tiling Scale"),
            scroll_speed: root.real("Scroll Speed"),
            edge_sharpness: root.real("Edge Sharpness"),
            center_sharpness: root.real("Center Sharpness"),
            oscillation_tiling: root.real("Oscillation Tiling Scale"),
            oscillation_scroll: root.real("Oscillation Scroll Speed"),
            hit_time: root.real("Hit Time"),
        }
    }

    /// These of a tag of `version` brought up to version 4. A version below 0
    /// is left as it is.
    fn upgraded(mut self, version: i64) -> Self {
        if (0..=1).contains(&version) {
            self = Self::OF_THE_FIRST_VERSIONS;
        }
        if (0..=2).contains(&version) {
            self.plasma_radii = self.radii;
        }
        if (0..=3).contains(&version) {
            self.plasma_depth_fade = self.depth_fade;
        }
        self
    }
}

/// A function from `from` at 0 to `to` at 1, as the load step makes them.
fn ramp(from: f32, to: f32) -> TagFunction {
    let mut function = BlobFunction::new(FunctionType::Linear);
    function.set_clamp_range(from, to);
    function.into()
}

/// `shield_impact`'s load step (Reach 0x14064CF80, Halo 4 0x1406E81A0, Halo 2
/// Anniversary 0x1406E6890) over the stored tag: brought up to the newest
/// version, then the ranges and radii turned into what the shader multiplies
/// with.
fn shield_impact_postprocess(tag: TagReference, root: &TagStruct<'_>, layout: ShieldLayout) -> ShieldImpactDefinition {
    let version = root.int("version");
    // Versions 0 and 1 keep nothing of the tag but the names its functions
    // read. (Their noise maps are written with the group code of
    // `shield_impact`, under which no such tag exists, so they have none.)
    let first = (0..=1).contains(&version);
    let numbers = ShieldNumbers::read(root).upgraded(version);
    let flagged = |option: &str| !first && root.has_flag("flags", option);
    let channel = |name: &str, first_versions: fn() -> TagFunction| {
        if first { Some(ShieldChannel::replaced(root, name, first_versions())) } else { ShieldChannel::read(*root, name) }
    };
    let blue = || TagFunction::from(BlobFunction::new_constant_color(0x19_4CFF));

    let ([outer, inner], [outer_offset, inner_offset]) = edge_lines(numbers.radii[0], numbers.radii[1], numbers.radii[2]);
    let ([plasma_outer, plasma_inner], [plasma_outer_offset, plasma_inner_offset]) =
        edge_lines(numbers.plasma_radii[0], numbers.plasma_radii[1], numbers.plasma_radii[2]);
    let inverse_depth_fade = 1.0 / numbers.depth_fade.max(SMALLEST);
    let inverse_plasma_fade = 1.0 / numbers.plasma_depth_fade.max(SMALLEST);
    let names = match layout {
        ShieldLayout::Halo3 | ShieldLayout::Reach => [PLASMA[0], PLASMA[1], OSCILLATION[0], OSCILLATION[1]],
        ShieldLayout::Halo4 => render_shield_halo4::TEXTURES,
    };
    let textures = if first {
        Vec::new()
    } else {
        noise_maps(
            root,
            &[
                ("Plasma Noise Texture 0", names[0]),
                ("Plasma Noise Texture 1", names[1]),
                ("Oscillation Texture 0", names[2]),
                ("Oscillation Texture 1", names[3]),
            ],
        )
    };
    ShieldImpactDefinition {
        tag,
        version: u8::try_from(version).unwrap_or(0),
        // Halo 4's flags no longer have the option.
        procedural: match layout {
            ShieldLayout::Halo3 | ShieldLayout::Reach => flagged(PROCEDURAL_UV),
            ShieldLayout::Halo4 => false,
        },
        render_always: flagged(RENDER_ALWAYS),
        third_person: !flagged(NOT_THIRD_PERSON),
        inverse_hit_time: 1.0 / numbers.hit_time.max(SMALLEST),
        hit_color: channel("Hit Color", || BlobFunction::new_constant_color(0xFF_194C).into()),
        hit_radius: channel("Hit Radius", || ramp(0.05, 0.2)),
        hit_intensity: match layout {
            ShieldLayout::Halo3 | ShieldLayout::Reach => None,
            ShieldLayout::Halo4 => render_shield_halo4::hit_intensity(root, version),
        },
        recent_intensity: numbers.recent_intensity,
        current_intensity: numbers.current_intensity,
        scroll_speed: numbers.scroll_speed,
        oscillation_tiling: numbers.oscillation_tiling,
        oscillation_scroll: numbers.oscillation_scroll,
        edge_scales: [outer, inner, plasma_outer, plasma_inner],
        edge_offsets: [outer_offset, inner_offset, plasma_outer_offset, plasma_inner_offset],
        plasma_scales: [numbers.tiling, numbers.tiling, numbers.edge_sharpness - numbers.center_sharpness, numbers.center_sharpness],
        depth_fade_params: [inverse_depth_fade, inverse_plasma_fade, 0.0, 0.0],
        inverse_depth_fade,
        edge_glow: channel("Edge Glow Color", blue).zip(channel("Edge Glow Intensity", || ramp(0.0, 0.7))),
        plasma_center: channel("Plasma Center Color", blue).zip(channel("Plasma Center Intensity", || ramp(0.0, 0.07))),
        plasma_edge: channel("Plasma Edge Color", blue).zip(channel("Plasma Edge Intensity", || ramp(0.0, 2.5))),
        extrusion: channel("Extrusion Amount", || ramp(0.015, 0.04)),
        oscillation_amplitude: channel("Oscillation Amplitude", || ramp(0.0, 0.1)),
        halo3: None,
        textures,
    }
}

impl ShieldImpactDefinition {
    /// Halo 3's and ODST's tag: constants, no functions, no versions.
    fn of_halo3(tag: TagReference, root: &TagStruct<'_>) -> Self {
        Self {
            tag,
            version: 0,
            // ODST's option; Halo 3's tag has no flags.
            procedural: root.has_flag("flags", PROCEDURAL_UV),
            render_always: false,
            third_person: true,
            inverse_hit_time: 0.0,
            hit_color: None,
            hit_radius: None,
            hit_intensity: None,
            recent_intensity: 0.0,
            current_intensity: 0.0,
            scroll_speed: 0.0,
            oscillation_tiling: 0.0,
            oscillation_scroll: 0.0,
            edge_scales: [0.0; 4],
            edge_offsets: [0.0; 4],
            plasma_scales: [0.0; 4],
            depth_fade_params: [0.0; 4],
            inverse_depth_fade: 0.0,
            edge_glow: None,
            plasma_center: None,
            plasma_edge: None,
            extrusion: None,
            oscillation_amplitude: None,
            halo3: Some(Halo3ShieldImpact::read(root)),
            textures: noise_maps(
                root,
                &[("Shield Impact Noise Texture 1", "shield_impact_noise_texture1"), ("Shield Impact Noise Texture 2", "shield_impact_noise_texture2")],
            ),
        }
    }

    /// Every constant the pass reads but the depth decode, with no hit.
    /// `center` is the bounding sphere's, where a shield with no hit puts it.
    fn values(&self, moment: &ShieldMoment<'_>, center: [f32; 3]) -> ShieldValues {
        let t = moment.time;
        let tinted = |pair: &Option<(ShieldChannel, ShieldChannel)>, salt: u32| {
            pair.as_ref().map_or([0.0; 3], |(color, intensity)| {
                let scale = intensity.scalar(moment, salt + 1, t);
                color.color(moment, salt, t).map(|channel| channel * scale)
            })
        };
        let scalar = |channel: &Option<ShieldChannel>, salt: u32| channel.as_ref().map_or(0.0, |channel| channel.scalar(moment, salt, t));
        let scroll = t * self.scroll_speed;
        let edge_glow = tinted(&self.edge_glow, 0);
        let plasma = tinted(&self.plasma_center, 2);
        let plasma_edge = tinted(&self.plasma_edge, 4);
        let k = t * self.oscillation_scroll;
        ShieldValues([
            [scroll / 12.0, scroll / 13.0, -scroll / 11.0, scroll / 17.0],
            [edge_glow[0], edge_glow[1], edge_glow[2], 1.0],
            [plasma[0], plasma[1], plasma[2], 1.0],
            [plasma_edge[0] - plasma[0], plasma_edge[1] - plasma[1], plasma_edge[2] - plasma[2], 1.0],
            self.edge_scales,
            self.edge_offsets,
            self.plasma_scales,
            self.depth_fade_params,
            [0.0, 0.0, 0.0, self.inverse_depth_fade],
            [scalar(&self.extrusion, 6), 0.0, scalar(&self.oscillation_amplitude, 7), self.oscillation_tiling],
            [k, k, -1.07 * k, 1.08 * k],
            // No hit: the impact sits at the center, too small to reach anything.
            [center[0], center[1], center[2], SMALLEST],
            [0.0; 4],
        ])
    }

    /// The hit `render_object_internal` puts at a cached impact: `impact0_params`
    /// the point with the `Hit Radius`, `impact0_color` the `Hit Color` times
    /// its intensity with alpha 1, all read at `pin(age / Hit Time)` (the
    /// unnamed input's value).
    fn impact(&self, moment: &ShieldMoment<'_>, age: f32, point: [f32; 3]) -> [[f32; 4]; 2] {
        let at = (age * self.inverse_hit_time).clamp(0.0, 1.0);
        let radius = self.hit_radius.as_ref().map_or(0.0, |channel| channel.scalar(moment, 9, at));
        let intensity = self.hit_intensity.as_ref().map_or(HIT_COLOR_SCALE, |channel| channel.scalar(moment, 10, at));
        let color = self.hit_color.as_ref().map_or([0.0; 3], |channel| channel.color(moment, 8, at).map(|channel| channel * intensity));
        [[point[0], point[1], point[2], radius], [color[0], color[1], color[2], 1.0]]
    }
}

// ---------------------------------------------------------------- at one moment

/// The shield damage and overshield bytes Halo 3's `render_object_get_object_values`
/// (halo3.dll 0x1805757F0; Ares `visibility/visibility_render_objects.cpp`
/// 485-509) keeps for a render: the damage clamped to a fraction, and
/// `compress_overshield_amount`'s fifth of the overshield (`render_interface.inl`
/// 22-29), each times 255 and truncated.
fn shield_bytes(functions: FunctionsAt<'_>) -> [u8; 2] {
    let byte = |fraction: f32| (fraction.clamp(0.0, 1.0) * 255.0) as u8;
    [byte(functions.get(NAMES.current_damage).or_zero()), byte(functions.get(NAMES.object_overshield).or_zero() / 5.0)]
}

/// Halo 3's and ODST's `shield_dynamic_quantities`, as
/// `render_shield_impact_mesh_part` (halo3.dll 0x1806E43C0; Ares
/// `render/render_objects.cpp` 1314-1318) sets it: game time, the damage byte
/// over 255 (`decompress_shield_damage`), and the overshield byte times 5/255.
/// With the definition's [`Halo3ShieldImpact`] it is all the shader reads.
///
/// `None`: nothing is drawn. `submit_object_hierarchy_for_special_traits_recursive`
/// (Ares `render_objects.cpp` 790-793, 919-922) submits a unit (biped, vehicle,
/// giant; no other object keeps the two bytes) for damage where its own model
/// says `has shield impact effect` (`impact_effect`), and for any overshield.
pub fn shield_quantities(impact_effect: bool, functions: FunctionsAt<'_>, time: f64) -> Option<[f32; 4]> {
    let [damage, overshield] = shield_bytes(functions);
    let shows = (impact_effect && damage > 0) || overshield > 0;
    shows.then_some([time as f32, f32::from(damage) / 255.0, f32::from(overshield) * 5.0 / 255.0, 0.0])
}

/// Everything a Reach, Halo 4 or Halo 2 Anniversary object's own shield draws
/// with now, from the object's row and its functions. `None`: nothing is drawn
/// (dead, not hit, or every color black). Halo 3's and ODST's tags move by
/// [`shield_quantities`] and have none of these values.
///
/// `impact` is the object's third person tag ([`shield_impact_of`]).
/// `object_get_active_shield_render_parameters` gives it while the shield has
/// taken damage, or always if the tag says so. Recent and current damage are
/// alike, `shield_vitality` is the shield section's (Halo 4 0x14127F980, which
/// the callback 0x140C6EB60 asks; in Reach the object's function of that name,
/// the same number), and no hit lands. Camouflage takes nothing from it.
pub fn shield_values(impact: &ShieldImpactDefinition, state: &ObjectState, functions: FunctionsAt<'_>, time: f64) -> Option<ShieldValues> {
    match state.placed.life {
        Life::Alive => {}
        Life::PlacedDead => return None,
    }
    let damage = functions.get(NAMES.current_damage).or_zero();
    if impact.halo3.is_some() || (damage <= 0.0 && !impact.render_always) {
        return None;
    }
    let moment = ShieldMoment {
        recent: damage,
        current: damage,
        intensity: impact.recent_intensity * damage + impact.current_intensity * damage,
        vitality: state.shield,
        event_time: 0.0,
        time: time as f32,
        functions,
    };
    let values = impact.values(&moment, state.sphere.center);
    values.glows().then_some(values)
}

/// A running effect's `shield_impact` part on its object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectShield {
    /// The event's age over its duration (`effects_submit_cheap_attachments`,
    /// 0x82EA9570).
    pub age: f32,
    /// `shield_vitality`: Reach passes 1, Halo 4 and Halo 2 Anniversary the
    /// effect's scale A.
    pub vitality: f32,
    /// The part's location's first instance, in the world: where the hit is.
    pub point: [f32; 3],
}

/// Everything an effect's shield draws with now over the meshes of its object
/// (`render_effect_object_callback`, 0x82790CC8, which calls
/// `render_object_internal` with 1, 1): recent and current damage 1, so the
/// intensity is the sum of both damage intensities. `functions` are the
/// object's. `None`: nothing is drawn (the tag refuses third person, or every
/// color is black).
pub fn effect_shield_values(impact: &ShieldImpactDefinition, effect: &EffectShield, functions: FunctionsAt<'_>, time: f64) -> Option<ShieldValues> {
    if !impact.third_person || impact.halo3.is_some() {
        return None;
    }
    let moment = ShieldMoment {
        recent: 1.0,
        current: 1.0,
        intensity: impact.recent_intensity + impact.current_intensity,
        vitality: effect.vitality,
        event_time: effect.age,
        time: time as f32,
        functions,
    };
    let mut values = impact.values(&moment, effect.point);
    if !values.glows() {
        return None;
    }
    let [params, color] = impact.impact(&moment, effect.age, effect.point);
    values.0[IMPACT_PARAMS] = params;
    values.0[IMPACT_COLOR] = color;
    Some(values)
}

// ---------------------------------------------------------------- which tag, which parts

/// The `shield_impact` an object shows in third person; `model` is the root of
/// its `model` tag.
///
/// Halo 3 and ODST: the model's `shield impact parameter override`, else the
/// global one (Ares `render_objects.cpp` 1848).
///
/// Reach on, `object_get_active_shield_render_parameters` (MCC `haloreach.dll`
/// 0x18049DFE4): from the last damage section back, the first that is a shield
/// with something to render and is live at rest (not `starts inactive`); that
/// section's parameters or nothing, never an earlier one's. A section with an
/// empty `rendering` takes the model's own override, as
/// `model_postprocess_build_damage_new` fills it.
pub fn shield_impact_of(model: &TagStruct<'_>, game: GameId) -> Option<TagReference> {
    let reference = |holder: &TagStruct<'_>, name: &str| {
        holder.reference(name).map(|tag| TagReference { group: Some(tag.group), path: tag.name.to_owned() })
    };
    let model_override = reference(model, "shield impact parameter override");
    match game {
        GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::HaloCeSpeartest => return None,
        GameId::Halo3 | GameId::Halo3Odst => {
            return Some(model_override.unwrap_or_else(|| TagReference { group: Some(u32::from_be_bytes(*b"shit")), path: GLOBAL_SHIELD_IMPACT.to_owned() }));
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved => {}
    }
    let info = model.descend("damage info")?;
    if info.real("maximum vitality") <= 0.0 {
        return None;
    }
    let chosen = info.elements("damage sections").into_iter().rev().find(|section| {
        // An empty `rendering` gains an element in postprocess, and so counts.
        let renders = !section.elements("rendering").is_empty() || model_override.is_some();
        !section.string_id("shield material name").is_empty()
            && section.real("vitality percentage") > 0.0
            && renders
            && !section.has_flag("flags", "starts inactive")
    })?;
    match chosen.elements("rendering").first() {
        Some(rendering) => reference(rendering, "3rd person impact parameters"),
        None => model_override,
    }
}

/// Whether a part of `material` takes the shield: `render_model_postprocess`
/// leaves flag 0x40 off a part whose material only renders for shields, and
/// off an ordinary part whose material does not refuse them. Decals take it.
pub fn draws_shield(shield_only: bool, never_shield: bool, decal: bool) -> bool {
    shield_only || (!never_shield && !decal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_radii_become_the_lines_through_their_fades() {
        // spartan_3p's: the outer fade at 0.65 → 0, the center at 0.25 → 1.
        let ([outer, inner], [outer_offset, inner_offset]) = edge_lines(0.65, 0.25, 0.0);
        assert!((outer - 2.5).abs() < 1e-5 && (outer_offset + 0.875).abs() < 1e-5);
        assert!((inner + 4.0).abs() < 1e-5 && (inner_offset - 4.0).abs() < 1e-5);
        let at = |c: f32| (c * outer + outer_offset).min(c * inner + inner_offset);
        assert!((at(0.75) - 1.0).abs() < 1e-5, "full at the center");
        assert!(at(0.35).abs() < 1e-5 && at(1.0).abs() < 1e-5, "nothing past either fade");
    }

    #[test]
    fn a_part_takes_the_shield_unless_its_material_refuses() {
        assert!(draws_shield(false, false, false));
        assert!(!draws_shield(false, true, false));
        assert!(draws_shield(true, false, false));
        assert!(!draws_shield(false, false, true));
    }

    /// `render_object_internal`'s gate: nothing shows while every color
    /// is black; any channel past 1e-4 of the edge glow, the plasma center,
    /// or the plasma edge (center plus `plasma_edge_color`) shows. The
    /// control: an edge equal to the center leaves `plasma_edge_color` 0,
    /// and the center alone still shows.
    #[test]
    fn a_shield_shows_only_past_its_color_gate() {
        let glows = |edge: [f32; 3], plasma: [f32; 3], edge_less: [f32; 3]| {
            let four = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
            let mut out = ShieldValues([[0.0; 4]; 13]);
            out.0[EDGE_GLOW] = four(edge);
            out.0[PLASMA_COLOR] = four(plasma);
            out.0[PLASMA_EDGE_COLOR] = four(edge_less);
            out.glows()
        };
        assert!(!glows([0.0; 3], [0.0; 3], [0.0; 3]), "black");
        assert!(!glows([5e-5, 0.0, 0.0], [0.0; 3], [0.0; 3]), "under the gate");
        assert!(glows([0.0, 0.0, 2e-4], [0.0; 3], [0.0; 3]), "the edge glow");
        assert!(glows([0.0; 3], [0.0; 3], [0.0, 3e-4, 0.0]), "the plasma edge");
        assert!(glows([0.0; 3], [0.5, 0.0, 0.0], [0.0; 3]), "control: the center alone");
    }

    #[test]
    fn the_indices_name_what_they_are_read_as() {
        assert_eq!(ShieldValues::NAMES[EDGE_GLOW], "edge_glow");
        assert_eq!(ShieldValues::NAMES[PLASMA_COLOR], "plasma_color");
        assert_eq!(ShieldValues::NAMES[PLASMA_EDGE_COLOR], "plasma_edge_color");
        assert_eq!(ShieldValues::NAMES[IMPACT_PARAMS], "impact0_params");
        assert_eq!(ShieldValues::NAMES[IMPACT_COLOR], "impact0_color");
    }

    /// The names the draw answers itself come before the object's functions of
    /// the same name; the object answers every other name.
    #[test]
    fn the_draw_answers_its_own_names_before_the_object() {
        let values = [(FunctionName::of("shield_vitality"), 0.25), (FunctionName::of("other"), 0.75)];
        let moment = ShieldMoment { recent: 0.5, current: 0.4, intensity: 0.3, vitality: 1.0, event_time: 0.2, time: 7.0, functions: FunctionsAt::fixed(&values) };
        let read = |name: &str| moment.by_name(FunctionName::of(name));
        assert_eq!(read(""), None);
        assert_eq!(read("recent_shield_damage"), Some(0.5));
        assert_eq!(read("current_shield_damage"), Some(0.4));
        assert_eq!(read("shield_intensity"), Some(0.3));
        assert_eq!(read("event_time"), Some(0.2));
        assert_eq!(read("render_time"), Some(7.0));
        assert_eq!(read("shield_vitality"), Some(1.0));
        assert_eq!(read("other"), Some(0.75));
        assert_eq!(read("nobody_has_it"), Some(0.0));
    }

    /// Each version gets only what the later ones added; a tag of version 4
    /// and one with a negative version keep their numbers.
    #[test]
    fn an_old_tag_gets_what_later_versions_added() {
        let stored = ShieldNumbers {
            radii: [0.9, 0.4, 0.2],
            plasma_radii: [0.8, 0.3, 0.0],
            depth_fade: 0.5,
            plasma_depth_fade: 0.25,
            ..ShieldNumbers::OF_THE_FIRST_VERSIONS
        };
        assert_eq!(stored.upgraded(4), stored);
        assert_eq!(stored.upgraded(-1), stored);
        let three = stored.upgraded(3);
        assert_eq!((three.plasma_depth_fade, three.plasma_radii), (0.5, stored.plasma_radii));
        let two = stored.upgraded(2);
        assert_eq!((two.plasma_depth_fade, two.plasma_radii), (0.5, stored.radii));
        assert_eq!(stored.upgraded(1), ShieldNumbers::OF_THE_FIRST_VERSIONS);
        assert_eq!(stored.upgraded(0), ShieldNumbers::OF_THE_FIRST_VERSIONS);
    }

    #[test]
    fn a_ramp_runs_from_its_first_value_to_its_second() {
        let ramp = ramp(0.05, 0.2);
        assert!((ramp.evaluate(0.0, 0.0) - 0.05).abs() < 1e-6);
        assert!((ramp.evaluate(1.0, 0.0) - 0.2).abs() < 1e-6);
        assert!((ramp.evaluate(0.5, 0.0) - 0.125).abs() < 1e-6);
    }

    /// Halo 3's damage and overshield go through a byte each; damage shows
    /// only on a model that has the effect, an overshield on any.
    #[test]
    fn halo_3s_quantities_are_stored_as_bytes() {
        let hit = [(FunctionName::of(SHIELD_DAMAGE), 0.5)];
        let over = [(FunctionName::of(SHIELD_DAMAGE), 0.5), (FunctionName::of(OVERSHIELD), 2.5)];
        assert_eq!(shield_quantities(true, FunctionsAt::fixed(&hit), 3.0), Some([3.0, 127.0 / 255.0, 0.0, 0.0]));
        assert_eq!(shield_quantities(false, FunctionsAt::fixed(&hit), 3.0), None);
        assert_eq!(shield_quantities(false, FunctionsAt::fixed(&over), 3.0), Some([3.0, 127.0 / 255.0, 127.0 * 5.0 / 255.0, 0.0]));
        assert_eq!(shield_quantities(true, FunctionsAt::EMPTY, 0.0), None);
    }

    const DROP_SHIELD: &str = "objects\\equipment\\drop_shield\\drop_shield_shield\\drop_shield_shield";
    const CHIEF: &str = "objects\\characters\\storm_masterchief\\storm_masterchief";

    /// The `shield_impact` a kit object shows in third person, through its
    /// `model` tag as the draw finds it.
    fn kit_impact(tags: &crate::tag_files::Tags, group: [u8; 4], path: &str) -> Option<std::sync::Arc<ShieldImpactDefinition>> {
        let group = &group;
        let object = tags.tag((group, path)).unwrap_or_else(|error| panic!("{path}: {error}"));
        let model = tags.tag(object.root().holder_of("model")?.reference("model")?).unwrap_or_else(|error| panic!("{path}'s model: {error}"));
        let impact = shield_impact_of(&model.root(), GameId::Halo4)?;
        Some(tags.runtime::<ShieldImpactDefinition>(&impact, &()).unwrap_or_else(|error| panic!("{}: {error}", impact.path)))
    }

    /// With the Halo 4 kit: the drop shield's bubble takes its live section's
    /// `fx\reach\shield_impacts\drop_shield`, marked `render always`, which
    /// glows with no damage taken. Its edge glow reads the bubble's own
    /// `shield_strength` and `activation`, so the moment carries the placed
    /// bubble's functions; with none of them (every input 0) the edge is
    /// black and the center's `shield_intensity` color is too. The control:
    /// the Chief's shield is not marked, so it shows only from damage.
    /// (Ported from Baboon `next/games/halo4/level_shield.rs`.)
    #[test]
    fn a_halo4_render_always_shield_shows_at_rest() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::{ObjectIndex, ObjectPicks, opened_object};
        use crate::objects::object_states::ObjectStates;

        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let bubble = kit_impact(&tags, *b"eqip", DROP_SHIELD).expect("the bubble's shield");
        assert!(bubble.tag.path.eq_ignore_ascii_case("fx\\reach\\shield_impacts\\drop_shield"), "{}", bubble.tag.path);
        assert!(bubble.render_always);
        let definition = TagReference { group: Some(u32::from_be_bytes(*b"eqip")), path: DROP_SHIELD.to_owned() };
        let objects = Arc::new(opened_object(&definition, &ObjectPicks::default(), &tags).unwrap_or_else(|error| panic!("{error}")));
        let states = ObjectStates::new(objects, &ObjectClips::new(&tags));
        let functions = states.functions(ObjectIndex(0));
        let rest = ShieldMoment { recent: 0.0, current: 0.0, intensity: 0.0, vitality: 1.0, event_time: 0.0, time: 0.0, functions };
        assert!(bubble.values(&rest, [0.0; 3]).glows(), "the bubble glows at rest");
        let bare = ShieldMoment { functions: FunctionsAt::EMPTY, ..rest };
        assert!(!bubble.values(&bare, [0.0; 3]).glows(), "control: without its functions the bubble's colors are black");
        let chief = kit_impact(&tags, *b"bipd", CHIEF).expect("the Chief's shield");
        assert!(!chief.render_always, "control: the Chief's shield shows only from damage");
    }

    /// With the Halo 4 kit: a drop shield bubble made at rest, alive and
    /// undamaged, draws its own shield (`shield_values`); the control, the
    /// Chief at rest, draws none. (Ported from Baboon
    /// `next/games/halo4/level_shield.rs`; the placing on ca_warhouse and the
    /// pass are the host's.)
    #[test]
    fn a_placed_halo4_drop_shield_draws_its_shield() {
        use std::sync::Arc;

        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::{ObjectIndex, ObjectPicks, opened_object};
        use crate::objects::object_states::ObjectStates;

        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let at_rest = |group: &[u8; 4], path: &str| -> Option<ShieldValues> {
            let impact = kit_impact(&tags, *group, path)?;
            let definition = TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
            let objects = Arc::new(opened_object(&definition, &ObjectPicks::default(), &tags).unwrap_or_else(|error| panic!("{error}")));
            let states = ObjectStates::new(objects, &ObjectClips::new(&tags));
            shield_values(&impact, states.row(ObjectIndex(0)), states.functions(ObjectIndex(0)), 0.0)
        };
        assert!(at_rest(b"eqip", DROP_SHIELD).is_some(), "the bubble draws its shield at rest");
        assert!(at_rest(b"bipd", CHIEF).is_none(), "control: the Chief at rest draws none");
    }

    fn kit_tags(game: GameId) -> Option<crate::tag_files::Tags> {
        Some(crate::tag_files::test_kits::kit(game)?.tags())
    }

    fn impact(tags: &crate::tag_files::Tags, path: &str) -> Arc<ShieldImpactDefinition> {
        tags.runtime::<ShieldImpactDefinition>((b"shit", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    fn model_shield(tags: &crate::tag_files::Tags, path: &str, game: GameId) -> Option<String> {
        let model = tags.tag((b"hlmt", path)).unwrap_or_else(|error| panic!("{path}: {error}"));
        shield_impact_of(&model.root(), game).map(|tag| tag.path)
    }

    /// The Reach kit's m52 club hologram effect shield (`m52_club_holo_shield1`:
    /// recent 0.4, current 0.6, hit time 1) as `render_effect_object_callback`
    /// draws it: damage intensities summing to 1, the hit at the effect's
    /// point with alpha 1, shown third person. The control:
    /// `hologram_spawn_1p` is flagged `dont render third person` and draws none.
    #[test]
    fn an_effect_shield_draws_at_its_events_age() {
        let Some(tags) = kit_tags(GameId::HaloReach) else { return };
        let holo = impact(&tags, r"objects\levels\solo\m52\m52_club_hologram\fx\m52_club_holo_shield1");
        assert!(holo.third_person);
        assert!((holo.inverse_hit_time - 1.0).abs() < 1e-6);
        assert!((holo.recent_intensity + holo.current_intensity - 1.0).abs() < 1e-6);
        let effect = EffectShield { age: 0.25, vitality: 1.0, point: [1.0, 2.0, 3.0] };
        let values = effect_shield_values(&holo, &effect, FunctionsAt::EMPTY, 3.0).expect("the hologram's shield glows");
        assert_eq!(values.0[IMPACT_PARAMS][..3], [1.0, 2.0, 3.0]);
        assert_eq!(values.0[IMPACT_COLOR][3], 1.0);
        let first_person = impact(&tags, r"fx\shield_impacts\hologram_spawn_1p");
        assert!(!first_person.third_person, "control: dont render third person");
        assert_eq!(effect_shield_values(&first_person, &effect, FunctionsAt::EMPTY, 3.0), None);
    }

    /// The Reach kit's `spartan_3p` after the load step: edge radii 0.65,
    /// 0.25, 0 and plasma radii 1, 0.75, 0.5 as lines, tiling 1.75, edge and
    /// center sharpness 5 and 60, depth fades 0.5 and 0.15 inverted; recent
    /// 0.5 and current 1 damage intensity; four noise maps; not `render
    /// always`, so nothing shows at rest.
    #[test]
    fn spartan_3p_postprocesses_as_the_game_does() {
        let Some(tags) = kit_tags(GameId::HaloReach) else { return };
        let spartan = impact(&tags, r"fx\shield_impacts\spartan_3p");
        let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3);
        assert!(close(spartan.edge_scales, [2.5, -4.0, 4.0, -4.0]), "{:?}", spartan.edge_scales);
        assert!(close(spartan.edge_offsets, [-0.875, 4.0, 0.0, 2.0]), "{:?}", spartan.edge_offsets);
        assert!(close(spartan.plasma_scales, [1.75, 1.75, -55.0, 60.0]), "{:?}", spartan.plasma_scales);
        assert!(close(spartan.depth_fade_params, [2.0, 6.667, 0.0, 0.0]), "{:?}", spartan.depth_fade_params);
        assert!((spartan.recent_intensity - 0.5).abs() < 1e-6 && (spartan.current_intensity - 1.0).abs() < 1e-6);
        assert_eq!(spartan.textures.len(), 4);
        assert!(!spartan.render_always);
    }

    /// Each shield noise map binds under the shader's name with the pass's
    /// sampler, over the levels its bitmap stores (kit tags): Reach's
    /// `spartan_3p` plasma 512² with 9 past the top, oscillation 256² with 8;
    /// Halo 4's incineration `ground_3p` `plasma_energy_03` stops at 3 past
    /// its 512² top; Halo 3's global settings `cloud_1` and `cloud_2` 8 each.
    #[test]
    fn shield_noise_takes_the_stored_levels_and_the_pass_sampler() {
        use blam_tags::bitmap::BitmapHeader;
        let read = |tags: &crate::tag_files::Tags, path: &str| -> Vec<(&'static str, usize)> {
            let definition = impact(tags, path);
            assert!(definition.textures.iter().all(|(_, _, sampler)| *sampler == NOISE_SAMPLER), "{path}");
            definition
                .textures
                .iter()
                .map(|(name, image, _)| {
                    let header = tags.runtime::<BitmapHeader>(&image.bitmap, &()).unwrap_or_else(|error| panic!("{}: {error}", image.bitmap.path));
                    (*name, header.levels(image.image).len().saturating_sub(1))
                })
                .collect()
        };
        if let Some(tags) = kit_tags(GameId::HaloReach) {
            let levels = read(&tags, r"fx\shield_impacts\spartan_3p");
            assert_eq!(levels, [(PLASMA[0], 9), (PLASMA[1], 9), (OSCILLATION[0], 8), (OSCILLATION[1], 8)]);
        }
        if let Some(tags) = kit_tags(GameId::Halo4) {
            let levels = read(&tags, r"objects\weapons\support_high\storm_forerunner_incineration_launcher\fx\parts\ground_3p");
            let names = render_shield_halo4::TEXTURES;
            assert_eq!(levels, [(names[0], 9), (names[1], 3), (names[2], 8), (names[3], 8)]);
        }
        if let Some(tags) = kit_tags(GameId::Halo3) {
            let levels = read(&tags, GLOBAL_SHIELD_IMPACT);
            assert_eq!(levels, [("shield_impact_noise_texture1", 8), ("shield_impact_noise_texture2", 8)]);
        }
    }

    /// `object_get_active_shield_render_parameters` over the Reach kit's
    /// models: the Spartan and the Elite take their `shield` sections, past
    /// the armor lock and engineer sections that start inactive; the Grunt's
    /// only shield sections start inactive, so it takes none.
    #[test]
    fn the_kits_bipeds_take_their_live_shield() {
        let Some(tags) = kit_tags(GameId::HaloReach) else { return };
        let game = GameId::HaloReach;
        assert_eq!(model_shield(&tags, r"objects\characters\spartans\spartans", game).as_deref(), Some(r"fx\shield_impacts\spartan_3p"));
        assert_eq!(model_shield(&tags, r"objects\characters\elite\elite", game).as_deref(), Some(r"fx\shield_impacts\elite_3p"));
        assert_eq!(model_shield(&tags, r"objects\characters\grunt\grunt", game), None);
    }

    /// The same in the Halo 4 kit: the Chief's and the Elite's live `shield`
    /// sections, past the Elite's armor lock and engineer sections; a Grunt
    /// without a shield section takes none. Hit, the Chief's `spartan_3p`
    /// glows at its edge.
    #[test]
    fn the_halo_4_kits_bipeds_take_their_live_shield() {
        let Some(tags) = kit_tags(GameId::Halo4) else { return };
        let game = GameId::Halo4;
        let chief = model_shield(&tags, CHIEF, game);
        assert_eq!(chief.as_deref(), Some(r"fx\reach\shield_impacts\spartan_3p"));
        assert_eq!(model_shield(&tags, r"objects\characters\storm_elite_ai\storm_elite_ai", game).as_deref(), Some(r"fx\reach\shield_impacts\elite_3p"));
        assert_eq!(model_shield(&tags, r"objects\characters\storm_grunt\storm_grunt", game), None);
        let shield = impact(&tags, r"fx\reach\shield_impacts\spartan_3p");
        assert_eq!(shield.textures.iter().map(|(name, _, _)| *name).collect::<Vec<_>>(), render_shield_halo4::TEXTURES);
        let damage = 0.5;
        let hit = ShieldMoment {
            recent: damage,
            current: damage,
            intensity: shield.recent_intensity * damage + shield.current_intensity * damage,
            vitality: 1.0,
            event_time: 0.0,
            time: 1.0,
            functions: FunctionsAt::EMPTY,
        };
        let edge_glow = shield.values(&hit, [0.0; 3]).0[EDGE_GLOW];
        assert!(edge_glow[..3].iter().any(|channel| *channel > 0.0), "{edge_glow:?}");
    }

    /// With the Reach kit: the drop shield's bubble takes its live
    /// `base_shield` section's `fx\shield_impacts\drop_shield`, marked `render
    /// always`, and made at rest, alive and undamaged, draws it. Controls, as
    /// `object_get_active_shield_render_parameters` (MCC `0x18049DFE4`) walks
    /// the sections: `generator_x_large`'s render-always shield sits on an
    /// `overshield` section that starts inactive, past the live one, so at
    /// rest it draws none; the Spartan's shows only from damage.
    #[test]
    fn a_render_always_shield_shows_on_its_object_at_rest() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::{ObjectIndex, ObjectPicks, opened_object};
        use crate::objects::object_states::ObjectStates;

        let Some(tags) = kit_tags(GameId::HaloReach) else { return };
        let game = GameId::HaloReach;
        let model_of = |group: &[u8; 4], path: &str| {
            let object = tags.tag((group, path)).unwrap_or_else(|error| panic!("{path}: {error}"));
            let model = object.root().holder_of("model").and_then(|holder| holder.reference("model")).unwrap_or_else(|| panic!("{path} has a model"));
            model.name.to_owned()
        };
        let at_rest = |group: &[u8; 4], path: &str| -> Option<ShieldValues> {
            let shield = model_shield(&tags, &model_of(group, path), game)?;
            let impact = impact(&tags, &shield);
            let definition = TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
            let objects = Arc::new(opened_object(&definition, &ObjectPicks::default(), &tags).unwrap_or_else(|error| panic!("{error}")));
            let states = ObjectStates::new(objects, &ObjectClips::new(&tags));
            shield_values(&impact, states.row(ObjectIndex(0)), states.functions(ObjectIndex(0)), 0.0)
        };
        let bubble = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
        assert_eq!(model_shield(&tags, &model_of(b"eqip", bubble), game).as_deref(), Some(r"fx\shield_impacts\drop_shield"));
        assert!(impact(&tags, r"fx\shield_impacts\drop_shield").render_always);
        assert!(at_rest(b"eqip", bubble).is_some(), "the bubble draws its shield at rest");
        assert!(impact(&tags, r"fx\shield_impacts\generator_x_large").render_always, "control: the overshield's tag renders always");
        assert!(at_rest(b"mach", r"objects\props\human\unsc\generator_x_large\generator_x_large").is_none(), "control: its section starts inactive");
        assert!(at_rest(b"bipd", r"objects\characters\spartans\spartans").is_none(), "control: the Spartan's shield shows only from damage");
    }
}
