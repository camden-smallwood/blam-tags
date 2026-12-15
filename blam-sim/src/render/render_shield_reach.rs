//! The shield impact Reach and Halo 4 share: a `shield_impact` tag's
//! settings, the constants `c_render_shield::render_object_internal` submits
//! from them each frame, which damage section's impact an object takes, and
//! which parts draw it. See `docs/reach-preview-research/shield.md`.

use crate::tag_files::tag_loader::TagLoader;

use blam_tags::{TagFile, TagStruct};

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::math::random_math::hashed_real;
use crate::objects::object_functions::FunctionValues;
use crate::render_methods::render_method_types::Gen3Texture;
use crate::bitmaps::bitmap_images::Sampler;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use crate::math::function_definitions::NamedFunction;
use blam_tags::bitmap::SamplerKind;

/// `shield_impact` `flags`.
const PROCEDURAL_UV: &str = "use procedural uv generation";
const RENDER_ALWAYS: &str = "render always";
/// Bit 3 of the flags word: `add_effect_object_to_transparency_list` (the
/// 360's 0x82790A40) submits no third person effect shield when it is set
/// (`(*(_WORD *)params & 8) == 0`).
const NOT_THIRD_PERSON: &str = "dont render third person";
/// `render_object_internal`'s gate (0x82790E30): it sets the pass up and
/// draws only when the brightest channel of the edge glow, plasma centre
/// and plasma edge colours passes this.
const SHOWN_COLOR: f32 = 1e-4;
/// The scale `render_object_internal` (the 360's 0x82790E30) puts on the
/// hit colour of a cached impact: `scale_real_rgb_color(.., flt_852145D0)`,
/// 4.0 in the 360 build (REACH-FX-AUDIT's read).
const HIT_COLOR_SCALE: f32 = 4.0;
/// `s_shield_parameters::postprocess`'s floor under a range it divides by.
const SMALLEST: f32 = 1e-4;

/// The vertex stage's two noise maps, which the source names as the pixel
/// stage's but the game binds the oscillation textures to.
pub const OSCILLATION: [&str; 2] = [
    "ReachShieldOscillation_texture1",
    "ReachShieldOscillation_texture2",
];
pub const PLASMA: [&str; 2] = [
    "GlobalTexture_shield_impact_noise_texture1",
    "GlobalTexture_shield_impact_noise_texture2",
];

/// The sampler every gen3 shield pass sets on its noise maps (SH-GAME):
/// wrapped, `_sampler_filter_bilinear` (linear within a level, the nearest
/// level, no blend between levels: D3D11 `MIN_MAG_LINEAR_MIP_POINT`), no
/// LOD clamp, no bias.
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
    filter: BitmapFilterMode::Bilinear,
    mips: [None; 2],
};

/// A shield noise map as the game makes and samples it (SH-GAME): the
/// bitmap's own texture (`read_gen3_bitmap`: its format's texels and its
/// stored levels, never a generated chain; `c_rasterizer_texture_ref::
/// allocate_2d_texture` creates `mipmap count + 1` levels, Ares MCC
/// 0x1806D7DA0, Reach X360 0x826ACBB0, Halo 4 X360 0x83B00698) under
/// [`NOISE_SAMPLER`]. Both renderers take these levels and this sampler
/// from the [`Gen3Texture`]: the GL preview through `upload_image_linear`,
/// the wgpu one through `gen3_texture` / `bound_texture`. Before, the GL
/// preview built the chain with `glGenerateMipmap` and wgpu with
/// `mip_below`, both sampled trilinear: the plasma's `pow(1 − |n1 − n2|,
/// ≤60)` turned the two chains' rounding into whole steps.
pub fn noise_texture(reader: &TagLoader, bitmap: &str, uniform: &str) -> Option<Gen3Texture> {
    let (image, texels, mips) = reader.read_gen3_bitmap(bitmap, 0, SamplerKind::Texture2D)?;
    Some(Gen3Texture::sampled(uniform, image, texels, mips, Some(NOISE_SAMPLER)))
}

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

impl ShieldChannel {
    fn read(root: TagStruct<'_>, name: &str) -> Option<Self> {
        NamedFunction::read(root, name).map(Self)
    }

    /// `eval_string_id`: what `render_object_internal` knows by name, then
    /// the object's own functions.
    pub fn lookup(name: &str, state: &ShieldState<'_>) -> Option<f32> {
        Some(match name {
            "" => return None,
            "recent_shield_damage" => state.recent,
            "current_shield_damage" => state.current,
            "shield_intensity" => state.intensity,
            "render_time" => state.time,
            "event_time" => state.event_time,
            "shield_vitality" if state.vitality.is_some() => state.vitality?,
            other => state
                .values
                .and_then(|values| values.get(other))
                .copied()
                .unwrap_or(0.0),
        })
    }

    /// `eval_scalar_function`'s input and range: time, and a fresh random
    /// number on every call, when none is named.
    fn sample(&self, state: &ShieldState<'_>, salt: u32) -> (f32, f32) {
        self.sample_at(state, salt, state.time)
    }

    /// [`Self::sample`] with `input` for an unnamed input:
    /// `eval_scalar_function` (0x827918E0) hands `eval_string_id` its
    /// caller's value, the render time for every function but the hit's,
    /// which takes the impact's age.
    fn sample_at(&self, state: &ShieldState<'_>, salt: u32, input: f32) -> (f32, f32) {
        let input = Self::lookup(&self.input, state).unwrap_or(input);
        let range =
            Self::lookup(&self.range, state).unwrap_or_else(|| hashed_real(state.time, salt));
        (input, range)
    }

    fn scalar(&self, state: &ShieldState<'_>, salt: u32) -> f32 {
        let (input, range) = self.sample(state, salt);
        self.function.evaluate(input, range)
    }

    fn color(&self, state: &ShieldState<'_>, salt: u32) -> [f32; 3] {
        let (input, range) = self.sample(state, salt);
        let color = self.function.evaluate_color(input, range);
        [color.red, color.green, color.blue]
    }
}

/// What `render_object_internal` reads its functions against.
pub struct ShieldState<'a> {
    /// `state[1]`, the recent impact.
    recent: f32,
    /// `state[2]`, the current impact.
    current: f32,
    /// `state[3]`.
    pub intensity: f32,
    time: f32,
    values: Option<&'a FunctionValues>,
    /// `shield_vitality`, when the caller answers it rather than the object.
    vitality: Option<f32>,
    /// `state[6]`, `event_time`: 0 for the object's own shield
    /// (`render_object_callback` passes 0), the event's age fraction for an
    /// effect's (`render_effect_object_callback`).
    event_time: f32,
}

impl ShieldState<'_> {
    /// The same, with `shield_vitality` read as `vitality` whatever the
    /// object's functions say.
    pub fn with_vitality(self, vitality: f32) -> Self {
        Self {
            vitality: Some(vitality),
            ..self
        }
    }
}

/// A `shield_impact` as `s_shield_parameters::postprocess` leaves it.
#[derive(Debug)]
pub struct ShieldSettings {
    pub procedural: bool,
    render_always: bool,
    /// Not `dont render third person` ([`NOT_THIRD_PERSON`]).
    third_person: bool,
    /// `1 / max(Hit Time, 1e-4)`, as `postprocess` (0x833B17A0) leaves
    /// `+0x164`.
    pub inverse_hit_time: f32,
    hit_color: Option<ShieldChannel>,
    hit_radius: Option<ShieldChannel>,
    recent_intensity: f32,
    current_intensity: f32,
    scroll_speed: f32,
    oscillation_tiling: f32,
    oscillation_scroll: f32,
    pub edge_scales: [f32; 4],
    pub edge_offsets: [f32; 4],
    pub plasma_scales: [f32; 4],
    pub depth_fade_params: [f32; 4],
    /// The procedural pass's single fade, in `depth_constants.w`.
    inverse_depth_fade: f32,
    edge_glow: Option<(ShieldChannel, ShieldChannel)>,
    plasma_center: Option<(ShieldChannel, ShieldChannel)>,
    plasma_edge: Option<(ShieldChannel, ShieldChannel)>,
    extrusion: Option<ShieldChannel>,
    oscillation_amplitude: Option<ShieldChannel>,
    pub textures: Vec<Gen3Texture>,
}

/// The edge radii as `postprocess` turns them into scales and offsets: each
/// `1 - radius`, and the line through outer→0, center→1 and center→1, inner→0.
fn edge_lines(outer: f32, center: f32, inner: f32) -> ([f32; 2], [f32; 2]) {
    let (o, c, i) = (1.0 - outer, 1.0 - center, 1.0 - inner);
    ([1.0 / (c - o), 1.0 / (c - i)], [-o / (c - o), -i / (c - i)])
}

impl ShieldSettings {
    pub fn read(reader: &TagLoader, path: &str) -> Option<Self> {
        let tag = reader.load(path, "shield_impact", *b"shit").ok()?;
        let root = tag.root();
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let flagged = |wanted: &str| has_flag(root, "flags", wanted);
        let ([outer, inner], [outer_offset, inner_offset]) = edge_lines(
            real("Outer Fade Radius"),
            real("Center Radius"),
            real("Inner Fade Radius"),
        );
        let ([plasma_outer, plasma_inner], [plasma_outer_offset, plasma_inner_offset]) = edge_lines(
            real("Plasma Outer Fade Radius"),
            real("Plasma Center Radius"),
            real("Plasma Inner Fade Radius"),
        );
        let tiling = real("Tiling Scale");
        let (edge_sharpness, center_sharpness) = (real("Edge Sharpness"), real("Center Sharpness"));
        let inverse_depth_fade = 1.0 / real("Depth Fade Range").max(SMALLEST);
        let inverse_plasma_fade = 1.0 / real("Plasma Depth Fade Range").max(SMALLEST);
        let pair = |color: &str, intensity: &str| {
            Some((
                ShieldChannel::read(root, color)?,
                ShieldChannel::read(root, intensity)?,
            ))
        };
        let mut textures = Vec::new();
        for (field, uniform) in [
            ("Plasma Noise Texture 0", PLASMA[0]),
            ("Plasma Noise Texture 1", PLASMA[1]),
            ("Oscillation Texture 0", OSCILLATION[0]),
            ("Oscillation Texture 1", OSCILLATION[1]),
        ] {
            let Some(bitmap) = root
                .read_tag_ref_path(field)
                .filter(|bitmap| !bitmap.is_empty())
            else {
                continue;
            };
            if let Some(texture) = noise_texture(reader, &bitmap, uniform) {
                textures.push(texture);
            }
        }
        Some(Self {
            procedural: flagged(PROCEDURAL_UV),
            render_always: flagged(RENDER_ALWAYS),
            third_person: !flagged(NOT_THIRD_PERSON),
            inverse_hit_time: 1.0 / real("Hit Time").max(SMALLEST),
            hit_color: ShieldChannel::read(root, "Hit Color"),
            hit_radius: ShieldChannel::read(root, "Hit Radius"),
            recent_intensity: real("Recent Damage Intensity"),
            current_intensity: real("Current Damage Intensity"),
            scroll_speed: real("Scroll Speed"),
            oscillation_tiling: real("Oscillation Tiling Scale"),
            oscillation_scroll: real("Oscillation Scroll Speed"),
            edge_scales: [outer, inner, plasma_outer, plasma_inner],
            edge_offsets: [
                outer_offset,
                inner_offset,
                plasma_outer_offset,
                plasma_inner_offset,
            ],
            plasma_scales: [
                tiling,
                tiling,
                edge_sharpness - center_sharpness,
                center_sharpness,
            ],
            depth_fade_params: [inverse_depth_fade, inverse_plasma_fade, 0.0, 0.0],
            inverse_depth_fade,
            edge_glow: pair("Edge Glow Color", "Edge Glow Intensity"),
            plasma_center: pair("Plasma Center Color", "Plasma Center Intensity"),
            plasma_edge: pair("Plasma Edge Color", "Plasma Edge Intensity"),
            extrusion: ShieldChannel::read(root, "Extrusion Amount"),
            oscillation_amplitude: ShieldChannel::read(root, "Oscillation Amplitude"),
            textures,
        })
    }

    /// `object_get_active_shield_render_parameters`: shown while the shield
    /// has taken damage, or always if it says so.
    pub fn showing(&self, damage: f32) -> bool {
        damage > 0.0 || self.render_always
    }

    /// The state `render_object_internal` decompresses, at the moment of an
    /// impact of `damage`: recent and current alike.
    pub fn state<'a>(
        &self,
        damage: f32,
        time: f32,
        values: Option<&'a FunctionValues>,
    ) -> ShieldState<'a> {
        let intensity = self.recent_intensity * damage + self.current_intensity * damage;
        ShieldState {
            recent: damage,
            current: damage,
            intensity,
            time,
            values,
            vitality: None,
            event_time: 0.0,
        }
    }

    /// The state an effect's shield part draws with
    /// (`render_effect_object_callback`, 0x82790CC8, calling
    /// `render_object_internal` with 1, 1, 1 and the effect object's age):
    /// recent and current damage 1, so the intensity is the sum of both
    /// damage intensities, vitality 1, and `event_time` the event's `age`
    /// fraction (`effects_submit_cheap_attachments`, 0x82EA9570: the event's
    /// age over its duration).
    pub fn effect_state<'a>(&self, age: f32, time: f32, values: Option<&'a FunctionValues>) -> ShieldState<'a> {
        ShieldState {
            recent: 1.0,
            current: 1.0,
            intensity: self.recent_intensity + self.current_intensity,
            time,
            values,
            vitality: Some(1.0),
            event_time: age,
        }
    }

    /// The hit `render_object_internal` puts at a cached impact (the effect
    /// object's point and age): `impact0_params` the point with the `Hit
    /// Radius` function's value, `impact0_color` the `Hit Color` function's
    /// colour (no intensity) times [`HIT_COLOR_SCALE`] with alpha 1, both
    /// read at `pin(age / Hit Time)` (the unnamed input's value).
    pub fn effect_impact(&self, state: &ShieldState<'_>, age: f32, point: [f32; 3]) -> [(&'static str, [f32; 4]); 2] {
        let at = (age * self.inverse_hit_time).clamp(0.0, 1.0);
        let radius = self.hit_radius.as_ref().map_or(0.0, |channel| {
            let (input, range) = channel.sample_at(state, 9, at);
            channel.function.evaluate(input, range)
        });
        let color = self.hit_color.as_ref().map_or([0.0; 3], |channel| {
            let (input, range) = channel.sample_at(state, 8, at);
            let color = channel.function.evaluate_color(input, range);
            [color.red, color.green, color.blue].map(|channel| channel * HIT_COLOR_SCALE)
        });
        [("impact0_params", [point[0], point[1], point[2], radius]), ("impact0_color", [color[0], color[1], color[2], 1.0])]
    }

    /// Whether an effect may submit this shield third person
    /// ([`NOT_THIRD_PERSON`]).
    pub fn shows_third_person(&self) -> bool {
        self.third_person
    }

    /// Every constant the pass reads, but the depth decode, by uniform.
    /// `center` is the bounding sphere's, where a shield with no hit puts it.
    pub fn values(
        &self,
        state: &ShieldState<'_>,
        center: [f32; 3],
    ) -> ShieldValues {
        let tinted = |pair: &Option<(ShieldChannel, ShieldChannel)>, salt: u32| {
            pair.as_ref().map_or([0.0; 3], |(color, intensity)| {
                let scale = intensity.scalar(state, salt + 1);
                color.color(state, salt).map(|channel| channel * scale)
            })
        };
        let scalar = |channel: &Option<ShieldChannel>, salt: u32| {
            channel
                .as_ref()
                .map_or(0.0, |channel| channel.scalar(state, salt))
        };
        let t = state.time;
        let scroll = t * self.scroll_speed;
        let edge_glow = tinted(&self.edge_glow, 0);
        let plasma = tinted(&self.plasma_center, 2);
        let plasma_edge = tinted(&self.plasma_edge, 4);
        let k = t * self.oscillation_scroll;
        [
            (
                "plasma_offsets",
                [scroll / 12.0, scroll / 13.0, -scroll / 11.0, scroll / 17.0],
            ),
            ("edge_glow", [edge_glow[0], edge_glow[1], edge_glow[2], 1.0]),
            ("plasma_color", [plasma[0], plasma[1], plasma[2], 1.0]),
            (
                "plasma_edge_color",
                [
                    plasma_edge[0] - plasma[0],
                    plasma_edge[1] - plasma[1],
                    plasma_edge[2] - plasma[2],
                    1.0,
                ],
            ),
            ("edge_scales", self.edge_scales),
            ("edge_offsets", self.edge_offsets),
            ("plasma_scales", self.plasma_scales),
            ("depth_fade_params", self.depth_fade_params),
            ("depth_constants", [0.0, 0.0, 0.0, self.inverse_depth_fade]),
            (
                "vertex_params",
                [
                    scalar(&self.extrusion, 6),
                    0.0,
                    scalar(&self.oscillation_amplitude, 7),
                    self.oscillation_tiling,
                ],
            ),
            ("vertex_params2", [k, k, -1.07 * k, 1.08 * k]),
            // No hit: the impact sits at the centre, too small to reach anything.
            (
                "impact0_params",
                [center[0], center[1], center[2], SMALLEST],
            ),
            ("impact0_color", [0.0; 4]),
        ]
    }
}

/// The constants [`ShieldSettings::values`] gives a shield pass, by uniform.
pub type ShieldValues = [(&'static str, [f32; 4]); 13];

/// `render_object_internal`'s draw gate ([`SHOWN_COLOR`]): the brightest
/// channel of the edge glow, the plasma centre and the plasma edge colour
/// (`plasma_edge_color` holds the edge less the centre, so the edge is the
/// two summed back).
pub fn shield_glows(values: &ShieldValues) -> bool {
    let get = |name: &str| values.iter().find(|(known, _)| *known == name).map_or([0.0; 4], |(_, value)| *value);
    let (edge, plasma, edge_less) = (get("edge_glow"), get("plasma_color"), get("plasma_edge_color"));
    let brightest = (0..3).map(|c| edge[c].max(plasma[c]).max(edge_less[c] + plasma[c])).fold(f32::MIN, f32::max);
    brightest > SHOWN_COLOR
}

/// `object_get_active_shield_render_parameters`' choice of `shield_impact`,
/// third person: from the last damage section back, the first that is a
/// shield with something to render and is live at rest (not `starts
/// inactive`). A section with an empty `rendering` takes the model's own
/// override, as `model_postprocess_build_damage_new` fills it.
pub fn shield_impact_path(model: &TagFile) -> Option<String> {
    let root = model.root();
    let info = root.descend("damage info")?;
    if info.read_real("maximum vitality").unwrap_or(0.0) <= 0.0 {
        return None;
    }
    let reference = |holder: TagStruct<'_>, name: &str| {
        holder
            .read_tag_ref_path(name)
            .filter(|path| !path.is_empty())
    };
    let sections = elements(info, "damage sections");
    let chosen = sections.into_iter().rev().find(|section| {
        let starts_inactive = has_flag(*section, "flags", "starts inactive");
        let shield = section
            .read_string_id("shield material name")
            .is_some_and(|name| !name.is_empty());
        let vitality = section.read_real("vitality percentage").unwrap_or(0.0) > 0.0;
        // An empty `rendering` gains an element in postprocess, and so counts.
        let renders = !elements(*section, "rendering").is_empty()
            || reference(root, "shield impact parameter override").is_some();
        shield && vitality && renders && !starts_inactive
    })?;
    match elements(chosen, "rendering").first() {
        Some(rendering) => reference(*rendering, "3rd person impact parameters"),
        None => reference(root, "shield impact parameter override"),
    }
}

/// Whether a part of `material` takes the shield: `render_model_postprocess`
/// leaves flag 0x40 off a part whose material only renders for shields, and
/// off an ordinary part whose material does not refuse them. Decals take it.
pub fn draws_shield(shield_only: bool, never_shield: bool, decal: bool) -> bool {
    shield_only || (!never_shield && !decal)
}


/// A `shield_impact` tag's constants (Halo 3's, ODST's and Reach's alike) and noise, as `render_object_context`
/// submits them.
pub fn read_shield_settings(
    reader: &TagLoader,
    path: &str,
) -> Option<std::sync::Arc<crate::render_methods::render_method_types::Gen3ShieldSettings>> {
    let tag = reader.load(path, "shield_impact", *b"shit").ok()?;
    let root = tag.root();
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let tinted = |color: &str, intensity: &str| {
        let (color, intensity) = (root.read_rgb(color), real(intensity));
        crate::render_methods::render_method_types::Gen3Value::Floats([
            color.red * intensity,
            color.green * intensity,
            color.blue * intensity,
            0.0,
        ])
    };
    let mut values = crate::render_methods::render_method_types::Gen3Values::new();
    let mut set = |name: &str, value: crate::render_methods::render_method_types::Gen3Value| {
        values.insert(name.to_owned(), value);
    };
    set(
        "extrusion_distance",
        crate::render_methods::render_method_types::Gen3Value::Floats([real("Extrusion Distance"); 4]),
    );
    // `render_object_shield_impact`: z is ODST's, for the second noise.
    let secondary = real(
        if has_flag(root, "flags", "use secondary (non-uniform) texture scale") {
            "Secondary texture scale"
        } else {
            "Texture Scale"
        },
    );
    set(
        "texture_quantities",
        crate::render_methods::render_method_types::Gen3Value::Floats([real("Texture Scale"), real("Scroll Speed"), secondary, 0.0]),
    );
    set(
        "shield_impact_edge_fade",
        crate::render_methods::render_method_types::Gen3Value::Floats([real("Edge Fade"); 4]),
    );
    for (uniform, sharpness, scale, threshold) in [
        (
            "plasma1_settings",
            "Plasma Sharpness 1",
            "Plasma Scale 1",
            "Plasma Threshold 1",
        ),
        (
            "plasma2_settings",
            "Plasma Sharpness 2",
            "Plasma Scale 2",
            "Plasma Threshold 2",
        ),
    ] {
        set(
            uniform,
            crate::render_methods::render_method_types::Gen3Value::Floats([real(sharpness), real(scale), real(threshold), 0.0]),
        );
    }
    set(
        "overshield_color1",
        tinted("Overshield Color 1", "Overshield Intensity 1"),
    );
    set(
        "overshield_color2",
        tinted("Overshield Color 2", "Overshield Intensity 2"),
    );
    set(
        "overshield_ambient_color",
        tinted("Overshield Ambient Color", "Overshield Ambient Intensity"),
    );
    set(
        "shield_impact_color1",
        tinted("Impact Color 1", "Impact Intensity 1"),
    );
    set(
        "shield_impact_color2",
        tinted("Impact Color 2", "Impact Intensity 2"),
    );
    set(
        "shield_impact_ambient_color",
        tinted("Impact Ambient Color", "Impact Ambient Intensity 2"),
    );
    let mut textures: Vec<crate::render_methods::render_method_types::Gen3Texture> = Vec::new();
    for (field, uniform) in [
        (
            "Shield Impact Noise Texture 1",
            "shield_impact_noise_texture1",
        ),
        (
            "Shield Impact Noise Texture 2",
            "shield_impact_noise_texture2",
        ),
    ] {
        // A noise texture unset or unreadable leaves its sampler to the
        // placeholder, as other unbound maps are, rather than losing the
        // whole shield. Read as the game makes and samples it
        // (`noise_texture`, SH-GAME): the bitmap's stored levels and texels
        // (the kit's `cloud_1` / `cloud_2`: 256², dxt5, `mipmap count` 8, a
        // whole chain, curve xRGB so sRGB, as Ares'
        // `c_rasterizer_texture_ref::allocate` reads it), wrapped and
        // `_sampler_filter_bilinear` (`render_shield_impact_mesh_part`).
        if let Some(texture) = root
            .read_tag_ref_path(field)
            .filter(|bitmap| !bitmap.is_empty())
            .and_then(|bitmap| noise_texture(reader, &bitmap, uniform))
        {
            textures.push(texture);
        }
    }
    Some(std::sync::Arc::new(crate::render_methods::render_method_types::Gen3ShieldSettings {
        procedural: has_flag(root, "flags", "use procedural uv generation"),
        values,
        textures,
    }))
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
        assert!(
            at(0.35).abs() < 1e-5 && at(1.0).abs() < 1e-5,
            "nothing past either fade"
        );
    }

    #[test]
    fn a_part_takes_the_shield_unless_its_material_refuses() {
        assert!(draws_shield(false, false, false));
        assert!(!draws_shield(false, true, false));
        assert!(draws_shield(true, false, false));
        assert!(!draws_shield(false, false, true));
    }

    /// `render_object_internal`'s gate: nothing shows while every colour
    /// is black; any channel past 1e-4 of the edge glow, the plasma centre,
    /// or the plasma edge (centre plus `plasma_edge_color`) shows. The
    /// control: an edge equal to the centre leaves `plasma_edge_color` 0,
    /// and the centre alone still shows.
    #[test]
    fn a_shield_shows_only_past_its_colour_gate() {
        let values = |edge: [f32; 3], plasma: [f32; 3], edge_less: [f32; 3]| -> ShieldValues {
            let four = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
            let mut out: ShieldValues = [("", [0.0; 4]); 13];
            out[0] = ("edge_glow", four(edge));
            out[1] = ("plasma_color", four(plasma));
            out[2] = ("plasma_edge_color", four(edge_less));
            out
        };
        assert!(!shield_glows(&values([0.0; 3], [0.0; 3], [0.0; 3])), "black");
        assert!(!shield_glows(&values([5e-5, 0.0, 0.0], [0.0; 3], [0.0; 3])), "under the gate");
        assert!(shield_glows(&values([0.0, 0.0, 2e-4], [0.0; 3], [0.0; 3])), "the edge glow");
        assert!(shield_glows(&values([0.0; 3], [0.0; 3], [0.0, 3e-4, 0.0])), "the plasma edge");
        assert!(shield_glows(&values([0.0; 3], [0.5, 0.0, 0.0], [0.0; 3])), "control: the centre alone");
    }

    /// A vitality the caller answers is read over the object's, which is
    /// otherwise what `shield_vitality` reads.
    #[test]
    fn a_given_vitality_answers_over_the_objects_functions() {
        let mut values = FunctionValues::default();
        values.insert("shield_vitality".to_owned(), 0.25);
        let state = ShieldState {
            recent: 0.0,
            current: 0.0,
            intensity: 0.0,
            time: 0.0,
            values: Some(&values),
            vitality: None,
            event_time: 0.0,
        };
        assert_eq!(ShieldChannel::lookup("shield_vitality", &state), Some(0.25));
        let state = state.with_vitality(1.0);
        assert_eq!(ShieldChannel::lookup("shield_vitality", &state), Some(1.0));
        assert_eq!(ShieldChannel::lookup("other", &state), Some(0.0));
    }
}

// Reach's shield impact: the model's `shield_impact` settings. The settings
// and constants it shares with Halo 4 are above.

use std::sync::Arc;


/// A model's shield impact: the settings that pick between explicit shaders
/// 61 (`shield_impact`) and 119 (`shield_impact_procedural_uv`), which the
/// wgpu draw translates (`next::games::reach::object_shield`).
#[derive(Debug)]
pub struct ReachShield {
    pub settings: ShieldSettings,
}

/// The model's shield, if it has one.
pub fn read_reach_shield(reader: &TagLoader, model: &TagFile) -> Option<Arc<ReachShield>> {
    read_reach_shield_at(reader, &shield_impact_path(model)?)
}

/// The `shield_impact` at `path` (an effect's `shit` part names one).
pub fn read_reach_shield_at(reader: &TagLoader, path: &str) -> Option<Arc<ReachShield>> {
    let settings = ShieldSettings::read(reader, path)?;
    Some(Arc::new(ReachShield { settings }))
}
