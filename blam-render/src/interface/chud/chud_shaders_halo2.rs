//! Halo 2's HUD shaders: each widget's `shader`, its template's one pass
//! drawn over the widget's bitmap, and the colors the game hands it.

use std::sync::{Arc, LazyLock};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{Halo2Vertex, PassRequest, PassResult, ShaderFile, ShaderSession};
use blam_sim::interface::chud::chud_layout::Values;
use blam_sim::interface::chud::new_hud_definitions_halo2::SpecialHudType;
use blam_sim::objects::object_functions::{FunctionName, FunctionsAt};
use blam_sim::render::parameter_animation::{AnimationOwner, Dx9Animation};
use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render_methods::material_rules::ConstantPrecision;
use blam_sim::render_methods::render_method_definitions_halo2::passes::reads_frame_copy;
use blam_sim::render_methods::render_method_definitions_halo2::{
    Dx9ParameterValue, Dx9Pass, Dx9PassTexture, H2Extern, H2ExternInputs, H2HudValues, H2ShaderLighting, Halo2Shader, extern_value,
};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::tag_files::Tags;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::{TagKey, TagLoadError};

use super::chud_shader_definitions::{HudPass, Registers};
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::material_build::fault_text;
use crate::render_methods::render_method_submit::MaterialTexture;

/// The kit's folder of generated pixel shaders.
const PIXEL_SHADERS: &str = r"tags\rasterizer\pixel_shaders_dx9";

/// The view's matrix, `c0` to `c3`, of a vertex stage whose vertices are
/// already where they belong.
const PLACED: Registers = &[
    (0, [1.0, 0.0, 0.0, 0.0]),
    (1, [0.0, 1.0, 0.0, 0.0]),
    (2, [0.0, 0.0, 1.0, 0.0]),
    (3, [0.0, 0.0, 0.0, 1.0]),
];

/// The two functions a widget's shader reads its own inputs by.
static HUD_INPUTS: LazyLock<[FunctionName; 2]> = LazyLock::new(|| ["hud_input1", "hud_input2"].map(FunctionName::of));

/// The layers of the shield meter: the shield, then four of overshield.
pub const SHIELD_LAYERS: u8 = 5;
pub(super) const REMEMBERED_SHIELD: &str = "hud_remembered_shield";
pub(super) const DAMAGE_TIMER: &str = "hud_shield_damage_timer";
pub(super) const SIDE_CHANNELS: [[&str; 3]; 2] = [
    ["hud_player_side_red", "hud_player_side_green", "hud_player_side_blue"],
    ["hud_other_side_red", "hud_other_side_green", "hud_other_side_blue"],
];

/// What the preview shows of a player: values the game sets, not the tag.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2HudState {
    /// The player is an Elite and not a Spartan.
    pub elite: bool,
    /// The shield, 1 a full one and up to 5 with an overshield.
    pub shield: f32,
    /// What it was before the last hit; it follows the shield down.
    pub remembered_shield: f32,
    /// Seconds since that hit, held to 1.
    pub damage_timer: f32,
    /// The color of the player's side, then of the other player's.
    pub sides: [[f32; 3]; 2],
}

impl H2HudState {
    pub(super) fn preview(elite: bool, values: &Values) -> Self {
        let value = |name| values.0.get(name).or_else(|| values.1.get(name)).copied();
        let shield = values.get("UNIT shield");
        Self {
            elite,
            shield,
            remembered_shield: value(REMEMBERED_SHIELD).unwrap_or(shield),
            damage_timer: value(DAMAGE_TIMER).unwrap_or(0.0),
            sides: SIDE_CHANNELS.map(|side| side.map(|name| value(name).unwrap_or(0.0).clamp(0.0, 1.0))),
        }
    }

    /// The layers of the shield meter that draw: those the shield, now or
    /// before the hit, reaches above (Sapien `0x86637E`).
    pub fn shield_layers(&self) -> impl Iterator<Item = u8> {
        let reach = self.shield.max(self.remembered_shield);
        (0..SHIELD_LAYERS).filter(move |layer| reach > f32::from(*layer))
    }

    /// The meter's two inputs on `layer`: the larger of the shield now and
    /// before the hit, and the shield now, each as far as that layer goes.
    pub fn shield_inputs(&self, layer: u8) -> [f32; 2] {
        [self.shield.max(self.remembered_shield), self.shield].map(|shield| (shield - f32::from(layer)).clamp(0.0, 1.0))
    }
}

/// `0xRRGGBB` as 0 to 1, without a curve (Sapien `0x5C77D0`).
const fn rgb(color: u32) -> [f32; 3] {
    let [_, red, green, blue] = color.to_be_bytes();
    [red as f32 / 255.0, green as f32 / 255.0, blue as f32 / 255.0]
}

/// `HUD custom color 1` to `4` for one layer of a widget, as the game sets
/// them just before it draws it (Sapien `0x86637E`). `layer` is 0 but for the
/// shield meter ([`H2HudState::shield_layers`]).
///
/// The shield meter reads them as its flash, its gradient's dark end and its
/// light end. Nothing writes the fourth.
pub fn h2_custom_colors(special: SpecialHudType, layer: u8, state: &H2HudState) -> [[f32; 3]; 4] {
    const BLACK: [f32; 3] = [0.0; 3];
    let [own, other] = state.sides;
    match special {
        SpecialHudType::UnitShieldMeter => {
            let flash = if state.remembered_shield > state.shield { [1.0 - state.damage_timer.clamp(0.0, 1.0); 3] } else { BLACK };
            let [dark, light] = match layer {
                0 if state.elite => [rgb(0x45059A), rgb(0x9C46C1)],
                0 => [rgb(0x0055AA), rgb(0x0078F0)],
                1 => [rgb(0xFF0000); 2],
                2 => [rgb(0x00FF00); 2],
                3 => [rgb(0xFFFF00); 2],
                _ => [rgb(0x7F00FF); 2],
            };
            [flash, dark, light, BLACK]
        }
        SpecialHudType::SbPlayerScoreMeter => [own, other, BLACK, BLACK],
        SpecialHudType::SbOtherPlayerScoreMeter => [other, own, BLACK, BLACK],
        SpecialHudType::SbPlayerEmblem | SpecialHudType::TerritoryMeter => [own, BLACK, BLACK, BLACK],
        SpecialHudType::SbOtherPlayerEmblem => [other, BLACK, BLACK, BLACK],
        SpecialHudType::Unspecial | SpecialHudType::MotionSensor => [BLACK; 4],
    }
}

/// Whether a pass reads the scene already drawn behind it (the framebuffer,
/// a copy of the frame, depth, texaccum): a HUD widget that does distorts
/// the game world, which a HUD drawn on its own has none of.
fn reads_scene(pass: &Dx9Pass) -> bool {
    pass.textures.iter().any(|texture| {
        matches!(
            &texture.value,
            Dx9ParameterValue::Extern(name) if name.starts_with("GLOBAL target") || reads_frame_copy(name)
        )
    })
}

/// A Halo 2 widget's shader, drawn as the game draws it: its template's
/// pass's pixel shader (the kit's `rasterizer\pixel_shaders_dx9` source,
/// translated) over the widget's bitmap, with the shader's colors, which
/// it keeps as animated parameters, filled in.
pub struct H2Shading {
    /// The pass, as the HUD draws it.
    pub pass: Arc<HudPass>,
    /// The pass's path, its program's key.
    pub key: String,
    pub blend: Option<Dx9Blend>,
    /// By register, one after another where several bindings fill one.
    constants: Vec<Constant>,
    /// The shader's own bitmaps (a mask, say), each on its sampler slot;
    /// every other slot samples the widget's bitmap.
    pub maps: Arc<[ShaderMap]>,
    /// The game values its animations read besides the widget's own
    /// inputs.
    pub reads: Vec<FunctionName>,
    /// One of its constants runs on the clock.
    pub animated: bool,
    lighting: H2ShaderLighting,
}

/// One of a shader's own bitmaps, on sampler slot `slot`.
pub struct ShaderMap {
    pub slot: u32,
    pub texture: MaterialTexture,
    /// How it is read past its edges, on both axes; `None`: as the widget's
    /// own bitmap.
    pub address: Option<wgpu::AddressMode>,
}

/// The components of a register that one of the pass's parameters fills.
struct Constant {
    register: u32,
    components: [bool; 4],
    source: ConstantSource,
    /// The last animation that gives this parameter a value or a color.
    animation: Option<Dx9Animation>,
}

enum ConstantSource {
    /// The tag's, as the shader reads it.
    Value([f32; 4]),
    Extern(H2Extern),
    /// `global_alpha`: the widget's fade.
    Fade,
}

impl Constant {
    /// The constant `binding` names, of `pass`.
    fn new(pass: &Dx9Pass, register: u32, components: &str, source: &str) -> Self {
        /// What a parameter nothing supplies reads.
        const NONE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
        let stored = |value: [f32; 4]| ConstantSource::Value(ConstantPrecision::Unorm8.pixel_constant(value, false));
        let mut filled = [false; 4];
        for component in components.chars() {
            let at = match component {
                'r' | 'x' => 0,
                'g' | 'y' => 1,
                'b' | 'z' => 2,
                _ => 3,
            };
            filled[at] = true;
        }
        let name = source.trim_start_matches('$');
        let value = pass.parameters.iter().find(|(parameter, _)| parameter == name).map(|(_, value)| value);
        let source = match value {
            _ if name == "global_alpha" => ConstantSource::Fade,
            Some(Dx9ParameterValue::Value(value)) => stored([*value; 4]),
            Some(Dx9ParameterValue::Color([red, green, blue])) => stored([*red, *green, *blue, 1.0]),
            Some(Dx9ParameterValue::Extern(option)) => {
                H2Extern::named(option).map_or(ConstantSource::Value(NONE), ConstantSource::Extern)
            }
            Some(Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Missing) | None => ConstantSource::Value(NONE),
        };
        let animation = if matches!(source, ConstantSource::Value(_)) {
            pass.animations.get(name).and_then(|animations| animations.iter().rfind(|animation| !animation.is_transform())).cloned()
        } else {
            None
        };
        Self { register, components: filled, source, animation }
    }
}

impl H2Shading {
    /// The pass's constants at `seconds`, with what the HUD hands the widget,
    /// the widget's `inputs` as `hud_input1` and `hud_input2` and the game
    /// `values` for the rest it reads.
    pub fn constants(&self, seconds: f64, hud: &H2HudValues, inputs: [f32; 2], game: &Values) -> Vec<(u32, [f32; 4])> {
        let functions: Vec<(FunctionName, f32)> = HUD_INPUTS
            .iter()
            .copied()
            .zip(inputs)
            .chain(self.reads.iter().map(|name| (*name, game.get(name.as_str()))))
            .collect();
        let owner = AnimationOwner::Object { functions: FunctionsAt::fixed(&functions), number: 0.0, interpolators: FunctionsAt::EMPTY };
        let externs = H2ExternInputs {
            view: None,
            light: None,
            shader: self.lighting,
            change_colors: [[1.0; 3]; 4],
            camouflage: 0.0,
            fog: None,
            pass_light: None,
            shadow_fade: 0.0,
            hud: Some(hud),
        };
        let mut constants: Vec<(u32, [f32; 4])> = Vec::with_capacity(self.constants.len());
        for constant in &self.constants {
            let value = match &constant.source {
                ConstantSource::Value(value) => constant.animation.as_ref().map_or(*value, |animation| {
                    ConstantPrecision::Unorm8.pixel_constant(animation.vector(seconds, owner), true)
                }),
                ConstantSource::Extern(which) => which.encode_pixel(extern_value(*which, &externs)),
                ConstantSource::Fade => [hud.fade; 4],
            };
            if constants.last().is_none_or(|(register, _)| *register != constant.register) {
                constants.push((constant.register, [0.0; 4]));
            }
            if let Some((_, row)) = constants.last_mut() {
                for (at, filled) in constant.components.iter().enumerate() {
                    if *filled {
                        row[at] = value[at];
                    }
                }
            }
        }
        constants
    }
}

/// What the shading of one HUD shader is made from. Two of the same make the
/// same shading.
pub struct H2Source {
    path: String,
    shader: Result<Arc<Halo2Shader>, TagLoadError>,
    /// `None` without a shader, or a pass in it.
    pass: Option<PassResult>,
    maps: Vec<OwnMap>,
}

/// A bitmap that the shader names itself, for sampler slot `slot`.
struct OwnMap {
    slot: u32,
    tag: TagKey,
    /// One `Arc` for as long as the bitmap stays as it is.
    header: Arc<BitmapHeader>,
}

/// The path of the bitmap that `texture`'s stage takes from the shader.
fn own_bitmap(texture: &Dx9PassTexture) -> Option<&str> {
    match &texture.value {
        Dx9ParameterValue::Bitmap(path) => Some(path),
        Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Extern(_) | Dx9ParameterValue::Missing => None,
    }
}

impl H2Source {
    pub fn read(tags: &Tags, shaders: &ShaderSession, path: &str) -> Self {
        let shader = tags.runtime::<Halo2Shader>((b"shad", path), &());
        let first = shader.as_ref().ok().and_then(|shader| shader.first_pass());
        let pass = first.map(|pass| shaders.pass(&request(pass)));
        // One that does not load leaves its stage to the widget's bitmap.
        let maps = first
            .into_iter()
            .flat_map(|pass| (0..).zip(&pass.textures))
            .filter_map(|(slot, texture)| {
                let bitmap = (b"bitm", own_bitmap(texture)?);
                let header = tags.noted(tags.runtime::<BitmapHeader>(bitmap, &()))?;
                Some(OwnMap { slot, tag: tags.key(bitmap).ok()?, header })
            })
            .collect();
        Self { path: path.to_owned(), shader, pass, maps }
    }

    pub fn is_same(&self, other: &Self) -> bool {
        let shader = match (&self.shader, &other.shader) {
            (Ok(own), Ok(other)) => Arc::ptr_eq(own, other),
            (Err(own), Err(other)) => own == other,
            (Ok(_), Err(_)) | (Err(_), Ok(_)) => false,
        };
        let pass = match (&self.pass, &other.pass) {
            (Some(Ok(own)), Some(Ok(other))) => Arc::ptr_eq(own, other),
            (Some(Err(own)), Some(Err(other))) => own == other,
            (None, None) => true,
            (Some(_), _) | (None, Some(_)) => false,
        };
        let maps = self.maps.len() == other.maps.len()
            && self.maps.iter().zip(&other.maps).all(|(own, other)| {
                own.slot == other.slot && own.tag == other.tag && Arc::ptr_eq(&own.header, &other.header)
            });
        self.path == other.path && shader && pass && maps
    }

    /// Whether the shader distorts the game world behind the HUD (a scope's
    /// blur): over a plain background that looks like nothing at all, so it
    /// isn't drawn. Its pass alone says so: one whose source can't be drawn
    /// here is still left out, rather than shown as its bitmap.
    pub fn reads_screen(&self) -> bool {
        self.first_pass().is_some_and(reads_scene)
    }

    fn first_pass(&self) -> Option<&Dx9Pass> {
        self.shader.as_ref().ok()?.first_pass()
    }

    /// The shading, its own bitmaps out of `textures`.
    pub fn shading(&self, tags: &Tags, textures: &TextureTable) -> Result<H2Shading, String> {
        let path = &self.path;
        let shader = self.shader.as_ref().map_err(TagLoadError::to_string)?;
        let missing = || match shader.missing.first() {
            Some(line) => format!("{path}: {line}"),
            None => format!("{path}'s template has no pass"),
        };
        let first = shader.first_pass().ok_or_else(missing)?;
        let translated = match &self.pass {
            Some(Ok(translated)) => translated,
            Some(Err(fault)) => return Err(fault_text(fault)),
            None => return Err(missing()),
        };
        let mut constants: Vec<Constant> = translated
            .registers
            .iter()
            .map(|binding| Constant::new(first, binding.register, &binding.components, &binding.source))
            .collect();
        constants.sort_by_key(|constant| constant.register);
        let mut reads: Vec<FunctionName> = constants
            .iter()
            .filter_map(|constant| constant.animation.as_ref())
            .flat_map(|animation| [animation.held_input, animation.range_input])
            .flatten()
            .filter(|name| !name.is_none() && !HUD_INPUTS.contains(name))
            .collect();
        reads.sort_by_key(|name| name.as_str());
        reads.dedup();
        let maps: Vec<_> = translated
            .samplers
            .iter()
            .filter_map(|sampler| {
                let map = self.maps.iter().find(|map| map.slot == sampler.slot)?;
                // Its own sampler is not used: the rasterizer samples every
                // map of a HUD in one way.
                let texture = textures.get(tags, &BitmapUse::Tag(map.tag.clone()), 0, TextureKind::D2, SamplerState::LINEAR_CLAMP)?;
                Some(ShaderMap { slot: map.slot, texture, address: None })
            })
            .collect();
        Ok(H2Shading {
            pass: Arc::new(HudPass::of_placed(translated, PLACED, None)?),
            key: format!("h2:{}", first.path),
            blend: first.blend,
            animated: constants.iter().filter_map(|constant| constant.animation.as_ref()).any(Dx9Animation::moves),
            constants,
            maps: maps.into(),
            reads,
            lighting: shader.lighting,
        })
    }
}

/// What the shader library makes `pass` from. Its vertex shader is the kit's
/// own `screen`, as nearly every one names.
fn request(pass: &Dx9Pass) -> PassRequest {
    let vertex = pass.vertex_shader.replace('/', "\\");
    let vertex = if vertex.is_empty() {
        r"rasterizer\vertex_shaders_dx9\screen".to_owned()
    } else if vertex.contains('\\') {
        vertex
    } else {
        format!(r"rasterizer\vertex_shaders_dx9\{vertex}")
    };
    PassRequest::Halo2 {
        vertex: Halo2Vertex::Translated(ShaderFile::Tag {
            group: *b"vrtx",
            name: vertex,
            field: "geometry classifications dx11[0]/code",
        }),
        file: ShaderFile::Kit(format!("{PIXEL_SHADERS}\\{}", pass.pixel_shader_file())),
        cases: Box::default(),
        alpha_test: pass.alpha_test,
        og_xbox_mip_slots: 0,
        depth_target: false,
    }
}

/// The shading of the Halo 2 HUD shader at `path`, its own bitmaps out of
/// `textures`.
pub fn h2_shading(tags: &Tags, shaders: &ShaderSession, path: &str) -> Result<H2Shading, String> {
    H2Source::read(tags, shaders, path).shading(tags, &TextureTable::new(tags.kit().clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATE: H2HudState =
        H2HudState { elite: false, shield: 5.0, remembered_shield: 5.0, damage_timer: 0.0, sides: [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] };

    fn bytes(color: [f32; 3]) -> [u8; 3] {
        color.map(|channel| (channel * 255.0).round() as u8)
    }

    /// The table of Sapien's widget draw (`0x86637E`): the shield's gradient
    /// by the player's kind, each overshield layer in one color.
    #[test]
    fn the_shield_meters_colors_go_by_layer_and_kind() {
        let layers = |elite: bool| {
            [0, 1, 2, 3, 4].map(|layer| {
                let [flash, dark, light, unused] = h2_custom_colors(SpecialHudType::UnitShieldMeter, layer, &H2HudState { elite, ..STATE });
                assert_eq!([flash, unused], [[0.0; 3]; 2], "layer {layer}");
                [bytes(dark), bytes(light)]
            })
        };
        let over = [[[255, 0, 0]; 2], [[0, 255, 0]; 2], [[255, 255, 0]; 2], [[127, 0, 255]; 2]];
        let [spartan, spartan_over @ ..] = layers(false);
        assert_eq!(spartan, [[0, 0x55, 0xAA], [0, 0x78, 0xF0]]);
        assert_eq!(spartan_over, over);
        let [elite, elite_over @ ..] = layers(true);
        assert_eq!(elite, [[0x45, 0x05, 0x9A], [0x9C, 0x46, 0xC1]]);
        assert_eq!(elite_over, over);
    }

    /// The flash is white fading with the time since the hit, and black while
    /// the shield stands where it stood.
    #[test]
    fn a_shield_meter_flashes_only_after_a_hit() {
        let hit = H2HudState { shield: 0.25, remembered_shield: 1.0, damage_timer: 0.25, ..STATE };
        assert_eq!(h2_custom_colors(SpecialHudType::UnitShieldMeter, 0, &hit)[0], [0.75; 3]);
        assert_eq!(h2_custom_colors(SpecialHudType::UnitShieldMeter, 0, &STATE)[0], [0.0; 3]);
    }

    #[test]
    fn a_shield_layer_draws_while_the_shield_reaches_above_it() {
        let at = |shield: f32, remembered_shield: f32| H2HudState { shield, remembered_shield, ..STATE };
        let layers = |state: H2HudState| state.shield_layers().collect::<Vec<_>>();
        assert!(layers(at(0.0, 0.0)).is_empty());
        assert_eq!(layers(at(1.0, 1.0)), [0]);
        assert_eq!(layers(at(0.0, 1.5)), [0, 1]);
        assert_eq!(layers(at(5.0, 5.0)), [0, 1, 2, 3, 4]);
        assert_eq!(at(1.25, 1.5).shield_inputs(0), [1.0, 1.0]);
        assert_eq!(at(1.25, 1.5).shield_inputs(1), [0.5, 0.25]);
    }

    #[test]
    fn preview_shield_does_not_flash_until_remembered_shield_is_higher() {
        let mut values = Values::default();
        values.0.insert("UNIT shield".into(), 1.25);
        let state = H2HudState::preview(false, &values);
        assert_eq!(state.remembered_shield, 1.25);
        assert_eq!(h2_custom_colors(SpecialHudType::UnitShieldMeter, 1, &state)[0], [0.0; 3]);

        values.0.insert(REMEMBERED_SHIELD.into(), 2.5);
        values.0.insert(DAMAGE_TIMER.into(), 0.5);
        let state = H2HudState::preview(false, &values);
        assert_eq!(state.shield_inputs(2), [0.5, 0.0]);
        assert_eq!(h2_custom_colors(SpecialHudType::UnitShieldMeter, 2, &state)[0], [0.5; 3]);
    }

    #[test]
    fn the_scoreboards_widgets_take_the_sides_colors() {
        let [own, other] = STATE.sides;
        let colors = |special| h2_custom_colors(special, 0, &STATE);
        let none = [0.0; 3];
        assert_eq!(colors(SpecialHudType::SbPlayerScoreMeter), [own, other, none, none]);
        assert_eq!(colors(SpecialHudType::SbOtherPlayerScoreMeter), [other, own, none, none]);
        assert_eq!(colors(SpecialHudType::SbPlayerEmblem), [own, none, none, none]);
        assert_eq!(colors(SpecialHudType::SbOtherPlayerEmblem), [other, none, none, none]);
        assert_eq!(colors(SpecialHudType::TerritoryMeter), [own, none, none, none]);
        assert_eq!(colors(SpecialHudType::MotionSensor), [none; 4]);
        assert_eq!(colors(SpecialHudType::Unspecial), [none; 4]);
    }
}
