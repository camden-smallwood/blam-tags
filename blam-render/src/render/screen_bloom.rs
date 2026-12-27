//! The bloom of Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary, and the
//! texel the exposure is metered from.
//!
//! What is bright in the picture is taken out by the game's curve and reduced
//! twice, four to one each way. The three levels are blurred from the smallest
//! up, each one added to the next finer one times that level's color. The five
//! games run the same passes (`c_screen_postprocess::postprocess_player_view`),
//! each with its kit's own shaders ([`BloomShaders`]); what else differs is in
//! [`BloomRules`]. What moves with the camera is in [`BloomSettings`] and
//! reaches the shaders as constants.
//!
//! Every pass replaces what its target held: none blends. Its texel size is
//! that of its first input (Halo 3 Sapien 0x1408431B0, 0x140842930; Halo 4
//! 0x140C4A960, 0x140C49EC0).

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO3_ADD, HALO3_BLOOM_ADD_ALPHA1, HALO3_BLUR_11_HORIZONTAL, HALO3_DOWNSAMPLE_4X4_BLOCK, HALO3_DOWNSAMPLE_4X4_BLOCK_BLOOM,
    HALO3_DOWNSAMPLE_4X4_BLOCK_BLOOM_LDR, HALO3_DOWNSAMPLE_4X4_GAUSSIAN, HALO3_EXPOSURE_DOWNSAMPLE, HALO3_KERNEL_5, HALO4_ADD, HALO4_ADD_THREE,
    HALO4_BLOOM_ADD_ALPHA1, HALO4_BLOOM_CURVE, HALO4_BLUR_11_HORIZONTAL, HALO4_DOWNSAMPLE_2X2, HALO4_DOWNSAMPLE_4X4_GAUSSIAN,
    HALO4_EXPOSURE_DOWNSAMPLE, HALO4_KERNEL_5, REACH_ADD, REACH_BLOOM_ADD_ALPHA1, REACH_BLUR_11_HORIZONTAL, REACH_COPY, REACH_DOWNSAMPLE_2X2,
    REACH_DOWNSAMPLE_2X2_BLOCK_BLOOM, REACH_DOWNSAMPLE_4X4_GAUSSIAN, REACH_EXPOSURE_DOWNSAMPLE, REACH_KERNEL_5,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::bitmaps::bitmap_images::{ImageTexels, MadeImage, TexelReader};
use blam_sim::render::camera_fx_settings::CameraFxValues;
use blam_sim::render::render_view::View;
use blam_sim::tag_files::Tags;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::StageList;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet, TargetSize, TextureSlot};
use crate::render::render_view_features::FeatureGame;
use crate::render::screen_picture_end::Grading;
use crate::render::screen_postprocess::{ScreenQuad, corner_layout, screen_state, stored_corner_mesh};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::{ShaderPass, named_texture, texture_index};
use crate::sky_atm::atmosphere_fog_halo4::engine_texture;

// ---------------------------------------------------------------------------
// What differs by game

/// One game's bloom.
#[derive(Debug, Clone, Copy)]
pub struct BloomRules {
    pub curve: BloomCurve,
    pub sizes: BloomSizes,
    /// The three colors fall with the size of the picture above 1280 x 720
    /// (`resolution_scale`).
    pub scaled_by_resolution: bool,
}

/// What turns the lit picture into the source of the bloom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomCurve {
    /// `max(i x inherent, i - point)` of the dark target, then of the main one,
    /// and the brighter of both. ODST's shader decodes the dark target its own
    /// way.
    Halo3,
    /// `c x (point x i + inherent)` with `i` the luma of the color `c`.
    Reach,
    /// `c x (point x a + self illumination x ramp(c) + inherent)`: `a` is the
    /// alpha of the color grading tables at `c`, 0 without one.
    Halo4,
}

/// How large the levels are. Every size is worked out from the view's own, never
/// from another level's: `floor(side / divisor + 0.5)`, at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomSizes {
    /// 1/4, 1/16, 1/64. A picture with more lines than `half_step_above` is
    /// halved first, and the levels are 1/8, 1/32 and 1/128.
    Quarters { half_step_above: Option<u32> },
    /// 288 x 180, 72 x 45 and 18 x 11 for a large picture, else as `Quarters`
    /// (0x140B04140).
    Reach,
    /// 1/4, 1/16, 1/64 behind a half-size step.
    Halo4,
}

impl BloomRules {
    pub(crate) const HALO3: Self =
        Self { curve: BloomCurve::Halo3, sizes: BloomSizes::Quarters { half_step_above: Some(1080) }, scaled_by_resolution: false };
    pub(crate) const ODST: Self = Self { sizes: BloomSizes::Quarters { half_step_above: None }, ..Self::HALO3 };
    pub(crate) const REACH: Self = Self { curve: BloomCurve::Reach, sizes: BloomSizes::Reach, scaled_by_resolution: false };
    pub(crate) const HALO4: Self = Self { curve: BloomCurve::Halo4, sizes: BloomSizes::Halo4, scaled_by_resolution: true };
    pub(crate) const H2A: Self = Self { scaled_by_resolution: false, ..Self::HALO4 };

    /// `None`: the game has no bloom of this kind (Halo 2 has its own).
    pub fn of(game: GameId) -> Option<&'static Self> {
        match game {
            GameId::Halo3 => Some(&Self::HALO3),
            GameId::Halo3Odst => Some(&Self::ODST),
            GameId::HaloReach => Some(&Self::REACH),
            GameId::Halo4 => Some(&Self::HALO4),
            GameId::Halo2Amp => Some(&Self::H2A),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

/// The sizes of one view's levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Levels {
    /// Of the half-size step, if the view has one.
    half: Option<[u32; 2]>,
    small: [u32; 2],
    tiny: [u32; 2],
    mini: [u32; 2],
    /// What the exposure is metered from.
    meter: [u32; 2],
    /// Reach's large picture: the curve fills a quarter-size surface, and the
    /// first level is a copy of it.
    fixed: bool,
}

impl Levels {
    /// The size of `target`, which one of the passes reads, in a view of `view`.
    fn size_of(&self, target: TargetRef, view: [u32; 2]) -> [u32; 2] {
        match target {
            HALF_SCRATCH if self.fixed => TargetSize::Divided(4).at(view),
            HALF | HALF_SCRATCH => self.half.unwrap_or(view),
            SMALL | SMALL_SCRATCH => self.small,
            TINY | TINY_SCRATCH => self.tiny,
            MINI | MINI_SCRATCH => self.mini,
            METER => self.meter,
            _ => view,
        }
    }
}

impl BloomSizes {
    fn levels(self, view: [u32; 2]) -> Levels {
        let part = |divisor| TargetSize::Divided(divisor).at(view);
        let quarters = |half, [small, tiny, mini]: [u32; 3]| {
            let mini = part(mini);
            Levels { half, small: part(small), tiny: part(tiny), mini, meter: mini, fixed: false }
        };
        // The meter's taps stand up to 7 of its rows from the middle, and the
        // weights are 0 along the border. In fewer than three rows (a pane of
        // some 160 lines, which the game never draws) all of them would be, so
        // the meter gets a surface of its own then.
        let metered = |levels: Levels| Levels { meter: [levels.mini[0], levels.mini[1].max(3)], ..levels };
        match self {
            Self::Quarters { half_step_above } => match half_step_above {
                Some(lines) if view[1] > lines => metered(quarters(Some(part(2)), [8, 32, 128])),
                Some(_) | None => metered(quarters(None, [4, 16, 64])),
            },
            Self::Reach => {
                const METER: [u32; 2] = [18, 11];
                let [width, height] = view;
                // Sapien 0x140B51F00 takes the union of the orientation and
                // resolution branches at 0x140B040C0 and 0x140B04140.
                let large = if width > height { height > 720 } else { width > 1152 };
                if large {
                    Levels { half: Some(part(2)), small: [288, 180], tiny: [72, 45], mini: METER, meter: METER, fixed: true }
                } else {
                    Levels { meter: METER, ..quarters(Some(part(2)), [4, 16, 64]) }
                }
            }
            Self::Halo4 => metered(quarters(Some(part(2)), [4, 16, 64])),
        }
    }
}

/// `min(1, 921600 / pixels)` for a picture wider than 1280 or higher than 720:
/// Halo 4's bloom keeps its strength when the picture grows.
fn resolution_scale([width, height]: [u32; 2]) -> f32 {
    if width > 1280 || height > 720 { (921_600.0 / (width as f32 * height as f32)).min(1.0) } else { 1.0 }
}

// ---------------------------------------------------------------------------
// What moves with the camera

/// The camera effects' share of one view.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BloomSettings {
    /// The threshold in Halo 3 and ODST, a factor in the later games.
    pub point: f32,
    pub inherent: f32,
    pub intensity: f32,
    pub self_illum: f32,
    /// Of the largest blur, the middle one and the smallest.
    pub colors: [[f32; 3]; 3],
}

impl BloomSettings {
    /// An object of Halo 4 or Halo 2 Anniversary on its own: the bloom of
    /// `environments\solo\m80_delta\m80_cam_fx_global`.
    pub const OBJECT_PREVIEW: Self = Self { point: 0.05, inherent: 0.0, intensity: 3.0, self_illum: 5.0, colors: [[1.0; 3]; 3] };
    /// An object of Reach on its own: `globals\defaults\default` of its kit.
    pub(crate) const REACH_OBJECT: Self =
        Self { point: 0.1, inherent: 0.0, intensity: 0.3, self_illum: 0.0, colors: [[0.0; 3], [0.240_627_5; 3], [1.0; 3]] };

    pub(crate) fn of(values: &CameraFxValues, curve: BloomCurve, stops: f32, boost: f32) -> Self {
        let point = match curve {
            BloomCurve::Halo3 => values.bloom_threshold_at(stops, boost),
            BloomCurve::Reach | BloomCurve::Halo4 => values.bloom_point,
        };
        Self {
            point,
            inherent: values.bloom_inherent,
            intensity: values.bloom_intensity,
            self_illum: values.bloom_self_illum,
            colors: values.bloom_colors,
        }
    }

    /// The color of one level times the intensity and `factor`, as a row.
    fn tint(&self, level: usize, factor: f32) -> [f32; 4] {
        let [r, g, b] = self.colors[level].map(|channel| finite(channel * self.intensity * factor));
        [r, g, b, 1.0]
    }
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// What the bloom of one view needs beside its settings.
#[derive(Clone, Copy)]
pub struct BloomView<'a> {
    pub camera: &'a View,
    pub size: [u32; 2],
    /// Halo 4's light shafts are in [`TargetId::LightShafts`]. The last add of
    /// the bloom takes them in.
    pub shafts: bool,
    /// The second color grading table, laid over the first by its weight.
    pub blend: Option<&'a Grading>,
}

// ---------------------------------------------------------------------------
// The kits' shaders

/// One shader of the chain and what it reads by the kit's names.
#[derive(Debug, Clone, Copy)]
struct KitShader {
    row: EngineShaderId,
    case: u16,
    /// Its textures, in the order of [`Step::draw`]'s inputs. Halo 4's are
    /// declared as `<name>Texture` or `<name>_texture`.
    inputs: &'static [&'static str],
    /// Those of them that are read without a filter.
    unfiltered: &'static [&'static str],
    fixed: Fixed,
}

/// A constant that never moves.
#[derive(Debug, Clone, Copy)]
enum Fixed {
    Nothing,
    /// `intensity_vector`: how bright a color is.
    Luma(&'static str),
    /// The taps of the blur down the picture.
    Kernel(&'static str),
}

const fn shader(row: EngineShaderId, inputs: &'static [&'static str]) -> KitShader {
    KitShader { row, case: 0, inputs, unfiltered: &[], fixed: Fixed::Nothing }
}

/// NTSC weights (Halo 3 Sapien 0x14104BE50, constant 0x1C0000; Reach 0x630000).
const LUMA: [f32; 4] = [0.299, 0.587, 0.114, 0.0];

/// `kernel_5`'s taps down the picture: two offsets in texels and a weight (Halo
/// 3 Sapien 0x14104BD00, ODST 0x1410FB7C0, Halo 4 0x141E079F0). The half texel
/// to the side undoes the one that `blur_11_horizontal` leaves.
const DOWN_TAPS: [[f32; 4]; 5] = [
    [0.5, -4.1, 10.0 / 512.0, 0.0],
    [0.5, -2.3, 120.0 / 512.0, 0.0],
    [0.5, -0.5, 252.0 / 512.0, 0.0],
    [0.5, 1.3, 120.0 / 512.0, 0.0],
    [0.5, 3.1, 10.0 / 512.0, 0.0],
];

/// What takes the bright part out of the picture.
#[derive(Debug, Clone, Copy)]
enum CurveShaders {
    Halo3 { halve: KitShader, dark: KitShader, main: KitShader },
    Reach { halve: KitShader, curve: KitShader, copy: KitShader },
    /// `curve` has a case for each number of color grading tables, and then one
    /// for holograms.
    Halo4 { halve: KitShader, curve: KitShader, add_shafts: KitShader },
}

/// One family's shaders, and what they call the constants of a draw.
#[derive(Debug, Clone, Copy)]
struct BloomShaders {
    pixel_size: &'static str,
    scale: &'static str,
    curve: CurveShaders,
    gaussian: KitShader,
    exposure: KitShader,
    weights: &'static [&'static str],
    across: KitShader,
    down: KitShader,
    /// The add under the largest blur, whose alpha becomes the factor of the
    /// next one.
    add_alpha1: KitShader,
    add: KitShader,
}

impl BloomShaders {
    /// Explicit shaders 39, 48, 67, 49, 35, 11, 34, 66 and 10: Halo 3 Sapien
    /// 0x1408449A0 and 0x140843E40, ODST 0x1408CCA80.
    const HALO3: Self = Self {
        pixel_size: "ps_postprocess_pixel_size",
        scale: "ps_postprocess_scale",
        curve: CurveShaders::Halo3 {
            halve: shader(HALO3_DOWNSAMPLE_4X4_BLOCK, &["source_sampler"]),
            dark: KitShader { fixed: Fixed::Luma("intensity_vector"), ..shader(HALO3_DOWNSAMPLE_4X4_BLOCK_BLOOM, &["dark_source_sampler"]) },
            main: KitShader {
                fixed: Fixed::Luma("intensity_vector"),
                ..shader(HALO3_DOWNSAMPLE_4X4_BLOCK_BLOOM_LDR, &["bloom_sampler", "source_sampler"])
            },
        },
        gaussian: shader(HALO3_DOWNSAMPLE_4X4_GAUSSIAN, &["source_sampler"]),
        exposure: shader(HALO3_EXPOSURE_DOWNSAMPLE, &["source_sampler"]),
        weights: &["weight_sampler"],
        across: shader(HALO3_BLUR_11_HORIZONTAL, &["target_sampler"]),
        down: KitShader { fixed: Fixed::Kernel("kernel"), ..shader(HALO3_KERNEL_5, &["target_sampler"]) },
        add_alpha1: shader(HALO3_BLOOM_ADD_ALPHA1, &["original_sampler", "add_sampler"]),
        add: shader(HALO3_ADD, &["original_sampler", "add_sampler"]),
    };

    /// Explicit shaders 29, 159, 51, 49, 35, 11, 34, 66 and 10: Reach Sapien
    /// 0x140B51F00, 0x140B51140, 0x140B4FE10 and 0x140B50D70.
    const REACH: Self = Self {
        pixel_size: "pixel_size",
        scale: "scale",
        curve: CurveShaders::Reach {
            halve: shader(REACH_DOWNSAMPLE_2X2, &["source_sampler"]),
            curve: KitShader { fixed: Fixed::Luma("intensity_vector"), ..shader(REACH_DOWNSAMPLE_2X2_BLOCK_BLOOM, &["source_sampler"]) },
            copy: shader(REACH_COPY, &["source_sampler"]),
        },
        gaussian: shader(REACH_DOWNSAMPLE_4X4_GAUSSIAN, &["source_sampler"]),
        exposure: shader(REACH_EXPOSURE_DOWNSAMPLE, &["source_sampler"]),
        weights: &["weight_sampler"],
        across: shader(REACH_BLUR_11_HORIZONTAL, &["target_sampler"]),
        down: KitShader { fixed: Fixed::Kernel("kernel"), ..shader(REACH_KERNEL_5, &["target_sampler"]) },
        add_alpha1: shader(REACH_BLOOM_ADD_ALPHA1, &["original_sampler", "add_sampler"]),
        add: shader(REACH_ADD, &["original_sampler", "add_sampler"]),
    };

    /// The same places as Reach's: Halo 4 Sapien 0x140C4C370, 0x140C4B750,
    /// 0x140C4AB40 and 0x140C4B480. The curve is always one that takes the self
    /// illumination from how bright the light is: the switch at 0x14277DE38 (H2A
    /// 0x1427820D4) is read at 0x140C4C780 and written nowhere.
    const HALO4: Self = Self {
        pixel_size: "ps_pixel_size",
        scale: "ps_scale",
        curve: CurveShaders::Halo4 {
            halve: shader(HALO4_DOWNSAMPLE_2X2, &["ps_surface_sampler"]),
            curve: shader(HALO4_BLOOM_CURVE, &["ps_surface_sampler"]),
            // Point, bilinear, point (0x140C4A100, H2A 0x1408BB3B0).
            add_shafts: KitShader {
                unfiltered: &["source_sampler", "add_2_sampler"],
                ..shader(HALO4_ADD_THREE, &["source_sampler", "add_sampler", "add_2_sampler"])
            },
        },
        gaussian: shader(HALO4_DOWNSAMPLE_4X4_GAUSSIAN, &["ps_source_sampler"]),
        exposure: shader(HALO4_EXPOSURE_DOWNSAMPLE, &["ps_source_sampler"]),
        weights: &["ps_weight_sampler", "ps_weight_samplerTexture", "ps_weight_sampler_texture"],
        across: shader(HALO4_BLUR_11_HORIZONTAL, &["source_sampler"]),
        down: KitShader { fixed: Fixed::Kernel("ps_kernel"), ..shader(HALO4_KERNEL_5, &["ps_source_sampler"]) },
        add_alpha1: shader(HALO4_BLOOM_ADD_ALPHA1, &["ps_original_sampler", "ps_add_sampler"]),
        add: shader(HALO4_ADD, &["source_sampler", "add_sampler"]),
    };

    const fn of(curve: BloomCurve) -> &'static Self {
        match curve {
            BloomCurve::Halo3 => &Self::HALO3,
            BloomCurve::Reach => &Self::REACH,
            BloomCurve::Halo4 => &Self::HALO4,
        }
    }
}

/// The two color grading tables of Halo 4's curve.
const GRADING_TABLES: [&str; 2] = ["ps_color_grading_0", "ps_color_grading_1"];
/// The case of [`HALO4_BLOOM_CURVE`] for holograms (0x140C48FF0, H2A
/// 0x140C47620).
const HOLOGRAM_CASE: u16 = 3;
/// Where the ramp of the self illumination starts, and how steep it is.
const SELF_ILLUM_RAMP: [f32; 4] = [1.8, 1.0 / 0.1, 0.0, 0.0];

const BLOOM_PASS: EntryName = EntryName("bloom");

/// One shader on its triangle.
#[derive(Debug, Clone)]
struct Step {
    quad: ScreenQuad,
    inputs: Vec<(TextureSlot, SamplerState)>,
    /// Halo 4's curve: its color grading tables.
    tables: Vec<TextureSlot>,
}

impl Step {
    fn load(
        materials: &MaterialBuild<'_>, sink: &mut SceneSink, shader: KitShader, change: impl FnOnce(ShaderPass) -> ShaderPass,
    ) -> Result<Self, String> {
        let pass = ShaderPass::engine(materials, shader.row, shader.case)?.entry(BLOOM_PASS).layout(corner_layout().id()).state(screen_state());
        let pass = match shader.fixed {
            Fixed::Nothing => pass,
            Fixed::Luma(name) => pass.value(name, UniformValue::Vec4(LUMA)),
            Fixed::Kernel(name) => pass.value(name, UniformValue::Rows(&DOWN_TAPS)),
        };
        let pass = change(pass).build()?;
        let inputs = shader
            .inputs
            .iter()
            .map(|&name| slot_of(&pass, name).map(|slot| (slot, shader.sampler(name))).ok_or_else(|| format!("{}: no texture {name}", shader.row.row().file)))
            .collect::<Result<_, _>>()?;
        let tables = GRADING_TABLES.iter().map_while(|name| slot_of(&pass, name)).collect();
        Ok(Self { quad: ScreenQuad::on(sink, BLOOM_PASS, pass, stored_corner_mesh), inputs, tables })
    }

    /// Fills `to` from `inputs`.
    fn draw(&self, id: StageId, camera: &View, inputs: &[TargetRef], to: TargetRef, mut overrides: DrawOverrides) -> StageDesc {
        debug_assert_eq!(inputs.len(), self.inputs.len(), "{id:?}");
        overrides.textures.extend(
            self.inputs.iter().zip(inputs).map(|(&(slot, sampler), &target)| (None, slot, MaterialTexture::frame(target, sampler))),
        );
        let targets = TargetSet { color: vec![to], ..TargetSet::default() };
        StageDesc { content: Content::Overwrite, ..self.quad.draw(id, camera, targets, inputs, overrides) }
    }
}

impl KitShader {
    fn sampler(&self, input: &str) -> SamplerState {
        if self.unfiltered.contains(&input) { SamplerState::point_clamp() } else { SamplerState::bilinear_clamp() }
    }
}

/// The texture that the kit's source calls `name`.
fn slot_of(pass: &ShaderPass, name: &str) -> Option<TextureSlot> {
    let interface = pass.interface()?;
    let binding = ["", "Texture", "_texture"].iter().find_map(|end| named_texture(interface, &format!("{name}{end}")))?;
    Some(TextureSlot::Index(texture_index(binding)))
}

/// Default bitmap 7 of `rasterizer_globals`, or 0 where the tag has fewer.
const EXPOSURE_WEIGHTS_BITMAP: usize = 7;

/// How much each part of the picture counts for the exposure
/// (`shaders\default_bitmaps\bitmaps\auto_exposure_weight`). The bitmap has its
/// top row first and the level the picture's lowest, and the shader reads both
/// at one place, so the bitmap's rows are turned.
fn weights_image(tags: &Tags) -> Result<MadeImage, String> {
    let globals = tags.tag((b"rasg", r"globals\rasterizer_globals")).map_err(|why| why.to_string())?;
    let defaults = globals.root().elements("default bitmaps");
    let bitmap = defaults
        .get(EXPOSURE_WEIGHTS_BITMAP)
        .or_else(|| defaults.first())
        .and_then(|element| element.reference("default bitmaps"))
        .ok_or(r"globals\rasterizer_globals names no bitmap for the exposure's weights")?;
    let header = tags.runtime::<BitmapHeader>(bitmap, &()).map_err(|why| why.to_string())?;
    Ok(turned_rows(&TexelReader::load(tags, &header, 0, 0).map_err(|why| why.to_string())?))
}

fn turned_rows(texels: &TexelReader) -> MadeImage {
    let [width, height] = texels.size();
    let rgba = (0..height).rev().flat_map(|y| (0..width).flat_map(move |x| texels.rgba8(x, y))).collect();
    MadeImage::flat(width, height, ImageTexels::Linear, rgba)
}

// ---------------------------------------------------------------------------
// The chain

/// What a chain starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomSource {
    /// The lit picture: [`TargetRef::Hdr`], and [`TargetId::Dark`] in Halo 3 and
    /// ODST.
    Picture,
    /// Halo 4's holograms, drawn into this target.
    Holograms(TargetRef),
}

#[derive(Debug)]
enum Curve {
    Halo3 { halve: Step, dark: Step, main: Step },
    Reach { halve: Step, curve: Step, copy: Step },
    /// `curves`: by the number of color grading tables; for holograms only one.
    Halo4 { halve: Step, curves: Vec<Step>, add_shafts: Step },
}

/// A game's bloom: passes made once at load, stages made for each view.
#[derive(Debug)]
pub struct BloomChain {
    rules: &'static BloomRules,
    shaders: &'static BloomShaders,
    from: TargetRef,
    curve: Curve,
    gaussian: Step,
    across: Step,
    down: Step,
    add_alpha1: Step,
    add: Step,
    /// `None`: holograms, or a kit without its shader or its weights.
    exposure: Option<Step>,
}

const HDR: TargetRef = TargetRef::Hdr;
const HALF: TargetRef = TargetRef::Frame(TargetId::BloomHalf);
/// Halo 3: the second halved picture. Reach: the quarter-size curve.
const HALF_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomHalfScratch);
const SMALL: TargetRef = TargetRef::Frame(TargetId::BloomSmall);
const SMALL_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
const TINY: TargetRef = TargetRef::Frame(TargetId::BloomTiny);
const TINY_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomTinyScratch);
const MINI: TargetRef = TargetRef::Frame(TargetId::BloomMini);
const MINI_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomMiniScratch);
const METER: TargetRef = TargetRef::Frame(TargetId::ExposureInput);

impl BloomChain {
    pub(crate) fn small_size(&self, view: [u32; 2]) -> [u32; 2] {
        self.rules.sizes.levels(view).small
    }

    /// `None`, with a note, if the kit lacks one of the shaders. Without the
    /// meter's alone the bloom is drawn all the same.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, rules: &'static BloomRules, source: BloomSource) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let mut chain = match Self::made(rules, source, |shader| Step::load(materials, sink, shader, |pass| pass)) {
            Ok(chain) => chain,
            Err(why) => {
                let what = match source {
                    BloomSource::Picture => "the picture has",
                    BloomSource::Holograms(_) => "the holograms have",
                };
                cx.note(format!("{what} no bloom: {why}"));
                return Ok(None);
            }
        };
        if source == BloomSource::Picture {
            match chain.shaders.exposure_step(cx, materials, sink) {
                Ok(exposure) => chain.exposure = Some(exposure),
                Err(why) => cx.note(format!("the exposure is not metered: {why}")),
            }
        }
        Ok(Some(chain))
    }

    fn made(rules: &'static BloomRules, source: BloomSource, mut step: impl FnMut(KitShader) -> Result<Step, String>) -> Result<Self, String> {
        let shaders = BloomShaders::of(rules.curve);
        let curve = match shaders.curve {
            CurveShaders::Halo3 { halve, dark, main } => Curve::Halo3 { halve: step(halve)?, dark: step(dark)?, main: step(main)? },
            CurveShaders::Reach { halve, curve, copy } => Curve::Reach { halve: step(halve)?, curve: step(curve)?, copy: step(copy)? },
            CurveShaders::Halo4 { halve, curve, add_shafts } => {
                let cases = match source {
                    BloomSource::Picture => 0..HOLOGRAM_CASE,
                    BloomSource::Holograms(_) => HOLOGRAM_CASE..HOLOGRAM_CASE + 1,
                };
                let curves = cases.map(|case| step(KitShader { case, ..curve })).collect::<Result<_, _>>()?;
                Curve::Halo4 { halve: step(halve)?, curves, add_shafts: step(add_shafts)? }
            }
        };
        Ok(Self {
            rules,
            shaders,
            from: match source {
                BloomSource::Picture => HDR,
                BloomSource::Holograms(target) => target,
            },
            curve,
            gaussian: step(shaders.gaussian)?,
            across: step(shaders.across)?,
            down: step(shaders.down)?,
            add_alpha1: step(shaders.add_alpha1)?,
            add: step(shaders.add)?,
            exposure: None,
        })
    }

    pub(crate) fn rebase(&mut self, at: SceneBase) {
        let curve: Vec<&mut Step> = match &mut self.curve {
            Curve::Halo3 { halve, dark, main } => vec![halve, dark, main],
            Curve::Reach { halve, curve, copy } => vec![halve, curve, copy],
            Curve::Halo4 { halve, curves, add_shafts } => [halve, add_shafts].into_iter().chain(curves).collect(),
        };
        let shared = [&mut self.gaussian, &mut self.across, &mut self.down, &mut self.add_alpha1, &mut self.add];
        for step in curve.into_iter().chain(shared).chain(&mut self.exposure) {
            step.quad.rebase(at);
        }
    }

    /// Whether it can tell how bright the picture is.
    pub(crate) fn meters(&self) -> bool {
        self.exposure.is_some()
    }

    /// The levels for a view of `size`.
    pub fn targets(&self, size: [u32; 2], out: &mut Vec<TargetDesc>) {
        let light = wgpu::TextureFormat::Rgba16Float;
        let levels = self.rules.sizes.levels(size);
        if let Some(half) = levels.half {
            match self.rules.curve {
                // Two halved pictures, stored as the ones they come from.
                BloomCurve::Halo3 => out.extend(
                    [TargetId::BloomHalf, TargetId::BloomHalfScratch]
                        .map(|id| TargetDesc::sized(id, wgpu::TextureFormat::Rgba8UnormSrgb, half)),
                ),
                BloomCurve::Reach => {
                    out.push(TargetDesc::sized(TargetId::BloomHalf, light, half));
                    if levels.fixed {
                        out.push(TargetDesc::divided(TargetId::BloomHalfScratch, light, 4));
                    }
                }
                BloomCurve::Halo4 => out.push(TargetDesc::sized(TargetId::BloomHalf, light, half)),
            }
        }
        let mut level = |ids: [TargetId; 2], size| out.extend(ids.map(|id| TargetDesc::sized(id, light, size)));
        level([TargetId::BloomSmall, TargetId::BloomSmallScratch], levels.small);
        level([TargetId::BloomTiny, TargetId::BloomTinyScratch], levels.tiny);
        level([TargetId::BloomMini, TargetId::BloomMiniScratch], levels.mini);
    }

    pub(crate) fn exposure_targets(&self, size: [u32; 2], out: &mut Vec<TargetDesc>) {
        if self.meters() {
            let light = wgpu::TextureFormat::Rgba16Float;
            out.push(TargetDesc::sized(TargetId::ExposureInput, light, self.rules.sizes.levels(size).meter));
            out.push(TargetDesc::sized(TargetId::Exposure, light, [1, 1]));
        }
    }

    /// The constants of a pass that reads `input` first.
    fn constants(&self, view: BloomView<'_>, input: TargetRef, scale: [f32; 4]) -> DrawOverrides {
        let [width, height] = self.rules.sizes.levels(view.size).size_of(input, view.size).map(|side| side.max(1) as f32);
        let row = |name, row| (None, name, OverrideValue::Vec4(row));
        let mut values = vec![
            row(self.shaders.pixel_size, [width.recip(), height.recip(), width, height]),
            row(self.shaders.scale, scale),
        ];
        if self.rules.curve == BloomCurve::Halo4 {
            // The blur across places its taps in the vertex stage.
            values.push(row("vs_texture_size", [width, height, width.recip(), height.recip()]));
        }
        DrawOverrides { values, ..DrawOverrides::default() }
    }

    fn draw(&self, step: &Step, id: StageId, view: BloomView<'_>, inputs: &[TargetRef], to: TargetRef, scale: [f32; 4]) -> StageDesc {
        step.draw(id, view.camera, inputs, to, self.constants(view, inputs.first().copied().unwrap_or(self.from), scale))
    }

    /// Halo 4's curve: 159 by the number of `tables` (0x140C4C370; the scale's
    /// self illumination is a 32nd, as the ramp has no light in its alpha).
    fn halo4_curve(&self, curves: &[Step], view: BloomView<'_>, settings: &BloomSettings, grading: Option<&Grading>) -> Option<StageDesc> {
        let tables: Vec<_> = [grading, view.blend].into_iter().flatten().filter_map(Grading::table).collect();
        let step = curves.get(tables.len()).or(curves.last())?;
        let scale = [finite(settings.point), finite(settings.inherent), finite(settings.self_illum) / 32.0, 1.0];
        let mut overrides = self.constants(view, HALF, scale);
        let [mut weights, mut offsets] = [[[0.0; 4]; 2]; 2];
        for ((table, weight), (scales, offset)) in tables.iter().zip(weights.iter_mut().zip(&mut offsets)) {
            let [r, g, b] = table.scale.map(finite);
            let [x, y, z] = table.offset.map(finite);
            *scales = [r, g, b, finite(*weight)];
            *offset = [x, y, z, 0.0];
        }
        overrides.values.extend([
            (None, "ps_intensity", OverrideValue::Vec4(SELF_ILLUM_RAMP)),
            (None, "ps_color_grading_scale_offset", OverrideValue::Rows(Arc::from(weights))),
            (None, "ps_color_grading_half_texel_offset", OverrideValue::Rows(Arc::from(offsets))),
        ]);
        overrides.textures.extend(step.tables.iter().zip(&tables).map(|(&slot, (table, _))| (None, slot, table.texture.clone())));
        Some(step.draw(StageId::BloomThreshold, view.camera, &[HALF], SMALL_SCRATCH, overrides))
    }

    /// Reads what the chain starts from and leaves the bloom in
    /// [`TargetId::BloomSmall`].
    pub fn stages<G: FeatureGame>(
        &self,
        view: BloomView<'_>,
        settings: &BloomSettings,
        grading: Option<&Grading>,
        slot: G::Slot,
        out: &mut StageList<G>,
    ) {
        self.stages_with_exposure(view, settings, grading, None, slot, out);
    }

    /// `exposure`: the meter's sensitivity, to leave one texel in
    /// [`TargetId::Exposure`]: the logarithm of how bright the picture is.
    pub(crate) fn stages_with_exposure<G: FeatureGame>(
        &self,
        view: BloomView<'_>,
        settings: &BloomSettings,
        grading: Option<&Grading>,
        exposure: Option<f32>,
        slot: G::Slot,
        out: &mut StageList<G>,
    ) {
        let levels = self.rules.sizes.levels(view.size);
        let factor = if self.rules.scaled_by_resolution { resolution_scale(view.size) } else { 1.0 };
        const ONES: [f32; 4] = [1.0; 4];
        /// A `downsample_2x2` of the whole source: times one, from its corner.
        const WHOLE: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
        let mut fill = |step: &Step, id, inputs: &[TargetRef], to, scale| out.push(slot, self.draw(step, id, view, inputs, to, scale));

        // The curve, into the scratch surface of the first level.
        let threshold = [finite(settings.point), finite(settings.inherent), 1.0, 1.0];
        match &self.curve {
            Curve::Halo3 { halve, dark, main } => {
                let mut lit = [TargetRef::Frame(TargetId::Dark), self.from];
                if levels.half.is_some() {
                    for (from, to) in lit.iter_mut().zip([HALF, HALF_SCRATCH]) {
                        fill(halve, StageId::BloomSource, &[*from], to, ONES);
                        *from = to;
                    }
                }
                let [dark_light, main_light] = lit;
                fill(dark, StageId::BloomThreshold, &[dark_light], SMALL, threshold);
                fill(main, StageId::BloomThresholdLdr, &[SMALL, main_light], SMALL_SCRATCH, threshold);
            }
            Curve::Reach { halve, curve, copy } => {
                fill(halve, StageId::BloomSource, &[self.from], HALF, WHOLE);
                if levels.fixed {
                    fill(curve, StageId::BloomThreshold, &[HALF], HALF_SCRATCH, threshold);
                    fill(copy, StageId::BloomSource, &[HALF_SCRATCH], SMALL_SCRATCH, ONES);
                } else {
                    fill(curve, StageId::BloomThreshold, &[HALF], SMALL_SCRATCH, threshold);
                }
            }
            Curve::Halo4 { halve, curves, .. } => {
                fill(halve, StageId::BloomSource, &[self.from], HALF, WHOLE);
                if let Some(stage) = self.halo4_curve(curves, view, settings, grading) {
                    out.push(slot, stage);
                }
            }
        }

        // The mini is metered before its blur. Where the meter has a size of its
        // own, Reach copies the mini into it (0x140B4FE10).
        let mut fill = |step: &Step, id, inputs: &[TargetRef], to, scale| out.push(slot, self.draw(step, id, view, inputs, to, scale));
        fill(&self.gaussian, StageId::BloomDown, &[SMALL_SCRATCH], TINY_SCRATCH, ONES);
        let meter = exposure.zip(self.exposure.as_ref());
        let smallest = if meter.is_some() && levels.meter == levels.mini { METER } else { MINI };
        fill(&self.gaussian, StageId::BloomDown, &[TINY_SCRATCH], smallest, ONES);
        if let Some((sensitivity, meter)) = meter {
            if smallest == MINI {
                match &self.curve {
                    Curve::Reach { copy, .. } => fill(copy, StageId::BloomDown, &[MINI], METER, ONES),
                    Curve::Halo3 { .. } | Curve::Halo4 { .. } => fill(&self.gaussian, StageId::BloomDown, &[TINY_SCRATCH], METER, ONES),
                }
            }
            fill(meter, StageId::Exposure, &[METER], TargetRef::Frame(TargetId::Exposure), [finite(sensitivity), 0.0, 0.0, 0.0]);
        }

        // And up again.
        let [large, medium, fine] = [0, 1, 2].map(|level| settings.tint(level, factor));
        fill(&self.across, StageId::BloomBlurAcross, &[smallest], MINI_SCRATCH, ONES);
        fill(&self.down, StageId::BloomBlurDown, &[MINI_SCRATCH], MINI, large);
        fill(&self.add_alpha1, StageId::BloomAdd, &[TINY_SCRATCH, MINI], TINY, medium);
        fill(&self.across, StageId::BloomBlurAcross, &[TINY], TINY_SCRATCH, ONES);
        fill(&self.down, StageId::BloomBlurDown, &[TINY_SCRATCH], TINY, ONES);
        out.push(slot, self.small_add(view, fine));
        let mut fill = |step: &Step, id, inputs: &[TargetRef], to, scale| out.push(slot, self.draw(step, id, view, inputs, to, scale));
        fill(&self.across, StageId::BloomBlurAcross, &[SMALL], SMALL_SCRATCH, ONES);
        fill(&self.down, StageId::BloomBlurDown, &[SMALL_SCRATCH], SMALL, ONES);
    }

    /// The last add, with the light shafts if the view has them.
    pub(crate) fn small_add(&self, view: BloomView<'_>, tint: [f32; 4]) -> StageDesc {
        match &self.curve {
            Curve::Halo4 { add_shafts, .. } if view.shafts => {
                self.draw(add_shafts, StageId::BloomAdd, view, &[SMALL_SCRATCH, TINY, TargetRef::Frame(TargetId::LightShafts)], SMALL, tint)
            }
            Curve::Halo3 { .. } | Curve::Reach { .. } | Curve::Halo4 { .. } => {
                self.draw(&self.add, StageId::BloomAdd, view, &[SMALL_SCRATCH, TINY], SMALL, tint)
            }
        }
    }

    /// The chain on instances that no scene has.
    #[cfg(test)]
    pub(crate) fn placed(rules: &'static BloomRules, source: BloomSource) -> Self {
        let mut slot = 0;
        let mut step = |shader: KitShader| {
            slot += 1;
            Ok(Step {
                quad: ScreenQuad::placed(slot, BLOOM_PASS),
                inputs: shader.inputs.iter().map(|&name| (TextureSlot::Name(name), shader.sampler(name))).collect(),
                tables: GRADING_TABLES.map(TextureSlot::Name).to_vec(),
            })
        };
        let exposure = step(BloomShaders::of(rules.curve).exposure).ok().filter(|_| source == BloomSource::Picture);
        let chain = Self::made(rules, source, step).expect("a placed step cannot fail");
        Self { exposure, ..chain }
    }
}

impl BloomShaders {
    /// The meter with the kit's weights.
    fn exposure_step(&self, cx: &LoadCx<'_>, materials: &MaterialBuild<'_>, sink: &mut SceneSink) -> Result<Step, String> {
        let weights = materials.textures.made(&Arc::new(weights_image(cx.tags)?), SamplerState::bilinear_clamp());
        let name = engine_texture(materials, self.exposure.row, self.exposure.case, self.weights).map_err(|why| why.to_string())?;
        Step::load(materials, sink, self.exposure, |pass| pass.texture(name, weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::StageKind;
    use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};
    use blam_shade::shader_library::{PassRequest, ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render_methods::shader_files::TagShaderFiles;
    use blam_sim::tag_files::test_kits;

    const GAMES: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn rules(game: GameId) -> &'static BloomRules {
        BloomRules::of(game).expect("a game with a bloom")
    }

    fn reads(stage: &StageDesc) -> Vec<TargetRef> {
        stage.reads.iter().map(|(target, _)| *target).collect()
    }

    fn overrides(stage: &StageDesc) -> &DrawOverrides {
        let StageKind::Draw(draw) = &stage.kind else { panic!("{:?}: a shader of the kit", stage.id) };
        draw.overrides.as_deref().expect("its constants")
    }

    fn row(stage: &StageDesc, name: &str) -> [f32; 4] {
        match overrides(stage).values.iter().find(|(_, known, _)| *known == name) {
            Some((_, _, OverrideValue::Vec4(row))) => *row,
            other => panic!("{:?} {name}: {other:?}", stage.id),
        }
    }

    /// Sapien's sizes: to the nearest whole, and the half step of Halo 3 only,
    /// from 1,081 lines on.
    #[test]
    fn the_levels_have_the_games_sizes() {
        let sizes = |game: GameId, view| {
            let levels = rules(game).sizes.levels(view);
            (levels.half, [levels.small, levels.tiny, levels.mini])
        };
        let full_hd = [[480, 270], [120, 68], [30, 17]];
        assert_eq!(sizes(GameId::Halo3, [1920, 1080]), (None, full_hd));
        assert_eq!(sizes(GameId::Halo3Odst, [1920, 1080]), (None, full_hd));
        assert_eq!(sizes(GameId::Halo3, [1920, 1081]), (Some([960, 541]), [[240, 135], [60, 34], [15, 8]]));
        assert_eq!(sizes(GameId::Halo3, [2460, 1568]), (Some([1230, 784]), [[308, 196], [77, 49], [19, 12]]));
        assert_eq!(sizes(GameId::Halo3Odst, [2460, 1568]), (None, [[615, 392], [154, 98], [38, 25]]));
        assert_eq!(sizes(GameId::Halo3, [300, 300]), (None, [[75, 75], [19, 19], [5, 5]]));
        assert_eq!(sizes(GameId::Halo4, [1920, 1080]), (Some([960, 540]), full_hd));
        assert_eq!(sizes(GameId::Halo3, [1, 1]), (None, [[1, 1]; 3]));
    }

    /// The orientation decides which axis is compared against its boundary.
    #[test]
    fn reach_has_fixed_sizes_for_a_large_picture() {
        let levels = |view| rules(GameId::HaloReach).sizes.levels(view);
        assert!(!levels([1920, 720]).fixed);
        assert!(levels([1920, 721]).fixed);
        assert!(!levels([1152, 2112]).fixed);
        assert!(levels([1153, 2112]).fixed);
        assert!(!levels([1152, 1152]).fixed);
        assert!(levels([1153, 1153]).fixed);
        assert_eq!([levels([3840, 2160]).small, levels([3840, 2160]).tiny, levels([3840, 2160]).mini], [[288, 180], [72, 45], [18, 11]]);
        for view in [[300, 300], [3840, 2160]] {
            assert_eq!(levels(view).meter, [18, 11]);
        }
    }


    /// What the blur leaves is as bright as what it read.
    #[test]
    fn the_taps_of_a_blur_keep_the_light() {
        assert_eq!(DOWN_TAPS.iter().map(|[_, _, weight, _]| weight).sum::<f32>(), 1.0);
    }

    fn list<G: FeatureGame>(game: GameId, size: [u32; 2], settings: &BloomSettings, slot: G::Slot) -> (Vec<StageDesc>, Vec<TargetDesc>) {
        let chain = BloomChain::placed(rules(game), BloomSource::Picture);
        let (mut targets, mut stages) = (Vec::new(), StageList::<G>::new());
        chain.targets(size, &mut targets);
        chain.exposure_targets(size, &mut targets);
        let camera = View::default();
        let view = BloomView { camera: &camera, size, shafts: false, blend: None };
        chain.stages_with_exposure(view, settings, None, Some(0.4), slot, &mut stages);
        (stages.finish(), targets)
    }

    #[test]
    fn reach_meters_its_unblurred_mini_at_eighteen_by_eleven() {
        use crate::render::render_frame_slots::ReachSlot;
        let settings = BloomSettings::REACH_OBJECT;
        for (size, source) in [([640, 480], MINI), ([1152, 704], TINY_SCRATCH), ([1920, 1080], TINY_SCRATCH)] {
            let (stages, targets) = list::<ReachGame>(GameId::HaloReach, size, &settings, ReachSlot::Bloom);
            let at = stages.iter().position(|stage| stage.id == StageId::Exposure).expect("meter");
            assert_eq!(reads(&stages[at]), [METER]);
            assert_eq!(row(&stages[at], "scale")[0], 0.4);
            assert_eq!(stages[at - 1].targets.color, [METER]);
            assert_eq!(reads(&stages[at - 1]), [source]);
            assert_eq!(stages[at + 1].id, StageId::BloomBlurAcross);
            let meter = targets.iter().find(|target| target.id == TargetId::ExposureInput).expect("meter source");
            assert_eq!(meter.size.at(size), [18, 11]);
        }
        let chain = BloomChain::placed(rules(GameId::HaloReach), BloomSource::Picture);
        let mut object = StageList::<ReachGame>::new();
        let mut targets = Vec::new();
        chain.targets([640, 480], &mut targets);
        let camera = View::default();
        chain.stages(BloomView { camera: &camera, size: [640, 480], shafts: false, blend: None }, &settings, None, ReachSlot::Bloom, &mut object);
        assert!(object.finish().iter().all(|stage| stage.id != StageId::Exposure && !stage.targets.color.contains(&METER)));
        assert!(targets.iter().all(|target| !matches!(target.id, TargetId::Exposure | TargetId::ExposureInput)));
    }

    /// The weights along the meter's border are 0, so it never has only border
    /// rows.
    #[test]
    fn a_low_pane_is_still_metered() {
        for game in GAMES {
            for size in [[640, 16], [640, 140], [640, 480]] {
                assert!(rules(game).sizes.levels(size).meter[1] >= 3, "{game:?} {size:?}");
            }
        }
    }

    /// Every stage reads what an earlier one wrote, never the target it writes,
    /// and has the texel size of its first input.
    #[test]
    fn a_chain_hangs_together() {
        use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
        let settings = BloomSettings::OBJECT_PREVIEW;
        for size in [[640, 100], [640, 480], [2460, 1568], [3840, 2160]] {
            for (game, (stages, targets)) in [
                (GameId::Halo3, list::<Halo3Game>(GameId::Halo3, size, &settings, Halo3Slot::Bloom)),
                (GameId::Halo3Odst, list::<Halo3Game>(GameId::Halo3Odst, size, &settings, Halo3Slot::Bloom)),
                (GameId::HaloReach, list::<ReachGame>(GameId::HaloReach, size, &settings, ReachSlot::Bloom)),
                (GameId::Halo4, list::<Halo4Game>(GameId::Halo4, size, &settings, Halo4Slot::Bloom)),
                (GameId::Halo2Amp, list::<Halo4Game>(GameId::Halo2Amp, size, &settings, Halo4Slot::Bloom)),
            ] {
                let pixel_size = BloomShaders::of(rules(game).curve).pixel_size;
                let sized = |target: TargetRef| {
                    let own = targets.iter().find(|desc| target == TargetRef::Frame(desc.id));
                    own.map_or(size, |desc| desc.size.at(size))
                };
                let mut written = vec![HDR, TargetRef::Frame(TargetId::Dark)];
                for stage in &stages {
                    let to = stage.targets.color[0];
                    let from = reads(stage);
                    assert!(from.iter().all(|input| written.contains(input) && *input != to), "{game:?} {size:?}: {to:?}");
                    assert!(targets.iter().any(|desc| to == TargetRef::Frame(desc.id)), "{game:?} {size:?}: {to:?} is declared");
                    let [width, height] = sized(from[0]).map(|side| side as f32);
                    assert_eq!(row(stage, pixel_size), [width.recip(), height.recip(), width, height], "{game:?} {size:?}: {to:?}");
                    let bound: Vec<_> = overrides(stage).textures.iter().map(|(_, _, texture)| texture.frame_target()).collect();
                    assert_eq!(bound, from.iter().copied().map(Some).collect::<Vec<_>>());
                    written.push(to);
                }
                assert!(written.contains(&SMALL) && written.contains(&TargetRef::Frame(TargetId::Exposure)));
            }
        }
    }

    /// Settings that move are constants: the passes of two views are the same.
    #[test]
    fn a_moving_setting_changes_no_shader() {
        let chain = BloomChain::placed(rules(GameId::Halo4), BloomSource::Picture);
        let passes = |settings: &BloomSettings| {
            let mut stages = StageList::<Halo4Game>::new();
            let camera = View::default();
            let view = BloomView { camera: &camera, size: [800, 600], shafts: false, blend: None };
            chain.stages(view, settings, None, crate::render::render_frame_slots::Halo4Slot::Bloom, &mut stages);
            let drawn = |stage: &StageDesc| {
                let visible = stage.view.as_ref().and_then(|view| view.visible.as_ref()).map(|visible| visible.instances.clone());
                format!("{:?} {:?} {visible:?}", stage.id, stage.targets)
            };
            stages.finish().iter().map(drawn).collect::<Vec<_>>()
        };
        assert_eq!(passes(&BloomSettings::OBJECT_PREVIEW), passes(&BloomSettings { intensity: 0.5, point: 2.0, ..BloomSettings::OBJECT_PREVIEW }));
    }

    #[test]
    fn halo4s_bloom_keeps_its_strength_in_a_larger_picture() {
        assert_eq!(resolution_scale([1280, 720]), 1.0);
        assert_eq!(resolution_scale([2560, 1440]), 0.25);
        assert_eq!(resolution_scale([1300, 100]), 1.0);
    }

    /// Every shader of `rules`' chain, with the constants a draw gives it.
    fn shaders(rules: &BloomRules) -> Vec<(KitShader, Vec<&'static str>)> {
        let BloomShaders { pixel_size, scale, curve, gaussian, exposure, across, down, add_alpha1, add, .. } = *BloomShaders::of(rules.curve);
        let mut all: Vec<_> = match curve {
            CurveShaders::Halo3 { halve, dark, main } => vec![(halve, vec![pixel_size]), (dark, vec![pixel_size, scale]), (main, vec![pixel_size, scale])],
            CurveShaders::Reach { halve, curve, copy } => vec![(halve, vec![pixel_size, scale]), (curve, vec![scale]), (copy, vec![scale])],
            CurveShaders::Halo4 { halve, curve, add_shafts } => {
                let tables = ["ps_color_grading_scale_offset", "ps_color_grading_half_texel_offset"];
                let mut all = vec![(halve, vec![scale]), (add_shafts, vec![scale])];
                all.extend((0..=HOLOGRAM_CASE).map(|case| {
                    let mut names = vec![scale];
                    if case < HOLOGRAM_CASE {
                        names.push("ps_intensity");
                    }
                    if (1..HOLOGRAM_CASE).contains(&case) {
                        names.extend(tables);
                    }
                    (KitShader { case, ..curve }, names)
                }));
                all
            }
        };
        let blur = if rules.curve == BloomCurve::Halo4 { "vs_texture_size" } else { pixel_size };
        all.extend([
            (gaussian, vec![pixel_size]), (exposure, vec![scale]), (across, vec![blur]), (down, vec![pixel_size, scale]),
            (add_alpha1, vec![scale]), (add, vec![scale]),
        ]);
        all
    }

    /// Every kit's shaders translate and declare what the chain gives them.
    #[test]
    fn the_kits_shaders_name_what_the_chain_sets() {
        let library = ShaderLibrary::new(ShaderLibraryConfig::default());
        for game in GAMES {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let session = library.session(TagShaderFiles::new(&tags));
            let weights = BloomShaders::of(rules(game).curve).weights;
            for (shader, names) in shaders(rules(game)) {
                let what = format!("{game:?} {} {}", shader.row.row().file, shader.case);
                let pass = session.pass(&PassRequest::Engine { shader: shader.row, case: shader.case }).unwrap_or_else(|fault| panic!("{what}: {fault:?}"));
                let member = |name: &str| pass.interface.members().any(|(_, member)| member.name == name);
                let texture = |name: &str| ["", "Texture", "_texture"].iter().any(|end| named_texture(&pass.interface, &format!("{name}{end}")).is_some());
                let fixed = match shader.fixed {
                    Fixed::Nothing => None,
                    Fixed::Luma(name) | Fixed::Kernel(name) => Some(name),
                };
                for name in names.into_iter().chain(fixed) {
                    // Halo 2 Anniversary's text samples by the scale alone.
                    let declared = game != GameId::Halo2Amp || name != "ps_color_grading_half_texel_offset";
                    assert_eq!(member(name), declared, "{what}: constant {name}");
                }
                assert!(shader.inputs.iter().all(|name| texture(name)), "{what}: {:?}", shader.inputs);
                if shader.row == BloomShaders::of(rules(game).curve).exposure.row {
                    assert!(weights.iter().any(|name| named_texture(&pass.interface, name).is_some()), "{what}: no weights");
                }
                if shader.row == HALO4_BLOOM_CURVE && shader.case < HOLOGRAM_CASE {
                    // The technique's number of tables is a constant that the
                    // game's compiler leaves the other reads out by. Ours keeps
                    // them behind that constant, declared and never reached.
                    let tables = GRADING_TABLES.iter().take_while(|name| texture(name)).count();
                    assert!(tables >= usize::from(shader.case), "{what}: {tables} color grading tables");
                }
            }
        }
    }

    /// The kits' weights count the lower part of the picture more, and the
    /// lower part is the first rows of the level.
    #[test]
    fn the_exposure_weighs_the_lower_part_of_the_picture_more() {
        for game in GAMES {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let weights = weights_image(&tags).unwrap_or_else(|why| panic!("{game:?}: {why}"));
            assert_eq!([weights.width, weights.height], [18, 10], "{game:?}");
            let rows: Vec<u32> = weights.levels[0].chunks(18 * 4).map(|row| row.as_chunks::<4>().0.iter().map(|texel| u32::from(texel[1])).sum()).collect();
            let (lower, upper) = (rows[..5].iter().sum::<u32>(), rows[5..].iter().sum::<u32>());
            assert!(lower > upper, "{game:?}: {lower} against {upper}");
            assert_eq!([rows[0], rows[9]], [0; 2], "{game:?}: the border counts nothing");
        }
    }

    /// With `BLAM_TEST_H4EK`: an object alone blooms as
    /// `m80_cam_fx_global` says.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "compare against the kit's camera effects")]
    fn the_object_preview_bloom_is_m80s() {
        let Some(tags) = blam_tags::test_kits::game_kit_tags(GameId::Halo4) else { return };
        let file = tags.join("environments/solo/m80_delta/m80_cam_fx_global.camera_fx_settings");
        if !file.exists() {
            blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(GameId::Halo4).unwrap_or_default(), &file);
            return;
        }
        let tag = blam_tags::TagFile::read(&file).expect("m80's camera effects read");
        let root = tag.root();
        let real = |holder: &str, field: &str| {
            root.descend(holder).and_then(|holder| holder.read_real(field)).unwrap_or_else(|| panic!("{holder}: {field}"))
        };
        let color = |holder: &str, field: &str| match root.descend(holder).and_then(|holder| holder.field(field)).and_then(|field| field.value()) {
            Some(blam_tags::TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue],
            _ => panic!("{holder}: {field} is no color"),
        };
        let tagged = BloomSettings {
            point: real("bloom_highlight", "highlight bloom"),
            inherent: real("bloom_inherent", "inherent bloom"),
            intensity: real("bloom_intensity", "bloom intensity"),
            self_illum: real("bloom_self_illum", "self-illum bloom bloom"),
            colors: [
                color("bloom_large_color", "large color"),
                color("bloom_medium_color", "medium color"),
                color("bloom_small_color", "small color"),
            ],
        };
        assert_eq!(tagged, BloomSettings::OBJECT_PREVIEW);
    }
}
