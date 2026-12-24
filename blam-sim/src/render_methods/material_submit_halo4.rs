//! What Halo 4 and Halo 2 Anniversary set at a draw on top of a material's
//! bake: the registers its functions move, run again on the object's functions
//! and the clock, a hologram's light rig, and which passes the material's own
//! flags take it out of.
//!
//! [`H4Submit`] is a part of the finished material
//! ([`FinishedMaterial::submit`](crate::render_methods::render_method_forms::FinishedMaterial::submit)).
//! Function names are sorted out when it is made, and only the registers a
//! function moves are listed, so a draw reads no name and works out nothing
//! that stands still.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use blam_tags::material::{
    BakedFunction, BakedMaterial, BakedTexture, FunctionContext, FunctionInput, FunctionInputs, MaterialOutputModifier,
    PIXEL_REGISTERS, TEXTURE_TRANSFORM_REGISTERS, VERTEX_REGISTERS, evaluate_function_output, postprocess_flags,
};
use blam_tags::render_method::{AlphaBlendMode, GlobalSortLayer};
use blam_tags::{TagKey, TagLoadError};

use crate::objects::object_functions::names::FunctionName;
use crate::render::parameter_animation::{AnimationOwner, MaterialContext};
use crate::render_methods::material_halo4::{explicit_shader_path, h4_blend};
use crate::render_methods::material_rules::MaterialRules;
use crate::render_methods::render_method_forms::{FinishedMaterial, IDENTITY_TRANSFORM, MethodPlace};
use crate::tag_files::Tags;

/// `e_material_extern`s 35 to 41: a hologram's key, fill and rim light
/// directions (odd) and the scalars beside them (even).
const HOLOGRAM_EXTERNS: std::ops::RangeInclusive<u8> = 35..=41;

/// The two dynamic environment externs share the draw's BSP and image.
/// The loose-tag bake emits the first for `bitmap_flags::DYNAMIC_CUBEMAP`.
const DYNAMIC_CUBEMAP_EXTERNS: std::ops::RangeInclusive<u8> = 26..=27;

/// `SetAlphaBlendShaderConstants` (X360 0x82BC890C) with no atmosphere:
/// `(0, 1, z, w)`. z is 1 under `multiply`, `double_multiply` and
/// `multiply_add`; w is −1 under `alpha_blend` and
/// `alpha_blend_additive_transparent`. Alpha-clipped shaders
/// (`srf_char_hair`) clip below near-white under w = 1 and above it under
/// w = −1, so one material's opaque and blended halves meet.
pub fn blend_constant(state_mode: AlphaBlendMode) -> [f32; 4] {
    blend_constant_in_view(state_mode, false)
}

/// `c_rasterizer_states::set_alpha_blend_mode` (MCC halo4_tag_test
/// `0x1408576D0`): from `(0, 1, 0, 1)` (`0x141966530`), with the player
/// view's fog on (`submit_default_atmosphere`'s parameters `+384`,
/// `atmosphere`) x is 1 under `additive`, `multiply`, `alpha_blend`,
/// `double_multiply`, `pre_multiplied_alpha`, `maximum`, `multiply_add`,
/// `add_src_times_dstalpha`, `add_src_times_srcalpha`, `inv_alpha_blend`,
/// `alpha_blend_constant`, `minimum` and `alpha_blend_additive_transparent`,
/// and y 0 under `additive`, `add_src_times_srcalpha` and
/// `alpha_blend_additive_transparent` (an additive draw adds no inscatter:
/// the single-pass and particle VS scale theirs by y). z and w as
/// [`blend_constant`]. Written to the VS's and the PS's constant (ids
/// `0x1A0000`, `0x210008`).
pub fn blend_constant_in_view(state_mode: AlphaBlendMode, atmosphere: bool) -> [f32; 4] {
    use AlphaBlendMode as Mode;
    let (x, y) = if atmosphere {
        match state_mode {
            Mode::Additive | Mode::AddSrcTimesSrcAlpha | Mode::AlphaBlendAdditiveTransparent => (1.0, 0.0),
            Mode::Multiply
            | Mode::AlphaBlend
            | Mode::DoubleMultiply
            | Mode::PreMultipliedAlpha
            | Mode::Maximum
            | Mode::MultiplyAdd
            | Mode::AddSrcTimesDstAlpha
            | Mode::InvAlphaBlend
            | Mode::AlphaBlendConstant
            | Mode::Minimum => (1.0, 1.0),
            _ => (0.0, 1.0),
        }
    } else {
        (0.0, 1.0)
    };
    let z = if matches!(state_mode, Mode::Multiply | Mode::DoubleMultiply | Mode::MultiplyAdd) {
        1.0
    } else {
        0.0
    };
    let w = if matches!(state_mode, Mode::AlphaBlend | Mode::AlphaBlendAdditiveTransparent) {
        -1.0
    } else {
        1.0
    };
    [x, y, z, w]
}

/// `ps_material_object_parameters` for an object's change colors
/// (`MaterialSubmitData`, X360 0x82A886D0, MCC 0x1408CA2F0): the first
/// `count` colors as packed to 8 bits (`real_rgb_color_to_pixel32` truncates,
/// `sub_14041AE10` divides by 255) with w = 1, then white with w = 0 (MCC
/// leaves that w unwritten; the X360 build writes 0). Hologram bipeds take a
/// node matrix here instead (`setup_object_shader_parameters`, X360
/// 0x839D6580), which none of their shaders read; that is not built.
pub fn object_parameters(colors: [[f32; 3]; 4], count: u8) -> Vec<[f32; 4]> {
    let byte = |channel: f32| (channel.clamp(0.0, 1.0) * 255.0) as u8 as f32 / 255.0;
    (0..4)
        .map(
            |index| match colors.get(index).filter(|_| index < usize::from(count)) {
                Some(color) => [byte(color[0]), byte(color[1]), byte(color[2]), 1.0],
                None => [1.0, 1.0, 1.0, 0.0],
            },
        )
        .collect()
}

/// A Halo 4 or Halo 2 Anniversary material's submit constants: what its bake
/// left in the registers, and the functions that run over them.
///
/// A register goes by its number, which says its bank as well:
/// `ps_material_shader_transforms[0..12]` by sampler, `user_parameter_160` to
/// `_183`, `user_vertex_parameter_240` to `_247`.
#[derive(Debug, Clone, PartialEq)]
pub struct H4Submit {
    baked: BakedMaterial,
    /// The names of the bake's functions, in the bake's order.
    inputs: Box<[FunctionInputs<FunctionName>]>,
    /// By register, each once.
    moved: Box<[MovedRegister]>,
    /// For a hologram, which kind.
    hologram: Option<HologramKind>,
    /// The material's `sort offset`: how much farther its transparent parts
    /// sort (`GetMaterialTransparentSortOffset`, X360 0x82A7AA78, which
    /// `render_object_mesh_parts` hands `add_transparent_mesh_part`).
    sort_offset: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MovedRegister {
    register: u8,
    /// The places in the bake's functions of those that write a lane of it, in
    /// their order: a later one writes over an earlier one.
    functions: Box<[u16]>,
}

/// A register that a material's functions move, and what moves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovingRegister {
    pub register: u16,
    /// Follows a function of the drawn object, so two objects can differ.
    pub follows_object: bool,
    /// Follows `unique_id`, so two copies can differ.
    pub follows_copy: bool,
    /// Changes with the clock where an object stands behind the draw.
    pub on_object: bool,
    /// The same where none does: every name but an interpolator's is the clock
    /// there.
    pub on_level: bool,
}

/// Which hologram a material draws as (`shader_flags`' `IS_HOLOGRAM` and
/// `IS_BLENDED_HOLOGRAM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HologramKind {
    /// Drawn through `RenderHolograms`, its pass 0 unclipped.
    Plain,
    /// Drawn again in the blend pass, and clipped below full alpha in pass 0.
    Blended,
}

/// One of `rasterizer_globals`' explicit shaders that is a `material`, which
/// draws a screen pass.
#[derive(Debug, Clone)]
pub struct H4ScreenMaterial {
    pub key: TagKey,
    pub material: Arc<FinishedMaterial>,
}

impl H4ScreenMaterial {
    /// Explicit shader `index`.
    pub fn load(tags: &Tags, index: usize) -> Result<Self, String> {
        let load = |path: &str| -> Result<Self, TagLoadError> {
            let key = tags.key((b"mat ", path))?;
            let material = tags.runtime::<FinishedMaterial>(&key, &MethodPlace::Tag)?;
            Ok(Self { key, material })
        };
        load(&explicit_shader_path(tags, index, "explicit pixel shader")?).map_err(|error| error.to_string())
    }
}

/// What a hologram's picture goes through (`RenderHolograms`, X360
/// 0x829B63C8): explicit shader 22, `globals\materials\final_combine_hologram`,
/// onto its own surface, then 24, `globals\materials\hologram_composite`, into
/// the scene's light.
#[derive(Debug, Clone)]
pub struct H4HologramPost {
    pub combine: H4ScreenMaterial,
    pub composite: H4ScreenMaterial,
}

impl H4HologramPost {
    pub fn load(tags: &Tags) -> Result<Self, String> {
        const FINAL_COMBINE_HOLOGRAM: usize = 22;
        const HOLOGRAM_COMPOSITE: usize = 24;
        Ok(Self {
            combine: H4ScreenMaterial::load(tags, FINAL_COMBINE_HOLOGRAM)?,
            composite: H4ScreenMaterial::load(tags, HOLOGRAM_COMPOSITE)?,
        })
    }
}

/// The bank a register is in: its first register, how many it has, and the
/// flag the bake sets when it queues a function for the bank
/// (`SetMaterialVertexConstants`, `SetMaterialPixelConstants` and
/// `SetMaterialTextureTransformConstants`, MCC 0x1408CA980, which run only
/// under it).
fn bank(register: u8) -> Option<(u8, u8, u16)> {
    [
        (TEXTURE_TRANSFORM_REGISTERS, postprocess_flags::TEXTURE_TRANSFORM_FUNCTIONS),
        (PIXEL_REGISTERS, postprocess_flags::PIXEL_CONSTANT_FUNCTIONS),
        (VERTEX_REGISTERS, postprocess_flags::VERTEX_CONSTANT_FUNCTIONS),
    ]
    .into_iter()
    .find(|((first, count), _)| register.checked_sub(*first).is_some_and(|slot| slot < *count))
    .map(|((first, count), flag)| (first, count, flag))
}

/// Reads nothing. Which lanes a function writes does not depend on its values.
struct AtRest;

impl FunctionContext for AtRest {
    type Name = FunctionName;

    fn object_function(&self, _: FunctionName) -> Option<f32> {
        Some(0.0)
    }

    fn interpolator(&self, _: FunctionName) -> f32 {
        0.0
    }

    fn time(&self) -> f64 {
        0.0
    }

    fn object_index(&self) -> u32 {
        0
    }
}

/// The registers `MaterialSubmitUpdateConstants` (MCC 0x1408CAE80) writes. A
/// function's lanes start at its `register offset` and may run on into the
/// next register, though not past the bank.
fn moved_registers(baked: &BakedMaterial, inputs: &[FunctionInputs<FunctionName>]) -> Box<[MovedRegister]> {
    let mut moved: BTreeMap<u8, BTreeSet<u16>> = BTreeMap::new();
    for ((place, function), inputs) in (0..=u16::MAX).zip(&baked.functions).zip(inputs) {
        let Some((first, count, flag)) = bank(function.register_index) else { continue };
        if !function.writes_constant() || baked.flags & flag == 0 {
            continue;
        }
        evaluate_function_output(&function.function, inputs, &AtRest, |lane, _| {
            let row = (usize::from(function.register_offset) + lane) / 4;
            let register = usize::from(function.register_index) + row;
            if register < usize::from(first) + usize::from(count) {
                moved.entry(register as u8).or_default().insert(place);
            }
        });
    }
    moved.into_iter().map(|(register, functions)| MovedRegister { register, functions: functions.into_iter().collect() }).collect()
}

impl H4Submit {
    /// `hologram`: the kind of hologram it is, if one. `sort_offset`: the
    /// material's own.
    pub fn new(baked: BakedMaterial, hologram: Option<HologramKind>, sort_offset: f32) -> Self {
        let inputs: Box<[_]> = baked.functions.iter().map(|function| FunctionInputs::of(&function.function, FunctionName::of)).collect();
        Self { moved: moved_registers(&baked, &inputs), inputs, hologram, sort_offset, baked }
    }

    /// The mode the material blends with, as baked: the state its own pass
    /// draws under.
    pub fn alpha_blend_mode(&self) -> AlphaBlendMode {
        self.baked.alpha_blend_mode
    }

    /// Pre-pass, normal or post-pass; only a screen material's may be
    /// [`GlobalSortLayer::Invalid`].
    pub fn sort_layer(&self) -> GlobalSortLayer {
        self.baked.sort_layer
    }

    /// How much farther the material's transparent parts sort.
    pub fn sort_offset(&self) -> f32 {
        self.sort_offset
    }

    /// `c_material::GetIsNoFog` (X360 0x82AA0260): postprocess flag 7,
    /// `disable atmosphere fog`, which `c_material::postprocess` (X360
    /// 0x83A7BC40; H2AMP tag_test 0x14087FAD0 at 0x14088092C) sets on a
    /// non-screen material whose `render flags` bit 0 is set under no
    /// transparent shadow policy (the bake's `DISABLE_ATMOSPHERE_FOG`).
    pub fn disables_atmosphere_fog(&self) -> bool {
        self.baked.flags & postprocess_flags::DISABLE_ATMOSPHERE_FOG != 0
    }

    /// `GetIsSinglePass` (Halo 4 Sapien 0x140BF9E70, H2AMP Sapien
    /// 0x140BF87B0): the bake's `FORCE_SINGLE_PASS`.
    pub fn is_single_pass(&self) -> bool {
        self.baked.flags & postprocess_flags::FORCE_SINGLE_PASS != 0
    }

    /// Whether the material's parts are opaque and draw in the albedo pass
    /// alone: `part_is_renderable_for_pass` (Halo 4 Sapien 0x140C28C40, H2AMP
    /// Sapien 0x140C27DD0) refuses a single-pass material in every other
    /// pass, the shadow pass among them, for clusters, instances and objects
    /// alike. One that disables the fog goes to the transparency list instead
    /// ([`Self::draws_opaque_among_transparents`]), a hologram to its own
    /// passes.
    pub fn draws_albedo_only(&self) -> bool {
        matches!(self.baked.alpha_blend_mode, AlphaBlendMode::Opaque | AlphaBlendMode::OpaqueAlphaBlend)
            && self.is_single_pass()
            && !self.disables_atmosphere_fog()
            && !self.is_hologram()
    }

    /// Whether the material's draws take the view's atmosphere fog:
    /// `material_submit_volatile_per_shader` (X360 0x83B08008) calls
    /// `enable_atmosphere(0, blended && !no fog)`, a blend mode other than
    /// opaque and flag 7 clear. So an opaque material, and one that disables
    /// the fog, draw with `s_atmosphere_fog_enable` 0 even among the
    /// transparents: the H2AMP ca_zanzibar capture reads 0 on every sky
    /// part (the ocean, opaque; the fake fog, island and city sheets,
    /// blended with flag 7).
    pub fn takes_atmosphere_fog(&self) -> bool {
        self.baked.alpha_blend_mode != AlphaBlendMode::Opaque && !self.disables_atmosphere_fog()
    }

    /// Whether an opaque part of the material draws among the transparents
    /// instead of in the albedo and lighting passes: `render_object_mesh_parts`
    /// (X360 0x82A9EC88; H2AMP tag_test 0x1408F3530) hands the transparency
    /// list an opaque part whose material disables the fog
    /// (`is_opaque && GetIsNoFog`), and draws it nowhere else. It is drawn
    /// after the screen fog, so the fog never reaches it (ca_zanzibar's sky
    /// background and sky ocean).
    pub fn draws_opaque_among_transparents(&self) -> bool {
        matches!(self.baked.alpha_blend_mode, AlphaBlendMode::Opaque | AlphaBlendMode::OpaqueAlphaBlend) && self.disables_atmosphere_fog()
    }

    /// The material's bitmaps as the postprocess binds them (parameter,
    /// bitmap path, sampler state).
    pub fn textures(&self) -> &[BakedTexture] {
        &self.baked.textures
    }

    /// Whether the pixel sampler `uniform` binds the level's dynamic cubemap
    /// in place of its own bitmap: its parameter carries bitmap flag 0x40, so
    /// the bake pushed extern 26 at its register. MCC H2A sapien.exe
    /// `sub_140C274C0` (the extern switch, cases 25/26) binds it through
    /// `sub_140C259C0` (360 debug name `MaterialSubmitDynamicCubemap`).
    /// ca_relic's scorpion and warthog `srf_pbr` materials name the near-white
    /// `sk_test_cubemap` with this flag set: the game never shows it.
    pub fn takes_dynamic_cubemap(&self, uniform: &str) -> bool {
        self.baked.externs.iter().filter(|e| DYNAMIC_CUBEMAP_EXTERNS.contains(&e[0])).any(|&[_, register, _, _]| {
            self.baked.textures.iter().any(|texture| {
                !texture.vertex && texture.sampler == register & 0x1F && format!("{}Texture", texture.parameter).eq_ignore_ascii_case(uniform)
            })
        })
    }

    /// Whether this draws through `RenderHolograms` rather than with the scene.
    pub fn is_hologram(&self) -> bool {
        self.hologram.is_some()
    }

    /// A blended hologram (`is_blended_hologram`): drawn again in the blend
    /// pass, and clipped below full alpha in the first.
    pub fn is_blended_hologram(&self) -> bool {
        self.hologram == Some(HologramKind::Blended)
    }

    /// The state the scene draws the material under: its own mode's
    /// ([`h4_blend`]), but opaque for a hologram. Outside a cinematic
    /// `GetHologramTransparentMode` (X360 0x83B2E7B8) returns
    /// `g_disableHologramOrderIndependentTransparency`, which is 1, so
    /// `handle_object_part` (0x83B2EB80) draws every hologram not on layer 3 in
    /// pass 0 (opaque, depth written, back faces culled, blended ones clipped at
    /// 1, through pass 16's entry, `single_pass_single_probe`), and draws the
    /// blended ones whose own blend is not opaque again in pass 2
    /// (`RenderHolograms`, 0x829B63C8, "hologram_blended"). Each of its passes
    /// sets a state of its own ([`Self::hologram_blend`]).
    pub fn scene_blend(&self) -> AlphaBlendMode {
        if self.is_hologram() { AlphaBlendMode::Opaque } else { h4_blend(self.baked.alpha_blend_mode) }
    }

    /// The blend a hologram's own baked `alpha_blend_mode` draws under in
    /// passes 1 to 3, or none for an opaque one, which `handle_object_part`
    /// leaves out of them.
    pub fn hologram_blend(&self) -> Option<AlphaBlendMode> {
        (self.baked.alpha_blend_mode != AlphaBlendMode::Opaque).then(|| h4_blend(self.baked.alpha_blend_mode))
    }

    /// `opaque_alpha_blend` also draws in the transparent pass, through a
    /// single-pass entry under `alpha_blend` (`material_submit_volatile_per_shader`,
    /// X360 0x83B08008), for the edges its opaque pass clipped away; not a
    /// hologram's.
    pub fn draws_fringe(&self) -> bool {
        self.baked.alpha_blend_mode == AlphaBlendMode::OpaqueAlphaBlend && !self.is_hologram()
    }

    /// Pixel switch `register`, 0 to 31; `None` for one the material does not
    /// set.
    pub fn switch(&self, register: u8) -> Option<bool> {
        switch(self.baked.bools.used, self.baked.bools.values, register)
    }

    /// Vertex switch `register`, 40 to 47.
    pub fn vertex_switch(&self, register: u8) -> Option<bool> {
        switch(self.baked.vertex_bools.used, self.baked.vertex_bools.values, register.checked_sub(40)?)
    }

    /// A register as the bake left it: right for one that no function moves.
    /// One the material does not set is 0, a transform identity.
    pub fn register(&self, register: u16) -> [f32; 4] {
        let Ok(register) = u8::try_from(register) else { return [0.0; 4] };
        let held = |rows: &[[f32; 4]], first: u8, empty: [f32; 4]| {
            let row = register.checked_sub(first).and_then(|slot| rows.get(usize::from(slot)));
            row.copied().unwrap_or(empty)
        };
        if register < PIXEL_REGISTERS.0 {
            held(&self.baked.texture_constants, TEXTURE_TRANSFORM_REGISTERS.0, IDENTITY_TRANSFORM)
        } else if register < VERTEX_REGISTERS.0 {
            held(&self.baked.real_vectors, PIXEL_REGISTERS.0, [0.0; 4])
        } else {
            held(&self.baked.real_vertex_vectors, VERTEX_REGISTERS.0, [0.0; 4])
        }
    }

    /// The registers that functions of an entry point of `phases` move, by
    /// number ([`entry_point_phase_mask`](blam_tags::material::entry_point_phase_mask);
    /// 0: of every one). Each has to be written again with
    /// [`Self::register_at`]; every other stands as [`Self::register`] has it.
    pub fn moving(&self, phases: u8) -> Vec<MovingRegister> {
        self.moved
            .iter()
            .filter_map(|moved| {
                let mut found = MovingRegister {
                    register: u16::from(moved.register),
                    follows_object: false,
                    follows_copy: false,
                    on_object: false,
                    on_level: false,
                };
                let mut runs = false;
                for (function, inputs) in self.functions_of(moved, phases) {
                    runs = true;
                    for input in read_inputs(function, inputs) {
                        match input {
                            FunctionInput::Clock => {}
                            FunctionInput::UniqueId => found.follows_copy = true,
                            FunctionInput::Object(_) | FunctionInput::Interpolator(_) => found.follows_object = true,
                        }
                    }
                    found.on_object |= inputs.moves(&function.function, true);
                    found.on_level |= inputs.moves(&function.function, false);
                }
                runs.then_some(found)
            })
            .collect()
    }

    /// A register at `time`, the world's clock in seconds: the bake's value with
    /// every function of `phases` run over it (`MaterialSubmitUpdateConstants`,
    /// X360 0x83B06240).
    pub fn register_at(&self, register: u16, phases: u8, time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) -> [f32; 4] {
        self.evaluated(register, phases, &MaterialContext::new(time, owner, rules))
    }

    fn evaluated(&self, register: u16, phases: u8, context: &MaterialContext<'_>) -> [f32; 4] {
        let mut value = self.register(register);
        let Some(moved) = self.moved.iter().find(|moved| u16::from(moved.register) == register) else { return value };
        for (function, inputs) in self.functions_of(moved, phases) {
            let before = 4 * usize::from(moved.register - function.register_index);
            evaluate_function_output(&function.function, inputs, context, |lane, written| {
                let lane = (usize::from(function.register_offset) + lane).checked_sub(before);
                if let Some(slot) = lane.and_then(|lane| value.get_mut(lane)) {
                    *slot = written;
                }
            });
        }
        value
    }

    fn functions_of<'a>(
        &'a self,
        moved: &'a MovedRegister,
        phases: u8,
    ) -> impl Iterator<Item = (&'a BakedFunction, &'a FunctionInputs<FunctionName>)> {
        moved
            .functions
            .iter()
            .filter_map(move |place| Some((self.baked.functions.get(usize::from(*place))?, self.inputs.get(usize::from(*place))?)))
            .filter(move |(function, _)| function.runs_in(phases))
    }

    /// Whether anything of the material runs on the clock. `level`: no object
    /// stands behind the draw.
    pub fn moves(&self, level: bool) -> bool {
        self.baked.functions.iter().zip(&self.inputs).any(|(function, inputs)| inputs.moves(&function.function, !level))
    }

    /// `ps_material_generic_parameters` for one of a hologram's passes
    /// (`s_render_hologram_parts::handle_object_part`, X360 0x83B2EB80), which
    /// runs every phase's functions for its lights. `node` is the skinning
    /// matrix that turns them, `clip` the alpha the pass clips below: 1 in pass
    /// 0 of a blended hologram, 0 in every other.
    pub fn hologram_rows(&self, node: [[f32; 4]; 3], clip: f32, time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) -> [[f32; 4]; 4] {
        let context = MaterialContext::new(time, owner, rules);
        let pixel: [[f32; 4]; PIXEL_REGISTERS.1 as usize] =
            std::array::from_fn(|slot| self.evaluated(u16::from(PIXEL_REGISTERS.0) + slot as u16, 0, &context));
        hologram_rows(&self.baked.externs, &pixel, node, clip)
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let baked = &self.baked;
        let rows = baked.real_vectors.len() + baked.real_vertex_vectors.len() + baked.texture_constants.len();
        rows * size_of::<[f32; 4]>()
            + baked.textures.iter().map(|texture| size_of_val(texture) + texture.parameter.len() + texture.bitmap.len()).sum::<usize>()
            + baked.functions.iter().map(|function| size_of_val(function) + function.parameter.len()).sum::<usize>()
            + size_of_val(&*self.inputs)
            + self.moved.iter().map(|moved| size_of_val(moved) + size_of_val(&*moved.functions)).sum::<usize>()
    }
}

fn switch(used: u32, values: u32, bit: u8) -> Option<bool> {
    let bit = 1u32.checked_shl(u32::from(bit))?;
    (used & bit != 0).then_some(values & bit != 0)
}

/// The names `function` reads: its range only on a ranged curve, its modifier's
/// only with a modifier.
fn read_inputs(function: &BakedFunction, inputs: &FunctionInputs<FunctionName>) -> impl Iterator<Item = FunctionInput<FunctionName>> {
    let curve = function.function.function.as_ref();
    let modified = function.function.output_modifier != MaterialOutputModifier::None;
    [
        curve.is_some_and(|curve| !curve.is_constant()).then_some(inputs.input),
        curve.is_some_and(|curve| !curve.is_constant() && curve.is_ranged()).then_some(inputs.range),
        inputs.modifier.filter(|_| modified),
    ]
    .into_iter()
    .flatten()
}

/// `ps_material_generic_parameters` for a hologram's pass 0
/// (`s_render_hologram_parts::handle_object_part`, X360 0x83B2EB80): rows 0
/// to 2 the key, fill and rim lights. An odd extern names a direction, the
/// three lanes from its register's lane, turned by `node` (rows of the
/// skinning matrix of the object's node 1, `min(1, count - 1)`) and
/// normalized; an even one a scalar for the row's w. Row 3's x is the alpha
/// the pass clips below (constant 203, set apart from the rig).
fn hologram_rows(
    externs: &[[u8; 4]],
    pixel: &[[f32; 4]],
    node: [[f32; 4]; 3],
    clip: f32,
) -> [[f32; 4]; 4] {
    let mut rows = [[0.0; 4]; 4];
    let lanes = pixel.as_flattened();
    for &[index, register, offset, _] in externs {
        if !HOLOGRAM_EXTERNS.contains(&index) {
            continue;
        }
        let row = usize::from((index - HOLOGRAM_EXTERNS.start()) / 2);
        // Row 3 is past the three the game uploads.
        let Some(row) = rows.get_mut(row).filter(|_| row < 3) else {
            continue;
        };
        let Some(start) = usize::from(register).checked_sub(usize::from(PIXEL_REGISTERS.0)) else {
            continue;
        };
        let start = start * 4 + usize::from(offset);
        if (index - HOLOGRAM_EXTERNS.start()).is_multiple_of(2) {
            let Some(&[x, y, z]) = lanes.get(start..start + 3) else {
                continue;
            };
            let turned: [f32; 3] = std::array::from_fn(|axis| {
                node[axis][0] * x + node[axis][1] * y + node[axis][2] * z
            });
            let length = turned.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
            if length > 0.0 {
                row[..3].copy_from_slice(&turned.map(|lane| lane / length));
            }
        } else if let Some(&scalar) = lanes.get(start) {
            row[3] = scalar;
        }
    }
    rows[3][0] = clip;
    rows
}

#[cfg(test)]
mod tests {
    use blam_tags::TagFunction;
    use blam_tags::bitmap::BitmapHeader;
    use blam_tags::game::GameId;
    use blam_tags::material::{MaterialFunctionParameter, MaterialFunctionType, MaterialParameterType};
    use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};

    use super::*;
    use crate::objects::object_functions::names::FunctionsAt;
    use crate::render::parameter_animation::Gen3Animated;
    use crate::render_methods::render_method_forms::BitmapUse;
    use crate::tag_files::TagKit;
    use crate::tag_files::test_kits::kit;

    const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    const RULES: &MaterialRules = &MaterialRules::HALO4;

    fn object<'a>(values: &'a [(FunctionName, f32)]) -> AnimationOwner<'a> {
        AnimationOwner::Object { functions: FunctionsAt::fixed(values), number: 0.0, interpolators: FunctionsAt::EMPTY }
    }

    fn material(kit: &TagKit, path: &str) -> Arc<FinishedMaterial> {
        kit.tags().runtime::<FinishedMaterial>((b"mat ", path), &MethodPlace::Tag).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    /// The bake of an unlit material without parameters.
    fn plain(alpha_blend_mode: AlphaBlendMode, flags: u16, hologram: Option<HologramKind>) -> H4Submit {
        H4Submit::new(BakedMaterial { alpha_blend_mode, flags, ..Default::default() }, hologram, 0.0)
    }

    /// Its output is its input.
    fn identity() -> TagFunction {
        let mut bytes = H2Function::new(FunctionType::Identity).to_bytes();
        // The output runs from 0 (at 4) to 1 (at 8).
        bytes[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        TagFunction::parse_encoded(FunctionEncoding::H2, &bytes).unwrap()
    }

    fn function(kind: MaterialFunctionType, input: &str, register_index: u8, register_offset: u8, phase_mask: u8) -> BakedFunction {
        BakedFunction {
            parameter: String::new(),
            parameter_kind: if register_index < 12 { MaterialParameterType::Bitmap } else { MaterialParameterType::Real },
            function: MaterialFunctionParameter {
                kind,
                input_name: input.to_owned(),
                range_name: String::new(),
                output_modifier: MaterialOutputModifier::None,
                output_modifier_input: String::new(),
                time_period: 1.0,
                function: Some(identity()),
            },
            phase_mask,
            register_index,
            register_offset,
            vertex: register_index >= 240,
        }
    }

    /// Each bank by its own numbers, only the lanes a function drives, only in
    /// the phases it runs in; a register no function reaches is not listed.
    #[test]
    fn functions_move_their_own_registers() {
        use postprocess_flags::{PIXEL_CONSTANT_FUNCTIONS, TEXTURE_FRAME_FUNCTIONS, TEXTURE_TRANSFORM_FUNCTIONS, VERTEX_CONSTANT_FUNCTIONS};
        let baked = BakedMaterial {
            real_vectors: vec![[1.0; 4], [2.0; 4]],
            real_vertex_vectors: vec![[3.0; 4]],
            texture_constants: vec![[4.0; 4]],
            functions: vec![
                function(MaterialFunctionType::Value, "a", 161, 2, 2),
                function(MaterialFunctionType::Value, "a", 240, 0, 2),
                function(MaterialFunctionType::OffsetU, "a", 0, 0, 2),
                // Which image is bound is not a scale of its sampler's.
                function(MaterialFunctionType::FrameIndex, "a", 1, 0, 2),
                // Its second lane is in the next register.
                function(MaterialFunctionType::ScaleUniform, "", 162, 3, 2),
            ],
            flags: PIXEL_CONSTANT_FUNCTIONS | VERTEX_CONSTANT_FUNCTIONS | TEXTURE_TRANSFORM_FUNCTIONS | TEXTURE_FRAME_FUNCTIONS,
            ..Default::default()
        };
        let submit = H4Submit::new(baked.clone(), None, 0.0);
        let moving = submit.moving(2);
        assert_eq!(moving.iter().map(|moving| moving.register).collect::<Vec<_>>(), [0, 161, 162, 163, 240]);
        assert!(submit.moving(1).is_empty(), "an entry point of another phase");
        assert_eq!(submit.moving(0).len(), 5, "0 runs them all");
        let named = MovingRegister { register: 161, follows_object: true, follows_copy: false, on_object: false, on_level: true };
        assert_eq!(moving[1], named, "without an object a name is the clock");
        assert!(!moving[2].follows_object && moving[2].on_object, "no name is the clock everywhere");

        let values = [(FunctionName::of("a"), 0.75)];
        let at = |register: u16, phases: u8| submit.register_at(register, phases, 0.25, object(&values), RULES);
        assert_eq!(at(161, 2), [2.0, 2.0, 0.75, 2.0]);
        assert_eq!(at(161, 1), [2.0; 4]);
        assert_eq!(at(160, 2), [1.0; 4], "the control: nothing moves it");
        assert_eq!(at(240, 2), [0.75, 3.0, 3.0, 3.0]);
        assert_eq!(at(0, 2), [4.0, 4.0, 0.75, 4.0]);
        assert_eq!(at(1, 2), IDENTITY_TRANSFORM);
        assert_eq!((at(162, 2), at(163, 2)), ([0.0, 0.0, 0.0, 0.25], [0.25, 0.0, 0.0, 0.0]));

        let unflagged = H4Submit::new(BakedMaterial { flags: VERTEX_CONSTANT_FUNCTIONS, ..baked }, None, 0.0);
        assert_eq!(unflagged.moving(0).iter().map(|moving| moving.register).collect::<Vec<_>>(), [240]);
    }

    #[test]
    fn a_switch_nobody_sets_is_none() {
        let mut baked = BakedMaterial::default();
        (baked.bools.used, baked.bools.values) = (0b110, 0b100);
        (baked.vertex_bools.used, baked.vertex_bools.values) = (1, 1);
        let submit = H4Submit::new(baked, None, 0.0);
        assert_eq!([0, 1, 2, 32].map(|register| submit.switch(register)), [None, Some(false), Some(true), None]);
        assert_eq!([0, 40, 41].map(|register| submit.vertex_switch(register)), [None, Some(true), None]);
    }

    /// The scene draws every hologram opaque; passes 2 and 3 draw it by its own
    /// mode, and leave an opaque one out.
    #[test]
    fn a_hologram_blends_only_in_its_own_passes() {
        let blended = plain(AlphaBlendMode::AlphaBlend, 0, Some(HologramKind::Blended));
        assert_eq!(blended.hologram_blend(), Some(AlphaBlendMode::AlphaBlend));
        assert_eq!(blended.scene_blend(), AlphaBlendMode::Opaque);
        assert_eq!(plain(AlphaBlendMode::Opaque, 0, Some(HologramKind::Blended)).hologram_blend(), None);
        assert_eq!(plain(AlphaBlendMode::AlphaBlend, 0, None).scene_blend(), AlphaBlendMode::AlphaBlend, "the control");
        let edge = |hologram| plain(AlphaBlendMode::OpaqueAlphaBlend, 0, hologram).draws_fringe();
        assert!(edge(None) && !edge(Some(HologramKind::Plain)));
    }

    /// The light vectors run across register boundaries, the even externs
    /// fill w, and the blended hologram (Cortana's hair) clips below full
    /// alpha.
    #[test]
    fn a_holograms_lights_come_from_its_lgt_vectors() {
        let pixel = [
            [0.0, 0.0, 3.0, 4.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
        ];
        // Key at c160.z (spills into c161.x), its scalar at c161.y; rim at
        // c162.w: out of lanes.
        let externs = [[35, 160, 2, 0xFF], [36, 161, 1, 0xFF], [39, 162, 3, 0xFF]];
        let rows = hologram_rows(&externs, &pixel, IDENTITY, 0.0);
        assert_eq!(rows[0], [0.6, 0.8, 0.0, 0.5]);
        assert_eq!(
            rows[2], [0.0; 4],
            "a vector past the last lane is left alone"
        );
        assert_eq!(rows[3][0], 0.0);
        assert_eq!(hologram_rows(&externs, &pixel, IDENTITY, 1.0)[3][0], 1.0);
    }

    /// The node turns the rig: a quarter turn about up takes forward to left.
    #[test]
    fn the_node_matrix_turns_the_rig() {
        let pixel = [[1.0, 0.0, 0.0, 0.0]];
        let quarter = [
            [0.0, -1.0, 0.0, 5.0],
            [1.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0, 5.0],
        ];
        let rows = hologram_rows(&[[35, 160, 0, 0xFF]], &pixel, quarter, 0.0);
        assert_eq!(
            rows[0],
            [0.0, 1.0, 0.0, 0.0],
            "a direction ignores the node's position"
        );
    }

    /// Cortana's body runs its lights' functions on her biped's, so the rig
    /// turns with them.
    #[test]
    fn halo_4_cortanas_lights_follow_her_functions() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let body = material(&kit, r"objects\characters\storm_cortana\materials\storm_cortana_default\storm_cortana_default_body");
        assert!(body.submit.is_hologram());
        let names: BTreeSet<&str> = body
            .submit
            .baked
            .functions
            .iter()
            .zip(&body.submit.inputs)
            .flat_map(|(function, inputs)| read_inputs(function, inputs))
            .filter_map(|input| match input {
                FunctionInput::Object(name) => Some(name.as_str()),
                FunctionInput::Clock | FunctionInput::UniqueId | FunctionInput::Interpolator(_) => None,
            })
            .collect();
        assert!(!names.is_empty());
        let share = 1.0 / names.len() as f32;
        let values: Vec<(FunctionName, f32)> =
            names.iter().zip(1u8..).map(|(name, at)| (FunctionName::of(name), f32::from(at) * share)).collect();
        let rig = |values: &[(FunctionName, f32)]| body.submit.hologram_rows(IDENTITY, 0.0, 0.0, object(values), RULES);
        let (still, turned) = (rig(&[]), rig(&values));
        assert!(turned.iter().take(3).any(|row| row[..3] != [0.0; 3]), "{turned:?}");
        assert_ne!(still, turned);
    }

    /// The hologram composite's maps scroll on the clock, so the preview keeps
    /// drawing; the Chief's helmet has nothing that does.
    #[test]
    fn halo_4_functions_with_no_input_keep_the_preview_drawing() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        assert!(material(&kit, r"globals\materials\final_combine_hologram").submit.moves(false));
        let helmet = r"objects\characters\storm_masterchief\materials\storm_masterchief_default\storm_masterchief_default_armor_helm";
        assert!(!material(&kit, helmet).submit.moves(false));
        let post = H4HologramPost::load(&kit.tags()).expect("the two screen materials");
        assert_eq!(post.combine.key.name.as_str(), r"globals\materials\final_combine_hologram");
    }

    /// The hair's halves: its own `opaque_alpha_blend` state keeps w = 1
    /// (clip below near-white), the fringe's `alpha_blend` flips it, and the
    /// multiplies set z.
    #[test]
    fn the_blend_constant_follows_the_state_drawn() {
        use AlphaBlendMode as Mode;
        assert_eq!(blend_constant(Mode::OpaqueAlphaBlend), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(blend_constant(Mode::AlphaBlend), [0.0, 1.0, 0.0, -1.0]);
        assert_eq!(blend_constant(Mode::AlphaBlendAdditiveTransparent), [0.0, 1.0, 0.0, -1.0]);
        assert_eq!(blend_constant(Mode::Multiply), [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(blend_constant(Mode::DoubleMultiply), [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(blend_constant(Mode::MultiplyAdd), [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(blend_constant(Mode::Opaque), [0.0, 1.0, 0.0, 1.0]);
    }

    /// With the view's fog on (`set_alpha_blend_mode`, MCC `0x1408576D0`)
    /// an alpha-blended draw keeps its inscatter (y 1) and an additive one
    /// adds none (y 0); the opaque states keep `(0, 1, z, w)`. The control:
    /// with no fog every state's x is 0 and y 1.
    #[test]
    fn the_fogged_blend_constant_drops_the_additive_inscatter() {
        use AlphaBlendMode as Mode;
        assert_eq!(blend_constant_in_view(Mode::AlphaBlend, true), [1.0, 1.0, 0.0, -1.0]);
        assert_eq!(blend_constant_in_view(Mode::Additive, true), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(blend_constant_in_view(Mode::AddSrcTimesSrcAlpha, true), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(blend_constant_in_view(Mode::AlphaBlendAdditiveTransparent, true), [1.0, 0.0, 0.0, -1.0]);
        assert_eq!(blend_constant_in_view(Mode::Multiply, true), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(blend_constant_in_view(Mode::Opaque, true), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(blend_constant_in_view(Mode::OpaqueAlphaBlend, true), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(blend_constant_in_view(Mode::AlphaBlendMax, true), [0.0, 1.0, 0.0, 1.0]);
        for mode in [Mode::AlphaBlend, Mode::Additive, Mode::Multiply, Mode::AlphaBlendAdditiveTransparent] {
            assert_eq!(blend_constant_in_view(mode, false), blend_constant(mode));
            assert_eq!(blend_constant(mode)[..2], [0.0, 1.0]);
        }
    }

    /// Flag 7 (`disable atmosphere fog`) turns the fog off for a blended
    /// material's draws and moves an opaque one's parts among the
    /// transparents; an opaque material never takes the fog. Controls: a
    /// blended material without the flag takes it, an opaque one without it
    /// stays in the deferred passes.
    #[test]
    fn disable_atmosphere_fog_moves_opaque_parts_and_turns_the_fog_off() {
        let submit = |mode: AlphaBlendMode, flags: u16| plain(mode, flags, None);
        let no_fog = postprocess_flags::DISABLE_ATMOSPHERE_FOG;
        assert!(submit(AlphaBlendMode::AlphaBlend, 0).takes_atmosphere_fog(), "the control: a blended material takes the fog");
        assert!(!submit(AlphaBlendMode::AlphaBlend, no_fog).takes_atmosphere_fog());
        assert!(!submit(AlphaBlendMode::Opaque, 0).takes_atmosphere_fog());
        assert!(!submit(AlphaBlendMode::Opaque, no_fog).takes_atmosphere_fog());
        assert!(submit(AlphaBlendMode::OpaqueAlphaBlend, 0).takes_atmosphere_fog(), "opaque_alpha_blend's fringe is blended");
        assert!(submit(AlphaBlendMode::Opaque, no_fog).draws_opaque_among_transparents());
        assert!(!submit(AlphaBlendMode::Opaque, 0).draws_opaque_among_transparents(), "the control: an opaque material keeps its deferred passes");
        assert!(!submit(AlphaBlendMode::AlphaBlend, no_fog).draws_opaque_among_transparents(), "a blended one is among them already");
        assert_eq!(H4Submit::new(BakedMaterial::default(), None, 10.0).sort_offset(), 10.0);
    }

    /// A single-pass material's opaque parts draw in the albedo pass alone.
    /// The controls: no flag, a blended material, one that disables the fog
    /// (the transparency list's), a hologram (its own passes').
    #[test]
    fn single_pass_opaque_parts_draw_in_the_albedo_alone() {
        let single = postprocess_flags::FORCE_SINGLE_PASS;
        let no_fog = postprocess_flags::DISABLE_ATMOSPHERE_FOG;
        for (mode, flags, hologram, albedo_only) in [
            (AlphaBlendMode::Opaque, single, None, true),
            (AlphaBlendMode::OpaqueAlphaBlend, single, None, true),
            (AlphaBlendMode::Opaque, 0, None, false),
            (AlphaBlendMode::AlphaBlend, single, None, false),
            (AlphaBlendMode::Opaque, single | no_fog, None, false),
            (AlphaBlendMode::Opaque, single, Some(HologramKind::Plain), false),
        ] {
            let submit = plain(mode, flags, hologram);
            assert_eq!(submit.is_single_pass(), flags & single != 0);
            assert_eq!(submit.draws_albedo_only(), albedo_only, "{mode:?} {flags:#x}");
        }
    }

    /// The scorpion chassis' `reflection_map` (bitmap flag 0x40) takes the
    /// level's dynamic cubemap, its other samplers their own bitmaps. The
    /// control: the warthog wheel's `reflection_map` (flag 0, its own
    /// `ca_canyon_reactors_cubemap`) keeps its bitmap.
    #[test]
    fn h2amp_flagged_reflection_maps_take_the_dynamic_cubemap() {
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let submit = |path: &str| material(&kit, path).submit.clone();
        let chassis = submit(r"objects\vehicles\h2a_scorpion\materials\h2a_scorpion_chassis");
        assert!(chassis.takes_dynamic_cubemap("reflection_mapTexture"), "the chassis' flagged reflection map");
        assert!(!chassis.takes_dynamic_cubemap("color_mapTexture"), "its color map keeps its bitmap");
        let wheel = submit(r"objects\vehicles\h2a_warthog\materials\storm_warthog_default\h2a_warthog_wheel");
        assert!(wheel.textures().iter().any(|t| t.parameter == "reflection_map"), "the wheel binds a reflection map");
        assert!(!wheel.takes_dynamic_cubemap("reflection_mapTexture"), "control: flag 0 keeps its own cube");
        let mut cliff = submit(r"levels\sway\ca_zanzibar\materials\ca_zan_rockwall_01");
        assert!(cliff.takes_dynamic_cubemap("reflection_mapTexture"));
        assert!(!cliff.takes_dynamic_cubemap("layer2_coMapTexture"));
        let external = cliff.baked.externs.iter_mut().find(|e| e[0] == *DYNAMIC_CUBEMAP_EXTERNS.start()).unwrap();
        external[0] = *DYNAMIC_CUBEMAP_EXTERNS.end();
        assert!(cliff.takes_dynamic_cubemap("reflection_mapTexture"), "the second extern selects the same image");
    }

    /// The colors the object has come through packed to bytes; the rest
    /// read white with no weight.
    #[test]
    fn change_colors_pack_to_bytes_and_the_rest_are_white() {
        let colors = [[1.0, 0.5, 0.0], [0.2, 0.4, 0.6], [0.3; 3], [0.9; 3]];
        let packed = object_parameters(colors, 2);
        assert_eq!(
            packed[0],
            [1.0, 127.0 / 255.0, 0.0, 1.0],
            "0.5 truncates to 127"
        );
        assert_eq!(packed[1][3], 1.0);
        assert_eq!(packed[2], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(packed[3], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(object_parameters(colors, 0)[0], [1.0, 1.0, 1.0, 0.0]);
    }

    /// An animated screen's frame-index function runs on the clock and walks
    /// its bitmap's images.
    #[test]
    fn halo_4_frame_index_walks_a_bitmaps_images() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let screen = material(&kit, r"environments\shared\materials\cinematics\screens\cin_unsc_screen_crest_anim_b");
        let (parameter, frame) = screen
            .parameters
            .iter()
            .find_map(|parameter| Some((parameter, parameter.animations.iter().find(|animation| animation.writes == Gen3Animated::Frame)?)))
            .expect("a framed texture");
        let Some(BitmapUse::Tag(bitmap)) = parameter.bitmap.as_ref().map(|bitmap| &bitmap.bitmap) else { panic!("its bitmap is there") };
        let count = kit.tags().runtime::<BitmapHeader>(bitmap, &()).expect("the bitmap reads").images.len();
        assert!(count > 1, "{count}");
        assert!(frame.moves(false, RULES));
        let frames: BTreeSet<usize> = (0u8..40).map(|step| frame.frame(count, f64::from(step) * 0.05, object(&[]), RULES)).collect();
        assert!(frames.len() > 1, "{frames:?}");
        assert!(frames.iter().all(|frame| *frame < count));
    }

    /// Zanzibar's beach puddle scrolls its `color_map` on V by a cosine of 10
    /// seconds between -0.075 and 0.005. Sapien divides the clock by the period
    /// (H2A 0x140C251A0); its cosine table reads 255 at phase 0 and 0 at half a
    /// period (0x14073C730), which 0x1405A81A0 maps onto the function's output
    /// bounds. The map wraps on U and clamps on V; the material blends by its
    /// alpha.
    #[test]
    fn h2amp_zanzibar_puddle_scrolls_its_color_map_on_the_clock() {
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let puddle = material(&kit, r"levels\sway\ca_zanzibar\materials\ca_zan_water_puddle_beach");
        let submit = &puddle.submit;
        assert_eq!(submit.scene_blend(), AlphaBlendMode::AlphaBlend);
        let offset = submit
            .baked
            .functions
            .iter()
            .find(|function| function.parameter == "color_map" && function.function.kind == MaterialFunctionType::OffsetV)
            .expect("the color map's V offset");
        assert_eq!(offset.function.time_period, 10.0);
        let level = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };
        for (time, v) in [(0.0, 0.005), (5.0, -0.075)] {
            let transform = submit.register_at(u16::from(offset.register_index), 0, time, level, &MaterialRules::H2A);
            assert_eq!(transform[..3], [1.0, 1.0, 0.0], "at {time} s");
            assert!((transform[3] - v).abs() < 1e-6, "V at {time} s: {}, the game's {v}", transform[3]);
        }
        let map = submit.textures().iter().find(|texture| texture.parameter == "color_map").expect("the color map");
        assert!(map.bitmap.contains("ca_zan_water_beach_diff"), "{}", map.bitmap);
        assert_eq!((map.address_u, map.address_v), (0, 1), "wrap on U, clamp on V");
    }

    /// Halo 2 Anniversary's `initial_spawn_point` (ca_relic's shore, which
    /// Sapien draws blue): one change color, whose only weighted initial
    /// permutation is blue, reaches `ps_material_object_parameters[0]` blue
    /// with w 1. The control is the second slot, which the object lacks:
    /// white with w 0. (Ported from Baboon `next/games/halo4/objects.rs`.)
    #[test]
    fn h2amp_spawn_points_take_their_blue_change_color() {
        use blam_tags_definitions::runtime::TagReference;

        use crate::objects::object_change_colors::ColorPick;
        use crate::objects::object_definitions::ObjectDefinition;
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let tags = kit.tags();
        let path = "objects\\multi\\spawning\\initial_spawn_point";
        let reference = TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: path.to_owned() };
        let definition = tags.runtime::<ObjectDefinition>(&reference, &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        // `render_object_update_change_colors` (X360 0x82A80E18) packs the
        // first four of the object's `change colors`, by the block's count.
        let tag = tags.tag((b"scen", path)).unwrap_or_else(|error| panic!("{path}: {error}"));
        let block = tag.root().holder_of("change colors").map_or(0, |holder| holder.elements("change colors").len());
        let count = block.min(4) as u8;
        assert_eq!(count, 1);
        assert_eq!(definition.change_colors.shader_count(), count, "the definition counts the block, as the renderer reads it");
        let colors = definition.change_colors.pick(&ColorPick { game: GameId::Halo2Amp, origin: [0.0; 3], variant: None, placed: None });
        let parameters = object_parameters(colors, count);
        assert!(parameters[0][2] > parameters[0][0] * 4.0 && parameters[0][2] > parameters[0][1] && parameters[0][3] == 1.0, "blue, counted: {:?}", parameters[0]);
        assert_eq!(parameters[1], [1.0, 1.0, 1.0, 0.0], "control: an absent slot stays white, uncounted");
        assert_eq!(object_parameters(colors, 0)[0], [1.0, 1.0, 1.0, 0.0], "control: uncounted, as the level drew it before");
    }

    /// Zanzibar's beach water (`ca_zan_water_ocean_calm`): its wave maps
    /// scroll on the clock as H2A Sapien runs a function no object stands
    /// behind. The input is the game time over the function's period,
    /// wrapped to 0..1 off a periodic curve (`0x140C251A0`, `0x140C252CA` to
    /// `0x140C25351`); the curve's value goes to its kind's lane of the
    /// parameter's transform register, scale u x, scale v y, offset u z,
    /// offset v w (`0x140C253B0` at `0x140C255A1`), from the register and
    /// first lane of the bake (`0x140C26080`). The scales stand still; the
    /// offsets move between 0 and 5 seconds.
    #[test]
    fn h2amp_zanzibar_ocean_waves_scroll_on_the_clock() {
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let ocean = material(&kit, r"levels\sway\ca_zanzibar\materials\ca_zan_water_ocean_calm");
        let submit = &ocean.submit;
        let level = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };
        let rules = &MaterialRules::H2A;
        for wave in ["normal_map", "normal1_map"] {
            let functions: Vec<&BakedFunction> = submit.baked.functions.iter().filter(|function| function.parameter == wave).collect();
            let offsets: Vec<&BakedFunction> = functions
                .iter()
                .copied()
                .filter(|function| matches!(function.function.kind, MaterialFunctionType::OffsetU | MaterialFunctionType::OffsetV))
                .collect();
            assert!(!offsets.is_empty(), "{wave} has an offset function");
            let register = u16::from(offsets[0].register_index);
            let still = submit.register(register);
            let at = |time: f64| submit.register_at(register, 0, time, level, rules);
            for time in [0.0, 5.0, 100.0] {
                let value = at(time);
                for function in &functions {
                    let lane = usize::from(function.register_offset);
                    match function.function.kind {
                        MaterialFunctionType::OffsetU | MaterialFunctionType::OffsetV => {
                            let lane = lane + if function.function.kind == MaterialFunctionType::OffsetU { 2 } else { 3 };
                            let curve = function.function.function.as_ref().expect("an offset curve");
                            assert!(function.function.input_name.is_empty(), "{wave}: the clock drives it");
                            assert_ne!(curve.function_type(), FunctionType::Periodic, "{wave}: the wrapped branch");
                            let lambda = (time / f64::from(function.function.time_period) % 1.0) as f32;
                            // An empty range name reads the clock too.
                            let expected = curve.evaluate(lambda, lambda);
                            assert!((value[lane] - expected).abs() < 1e-5, "{wave} at {time}s, lane {lane}: {} against {expected}", value[lane]);
                        }
                        MaterialFunctionType::ScaleU | MaterialFunctionType::ScaleV | MaterialFunctionType::ScaleUniform => {
                            assert_eq!(value[..2], still[..2], "{wave} at {time}s: the scales stand still");
                        }
                        _ => {}
                    }
                }
            }
            assert_ne!(at(0.0)[2..], at(5.0)[2..], "{wave}: the offsets move");
        }
    }
}
