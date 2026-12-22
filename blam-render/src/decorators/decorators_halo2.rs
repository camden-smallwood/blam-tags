//! Halo 2's decorators in a level (package H2-D): the scenario's placements
//! (H2-E's `decorators_halo2`, the cache blocks' 24-byte records) drawn
//! through each set's shader passes and the class's classification of the
//! kit's `decorator` vertex shader, translated (`decorator_stage`) and
//! linked with `shaders::link_translated`. Read from MCC `halo2_tag_test`
//! through the IDA bridge:
//!
//! - **The record** (`rasterizer_decorator_models_draw` M `0x94AE50`): word 0
//!   class 0–2, permutation 3–8, yaw 9–12, tint 13–15, scale 16–19, normal
//!   20–31; word 1 the place in its 8 wu cell; words 2 and 3 the placement's
//!   own tint and lightmap colours; word 4 the light direction; word 5 a
//!   float, the light's share. [`placement_record`] stands it as the GL
//!   preview's [`Record`], its cell counted from the octree's least corner.
//! - **The colour** (`decorator_placement_colors` M `0x6AEF00`): the
//!   permutation's two tints mixed by the tint bits (×1/7), times the own tint
//!   by the base map tint percentage (`own·b + 1 − b`), times the own
//!   lightmap colour by the lightmap tint percentage (`own·l + (1 − l)·½`),
//!   both percentages held to 0..1 ([`placement_colour`]).
//! - **A model** (`0x94AE50`): one draw per placement, five vertex rows at
//!   c203: the light direction (negated when its z ≥ 0) with `w =
//!   clamp((share − min)·k)`, `min` and `k = 1 / max(max − min, 0.001)` the
//!   set's `lighting min/max scale` with 0 read as 0.4 and 2.0
//!   (`decorator_set_postprocess` M `0x6AE5E0`, [`lighting_terms`]); c204–c206
//!   the placement's rows `[forward·S | left·S | up·S | position]`; c207 the
//!   colour, `w` 1. The vertex shader places the model itself, so a model
//!   here is the set's raw vertices drawn once per placement, its instance
//!   transform those rows.
//! - **Quads and decals**: the GL preview's `bake_halo_2`, which builds them
//!   as the cache builder does (corner offsets and axes for the vertex
//!   shader to turn), one placement at a time so each vertex takes its own
//!   placement's colour (cut to a byte, no alpha, as `bake_halo_2` packs it).
//!   Their stream positions are counted from the octree's least corner; the
//!   instance carries that corner and the bank shifts the view by it.
//! - **The view's rows** (`0x9108A0`, the view constants c0–c11): c4 the
//!   eye's right with `w` 1, c5 its up with `w` ½, c7 the eye with `w` 768
//!   ([`view_rows`]). `c53` the fade, `(k, 3, 0, 1)` with `k` 0.375, 0.1875,
//!   0.125 for close, medium, far (`0xE979C4`, `0xE979D0`), set per draw.
//!   Which fade a draw takes is the permutation's `fade distance`
//!   `[inferred: the submit's packing of the index was not read; the GL
//!   preview's reading]`. The record never relights: no lighting record.
//!
//! Drawn: by the game's own gather (`decorator_visibility_gather` M
//! `0x6D07E0`: leaf cells inside the camera ± 40 wu box and the frustum, at
//! most 256, no portals), each instance knowing its leaf; `halo2_compose`
//! draws them in their own copy of each world layer stage. The gather's clip
//! of the box to the projection's world bounds (`+244`) is not applied (the
//! frustum test stands in).
//!
//! A Halo 2 `.decorator_set` opened on its own, on the wgpu object view:
//! the GL preview's decorator-set preview drawn as a level draws a set's
//! placements (`decorators::set_preview_drawables`, the per-set build the
//! level's octree walk runs).
//!
//! - **Placements**: the preview's records of the shown types, coloured
//!   and lit as the GL preview's bake colours and lights them (a placement's
//!   own tint white, its lightmap colour mid-grey at the Lighting card's
//!   level; a model's `c203` straight down), each model one draw with its
//!   own rows, the quads and decals one mesh.
//! - **Materials**: each permutation's shader through its class's
//!   classification of the kit's `decorator` vertex shader, translated
//!   (`H2TranslatedMaterial`), answering the object frame's layer entries.
//! - **The frame**: the object frame's (`h2_object_frame_with`) with the
//!   structure's lightmap layer (`h2 lightmap`, which the decorator passes
//!   answer, as a level draws them in the structure's layers), no PRT, no
//!   self shadow; the decorators are tagged as the object.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use blam_sim::decorators::decorators_halo2::{Halo2Decorators, RawPlacement, decode_placement};
use blam_sim::decorators::decorators_halo2::placement::{
    CELL, lighting_terms, model_light_row, model_transform, placement_colour, placement_record, root_corner,
};
use blam_sim::render::render_water_halo2::Halo2Water;
use crate::render::render_structure_halo2::bone_rows;
use crate::render::render_structure_halo2::engine_bank;
use crate::render::render_structure_halo2::view_axes;
use crate::effects::decals_halo2::DECAL_DEPTH_BIAS;
use crate::render_methods::render_method_submit_halo2::h2_depth_bias;
use crate::render_methods::render_method_submit_halo2::h2_pass_state;
use crate::render_methods::render_method_submit_halo2::pass_textures;
use crate::render_methods::render_method_submit_halo2::write_member;
use crate::rasterizer::rasterizer_shader_definitions_halo2::H2Stages;
use crate::rasterizer::rasterizer_shader_definitions_halo2::PIN_FAR_MEMBER;
use blam_shade::link_dx9::link_translated;
use blam_sim::decorators::decorator_tag_definitions_halo2::ClassKind;
use blam_sim::decorators::decorator_tag_definitions_halo2::Halo2Set;
use blam_sim::decorators::decorators_halo2::placement::Record;
use blam_sim::decorators::decorators_halo2::geometry::bake_halo_2;
use blam_sim::decorators::decorator_tag_definitions_halo2::read_halo_2_set;
use blam_sim::render::pass_animation_dx9::Dx9Clock;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::decorators::decorators_halo2::DecoratorSlot;
use blam_sim::render::render_primitive_halo2::H2LevelUse;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render::render::HEADER_BYTES;
use crate::render::render::frame_caches_off;
use crate::render::views::object_view_halo2::H2FrameFeatures;
use crate::render::views::object_view_halo2::H2FrameOptions;
use crate::render::views::object_view_halo2::h2_object_frame_with;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSet;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::decorators::decorators::draw_from_direct_view;
use crate::decorators::decorators::shown_types;
use crate::render::views::render_object_view::ObjectDraw;
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::FrameDesc;
use blam_tags::tag_file_backends::TagSource;

/// Bytes of one [`decorator_layout`] vertex.
pub const DECORATOR_STRIDE: u32 = 136;

/// `0xE979C4`: the fade's rate by `fade distance` (close, medium, far).
#[cfg(test)]
pub const FADE_RATES: [f32; 3] = [0.375, 0.1875, 0.125];
/// `0xE979D0`: the fade's offset, 3 for each.
pub const FADE_OFFSET: f32 = 3.0;

const DEFAULT_MODEL_ROWS: [[f32; 4]; 2] = [[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
const CAMPAIGN_DECORATORS: &str = "campaign_h2_decorators";

/// The vertex a translated decorator (or water) stage reads, every input
/// `shaders::TRANSLATED_FED` feeds at its semantic's location:
/// `POSITION0` (a quad's placement, a model's raw position, a water grid
/// point), the model frame and texcoord, node indices and weights (zero),
/// `TEXCOORD1` (zero), `COLOR0` (the baked colour), `TEXCOORD4` (a quad
/// corner's offset) and `TEXCOORD5` (its axis).
pub fn decorator_layout() -> VertexLayout {
    use crate::rasterizer::rasterizer_vertex_definitions::attribute;
    VertexLayout {
        stride: DECORATOR_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("NORMAL0", VertexFormat::Float32x3, 12),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 24),
            attribute("TANGENT0", VertexFormat::Float32x3, 32),
            attribute("BINORMAL0", VertexFormat::Float32x3, 44),
            attribute("BLENDINDICES0", VertexFormat::Float32x4, 56),
            attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 72),
            attribute("TEXCOORD1", VertexFormat::Float32x2, 88),
            attribute("COLOR0", VertexFormat::Float32x4, 96),
            attribute("TEXCOORD4", VertexFormat::Float32x3, 112),
            attribute("TEXCOORD5", VertexFormat::Float32x3, 124),
        ],
    }
}

/// One [`decorator_layout`] vertex.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 3],
    pub binormal: [f32; 3],
    pub color: [f32; 4],
    pub offset: [f32; 3],
    pub axis: [f32; 3],
}

impl DecoratorVertex {
    pub fn write(&self, bytes: &mut Vec<u8>) {
        let zeros = [0.0f32; 10];
        let floats = self
            .position
            .iter()
            .chain(&self.normal)
            .chain(&self.texcoord)
            .chain(&self.tangent)
            .chain(&self.binormal)
            .chain(&zeros)
            .chain(&self.color)
            .chain(&self.offset)
            .chain(&self.axis);
        for value in floats {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
}

/// A colour as a vertex's `D3DCOLOR` holds it (as `bake_halo_2` packs
/// it): each channel cut to a byte, no alpha.
pub fn vertex_colour(colour: [f32; 3]) -> [f32; 4] {
    let [r, g, b] = colour.map(|c| f32::from((c * 255.0) as u8) / 255.0);
    [r, g, b, 0.0]
}

/// `c53` for a permutation's fade: `(k, 3, 0, 1)`; none holds the scale at 1.
pub fn fade_row(rate: Option<f32>) -> [f32; 4] {
    match rate {
        Some(k) => [k, FADE_OFFSET, 0.0, 1.0],
        None => [0.0, 1.0, 1.0, 1.0],
    }
}

/// c4, c5 and c7 of the view constants (`0x9108A0`): right `w` 1, up `w` ½,
/// the eye less `shift` (the instance's corner) `w` 768.
pub fn view_rows(view: &View, shift: [f32; 3]) -> [[f32; 4]; 3] {
    let (right, up, _) = view_axes(view);
    let eye = view.position;
    [[right[0], right[1], right[2], 1.0], [up[0], up[1], up[2], 0.5], [eye[0] - shift[0], eye[1] - shift[1], eye[2] - shift[2], 768.0]]
}

/// The bank a decorator draw reads: the level's (`level::engine_bank`) with
/// the view's rows, the fade, and for a model its five rows (c203 and c207
/// from `own`, c204–c206 the transform's rows); for a quad or decal the
/// view-projection and eye shifted by the instance's translation (its
/// stream is counted from there).
pub fn decorator_bank(view: &View, transform: &[f32; 12], rigid: bool, rows: &[[f32; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS], own: Option<&[[f32; 4]; 2]>, fade: [f32; 4]) -> Vec<[f32; 4]> {
    let bones = bone_rows(transform);
    let (_, _, back) = view_axes(view);
    let mut bank = engine_bank(view, &bones, rows, back);
    let shift = if rigid { [0.0; 3] } else { [transform[9], transform[10], transform[11]] };
    for row in bank.iter_mut().take(4) {
        row[3] += row[0] * shift[0] + row[1] * shift[1] + row[2] * shift[2];
    }
    let [c4, c5, c7] = view_rows(view, shift);
    bank[4] = c4;
    bank[5] = c5;
    bank[7] = c7;
    bank[53] = fade;
    if rigid {
        let own = own.unwrap_or(&DEFAULT_MODEL_ROWS);
        bank[203] = own[0];
        bank[204..207].copy_from_slice(&bones);
        bank[207] = own[1];
    }
    bank
}

/// Each model placement's c203 and c207, by scene instance.
pub type H2DecoratorRows = Arc<OnceLock<HashMap<u32, [[f32; 4]; 2]>>>;

/// What a translated pass is drawn for.
#[derive(Clone)]
pub enum TranslatedUse {
    /// A decorator class's pass: a model (`rigid`) or a quad or decal, its
    /// permutation's fade row.
    Decorator { rigid: bool, fade: [f32; 4], rows: H2DecoratorRows },
    /// The water grid (`crate::render::render_water_halo2`): its definition, the far clip its fog
    /// ramp is scaled to, and the reflection's stages.
    /// `named`: the pixel shader's constants declared by name, with their
    /// registers (`water::named_registers`).
    /// `flipbook`: the bump's `bitmap index` animation (`water::WaterFlipbook`).
    Water {
        water: Box<Halo2Water>,
        z_far: f32,
        cull: Option<crate::rasterizer::rasterizer_states::CullKey>,
        named: Vec<(String, u32)>,
        flipbook: Option<Arc<crate::render::render_water_halo2::WaterFlipbook>>,
    },
}

/// The last bank this level material wrote at an exact camera and clock.
/// Quads in different cells share their octree root transform. Rigid
/// placements share everything but the node and placement rows.
struct LevelDecoratorBlock {
    view: View,
    time: u32,
    transform: [f32; 12],
    bytes: Vec<u8>,
}

impl LevelDecoratorBlock {
    fn matches(&self, view: &View, time: f32, transform: &[f32; 12]) -> bool {
        use bytemuck::bytes_of;
        // Compare only the view inputs the bank reads, including signed zero.
        self.time == time.to_bits()
            && bytes_of(&self.view.position) == bytes_of(&view.position)
            && bytes_of(&self.view.forward) == bytes_of(&view.forward)
            && bytes_of(&self.view.view) == bytes_of(&view.view)
            && bytes_of(&self.view.projection) == bytes_of(&view.projection)
            && bytes_of(&self.transform) == bytes_of(transform)
    }
}

fn write_bank_rows(bytes: &mut [u8], bank: usize, first: usize, rows: &[[f32; 4]]) {
    let start = bank + first * 16;
    let target = &mut bytes[start..start + rows.len() * 16];
    if cfg!(target_endian = "little") {
        target.copy_from_slice(bytemuck::cast_slice(rows));
    } else {
        for (slot, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(rows.as_flattened()) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// One pass drawn through a translated vertex stage (a decorator class's,
/// the water's) as a material.
pub struct H2TranslatedMaterial {
    entry: EntryName,
    pass: Dx9DrawPass,
    stages: H2Stages,
    pass_ref: PassRef,
    textures: Vec<MaterialTexture>,
    blend_constant: Option<[f64; 4]>,
    sort_layer: u8,
    usage: TranslatedUse,
    /// Offset past the draw header of the standard 208-row decorator bank.
    level_bank: Option<usize>,
    level_block: Mutex<Option<LevelDecoratorBlock>>,
}

impl H2TranslatedMaterial {
    /// `pass` (its `vertex_source` the translated stage) drawn for `entry`.
    /// `textures` replaces bindings by texture stage (the water's
    /// reflection).
    pub fn new(pass: &Dx9DrawPass, entry: EntryName, sort_layer: u8, usage: TranslatedUse, replace: &[(u32, MaterialTexture)]) -> Result<Self, String> {
        let source = pass.vertex_source.as_deref().ok_or("the pass has no translated vertex stage")?;
        // The water projects its reflection and refraction reads from its
        // clip position: the turn goes in its bank (`block_for`).
        let stages = match &usage {
            TranslatedUse::Water { .. } => blam_shade::link_dx9::link_translated_turned_in_bank(source, pass.fragment.glsl()).map(H2Stages::from)?,
            TranslatedUse::Decorator { .. } => link_translated(source, pass.fragment.glsl()).map(H2Stages::from)?,
        };
        let (mut state, blend_constant) = h2_pass_state(pass, false);
        match &usage {
            // The pass's own `cull state` where read (the water's is `none`).
            TranslatedUse::Water { cull: Some(cull), .. } => state.cull = *cull,
            TranslatedUse::Water { cull: None, .. } => {}
            // The game sets the decals' bias over the shader's and the pass's
            // (Halo 2 MCC Sapien 0xAA8BE0).
            TranslatedUse::Decorator { .. } => state.bias = h2_depth_bias(DECAL_DEPTH_BIAS),
        }
        let pass_ref = PassRef { vertex: stages.vertex.id(), fragment: Some(stages.fragment.id()), layout: decorator_layout().id(), interface: Some(stages.interface.clone()), state };
        let mut textures = pass_textures(pass, &stages.interface);
        for (slot, texture) in replace {
            let name = format!("s{slot}");
            if let Some(at) = stages.interface.textures.iter().position(|b| b.name == name) {
                textures[at] = texture.clone();
            }
        }
        Ok(Self { entry, pass: pass.clone(), stages, pass_ref, textures, blend_constant, sort_layer, usage, level_bank: None, level_block: Mutex::new(None) })
    }

    /// Only level placements opt in; preview and water materials also use
    /// this type. Unrecognized bank layouts keep the regular writer.
    fn with_level_reuse(mut self) -> Self {
        use blam_shade::interface::ValueType;
        if self.pass.own_animation.is_none()
            && let Some(block) = &self.stages.interface.block
            && let Some(bank) = block.members.iter().find(|member| member.name == "c")
            && bank.ty == ValueType::Vec4 && bank.count == 208 && bank.stride == 16
            && (bank.offset as usize) >= HEADER_BYTES && bank.offset + 208 * 16 <= block.size
        {
            self.level_bank = Some(bank.offset as usize - HEADER_BYTES);
        }
        self
    }

    /// `textures` with the flipbook's stage bound to its image at `time`.
    pub fn bind_flipbook_frame(&self, textures: &mut [MaterialTexture], flipbook: &crate::render::render_water_halo2::WaterFlipbook, time: f32) {
        let name = format!("s{}", flipbook.slot);
        if let (Some(at), Some(frame)) = (self.stages.interface.textures.iter().position(|b| b.name == name), flipbook.frames.get(flipbook.frame_at(time)))
            && let Some(texture) = textures.get_mut(at) {
                *texture = frame.clone();
            }
    }

    /// The block past the header for one draw at `transform` (a decorator's
    /// instance transform; the water's is its own, from the view).
    pub fn block_for(&self, view: &View, transform: &[f32; 12], time: f32, instance: u32) -> Vec<u8> {
        let Some(block) = self.stages.interface.block.as_ref() else { return Vec::new() };
        let clock = Dx9Clock { time, values: None };
        let rows = self.pass.texture_rows_at(clock, &[0.0; 4]);
        let mut pixel_overrides: Vec<(u32, [f32; 4])> = Vec::new();
        let bank = match &self.usage {
            TranslatedUse::Decorator { rigid, fade, rows: own } => {
                let own = own.get().and_then(|all| all.get(&instance));
                decorator_bank(view, transform, *rigid, &rows, own, *fade)
            }
            TranslatedUse::Water { water, z_far, .. } => {
                let placed = blam_sim::render::render_water_halo2::water_transform(water, &blam_sim::render::render_water_halo2::WaterCamera::of(view));
                let mut bank = decorator_bank(view, &placed, true, &rows, None, fade_row(None));
                // The node matrix is the grid's; no model rows.
                bank[203..208].fill([0.0; 4]);
                // The stage is linked turned in its bank (`new`).
                crate::rasterizer::rasterizer_shader_definitions_halo2::turn_bank_clip(&mut bank);
                for (k, row) in crate::render::render_water_halo2::water_vertex_rows(water, *z_far).into_iter().enumerate() {
                    bank[crate::render::render_water_halo2::WATER_FIRST_ROW + k] = row;
                }
                for (register, value) in crate::render::render_water_halo2::water_pixel_constants(water, view.forward).into_iter().enumerate() {
                    pixel_overrides.push((register as u32, value));
                }
                bank
            }
        };
        let mut constants: HashMap<u32, [f32; 4]> = HashMap::with_capacity(self.pass.constants.len());
        for (register, value) in &self.pass.constants {
            let mut value = *value;
            self.pass.animate_constant(*register, &mut value, clock);
            constants.insert(*register, value);
        }
        constants.extend(pixel_overrides);
        let value = |name: &str| -> Option<Vec<f32>> {
            Some(match name {
                "c" => bank.as_flattened().to_vec(),
                _ if name == PIN_FAR_MEMBER => vec![0.0],
                _ => {
                    // A constant the pixel shader names (`bumpenv1 :
                    // register(C0)`) reads its register.
                    let named = match &self.usage {
                        TranslatedUse::Water { named, .. } => named.iter().find(|(known, _)| known == name).map(|(_, register)| *register),
                        TranslatedUse::Decorator { .. } => None,
                    };
                    let register = match named {
                        Some(register) => register,
                        None => name.strip_prefix('c')?.parse::<u32>().ok()?,
                    };
                    constants.get(&register)?.to_vec()
                }
            })
        };
        let mut bytes = vec![0u8; (block.size as usize).saturating_sub(HEADER_BYTES)];
        for member in &block.members {
            if let Some(found) = value(&member.name) {
                write_member(&mut bytes, member, &found);
            }
        }
        bytes
    }

    fn draw_block_for(&self, view: &View, transform: &[f32; 12], time: f32, instance: u32) -> Vec<u8> {
        let (Some(bank), TranslatedUse::Decorator { rigid, rows, .. }) = (self.level_bank, &self.usage) else {
            return self.block_for(view, transform, time, instance);
        };
        if frame_caches_off(CAMPAIGN_DECORATORS) {
            return self.block_for(view, transform, time, instance);
        }

        let template_transform = if *rigid { &IDENTITY_TRANSFORM } else { transform };
        let mut bytes = {
            let mut cached = self.level_block.lock().unwrap_or_else(|err| err.into_inner());
            if let Some(block) = cached.as_ref().filter(|block| block.matches(view, time, template_transform)) {
                block.bytes.clone()
            } else {
                let bytes = self.block_for(view, transform, time, instance);
                *cached = Some(LevelDecoratorBlock { view: *view, time: time.to_bits(), transform: *template_transform, bytes: bytes.clone() });
                return bytes;
            }
        };
        if *rigid {
            // Every hit replaces both copies of the node matrix and the
            // light/tint rows, even if the scene published them after a miss.
            let [light, color] = rows.get().and_then(|all| all.get(&instance)).unwrap_or(&DEFAULT_MODEL_ROWS);
            let bones = bone_rows(transform);
            write_bank_rows(&mut bytes, bank, 50, &bones);
            write_bank_rows(&mut bytes, bank, 203, &[*light, bones[0], bones[1], bones[2], *color]);
        }
        bytes
    }
}

impl MaterialPasses for H2TranslatedMaterial {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        let TranslatedUse::Water { flipbook: Some(flipbook), .. } = &self.usage else { return };
        let name = format!("s{}", flipbook.slot);
        let Some(binding) = self.stages.interface.textures.iter().find(|b| b.name == name) else { return };
        for frame in &flipbook.frames {
            visit(frame.clone(), binding.kind);
        }
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass_ref.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    /// The water's bump flipbook binds the image of the scene's time
    /// (`water::WaterFlipbook`); every other binding is the material's own.
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let mut textures = self.textures(entry);
        if let TranslatedUse::Water { flipbook: Some(flipbook), .. } = &self.usage {
            self.bind_flipbook_frame(&mut textures, flipbook, draw.scene.constants.view.time);
        }
        textures
    }

    /// Every draw carries its own placement.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        // Uniforms still go through draw_uniforms for every original draw.
        entry == self.entry && self.level_bank.is_some() && !frame_caches_off(CAMPAIGN_DECORATORS)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry != self.entry {
            return Vec::new();
        }
        let transform = draw.scene.placed(draw.instance).unwrap_or(IDENTITY_TRANSFORM);
        self.draw_block_for(draw.view, &transform, draw.scene.constants.view.time, draw.instance)
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        let _ = entry;
        Vec::new()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.stages.vertex, &self.stages.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        if entry == self.entry { self.blend_constant } else { None }
    }

    fn sort_layer(&self) -> SortLayer {
        SortLayer(self.sort_layer)
    }
}

/// The class's classification of the decorator vertex shader
/// (`sub_94BB80`, as `bake_halo_2` chooses it).
pub fn class_slot(kind: ClassKind) -> DecoratorSlot {
    match kind {
        ClassKind::Model => DecoratorSlot::Rigid,
        ClassKind::FloatingDecal | ClassKind::ProjectedDecal => DecoratorSlot::Decal,
        ClassKind::ScreenFacingQuad => DecoratorSlot::ScreenFacing,
        ClassKind::AxisRotatingQuad => DecoratorSlot::AxisRotating,
        ClassKind::CrossQuad => DecoratorSlot::World,
    }
}

/// A shader's transparent sort layer from its flags (M `0x6BD3F0`, as
/// `level_resolve` reads it).
fn sort_layer_of(reader: &TagLoader, shader: &str) -> u8 {
    let Ok(tag) = reader.load(shader, "shader", *b"shad") else { return 3 };
    let flags: Vec<String> = tag.root().read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
    let has = |name: &str| flags.iter().any(|n| n == name);
    match (has("water"), has("sort first")) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => 3,
    }
}

/// A scene instance the decorators add.
#[derive(Debug, Clone)]
pub struct DecoratorInstanceDesc {
    /// Into [`DecoratorDrawables::meshes`].
    pub mesh: usize,
    pub transform: [f32; 12],
    /// The group's cluster.
    pub cluster: u16,
    /// Its octree leaf, which the game's gather culls by.
    pub cell: u16,
    /// A model's c203 and c207.
    pub rows: Option<[[f32; 4]; 2]>,
}

/// What the decorators add to a level's scene.
#[derive(Default)]
pub struct DecoratorDrawables {
    pub meshes: Vec<MeshDesc>,
    pub instances: Vec<DecoratorInstanceDesc>,
    /// Placements read, placements drawn (a model or a quad), materials.
    pub placements: usize,
    pub drawn: usize,
    pub materials: usize,
}

/// One set, read once.
struct SetEntry {
    set: Halo2Set,
    terms: (f32, f32),
}

/// A shader's passes through one classification, by layer.
type LayerPasses = Arc<Vec<(Dx9Layer, Dx9DrawPass)>>;

/// Builds the materials of each (shader, slot, fade), pass by pass.
struct DecoratorMaterials<'a> {
    reader: &'a TagLoader,
    level: bool,
    caches: crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
    rows: H2DecoratorRows,
    passes: HashMap<(String, DecoratorSlot), LayerPasses>,
    built: HashMap<(String, DecoratorSlot, usize, u32), Option<MaterialId>>,
    failures: HashMap<String, usize>,
}

impl DecoratorMaterials<'_> {
    fn passes(&mut self, shader: &str, slot: DecoratorSlot, notes: &mut Vec<String>) -> LayerPasses {
        let key = (shader.to_ascii_lowercase(), slot);
        if let Some(known) = self.passes.get(&key) {
            return Arc::clone(known);
        }
        let mut out = Vec::new();
        match self.reader.load(shader, "shader", *b"shad") {
            Ok(tag) => {
                let textures = crate::render_methods::render_method_submit_halo2::resolve_h2_shader(self.reader, &tag, &mut self.caches, Some(slot));
                if let Some(why) = &textures.passes_dropped {
                    let note = format!("decorator shader {shader}: {why}");
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                }
                for &layer in H2LevelUse::Structure.layers() {
                    for pass in &textures.dx9_layers[layer as usize] {
                        out.push((layer, pass.clone()));
                    }
                }
            }
            Err(error) => notes.push(format!("decorator shader {shader}: {error}")),
        }
        let out = Arc::new(out);
        self.passes.insert(key, Arc::clone(&out));
        out
    }

    /// One part per pass of `shader` drawn through `slot` over `range`.
    #[allow(clippy::too_many_arguments)]
    fn parts(&mut self, scene: &mut Vec<MaterialEntry>, shader: &str, slot: DecoratorSlot, fade: [f32; 4], range: std::ops::Range<u32>, sort: [f32; 3], notes: &mut Vec<String>) -> Vec<MeshPart> {
        let passes = self.passes(shader, slot, notes);
        let mut out = Vec::new();
        for (k, (layer, pass)) in passes.iter().enumerate() {
            let Some(entry) = crate::render::views::object_view_halo2::layer_entry(*layer, None) else { continue };
            let key = (shader.to_ascii_lowercase(), slot, k, fade[0].to_bits());
            let id = match self.built.get(&key) {
                Some(id) => *id,
                None => {
                    let usage = TranslatedUse::Decorator { rigid: slot == DecoratorSlot::Rigid, fade, rows: Arc::clone(&self.rows) };
                    let id = match H2TranslatedMaterial::new(pass, entry, sort_layer_of(self.reader, shader), usage, &[]) {
                        Ok(material) => {
                            let material = if self.level { material.with_level_reuse() } else { material };
                            scene.push(MaterialEntry { passes: Arc::new(material) });
                            Some(MaterialId(scene.len() as u32 - 1))
                        }
                        Err(why) => {
                            *self.failures.entry(why).or_default() += 1;
                            None
                        }
                    };
                    self.built.insert(key, id);
                    id
                }
            };
            let Some(material) = id else { continue };
            let transparent = *layer == Dx9Layer::Transparent;
            out.push(MeshPart {
                index_start: range.start,
                index_count: range.end - range.start,
                material,
                kind: if transparent { PartKind::Transparent } else { PartKind::Opaque },
                sort: transparent.then_some(SortPoint { position: sort, farther: 0.0, plane: None }),
            });
        }
        out
    }
}

/// A set's model drawn as the vertex shader places it: the set's raw
/// vertices as they are, the model's triangles.
fn model_mesh(set: &Halo2Set, model: usize, parts: Vec<MeshPart>) -> Option<MeshDesc> {
    let range = set.models.get(model)?.clone();
    // A triangle naming a vertex the set lacks is left out whole, as
    // `bake_halo_2` leaves it.
    let indices: Vec<u32> = set.indices.get(range)?.as_chunks::<3>().0.iter().filter(|t| t.iter().all(|&i| (i as usize) < set.vertices.len())).flatten().copied().collect();
    if indices.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(set.vertices.len() * DECORATOR_STRIDE as usize);
    for v in set.vertices.iter() {
        DecoratorVertex { position: v.position, normal: v.normal, texcoord: v.texcoord, tangent: v.tangent, binormal: v.binormal, ..DecoratorVertex::default() }.write(&mut bytes);
    }
    let bounds = Aabb::from_points(indices.iter().map(|&i| set.vertices[i as usize].position));
    let count = indices.len() as u32;
    let parts = parts.into_iter().map(|p| MeshPart { index_start: 0, index_count: count, ..p }).collect();
    Some(MeshDesc { layout: decorator_layout(), vertices: Arc::from(bytes), indices: Arc::from(indices), parts, streams: Vec::new(), bounds })
}

/// A placement waiting to be drawn.
struct Placed {
    group: usize,
    record: Record,
    raw: RawPlacement,
    corner: [f32; 3],
}

/// The parts of a run of one permutation's quads, `start..end` of the
/// cell's indices: one per pass of its shader through its class's
/// classification.
fn run_parts(materials: &mut DecoratorMaterials<'_>, run: Option<((usize, usize), u32)>, end: u32, entry: &SetEntry, scene: &mut Vec<MaterialEntry>, sort: [f32; 3], notes: &mut Vec<String>) -> Vec<MeshPart> {
    let Some(((class, permutation), start)) = run else { return Vec::new() };
    if end == start {
        return Vec::new();
    }
    let Some(class_entry) = entry.set.classes.get(class) else { return Vec::new() };
    let Some(kind) = class_entry.kind else { return Vec::new() };
    let Some(perm) = class_entry.permutations.get(permutation) else { return Vec::new() };
    let Some(shader) = perm.shader.and_then(|s| entry.set.shaders.get(s)) else { return Vec::new() };
    materials.parts(scene, shader, class_slot(kind), fade_row(perm.fade), start..end, sort, notes)
}

/// One placement as the per-set build takes it: its record, its colour
/// (`decorator_placement_colors`), and for a model its position and c203
/// row (the level decodes both from its cache record; a set opened on its
/// own gives the GL preview's).
#[derive(Debug, Clone, Copy)]
pub struct SetPlacement {
    pub record: Record,
    pub colour: [f32; 3],
    pub model: Option<([f32; 3], [f32; 4])>,
}

/// Where a run of one set's placements stands: the set's palette index,
/// its cluster and octree leaf, the octree's least corner (which the
/// records' cells count from) and the leaf's centre less it.
pub struct SetAt {
    pub set_index: u8,
    pub cluster: u16,
    pub cell: u16,
    pub root: [f32; 3],
    pub local_centre: [f32; 3],
}

/// One set's placements as meshes, materials (pushed into `scene`) and
/// instances (module doc): each model placement one draw of its
/// permutation's model, the quads and decals of the run one mesh.
#[allow(clippy::too_many_arguments)]
fn set_drawables(at: &SetAt, entry: &mut SetEntry, mut placed: Vec<SetPlacement>, materials: &mut DecoratorMaterials<'_>, model_meshes: &mut HashMap<(u8, usize, usize), Option<usize>>, scene: &mut Vec<MaterialEntry>, out: &mut DecoratorDrawables, notes: &mut Vec<String>) {
    let SetAt { set_index, cluster, cell, root, local_centre } = *at;
    placed.sort_by_key(|p| (p.record.class, p.record.permutation));
    let mut quad_bytes = Vec::new();
    let mut quad_indices: Vec<u32> = Vec::new();
    let mut quad_parts: Vec<MeshPart> = Vec::new();
    let mut quad_points: Vec<[f32; 3]> = Vec::new();
    let mut run: Option<((usize, usize), u32)> = None;
    for p in &placed {
        let (class, permutation) = (p.record.class, p.record.permutation);
        let Some(class_entry) = entry.set.classes.get(class) else { continue };
        let Some(kind) = class_entry.kind else { continue };
        let Some(perm) = class_entry.permutations.get(permutation) else { continue };
        if perm.shader.is_none_or(|s| s >= entry.set.shaders.len()) {
            continue;
        }
        let colour = p.colour;
        if kind == ClassKind::Model {
            // One draw per placement, its rows its own.
            let Some((position, light)) = p.model else { continue };
            let key = (set_index, class, permutation);
            let mesh = match model_meshes.get(&key) {
                Some(mesh) => *mesh,
                None => {
                    let shader = &entry.set.shaders[perm.shader.unwrap_or(0)];
                    let parts = materials.parts(scene, shader, DecoratorSlot::Rigid, fade_row(perm.fade), 0..0, [0.0; 3], notes);
                    let mesh = if parts.is_empty() {
                        None
                    } else {
                        model_mesh(&entry.set, perm.index, parts).map(|desc| {
                            out.meshes.push(desc);
                            out.meshes.len() - 1
                        })
                    };
                    model_meshes.insert(key, mesh);
                    mesh
                }
            };
            let Some(mesh) = mesh else { continue };
            let scale = p.record.scale(perm.scale);
            let transform = model_transform(&p.record, perm.align_to_normal, scale, position);
            let [r, g, b] = colour;
            out.instances.push(DecoratorInstanceDesc { mesh, transform, cluster, cell, rows: Some([light, [r, g, b, 1.0]]) });
            out.drawn += 1;
            continue;
        }
        // A quad or decal: the GL preview's bake of this one record.
        if run.is_none_or(|(key, _)| key != (class, permutation)) {
            let end = quad_indices.len() as u32;
            quad_parts.extend(run_parts(materials, run.take(), end, entry, scene, local_centre, notes));
            run = Some(((class, permutation), quad_indices.len() as u32));
        }
        entry.set.records = vec![p.record];
        let baked = bake_halo_2(&entry.set, 1.0);
        if baked.vertices.len() != baked.decorator_stream.len() {
            continue;
        }
        let base = (quad_bytes.len() / DECORATOR_STRIDE as usize) as u32;
        let packed = vertex_colour(colour);
        for (v, s) in baked.vertices.iter().zip(&baked.decorator_stream) {
            DecoratorVertex { position: s.origin, normal: v.normal, texcoord: v.texcoord, tangent: v.tangent, binormal: v.binormal, color: packed, offset: s.offset, axis: s.axis }.write(&mut quad_bytes);
            // A quad turns about its placement: its corners lie
            // within its offset's length of it.
            let reach = (s.offset[0] * s.offset[0] + s.offset[1] * s.offset[1] + s.offset[2] * s.offset[2]).sqrt();
            quad_points.push(s.origin.map(|c| c - reach));
            quad_points.push(s.origin.map(|c| c + reach));
        }
        quad_indices.extend(baked.indices.iter().map(|&i| base + i));
        out.drawn += 1;
    }
    let end = quad_indices.len() as u32;
    quad_parts.extend(run_parts(materials, run.take(), end, entry, scene, local_centre, notes));
    if !quad_parts.is_empty() && !quad_indices.is_empty() {
        out.meshes.push(MeshDesc {
            layout: decorator_layout(),
            vertices: Arc::from(quad_bytes),
            indices: Arc::from(quad_indices),
            parts: quad_parts,
            streams: Vec::new(),
            bounds: Aabb::from_points(quad_points),
        });
        let transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, root[0], root[1], root[2]];
        out.instances.push(DecoratorInstanceDesc { mesh: out.meshes.len() - 1, transform, cluster, cell, rows: None });
    }
}

/// `set` as the GL preview draws it: with the Distance card's fade off no
/// permutation fades (`c53` held at 1, as `h2::prt` leaves it); on, each
/// its own `fade distance`.
pub fn faded(set: &Halo2Set, fade: bool) -> Halo2Set {
    let mut set = set.clone();
    if !fade {
        for permutation in set.classes.iter_mut().flat_map(|class| class.permutations.iter_mut()) {
            permutation.fade = None;
        }
    }
    set
}

/// A Halo 2 set opened on its own (`blam_sim::decorators::decorator_set_patch::halo_2_decorator_set_object`): its
/// preview records of the `shown` types (`Halo2Set::type_index`) as one run
/// of one set, cluster 0, leaf 0, the records' cells counted from the
/// origin; each record's colour and a model's c203 as the GL preview's bake
/// gives them at the Lighting card's `light` (no level lightmap), faded as
/// [`faded`] says.
#[allow(clippy::too_many_arguments, reason = "the call takes each of these as the engine does")]
pub fn set_preview_drawables(
    set: &Halo2Set,
    light: f32,
    fade: bool,
    shown: &[bool],
    reader: &TagLoader,
    scene: &mut Vec<MaterialEntry>,
    rows: &H2DecoratorRows,
    notes: &mut Vec<String>,
) -> DecoratorDrawables {
    use blam_sim::decorators::decorators_halo2::geometry::PREVIEW_MODEL_LIGHT;
    use blam_sim::decorators::decorators_halo2::geometry::placement_color;
    let mut out = DecoratorDrawables::default();
    let mut materials = DecoratorMaterials { reader, level: false, caches: Default::default(), rows: Arc::clone(rows), passes: HashMap::new(), built: HashMap::new(), failures: HashMap::new() };
    let mut model_meshes = HashMap::new();
    let first_material = scene.len();
    let mut entry = SetEntry { set: faded(set, fade), terms: lighting_terms(0.0, 0.0) };
    let placements: Vec<SetPlacement> = set
        .records
        .iter()
        .filter(|record| set.classes.get(record.class).is_some_and(|class| record.permutation < class.permutations.len()))
        .filter(|record| shown.get(set.type_index(record.class, record.permutation)).copied().unwrap_or(false))
        .map(|record| {
            let class = &set.classes[record.class];
            let colour = placement_color(&class.permutations[record.permutation], record, light);
            SetPlacement { record: *record, colour, model: (class.kind == Some(ClassKind::Model)).then(|| (record.position(), PREVIEW_MODEL_LIGHT)) }
        })
        .collect();
    out.placements = placements.len();
    let at = SetAt { set_index: 0, cluster: 0, cell: 0, root: [0.0; 3], local_centre: [0.0; 3] };
    set_drawables(&at, &mut entry, placements, &mut materials, &mut model_meshes, scene, &mut out, notes);
    for (why, count) in &materials.failures {
        notes.push(format!("{count} decorator passes left out: {why}"));
    }
    out.materials = scene.len() - first_material;
    out
}

/// Every placement of `decorators` as meshes, materials (pushed into
/// `scene`) and instances (module doc). `rows` receives nothing here: the
/// caller fills it from the instances' `rows` once they are numbered.
pub fn decorator_drawables(decorators: &Halo2Decorators, reader: &TagLoader, scene: &mut Vec<MaterialEntry>, rows: &H2DecoratorRows, notes: &mut Vec<String>) -> DecoratorDrawables {
    let mut out = DecoratorDrawables::default();
    let root = root_corner(decorators);
    let mut sets: HashMap<u8, Option<SetEntry>> = HashMap::new();
    let mut materials = DecoratorMaterials { reader, level: true, caches: Default::default(), rows: Arc::clone(rows), passes: HashMap::new(), built: HashMap::new(), failures: HashMap::new() };
    let mut model_meshes: HashMap<(u8, usize, usize), Option<usize>> = HashMap::new();
    let first_material = scene.len();
    for (cell, corner) in decorators.leaf_cells() {
        let Some(c) = decorators.cells.get(usize::from(cell)) else { continue };
        // A cell's placements by (set, cluster), in group order.
        let mut by_key: Vec<((u8, u16), Vec<Placed>)> = Vec::new();
        for gi in c.group_start..c.group_start + u32::from(c.group_count) {
            let Some(group) = decorators.groups.get(gi as usize) else { break };
            let Some(set_index) = group.set else { continue };
            let Some(block) = group.cache_block.and_then(|b| decorators.cache_blocks.get(usize::from(b))) else { continue };
            let Ok(cluster) = u16::try_from(group.cluster) else { continue };
            for k in group.start..group.start.saturating_add(group.count) {
                let Some(raw) = block.placements.get(usize::from(k)) else { break };
                out.placements += 1;
                let placed = Placed { group: gi as usize, record: placement_record(raw, corner, root), raw: *raw, corner };
                match by_key.iter_mut().find(|(key, _)| *key == (set_index, cluster)) {
                    Some((_, list)) => list.push(placed),
                    None => by_key.push(((set_index, cluster), vec![placed])),
                }
            }
        }
        for ((set_index, cluster), placed) in by_key {
            let entry = sets.entry(set_index).or_insert_with(|| {
                let path = decorators.palette.get(usize::from(set_index)).and_then(|r| r.as_ref()).map(|r| r.path.clone())?;
                let tag = reader.load(&path, "decorator_set", *b"DECR").map_err(|e| notes.push(format!("decorator set {path}: {e}"))).ok()?;
                let root_struct = tag.root();
                let terms = lighting_terms(root_struct.read_real("lighting min scale").unwrap_or(0.0), root_struct.read_real("lighting max scale").unwrap_or(0.0));
                match read_halo_2_set(&tag, Some(reader), notes) {
                    Ok(set) => Some(SetEntry { set, terms }),
                    Err(why) => {
                        notes.push(format!("decorator set {path}: {why}"));
                        None
                    }
                }
            });
            let Some(entry) = entry.as_mut() else { continue };
            // Each placement's colour, and a model's place and light row.
            let placements: Vec<SetPlacement> = placed
                .iter()
                .filter_map(|p| {
                    let class_entry = entry.set.classes.get(p.record.class)?;
                    let perm = class_entry.permutations.get(p.record.permutation)?;
                    let colour = placement_colour(perm.tints, perm.base_map_tint, perm.lightmap_tint, p.record.tint, p.raw.tint, p.raw.lightmap);
                    let model = (class_entry.kind == Some(ClassKind::Model)).then(|| {
                        let decoded = decode_placement(p.group as u32, &decorators.groups[p.group], &p.raw, p.corner);
                        (decoded.position, model_light_row(decoded.light_direction, decoded.light_scale, entry.terms))
                    });
                    Some(SetPlacement { record: p.record, colour, model })
                })
                .collect();
            let at = SetAt { set_index, cluster, cell, root, local_centre: std::array::from_fn(|k| corner[k] + CELL * 0.5 - root[k]) };
            set_drawables(&at, entry, placements, &mut materials, &mut model_meshes, scene, &mut out, notes);
        }
    }
    for (why, count) in &materials.failures {
        notes.push(format!("{count} decorator passes left out: {why}"));
    }
    out.materials = scene.len() - first_material;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With `BLAM_TEST_H2EK`: 03a's water (`water_beach_overlay`) writes
    /// `render_water`'s pixel c0–c3 into the constants its pixel shader
    /// names (`bumpenv1..3`, `fog_color`): the bump turns and the horizon
    /// colour reach the draw. The control: without the names they stay 0,
    /// the flat, crisp mirror fogged to black at the horizon.
    #[test]
    fn kit_water_named_constants_reach_the_block() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::render::render_water_halo2::water_pass;
        use crate::render::render_water_halo2::water_pixel_constants;
        use blam_tags::math::RealPoint3d;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::Halo2) else {
            eprintln!("kit_water_named_constants_reach_the_block: kit skipped (no Halo 2 kit)");
            return;
        };
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let Ok(bsp) = reader.load("scenarios\\solo\\03a_oldmombasa\\earthcity_2", "scenario_structure_bsp", *b"sbsp") else {
            eprintln!("kit_water_named_constants_reach_the_block: no earthcity_2");
            return;
        };
        let water = Halo2Water::read(&bsp.root()).expect("a water definition");
        let built = water_pass(&reader, &water.shader.as_ref().expect("a shader").path).unwrap_or_else(|why| panic!("{why}"));
        assert!(built.named.iter().any(|(name, register)| name == "bumpenv1" && *register == 0), "{:?}", built.named);
        assert_eq!(built.signed, vec![0], "the bump map is v8u8");
        let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 2.0 }, yaw: 0.6, pitch: -0.1, ..FlyingCamera::default() }.view([64, 64]);
        let read = |named: Vec<(String, u32)>| {
            let usage = TranslatedUse::Water { water: Box::new(water.clone()), z_far: 1000.0, cull: built.cull, named, flipbook: None };
            let material = H2TranslatedMaterial::new(&built.pass, EntryName("h2 water"), 1, usage, &built.replaced_textures()).unwrap_or_else(|why| panic!("{why}"));
            let bytes = material.block_for(&view, &[0.0; 12], 0.0, 0);
            let block = material.stages.interface.block.as_ref().expect("a block");
            let member = |name: &str, width: usize| -> Vec<f32> {
                let m = block.members.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("{name}"));
                let at = m.offset as usize - HEADER_BYTES;
                (0..width).map(|k| f32::from_le_bytes(bytes[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect()
            };
            (member("bumpenv1", 4), member("fog_color", 3))
        };
        let expected = water_pixel_constants(&water, view.forward);
        let (bump, fog) = read(built.named.clone());
        assert!(bump.iter().zip(expected[0]).all(|(a, b)| (a - b).abs() < 1e-5), "{bump:?} {:?}", expected[0]);
        assert!(bump.iter().any(|v| v.abs() > 0.05));
        assert!(fog.iter().zip(water.horizon_color).all(|(a, b)| (a - b).abs() < 1e-5), "{fog:?}");
        let (bump, fog) = read(Vec::new());
        assert!(bump.iter().chain(&fog).all(|v| *v == 0.0), "the control: unnamed, nothing is written");
    }

    /// The layout's offsets follow the record and the stride is what it
    /// takes; every location is its semantic's and below 16.
    #[test]
    fn the_vertex_follows_the_layout() {
        let layout = decorator_layout();
        assert_eq!(layout.attributes.last().map(|a| a.offset + 12), Some(DECORATOR_STRIDE));
        assert!(layout.attributes.iter().all(|a| a.location < 16));
        let mut bytes = Vec::new();
        DecoratorVertex { position: [1.0, 2.0, 3.0], color: [0.5, 0.25, 0.0, 0.0], offset: [0.0, 4.0, 5.0], axis: [0.0, 0.0, 1.0], ..DecoratorVertex::default() }.write(&mut bytes);
        assert_eq!(bytes.len(), DECORATOR_STRIDE as usize);
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((float(0), float(8)), (1.0, 3.0));
        assert_eq!((float(96), float(100)), (0.5, 0.25), "COLOR0 at 96");
        assert_eq!((float(116), float(120)), (4.0, 5.0), "TEXCOORD4 at 112");
        assert_eq!(float(132), 1.0, "TEXCOORD5 at 124");
    }

    /// A colour as a vertex's `D3DCOLOR` holds it: each channel cut to a byte, no alpha.
    #[test]
    fn vertex_colours_cut_to_a_byte() {
        assert_eq!(vertex_colour([1.5, 0.5, 0.0]), [1.0, 127.0 / 255.0, 0.0, 0.0]);
    }

    /// `c53` for a permutation's fade: `(k, 3, 0, 1)`.
    #[test]
    fn the_fade_row_takes_the_rate() {
        assert_eq!(fade_row(Some(FADE_RATES[0])), [0.375, 3.0, 0.0, 1.0]);
    }

    /// The bank: a quad's local point projects as its world point does
    /// (the control: the unshifted bank does not); c4/c5 the view's right
    /// and up with their w; a model's rows at c203–c207.
    #[test]
    fn the_bank_shifts_the_view_by_the_corner() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { yaw: 0.4, pitch: -0.1, ..FlyingCamera::default() }.view([64, 64]);
        let rows = [[0.0; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS];
        let corner = [100.0, -50.0, 8.0];
        let transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, corner[0], corner[1], corner[2]];
        let bank = decorator_bank(&view, &transform, false, &rows, None, fade_row(None));
        let local = [3.0, 4.0, 1.0, 1.0];
        let by_bank: [f32; 4] = std::array::from_fn(|r| (0..4).map(|k| bank[r][k] * local[k]).sum());
        let by_view = view.clip([103.0, -46.0, 9.0]);
        assert!(by_bank.iter().zip(by_view).all(|(a, b)| (a - b).abs() < 1e-3), "{by_bank:?} {by_view:?}");
        let plain = decorator_bank(&view, &transform, true, &rows, None, fade_row(None));
        assert_ne!(plain[0][3], bank[0][3]);
        let (right, up, _) = view_axes(&view);
        assert_eq!((bank[4][3], bank[5][3], bank[7][3]), (1.0, 0.5, 768.0));
        assert_eq!([bank[4][0], bank[4][1], bank[4][2]], right);
        assert_eq!([bank[5][0], bank[5][1], bank[5][2]], up);
        assert_eq!(bank[7][0], view.position[0] - corner[0]);
        let own = [[0.0, 0.0, -1.0, 0.35], [0.5, 0.5, 0.5, 1.0]];
        let model = decorator_bank(&view, &transform, true, &rows, Some(&own), fade_row(Some(0.125)));
        assert_eq!((model[203], model[207], model[53]), (own[0], own[1], [0.125, 3.0, 0.0, 1.0]));
        assert_eq!(model[204][3], corner[0]);
        assert_eq!(bank[203], [0.0; 4], "a quad has no model rows");
    }

    #[test]
    fn level_decorator_reuse_keeps_draw_constants_byte_exact() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::render::pass_animation_dx9::{Dx9Animation, Dx9AnimationKind};
        use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
        use blam_tags::TagFunction;
        use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
        use crate::render::render::FRAME_PART_OFF;
        use crate::render_methods::render_method_submit_dx9::Dx9Depth;

        let vertex = "#version 410 core\nuniform vec4 c[208];\nin vec4 a_POSITION0;\nvoid main() {\n    vec4 p = a_POSITION0;\n    gl_Position = vec4(dot(p, c[0]), dot(p, c[1]), dot(p, c[2]), dot(p, c[3]));\n}\n";
        let pixel = "#version 330\nuniform vec4 c1;\nout vec4 out_color;\nvoid main() { out_color = c1; }\n";
        let mut pass = Dx9DrawPass::new(Dx9VertexStage::Decorator(DecoratorSlot::Rigid), pixel.to_owned(), Dx9Depth::default());
        pass.vertex_source = Some(Arc::from(vertex));
        pass.depth_bias = 0.01;
        pass.constants = vec![(1, [0.0, 0.1, 0.2, 0.3])];
        let mut ramp = H2Function::new(FunctionType::Identity);
        ramp.set_clamp_range(0.0, 1.0).unwrap();
        let animation = Dx9Animation {
            kind: Dx9AnimationKind::Value,
            period: 1.0,
            held_input: None,
            range_input: None,
            function: Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &ramp.to_bytes()).unwrap()),
            moves: Default::default(),
        };
        pass.animated_constants.push((1, 3, vec![animation.clone()]));
        pass.animated_row_values.push((0, 2, vec![animation]));

        let entry = EntryName("h2 transparent");
        let view = FlyingCamera { yaw: 0.4, pitch: -0.1, ..FlyingCamera::default() }.view([64, 64]);
        let second_view = FlyingCamera { yaw: -0.5, ..FlyingCamera::default() }.view([128, 64]);
        let mut transform = IDENTITY_TRANSFORM;
        transform[0] = 2.0;
        transform[9..12].copy_from_slice(&[10.0, -5.0, 2.0]);
        for rigid in [false, true] {
            let rows: H2DecoratorRows = Arc::new(OnceLock::new());
            let usage = TranslatedUse::Decorator { rigid, fade: fade_row(Some(0.1875)), rows: Arc::clone(&rows) };
            let material = H2TranslatedMaterial::new(&pass, entry, 3, usage, &[]).unwrap().with_level_reuse();
            assert!(material.level_bank.is_some());
            // The decals' bias, not the pass's.
            assert_eq!(material.pass_ref.state.bias, h2_depth_bias(DECAL_DEPTH_BIAS));
            assert!(!material.merges_instances(entry));
            assert_eq!(material.shares_stage_bindings(entry), !frame_caches_off(CAMPAIGN_DECORATORS));
            assert!(!material.shares_stage_bindings(EntryName("other")));

            let compare = |view: &View, transform: &[f32; 12], time, instance| {
                let enabled = material.draw_block_for(view, transform, time, instance);
                let (disabled, shares_bindings) = FRAME_PART_OFF.with(|control| {
                    let previous = control.replace(Some(CAMPAIGN_DECORATORS));
                    let result = (material.draw_block_for(view, transform, time, instance), material.shares_stage_bindings(entry));
                    control.set(previous);
                    result
                });
                assert!(!shares_bindings);
                assert_eq!(enabled, disabled);
                enabled
            };
            let before_rows = compare(&view, &transform, 0.25, 7);
            rows.set(HashMap::from([(7, [[0.0, 0.0, -1.0, 0.3], [0.2, 0.5, 0.7, 1.0]])])).unwrap();
            let same_view = compare(&view, &transform, 0.25, 7);
            assert_eq!(before_rows != same_view, rigid);
            assert_eq!(compare(&view, &transform, 0.25, 8), before_rows);
            assert_ne!(compare(&view, &IDENTITY_TRANSFORM, 0.25, 7), same_view);
            assert_ne!(compare(&second_view, &transform, 0.25, 7), same_view);
            assert_ne!(compare(&view, &transform, 0.75, 7), same_view);
            assert_eq!(compare(&view, &transform, 0.25, 7), same_view);
        }
    }

    /// With `BLAM_TEST_H2EK`: Old Mombasa's decorators build meshes,
    /// instances and materials, every placement either drawn or accounted
    /// for; the decorator classes link (the control: no placements, nothing).
    #[test]
    fn kit_decorators_build() {
        use blam_tags::game::GameId;
        let Some(root) = blam_sim::tag_files::test_kits::kit_root(GameId::Halo2) else {
            eprintln!("kit_decorators_build: kit skipped (no Halo 2 kit)");
            return;
        };
        let source = blam_sim::tag_files::test_kits::kit_source_at(root, GameId::Halo2);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let Ok(tag) = reader.load("scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa", "scenario", *b"scnr") else {
            eprintln!("kit_decorators_build: no 03a scenario");
            return;
        };
        let Some(decorators) = Halo2Decorators::read(&tag.root(), "decorators", "decorator palette", "03a") else {
            eprintln!("kit_decorators_build: 03a has no decorators block");
            return;
        };
        let rows: H2DecoratorRows = Arc::new(OnceLock::new());
        let (mut scene, mut notes) = (Vec::new(), Vec::new());
        let built = decorator_drawables(&decorators, &reader, &mut scene, &rows, &mut notes);
        eprintln!("NOTE 03a decorators: {} placements, {} drawn, {} meshes, {} instances, {} materials; notes {:?}", built.placements, built.drawn, built.meshes.len(), built.instances.len(), built.materials, notes.iter().take(8).collect::<Vec<_>>());
        assert!(built.placements > 0 && built.drawn > 0 && !built.meshes.is_empty() && built.materials > 0, "{notes:?}");
        assert!(built.instances.iter().all(|i| i.mesh < built.meshes.len()));
        assert!(built.meshes.iter().all(|m| m.parts.iter().all(|p| (p.material.0 as usize) < scene.len() && p.index_start + p.index_count <= m.indices.len() as u32)));
        let empty = Halo2Decorators::default();
        let none = decorator_drawables(&empty, &reader, &mut Vec::new(), &rows, &mut Vec::new());
        assert_eq!((none.placements, none.meshes.len()), (0, 0));
    }
}

/// The frame's options: the structure's lightmap layer, no PRT, no shadow.
pub const DECORATOR_SET_OPTIONS: H2FrameOptions = H2FrameOptions { default_lights: true, prt: false, self_shadow: false };

/// `frame`'s decorator set when it is Halo 2's.
pub fn halo2_set(frame: &ModelGpuFrame) -> Option<&Arc<DecoratorSet>> {
    frame.preview.decorators.as_ref().filter(|set| set.halo2.is_some())
}

/// What the per-set build made, as a scene: each mesh once, each instance
/// tagged as the object, the models' rows by scene instance.
pub fn drawables_scene(built: DecoratorDrawables, materials: Vec<crate::render_methods::render_method_submit::MaterialEntry>, rows: &H2DecoratorRows) -> Scene {
    let mut scene = Scene { materials, ..Scene::default() };
    let mut bounds: Option<Aabb> = None;
    for desc in built.meshes {
        bounds = Some(match bounds {
            Some(known) => Aabb { min: std::array::from_fn(|k| known.min[k].min(desc.bounds.min[k])), max: std::array::from_fn(|k| known.max[k].max(desc.bounds.max[k])) },
            None => desc.bounds,
        });
        scene.meshes.push(MeshEntry { desc });
    }
    let mut own = HashMap::new();
    for placed in built.instances {
        let at = scene.instances.len() as u32;
        scene.instances.push(Instance {
            mesh: MeshId(placed.mesh as u32),
            transform: placed.transform,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::object(0),
        });
        if let Some(placement_rows) = placed.rows {
            own.insert(at, placement_rows);
        }
    }
    let _ = rows.set(own);
    if let Some(bounds) = bounds {
        scene.bounds = bounds;
    }
    scene
}

/// A Halo 2 decorator set's object draw (module doc).
pub struct H2DecoratorSetDraw {
    pub scene: Scene,
    pub notes: Vec<String>,
    /// Placements read, drawn.
    pub counts: (usize, usize),
}

/// `frame`'s set drawn as a level draws a set's placements, or why not;
/// `None` where `frame` is no Halo 2 decorator set.
pub fn h2_decorator_set_draw(host: &crate::host::Host, source: Option<&TagSource>, frame: &ModelGpuFrame) -> Option<Result<H2DecoratorSetDraw, String>> {
    let set = halo2_set(frame)?;
    let Some(source) = source else { return Some(Err("no editing kit to read the decorator shaders from".to_owned())) };
    let halo2 = set.halo2.as_ref()?;
    let reader = crate::host::loader(host, source);
    let rows: H2DecoratorRows = Arc::new(OnceLock::new());
    let mut materials = Vec::new();
    let mut notes = Vec::new();
    let built = set_preview_drawables(halo2, set.layout.light, set.layout.fade, &shown_types(set, frame), &reader, &mut materials, &rows, &mut notes);
    let counts = (built.placements, built.drawn);
    let scene = drawables_scene(built, materials, &rows);
    Some(Ok(H2DecoratorSetDraw { scene, notes, counts }))
}

impl ObjectDraw for H2DecoratorSetDraw {
    fn name(&self) -> &'static str {
        "Halo 2 decorators"
    }
    fn scene(&self) -> &Scene {
        &self.scene
    }
    /// Every placement, drawn whole (the GL preview holds the fade at 1).
    fn visible(&self) -> VisibleSet {
        VisibleSet { instances: (0..self.scene.instances.len() as u32).map(|i| (i, 1.0)).collect(), objects: Vec::new() }
    }
    fn register(&self, _cache: &mut ShaderCache) {}
    fn bake(&self, _frame: &ModelGpuFrame, _size: [u32; 2]) {}
    /// The decorators' stages drawn from the level's depth form of the
    /// frame's camera (`direct_view`: their bank takes the view's matrix as
    /// the level's).
    fn frame_desc(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> FrameDesc {
        let mut desc = h2_object_frame_with(frame.background, DECORATOR_SET_OPTIONS, &H2FrameFeatures::default());
        for stage in desc.stages.iter_mut().filter(|stage| stage.select.tags == DrawableTags::OBJECT) {
            draw_from_direct_view(stage, frame, size);
        }
        desc
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn notes(&self) -> &[String] {
        &self.notes
    }
}

#[cfg(test)]
mod object_set_tests {
    use super::*;
    use crate::decorators::decorators_halo2::DecoratorInstanceDesc;
    use crate::render::render_mesh::MeshDesc;

    /// The per-set build's meshes and instances become the scene: instances
    /// tagged as the object (the object frame's layer stages select
    /// `OBJECT`), the models' rows keyed by their scene instance. The
    /// control: a quad's instance has no rows.
    #[test]
    fn the_build_becomes_an_object_scene() {
        let mesh = MeshDesc { layout: crate::decorators::decorators_halo2::decorator_layout(), vertices: Arc::from(Vec::new()), indices: Arc::from(Vec::new()), parts: Vec::new(), streams: Vec::new(), bounds: Aabb { min: [0.0; 3], max: [1.0; 3] } };
        let built = DecoratorDrawables {
            meshes: vec![mesh.clone(), mesh],
            instances: vec![
                DecoratorInstanceDesc { mesh: 1, transform: [0.0; 12], cluster: 0, cell: 0, rows: None },
                DecoratorInstanceDesc { mesh: 0, transform: [0.0; 12], cluster: 0, cell: 0, rows: Some([[1.0; 4], [2.0; 4]]) },
            ],
            ..DecoratorDrawables::default()
        };
        let rows: H2DecoratorRows = Arc::new(OnceLock::new());
        let scene = drawables_scene(built, Vec::new(), &rows);
        assert_eq!(scene.meshes.len(), 2);
        assert!(scene.instances.iter().all(|i| i.tags == DrawableTags::OBJECT));
        assert_eq!(scene.instances[1].mesh, MeshId(0));
        let rows = rows.get().expect("the rows are set");
        assert_eq!(rows.get(&1), Some(&[[1.0; 4], [2.0; 4]]));
        assert!(!rows.contains_key(&0), "the control: a quad has no rows");
    }

    /// The Distance card's fade off holds every permutation unfaded (`c53`
    /// at 1); the control, the fade on, keeps the permutation's rate.
    #[test]
    fn fade_off_holds_the_permutations_unfaded() {
        use crate::decorators::decorators_halo2::fade_row;
        use crate::decorators::decorators_halo2::faded;
        let mut set = blam_sim::decorators::decorator_tag_definitions_halo2::Halo2Set::default();
        let mut class = blam_sim::decorators::decorator_tag_definitions_halo2::Class::default();
        class.permutations.push(blam_sim::decorators::decorator_tag_definitions_halo2::Permutation { fade: Some(0.375), ..Default::default() });
        set.classes.push(class);
        let off = faded(&set, false);
        assert_eq!(fade_row(off.classes[0].permutations[0].fade), [0.0, 1.0, 1.0, 1.0]);
        let on = faded(&set, true);
        assert_eq!(on.classes[0].permutations[0].fade, Some(0.375), "the control");
    }

    /// The frame draws the structure's lightmap layer, which the decorator
    /// passes answer (`H2LevelUse::Structure`); the control: the object's
    /// own frame without default lights draws the object lightmap instead.
    #[test]
    fn the_frame_draws_the_structures_lightmap_layer() {
        let entries = |options| -> Vec<&'static str> { h2_object_frame_with([0.0; 3], options, &H2FrameFeatures::default()).stages.iter().map(|s| s.entry.0).collect() };
        let ours = entries(DECORATOR_SET_OPTIONS);
        assert!(ours.contains(&"h2 lightmap"), "{ours:?}");
        let object = entries(H2FrameOptions { default_lights: false, ..DECORATOR_SET_OPTIONS });
        assert!(!object.contains(&"h2 lightmap") && object.contains(&"h2 object lightmap"), "the control: {object:?}");
    }
}
