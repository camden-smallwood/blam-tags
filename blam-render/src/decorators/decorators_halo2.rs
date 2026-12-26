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
//!   (`decorator_set_postprocess` M `0x6AE5E0`,
//!   [`lighting_terms`](blam_sim::decorators::decorators_halo2::placement::lighting_terms));
//!   c204–c206
//!   the placement's rows `[forward·S | left·S | up·S | position]`; c207 the
//!   colour, `w` 1. The vertex shader places the model itself, so a model
//!   here is the set's raw vertices drawn once per placement, its instance
//!   transform those rows.
//! - **A level's floating decal**: a quad on the surface a ray from its
//!   placement meets, as the cache builder lays it (MCC Sapien `0x8067C0`,
//!   `0x804740`); the kit's levels store placements only.
//! - **Quads, and a set's own decals**: the GL preview's `bake_halo_2`, which builds them
//!   as the cache builder does (corner offsets and axes for the vertex
//!   shader to turn), one placement at a time so each vertex takes its own
//!   placement's colour (cut to a byte, no alpha, as `bake_halo_2` packs it).
//!   Their stream positions are counted from the octree's least corner; the
//!   instance carries that corner and the bank shifts the view by it.
//! - **The view's rows** (MCC Sapien `0xA6E660`, the view constants c0–c11):
//!   c4 the eye's right with `w` 1, c5 its up with `w` ½, c7 the eye with
//!   `w` 767.8125 (`0x443FF400`) ([`view_rows`]). `c53` the fade, `(k, 3, 0, 1)` with `k` 0.375, 0.1875,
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
//!   (`DecoratorMaterial`), answering the frame's layer entries.
//! - **The frame**: the object frame's (`h2_object_frame_with`) with the
//!   structure's lightmap layer (`h2 lightmap`, which the decorator passes
//!   answer, as a level draws them in the structure's layers), no PRT, no
//!   self shadow; the decorators are tagged as the object.

use std::collections::HashMap;
use std::sync::Arc;
use blam_shade::interface::{BlockLifetime, TextureKind, ValueType};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render_methods::render_method_definitions_halo2::Halo2Shader;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::render_geometry::{IndexRange, VertexRange};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::{BindingWriter, Bindings};
use crate::rasterizer::rasterizer_vertex_definitions::{StreamStep, VertexAttribute};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{PartChoice, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{StreamDesc, layout_id_with};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_structure::LightKind;
use crate::render::render_stages::{DrawOrder, DrawStage, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet};
use crate::render::views::game_views::Halo2Game;
use crate::render::screen_postprocess_halo2::with_depth_digits;
use crate::render::views::render_player_view_halo2::layer_stage;
use crate::render_methods::dx9_material::{Dx9Material, Dx9Part, Dx9Place, Dx9Rules, layer_entry};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::render_method_submit::{EntryFacts, MaterialSort, Pass, next_revision};
use blam_sim::decorators::decorators_halo2::{DecoratorGroup, Halo2Decorators, RawPlacement, decode_placement, gather_decorators};
use blam_sim::decorators::decorators_halo2::placement::{
    CELL, model_light_row, model_transform, placement_colour, placement_record, root_corner, scatter_halo_2,
};
use crate::effects::decals_halo2::DECAL_DEPTH_BIAS;
use blam_sim::decorators::decorator_tag_definitions_halo2::ClassKind;
use blam_sim::decorators::decorator_tag_definitions_halo2::Halo2Set;
use blam_sim::decorators::decorators_halo2::placement::Record;
use blam_sim::decorators::decorators_halo2::geometry::{QUAD, bake_halo_2, floating_decal, floating_decal_ray, vertex_color};
use blam_sim::decorators::decorators_halo2::projected_decals::ProjectedDecalMesh;
use blam_sim::physics::collision_bsp::CollisionTestFlags;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::decorators::decorators_halo2::DecoratorSlot;
use blam_sim::render::render_primitive_halo2::H2LevelUse;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use crate::render_methods::render_method_submit::MaterialTexture;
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
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_instance::PickId;
use crate::render::render_visibility::VisibleSet;

/// Bytes of one `decorator_layout` vertex.
pub const DECORATOR_STRIDE: u32 = 136;

/// `0xE979C4`: the fade's rate by `fade distance` (close, medium, far).
#[cfg(test)]
pub const FADE_RATES: [f32; 3] = [0.375, 0.1875, 0.125];
/// `0xE979D0`: the fade's offset, 3 for each.
pub const FADE_OFFSET: f32 = 3.0;

const DEFAULT_MODEL_ROWS: [[f32; 4]; 2] = [[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// The vertex a translated decorator (or water) stage reads, every input
/// `shaders::TRANSLATED_FED` feeds at its semantic's location:
/// `POSITION0` (a quad's placement, a model's raw position, a water grid
/// point), the model frame and texcoord, node indices and weights (zero),
/// `TEXCOORD1` (zero), `COLOR0` (the baked colour), `TEXCOORD4` (a quad
/// corner's offset) and `TEXCOORD5` (its axis).
pub(crate) fn decorator_layout() -> VertexLayout {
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
pub(crate) struct DecoratorVertex {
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

/// `c53` for a permutation's fade: `(k, 3, 0, 1)`; none holds the scale at 1.
pub(crate) fn fade_row(rate: Option<f32>) -> [f32; 4] {
    match rate {
        Some(k) => [k, FADE_OFFSET, 0.0, 1.0],
        None => [0.0, 1.0, 1.0, 1.0],
    }
}

/// c7's `w` (`0x443FF400`).
const EYE_W: f32 = 767.8125;

/// c4, c5 and c7 of the view constants (MCC Sapien `0xA6E660`): right `w` 1,
/// up `w` ½, the eye less `shift` (the instance's corner) `w` 767.8125.
pub fn view_rows(view: &View, shift: [f32; 3]) -> [[f32; 4]; 3] {
    let (right, up, _) = view_axes(view);
    let eye = view.position;
    [[right[0], right[1], right[2], 1.0], [up[0], up[1], up[2], 0.5], [eye[0] - shift[0], eye[1] - shift[1], eye[2] - shift[2], EYE_W]]
}

/// c4 to c7 of the view constants (MCC Sapien `0xA6E660`) for vertices
/// counted from the world's origin: right, up, back with `w` 2, and the eye.
pub(crate) fn view_constant_rows(view: &View) -> [[f32; 4]; 4] {
    let (_, _, back) = view_axes(view);
    let [c4, c5, c7] = view_rows(view, [0.0; 3]);
    [c4, c5, [back[0], back[1], back[2], 2.0], c7]
}

/// The bank a decorator draw reads: the level's (`level::engine_bank`) with
/// the view's rows, the fade, and for a model its five rows (c203 and c207
/// from `own`, c204–c206 the transform's rows); for a quad or decal the
/// view-projection and eye shifted by the instance's translation (its
/// stream is counted from there).
pub(crate) fn decorator_bank(view: &View, transform: &[f32; 12], rigid: bool, rows: &[[f32; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS], own: Option<&[[f32; 4]; 2]>, fade: [f32; 4]) -> [[f32; 4]; 208] {
    let bones = bone_rows(transform);
    let (_, _, back) = view_axes(view);
    let mut bank = [[0.0; 4]; 208];
    let projection = view.view_projection();
    for (index, row) in bank.iter_mut().take(4).enumerate() {
        *row = blam_sim::render::render_view::mat_row(&projection, index);
    }
    bank[6] = [back[0], back[1], back[2], 2.0];
    bank[18..18 + rows.len()].copy_from_slice(rows);
    bank[50..53].copy_from_slice(&bones);
    bank[170] = [1.0, 1.0, 1.0, 0.0];
    bank[172] = [1.0, 1.0, 0.0, 0.0];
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

fn bone_rows(transform: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| [transform[r], transform[3 + r], transform[6 + r], transform[9 + r]])
}

fn view_axes(view: &View) -> ([f32; 3], [f32; 3], [f32; 3]) {
    use blam_tags::math::real_math::{cross, unit_above};
    let forward = view.forward;
    let right = unit_above(cross(forward, [0.0, 0.0, 1.0]), 1e-6).unwrap_or([0.0, -1.0, 0.0]);
    (right, cross(right, forward), forward.map(|c| -c))
}

fn write_bank_rows(bytes: &mut [u8], offset: usize, rows: &[[f32; 4]]) {
    if let Some(target) = bytes.get_mut(offset..offset + std::mem::size_of_val(rows)) {
        for (slot, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(rows.as_flattened()) {
            *slot = value.to_le_bytes();
        }
    }
}

const PLACEMENT_LOCATIONS: [u32; 5] = [16, 17, 18, 19, 20];
const PLACEMENT_STRIDE: u32 = 5 * 16;

fn placement_stream(data: Option<VertexRange>) -> StreamDesc {
    StreamDesc::own(VertexLayout {
        stride: PLACEMENT_STRIDE,
        attributes: PLACEMENT_LOCATIONS.into_iter().enumerate()
            .map(|(i, location)| VertexAttribute { location, format: VertexFormat::Float32x4, offset: i as u32 * 16 })
            .collect(),
    }, data, StreamStep::Instance)
}

fn decorator_vertex(vertex: &Arc<ShaderStage>, rigid: bool) -> Result<Arc<ShaderStage>, String> {
    use std::fmt::Write as _;
    let StageSource::Glsl { source, fragment: false } = vertex.source() else {
        return Err("Halo 2 model decorator needs a translated vertex stage".to_owned());
    };
    let mut declarations = String::new();
    let mut source = source.to_string();
    if rigid {
        for (i, location) in PLACEMENT_LOCATIONS.into_iter().enumerate() {
            let _ = writeln!(declarations, "layout(location = {location}) in vec4 decorator_row_{i};");
        }
        let at = source.find('\n').ok_or("missing vertex shader version")?;
        source.insert_str(at + 1, &declarations);
        // Rigid classifications use the same placement in c50–52 and c204–206.
        let registers = [(50, 1), (51, 2), (52, 3), (203, 0), (204, 1), (205, 2), (206, 3), (207, 4)];
        for (register, row) in registers {
            source = source.replace(&format!("baboon_register(material_vertex_c[{register}], draw_vertex_c[{register}])"), &format!("decorator_row_{row}"));
        }
        let signature = "vec4 baboon_row_vertex_c(int at) {";
        let arms = registers.map(|(register, row)| format!("\n    if (at == {register}) return decorator_row_{row};")).concat();
        source = source.replacen(signature, &format!("{signature}{arms}"), 1);
    }
    // This pass fills the complete decorator bank in Draw. A zero lane
    // must not fall back to an unrelated row in the shader's Material bank.
    source = source.replace("baboon_register(material_vertex_c[", "baboon_register(draw_vertex_c[");
    Ok(ShaderStage::new(vertex.label(), StageSource::Glsl { source: source.into(), fragment: false }, vertex.entry()))
}

struct DecoratorMaterial {
    revision: u64,
    inner: Arc<Dx9Material>,
    entry: EntryName,
    pass: PassRef,
    draw_bank: usize,
    material_bank: Option<usize>,
    draw_size: u32,
    rigid: bool,
    fade: [f32; 4],
}

impl MaterialPasses for DecoratorMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| Arc::clone(&self.pass))
    }

    fn facts(&self, entry: EntryName) -> EntryFacts { self.inner.facts(entry) }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind(entry, draw, out);
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        out.block(BlockLifetime::Draw, self.draw_size, &mut |bytes| {
            self.inner.bind_draw(entry, draw, &mut BindingWriter::new(&mut Bindings::default(), Some(bytes)));
            let mut material = Bindings::default();
            if self.material_bank.is_some() {
                self.inner.bind(entry, draw, &mut BindingWriter::new(&mut material, None));
            }
            let mut texture_rows = [[0.0; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS];
            let first = self.draw_bank + 10 * 16;
            if let Some(rows) = bytes.get(first..first + std::mem::size_of_val(&texture_rows)) {
                for (value, word) in texture_rows.as_flattened_mut().iter_mut().zip(rows.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*word);
                }
            }
            if let Some(first) = self.material_bank.map(|bank| bank + 10 * 16)
                && let Some(rows) = material.material.as_ref().and_then(|bytes| bytes.get(first..first + std::mem::size_of_val(&texture_rows)))
            {
                for (value, word) in texture_rows.as_flattened_mut().iter_mut().zip(rows.as_chunks::<4>().0) {
                    if *value == 0.0 {
                        *value = f32::from_le_bytes(*word);
                    }
                }
            }
            let transform = draw.world.instance(draw.instance).transform;
            let rows = decorator_bank(draw.view, &transform, self.rigid, &texture_rows, None, self.fade);
            write_bank_rows(bytes, self.draw_bank, &rows);
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.visit_images(Some(self.entry), visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(self.entry, VertexKind::World, &self.pass);
    }

    fn sort(&self) -> MaterialSort { self.inner.sort() }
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

/// A scene instance the decorators add.
#[derive(Debug, Clone)]
struct DecoratorInstanceDesc {
    /// Into [`DecoratorDrawables::meshes`].
    pub mesh: usize,
    pub transform: [f32; 12],
    /// The octree leaf it is gathered with.
    pub cell: u16,
}

/// What the decorators add to a level's scene.
#[derive(Default)]
struct DecoratorDrawables {
    pub meshes: Vec<MeshDesc>,
    pub instances: Vec<DecoratorInstanceDesc>,
    /// Placements read, placements drawn (a model or a quad), materials.
    pub placements: usize,
    pub drawn: usize,
}

/// One set, read once.
struct SetEntry {
    set: Halo2Set,
    model_vertices: VertexRange,
    model_indices: IndexRange,
    model_ranges: Vec<std::ops::Range<u32>>,
}

impl SetEntry {
    fn new(set: Halo2Set) -> Self {
        let mut vertices = Vec::with_capacity(set.vertices.len() * DECORATOR_STRIDE as usize);
        for v in set.vertices.iter() {
            DecoratorVertex { position: v.position, normal: v.normal, texcoord: v.texcoord, tangent: v.tangent, binormal: v.binormal, ..DecoratorVertex::default() }.write(&mut vertices);
        }
        let mut indices = Vec::new();
        let model_ranges = set.models.iter().map(|range| {
            let first = indices.len() as u32;
            if let Some(triangles) = set.indices.get(range.clone()) {
                indices.extend(triangles.as_chunks::<3>().0.iter()
                    .filter(|triangle| triangle.iter().all(|&i| (i as usize) < set.vertices.len()))
                    .flatten().copied());
            }
            first..indices.len() as u32
        }).collect();
        Self { set, model_vertices: vertices.into(), model_indices: indices.into(), model_ranges }
    }
}

/// Builds the materials of each (shader, slot, fade), pass by pass.
struct DecoratorMaterials<'a> {
    build: &'a MaterialBuild<'a>,
    built: HashMap<(String, DecoratorSlot, u32), Vec<(MaterialId, bool)>>,
}

impl DecoratorMaterials<'_> {
    /// One part per pass of `shader` drawn through `slot` over `range`.
    fn parts(&mut self, sink: &mut SceneSink, shader: &str, slot: DecoratorSlot, fade: [f32; 4], range: std::ops::Range<u32>, sort: [f32; 3]) -> Vec<MeshPart> {
        let build = self.build;
        let key = (shader.to_ascii_lowercase(), slot, fade[0].to_bits());
        let passes = self.built.entry(key).or_insert_with(|| decorator_materials(build, sink, shader, slot, fade));
        passes.iter().map(|&(material, transparent)| {
            let mut part = MeshPart::new(range.start, range.end - range.start, material);
            if transparent {
                part.kind = PartKind::Transparent;
                part.sort = Some(SortPoint { position: sort, farther: 0.0, plane: None });
            }
            part
        }).collect()
    }
}

fn decorator_materials(build: &MaterialBuild<'_>, sink: &mut SceneSink, shader: &str, slot: DecoratorSlot, fade: [f32; 4]) -> Vec<(MaterialId, bool)> {
    let Some(form) = build.tags.noted(build.tags.runtime::<Halo2Shader>((b"shad", shader), &())) else { return Vec::new() };
    let shader_form = SurfaceShader::Halo2(form);
    let rigid = slot == DecoratorSlot::Rigid;
    let layout = if rigid { layout_id_with(&decorator_layout(), &[placement_stream(None)]) } else { decorator_layout().id() };
    // Every decorator draw takes implementation 0 of its passes, whatever the
    // level's lightmaps: the quad, model and decal set-ups write it into the
    // draw before the pass is read (MCC Sapien `0xAA8A30` at `0xAA8A81`,
    // `0xAA8E20` at `0xAA8E2C`, `0xAA9E50` at `0xAA9F1F`). For the lightmap
    // layer that is the per-pixel implementation; `decorator_tex`'s pass
    // `lightmap\decorator` has no other.
    let part = Dx9Part {
        layout: Some(layout),
        classification: Some(slot.classification() as u8),
        light: LightKind::PerPixel,
        ..Dx9Part::default()
    };
    let mut result = Vec::new();
    for turn in 0..Dx9Material::turns(&shader_form, Dx9Place::Structure, &part) {
        let part = Dx9Part { turn, ..part };
        let named = build.tags.key((b"shad", shader)).ok();
        let inner = match guarded_result(build.tags, named.as_ref(), || Dx9Material::for_part(build, &shader_form, Dx9Place::Structure, part, SurfaceInputs::default())) {
            Ok(inner) => inner,
            Err(why) => {
                build.tags.note(format!("decorator shader {shader}: {why}"));
                continue;
            }
        };
        for &layer in H2LevelUse::Structure.layers() {
            let entry = layer_entry(layer);
            let Some(original) = inner.pass(entry, VertexKind::World) else { continue };
            let Some(interface) = &original.interface else { continue };
            let Some(block) = interface.block(BlockLifetime::Draw) else { continue };
            let Some(bank) = block.members.iter().find(|member| member.name == "vertex_c" && member.ty == ValueType::Vec4 && member.count == 208 && member.stride == 16) else { continue };
            let vertex = match decorator_vertex(&original.vertex, rigid) {
                Ok(vertex) => vertex,
                Err(why) => {
                    build.tags.note(format!("decorator shader {shader}: {why}"));
                    continue;
                }
            };
            let material_bank = interface.block(BlockLifetime::Material).and_then(|block| block.members.iter()
                .find(|member| member.name == "vertex_c")).map(|member| member.offset as usize);
            let mut state = original.state.clone();
            state.bias = (Dx9Rules::HALO2.depth_bias)(DECAL_DEPTH_BIAS.offset, DECAL_DEPTH_BIAS.slope_scale);
            let pass = Arc::new(Pass {
                vertex, state, layout: original.layout, rows: original.rows,
                fragment: original.fragment.clone(), interface: original.interface.clone(),
            });
            let material = DecoratorMaterial {
                revision: next_revision(), inner: Arc::clone(&inner), entry, pass,
                draw_bank: bank.offset as usize, material_bank, draw_size: block.size, rigid, fade,
            };
            result.push((sink.material(MaterialEntry { passes: Arc::new(material), origin: None, wants_scope_camera: false }), layer == Dx9Layer::Transparent));
        }
    }
    result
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
fn run_parts(materials: &mut DecoratorMaterials<'_>, run: Option<((usize, usize), u32)>, end: u32, entry: &SetEntry, sink: &mut SceneSink, sort: [f32; 3]) -> Vec<MeshPart> {
    let Some(((class, permutation), start)) = run else { return Vec::new() };
    if end == start {
        return Vec::new();
    }
    let Some(class_entry) = entry.set.classes.get(class) else { return Vec::new() };
    let Some(kind) = class_entry.kind else { return Vec::new() };
    let Some(perm) = class_entry.permutations.get(permutation) else { return Vec::new() };
    let Some(shader) = perm.shader.and_then(|s| entry.set.shaders.get(s)) else { return Vec::new() };
    materials.parts(sink, shader, class_slot(kind), fade_row(perm.fade), start..end, sort)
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
    /// A level's floating decal: the surface it lies on, its place and its
    /// normal.
    pub ground: Option<([f32; 3], [f32; 3])>,
}

/// Where a run of one set's placements stands: the set's palette index,
/// its octree leaf, the octree's least corner (which the
/// records' cells count from) and the leaf's centre less it.
pub struct SetAt {
    pub set_index: u8,
    pub cell: u16,
    pub root: [f32; 3],
    pub local_centre: [f32; 3],
}

/// One set's placements as meshes, materials (pushed into `scene`) and
/// instances (module doc): each model placement one draw of its
/// permutation's model, the quads and decals of the run one mesh.
#[allow(clippy::too_many_arguments)]
fn set_drawables(at: &SetAt, entry: &mut SetEntry, mut placed: Vec<SetPlacement>, materials: &mut DecoratorMaterials<'_>, sink: &mut SceneSink, out: &mut DecoratorDrawables) {
    let SetAt { cell, root, local_centre, .. } = *at;
    placed.sort_by_key(|p| (p.record.class, p.record.permutation));
    for batch in placed.chunk_by(|a, b| (a.record.class, a.record.permutation) == (b.record.class, b.record.permutation)) {
        let record = batch[0].record;
        let Some(class) = entry.set.classes.get(record.class).filter(|class| class.kind == Some(ClassKind::Model)) else { continue };
        let Some(perm) = class.permutations.get(record.permutation) else { continue };
        let Some(range) = entry.model_ranges.get(perm.index).filter(|range| !range.is_empty()) else { continue };
        let Some(shader) = perm.shader.and_then(|index| entry.set.shaders.get(index)) else { continue };
        let parts = materials.parts(sink, shader, DecoratorSlot::Rigid, fade_row(perm.fade), range.clone(), [0.0; 3]);
        let (transparent, opaque): (Vec<_>, Vec<_>) = parts.into_iter().partition(|part| part.kind == PartKind::Transparent);
        if transparent.is_empty() && opaque.is_empty() {
            continue;
        }
        let mut bytes = Vec::with_capacity(batch.len() * PLACEMENT_STRIDE as usize);
        let mut bounds = Aabb::EMPTY;
        let mut placements = Vec::new();
        let source_bounds = Aabb::from_points(range.clone().filter_map(|i| entry.model_indices.get(i)).map(|i| entry.set.vertices[i as usize].position));
        for placed in batch {
            let Some((position, light)) = placed.model else { continue };
            let transform = model_transform(&placed.record, perm.align_to_normal, placed.record.scale(perm.scale), position);
            let [r, g, b] = placed.colour;
            let [a, b_row, c] = bone_rows(&transform);
            let placed_bounds = transform_bounds(source_bounds, &transform);
            if !transparent.is_empty() {
                placements.push((bytes.len() as u32, position, placed_bounds));
            }
            bytes.extend([light, a, b_row, c, [r, g, b, 1.0]].into_iter().flatten().flat_map(f32::to_le_bytes));
            bounds = bounds.union(placed_bounds);
            out.drawn += 1;
        }
        if bytes.is_empty() {
            continue;
        }
        let placements_data = VertexRange::from(bytes);
        let mut model = |parts, bounds, data| {
            let mesh = MeshDesc::new(decorator_layout(), entry.model_vertices.clone(), entry.model_indices.clone(), parts, bounds)
                .with_streams(vec![placement_stream(Some(data))]);
            out.instances.push(DecoratorInstanceDesc { mesh: out.meshes.len(), transform: IDENTITY_TRANSFORM, cell });
            out.meshes.push(mesh);
        };
        if !opaque.is_empty() {
            model(opaque, bounds, placements_data.clone());
        }
        // One transparent queue node per placement; its template turns
        // share its slot and index range, so the sorter keeps them together.
        for (offset, position, bounds) in placements {
            let parts = transparent.iter().map(|part| {
                let mut part = part.clone();
                part.sort = Some(SortPoint { position, farther: 0.0, plane: None });
                part
            }).collect();
            let data = VertexRange { buffer: placements_data.buffer.clone(), offset, len: PLACEMENT_STRIDE };
            model(parts, bounds, data);
        }
    }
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
            continue;
        }
        // A quad or decal: the GL preview's bake of this one record.
        if run.is_none_or(|(key, _)| key != (class, permutation)) {
            let end = quad_indices.len() as u32;
            quad_parts.extend(run_parts(materials, run.take(), end, entry, sink, local_centre));
            run = Some(((class, permutation), quad_indices.len() as u32));
        }
        let base = (quad_bytes.len() / DECORATOR_STRIDE as usize) as u32;
        let packed = vertex_color(colour);
        if let Some((ground, normal)) = p.ground {
            let plate = perm.shader.and_then(|shader| entry.set.plates.get(shader)).and_then(Option::as_ref);
            let Some(corners) = floating_decal(plate, perm, &p.record, ground, normal) else { continue };
            for (position, texcoord) in corners {
                let position = std::array::from_fn(|axis| position[axis] - root[axis]);
                DecoratorVertex { position, normal, texcoord, color: packed, ..DecoratorVertex::default() }.write(&mut quad_bytes);
                quad_points.push(position);
            }
            quad_indices.extend(QUAD.map(|corner| base + corner));
            out.drawn += 1;
            continue;
        }
        entry.set.records = vec![p.record];
        let baked = bake_halo_2(&entry.set, 1.0);
        if baked.vertices.len() != baked.decorator_stream.len() {
            continue;
        }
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
    quad_parts.extend(run_parts(materials, run.take(), end, entry, sink, local_centre));
    if !quad_parts.is_empty() && !quad_indices.is_empty() {
        out.meshes.push(MeshDesc::new(decorator_layout(), quad_bytes, quad_indices, quad_parts, Aabb::from_points(quad_points)));
        let transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, root[0], root[1], root[2]];
        out.instances.push(DecoratorInstanceDesc { mesh: out.meshes.len() - 1, transform, cell });
    }
}

fn transform_bounds(bounds: Aabb, transform: &[f32; 12]) -> Aabb {
    Aabb::from_points((0..8).map(|corner| {
        let point = std::array::from_fn(|axis| if corner & (1 << axis) == 0 { bounds.min[axis] } else { bounds.max[axis] });
        blam_tags::math::matrix_math::transform_point(transform, point)
    }))
}

/// `set` as the GL preview draws it: with the Distance card's fade off no
/// permutation fades (`c53` held at 1, as `h2::prt` leaves it); on, each
/// its own `fade distance`.
fn faded(mut set: Halo2Set, fade: bool) -> Halo2Set {
    if !fade {
        for permutation in set.classes.iter_mut().flat_map(|class| class.permutations.iter_mut()) {
            permutation.fade = None;
        }
    }
    set
}

fn set_preview_drawables(cx: &LoadCx<'_>, materials: &mut DecoratorMaterials<'_>, sink: &mut SceneSink) -> DecoratorDrawables {
    use blam_sim::decorators::decorators_halo2::geometry::PREVIEW_MODEL_LIGHT;
    use blam_sim::decorators::decorators_halo2::geometry::placement_color;
    let mut out = DecoratorDrawables::default();
    let Some(path) = cx.object.and_then(|object| object.objects.get(ObjectIndex(0))).and_then(|row| row.name.as_deref()) else { return out };
    let address = (b"DECR", path);
    if !cx.tags.exists(address) {
        return out;
    }
    let Some(set) = cx.tags.noted(cx.tags.runtime::<Halo2Set>(address, &())) else { return out };
    let set = faded((*set).clone(), cx.decorators.fade);
    let placements: Vec<SetPlacement> = scatter_halo_2(&set, *cx.decorators).into_iter()
        .filter_map(|record| {
            let class = set.classes.get(record.class)?;
            let permutation = class.permutations.get(record.permutation)?;
            let colour = placement_color(permutation, &record, cx.decorators.light);
            Some(SetPlacement { record, colour, model: (class.kind == Some(ClassKind::Model)).then(|| (record.position(), PREVIEW_MODEL_LIGHT)), ground: None })
        })
        .collect();
    let mut entry = SetEntry::new(set);
    out.placements = placements.len();
    let at = SetAt { set_index: 0, cell: 0, root: [0.0; 3], local_centre: [0.0; 3] };
    set_drawables(&at, &mut entry, placements, materials, sink, &mut out);
    out
}

/// The front of the level's structure or instances that a floating decal's
/// ray meets (MCC Sapien `0x804740`, collision flags `0x800005`).
fn decal_ground(level: &LoadedLevel, placed: &Placed) -> Option<([f32; 3], [f32; 3])> {
    let position = decode_placement(0, &DecoratorGroup::default(), &placed.raw, placed.corner).position;
    let ([x, y, z], [i, j, k]) = floating_decal_ray(position, &placed.record);
    let hit = level.collision.test_vector(level.active, RealPoint3d { x, y, z }, RealVector3d { i, j, k }, CollisionTestFlags::front_facing())?;
    Some((hit.point.to_array(), [hit.normal.i, hit.normal.j, hit.normal.k]))
}

fn decorator_drawables(cx: &LoadCx<'_>, level: &LoadedLevel, decorators: &Halo2Decorators, materials: &mut DecoratorMaterials<'_>, sink: &mut SceneSink) -> Result<DecoratorDrawables, LoadError> {
    let mut out = DecoratorDrawables::default();
    let root = root_corner(decorators);
    let mut sets: HashMap<u8, Option<SetEntry>> = HashMap::new();
    for (cell, corner) in decorators.leaf_cells() {
        cx.cancel.check()?;
        let Some(c) = decorators.cells.get(usize::from(cell)) else { continue };
        // A cell's placements by set, in group order. The cluster a group
        // stores is never read: the leaf is what the engine gathers by.
        let mut by_set: Vec<(u8, Vec<Placed>)> = Vec::new();
        for gi in c.group_start..c.group_start + u32::from(c.group_count) {
            let Some(group) = decorators.groups.get(gi as usize) else { break };
            let Some(set_index) = group.set else { continue };
            let Some(block) = group.cache_block.and_then(|b| decorators.cache_blocks.get(usize::from(b))) else { continue };
            for k in group.start..group.start.saturating_add(group.count) {
                let Some(raw) = block.placements.get(usize::from(k)) else { break };
                out.placements += 1;
                let placed = Placed { group: gi as usize, record: placement_record(raw, corner, root), raw: *raw, corner };
                match by_set.iter_mut().find(|(key, _)| *key == set_index) {
                    Some((_, list)) => list.push(placed),
                    None => by_set.push((set_index, vec![placed])),
                }
            }
        }
        for (set_index, placed) in by_set {
            let Some(entry) = set_entry(cx, decorators, &mut sets, set_index) else { continue };
            // Each placement's colour, and a model's place and light row.
            let placements: Vec<SetPlacement> = placed
                .iter()
                .filter_map(|p| {
                    let class_entry = entry.set.classes.get(p.record.class)?;
                    let perm = class_entry.permutations.get(p.record.permutation)?;
                    let colour = placement_colour(perm.tints, perm.base_map_tint, perm.lightmap_tint, p.record.tint, p.raw.tint, p.raw.lightmap);
                    let model = (class_entry.kind == Some(ClassKind::Model)).then(|| {
                        let decoded = decode_placement(p.group as u32, &decorators.groups[p.group], &p.raw, p.corner);
                        (decoded.position, model_light_row(decoded.light_direction, decoded.light_scale, entry.set.light_terms))
                    });
                    let ground = match class_entry.kind {
                        // Its ray finds the surface; one that meets none is not built.
                        Some(ClassKind::FloatingDecal) => Some(decal_ground(level, p)?),
                        // Cut from the boxes of `decals`, never from a
                        // placement: `projected_decal_drawables`.
                        Some(ClassKind::ProjectedDecal) => return None,
                        _ => None,
                    };
                    Some(SetPlacement { record: p.record, colour, model, ground })
                })
                .collect();
            let at = SetAt { set_index, cell, root, local_centre: std::array::from_fn(|k| corner[k] + CELL * 0.5 - root[k]) };
            set_drawables(&at, entry, placements, materials, sink, &mut out);
        }
    }
    for decals in level.assembly.halo2().map_or(&[][..], |assembly| assembly.projected_decals.as_slice()) {
        cx.cancel.check()?;
        if let Some(entry) = set_entry(cx, decorators, &mut sets, decals.set) {
            projected_decal_drawables(decals, &entry.set, root, materials, sink, &mut out);
        }
    }
    Ok(out)
}

/// A palette row's set, read once.
fn set_entry<'a>(cx: &LoadCx<'_>, decorators: &Halo2Decorators, sets: &'a mut HashMap<u8, Option<SetEntry>>, index: u8) -> Option<&'a mut SetEntry> {
    let entry = sets.entry(index).or_insert_with(|| {
        let tag = decorators.palette.get(usize::from(index)).and_then(Option::as_ref)?;
        cx.tags.noted(cx.tags.runtime::<Halo2Set>(tag, &())).map(|set| SetEntry::new((*set).clone()))
    });
    entry.as_mut()
}

/// One group's projected decals as one draw, by the set-up that floating
/// decals have too (MCC Sapien `0x820280` gives both `0xAA8A30`).
fn projected_decal_drawables(decals: &ProjectedDecalMesh, set: &Halo2Set, root: [f32; 3], materials: &mut DecoratorMaterials<'_>, sink: &mut SceneSink, out: &mut DecoratorDrawables) {
    let Some(perm) = set.classes.get(decals.class).and_then(|class| class.permutations.get(decals.permutation)) else { return };
    let Some(shader) = perm.shader.and_then(|index| set.shaders.get(index)) else { return };
    let count = decals.vertices.len() as u32;
    let local_centre = std::array::from_fn(|k| decals.corner[k] + CELL * 0.5 - root[k]);
    let parts = materials.parts(sink, shader, DecoratorSlot::Decal, fade_row(perm.fade), 0..count, local_centre);
    if parts.is_empty() {
        return;
    }
    let mut bytes = Vec::with_capacity(decals.vertices.len() * DECORATOR_STRIDE as usize);
    let mut points = Vec::with_capacity(decals.vertices.len());
    for vertex in &decals.vertices {
        let position = std::array::from_fn(|axis| vertex.position[axis] - root[axis]);
        let [r, g, b] = vertex.color;
        DecoratorVertex { position, texcoord: vertex.texcoord, color: [r, g, b, 0.0], ..DecoratorVertex::default() }.write(&mut bytes);
        points.push(position);
    }
    let indices: Vec<u32> = (0..count).collect();
    let transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, root[0], root[1], root[2]];
    out.instances.push(DecoratorInstanceDesc { mesh: out.meshes.len(), transform, cell: decals.cell });
    out.meshes.push(MeshDesc::new(decorator_layout(), bytes, indices, parts, Aabb::from_points(points)));
    out.drawn += 1;
}

/// Halo 2's octree decorator cells or a set stood on the preview patch.
pub struct Halo2DecoratorLayer {
    slots: Vec<u32>,
    /// By octree leaf, what stands in it; empty for a set on its own.
    cells: HashMap<u16, Vec<u32>>,
}

/// What [`GameFrame::visible`](crate::render::render_game_frame::GameFrame::visible)
/// gathers a level's decorators with.
pub struct Halo2DecoratorCells {
    assembly: Arc<LevelAssembly>,
    cells: HashMap<u16, Vec<u32>>,
}

impl Halo2DecoratorCells {
    /// The instances `render_submit_decorators` (tag_test `0x6BE220`) draws for
    /// `view`: those of every leaf near the camera and inside the frustum,
    /// whatever clusters the camera sees.
    pub fn gather(&self, view: &View) -> Vec<u32> {
        let decorators = self.assembly.halo2().and_then(|assembly| assembly.decorators.as_ref());
        decorators.map_or_else(Vec::new, |decorators| gather_decorators(decorators, &self.cells, view))
    }
}

impl Halo2DecoratorLayer {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let build = cx.materials()?;
        let mut materials = DecoratorMaterials { build, built: HashMap::new() };
        let built = if let Some(level) = cx.level {
            let Some(decorators) = level.assembly.halo2().and_then(|assembly| assembly.decorators.as_ref()) else { return Ok(None) };
            decorator_drawables(cx, level, decorators, &mut materials, sink)?
        } else {
            set_preview_drawables(cx, &mut materials, sink)
        };
        let meshes: Vec<_> = built.meshes.into_iter().map(|desc| sink.mesh(desc)).collect();
        let mut slots = Vec::new();
        let mut cells: HashMap<u16, Vec<u32>> = HashMap::new();
        for (i, row) in built.instances.into_iter().enumerate() {
            let Some(&mesh) = meshes.get(row.mesh) else { continue };
            let slot = sink.instance(Instance {
                mesh, transform: row.transform, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(),
                cluster: None, tags: DrawableTags::DECORATOR,
                pick: PickId::new(pick_kind::DECORATOR, i as u32), object: None, parts: PartChoice::All, layer: Layer::Decorators,
            });
            slots.push(slot);
            if cx.level.is_some() {
                cells.entry(row.cell).or_default().push(slot);
            }
        }
        Ok((!slots.is_empty()).then_some(Self { slots, cells }))
    }

    /// Hands the leaves of a level over to its frame.
    pub fn take_cells(&mut self, level: &LoadedLevel) -> Halo2DecoratorCells {
        Halo2DecoratorCells { assembly: Arc::clone(&level.assembly), cells: std::mem::take(&mut self.cells) }
    }

    fn push(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, warm: bool) {
        let visible: Vec<_> = self.slots.iter().filter(|&&slot| warm || cx.visible.set.contains(slot)).map(|&slot| (slot, 1.0)).collect();
        if visible.is_empty() {
            return;
        }
        let view = Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(visible, Vec::new())), viewport: None });
        for (layer, slot, id, color, order) in [
            (Dx9Layer::Texaccum, Halo2Slot::TexAccum, StageId::TexAccum, TargetRef::Frame(crate::render::render_frame_ids::TargetId::TexAccum), DrawOrder::StateSorted),
            (Dx9Layer::LightAlbedo, Halo2Slot::TexAccum, StageId::LightAlbedo, TargetRef::Frame(crate::render::render_frame_ids::TargetId::TexAccum), DrawOrder::StateSorted),
            (Dx9Layer::Lightmap, Halo2Slot::Decorators, StageId::Decorators, TargetRef::Ldr, DrawOrder::StateSorted),
            (Dx9Layer::Environment, Halo2Slot::Environment, StageId::Environment, TargetRef::Ldr, DrawOrder::StateSorted),
            (Dx9Layer::SelfIllumination, Halo2Slot::SelfIllumination, StageId::SelfIllumination, TargetRef::Ldr, DrawOrder::StateSorted),
            (Dx9Layer::Overlay, Halo2Slot::Overlay, StageId::Overlay, TargetRef::Ldr, DrawOrder::StateSorted),
        ] {
            let draw = DrawStage { select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::Opaque }, entry: layer_entry(layer), order, ..DrawStage::default() };
            let stage = if layer == Dx9Layer::Lightmap {
                with_depth_digits(layer_stage(id, draw))
            } else if color == TargetRef::Ldr {
                layer_stage(id, draw)
            } else {
                StageDesc {
                    targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                    ..StageDesc::draw(id, draw)
                }
            };
            out.push(slot, StageDesc { view: Some(Arc::clone(&view)), ..stage });
        }
    }
}

impl LayerOutput for Halo2DecoratorLayer {
    fn rebase(&mut self, at: SceneBase) {
        for slot in self.slots.iter_mut().chain(self.cells.values_mut().flatten()) {
            *slot += at.instance;
        }
    }
}

impl FrameFeature<Halo2Game> for Halo2DecoratorLayer {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.push(cx, out, false);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.push(cx, out, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        use blam_sim::camera::camera_rules::CameraRules;
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { yaw: 0.4, pitch: -0.1, ..FlyingCamera::default() }.view(&CameraRules::HALO2, [64, 64]);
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
        assert_eq!((bank[4][3], bank[5][3], bank[7][3]), (1.0, 0.5, 767.8125));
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
    fn model_placement_rows_override_both_reads_of_the_transform() {
        let stage = ShaderStage::new("decorator", StageSource::Glsl {
            source: "#version 450 core\nvec4 baboon_row_vertex_c(int at) { return vec4(0); }\nvoid main() { gl_Position = baboon_register(material_vertex_c[50], draw_vertex_c[50]); }".into(),
            fragment: false,
        }, "main");
        let instanced = decorator_vertex(&stage, true).expect("a translated vertex");
        let source = instanced.source().text();
        assert!(source.contains("gl_Position = decorator_row_1"));
        assert!(source.contains("if (at == 204) return decorator_row_1"));
        let stream = placement_stream(None);
        assert_eq!(stream.layout.stride, 80);
        assert_eq!(stream.layout.attributes[4].offset, 64);
    }
}
