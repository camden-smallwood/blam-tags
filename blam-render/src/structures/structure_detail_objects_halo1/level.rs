//! Halo CE's baked detail objects on the wgpu renderer: CE-E's decode of
//! `sbsp.detail objects` (`structures::structure_detail_objects_halo1`)
//! drawn as the game draws them (2-ce §4.3, `structure_render_detail_objects`
//! MCC `0x891C10`, pass 20).
//!
//! - Cells of 8 units; the camera's cell is `int(camera / 8 − 0.5)` per
//!   axis (truncation); drawn: the cells within one of it on every axis
//!   (at most 27 per layer), culled against the view's frustum.
//! - Four shared corners and a 20-byte record per blade: position, color,
//!   and the sprite and type bytes the kit vertex shader reads.
//! - `vsh/detail_object_type0.vsh` (screen-facing) or `type1` (viewer-
//!   facing) by the collection's `collection type`; pixel
//!   `fx/eff_normal_tint_alpha_blend.psh` (`eff_common.h`'s `void
//!   main(PS_INPUT i, out float4 oColor)`, translated like the rest); texture
//!   0 the collection's sprite plate, clamped, trilinear.
//! - Constants: c13 = (255.01, 0, 1, 1); c14 = (8, 8, 8, 0.4); c15–c18 the
//!   corners (1, 1, 0.5, 0), (0, 1, −0.5, 0), (0, 0, −0.5, 1), (1, 0, 0.5,
//!   1); c19 + type = (far/(far − near), −1/(far − near), bitmap width ×
//!   size, bitmap height × size); c27/c28 the eye's right and up; c29 + n
//!   sprite n's (left, top, right − left, bottom − top), every sequence's
//!   sprites in order.
//! - State: cull none; RGB written; blend SRCALPHA, INVSRCALPHA; no alpha
//!   test; depth GE, not written.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1DetailCollection, Halo1LevelAssembly};

use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::link_dx9::VERTEX_BANK;
use blam_shade::shader_library::{Halo1Vertex, PassRequest};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_shade::uniform_writer::UniformWriter;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::tag_files::Tags;
use blam_tags_definitions::runtime::TagReference;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::PartChoice;
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::views::game_views::Halo1Game;
use crate::render_methods::material_build::{MaterialBuild, fault_text};
use crate::render_methods::render_method_submit::{EntryFacts, MaterialId, ObjectRows, Pass, Sharing, ViewVariant, next_revision};
use blam_sim::structures::structure_detail_objects_halo1::{camera_cell, cell_drawn};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::PassState;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::{StreamStep, VertexFormat, VertexLayout, attribute, location};
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::{StreamDesc, layout_id_with};
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::DrawStage;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_stages::StageDesc;
use crate::render::render_visibility::VisibleSet;

/// The detail objects' pass.
pub const DETAIL_OBJECTS: EntryName = EntryName("ce detail objects");
/// Their instances' tag: drawn only by their own stage.
pub const DETAIL_TAG: DrawableTags = DrawableTags::CE_DETAIL_OBJECT;
/// The pick kind of a detail-object cell's instances.
pub const DETAIL_PICK_KIND: u8 = 9;

/// XYZ (12 bytes), RGBA8 (4 bytes) and frame/type (two bytes plus padding).
const DETAIL_STRIDE: u32 = 20;

const DETAILOBJ_OFFSET: u32 = 13;
const CORNER_DATA: u32 = DETAILOBJ_OFFSET + 2;
const TYPE_DATA: u32 = 19;
const EYE_XFORM: u32 = 27;
const FRAME_DATA: u32 = 29;
/// The register array's size (`k_max_vertex_shader_constants`).
pub const REGISTERS: u32 = 218;
/// Types fit between c19 and the eye rows at c27.
const MAXIMUM_TYPES: usize = (EYE_XFORM - TYPE_DATA) as usize;

/// The detail objects' pixel stage (2-ce §4.3).
pub const DETAIL_PIXEL: &str = "eff_normal_tint_alpha_blend.psh";

/// c15–c18 (2-ce §4.3).
const CORNERS: [[f32; 4]; 4] = [[1.0, 1.0, 0.5, 0.0], [0.0, 1.0, -0.5, 0.0], [0.0, 0.0, -0.5, 1.0], [1.0, 0.0, 0.5, 1.0]];

fn corner_layout() -> VertexLayout {
    VertexLayout { stride: 4, attributes: vec![attribute("NORMAL0", VertexFormat::Float32, 0)] }
}

fn detail_layout() -> VertexLayout {
    VertexLayout {
        stride: DETAIL_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("COLOR0", VertexFormat::Unorm8x4, 12),
            attribute("COLOR1", VertexFormat::Unorm8x4, 16),
        ],
    }
}

fn write_detail(position: [f32; 3], [r, g, b]: [u8; 3], frame: u8, kind: u8, out: &mut Vec<u8>) {
    for value in position {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&[r, g, b, 255, frame, kind, 0, 255]);
}

/// The kit shader reads one D3DCOLOR containing the sprite, type and corner.
/// Replace only its input assembly so the same shader draws four shared corners.
fn detail_vertex(vertex: &ShaderStage) -> Result<Arc<ShaderStage>, String> {
    let StageSource::Glsl { source, fragment: false } = vertex.source() else {
        return Err("detail objects: expected a linked DX9 vertex shader".to_owned());
    };
    let prefix = format!("layout(location = {}) in vec4 ", location("COLOR1"));
    let input = source.lines().find(|line| line.starts_with(&prefix)).ok_or("detail objects: COLOR1 is missing")?;
    let name = input[prefix.len()..].trim_end_matches(';');
    let declaration = format!("{prefix}detail_data;\nlayout(location = {}) in float detail_corner;\nvec4 {name};", location("NORMAL0"));
    let call = "    baboon_stage_main();";
    if !source.contains(call) {
        return Err("detail objects: DX9 vertex entry is missing".to_owned());
    }
    let source = source.replacen(input, &declaration, 1).replacen(
        call, &format!("    {name} = vec4(detail_data.xy, detail_corner / 255.0, detail_data.w);\n{call}"), 1,
    );
    Ok(ShaderStage::new("Halo CE detail object vertex", StageSource::Glsl { source: source.into(), fragment: false }, vertex.entry()))
}

/// The pass state (module doc).
pub fn detail_state() -> PassState {
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
        cull: CullKey::NONE,
        write_mask: [rgb; 4],
        ..PassState::opaque()
    }
}

/// A collection's sprite plate: each sprite's rectangle in sequence order,
/// each sequence's page, and each page's size.
struct SpritePlate {
    sprites: Vec<[f32; 4]>,
    sequence_pages: Vec<usize>,
    page_sizes: Vec<[f32; 2]>,
}

fn read_plate(tags: &Tags, reference: &TagReference) -> Result<SpritePlate, String> {
    let tag = tags.tag(reference).map_err(|error| error.to_string())?;
    let root = tag.root();
    let mut plate = SpritePlate { sprites: Vec::new(), sequence_pages: Vec::new(), page_sizes: Vec::new() };
    for sequence in root.elements("sequences") {
        let sprites = sequence.elements("sprites");
        plate.sequence_pages.push(sprites.first().and_then(|s| s.read_int_any("bitmap index")).map_or(0, |i| usize::try_from(i).unwrap_or(0)));
        for sprite in sprites {
            let r = |name: &str| sprite.read_real(name).unwrap_or(0.0);
            plate.sprites.push([r("left"), r("top"), r("right") - r("left"), r("bottom") - r("top")]);
        }
    }
    for bitmap in root.elements("bitmaps") {
        let size = |name: &str| bitmap.read_int_any(name).unwrap_or(0) as f32;
        plate.page_sizes.push([size("width"), size("height")]);
    }
    Ok(plate)
}

/// One collection's material on one page of its sprite plate.
struct CeDetailMaterial {
    revision: u64,
    pass: PassRef,
    bytes: Vec<u8>,
    camera_offsets: [usize; 8],
    textures: Vec<MaterialTexture>,
}

impl std::fmt::Debug for CeDetailMaterial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CeDetailMaterial").finish_non_exhaustive()
    }
}

impl CeDetailMaterial {
    fn bindings(&self) -> impl Iterator<Item = (u32, TextureKind, &MaterialTexture)> {
        self.pass.interface.iter().flat_map(|interface| &interface.textures).zip(&self.textures)
            .map(|(binding, texture)| (crate::render_methods::shader_pass::texture_index(binding), binding.kind, texture))
    }
}

impl MaterialPasses for CeDetailMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == DETAIL_OBJECTS).then(|| self.pass.clone())
    }

    fn facts(&self, _: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false }
    }

    fn bind(&self, _: EntryName, _: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        for (index, kind, texture) in self.bindings() {
            out.texture(index, texture, kind);
        }
    }

    fn bind_draw(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        out.block(BlockLifetime::Draw, self.bytes.len() as u32, &mut |bytes| {
            bytes.copy_from_slice(&self.bytes);
            let matrix = draw.view.view_projection();
            let camera = draw.view.view;
            let right = blam_tags::math::real_math::unit_or_unchanged([camera[0][0], camera[1][0], camera[2][0]]);
            let up = blam_tags::math::real_math::cross(right, blam_tags::math::real_math::unit_or_unchanged(draw.view.forward));
            let rows = (0..4).map(|row| blam_sim::render::render_view::mat_row(&matrix, row))
                .chain(crate::render_methods::dx9_material::ce_eye_rows(draw.view))
                .chain([[right[0], right[1], right[2], 0.0], [up[0], up[1], up[2], 0.0]]);
            for (offset, values) in self.camera_offsets.into_iter().zip(rows) {
                if let Some(row) = bytes.get_mut(offset..offset + 16) {
                    for (word, value) in row.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                        *word = value.to_le_bytes();
                    }
                }
            }
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for (_, kind, texture) in self.bindings() {
            visit(texture, kind);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(DETAIL_OBJECTS, VertexKind::World, &self.pass);
    }
}

/// The level's detail objects, placed.
#[derive(Debug, Default)]
pub struct CeDetailObjects {
    cells: Vec<(u32, [i16; 3], Aabb)>,
    patch: bool,
}

impl CeDetailObjects {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if let Some(assembly) = cx.level.and_then(|level| level.assembly.halo1()) {
            return build_level(cx, sink, assembly);
        }
        super::object::build_patch(cx, sink)
    }

    fn push(&self, view: &View, all: bool, out: &mut StageList<Halo1Game>) {
        let cell = camera_cell(view.position);
        let planes = view.frustum();
        let instances: Vec<_> = self.cells.iter().filter(|(_, center, bounds)| {
            all || ((self.patch || cell_drawn(*center, cell)) && planes.iter().all(|[x, y, z, d]| {
                let n = [*x, *y, *z];
                let nearest: f32 = (0..3).map(|i| n[i] * if n[i] >= 0.0 { bounds.min[i] } else { bounds.max[i] }).sum();
                nearest <= *d
            }))
        }).map(|&(slot, _, _)| (slot, 1.0)).collect();
        if !instances.is_empty() {
            out.push(Halo1Slot::DetailObjects, ce_detail_stage(*view, instances));
        }
    }
}

impl LayerOutput for CeDetailObjects {
    fn rebase(&mut self, at: SceneBase) {
        for (slot, _, _) in &mut self.cells {
            *slot += at.instance;
        }
    }
}

impl FrameFeature<Halo1Game> for CeDetailObjects {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.push(&cx.input.view, false, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.push(&cx.input.view, true, out);
    }
}

pub fn ce_detail_stage(view: View, instances: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        view: Some(Arc::new(StageView { view, visible: Some(VisibleSet::new(instances, Vec::new())), viewport: None })),
        ..StageDesc::draw(StageId::DetailObjects, DrawStage { select: Select { tags: DETAIL_TAG, pass: PassFilter::All }, entry: DETAIL_OBJECTS, order: DrawOrder::StateSorted, ..DrawStage::default() })
    }
}

/// What a type's alpha is at the eye and what it gains with each unit. A type
/// that ends where it starts to fade is not seen (Sapien 0x627660).
fn fade_row(near: f32, far: f32) -> [f32; 2] {
    let span = far - near;
    let slope = if span > 0.0 { span.recip() } else { span };
    [far * slope, -slope]
}

fn detail_material(build: &MaterialBuild<'_>, collection: &Halo1DetailCollection, plate: &SpritePlate, page: usize) -> Result<CeDetailMaterial, String> {
    let file = if collection.screen_facing { "detail_object_type0.vsh" } else { "detail_object_type1.vsh" };
    let linked = build.shaders.pass(&PassRequest::Halo1 {
        vertex: Halo1Vertex::Kit(file.to_owned()), file: DETAIL_PIXEL.to_owned(), entry: "main".to_owned(), alpha_reference: None,
    }).map_err(|fault| fault_text(&fault))?;
    let vertex = detail_vertex(&linked.vertex)?;
    let block = linked.interface.block(BlockLifetime::Draw).ok_or("detail objects: vertex registers are missing")?;
    let bank = block.members.iter().find(|member| member.name == VERTEX_BANK && member.count > EYE_XFORM + 1)
        .ok_or("detail objects: the vertex bank does not hold the eye rows")?;
    // c0 to c5 the view's (its matrix, the eye and the way it looks, as
    // MCC Sapien 0x4C2990 uploads them), c27 and c28 the eye's right and up.
    let camera_offsets = [0, 1, 2, 3, 4, 5, EYE_XFORM, EYE_XFORM + 1].map(|index| (bank.offset + index * bank.stride) as usize);
    let mut bytes = vec![0u8; block.size as usize];
    let mut writer = UniformWriter::new(block, &mut bytes);
    writer.write_register(VERTEX_BANK, DETAILOBJ_OFFSET, [255.01, 0.0, 1.0, 1.0]);
    writer.write_register(VERTEX_BANK, DETAILOBJ_OFFSET + 1, [8.0, 8.0, 8.0, 0.4]);
    for (k, &corner) in CORNERS.iter().enumerate() {
        writer.write_register(VERTEX_BANK, CORNER_DATA + k as u32, corner);
    }
    for (t, kind) in collection.types.iter().enumerate().take(MAXIMUM_TYPES) {
        let [a, b] = fade_row(kind.near_fade_distance, kind.far_fade_distance);
        let sequence_page = usize::try_from(kind.sequence_index).ok().and_then(|s| plate.sequence_pages.get(s)).copied().unwrap_or(0);
        let [w, h] = plate.page_sizes.get(sequence_page).copied().unwrap_or([0.0; 2]);
        writer.write_register(VERTEX_BANK, TYPE_DATA + t as u32, [a, b, w * kind.size, h * kind.size]);
    }
    for (n, &sprite) in plate.sprites.iter().enumerate().take((REGISTERS - FRAME_DATA) as usize) {
        writer.write_register(VERTEX_BANK, FRAME_DATA + n as u32, sprite);
    }
    let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
    let textures = linked.interface.textures.iter().map(|binding| {
        collection.sprite_plate.as_ref().filter(|_| binding.name == "s0")
            .and_then(|plate| build.tags.noted(build.tags.key(plate)))
            .and_then(|key| build.textures.get(build.tags, &BitmapUse::Tag(key), page as u32, binding.kind, sampler))
            .unwrap_or_else(|| build.textures.bitmap(build.tags, None, DefaultImage::White, binding.kind, sampler))
    }).collect();
    let layout = layout_id_with(&corner_layout(), &[StreamDesc::own(detail_layout(), None, StreamStep::Instance)]);
    let original = build.passes.pass(&linked, layout, detail_state(), ObjectRows::None);
    let pass = Arc::new(Pass { vertex, fragment: original.fragment.clone(), interface: original.interface.clone(), layout, state: original.state.clone(), rows: original.rows });
    Ok(CeDetailMaterial { revision: next_revision(), pass, bytes, camera_offsets, textures })
}

fn build_level(cx: &LoadCx<'_>, sink: &mut SceneSink, assembly: &Halo1LevelAssembly) -> Result<Option<CeDetailObjects>, LoadError> {
    let collection_of = |layer: u8| assembly.detail_collections.get(usize::from(layer)).and_then(Option::as_ref);
    let instances = assembly.bsps.iter().flat_map(|bsp| bsp.detail_objects.instances.iter());
    build_instances(cx, sink, &collection_of, instances, false)
}

/// `instances` (each naming its collection by `layer`, which
/// `collection_of` gives) into `scene`: per layer, sprite page and cell, one
/// mesh placed once, tagged [`DETAIL_TAG`]. The level's detail objects run
/// through it, and a collection opened on its own (`object_detail_objects`).
pub(super) fn build_instances<'a>(
    cx: &LoadCx<'_>,
    sink: &mut SceneSink,
    collection_of: &dyn Fn(u8) -> Option<&'a Halo1DetailCollection>,
    instances: impl Iterator<Item = &'a blam_sim::structures::structure_detail_objects_halo1::DetailObjectInstance>,
    patch: bool,
) -> Result<Option<CeDetailObjects>, LoadError> {
    let build = cx.materials()?;
    let mut out = CeDetailObjects { patch, ..CeDetailObjects::default() };
    let mut plates: HashMap<u8, Option<SpritePlate>> = HashMap::new();
    let mut materials: HashMap<(u8, usize), Option<MaterialId>> = HashMap::new();
    // (layer, page, cell) → vertices, bounds.
    type DetailGroup = ((u8, usize, [i16; 3]), Vec<u8>, Aabb);
    let mut groups: Vec<DetailGroup> = Vec::new();
    let mut index_of: HashMap<(u8, usize, [i16; 3]), usize> = HashMap::new();
    {
        for instance in instances {
            cx.cancel.check()?;
            let Some(collection) = collection_of(instance.layer) else { continue };
            if collection.types.len() > MAXIMUM_TYPES {
                cx.note(format!("{}: {} types, past the {MAXIMUM_TYPES} the constants hold", collection.tag.path, collection.types.len()));
                continue;
            }
            let Some(type_index) = instance.type_index(collection.types.len()) else { continue };
            let kind = &collection.types[type_index];
            let plate = plates.entry(instance.layer).or_insert_with(|| {
                let path = collection.sprite_plate.as_ref()?;
                match read_plate(cx.tags, path) {
                    Ok(plate) => Some(plate),
                    Err(why) => {
                        cx.note(format!("{}: {why}", path.path));
                        None
                    }
                }
            });
            let Some(plate) = plate.as_ref() else { continue };
            let page = usize::try_from(kind.sequence_index).ok().and_then(|s| plate.sequence_pages.get(s)).copied().unwrap_or(0);
            let material = *materials.entry((instance.layer, page)).or_insert_with(|| match detail_material(build, collection, plate, page) {
                Ok(material) => Some(sink.material(MaterialEntry { passes: Arc::new(material), origin: None, wants_scope_camera: false })),
                Err(why) => {
                    cx.note(format!("{}: {why}", collection.tag.path));
                    None
                }
            });
            if material.is_none() {
                continue;
            }
            let key = (instance.layer, page, instance.cell);
            let at = *index_of.entry(key).or_insert_with(|| {
                groups.push((key, Vec::new(), Aabb::EMPTY));
                groups.len() - 1
            });
            let (_, vertices, bounds) = &mut groups[at];
            let frame = instance.frame(kind.first_frame, kind.frame_count);
            if frame >= (REGISTERS - FRAME_DATA) as usize {
                continue;
            }
            write_detail(instance.position, instance.color, frame as u8, type_index as u8, vertices);
            let [width, height] = plate.page_sizes.get(page).copied().unwrap_or([0.0; 2]);
            let reach = kind.size.abs() * width.hypot(height) + 1.0;
            let p = instance.position;
            *bounds = bounds.union(Aabb { min: [p[0] - reach, p[1] - reach, p[2] - reach], max: [p[0] + reach, p[1] + reach, p[2] + reach] });
        }
    }
    let corners = blam_tags::render_geometry::VertexRange::from([0.0f32, 1.0, 2.0, 3.0].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
    let indices = blam_tags::render_geometry::IndexRange::from(vec![0u32, 1, 2, 0, 2, 3]);
    for ((layer, page, cell), vertices, bounds) in groups {
        let Some(Some(material)) = materials.get(&(layer, page)).copied() else { continue };
        if vertices.is_empty() {
            continue;
        }
        let mut part = MeshPart::new(0, 6, material);
        part.kind = PartKind::Transparent;
        let mesh = sink.mesh(MeshDesc::new(corner_layout(), corners.clone(), indices.clone(), vec![part], bounds)
            .with_streams(vec![StreamDesc::own(detail_layout(), Some(vertices.into()), StreamStep::Instance)]));
        let slot = sink.instance(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DETAIL_TAG,
            pick: PickId::new(DETAIL_PICK_KIND, out.cells.len() as u32),
            object: None,
            parts: PartChoice::All,
            layer: Layer::DetailObjects,
        });
        out.cells.push((slot, cell, bounds));
    }
    Ok((!out.cells.is_empty()).then_some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_fades_from_near_to_far_and_is_gone_without_a_span() {
        let alpha = |[a, b]: [f32; 2], distance: f32| a + b * distance;
        assert_eq!([4.0, 8.0].map(|distance| alpha(fade_row(4.0, 8.0), distance)), [1.0, 0.0]);
        assert_eq!([0.0, 9.0].map(|distance| alpha(fade_row(8.0, 8.0), distance)), [0.0; 2]);
    }

    #[test]
    fn a_blade_writes_one_twenty_byte_instance_record() {
        let mut bytes = Vec::new();
        write_detail([1.0, 2.0, 3.0], [10, 20, 30], 80, 5, &mut bytes);
        assert_eq!(bytes.len(), DETAIL_STRIDE as usize);
        assert_eq!(&bytes[12..], &[10, 20, 30, 255, 80, 5, 0, 255]);
        assert_eq!(corner_layout().attributes[0].location, location("NORMAL0"));
        assert_eq!(detail_layout().attributes[2].offset, 16);
    }
}

