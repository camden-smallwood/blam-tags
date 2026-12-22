//! Halo 3's decorators: E-G's bake (groups per cluster, 16-byte instances,
//! lit RGBE colours; `decorator_bake.rs`) drawn as the albedo stage's first
//! draw with the decorator explicit shaders. Package B-8. Source: 2-h3 §5.4
//! (`c_structure_renderer::render_decorators`, MCC `0x18027F8B4`).
//!
//! # The draw
//!
//! | Item | Rule |
//! |---|---|
//! | Shader | `render shader` 0..5 → explicit 47 `decorator_default`, 70 `no_wind`, 71 `static`, 72 `sun`, 73 `wavy`, 82 `shaded` (G table `0x180802F68`) |
//! | State | depth written; stencil mode `decorators`: always, replace, reference 32, write mask 32; no culling if two sided, else back faces; opaque; the PS clips `alpha·fade − 0.3` |
//! | Streams | the render model's decorator vertices with compression × 2 (the quaternion carries `√(scale/2)`; bound as `Position_Compression_Scale`, the macro's target: [`group_constants`]); the group's instances |
//! | Group constants | `instance_compression_offset/scale` = the group's bounds min and scale; `instance_data.x` = subpart 0's index count |
//! | Set constants | `LOD_constants = (0.7/(start − end), 1 − start·x)` with `start, end = S·fade`, `S = T / fov · res` ([`decorator_distance_scale`]): `T` the throttle's `decorator fade dist scale` after MCC's video setting (tags 1, × 3 twice clamped to 8 at the default and highest setting: 8), `fov` the camera's `rasterizer_camera_get_fov_scale` (0.785 · observer hfov / 70°), `res = max(w/1280, h/720)` (MCC's `decorator_res_scaled`); `wave_flow`; PS `contrast` |
//! | Cull | a group whose sphere centre is past `(1 − early cull)(S·end + radius)` from the eye, or outside the visible region |
//! | Sun | per cluster, its sky's sun (`sun_direction`, `sun_color`) |
//!
//! # Drawn here as
//!
//! The renderer has one vertex stream, so each group is expanded on the CPU:
//! every instance repeats its mesh's triangles (the subpart's strip as a
//! list, `extract_decorator_subparts`), each vertex carrying the instance's
//! 16 bytes as the PC shader reads them (`TEXCOORD1` the four position
//! words, the mesh byte and motion byte in `w`; `TEXCOORD2` the
//! quaternion, `TEXCOORD3` the colour, both bytes normalised). The shader's
//! `uint4 instance_position_int` is fed as four floats holding the words'
//! values: the translator declares every vertex input a float unless the
//! caller names it an integer (`gen3`'s `compile_for` does not pass
//! integer inputs through), and the shader's first use of it is
//! `float4 instance_position = instance_position_int`, which a float of a
//! 16-bit word reproduces exactly. The model's
//! vertices are already decompressed, so the vertex compression is
//! `(×2, +0)` and the texture compression the identity. One mesh and one
//! material per group (its constants differ), placed in its cluster; the
//! cull distance is the group's fade. Groups past [`DECORATOR_BYTES_LIMIT`]
//! are left out and counted.
//!
//! The decorator stage sets the stencil reference 32 its passes replace
//! with; the decal stages keep reference 0 and test "bit 32 clear"
//! (`decals.rs`). Each group's block is written per draw from the draw's
//! view (`transparents::ExplicitMaterial`).
//!
//! # Wind
//!
//! `render_decorators` (Ares `0x1806901A0`) takes the wind of the camera's
//! BSP (`get_wind_definition`: the scenario's `structure bsps[i].wind`, the
//! globals' `default wind settings` only outside every BSP; a BSP without
//! one updates nothing, so the constants hold, zero from the start), steps
//! it by the frame time (`s_wind_definition::update`, MCC `0x1806008F8`,
//! [`WindRule::Halo3`](blam_sim::scenario::wind_halo4::WindRule):
//! the scroll moves along the wind, `dt` unclamped) and binds `wind_data`,
//! `wind_data2` and the gust noise (else `rasterizer_globals` default
//! bitmap 10) for every set (`setup_wind_constants`). Here the step follows
//! the scene clock, which Animate off holds; `wind_data2.w` (the wind's
//! time) is also what `decorator_wavy` waves by, so without a wind those
//! stand still too, as in the game. The decorator shaders read no other
//! wind: game-simulated disturbances (vehicles, explosions) do not reach
//! decorators and are not modelled.

use std::sync::Arc;

use blam_sim::decorators::decorator_bake::{BspDecorators, DecoratorBakeInputs, DecoratorGroup, DecoratorGroups, DecoratorSetInput};
use blam_sim::tag_files::BackendTags;
use blam_shade::interface::WgpuInterface;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::render_model::{DecoratorSubpartGeometry, extract_decorator_subparts};

use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use blam_tags::math::real_math::{Aabb, BoundingSphere};
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_sim::visibility::visibility_collection::DistanceFade;
use crate::render_methods::render_method_submit::SortLayer;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;

use crate::render::views::render_player_view::Halo3LevelState;
use crate::decorators::decorators_halo4::H4DecoratorWind;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Decorator;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Explicit;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::render::render::ExplicitMaterial;
use crate::render::render::FrameSlot;
use crate::render::render::Layer;
use crate::render::render::LayerMaterials;
use crate::render::render::LayerOutput;
use crate::render::render::LayerStage;
use crate::render::render::LayerTargets;
use crate::rasterizer::rasterizer_vertex_definitions::attribute;
use crate::render::render::pick_kind;
use crate::render::render::push_f32s;
use crate::render::render::frame_caches_off;

/// The decorators' stage entry.
pub const DECORATOR_ENTRY: EntryName = EntryName("halo3_decorator");

const CAMPAIGN_DECORATORS: &str = "campaign_h3_decor";

/// The group sphere used by `render_decorators` (Atlas `0x14093F690`).
/// Its box is centred on the authored sphere, and the distance rule already
/// keeps the authored radius. The box's circumsphere is too large for the
/// portal-volume test.
pub(crate) fn halo3_decorator_sphere(scene: &Scene, index: u32) -> Option<BoundingSphere> {
    let instance = scene.instances.get(index as usize)?;
    let DistanceFade::Halo3Decorator { radius, .. } = instance.fade.distance? else { return None };
    let mesh = scene.meshes.get(instance.mesh.0 as usize)?;
    Some(BoundingSphere { center: mesh.desc.bounds.center(), radius })
}

/// The most vertex bytes the expanded groups may take.
pub const DECORATOR_BYTES_LIMIT: u64 = 768 << 20;

/// Bytes per expanded decorator vertex.
pub const DECORATOR_VERTEX_BYTES: u32 = 56;

/// The PC decorator vertex (`decorators_hlsl` `default_vs`): `POSITION`
/// (read as `float4`), `TEXCOORD0`, `NORMAL`, then the instance's
/// `uint4 instance_position_int : TEXCOORD1` (as four floats of the
/// words' values; module docs), quaternion `TEXCOORD2` and colour
/// `TEXCOORD3`.
#[cfg(any(test, feature = "test-support"))]
pub fn decorator_layout() -> VertexLayout {
    decorator_layout_for(false)
}

/// `decorator_layout` for Halo 3 or, `odst`, ODST: ODST packs the
/// quaternion as signed bytes (`decorator_runtime_placement_pack`
/// `0x140502CA0`, `c·√s·127/√2`) and declares `TEXCOORD2` as
/// `DXGI_FORMAT_R8G8B8A8_SNORM` (31; `atlas_tag_test`'s decorator instance
/// elements at `0x14196B4E0`: `TEXCOORD1` R16G16B16A16_UINT, `TEXCOORD2`
/// R8G8B8A8_SNORM, `TEXCOORD3` R8G8B8A8_UNORM), so the shader's quaternion
/// carries `√(s/2)`. Read as unsigned bytes, every negative component
/// became a large positive one: decorators spun and grew.
pub fn decorator_layout_for(odst: bool) -> VertexLayout {
    VertexLayout {
        stride: DECORATOR_VERTEX_BYTES,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 12),
            attribute("NORMAL0", VertexFormat::Float32x3, 20),
            attribute("TEXCOORD1", VertexFormat::Float32x4, 32),
            attribute("TEXCOORD2", if odst { VertexFormat::Snorm8x4 } else { VertexFormat::Unorm8x4 }, 48),
            attribute("TEXCOORD3", VertexFormat::Unorm8x4, 52),
        ],
    }
}

/// The explicit shader of a set's `render shader`.
pub fn decorator_shader(render_shader: u8) -> Halo3Decorator {
    match render_shader {
        1 => Halo3Decorator::NoWind,
        2 => Halo3Decorator::Static,
        3 => Halo3Decorator::Sun,
        4 => Halo3Decorator::Wavy,
        5 => Halo3Decorator::Shaded,
        _ => Halo3Decorator::Default,
    }
}

/// What the draw reads of a set beyond E-G's definition: its model's
/// geometry, its texture, and the wave and contrast fields.
#[derive(Debug, Clone)]
pub struct DecoratorSetModel {
    pub geometry: DecoratorSubpartGeometry,
    pub texture: Option<String>,
    /// `wavelength X`, `wavelength Y`, `wave speed`, `wave frequency`.
    pub wave: [f32; 4],
    /// `shaded dark`, `shaded bright`.
    pub contrast: [f32; 2],
    /// `translucency A, B, C`, `translucency` (unused by the shipped HLSL).
    pub translucency: [f32; 4],
}

/// Each scenario decorator set's model, by its index in
/// [`DecoratorBakeInputs::sets`].
#[derive(Debug, Clone, Default)]
pub struct DecoratorModels {
    pub sets: Vec<Option<DecoratorSetModel>>,
    pub warnings: Vec<String>,
}

/// Read each set's tag and render model.
pub fn decorator_models_load(p: &BackendTags, inputs: &DecoratorBakeInputs) -> DecoratorModels {
    let mut out = DecoratorModels::default();
    for set in &inputs.sets {
        let model = set_model(p, set, &mut out.warnings);
        out.sets.push(model);
    }
    out
}

fn set_model(p: &BackendTags, set: &DecoratorSetInput, warnings: &mut Vec<String>) -> Option<DecoratorSetModel> {
    let reference = set.set.as_ref()?;
    let tag = p.read_reference(reference).map_err(|e| warnings.push(format!("{}: {e:?}", reference.path))).ok()?;
    let root = tag.root();
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let texture = root.read_tag_ref_path("texture").filter(|p| !p.is_empty());
    let wave = [real("wavelength X"), real("wavelength Y"), real("wave speed"), real("wave frequency")];
    let contrast = [real("shaded dark"), real("shaded bright")];
    let translucency = [real("translucency A"), real("translucency B"), real("translucency C"), real("translucency")];
    let model: &TagReference = set.definition.as_ref()?.render_model.as_ref()?;
    let model_tag = p.read_reference(model).map_err(|e| warnings.push(format!("{}: {e:?}", model.path))).ok()?;
    let Some(geometry) = extract_decorator_subparts(&model_tag) else {
        warnings.push(format!("{}: no decorator geometry", model.path));
        return None;
    };
    Some(DecoratorSetModel { geometry, texture, wave, contrast, translucency })
}

pub use blam_sim::decorators::decorator_draw::{
    DECORATOR_TAG_THROTTLE, MCC_DECORATOR_QUALITY, SINGLE_WIDE_FOV_SCALE, camera_fov_scale, decorator_cull_distance,
    decorator_distance_scale, mcc_decorator_throttle, odst_fade_ratio,
};

/// `LOD_constants` for fades `start`/`end` scaled by `scale`
/// ([`decorator_distance_scale`]): `(0.7/(start − end), 1 − start·x)`.
pub fn lod_constants(start_fade: f32, end_fade: f32, scale: f32) -> [f32; 4] {
    let (start, end) = (scale * start_fade, scale * end_fade);
    let x = 0.7 / (start - end).min(-1e-4);
    [x, 1.0 - start * x, 0.0, 0.0]
}

/// A group's constants by the names of the translated decorator block's
/// members. `decorators.hlsl` names three through macros
/// (`#define vertex_compression_scale Position_Compression_Scale`,
/// `vertex_compression_offset` → `Position_Compression_Offset`,
/// `texture_compression` → `UV_Compression_Scale_Offset`), so the block
/// carries the macros' targets: a value held under the macro name binds
/// nothing, and the level's default `Position_Compression_Scale` (1) drew
/// every decorator at half its size (the quaternion carries `√(scale/2)`,
/// "max scale of 2.0 is built into vertex compression"), a rope coil a
/// thin trace sunk into the floor it lies on.
pub fn group_constants(group: &DecoratorGroup, index_count: f32, model: &DecoratorSetModel, sun: ([f32; 3], [f32; 3])) -> Vec<(&'static str, Vec<f32>)> {
    let [ox, oy, oz] = group.bounds_min;
    let [sx, sy, sz] = group.bounds_scale;
    let (sun_direction, sun_color) = sun;
    vec![
        ("instance_compression_offset", vec![ox, oy, oz, 0.0]),
        ("instance_compression_scale", vec![sx, sy, sz, 0.0]),
        ("instance_data", vec![index_count, 0.0, 0.0, 0.0]),
        ("translucency", model.translucency.to_vec()),
        ("wave_flow", model.wave.to_vec()),
        ("contrast", vec![model.contrast[0], model.contrast[1], 0.0]),
        ("sun_direction", sun_direction.to_vec()),
        ("sun_color", sun_color.to_vec()),
        ("Position_Compression_Scale", vec![2.0, 2.0, 2.0, 0.0]),
        ("Position_Compression_Offset", vec![0.0; 4]),
        ("UV_Compression_Scale_Offset", vec![1.0, 1.0, 0.0, 0.0]),
        // `v_simple_light_count` and `v_simple_lights`: the view's simple
        // lights, per draw (`halo3_global`; `render_albedo` submits the
        // view's draw list before `render_decorators`).
        // `wind_data`, `wind_data2`: the level's wind, per draw
        // (`ExplicitMaterial::wind`, module doc "Wind").
    ]
}

/// A group's vertices: every instance's mesh triangles, each vertex with the
/// instance's 16 bytes (its four position words widened to floats). `None`
/// when an instance names a mesh the model lacks.
pub fn expand_group(group: &DecoratorGroup, buffer: &[u8], geometry: &DecoratorSubpartGeometry) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    for i in 0..usize::from(group.count) {
        let at = usize::try_from(group.byte_offset).ok()? + 16 * i;
        let instance: [u8; 16] = buffer.get(at..at + 16)?.try_into().ok()?;
        let triangles = geometry.subpart_indices.get(usize::from(instance[7]))?;
        for &index in triangles {
            let v = geometry.vertices.get(index as usize)?;
            push_f32s(&mut bytes, &[v.position.x, v.position.y, v.position.z, v.texcoord.x, v.texcoord.y, v.normal.i, v.normal.j, v.normal.k]);
            bytes.extend_from_slice(&instance_words(&instance));
            bytes.extend_from_slice(&instance[8..16]);
        }
    }
    Some(bytes)
}

/// An instance's four position words (`uint16`, little-endian) as the
/// floats `TEXCOORD1` feeds.
pub fn instance_words(instance: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (word, slot) in instance[..8].as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        slot.copy_from_slice(&f32::from(u16::from_le_bytes([word[0], word[1]])).to_le_bytes());
    }
    out
}

/// The state decorators draw in (module table).
pub fn decorator_state(two_sided: bool) -> PassState {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Replace,
    };
    PassState {
        depth_write: true,
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        stencil: StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: 0xFF, write_mask: 32 }),
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

/// The albedo stage's first draw.
pub fn decorator_stage(targets: &LayerTargets) -> LayerStage {
    LayerStage {
        slot: FrameSlot::AlbedoFirst,
        stage: StageDesc {
            name: "halo3 decorators",
            kind: StageKind::Draw,
            targets: targets.set(&targets.albedo),
            clear: None,
            select: Select { tags: DrawableTags::DECORATOR, pass: PassFilter::All },
            entry: DECORATOR_ENTRY,
            order: DrawOrder::StateSorted,
            state_override: None,
            // Stencil mode `decorators` replaces with 32 (2-h3 §5.4).
            stencil_reference: 32,
            depth_read_only: false,
            view: None,
            blend_constant: None,
            scissor: None,
        },
    }
}

/// What [`halo3_decorators`] added: its output and one material per set
/// drawn (each group's material shares its pass and stages).
pub struct DecoratorLayer {
    pub output: LayerOutput,
    pub templates: Vec<Arc<ExplicitMaterial>>,
}

/// A set's original pass and a writer for just its draw-dependent uniforms.
/// The writer retains the original std140 offsets and block size.
struct LevelDecoratorSet {
    template: Arc<ExplicitMaterial>,
    dynamic: WgpuInterface,
    gust_slot: Option<usize>,
}

impl LevelDecoratorSet {
    fn new(template: Arc<ExplicitMaterial>, authored: &[(&str, &[f32])]) -> Option<Self> {
        let interface = template.pass.interface.as_deref()?;
        let mut block = interface.block.clone();
        if let Some(block) = &mut block {
            block.members.retain(|member| !authored.iter().any(|(name, _)| *name == member.name));
        }
        let gust_slot = interface.textures.iter().position(|binding| binding.name.contains("wind_texture"));
        Some(Self { template, dynamic: WgpuInterface { block, ..WgpuInterface::default() }, gust_slot })
    }
}

struct LevelDecoratorGroup {
    set: Arc<LevelDecoratorSet>,
    original: ExplicitMaterial,
    authored_words: Box<[(usize, [u8; 4])]>,
}

impl LevelDecoratorGroup {
    fn new(set: Arc<LevelDecoratorSet>, original: ExplicitMaterial, authored: &[(&str, &[f32])]) -> Self {
        // Use the same writer as the full block, including its padding and
        // integer conversions. Static and dynamic members occupy disjoint
        // std140 slots; omitted authored zero words are already zero.
        let interface = set.template.pass.interface.as_deref().unwrap();
        let bytes = write_block(interface, |name| {
            let (_, value) = authored.iter().find(|(known, _)| *known == name)?;
            Some(BlockValue::Floats(value.chunks(4).map(|row| std::array::from_fn(|i| row.get(i).copied().unwrap_or(0.0))).collect()))
        });
        let authored_words = bytes.as_chunks::<4>().0.iter().enumerate()
            .filter(|&(_, word)| *word != [0; 4])
            .map(|(index, &word)| (index, word))
            .collect();
        Self { set, original, authored_words }
    }
}

impl MaterialPasses for LevelDecoratorGroup {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.original.pass(entry, vertex)
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.original.textures(entry)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if frame_caches_off(CAMPAIGN_DECORATORS) {
            return self.original.draw_textures(entry, draw);
        }
        let mut textures = self.set.template.textures(entry);
        if let Some(slot) = self.set.gust_slot.and_then(|slot| textures.get_mut(slot))
            && let Some(wind) = &self.set.template.wind
        {
            let bsp = self.set.template.globals.as_ref().and_then(|state| state.view().cluster).map(|cluster| cluster.bsp);
            if let Some(gust) = wind.texture_at(bsp) {
                *slot = gust;
            }
        }
        textures
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        let template = &self.set.template;
        if frame_caches_off(CAMPAIGN_DECORATORS) || !Arc::ptr_eq(draw.pass.interface.as_ref()?, template.pass.interface.as_ref()?) {
            return self.original.draw_block(entry, draw);
        }
        if entry != template.entry {
            return None;
        }
        let globals = template.globals.as_ref().map(|state| state.view()).unwrap_or_default();
        let time = draw.scene.constants.view.time;
        let mut bytes = write_block(&self.set.dynamic, |name| template.member(name, draw.view, time, &globals));
        let words = bytes.as_chunks_mut::<4>().0;
        for &(index, word) in self.authored_words.iter() {
            words[index] = word;
        }
        Some(bytes)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.set.template.stage(id)
    }

    fn sort_layer(&self) -> SortLayer {
        self.original.sort_layer()
    }
}

/// [`halo3_decorators`] as a layer for the level frame. Every group's
/// material combines its packed group constants with the draw's view
/// globals, LOD and wind, so nothing is pushed per frame.
#[allow(clippy::too_many_arguments)]
pub fn halo3_decorators_layer(
    groups: &DecoratorGroups,
    inputs: &DecoratorBakeInputs,
    models: &DecoratorModels,
    shaders: &mut Halo3Shaders,
    materials: &mut dyn LayerMaterials,
    targets: &LayerTargets,
    level: &Option<Arc<Halo3LevelState>>,
    sun: &dyn Fn(u8, u16) -> Option<([f32; 3], [f32; 3])>,
    odst: bool,
    wind: Option<&Arc<H4DecoratorWind>>,
) -> Layer {
    let mut scene = Scene::default();
    let decorators = halo3_decorators(&mut scene, groups, inputs, models, shaders, materials, targets, level, sun, odst, wind);
    let stages = decorators.templates.iter().flat_map(|t| t.stages.iter().cloned()).collect();
    Layer::from_output("halo3 decorators", scene, decorators.output, stages)
}

/// `render_decorators`' sun before any cluster binds one, `(direction,
/// colour)`: (0, 0, 1), white (halo3.dll `xmmword_180847B30` / `B50`;
/// atlas_tag_test `0x141488EB0` / `EE0`, written at the top of each
/// frame's decorators).
pub const FRAME_START_SUN: ([f32; 3], [f32; 3]) = ([0.0, 0.0, 1.0], [1.0; 3]);

/// `get_sun_constants_from_sky`'s sun for a sky index that names no sky
/// with `sky lights` (out of range, no scenery, model or render model, or
/// an empty block), `(direction, colour)`: white, (0, 0, −1) (halo3.dll
/// `get_sun_constants_from_sky`; atlas_tag_test `0x140655450`).
pub const NO_SKY_LIGHT_SUN: ([f32; 3], [f32; 3]) = ([0.0, 0.0, -1.0], [1.0; 3]);

/// The decorators' sun for a cluster, `(direction, colour)`, as
/// `render_decorators` binds it (halo3.dll `0x18027F8B4`, atlas_tag_test
/// `0x14093F690`): `sky` is the cluster's zone-set visible sky index
/// (`scenario_zone_set_structure_bsp_cluster_visible_sky_index_get`,
/// atlas_tag_test `0x1404EB300`: the zone set's `visible sky indices`),
/// `skies` each scenario sky's light ([`sky_lights`](blam_sim::sky_atm::atmosphere::sky_lights), its sun
/// stored `(intensity, direction)`). The sky's last `sky lights` element
/// gives the direction and `intensity × solid angle × 0.2` the colour;
/// a sky without one [`NO_SKY_LIGHT_SUN`]. `None` for a cluster with no
/// visible sky (−1): the game binds nothing there, keeping the sun last
/// bound (the caller takes [`FRAME_START_SUN`]).
pub fn decorator_sun(sky: Option<i16>, skies: &[blam_sim::sky_atm::atmosphere::SkyLight]) -> Option<([f32; 3], [f32; 3])> {
    let sky = usize::try_from(sky?).ok()?;
    Some(skies.get(sky).and_then(|s| s.sun).map_or(NO_SKY_LIGHT_SUN, |(intensity, direction)| (direction, intensity)))
}

/// Add every active BSP's decorator groups to `scene`. `sun` gives a
/// cluster's sun direction and colour ([`decorator_sun`]), `None` where
/// the cluster binds none ([`FRAME_START_SUN`] is drawn).
#[allow(clippy::too_many_arguments)]
pub fn halo3_decorators(
    scene: &mut Scene,
    groups: &DecoratorGroups,
    inputs: &DecoratorBakeInputs,
    models: &DecoratorModels,
    shaders: &mut Halo3Shaders,
    materials: &mut dyn LayerMaterials,
    targets: &LayerTargets,
    level: &Option<Arc<Halo3LevelState>>,
    sun: &dyn Fn(u8, u16) -> Option<([f32; 3], [f32; 3])>,
    odst: bool,
    wind: Option<&Arc<H4DecoratorWind>>,
) -> DecoratorLayer {
    let mut layer = DecoratorLayer { output: LayerOutput::default(), templates: Vec::new() };
    let layout = decorator_layout_for(odst);
    let layout_id = layout.id();
    // The view scale carries Halo 3's MCC throttle; ODST uses the tag throttle.
    let fade_ratio = if odst { odst_fade_ratio() } else { 1.0 };
    // Per scenario set: its template and optional level writer. An attempted
    // set whose shader could not be made also has a cached entry.
    let mut templates = vec![None; inputs.sets.len()];
    let (mut over_budget, mut bad_groups, mut no_model) = (0usize, 0usize, 0usize);
    for bsp in &groups.bsps {
        let BspDecorators { bsp: bsp_index, sets, buffers, clusters, .. } = bsp;
        for (cluster, cluster_groups) in clusters.iter().enumerate() {
            for group in cluster_groups {
                let Some(&scenario_set) = sets.get(usize::from(group.set)) else {
                    bad_groups += 1;
                    continue;
                };
                let (Some(definition), Some(Some(model))) = (inputs.sets.get(scenario_set).and_then(|s| s.definition.as_ref()), models.sets.get(scenario_set)) else {
                    no_model += 1;
                    continue;
                };
                let template = templates[scenario_set].get_or_insert_with(|| {
                    let shader = Halo3Explicit::Decorator(decorator_shader(definition.render_shader));
                    match ExplicitMaterial::explicit(shaders, shader, layout_id, decorator_state(definition.two_sided), DECORATOR_ENTRY, SortLayer::NORMAL) {
                        Ok(mut material) => {
                            let bilinear = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };
                            material.textures = material
                                .texture_names()
                                .iter()
                                .map(|name| {
                                    // `LOCAL_SAMPLER_2D(diffuse_texture, 0)`: `LocalTexture_diffuse_texture`.
                                    let found = if crate::render::render::explicit_sampler_name(name) == "diffuse_texture" { model.texture.as_deref().and_then(|t| materials.bitmap(t, bilinear)) } else { materials.frame_texture(name) };
                                    found.unwrap_or_else(|| crate::render::render::missing_texture(name))
                                })
                                .collect();
                            material.globals.clone_from(level);
                            material.wind = wind.cloned();
                            material.lod = Some((definition.start_fade * fade_ratio, definition.end_fade * fade_ratio));
                            let material = Arc::new(material);
                            layer.templates.push(material.clone());
                            Some((material, None))
                        }
                        Err(error) => {
                            layer.output.notes.push(format!("decorators: set {scenario_set}: {error}"));
                            None
                        }
                    }
                });
                let Some((template, prepared)) = template else { continue };
                let Some(bytes) = buffers.get(usize::from(group.buffer)).and_then(|buffer| expand_group(group, buffer, &model.geometry)) else {
                    bad_groups += 1;
                    continue;
                };
                if layer.output.bytes + bytes.len() as u64 > DECORATOR_BYTES_LIMIT {
                    over_budget += 1;
                    continue;
                }
                let mut material = ExplicitMaterial::sharing(template);
                material.lod = template.lod;
                let n = model.geometry.subpart_indices.first().map_or(0, Vec::len) as f32;
                let sun = sun(*bsp_index, cluster as u16).unwrap_or(FRAME_START_SUN);
                let values = group_constants(group, n, model, sun);
                let values: Vec<(&str, &[f32])> = values.iter().map(|(name, value)| (*name, value.as_slice())).collect();
                material.set_values(&values);
                let level_set = if level.is_some() {
                    prepared.get_or_insert_with(|| LevelDecoratorSet::new(Arc::clone(template), &values).map(Arc::new)).clone()
                } else {
                    None
                };
                let material: Arc<dyn MaterialPasses> = match level_set {
                    Some(set) => Arc::new(LevelDecoratorGroup::new(set, material, &values)),
                    None => Arc::new(material),
                };
                let material_id = MaterialId(scene.materials.len() as u32);
                scene.materials.push(MaterialEntry { passes: material });
                let count = (bytes.len() / DECORATOR_VERTEX_BYTES as usize) as u32;
                layer.output.bytes += bytes.len() as u64 + u64::from(count) * 4;
                let c = group.center;
                let r = group.radius;
                let mesh = MeshId(scene.meshes.len() as u32);
                scene.meshes.push(MeshEntry {
                    desc: MeshDesc {
                        layout: layout.clone(),
                        vertices: Arc::from(bytes),
                        indices: Arc::from((0..count).collect::<Vec<u32>>()),
                        parts: vec![MeshPart { index_start: 0, index_count: count, material: material_id, kind: PartKind::Opaque, sort: None }],
                        streams: Vec::new(),
                        bounds: Aabb { min: [c[0] - r, c[1] - r, c[2] - r], max: [c[0] + r, c[1] + r, c[2] + r] },
                    },
                });
                // Culled past `(1 − early cull)(scaled end + radius)`, per view.
                let cull = DistanceFade::Halo3Decorator { end: definition.end_fade * fade_ratio, radius: r, early_cull: definition.early_cull };
                scene.instances.push(Instance {
                    mesh,
                    transform: IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange { distance: Some(cull), ..FadeRange::default() },
                    cluster: Some((*bsp_index, cluster as u16)),
                    tags: DrawableTags::DECORATOR,
                    pick: PickId::new(pick_kind::DECORATOR, layer.output.instances as u32),
                });
                layer.output.meshes += 1;
                layer.output.instances += 1;
            }
        }
    }
    for (count, why) in [
        (over_budget, "groups past the byte limit"),
        (bad_groups, "groups naming a set, buffer or mesh that is not there"),
        (no_model, "groups of a set without a definition or model"),
    ] {
        if count > 0 {
            layer.output.notes.push(format!("decorators: {count} {why}"));
        }
    }
    if layer.output.instances > 0 {
        layer.output.stages.push(decorator_stage(targets));
    }
    layer
}

#[test]
fn packed_level_decorator_keeps_the_original_uniform_bytes_and_gust_binding() {
    use blam_shade::interface::{TextureBinding, UniformBlock, UniformMember, ValueType};
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::scenario::wind_halo4::H4Wind;
    use crate::render::render::{FRAME_PART_OFF, missing_texture};

    let members = [
        ("View_Projection", ValueType::Mat4, 0, 0, 1),
        ("instance_compression_offset", ValueType::Vec3, 64, 0, 1),
        ("v_always_true", ValueType::Int, 76, 0, 1), // occupies the fourth word
        ("instance_data", ValueType::UInt, 80, 0, 1),
        ("LOD_constants", ValueType::Vec4, 96, 0, 1),
        ("wind_data2", ValueType::Vec4, 112, 0, 1),
        ("v_simple_lights", ValueType::Vec4, 128, 16, 40),
    ].into_iter().map(|(name, ty, offset, stride, count)| UniformMember { name: name.into(), ty, offset, stride, count }).collect();
    let textures = ["LocalTexture_diffuse_texture", "GlobalTexture_wind_texture"].into_iter().enumerate()
        .map(|(i, name)| TextureBinding { name: name.into(), kind: InterfaceTextureKind::D2, binding: i as u32, sampler_slot: i as u32 })
        .collect();
    let pass = PassRef {
        vertex: ShaderId(1),
        fragment: None,
        layout: decorator_layout_for(true).id(),
        interface: Some(Arc::new(WgpuInterface { block: Some(UniformBlock { size: 768, members }), textures, ..WgpuInterface::default() })),
        state: decorator_state(false),
    };
    let gust = missing_texture("gust fallback");
    let mut template = ExplicitMaterial::new(pass.clone(), DECORATOR_ENTRY, vec![missing_texture("diffuse"), missing_texture("wind")], SortLayer::NORMAL);
    template.lod = Some((12.0, 14.0));
    template.wind = Some(Arc::new(H4DecoratorWind {
        default: Some(Arc::new(H4Wind { gust_size: 2.0, ..H4Wind::default() })),
        fallback: Some(gust.clone()),
        rule: WindRule::Halo3,
        ..H4DecoratorWind::default()
    }));
    let template = Arc::new(template);
    let first: &[(&str, &[f32])] = &[("instance_compression_offset", &[-0.0, 2.0, 1.0]), ("instance_data", &[3.0])];
    let second: &[(&str, &[f32])] = &[("instance_compression_offset", &[5.0, 0.0, 3.0]), ("instance_data", &[9.0])];
    let set = Arc::new(LevelDecoratorSet::new(Arc::clone(&template), first).unwrap());
    assert_eq!(set.dynamic.block.as_ref().unwrap().members.len(), 5);
    assert_eq!(set.gust_slot, Some(1));

    for values in [first, second] {
        let mut original = ExplicitMaterial::sharing(&template);
        original.lod = template.lod;
        original.set_values(values);
        let material = LevelDecoratorGroup::new(Arc::clone(&set), original, values);
        let small = FlyingCamera::default().view([640, 360]);
        let large = FlyingCamera { position: RealPoint3d { x: 4.0, y: 2.0, z: 0.0 }, ..FlyingCamera::default() }.view([1920, 1080]);
        let mut scene = Scene::default();
        for (view, time) in [(small, 1.0), (large, 7.5)] {
            scene.constants.view.time = time;
            let draw = DrawContext { stage: "test", view: &view, scene: &scene, instance: 0, instances: &[0], mesh: MeshId(0), part: 0, pass: &pass };
            let original = material.original.draw_block(DECORATOR_ENTRY, &draw).unwrap();
            assert_eq!(material.draw_block(DECORATOR_ENTRY, &draw).unwrap(), original);
            let textures = material.draw_textures(DECORATOR_ENTRY, &draw);
            assert_eq!(textures[0].key, template.textures[0].key);
            assert_eq!(textures[1].key, gust.key);

            let previous = FRAME_PART_OFF.replace(Some(CAMPAIGN_DECORATORS));
            let fallback = material.draw_block(DECORATOR_ENTRY, &draw).unwrap();
            let fallback_textures = material.draw_textures(DECORATOR_ENTRY, &draw);
            FRAME_PART_OFF.set(previous);
            assert_eq!(fallback, original);
            assert_eq!(fallback_textures[1].key, textures[1].key);
        }
    }
}

#[test]
fn halo3_decorator_groups_use_their_authored_radius_through_portals() {
    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::render::render_visibility::{ClusterVolume, RegionCluster, VisibilityRegionView, cull, cull_with};

    {
        let mut scene = Scene::default();
        for center_y in [1.5, 3.5] {
            let mesh = MeshId(scene.meshes.len() as u32);
            scene.meshes.push(MeshEntry {
                desc: MeshDesc {
                    layout: VertexLayout::plain(),
                    vertices: Arc::from([]),
                    indices: Arc::from([]),
                    parts: Vec::new(),
                    streams: Vec::new(),
                    bounds: Aabb { min: [9.0, center_y - 1.0, -1.0], max: [11.0, center_y + 1.0, 1.0] },
                },
            });
            scene.instances.push(Instance {
                mesh,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange {
                    distance: Some(DistanceFade::Halo3Decorator { end: 1000.0, radius: 1.0, early_cull: 0.0 }),
                    ..FadeRange::default()
                },
                cluster: Some((0, 0)),
                tags: DrawableTags::DECORATOR,
                pick: PickId::NONE,
            });
        }
        let view = FlyingCamera::default().view([1280, 720]);
        let mut region = VisibilityRegionView {
            clusters: vec![RegionCluster {
                cluster: (0, 0),
                volumes: vec![
                    ClusterVolume { planes: vec![[0.0, 1.0, 0.0, 0.0]] },  // y <= 0
                    ClusterVolume { planes: vec![[0.0, -1.0, 0.0, -3.0]] }, // y >= 3
                ],
                ..RegionCluster::default()
            }],
        };
        assert_eq!(cull(&scene, &view, Some(&region)).instances, [(0, 1.0), (1, 1.0)], "the generic box sphere intersects both volumes for group 0");
        let authored = |i| halo3_decorator_sphere(&scene, i);
        assert_eq!(cull_with(&scene, &view, Some(&region), &authored).instances, [(1, 1.0)]);
        region.clusters[0].volumes.pop();
        assert!(cull_with(&scene, &view, Some(&region), &authored).instances.is_empty(), "group 1 enters through the second volume only");
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_decorators.rs

// A Halo 3 or ODST `.decorator_set` opened on its own, on the wgpu object
// view: the GL preview's decorator-set preview (`decorators::gpu`, the
// gen3 pipeline's instanced draw) drawn through the level's decorator
// layer (`decorators::halo3_decorators`).
//
// - **Placements**: the preview's own patch (`decorators::layout`), packed
//   as the GL preview packs them (`decorators::pack`, Halo 3's 16-byte
//   instance, lit by the preview's probe) and handed to the level layer
//   as one cluster's groups of one set. ODST's quaternion bytes are
//   re-signed: its shader reads them `SNORM` (`decorators::decorator_layout_for`).
// - **Meshes**: the types the visible batches name
//   (`DecoratorSet::type_of_region`), each type's mesh at the Distance
//   card's level as the level layer's subpart triangles.
// - **The draw**: the set's explicit shader (`render shader`), stencil
//   mode `decorators`, written into the albedo target in the albedo stage,
//   then the PC's albedo copy into the lit target (`level_frame::
//   albedo_copy_shader`: the decorators write their lit colour there) and
//   the object frame's composite. The sun is the one `render_decorators`
//   sets before a level's sky gives its own (straight up, white).
// - **Fade**: the set's `start fade` / `end fade` at MCC's scale with the
//   Distance card's fade on; whole everywhere with it off, as the GL
//   preview's `LOD_constants` are.
// - **Wind**: the globals' `default wind settings` by Halo 3's rule
//   (`H4DecoratorWind::read_gen3` with no scenario), on the frame's clock
//   (the object view's scene clock stays at 0, so each draw's `wind_data`
//   and `wind_data2` are written from the frame's time,
//   [`ClockedDecorator`]); held at its start with Sway off, as the GL
//   preview holds it.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

use blam_sim::decorators::decorator_bake::DecoratorSetDefinition;
use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};
use blam_tags::render_model::RenderVertex;


use crate::render::views::render_player_view::BitmapSource;
use crate::render::views::render_player_view::BlockValue;
use crate::render::views::render_player_view::albedo_copy_shader;
use crate::render::views::render_player_view::frame_texture_named;
use crate::render::views::render_player_view::write_block;
use crate::render::views::object_view::CompositeSettings;
use crate::render::views::object_view::composite_stage;
use crate::render::views::object_view::composite_state;
use crate::render::render::MethodRef;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSet;
use blam_sim::decorators::decorator_tag_definitions::DecoratorShader;
use crate::decorators::decorator_instances::INSTANCE_BYTES;
use crate::decorators::decorator_instances::InstanceLayout;
use blam_sim::decorators::decorator_placement::Placement;
use blam_sim::decorators::decorator_bake::baked_light;
use crate::decorators::decorator_instances::pack;
use blam_sim::decorators::decorator_bake::placement_light;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use blam_sim::scenario::wind_halo4::WindRule;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render::views::render_object_view::ObjectDraw;
use crate::render::render_visibility::cull;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_tags::game::GameId;
use blam_shade::interface::TextureKind as InterfaceTextureKind;
use blam_tags::tag_file_backends::TagSource;

/// The albedo and normal targets, MCC's formats (`level_frame`'s).
pub const ALBEDO: TargetRef = TargetRef::Frame(0);
pub const NORMAL: TargetRef = TargetRef::Frame(1);

/// The most instances one group holds (its `count` is a `u16`).
const GROUP_INSTANCES: usize = 4096;

/// What `render_decorators` sets before a level's sky gives its own sun:
/// straight up, white (the GL preview's `SUN_DIRECTION`, `SUN_COLOR`).
pub const SUN: ([f32; 3], [f32; 3]) = ([0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);

/// The fade that never fades, with the Distance card's fade off.
pub const WHOLE: f32 = 1.0e6;

/// `view` in the level's depth form ([`DepthConvention::Direct`](blam_sim::render::render_view::DepthConvention::Direct)): the
/// object view's camera writes OpenGL's `-w..w` depth
/// (`View::of_orbit`), which the level layers' materials, written
/// for the level's free camera, take as it is; its fix-up `z = (z + w)/2`
/// folded into the projection, as `halo3_view_projection` folds it.
pub fn direct_view(view: &View) -> View {
    use blam_sim::render::render_view::DepthConvention;
    let mut projection = view.projection;
    if view.depth == DepthConvention::GlFixup {
        for column in &mut projection {
            column[2] = (column[2] + column[3]) * 0.5;
        }
    }
    View { projection, depth: DepthConvention::Direct, ..*view }
}

/// `stage` drawn from `frame`'s camera at `size` in the level's depth form
/// ([`direct_view`]), the frame's visible set kept.
pub fn draw_from_direct_view(stage: &mut StageDesc, frame: &ModelGpuFrame, size: [u32; 2]) {
    let view = direct_view(&View::of_orbit(&frame.camera, size));
    stage.view = Some(Arc::new(crate::render::render_stages::StageView { view, visible: None, viewport: None }));
}

/// `render shader`'s index as the level's definition reads it
/// (`decorators::decorator_shader`); `None` for Reach's and Halo 4's options.
pub fn render_shader_index(shader: DecoratorShader) -> Option<u8> {
    Some(match shader {
        DecoratorShader::WindDynamicLights => 0,
        DecoratorShader::StillDynamicLights => 1,
        DecoratorShader::StillNoLights => 2,
        DecoratorShader::StillSunLight => 3,
        DecoratorShader::WavyDynamicLights => 4,
        DecoratorShader::ShadedDynamicLights => 5,
        _ => return None,
    })
}

/// `frame`'s decorator set when it is Halo 3's or ODST's own (not a Halo 2
/// set or a Halo CE collection).
pub fn gen3_set(frame: &ModelGpuFrame) -> Option<&Arc<DecoratorSet>> {
    frame.preview.decorators.as_ref().filter(|set| set.halo2.is_none() && set.halo_ce.is_none())
}

/// Each type shown: the type a visible batch's region names.
pub fn shown_types(set: &DecoratorSet, frame: &ModelGpuFrame) -> Vec<bool> {
    let mut shown = vec![false; set.types.len()];
    for &batch in &frame.visible_batches {
        let Some(batch) = frame.preview.batches.get(batch) else { continue };
        if let Some(slot) = set.type_of_region(&batch.region_name).and_then(|index| shown.get_mut(index)) {
            *slot = true;
        }
    }
    shown
}

/// Each type's mesh at the shown level as the level layer reads a model:
/// subpart `t` is type `t`'s triangles.
pub fn set_geometry(set: &DecoratorSet) -> DecoratorSubpartGeometry {
    let meshes = set.level_meshes(set.shown_level()).unwrap_or(&set.meshes);
    let mut geometry = DecoratorSubpartGeometry { vertices: Vec::new(), subpart_indices: Vec::new() };
    for mesh in meshes {
        let first = geometry.vertices.len() as u32;
        for ((position, normal), texcoord) in mesh.positions.iter().zip(&mesh.normals).zip(&mesh.texcoords) {
            geometry.vertices.push(RenderVertex {
                position: RealPoint3d { x: position[0], y: position[1], z: position[2] },
                texcoord: RealPoint2d { x: texcoord[0], y: texcoord[1] },
                normal: RealVector3d { i: normal[0], j: normal[1], k: normal[2] },
                tangent: RealVector3d::default(),
                binormal: RealVector3d::default(),
                node_indices: [0; 4],
                node_weights: [0.0; 4],
                lightmap_texcoord: RealPoint2d::default(),
                vert_color: RealVector3d::default(),
                texcoord1: blam_tags::math::RealPoint2d::ZERO,
            });
        }
        geometry.subpart_indices.push(mesh.indices.iter().map(|&index| first + index).collect());
    }
    geometry
}

/// ODST's quaternion bytes: Halo 3's `(c + 1)/2` unsigned byte as the
/// signed `c · 127` ODST's `TEXCOORD2` reads (`odst_encode_instance`).
pub fn odst_quaternion_byte(unorm: u8) -> u8 {
    let c = f32::from(unorm) / 255.0 * 2.0 - 1.0;
    ((c * 127.0).round().clamp(-127.0, 127.0) as i8) as u8
}

/// `set`'s placements of the `shown` types packed as one cluster's groups
/// (the GL preview's packing, its light), against one bound.
pub fn set_groups(set: &DecoratorSet, shown: &[bool], odst: bool) -> DecoratorGroups {
    let placements: Vec<Placement> = set.placements.iter().filter(|p| shown.get(p.type_index).copied().unwrap_or(false)).copied().collect();
    let light = baked_light().map(|channel| channel * set.layout.light);
    let packed = pack(InstanceLayout::Halo3, &placements, |placement| placement_light(placement, light), set.types.len(), &[], 1);
    let mut buffer = packed.bytes;
    if odst {
        for instance in buffer.as_chunks_mut::<INSTANCE_BYTES>().0 {
            for byte in &mut instance[8..12] {
                *byte = odst_quaternion_byte(*byte);
            }
        }
    }
    let (bounds_min, bounds_scale) = packed.bounds.first().copied().unwrap_or(([0.0; 3], [1.0; 3]));
    // The group's sphere: the placements' box, widened by the farthest
    // vertex at the largest scale a quaternion carries (2).
    let reach = set.meshes.iter().flat_map(|mesh| mesh.positions.iter()).map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()).fold(0.0f32, f32::max) * 2.0;
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for placement in &placements {
        for axis in 0..3 {
            low[axis] = low[axis].min(placement.position[axis]);
            high[axis] = high[axis].max(placement.position[axis]);
        }
    }
    let count = buffer.len() / INSTANCE_BYTES;
    let mut groups = Vec::new();
    if count > 0 {
        let center: [f32; 3] = std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5);
        let radius = (0..3).map(|axis| (high[axis] - low[axis]).powi(2)).sum::<f32>().sqrt() * 0.5 + reach;
        for first in (0..count).step_by(GROUP_INSTANCES) {
            let n = (count - first).min(GROUP_INSTANCES);
            groups.push(DecoratorGroup {
                count: n as u16,
                set: 0,
                buffer: 0,
                byte_offset: (first * INSTANCE_BYTES) as i32,
                bounds_min,
                radius,
                bounds_scale,
                center,
                model_start_index: Vec::new(),
            });
        }
    }
    buffer.truncate(count * INSTANCE_BYTES);
    DecoratorGroups { bsps: vec![BspDecorators { bsp: 0, sets: vec![0], buffers: vec![buffer], clusters: vec![groups], ..BspDecorators::default() }] }
}

/// The set as the level's bake inputs name it: its shader, sides and fade.
pub fn set_inputs(set: &DecoratorSet, render_shader: u8) -> DecoratorBakeInputs {
    let [start_fade, end_fade] = set.fade_range.filter(|_| set.layout.fade).unwrap_or([WHOLE, WHOLE]);
    let definition = DecoratorSetDefinition { two_sided: set.two_sided, render_shader, start_fade, end_fade, early_cull: 0.0, ..DecoratorSetDefinition::default() };
    DecoratorBakeInputs { sets: vec![DecoratorSetInput { set: None, placements: Vec::new(), definition: Some(definition) }], ..DecoratorBakeInputs::default() }
}

/// The object view's bitmaps and the wind's gust noise, for the level layer.
struct ObjectMaterials {
    source: TagSource,
    gust: Option<MaterialTexture>,
}

impl LayerMaterials for ObjectMaterials {
    fn method(&mut self, _method: &MethodRef<'_>, _vertex: crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex, _entry: &str) -> Option<(Arc<dyn MaterialPasses>, EntryName)> {
        None
    }

    fn bitmap(&mut self, path: &str, sampler: SamplerState) -> Option<MaterialTexture> {
        Some(BitmapSource { source: self.source.clone(), path: path.to_owned(), image: 0, kind: InterfaceTextureKind::D2 }.texture(sampler))
    }

    fn frame_texture(&mut self, name: &str) -> Option<MaterialTexture> {
        if name.contains("wind_texture") {
            return self.gust.clone();
        }
        frame_texture_named(name)
    }
}

/// The frame's time and the wind the decorators sway in.
pub struct DecoratorClock {
    time: AtomicU32,
    wind: Option<Arc<H4DecoratorWind>>,
    sway: bool,
}

impl DecoratorClock {
    pub fn new(wind: Option<Arc<H4DecoratorWind>>, sway: bool) -> Self {
        Self { time: AtomicU32::new(0), wind, sway }
    }

    pub fn set_time(&self, time: f32) {
        self.time.store(time.to_bits(), Ordering::Relaxed);
    }

    /// `wind_data`, `wind_data2` at the frame's time: the wind's, zero
    /// without one but for `wind_data2.w`, the time the wavy shader waves
    /// by; held at the start with Sway off.
    pub fn constants(&self) -> [[f32; 4]; 2] {
        let time = if self.sway { f32::from_bits(self.time.load(Ordering::Relaxed)) } else { 0.0 };
        match &self.wind {
            Some(wind) => wind.constants_at(None, time),
            None => [[0.0; 4], [0.0, 0.0, 0.0, time]],
        }
    }
}

/// A group's material with its `wind_data` and `wind_data2` written from
/// [`DecoratorClock`] (the level layers' read the scene's clock, which the
/// object view does not run), in the whole block it writes per draw
/// (Halo 3's `draw_block`, Reach's `draw_uniforms`).
pub struct ClockedDecorator {
    pub inner: Arc<dyn MaterialPasses>,
    pub clock: Arc<DecoratorClock>,
}

impl ClockedDecorator {
    /// `bytes`, a whole block `draw.pass`'s interface lays out, with the
    /// clock's wind written over its `wind_data` and `wind_data2`.
    fn patched(&self, mut bytes: Vec<u8>, draw: &DrawContext<'_>) -> Vec<u8> {
        if let Some(interface) = draw.pass.interface.as_deref() {
            let [data, data2] = self.clock.constants();
            let patch = write_block(interface, |name| match name {
                "wind_data" => Some(BlockValue::vec4(data)),
                "wind_data2" => Some(BlockValue::vec4(data2)),
                _ => None,
            });
            for member in interface.block.iter().flat_map(|block| block.members.iter()) {
                if member.name == "wind_data" || member.name == "wind_data2" {
                    let at = member.offset as usize;
                    if let (Some(to), Some(from)) = (bytes.get_mut(at..at + 16), patch.get(at..at + 16)) {
                        to.copy_from_slice(from);
                    }
                }
            }
        }
        bytes
    }
}

impl MaterialPasses for ClockedDecorator {
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.inner.lod_biases()
    }

    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        self.inner.animated_images(visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.inner.pass(entry, vertex)
    }
    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.inner.textures(entry)
    }
    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        self.inner.uniforms(entry)
    }
    fn merges_instances(&self, entry: EntryName) -> bool {
        self.inner.merges_instances(entry)
    }
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        self.inner.draw_block(entry, draw).map(|bytes| self.patched(bytes, draw))
    }
    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.inner.stage(id)
    }
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        self.inner.draw_textures(entry, draw)
    }
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let bytes = self.inner.draw_uniforms(entry, draw);
        if bytes.is_empty() { bytes } else { self.patched(bytes, draw) }
    }
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        self.inner.draw_storage(entry, draw)
    }
    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        self.inner.blend_constant(entry)
    }
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        self.inner.stencil_reference(entry)
    }
    fn sort_layer(&self) -> SortLayer {
        self.inner.sort_layer()
    }
    fn sort_offset(&self) -> f32 {
        self.inner.sort_offset()
    }
}

/// A Halo 3 or ODST decorator set's object draw (module doc).
pub struct Halo3DecoratorSetDraw {
    pub scene: Scene,
    /// The decorator stage the layer made, retargeted to this frame.
    stages: Vec<StageDesc>,
    material_stages: Vec<ShaderStage>,
    pub clock: Arc<DecoratorClock>,
    visible: Mutex<VisibleSet>,
    pub notes: Vec<String>,
    copy: ShaderStage,
    composite: ShaderStage,
}

/// The layer's targets in [`decorator_set_frame`].
pub fn targets() -> LayerTargets {
    LayerTargets { albedo: vec![ALBEDO, NORMAL], lit: vec![TargetRef::Hdr], depth: TargetRef::Depth, scene_copy: ALBEDO }
}

/// `frame`'s set drawn as the level draws a set's groups (module doc), or
/// why not; `None` where `frame` is no Halo 3 or ODST decorator set.
pub fn halo3_decorator_set_draw(host: &crate::host::Host, source: &TagSource, frame: &ModelGpuFrame) -> Option<Result<Halo3DecoratorSetDraw, String>> {
    let set = gen3_set(frame)?;
    Some(build(host, source, frame, set))
}

pub fn build(host: &crate::host::Host, source: &TagSource, frame: &ModelGpuFrame, set: &DecoratorSet) -> Result<Halo3DecoratorSetDraw, String> {
    let odst = frame.preview.game == Some(GameId::Halo3Odst);
    let shader = set.shader.ok_or("its render shader is an option this build does not know")?;
    let render_shader = render_shader_index(shader).ok_or_else(|| format!("{} is no Halo 3 decorator shader", shader.name()))?;
    let path = frame.preview.materials.first().map(|material| material.shader_path.clone()).unwrap_or_default();
    let reader = crate::host::loader(host, source);
    let tag = reader.load(&path, "decorator_set", *b"dctr").map_err(|error| format!("{path}: {error}"))?;
    let texture = tag.root().read_tag_ref_path("texture").map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
    let shown = shown_types(set, frame);
    let groups = set_groups(set, &shown, odst);
    let inputs = set_inputs(set, render_shader);
    let model = DecoratorSetModel { geometry: set_geometry(set), texture, wave: set.wave, contrast: set.shaded, translucency: set.translucency };
    let models = DecoratorModels { sets: vec![Some(model)], warnings: Vec::new() };
    let bilinear = SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() };
    let mut materials = ObjectMaterials { source: source.clone(), gust: None };
    let wind = {
        let game = frame.preview.game.unwrap_or(GameId::Halo3);
        let definitions = match source {
            TagSource::LooseFolder { definitions_root, .. } => definitions_root.clone(),
            _ => host.definitions_root(),
        };
        let provider = blam_sim::tag_files::BackendTags::new(std::sync::Arc::new(source.clone()), game, &definitions);
        let mut texture = |path: &str| materials.bitmap(path, bilinear);
        Arc::new(H4DecoratorWind::read_gen3(&provider, "", WindRule::Halo3, &mut texture))
    };
    materials.gust = wind.texture_at(None);
    let clock = Arc::new(DecoratorClock::new(Some(wind), set.layout.sway));
    let mut shaders = Halo3Shaders::new(host, source);
    let mut scene = Scene::default();
    let layer = halo3_decorators(&mut scene, &groups, &inputs, &models, &mut shaders, &mut materials, &targets(), &None, &|_, _| Some(SUN), odst, None);
    for entry in &mut scene.materials {
        let inner = Arc::clone(&entry.passes);
        entry.passes = Arc::new(ClockedDecorator { inner, clock: Arc::clone(&clock) });
    }
    let material_stages = layer.templates.iter().flat_map(|template| template.stages.iter().cloned()).collect();
    let stages = layer.output.stages.iter().map(|stage| stage.stage.clone()).collect();
    let mut notes = layer.output.notes;
    if layer.output.instances == 0 && notes.is_empty() {
        notes.push("decorators: no type shown".to_owned());
    }
    Ok(Halo3DecoratorSetDraw {
        scene,
        stages,
        material_stages,
        clock,
        visible: Mutex::new(VisibleSet::default()),
        notes,
        copy: albedo_copy_shader(),
        composite: composite_stage(&CompositeSettings::default()),
    })
}

/// The decorator set's frame: clear, the layer's decorator stages into the
/// albedo and normal targets, the albedo copy into the lit target, the
/// composite over `background`.
pub fn decorator_set_frame(decorators: &[StageDesc], copy: ShaderId, composite: ShaderId, background: [f32; 3]) -> FrameDesc {
    let target = |name, format| TargetDesc { name, format, size: None };
    let [r, g, b] = background.map(f64::from);
    let full_screen = |name, shader, color, inputs| StageDesc {
        name,
        kind: StageKind::FullScreen(shader),
        targets: TargetSet { color: vec![color], depth: None, inputs },
        clear: None,
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        entry: EntryName("halo3_post"),
        order: DrawOrder::StateSorted,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    };
    let mut stages = vec![StageDesc {
        name: "halo3 decorator set clear",
        kind: StageKind::Clear,
        targets: TargetSet { color: vec![TargetRef::Hdr, ALBEDO, NORMAL], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        clear: Some(ClearValues { color: Some([0.0; 4]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        entry: EntryName("albedo"),
        order: DrawOrder::StateSorted,
        state_override: None,
        stencil_reference: 0,
        depth_read_only: false,
        view: None,
        blend_constant: None,
        scissor: None,
    }];
    stages.extend(decorators.iter().cloned());
    stages.push(full_screen(crate::render::views::render_player_view::ALBEDO_COPY, copy, TargetRef::Hdr, vec![ALBEDO]));
    stages.push(StageDesc {
        clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: None, stencil: None }),
        select: Select { tags: DrawableTags::ALL, pass: PassFilter::All },
        entry: EntryName(""),
        state_override: Some(composite_state()),
        ..full_screen("composite", composite, TargetRef::Ldr, vec![TargetRef::Hdr])
    });
    FrameDesc {
        targets: vec![target("halo3 albedo", wgpu::TextureFormat::Rgba8UnormSrgb), target("halo3 normal", wgpu::TextureFormat::Rgb10a2Unorm)],
        stages,
        shaders: Vec::new(),
    }
}

impl Halo3DecoratorSetDraw {
    /// The decorator stages the layer made, retargeted to this frame (a test's look).
    #[cfg(any(test, feature = "test-support"))]
    pub fn layer_stages(&self) -> &[StageDesc] {
        &self.stages
    }
}

impl ObjectDraw for Halo3DecoratorSetDraw {
    fn name(&self) -> &'static str {
        "Halo 3 decorators"
    }
    fn scene(&self) -> &Scene {
        &self.scene
    }
    fn visible(&self) -> VisibleSet {
        self.visible.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
    fn register(&self, cache: &mut ShaderCache) {
        for stage in &self.material_stages {
            cache.register(stage.clone());
        }
    }
    /// The frame's time for the wind, and the groups the view keeps (each
    /// culled past its scaled end fade, as the level culls it).
    fn bake(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        self.clock.set_time(frame.time);
        let view = View::of_orbit(&frame.camera, size);
        *self.visible.lock().unwrap_or_else(PoisonError::into_inner) = cull(&self.scene, &view, None);
    }
    fn frame_desc(&self, frame: &ModelGpuFrame, _size: [u32; 2]) -> FrameDesc {
        let mut desc = decorator_set_frame(&self.stages, self.copy.id(), self.composite.id(), frame.background);
        desc.shaders.push(self.copy.clone());
        desc.shaders.push(self.composite.clone());
        desc
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn notes(&self) -> &[String] {
        &self.notes
    }
}
