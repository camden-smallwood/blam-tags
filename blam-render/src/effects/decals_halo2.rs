//! Halo 2's runtime decals on the wgpu renderer (package LV-2): H2-E's
//! decal meshes (`structure_runtime_decals_halo2`: placed, clipped to the
//! collision surfaces, world positions and decal UVs) drawn as
//! `rasterizer_decals_draw` draws them (M `0x92F4D0`, 3-h2-carryover §8.4).
//!
//! - **Pixel side**: the five embedded blobs (table `M 0xEBC4FC`), from the
//!   kit's executables through [`H2BlobMaterial`], by the decal's `layer`:
//!
//!   | Layer | Blob | Blend |
//!   |---|---|---|
//!   | 0, 1 lit alpha-blend | `decal.lit_alpha_blend` | ONE, INVSRCALPHA |
//!   | 2 double multiply | `decal.multiply`, `decal_scalar` 0.5 | DESTCOLOR, SRCCOLOR |
//!   | 3 multiply | `decal.multiply`, `decal_scalar` 1 | DESTCOLOR, ZERO |
//!   | 4 max | `decal.max` | ONE, ONE, MAX |
//!   | 5 add | `decal.add` | ONE, INVSRCALPHA |
//!   | 6 error | `decal.error` | none, no depth test |
//!
//! - **Vertex side** (global vertex shader 3, `decal.vertex_shader`): the
//!   world position through the view, the decal UV in `TEXCOORD0`, the
//!   decal's colour (c202, rgba; its alpha fades an effect's decal at the
//!   end of its life, [`Halo2DecalLife`]) in `COLOR0`. Written here in WGSL
//!   (the tag's HLSL reads the engine's constant bank, not reduced): the
//!   outputs are the table's.
//! - **State**: the bitmap linear with mips, clamped; colour writes RGB only;
//!   depth `LESSEQUAL` (reversed: `GreaterEqual`), no depth write, the depth
//!   bias [`DECAL_DEPTH_BIAS`]; `cull
//!   CCW`, the structure's own culling (`CullKey::BACK`, as the object and
//!   structure passes map D3D's CCW cull). The level gate checks that H2-E's
//!   fans are wound as the structure's triangles are (`winding`).
//! - **Stages**: layer 0 in `h2 decals 0` (before self-illumination), 1 in
//!   `h2 decals 1`, 2–6 in `h2 decals 2-6` (`render_scene` steps 6, 10, 12).

use crate::rasterizer::rasterizer_vertex_definitions::position_texcoord_layout;
use std::fmt::Write as _;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::structures::structure_runtime_decals_halo1::DecalRandom;
use blam_sim::structures::structure_runtime_decals_halo2::{
    Halo2DecalDefinition, Halo2DecalLife, Halo2DecalMesh, Halo2DecalRecent, Halo2EffectDecalRequest, MOST_DECALS,
    halo2_decal_definitions_add, halo2_effect_decal_new,
};
use blam_tags::render_geometry::{IndexRange, VertexRange};

use crate::render::views::render_player_view_halo2::entries;
use blam_shade::interface::{StorageBinding, TextureKind};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render_methods::material_build::{guarded_material, guarded_result};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_reach::carrier_shown_by;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawStage, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::SimWorld;
use crate::render::screen_postprocess_halo2::{BlobRecipe, BlobVertex, H2BlobMaterial};
use crate::render::views::game_views::Halo2Game;
use blam_shade::stage::ShaderStage;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render_methods::dx9_material::Dx9Rules;
use blam_sim::render_methods::render_state_dx9::Dx9DepthBias;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, Pass, PassRef, Sharing, StorageData, VertexKind, next_revision};
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::{Attribute, ValueType};

/// Bytes of a decal vertex: position, then the decal UV.
pub const DECAL_STRIDE: u32 = 20;

/// `decal.layer`'s blob, its `decal_scalar` where it has one, and the stage
/// it draws in (module doc).
pub fn decal_role(layer: u8) -> (Role, Option<f32>, EntryName) {
    match layer {
        0 => (Role::DecalLitAlphaBlend, None, entries::DECALS_PRELIGHT),
        1 => (Role::DecalLitAlphaBlend, None, entries::DECALS_ALPHA_BLEND),
        2 => (Role::DecalMultiply, Some(0.5), entries::DECALS_LATE),
        3 => (Role::DecalMultiply, Some(1.0), entries::DECALS_LATE),
        4 => (Role::DecalMax, None, entries::DECALS_LATE),
        5 => (Role::DecalAdd, None, entries::DECALS_LATE),
        _ => (Role::DecalError, None, entries::DECALS_LATE),
    }
}

/// `layer`'s pass state (module doc).
pub fn decal_state(layer: u8) -> PassState {
    let component = |src, dst, operation| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation };
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let over = component(F::One, F::OneMinusSrcAlpha, O::Add);
    let blend = match layer {
        0 | 1 | 5 => Some(over),
        2 => Some(component(F::Dst, F::Src, O::Add)),
        3 => Some(component(F::Dst, F::Zero, O::Add)),
        4 => Some(component(F::One, F::One, O::Max)),
        _ => None,
    };
    let compare = if layer >= 6 { wgpu::CompareFunction::Always } else { wgpu::CompareFunction::GreaterEqual };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(blend.map(|c| wgpu::BlendState { color: c, alpha: c })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(compare),
        cull: CullKey::BACK,
        bias: (Dx9Rules::HALO2.depth_bias)(DECAL_DEPTH_BIAS.offset, DECAL_DEPTH_BIAS.slope_scale),
        write_mask: [rgb, 0, 0, 0],
        ..PassState::default()
    }
}

/// What the game draws its decals and its decorators at, whatever a
/// decorator's shader adds (Halo 2 MCC Sapien 0xA70B40, 0xAA8BE0).
pub const DECAL_DEPTH_BIAS: Dx9DepthBias = Dx9DepthBias { offset: -1e-4, slope_scale: 0.0 };

/// The vertex stage for a pixel shader of `rows` `cb0` rows: its block is
/// those rows, then the view-projection, the colour and `window`: when the
/// decal is born and dies, and the clock.
fn decal_vertex_stage(rows: u32) -> Arc<ShaderStage> {
    let pad = if rows > 0 { format!("    pixel_rows: array<vec4<f32>, {rows}>,\n") } else { String::new() };
    let mut outputs = String::new();
    let mut writes = String::new();
    for n in 1..8 {
        let _ = writeln!(outputs, "    @location({}) tc{n}: vec4<f32>,", 3 + n);
        let _ = writeln!(writes, "    out.tc{n} = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
    }
    let source = format!(
        r#"struct DecalBlock {{
{pad}    view_projection: mat4x4<f32>,
    color: vec4<f32>,
    window: vec4<f32>,
}}
@group(3) @binding(3) var<uniform> decal: DecalBlock;

struct VsIn {{
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
}}

struct VsOut {{
    @builtin(position) position: vec4<f32>,
    @location(1) color0: vec4<f32>,
    @location(2) color1: vec4<f32>,
    @location(3) tc0: vec4<f32>,
{outputs}}}

@vertex
fn vs_h2_decal(v: VsIn) -> VsOut {{
    var out: VsOut;
    var clip = decal.view_projection * vec4<f32>(v.position, 1.0);
    clip.y = -clip.y;
    // An effect's decal stands from window.x to window.y of the clock (window.z).
    if (decal.window.z < decal.window.x || decal.window.z >= decal.window.y) {{
        clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    }}
    out.position = clip;
    out.color0 = decal.color;
    out.color1 = vec4<f32>(1.0);
    out.tc0 = vec4<f32>(v.uv, 0.0, 1.0);
{writes}    return out;
}}
"#
    );
    ShaderStage::wgsl("halo 2 decal vertex", source, "vs_h2_decal")
}

const LIVE_CORNERS: u32 = 3 * 16384;

fn live_vertex_stage(rows: u32) -> Arc<ShaderStage> {
    let placed = decal_vertex_stage(rows);
    let source = placed.source().text().replace(
        "struct VsIn {\n    @location(0) position: vec3<f32>,\n    @location(2) uv: vec2<f32>,\n}",
        "struct VsIn {\n    @location(0) unused: f32,\n    @builtin(vertex_index) slot: u32,\n}\n\
         struct Corner { position: vec4<f32>, uv: vec4<f32>, color: vec4<f32> }\n\
         @group(2) @binding(0) var<storage, read> corners: array<Corner>;",
    ).replace(
        "var clip = decal.view_projection * vec4<f32>(v.position, 1.0);",
        "if (v.slot >= arrayLength(&corners)) {\n\
             out.position = vec4<f32>(0.0, 0.0, -2.0 + v.unused * 0.0, 1.0);\n\
             return out;\n\
         }\n\
         let corner = corners[v.slot];\n\
         var clip = decal.view_projection * corner.position;",
    ).replace("out.color0 = decal.color;", "out.color0 = corner.color;")
        .replace("vec4<f32>(v.uv, 0.0, 1.0)", "corner.uv");
    ShaderStage::wgsl("Halo 2 live decal vertex", source, "vs_h2_decal")
}

/// A decal that always stands.
const ALWAYS: [f32; 2] = [-1.0e30, 1.0e30];

/// `color` as a decal of `life` is drawn in it at `age`.
fn color_at([r, g, b, a]: [f32; 4], life: Halo2DecalLife, age: f32) -> [f32; 4] {
    [r, g, b, a * (f32::from(life.alpha(age)) / 255.0)]
}

fn decal_material(
    library: &Library, layer: u8, bitmap: &MaterialTexture, color: [f32; 4], live: bool,
) -> Result<Arc<H2BlobMaterial>, String> {
    let (role, scalar, entry) = decal_role(layer);
    H2BlobMaterial::new(library, role, BlobRecipe {
        entry,
        vertex: BlobVertex::Own {
            stage: if live { live_vertex_stage } else { decal_vertex_stage },
            rows: 6,
            layout: if live { placeholder_layout().id() } else { position_texcoord_layout().id() },
            attributes: if live { vec![Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Float }] } else { vec![
                Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Vec3 },
                Attribute { semantic: "TEXCOORD0".to_owned(), location: 2, ty: ValueType::Vec2 },
            ] },
        },
        state: decal_state(layer),
        blend_constant: None,
        texture: &|_| bitmap.clone(),
        constants: if scalar.is_some() { &["decal_scalar"] } else { &[] },
        values: Arc::new(move |draw, rows| {
            if let Some(scalar) = scalar {
                rows.constant(0, &[scalar]);
            }
            let time = draw.frame.time;
            rows.vertex(0, &draw.view.view_projection());
            rows.vertex(4, &[color, [ALWAYS[0], ALWAYS[1], time, 0.0]]);
        }),
    })
}

/// A decal bitmap's sampler: linear with mips, clamped.
pub const DECAL_SAMPLER: SamplerState = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };

/// `decal`'s mesh: its vertices in [`position_texcoord_layout`], its triangles, one part
/// of `material`.
fn append_mesh(decal: &Halo2DecalMesh, vertices: &mut Vec<u8>, indices: &mut Vec<u32>) -> std::ops::Range<u32> {
    let base = (vertices.len() / DECAL_STRIDE as usize) as u32;
    vertices.extend(decal.vertices.iter().flat_map(|v| v.position.iter().chain(&v.texcoord)).flat_map(|v| v.to_le_bytes()));
    let start = indices.len() as u32;
    indices.extend(decal.triangles.iter().filter(|t| t.iter().all(|&i| usize::from(i) < decal.vertices.len())).flatten().map(|&i| base + u32::from(i)));
    start..indices.len() as u32
}

/// Halo 2's scenario decals, indexed by every cluster that can draw them.
pub struct Halo2DecalLayer {
    draws: Vec<(u32, EntryName, Vec<ClusterReference>)>,
    live: Option<LiveLayer>,
}

impl Halo2DecalLayer {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let Some(assembly) = level.assembly.halo2() else { return Ok(None) };
        if assembly.decals.is_empty() && cx.effects.runnable().decals.is_empty() {
            return Ok(None);
        }
        let Some(library) = H2BlobMaterial::library(cx) else { return Ok(None) };
        let build = cx.materials()?;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut draws = Vec::new();
        let mut materials = std::collections::HashMap::new();
        for decal in &assembly.decals {
            cx.cancel.check()?;
            let Some(bitmap) = decal.bitmap.as_ref() else { continue };
            let Some(key) = cx.tags.noted(cx.tags.key(bitmap)) else { continue };
            let named = key.clone();
            let material_key = (key.clone(), decal.layer, decal.bitmap_index, decal.color.map(f32::to_bits));
            let material = *materials.entry(material_key).or_insert_with(|| {
                let texture = build.textures.get(cx.tags, &BitmapUse::Tag(key), decal.bitmap_index as u32, TextureKind::D2, DECAL_SAMPLER)?;
                let [r, g, b] = decal.color;
                match guarded_result(cx.tags, Some(&named), || decal_material(&library, decal.layer, &texture, [r, g, b, 1.0], false)) {
                    Ok(passes) => Some(sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false })),
                    Err(why) => {
                        cx.note(format!("{}: {why}", decal.definition.path));
                        None
                    }
                }
            });
            let Some(material) = material else { continue };
            let range = append_mesh(decal, &mut vertices, &mut indices);
            if !range.is_empty() {
                draws.push((decal, material, range));
            }
        }
        let vertices = blam_tags::render_geometry::VertexRange::from(vertices);
        let indices = blam_tags::render_geometry::IndexRange::from(indices);
        let draws = draws.into_iter().map(|(decal, material, range)| {
            let bounds = Aabb::from_points(decal.vertices.iter().map(|v| v.position));
            let mut part = MeshPart::new(range.start, range.end - range.start, material);
            part.kind = PartKind::Transparent;
            let mesh = sink.mesh(MeshDesc::new(position_texcoord_layout(), vertices.clone(), indices.clone(), vec![part], bounds));
            let slot = sink.instance(Instance {
                mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
                fade: FadeRange::default(), cluster: Some((decal.bsp, decal.cluster)), tags: DrawableTags::DECAL,
                pick: PickId::new(pick_kind::DECAL, decal.scenario_decal), object: None, parts: PartChoice::All, layer: Layer::Decals,
            });
            let clusters = if decal.clusters.is_empty() {
                vec![ClusterReference { bsp: decal.bsp, cluster: decal.cluster }]
            } else {
                decal.clusters.clone()
            };
            (slot, decal_role(decal.layer).2, clusters)
        }).collect::<Vec<_>>();
        let live = LiveLayer::build(cx, sink, level, &library)?;
        Ok((!draws.is_empty() || live.is_some()).then_some(Self { draws, live }))
    }
}

impl LayerOutput for Halo2DecalLayer {
    fn rebase(&mut self, at: SceneBase) {
        for (slot, _, _) in &mut self.draws {
            *slot += at.instance;
        }
        if let Some(live) = &mut self.live {
            for (slot, _, _) in live.slots.values_mut() {
                *slot += at.instance;
            }
        }
    }
}

impl FrameFeature<Halo2Game> for Halo2DecalLayer {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        if let Some(live) = &mut self.live {
            live.advance(sim.effects.take_decals(), cx.moment.time);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.push(cx, out, false);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.push(cx, out, true);
    }
}

impl Halo2DecalLayer {
    fn push(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, warm: bool) {
        let visible: std::collections::HashSet<_> = cx.visible.clusters.iter().copied().collect();
        for (slot, id, entry) in [
            (Halo2Slot::Shadows, StageId::DecalsLight, entries::DECALS_PRELIGHT),
            (Halo2Slot::SelfIllumination, StageId::DecalsPrimary, entries::DECALS_ALPHA_BLEND),
            (Halo2Slot::DecalsLate, StageId::DecalsSecondary, entries::DECALS_LATE),
        ] {
            let mut draws: Vec<_> = self.draws.iter().filter(|(_, pass, clusters)| {
                *pass == entry && (warm || clusters.iter().any(|cluster| visible.contains(cluster)))
            }).map(|&(slot, _, _)| (slot, 1.0)).collect();
            if let Some(live) = &self.live {
                let mut live_draws: Vec<_> = live.slots.values().filter(|(_, layer, _)| *layer == entry).map(|(slot, _, _)| (*slot, 1.0)).collect();
                live_draws.sort_unstable_by_key(|&(slot, _)| slot);
                draws.extend(live_draws);
            }
            if draws.is_empty() {
                continue;
            }
            out.push(slot, StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                view: Some(Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(draws, Vec::new())), viewport: None })),
                ..StageDesc::draw(id, DrawStage { select: Select { tags: DrawableTags::DECAL, pass: PassFilter::All }, entry, order: DrawOrder::AsListed, ..DrawStage::default() })
            });
        }
    }
}

type LiveKey = (String, u8, usize);
/// Each live decal's clusters, the object of the effect that made it, and its
/// corners.
type LiveCells = Vec<(Vec<ClusterReference>, Option<ObjectIndex>, StorageData)>;

struct LiveLayer {
    level: LoadedLevel,
    definitions: HashMap<String, Halo2DecalDefinition>,
    recent: Halo2DecalRecent,
    /// When each was made, by the effect of which object.
    live: Vec<(f64, Option<ObjectIndex>, Halo2DecalMesh)>,
    slots: HashMap<LiveKey, (u32, EntryName, Arc<Mutex<LiveCells>>)>,
    time: f64,
}

impl LiveLayer {
    fn build(cx: &LoadCx<'_>, sink: &mut SceneSink, level: &LoadedLevel, library: &Library) -> Result<Option<Self>, LoadError> {
        let build = cx.materials()?;
        let mut definitions = HashMap::new();
        let mut warnings = Vec::new();
        halo2_decal_definitions_add(cx.tags, &mut definitions, cx.effects.runnable().decals.iter().cloned(), &mut warnings);
        for warning in warnings {
            cx.note(warning);
        }
        let mut names: Vec<_> = definitions.keys().collect();
        names.sort_unstable();
        let mut slots = HashMap::new();
        let vertices = VertexRange::from(vec![0u8; LIVE_CORNERS as usize * 4]);
        let indices = IndexRange::from((0..LIVE_CORNERS).collect::<Vec<_>>());
        let bounds = level.bsps.iter().fold(Aabb::EMPTY, |bounds, bsp| {
            let [min, max] = bsp.structure.world_bounds;
            bounds.union(Aabb { min, max })
        });
        for name in names {
            let definition = &definitions[name];
            let Some(bitmap) = &definition.bitmap else { continue };
            let Some(bitmap_key) = cx.tags.noted(cx.tags.key(bitmap)) else { continue };
            for image in 0..definition.sheet.sizes.len().max(1) {
                cx.cancel.check()?;
                let key = (bitmap.path.to_ascii_lowercase(), definition.layer, image);
                if slots.contains_key(&key) {
                    continue;
                }
                let Some(texture) = build.textures.get(cx.tags, &BitmapUse::Tag(bitmap_key.clone()), image as u32, TextureKind::D2, DECAL_SAMPLER) else { continue };
                let made = guarded_material(cx.tags, Some(&bitmap_key), || decal_material(library, definition.layer, &texture, [1.0; 4], true).ok());
                let Some(inner) = made else { continue };
                let entry = decal_role(definition.layer).2;
                let (Some(original), cells) = (inner.pass(entry, VertexKind::World), Arc::new(Mutex::new(Vec::new()))) else { continue };
                let mut interface = original.interface.as_deref().cloned().unwrap_or_default();
                interface.buffers.push(StorageBinding { name: "corners".to_owned(), binding: 0 });
                let pass = Arc::new(Pass { vertex: original.vertex.clone(), fragment: original.fragment.clone(), interface: Some(Arc::new(interface)), state: original.state.clone(), rows: original.rows, layout: original.layout });
                let material = LiveMaterial { revision: next_revision(), inner, pass, entry, cells: Arc::clone(&cells) };
                let material = sink.material(MaterialEntry { passes: Arc::new(material), origin: None, wants_scope_camera: false });
                let mesh = sink.mesh(MeshDesc::new(placeholder_layout(), vertices.clone(), indices.clone(), vec![MeshPart::new(0, LIVE_CORNERS, material)], bounds));
                let slot = sink.instance(Instance {
                    mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None,
                    fade: FadeRange::default(), cluster: None, tags: DrawableTags::DECAL, pick: PickId::NONE,
                    object: None, parts: PartChoice::All, layer: Layer::Decals,
                });
                slots.insert(key, (slot, entry, cells));
            }
        }
        Ok((!cx.effects.runnable().decals.is_empty()).then_some(Self {
            level: level.clone(), definitions, recent: Halo2DecalRecent::default(), live: Vec::new(), slots, time: 0.0,
        }))
    }

    fn advance(&mut self, requests: Vec<blam_sim::effects::effect_world::DecalRequest>, time: f64) {
        if time < self.time {
            self.live.clear();
            self.recent = Halo2DecalRecent::default();
        } else if time == self.time && requests.is_empty() {
            return;
        }
        self.time = time;
        self.live.retain(|(born, _, mesh)| mesh.life.lifetime <= 0.0 || (time - born) < f64::from(mesh.life.lifetime));
        for request in requests {
            let at = Halo2EffectDecalRequest {
                definition: request.decal, origin: request.origin, velocity: request.direction,
                radius_modifier: request.scale, time: request.time as f32,
            };
            let meshes = halo2_effect_decal_new(&self.level.level, &self.definitions, &at, &mut DecalRandom(request.seed), &mut self.recent);
            self.live.extend(meshes.into_iter().map(|mesh| (request.time, request.owner, mesh)));
        }
        if self.live.len() > MOST_DECALS {
            self.live.drain(..self.live.len() - MOST_DECALS);
        }
        let mut batches: HashMap<LiveKey, LiveCells> = HashMap::new();
        for (born, owner, mesh) in &self.live {
            let Some(bitmap) = &mesh.bitmap else { continue };
            let age = (time - born) as f32;
            let [r, g, b] = mesh.color;
            let color = color_at([r, g, b, 1.0], mesh.life, age);
            let mut bytes = Vec::new();
            for triangle in mesh.triangles.iter().filter(|triangle| triangle.iter().all(|&i| usize::from(i) < mesh.vertices.len())) {
                for &i in triangle {
                    let v = &mesh.vertices[usize::from(i)];
                    let [x, y, z] = v.position;
                    let [u, v] = v.texcoord;
                    bytes.extend([[x, y, z, 1.0], [u, v, 0.0, 1.0], color].into_iter().flatten().flat_map(f32::to_le_bytes));
                }
            }
            if !bytes.is_empty() {
                let clusters = if mesh.clusters.is_empty() { vec![ClusterReference { bsp: mesh.bsp, cluster: mesh.cluster }] } else { mesh.clusters.clone() };
                batches.entry((bitmap.path.to_ascii_lowercase(), mesh.layer, mesh.bitmap_index)).or_default()
                    .push((clusters, *owner, StorageData::new(bytes.into())));
            }
        }
        for (key, (_, _, cells)) in &self.slots {
            *cells.lock().unwrap_or_else(PoisonError::into_inner) = batches.remove(key).unwrap_or_default();
        }
    }
}

/// Whether a live decal draws in `draw`'s view: one of its clusters is seen,
/// and the view does not hide the type of the object whose effect made it.
fn drawn(draw: &DrawContext<'_>, clusters: &[ClusterReference], owner: Option<ObjectIndex>) -> bool {
    let frame = draw.frame;
    let objects = draw.world.objects.objects();
    live_shown(clusters, owner, |cluster| frame.visible.clusters.contains(cluster), |owner| {
        carrier_shown_by(&frame.hidden, frame.only.is_some(), objects, owner)
    })
}

fn live_shown(
    clusters: &[ClusterReference],
    owner: Option<ObjectIndex>,
    seen: impl Fn(&ClusterReference) -> bool,
    shown: impl Fn(ObjectIndex) -> bool,
) -> bool {
    clusters.iter().any(seen) && owner.is_none_or(shown)
}

struct LiveMaterial {
    revision: u64,
    inner: Arc<H2BlobMaterial>,
    pass: PassRef,
    entry: EntryName,
    cells: Arc<Mutex<LiveCells>>,
}

impl MaterialPasses for LiveMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| self.pass.clone())
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts { sharing: Sharing::Draw, ..self.inner.facts(entry) }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind(entry, draw, out);
        let cells = self.cells.lock().unwrap_or_else(PoisonError::into_inner);
        let mut bytes = Vec::new();
        for (clusters, owner, records) in &*cells {
            if drawn(draw, clusters, *owner)
                && bytes.len() + records.bytes.len() <= LIVE_CORNERS as usize * 48
            {
                bytes.extend_from_slice(&records.bytes);
            }
        }
        out.storage(0, &StorageData::new(bytes.into()));
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind_draw(entry, draw, out);
    }

    fn live_indices(&self, _: EntryName, draw: &DrawContext<'_>) -> Option<std::ops::Range<u32>> {
        let cells = self.cells.lock().unwrap_or_else(PoisonError::into_inner);
        let mut count = 0;
        for (clusters, owner, records) in &*cells {
            let corners = (records.bytes.len() / 48) as u32;
            if drawn(draw, clusters, *owner) && count + corners <= LIVE_CORNERS {
                count += corners;
            }
        }
        Some(0..count)
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.inner.images(visit); }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(self.entry, VertexKind::World, &self.pass);
    }
}

#[cfg(test)]
mod tests {
    use blam_shade::stage::StageSource;

    use super::*;

    /// A live decal made by a hidden object's effect leaves the view that
    /// hides its type; one made by no object, or a shown one, stays.
    /// Control: an unseen cluster draws nothing.
    #[test]
    fn a_hidden_objects_live_decals_go_with_it() {
        let here = [ClusterReference { bsp: 0, cluster: 3 }];
        let seen = |cluster: &ClusterReference| cluster.cluster == 3;
        let shown = |object: ObjectIndex| object != ObjectIndex(4);
        assert!(!live_shown(&here, Some(ObjectIndex(4)), seen, shown));
        assert!(live_shown(&here, Some(ObjectIndex(5)), seen, shown));
        assert!(live_shown(&here, None, seen, shown));
        assert!(!live_shown(&[ClusterReference { bsp: 0, cluster: 2 }], None, seen, shown), "control");
    }

    /// Each layer's blob, scalar and stage follow the table; the multiply
    /// layers differ only in their scalar and blend (the control: they are
    /// not one state).
    #[test]
    fn layers_follow_rasterizer_decals_draw() {
        assert_eq!(decal_role(0).2, entries::DECALS_PRELIGHT);
        assert_eq!(decal_role(1).2, entries::DECALS_ALPHA_BLEND);
        assert_eq!((decal_role(2).0, decal_role(2).1), (Role::DecalMultiply, Some(0.5)));
        assert_eq!((decal_role(3).0, decal_role(3).1), (Role::DecalMultiply, Some(1.0)));
        assert_eq!(decal_role(9).0, Role::DecalError);
        assert_ne!(decal_state(2), decal_state(3));
        let max = decal_state(4).blend[0].state().unwrap();
        assert_eq!(max.color.operation, wgpu::BlendOperation::Max);
        assert_eq!(decal_state(6).depth_compare.function(), wgpu::CompareFunction::Always);
        assert_eq!(decal_state(0).depth_compare.function(), wgpu::CompareFunction::GreaterEqual);
        assert!(!decal_state(0).depth_write && decal_state(0).write_mask[0] == 0x7, "RGB only, no depth write");
        assert!(decal_state(6).blend[0].state().is_none());
        assert_eq!(decal_state(0).cull, CullKey::BACK, "the table's cull CCW, as the structure's");
        for layer in 0..=6 {
            let bias = decal_state(layer).bias.state();
            assert_eq!((bias.constant, bias.slope_scale), (1677, 0.0), "nearer, by steps of a float depth, not by a part of the window's");
        }
    }

    /// The vertex stage validates in naga with and without pixel rows, and
    /// writes every input a translated pixel stage can read.
    #[test]
    fn the_decal_vertex_stage_validates() {
        for rows in [0, 1] {
            let stage = decal_vertex_stage(rows);
            let StageSource::Wgsl(text) = stage.source() else { panic!("WGSL") };
            assert!(text.contains("@location(10) tc7") && text.contains("out.color0 = decal.color;"));
            assert!(text.contains("decal.window.z < decal.window.x"), "an effect decal's window");
            let module = naga::front::wgsl::parse_str(text).unwrap();
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
        }
        let live = live_vertex_stage(1);
        let StageSource::Wgsl(text) = live.source() else { panic!("WGSL") };
        assert!(text.contains("out.color0 = corner.color;"));
        let module = naga::front::wgsl::parse_str(text).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }

    /// An effect's decal fades by its color's alpha alone; a scenario's, which
    /// has no life, keeps its color whatever the clock (the control).
    #[test]
    fn a_decal_fades_by_its_alpha() {
        let color = [0.5, 0.25, 1.0, 1.0];
        let life = Halo2DecalLife { lifetime: 8.0, decay: 4.0 };
        assert_eq!(color_at(color, life, 3.0), color);
        assert_eq!(color_at(color, life, 6.0), [0.5, 0.25, 1.0, 128.0 / 255.0]);
        assert_eq!(color_at(color, Halo2DecalLife::default(), 1000.0 - ALWAYS[0]), color);
    }

    /// A decal's mesh keeps its triangles and UVs in the shared buffers.
    #[test]
    fn decal_meshes_keep_local_triangles_when_packed_together() {
        use blam_sim::structures::structure_runtime_decals_halo2::Halo2DecalVertex;
        let vertex = |x: f32, y: f32| Halo2DecalVertex { position: [x, y, 2.0], texcoord: [x, y] };
        let decal = Halo2DecalMesh { vertices: vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)], triangles: vec![[0, 1, 2]], ..Halo2DecalMesh::default() };
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        assert_eq!(append_mesh(&decal, &mut vertices, &mut indices), 0..3);
        assert_eq!(append_mesh(&decal, &mut vertices, &mut indices), 3..6);
        assert_eq!(indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(vertices.len(), 120);
        assert_eq!(f32::from_le_bytes(vertices[32..36].try_into().unwrap()), 1.0, "vertex 1's u");
    }
}
