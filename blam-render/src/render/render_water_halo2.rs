//! Halo 2's camera-relative water grid, its sky reflection and the scene
//! copy first requested by a refraction draw.

use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_view::View;
use blam_sim::render::render_water_halo2::{Halo2WaterDefinition, WaterCamera, water_grid, water_transform};
use blam_sim::render_methods::render_method_definitions_halo2::Dx9ParameterValue;
use blam_sim::render_methods::render_method_forms::ExternTexture;
use blam_sim::render_methods::surface_shader::{SurfaceShader, surface_shader};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_tags::TagReferenceAt;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;

use crate::decorators::decorators_halo2::{DecoratorVertex, decorator_bank, decorator_layout, fade_row};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_patchy_fog_halo2::fog_at;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, CopyBefore, CopyWhen, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TextureSlot};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::screen_postprocess_halo2::{BlobQuad, H2AlphaFill, TARGET_FORMAT, in_view, into_color, into_picture, view_planes};
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render::views::render_player_view_halo2::SkyPlace;
use crate::render_methods::dx9_material::{Dx9Material, layer_entry};
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, Pass, PassRef, VertexKind, next_revision};
use crate::render_methods::render_method_submit_halo2::{FRAME_COPY_TARGET, WATER_REFRACTION_TARGET};

const WATER: EntryName = EntryName("h2 water");
const WATER_EDGE_BLEND: EntryName = EntryName("h2 water edge blend");
const ALPHA_CLEAR: EntryName = EntryName("h2 water alpha clear");
const SKY: EntryName = EntryName("h2 sky");
const REFLECTION: TargetRef = TargetRef::Frame(TargetId::WaterReflection);
const REFLECTION_SIZE: [u32; 2] = [512, 256];

/// The first vertex constant `render_water_set_constants` writes.
pub const WATER_FIRST_ROW: usize = 21;

/// c21, `xmmword_CC5BF0`.
pub const WATER_SCREEN_ROW: [f32; 4] = [1.0, -1.0, -1.0, 0.5];

/// c23's `w`, `0x3EFE76C9`.
pub const WATER_SUN_W: f32 = f32::from_bits(0x3EFE_76C9);

/// The water's limit on its divisors (`dword_BAC9F8`).
const WATER_EPSILON: f32 = 1e-4;

/// `render_water_set_constants`' c21–c25 (module doc); `z_far` is the
/// view's far clip (`0x1B9C8DC`).
pub fn water_vertex_rows(water: &Halo2WaterDefinition, z_far: f32) -> [[f32; 4]; 5] {
    let eps = WATER_EPSILON;
    let reciprocal = |v: f32| if v > eps { 1.0 / v } else { v };
    let c22 = [water.center[0], -water.center[1], reciprocal(water.extents[0]), reciprocal(water.extents[1])];
    let (sh, ch) = water.sun_dir_heading.sin_cos();
    let (sp, cp) = water.sun_dir_pitch.sin_cos();
    let c23 = [ch * sp * 0.5 + 0.5, sh * sp * 0.5 + 0.5, cp * 0.5 + 0.5, WATER_SUN_W];
    let (near, far, farz) = (water.fog_near, water.fog_far, water.farz);
    let c24 = if farz > eps && near > eps && far > eps && far - near > eps {
        let (n, f) = (near / farz * z_far, far / farz * z_far);
        [1.0 / (f - n), -(n / (f - n)), 0.0, 0.0]
    } else {
        [0.0; 4]
    };
    let [r, g, b] = water.sun_spot_color;
    [WATER_SCREEN_ROW, c22, c23, c24, [r, g, b, 1.0]]
}

/// `render_water`'s pixel c0–c3 for a camera looking along `forward`
/// (module doc).
pub fn water_pixel_constants(water: &Halo2WaterDefinition, forward: [f32; 3]) -> [[f32; 4]; 4] {
    let angle = forward[0].atan2(forward[1]) + water.rotate_offset;
    let (sin, cos) = angle.sin_cos();
    let turn = [cos, sin, -sin, cos];
    let scaled = |k: f32| turn.map(|v| v * k);
    let [r, g, b] = water.horizon_color;
    [scaled(water.reflection_bump_scale), scaled(-water.refraction_bump_scale), scaled(water.fresnel_scale), [r, g, b, 1.0]]
}

/// The grid as a mesh of the translated stages' vertex (only `POSITION0`
/// read), drawn with `parts`; it follows the camera, so its bounds are the
/// world's.
pub fn water_mesh(water: &Halo2WaterDefinition, parts: Vec<MeshPart>) -> MeshDesc {
    let (vertices, indices) = water_grid(water);
    let mut bytes = Vec::with_capacity(vertices.len() * crate::decorators::decorators_halo2::DECORATOR_STRIDE as usize);
    for position in &vertices {
        DecoratorVertex { position: *position, ..DecoratorVertex::default() }.write(&mut bytes);
    }
    let count = indices.len() as u32;
    let parts = parts.into_iter().map(|p| MeshPart { index_start: 0, index_count: count, ..p }).collect();
    MeshDesc::new(decorator_layout(), bytes, indices, parts, Aabb { min: [-1.0e5; 3], max: [1.0e5; 3] })
}

/// `render_water`'s reflection view (halo2_mcc_tool `sub_8E2C70`): a copy
/// of the frame's render projection whose `world_to_view` 4×3 (the first 13
/// floats, written by `sub_8DA640` as the inverse of `view_to_world`, whose
/// axes are right `f × u`, up `right × f` and back `−f`, the eye last) has
/// floats 7..9 negated and float 12 set to `2h − float 12`; `view_to_world`
/// is then rebuilt from it (`sub_6C7900`). In a `real_matrix4x3`
/// (`scale, i, j, k, translation`, a point `x·i + y·j + z·k + t`) floats
/// 7..9 are `k`, the column world z goes through: every view axis's z
/// component, so the rotation is the view's times the world's mirror
/// `diag(1, 1, −1)` (sky directions land where the true mirror camera
/// sees them, `d → (dx, dy, −dz)`), not a turn over the camera's own up.
/// Float 12 is the translation's back component. Here: the view
/// matrix's column 2 negated and its `[3][2]` replaced, as the game does
/// (the sky stage's draws read `world_to_view`, `sub_B0E8D0`).
///
/// The sky the stage draws keeps the frame's node matrices (`render_sky`
/// offsets them by the global origin, `sub_8EB100(&global_origin, …)`,
/// matrices built once from the real camera), so `position` stays the
/// real eye; `forward` is the mirrored view's.
pub fn mirrored_view(view: &View, height: f32) -> View {
    let mut out = *view;
    for r in 0..3 {
        out.view[2][r] = -view.view[2][r];
    }
    out.view[3][2] = 2.0 * height - view.view[3][2];
    out.forward = [view.forward[0], view.forward[1], -view.forward[2]];
    out
}

struct WaterGrid {
    bsp: BspIndex,
    definition: Halo2WaterDefinition,
    instance: u32,
    copy: Option<CopyWhen>,
    reflection: bool,
    ripple: Option<(u32, MaterialTexture)>,
}

pub struct Halo2Water {
    assembly: Arc<LevelAssembly>,
    grids: Vec<WaterGrid>,
    clear_alpha: BlobQuad,
}

impl Halo2Water {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(loaded) = cx.level else { return Ok(None) };
        let Some(assembly) = loaded.assembly.halo2() else { return Ok(None) };
        let mut grids = Vec::new();
        for bsp in &assembly.bsps {
            let Some(definition) = &bsp.water else { continue };
            match make_grid(cx, sink, bsp.index, definition) {
                Ok(grid) => grids.push(grid),
                Err(why) => cx.note(why),
            }
        }
        if grids.is_empty() {
            return Ok(None);
        }
        let alpha = H2AlphaFill::new(ALPHA_CLEAR, 0.0).map_err(LoadError::Failed)?;
        let clear_alpha = BlobQuad::new(sink, Layer::Water, vec![Arc::new(alpha)]);
        Ok(Some(Self { assembly: Arc::clone(&loaded.assembly), grids, clear_alpha }))
    }

    fn active(&self, visible: &VisibleLevel, view: &View, game: &Halo2View) -> Option<&WaterGrid> {
        if visible.outside {
            return None;
        }
        let cluster = visible.start?;
        let grid = self.grids.iter().find(|grid| grid.bsp == cluster.bsp)?;
        let fog = &game.fog.render;
        let disabled = fog.as_ref().map_or_else(
            || fog_at(&self.assembly, cluster, view).is_some_and(|fog| fog.immersion.disable_water),
            |fog| fog.immersion.disable_water,
        );
        (!disabled).then_some(grid)
    }

    fn reflection(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>, grid: &WaterGrid, warm: bool) {
        let [r, g, b] = grid.definition.horizon_color.map(f64::from);
        let targets = into_color(REFLECTION);
        out.push(Halo2Slot::WaterReflection, StageDesc {
            targets: targets.clone(),
            clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: None, stencil: None }),
            ..StageDesc::clear(StageId::WaterReflectionClear)
        });
        let sky = cx.game.halo2().and_then(|game| self.assembly.halo2()?.fog.skies.get(usize::from(game.sky?))?.as_ref());
        if sky.is_none() && !warm {
            return;
        }
        let visible = VisibleSet::new(cx.visible.set.instances.iter().copied().filter(|&(slot, _)| cx.world.instance(slot).tags.intersects(DrawableTags::SKY)).collect(), Vec::new());
        if visible.instances.is_empty() {
            return;
        }
        let view = mirrored_view(&cx.input.view, grid.definition.height);
        let placed = sky.map_or(SkyPlace::ORIGIN, |sky| SkyPlace::of(sky, view.position));
        let view = View { size: REFLECTION_SIZE, ..placed.seen_by(&view) };
        let overrides = cx.game.halo2().map(|game| Arc::new(DrawOverrides {
            values: vec![(None, "u_h2_fog", OverrideValue::Rows(placed.fog_rows(&game.fog.atmosphere).into()))],
            ..DrawOverrides::default()
        }));
        let draw = DrawStage { select: select(DrawableTags::SKY), entry: SKY, overrides, ..DrawStage::default() };
        out.push(Halo2Slot::WaterReflection, StageDesc {
            targets,
            view: Some(Arc::new(StageView { view, visible: Some(visible), viewport: None })),
            ..StageDesc::draw(StageId::WaterReflection, draw)
        });
    }

    fn stages_for(&self, cx: &FrameContext<'_>, grid: &WaterGrid, out: &mut StageList<Halo2Game>, warm: bool) {
        let view = &cx.input.view;
        let edge = in_view(cx.world, &cx.visible.set, WATER_EDGE_BLEND, DrawableTags::STRUCTURE);
        if edge || warm {
            let draw = DrawStage { select: select(DrawableTags::STRUCTURE), entry: WATER_EDGE_BLEND, order: DrawOrder::BackToFront, ..DrawStage::default() };
            out.push(Halo2Slot::WaterReflection, StageDesc { targets: into_picture(), ..StageDesc::draw(StageId::WaterEdgeBlend, draw) });
        }
        if grid.reflection {
            self.reflection(cx, out, grid, warm);
        }
        if !edge || warm {
            out.push(Halo2Slot::Water, self.clear_alpha.stage(StageId::WaterEdgeBlend, ALPHA_CLEAR, view, into_color(TargetRef::Ldr), &[]));
        }
        let visible = VisibleSet::new(vec![(grid.instance, 1.0)], Vec::new());
        let mut textures = Vec::new();
        if let Some((slot, image)) = &grid.ripple {
            textures.push((None, TextureSlot::Index(*slot), image.clone()));
        }
        let overrides = Arc::new(DrawOverrides { textures, ..DrawOverrides::default() });
        let copy_before = grid.copy.into_iter().map(|when| CopyBefore { from: TargetRef::Ldr, to: copy_target(when), when }).collect();
        let draw = DrawStage { select: select(DrawableTags::WATER), entry: WATER, overrides: Some(overrides), copy_before, ..DrawStage::default() };
        // Reflection is a DX9 extern bound at draw time, so it isn't one of
        // the material's enumerated frame textures.
        let reads = grid.reflection.then_some((REFLECTION, Read::Sample)).into_iter()
            .chain(grid.copy.map(|when| (copy_target(when), Read::Material))).collect();
        out.push(Halo2Slot::Water, StageDesc {
            targets: into_picture(),
            reads,
            view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
            ..StageDesc::draw(StageId::Water, draw)
        });
    }
}

fn copy_target(when: CopyWhen) -> TargetRef {
    match when {
        CopyWhen::Once => WATER_REFRACTION_TARGET,
        CopyWhen::EachDraw | CopyWhen::EachGroup => FRAME_COPY_TARGET,
    }
}

/// Refraction uses a single copy: the grid may take it before the sorted
/// transparent list, otherwise the list's first reader takes it (0x811790).
pub(crate) fn refraction_copies(stages: &mut [StageDesc], allowed: bool) {
    use crate::render::render_stages::StageKind;

    let mut grid_copies = false;
    for stage in stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        let is_grid = stage.id == StageId::Water;
        let is_sorted = stage.id == StageId::Transparents;
        let may_copy = allowed && (is_grid || is_sorted && !grid_copies);
        draw.copy_before.retain(|copy| copy.to != WATER_REFRACTION_TARGET || may_copy);
        if !allowed {
            stage.reads.retain(|(target, _)| *target != WATER_REFRACTION_TARGET);
        } else if is_sorted && grid_copies {
            // The draw's copy request no longer advertises the read to the
            // planner. Keep the grid's copy alive for the sorted readers.
            for (target, read) in &mut stage.reads {
                if *target == WATER_REFRACTION_TARGET {
                    *read = Read::Sample;
                }
            }
        }
        grid_copies |= is_grid && draw.copy_before.iter().any(|copy| copy.to == WATER_REFRACTION_TARGET);
    }
}

/// The water grid writes c0–c2 before the late material draws (0x811800).
/// A stage before the grid still reads its own constants.
pub(crate) fn carried_bumpenv(draw: &DrawContext<'_>, register: usize) -> Option<[f32; 4]> {
    if !carries_water_bumps(draw.stage) {
        return None;
    }
    draw.frame.game.halo2()?.carried_bumpenv?.get(register).copied()
}

fn carries_water_bumps(stage: StageId) -> bool {
    matches!(
        stage,
        StageId::Transparents | StageId::Hologram | StageId::Camo | StageId::Shield
            | StageId::Particles | StageId::DistortionAccumulate | StageId::BloomSource
    )
}

fn select(tags: DrawableTags) -> Select {
    Select { tags, pass: PassFilter::All }
}

impl LayerOutput for Halo2Water {
    fn rebase(&mut self, at: SceneBase) {
        self.clear_alpha.rebase(at);
        for grid in &mut self.grids {
            grid.instance += at.instance;
        }
    }
}

impl FrameFeature<Halo2Game> for Halo2Water {
    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo2ViewState, out: &mut Halo2View) {
        let active = cx.visible.and_then(|visible| self.active(visible, &cx.input.view, out));
        out.carried_bumpenv = active.map(|grid| {
            let [reflection, refraction, fresnel, _] = water_pixel_constants(&grid.definition, cx.input.view.forward);
            [reflection, refraction, fresnel]
        });
    }

    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if self.grids.iter().any(|grid| grid.reflection) {
            out.push(TargetDesc::sized(TargetId::WaterReflection, TARGET_FORMAT, REFLECTION_SIZE));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        if let Some(grid) = cx.game.halo2().and_then(|game| self.active(cx.visible, &cx.input.view, game)) {
            self.stages_for(cx, grid, out, false);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        for grid in &self.grids {
            self.stages_for(cx, grid, out, true);
        }
    }

    fn images(&self, _: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for (_, image) in self.grids.iter().filter_map(|grid| grid.ripple.as_ref()) {
            visit(image.clone(), TextureKind::D2);
        }
    }
}

fn make_grid(cx: &LoadCx<'_>, sink: &mut SceneSink, bsp: BspIndex, definition: &Halo2WaterDefinition) -> Result<WaterGrid, String> {
    let reference = definition.shader.as_ref().ok_or("Halo 2 water has no shader")?;
    let group = reference.group.ok_or("Halo 2 water shader has no group")?;
    let shader = surface_shader(cx.tags, Some(TagReferenceAt { group, name: &reference.path }));
    let SurfaceShader::Halo2(tag) = &shader else { return Err(format!("{}: no Halo 2 water shader", reference.path)) };
    let level = tag.levels.first().ok_or_else(|| format!("{}: no water shader level", reference.path))?;
    // `LightmapPerPixel` holds indirect implementation 0. The unlit BSP
    // material's `Lightmap` entry selects implementation 3 instead.
    let form = level.layers[Dx9Layer::LightmapPerPixel as usize].first().ok_or_else(|| format!("{}: no water lightmap pass", reference.path))?;
    let materials = cx.materials().map_err(|error| error.to_string())?;
    let inner = Dx9Material::for_water_grid(materials, &shader, form, decorator_layout().id())
        .map_err(|why| format!("{}: {why}", reference.path))?;
    let source = layer_entry(Dx9Layer::Lightmap);
    let pass = inner.pass(source, VertexKind::World).ok_or_else(|| format!("{}: no drawable water pass", reference.path))?;
    let reflection = inner.uses_texture_role(source, ExternTexture::WaterReflection);
    let ripple = form.textures.first().and_then(|texture| {
        let Dx9ParameterValue::Bitmap(path) = &texture.value else { return None };
        // Animated water maps use the shared DX9 image bank. Static and
        // zero-period maps bind the first authored image through the signed table.
        if form.image_animations.get(&texture.parameter).is_some_and(|animation| animation.period > 0.0) {
            return None;
        }
        let binding = pass.interface.as_deref()?.textures.iter().find(|texture| texture.name == "s0")?;
        let index = crate::render_methods::shader_pass::texture_index(binding);
        let bitmap = blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.clone() };
        Some((index, materials.textures.signed(cx.tags, Some(&bitmap), sampler_of(texture))))
    });
    let copy = inner.facts(source).copies_frame;
    let water = WaterMaterial::new(inner, &pass, definition.clone(), source)
        .map_err(|why| format!("{}: {why}", reference.path))?;
    request_ahead(materials.sink, &water);
    let material = sink.material(MaterialEntry {
        passes: Arc::new(water),
        origin: None,
        wants_scope_camera: false,
    });
    let mesh = sink.mesh(water_mesh(definition, vec![MeshPart::new(0, 0, material)]));
    let instance = sink.instance(Instance {
        mesh,
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: Default::default(),
        cluster: None,
        tags: DrawableTags::WATER,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Water,
    });
    Ok(WaterGrid { bsp, definition: definition.clone(), instance, copy, reflection, ripple })
}

fn sampler_of(texture: &blam_sim::render_methods::render_method_definitions_halo2::Dx9PassTexture) -> SamplerState {
    use blam_sim::render_methods::render_state_dx9::Dx9Address;
    use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
    let address = texture.address.unwrap_or([Dx9Address::Wrap; 3]).map(|address| match address {
        Dx9Address::Wrap => wgpu::AddressMode::Repeat,
        Dx9Address::Mirror => wgpu::AddressMode::MirrorRepeat,
        Dx9Address::Clamp => wgpu::AddressMode::ClampToEdge,
    });
    let filter = if texture.anisotropy > 1 { Filter::Anisotropic } else { Filter::Trilinear };
    SamplerState { address, filter, anisotropy: texture.anisotropy.max(1), ..SamplerState::wrap() }
}

/// The water adds only the grid and bump registers to the shared DX9 pass.
/// Offsets are found once from the linked pass, before a view draws it.
struct WaterMaterial {
    revision: u64,
    inner: Arc<Dx9Material>,
    pass: PassRef,
    source: EntryName,
    definition: Halo2WaterDefinition,
    block_size: u32,
    vertex_offset: usize,
    pixel_offsets: [Option<usize>; 4],
}

impl WaterMaterial {
    fn new(inner: Arc<Dx9Material>, pass: &Pass, definition: Halo2WaterDefinition, source: EntryName) -> Result<Self, String> {
        let block = pass.interface.as_deref().and_then(|interface| interface.block(BlockLifetime::Draw))
            .ok_or_else(|| "the water pass has no draw block".to_owned())?;
        let find = |name: &str| block.members.iter().find(|member| member.name == name);
        let vertex_offset = find("vertex_c").filter(|member| member.count >= 208 && member.stride == 16)
            .map(|member| member.offset as usize).ok_or_else(|| "the water vertex stage has no grid register bank".to_owned())?;
        let pixel_offsets = if let Some(bank) = find("c") {
            std::array::from_fn(|index| (index < bank.count as usize).then(|| bank.offset as usize + index * bank.stride as usize))
        } else {
            ["c0", "c1", "c2", "c3"].map(|name| find(name).map(|member| member.offset as usize))
        };
        let block_size = block.size;
        let vertex = water_vertex(&pass.vertex);
        let fragment = pass.fragment.as_ref().map(water_fragment);
        let pass = Arc::new(Pass {
            vertex,
            fragment,
            layout: pass.layout,
            interface: pass.interface.clone(),
            state: pass.state.clone(),
            rows: pass.rows,
        });
        Ok(Self { revision: next_revision(), inner, pass, source, definition, block_size, vertex_offset, pixel_offsets })
    }
}

impl MaterialPasses for WaterMaterial {
    fn revision(&self) -> u64 { self.revision }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        (entry == WATER && vertex == VertexKind::World).then(|| Arc::clone(&self.pass))
    }

    fn facts(&self, _: EntryName) -> EntryFacts { self.inner.facts(self.source) }

    fn bind(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind(self.source, draw, out);
    }

    fn bind_draw(&self, _: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        use crate::rasterizer::rasterizer_dynamic_buffer::Bindings;
        out.block(BlockLifetime::Draw, self.block_size, &mut |bytes| {
            self.inner.bind_draw(self.source, draw, &mut BindingWriter::new(&mut Bindings::default(), Some(&mut *bytes)));
            let view = draw.view;
            let transform = water_transform(&self.definition, &WaterCamera::of(view));
            let texture_rows = self.inner.texture_rows_for(self.source, draw).unwrap_or_default();
            let mut bank = decorator_bank(view, &transform, true, &texture_rows, None, fade_row(None));
            for row in &mut bank[1] {
                *row = -*row;
            }
            bank[WATER_FIRST_ROW..WATER_FIRST_ROW + 5].copy_from_slice(&water_vertex_rows(&self.definition, view_planes(view)[1]));
            bank[203..208].fill([0.0; 4]);
            bank[26][0] = ripple_bias(view.size[1]);
            write_rows(bytes, self.vertex_offset, &bank);
            for (offset, row) in self.pixel_offsets.into_iter().zip(water_pixel_constants(&self.definition, view.forward)) {
                if let Some(offset) = offset {
                    write_rows(bytes, offset, &[row]);
                }
            }
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.inner.images(visit); }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) { visit(WATER, VertexKind::World, &self.pass); }
}

fn write_rows(bytes: &mut [u8], offset: usize, rows: &[[f32; 4]]) {
    if let Some(bytes) = bytes.get_mut(offset..offset + std::mem::size_of_val(rows)) {
        for (bytes, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(rows.as_flattened()) {
            *bytes = value.to_le_bytes();
        }
    }
}

fn water_vertex(stage: &Arc<ShaderStage>) -> Arc<ShaderStage> {
    let StageSource::Glsl { source, fragment: false } = stage.source() else { return Arc::clone(stage) };
    // Water computes its own screen UVs from the projection bank. Apply
    // the vertical turn there, before the kit's vertex code computes them.
    // The grid writes the whole bank, including lanes whose value is zero.
    let source = source.replace("    gl_Position.y = -gl_Position.y;\n", "")
        .replace("baboon_register(material_vertex_c[", "water_register(material_vertex_c[");
    let Some((version, body)) = source.split_once('\n') else { return Arc::clone(stage) };
    let source = format!("{version}\nvec4 water_register(vec4 base, vec4 drawn) {{ return drawn; }}\n{body}");
    ShaderStage::new(stage.label(), StageSource::Glsl { source: source.into(), fragment: false }, stage.entry())
}

fn water_fragment(stage: &Arc<ShaderStage>) -> Arc<ShaderStage> {
    let StageSource::Glsl { source, fragment: true } = stage.source() else { return Arc::clone(stage) };
    let mut source = source.to_string();
    // `render_water` supplies all four lanes of c0–c3 (0x811800), including
    // zeroes that must not pick up a material row through baboon_register.
    for register in 0..4 {
        let drawn = format!("draw_c{register}");
        source = source.replace(&format!("baboon_register(material_c{register}, {drawn})"), &drawn);
        let drawn = format!("draw_c[{register}]");
        source = source.replace(&format!("baboon_register(material_c[{register}], {drawn})"), &drawn);
    }
    source = source.replace(
        "baboon_register(material_c[at], draw_c[at])",
        "(at >= 0 && at < 4 ? draw_c[at] : baboon_register(material_c[at], draw_c[at]))",
    );
    let source = bias_wave_sample(&source).unwrap_or(source);
    ShaderStage::new(stage.label(), StageSource::Glsl { source: source.into(), fragment: true }, stage.entry())
}

fn ripple_bias(height: u32) -> f32 {
    (height.max(1) as f32 / 480.0).log2()
}

fn bias_wave_sample(source: &str) -> Option<String> {
    const SAMPLE: &str = "texture(s0,";
    let draw_block = source.find(" uniform baboon_Draw {")?;
    let end_block = source[draw_block..].find("};\n")?;
    let insert = draw_block + end_block + "};\n".len();
    if !source[draw_block..insert].contains("draw_vertex_c[") || !source[insert..].contains(SAMPLE) {
        return None;
    }
    // The first sampler alone takes the game's bias (0x811F7A). Keep the
    // separate texture/sampler constructor at the texture call site.
    let mut rewritten = String::from(&source[..insert]);
    let mut remaining = &source[insert..];
    while let Some(start) = remaining.find(SAMPLE) {
        let mut depth = 1;
        let mut explicit_bias = false;
        let end = remaining[start + SAMPLE.len()..].bytes().position(|byte| {
            match byte {
                b'(' => depth += 1,
                b')' => depth -= 1,
                b',' if depth == 1 => explicit_bias = true,
                _ => {}
            }
            depth == 0
        });
        let end = start + SAMPLE.len() + end?;
        rewritten.push_str(&remaining[..end]);
        if !explicit_bias {
            rewritten.push_str(", draw_vertex_c[26].x");
        }
        remaining = &remaining[end..];
    }
    rewritten.push_str(remaining);
    Some(rewritten)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit_like() -> Halo2WaterDefinition {
        Halo2WaterDefinition { fov: 1.1, aspect: 1.3333, farz: 256.0, height: 2.0, ..Halo2WaterDefinition::default() }
    }

    /// c21 is `xmmword_CC5BF0`; c22 negates the centre's y and inverts the
    /// extents (one under the limit kept); c23 measures the pitch from the
    /// zenith (the control: pitch 0 puts the sun overhead, ½ + ½); c24 is
    /// the linear ramp in view depth, zero when a term is missing.
    #[test]
    fn the_vertex_rows_follow_render_water_set_constants() {
        let water = Halo2WaterDefinition { center: [2.0, 3.0], extents: [4.0, 0.0], fog_near: 10.0, fog_far: 50.0, farz: 100.0, sun_spot_color: [0.1, 0.2, 0.3], ..kit_like() };
        let rows = water_vertex_rows(&water, 1000.0);
        assert_eq!(rows[0], [1.0, -1.0, -1.0, 0.5]);
        assert_eq!(rows[1], [2.0, -3.0, 0.25, 0.0]);
        assert_eq!(&rows[2][..3], &[0.5, 0.5, 1.0][..], "pitch 0: overhead");
        assert!((rows[2][3] - 0.497).abs() < 1e-3);
        let tilted = water_vertex_rows(&Halo2WaterDefinition { sun_dir_pitch: std::f32::consts::FRAC_PI_2, ..water.clone() }, 1000.0);
        assert!((tilted[2][0] - 1.0).abs() < 1e-5 && (tilted[2][2] - 0.5).abs() < 1e-5, "pitch ½π, heading 0: along +x");
        // n = 100, f = 500: w = n → 0, w = f → 1.
        let [a, b, _, _] = rows[3];
        assert!((a * 100.0 + b).abs() < 1e-5 && (a * 500.0 + b - 1.0).abs() < 1e-5);
        assert_eq!(water_vertex_rows(&Halo2WaterDefinition { fog_near: 0.0, ..water }, 1000.0)[3], [0.0; 4]);
        assert_eq!(rows[4], [0.1, 0.2, 0.3, 1.0]);
    }

    /// The pixel bump matrices turn by `atan2(forward.x, forward.y)` plus
    /// the offset: looking along +y is no turn (the control: along +x a
    /// quarter turn); the refraction's is negated.
    #[test]
    fn the_pixel_constants_follow_render_water() {
        let water = Halo2WaterDefinition { reflection_bump_scale: 2.0, refraction_bump_scale: 1.0, fresnel_scale: 3.0, horizon_color: [0.5, 0.25, 0.0], ..kit_like() };
        let along_y = water_pixel_constants(&water, [0.0, 1.0, 0.0]);
        assert!((along_y[0][0] - 2.0).abs() < 1e-6 && along_y[0][1].abs() < 1e-6);
        assert!((along_y[1][0] + 1.0).abs() < 1e-6 && (along_y[2][3] - 3.0).abs() < 1e-6);
        let along_x = water_pixel_constants(&water, [1.0, 0.0, 0.0]);
        assert!((along_x[0][1] - 2.0).abs() < 1e-5 && (along_x[0][2] + 2.0).abs() < 1e-5, "{:?}", along_x[0]);
        assert_eq!(along_y[3], [0.5, 0.25, 0.0, 1.0]);
    }

    /// `mirrored_view` is `sub_8E2C70`'s edit of the game's `world_to_view`
    /// 4×3: built as `sub_8DA640` builds it (view_to_world axes right
    /// `f × u`, up `right × f`, back `−f`, eye; inverted as `sub_6C7900`
    /// does, transposing the axes), floats 7..9 negated and float 12 set to
    /// `2h − float 12`, then read back as our view matrix, at a level and a
    /// pitched, yawed camera. The control: the old reading (the camera's up
    /// row negated, eye mirrored) agrees with the game only at pitch 0. The
    /// target follows the frame's own eight.
    #[test]
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    fn the_reflection_view_is_render_waters_edit_of_world_to_view() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_tags::math::RealPoint3d;
        use blam_tags::math::real_math::cross;
        use blam_tags::math::real_math::dot;
        use blam_tags::math::real_math::unit_unchecked as normalize;
        let old = |view: &View, height: f32| {
            let mut out = *view;
            let dz = 2.0 * (view.position[2] - height);
            for r in 0..4 {
                out.view[3][r] += view.view[2][r] * dz;
            }
            for column in out.view.iter_mut() {
                column[1] = -column[1];
            }
            out
        };
        let h = -4.25;
        for (pitch, old_agrees) in [(0.0f32, true), (-0.3, false), (0.25, false)] {
            let view = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 5.0 + h }, yaw: 0.7, pitch, ..FlyingCamera::default() }.view(&blam_sim::camera::camera_rules::CameraRules::HALO2, [64, 64]);
            let (e, f) = (view.position, view.forward);
            // `sub_8DA640`: the camera's forward and up (world up for a
            // camera without roll, its own up the cross of right and f).
            let right = normalize(cross(f, [0.0, 0.0, 1.0]));
            let up = normalize(cross(right, f));
            let back = f.map(|c| -c);
            let mut w = [0.0f32; 13];
            w[0] = 1.0;
            for k in 0..3 {
                // world_to_view = the transpose: float 1 + 3k + r is axis
                // r's component k.
                for (r, axis) in [right, up, back].iter().enumerate() {
                    w[1 + 3 * k + r] = axis[k];
                }
            }
            for (r, axis) in [right, up, back].iter().enumerate() {
                w[10 + r] = -dot(*axis, e);
            }
            // `sub_8E2C70`.
            for k in 7..10 {
                w[k] = -w[k];
            }
            w[12] = 2.0 * h - w[12];
            let ours = mirrored_view(&view, h);
            assert_eq!(ours.projection, view.projection, "reflection keeps both clip planes");
            for c in 0..4 {
                for r in 0..3 {
                    assert!((ours.view[c][r] - w[1 + 3 * c + r]).abs() < 1e-5, "pitch {pitch} [{c}][{r}]: {} game {}", ours.view[c][r], w[1 + 3 * c + r]);
                }
            }
            let turned = old(&view, h);
            let agrees = (0..3).all(|c| (0..3).all(|r| (turned.view[c][r] - ours.view[c][r]).abs() < 1e-5));
            assert_eq!(agrees, old_agrees, "pitch {pitch}");
        }

    }


    #[test]
    fn mip_bias_normalizes_to_480_lines() {
        assert_eq!(ripple_bias(480), 0.0);
        assert_eq!(ripple_bias(960), 1.0);
        assert_eq!(ripple_bias(240), -1.0);
    }

    #[test]
    fn only_the_wave_sampler_takes_the_bias() {
        let source = "#version 450 core\nlayout(std140, set = 3, binding = 3) uniform baboon_Draw {\n    vec4 draw_vertex_c[208];\n};\n\
            vec4 pixel(vec2 uv) { return texture(s0, vec2(uv.x, uv.y)) + texture(s1, uv); }\n";
        let text = bias_wave_sample(source).expect("water stage");
        assert!(text.contains("texture(s0, vec2(uv.x, uv.y), draw_vertex_c[26].x)"));
        assert!(text.contains("texture(s1, uv)"));
    }

    #[test]
    fn the_grid_gets_the_one_refraction_copy_if_it_uses_it() {
        let stage = |id, copies| StageDesc::draw(id, DrawStage { copy_before: copies, ..DrawStage::default() });
        let copy = |when| CopyBefore { from: TargetRef::Ldr, to: copy_target(when), when };
        let refraction = copy(CopyWhen::Once);
        let distortion = copy(CopyWhen::EachDraw);
        let mut stages = [
            stage(StageId::Water, vec![refraction]),
            stage(StageId::Transparents, vec![distortion, refraction]),
        ];
        refraction_copies(&mut stages, true);
        let copies_of = |stage: &StageDesc| match &stage.kind {
            crate::render::render_stages::StageKind::Draw(draw) => draw.copy_before.clone(),
            _ => unreachable!("draw stage"),
        };
        assert_eq!(copies_of(&stages[0]), [refraction]);
        assert_eq!(copies_of(&stages[1]), [distortion]);

        let mut stages = [stage(StageId::Transparents, vec![distortion, refraction])];
        refraction_copies(&mut stages, true);
        assert_eq!(copies_of(&stages[0]), [distortion, refraction]);
        refraction_copies(&mut stages, false);
        assert_eq!(copies_of(&stages[0]), [distortion]);
    }

    #[test]
    fn bump_registers_carry_only_to_draws_after_the_grid() {
        assert!(carries_water_bumps(StageId::Transparents));
        assert!(carries_water_bumps(StageId::Hologram));
        assert!(!carries_water_bumps(StageId::Lightmap));
        assert!(!carries_water_bumps(StageId::WaterEdgeBlend));
    }
}
