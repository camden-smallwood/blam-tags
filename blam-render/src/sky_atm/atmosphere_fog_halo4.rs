//! Halo 4 and Halo 2 Anniversary screen fog: generate the lookup and draw
//! the fog strip over the accumulated picture (Halo 4 `0x140890280`).

use std::sync::Arc;

use blam_shade::shader_library::PassRequest;
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO4_SCREEN_ATMOSPHERIC_FOG};
use blam_sim::render::render_view::{View, invert, mat_vec};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::{fog_view, setting_weights};
use blam_sim::sky_atm::atmosphere_fog_halo4::{FogTables, Halo4ScreenFogConstants};
use blam_sim::sky_atm::patchy_fog_halo4::Halo4FogExtrasBlend;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat, VertexLayout, location, screen_quad_layout};
use crate::rasterizer::{PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render::render_view_features::H4FogView;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::Halo4Game;
use crate::render_methods::material_build::{MaterialBuild, fault_text};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::{ShaderPass, named_texture};

const TABLE: TargetRef = TargetRef::Frame(TargetId::FogTable);
const TABLE_ENTRIES: [EntryName; 4] = [
    EntryName("halo4_fog_table_mixed"),
    EntryName("halo4_fog_table_separate"),
    EntryName("halo4_fog_table_mixed_functions"),
    EntryName("halo4_fog_table_separate_functions"),
];
const APPLY_ENTRIES: [EntryName; 2] = [EntryName("halo4_fog_apply"), EntryName("halo4_fog_apply_lit")];
const ROWS: [&str; 10] = [
    "s_atmosphere_constant_0", "s_atmosphere_constant_1", "s_atmosphere_constant_2", "s_atmosphere_constant_3",
    "s_atmosphere_constant_4", "s_atmosphere_constant_5", "s_atmosphere_constant_6", "s_atmosphere_constant_7",
    "s_atmosphere_constant_8", "s_atmosphere_constant_9",
];

/// Sample all the atmosphere consumers from one palette walk. The BSP sun is
/// stored toward the light; Halo 4's fog blend takes the direction of travel.
pub fn sample_h4_fog(level: &LoadedLevel, cx: &ViewContext<'_>) -> (H4FogView, Halo4FogExtrasBlend) {
    let cluster = cx.visible.and_then(|visible| visible.start);
    let eye = cx.input.view.position;
    let weights = setting_weights(level, eye, cluster);
    let fog = fog_view(level, &weights, eye, cluster.map(|cluster| cluster.bsp));
    let Some(own) = level.assembly.halo4() else {
        return (H4FogView { fog, ..Default::default() }, Halo4FogExtrasBlend::default());
    };
    let functions = own.atmosphere.function_tables(&weights.atmosphere);
    let travel = fog.sun.map(|(toward, color)| (toward.map(|axis| -axis), color));
    let extras = own.patchy.sample(&own.atmosphere, &weights.atmosphere, travel);
    (H4FogView { fog, functions, ..Default::default() }, extras)
}

/// The Halo 4 shaders of the shared screen fog feature.
pub struct H4ScreenFog {
    row: u32,
}

impl H4ScreenFog {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(own) = cx.level.and_then(|level| level.assembly.halo4()) else { return Ok(None) };
        if own.atmosphere.settings.is_empty() {
            return Ok(None);
        }
        let build = cx.materials()?;
        let mut materials = Vec::new();
        for (case, entry) in TABLE_ENTRIES.into_iter().chain(APPLY_ENTRIES).enumerate() {
            let mut pass = ShaderPass::engine(build, HALO4_SCREEN_ATMOSPHERIC_FOG, case as u16).map_err(LoadError::Failed)?
                .entry(entry).layout(fog_layout().id()).state(fog_state(case < 4));
            if case >= 4 {
                let binding = |names| engine_texture(build, HALO4_SCREEN_ATMOSPHERIC_FOG, case as u16, names);
                let depth = binding(&["ps_depth_samplerTexture", "ps_depth_sampler_texture", "ps_depth_sampler"][..])?;
                let table = binding(&["ps_atmosphere_fog_tableTexture", "ps_atmosphere_fog_table_texture", "ps_atmosphere_fog_table"][..])?;
                pass = pass.texture(depth, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
                    .texture(table, MaterialTexture::frame(TABLE, SamplerState::bilinear_clamp()));
            }
            materials.push(screen_material(sink, pass)?);
        }
        Ok(Some(Self { row: screen_row(sink, &materials, true, Layer::Fog) }))
    }

    fn table_stage(&self, view: &View, entry: EntryName, constants: &Halo4ScreenFogConstants, tables: Option<&FogTables>) -> StageDesc {
        let mut values = table_values(constants, tables);
        values.push(camera_position(view));
        StageDesc {
            targets: TargetSet { color: vec![TABLE], ..Default::default() },
            content: Content::Overwrite,
            ..screen_stage(StageId::FogTable, view, self.row, entry, values)
        }
    }

    fn apply_stage(&self, view: &View, entry: EntryName, bias: f32) -> StageDesc {
        let tested = bias < 0.0;
        let mut values = vec![
            (None, "vs_near_fog_projected_depth", OverrideValue::Vec4([near_fog_projected_depth(view, bias); 4])),
            camera_position(view),
        ];
        if let Some(matrix) = invert(&view.view_projection()) {
            // The HLSL matrix's rows are GLSL columns. The shader transposes
            // the uniform before multiplying the stored clip position.
            let rows = std::array::from_fn(|i| matrix[i % 4][i / 4]);
            values.push((None, "ps_view_transform_inverse", OverrideValue::Matrix(rows)));
        }
        StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: tested.then_some(TargetRef::Depth), inputs: Vec::new() },
            depth_read_only: tested,
            reads: vec![(TargetRef::Depth, Read::Material), (TABLE, Read::Material)],
            ..screen_stage(StageId::ScreenFog, view, self.row, entry, values)
        }
    }
}

impl LayerOutput for H4ScreenFog {
    fn rebase(&mut self, at: SceneBase) {
        self.row += at.instance;
    }
}

impl FrameFeature<Halo4Game> for H4ScreenFog {
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::FogTable, wgpu::TextureFormat::Rgba16Float, [256; 2]));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(fog) = cx.game.halo4().map(|view| &view.fog) else { return };
        let Some(constants) = fog.fog.halo4.as_ref() else { return };
        let Some((table, apply)) = fog_entries(constants, fog.functions.is_some()) else { return };
        let view = &cx.input.view;
        out.push(Halo4Slot::FogTable, self.table_stage(view, table, constants, fog.functions.as_deref()));
        out.push(Halo4Slot::ScreenFog, self.apply_stage(view, apply, fog.fog.distance_bias));
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let view = &cx.input.view;
        for entry in TABLE_ENTRIES {
            out.push(Halo4Slot::FogTable, self.table_stage(view, entry, &Halo4ScreenFogConstants::default(), None));
        }
        for entry in APPLY_ENTRIES {
            for bias in [0.0, -1.0] {
                out.push(Halo4Slot::ScreenFog, self.apply_stage(view, entry, bias));
            }
        }
    }
}

fn fog_entries(constants: &Halo4ScreenFogConstants, functions: bool) -> Option<(EntryName, EntryName)> {
    let kind = constants.fog_type;
    if kind < 0 {
        return None;
    }
    let table = (kind & 1) as usize + 2 * usize::from(functions);
    let apply = usize::from(kind & 4 != 0);
    Some((TABLE_ENTRIES[table], APPLY_ENTRIES[apply]))
}

fn table_values(constants: &Halo4ScreenFogConstants, tables: Option<&FogTables>) -> FogValues {
    let rows = constants.lut.into_iter().chain(constants.layers.into_iter().flatten());
    let mut values: FogValues = ROWS.into_iter().zip(rows).map(|(name, row)| (None, name, OverrideValue::Vec4(row))).collect();
    if let Some(tables) = tables {
        for (name, table) in [("atmosphereGroundFunction", &tables.ground), ("atmosphereSkyFunction", &tables.sky)] {
            values.push((None, name, OverrideValue::Rows(Arc::from(table.as_chunks::<4>().0))));
        }
    }
    values
}

fn camera_position(view: &View) -> (Option<u32>, &'static str, OverrideValue) {
    let [x, y, z] = view.position;
    (None, "ps_camera_position", OverrideValue::Vec4([x, y, z, 1.0]))
}

/// Project the point |bias| along the upper corner ray, even when that point
/// is clipped. Halo 4 `0x140890280`, H2A `0x140C2F2D0`.
fn near_fog_projected_depth(view: &View, bias: f32) -> f32 {
    if bias.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
        return 0.0;
    }
    let p = &view.projection;
    let x = (1.0 + p[2][0]) / p[0][0];
    let y = (1.0 + p[2][1]) / p[1][1];
    let d = -bias / (y * y + x * x + 1.0).sqrt();
    let clip = mat_vec(p, [d * x, d * y, -d, 1.0]);
    clip[2] / clip[3]
}

fn fog_state(table: bool) -> PassState {
    let mut state = PassState {
        depth_write: false, cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    };
    if !table {
        let color = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
        state.blend = [BlendKey::new(Some(wgpu::BlendState { color, alpha: wgpu::BlendComponent::REPLACE })); 4];
        state.depth_compare = CompareKey::new(wgpu::CompareFunction::GreaterEqual);
        state.write_mask = [wgpu::ColorWrites::COLOR.bits() as u8; 4];
    }
    state
}

pub(super) type FogValues = Vec<(Option<u32>, &'static str, OverrideValue)>;

pub(crate) fn fog_layout() -> VertexLayout {
    VertexLayout {
        stride: 32,
        attributes: vec![
            VertexAttribute { location: location("POSITION0"), format: VertexFormat::Float32x2, offset: 0 },
            VertexAttribute { location: location("TEXCOORD0"), format: VertexFormat::Float32x2, offset: 8 },
            VertexAttribute { location: location("COLOR0"), format: VertexFormat::Float32x4, offset: 16 },
        ],
    }
}

/// Kit versions may declare a sampler with the texture suffix or as a bare
/// texture. Resolve the binding at load, when the pass reflection is available.
pub(crate) fn engine_texture(
    build: &MaterialBuild<'_>, shader: EngineShaderId, case: u16, names: &[&'static str],
) -> Result<&'static str, LoadError> {
    let interface = build.shaders.reflect(&PassRequest::Engine { shader, case }).map_err(|error| LoadError::Failed(fault_text(&error)))?;
    names.iter().copied().find(|name| named_texture(&interface, name).is_some())
        .ok_or_else(|| {
            let reflected: Vec<_> = interface.textures.iter().map(|binding| binding.name.as_str()).collect();
            LoadError::Failed(format!("{} case {case}: expected one of {names:?}, found textures {reflected:?}", shader.row().file))
        })
}

pub(crate) fn screen_material(sink: &mut SceneSink, pass: ShaderPass) -> Result<MaterialId, LoadError> {
    let passes = pass.build().map_err(LoadError::Failed)?;
    Ok(sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false }))
}

/// Kit screen vertices include UV and color. Engine shaders with a supplied
/// vertex stage need only the quad's position.
pub(crate) fn screen_row(sink: &mut SceneSink, materials: &[MaterialId], kit_layout: bool, layer: Layer) -> u32 {
    let layout = if kit_layout { fog_layout() } else { screen_quad_layout() };
    let mut vertices = Vec::new();
    for [x, y] in [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
        vertices.extend([x, y].into_iter().flat_map(f32::to_le_bytes));
        if kit_layout {
            vertices.extend([(1.0 + x) / 2.0, (1.0 + y) / 2.0, 1.0, 1.0, 1.0, 1.0].into_iter().flat_map(f32::to_le_bytes));
        }
    }
    let parts = materials.iter().map(|&material| MeshPart::new(0, 6, material)).collect();
    let mesh = sink.mesh(MeshDesc::new(layout, vertices, vec![0u32, 1, 2, 2, 1, 3], parts, Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] }));
    sink.instance(Instance {
        mesh, transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(), cluster: None,
        tags: DrawableTags::SCREEN, pick: PickId::NONE, object: None, parts: PartChoice::All, layer,
    })
}

pub(crate) fn screen_stage(id: StageId, view: &View, row: u32, entry: EntryName, values: Vec<(Option<u32>, &'static str, OverrideValue)>) -> StageDesc {
    StageDesc {
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet::new(vec![(row, 1.0)], Vec::new())), viewport: None })),
        ..StageDesc::draw(id, DrawStage {
            select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
            entry, order: DrawOrder::AsListed, overrides: Some(Arc::new(DrawOverrides { values, ..Default::default() })),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod gpu_tests;
