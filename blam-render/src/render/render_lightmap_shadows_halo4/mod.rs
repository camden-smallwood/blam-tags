//! Halo 4 and Halo 2 Anniversary object shadows in the green and blue mask channels.
//!
//! A map of the casters (Sapien `0x140C3BA00`), its two moments for the soft
//! modes (`shadow_generate_variance.fx`), then the shadow's box: its faces mark
//! what stands in it in the stencil (`0x140C38210`, `shadow_geometry.fx`) and one
//! of the `shadow_apply` shaders darkens the mask there (`0x140C3AD90`).

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO4_RENDER_IMPOSTER_SHADOW_GENERATE, HALO4_SHADOW_APPLY_76, HALO4_SHADOW_APPLY_78, HALO4_SHADOW_APPLY_79, HALO4_SHADOW_APPLY_84,
    HALO4_SHADOW_APPLY_86, HALO4_SHADOW_APPLY_87, HALO4_SHADOW_GENERATE_VARIANCE, HALO4_SHADOW_GEOMETRY,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::objects::object_definitions::{ObjectDefinition, ShadowKind};
use blam_sim::objects::object_distances::ObjectDistances;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::rasterizer_performance_throttles::{DistanceRange, LevelThrottles};
use blam_sim::render::render_lightmap_shadows::{CasterCamo, ShadowBox, ShadowCandidate, choose_shadows, shadow_direction, shadow_radii};
use blam_sim::render::render_lightmap_shadows_halo4::{
    BLOB_FADE, FADE, MOST_PIXELS, VSM, knockout, object_shadow_resolution, object_shadow_share, shadow_box, variance_blur,
};
use blam_sim::render::render_view::{View, mat_mul};
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{SphereTest, dot, sphere_test};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, PickId};
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{
    CasterRules, CasterSet, CasterShape, SHADOW_APPLY, SHADOW_GENERATE, ShadowBoxes, ShadowDraw, ShadowFilter, ShadowGenerate, ShadowKeys, ShadowMode,
    ShadowPass, VarianceBlur, casts_itself, shadow_stages, turn_depth,
};
use crate::render::render_stages::{
    ClearValues, Content, DrawOrder, DrawOverrides, OverrideValue, Read, StageDesc, StageKind, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_volume_meshes::cube_mesh;
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenQuad, corner_layout, screen_state, stored_corner_mesh};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::engine_texture;

pub mod self_shadow;
pub mod sun;
pub use self_shadow::H4SelfShadow;
pub use sun::H4SunShadows;

const MASK: TargetRef = TargetRef::Frame(TargetId::ShadowMask);
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub fn object_shadow_mode(diameter: f32, quality: f32, blob: bool, bounds_test: bool, cinematic: bool) -> (ShadowMode, u8, u32) {
    let (number, side) = object_shadow_resolution(diameter, quality, blob, bounds_test, cinematic);
    let mode = match number {
        0 => ShadowMode::Compare(ShadowFilter::Point),
        1 => ShadowMode::Compare(ShadowFilter::Faster),
        3 => ShadowMode::Compare(ShadowFilter::Fancy),
        7 => ShadowMode::Variance { blur: VarianceBlur::None, bounds_test },
        10 => ShadowMode::Variance { blur: VarianceBlur::Blob, bounds_test },
        _ => ShadowMode::Variance { blur: VarianceBlur::Twice { share: object_shadow_share(diameter, quality).to_bits() }, bounds_test },
    };
    (mode, number, side)
}

fn variance_format(unorm16: bool) -> wgpu::TextureFormat {
    if unorm16 { wgpu::TextureFormat::Rg16Unorm } else { wgpu::TextureFormat::Rg32Float }
}

pub(super) struct H4Casters;

impl CasterRules for H4Casters {
    fn shape(&self, material: &MaterialEntry, _part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        casts_itself(material).then_some(CasterShape::Cutout)
    }
}

/// The root sphere gives the center. Children extend the map's transverse and
/// longitudinal bounds independently (Sapien 0x140C398A0).
fn family_box(states: &ObjectStates, object: ObjectIndex, direction: [f32; 3], blob_bsp: bool) -> ShadowBox {
    let objects = states.objects();
    let row = states.row(object);
    let own = objects.definition_of(object).map_or(row.sphere.radius, |definition| definition.cull_bounds.world(&row.transform).radius);
    let family: Vec<_> = objects.family(object).into_iter()
        .filter(|member| *member != object && states.row(*member).shown)
        .map(|member| states.row(member).sphere)
        .collect();
    let (across, along) = shadow_radii(row.sphere.center, direction, own, &family);
    shadow_box(direction, row.sphere.center, across, along, blob_bsp).1
}

/// Metadata of the object's definition, read after the tag steps.
#[derive(Clone, Copy, Default)]
struct ObjectFlags {
    real_blob: bool,
    bounds_test: bool,
    floating: bool,
}

fn read_flags(tags: &Tags, definition: &ObjectDefinition) -> ObjectFlags {
    let Some(tag) = tags.noted(tags.tag(&definition.tag)) else { return ObjectFlags::default() };
    let root = tag.root();
    let mut holder = root;
    while holder.field("lightmap shadow mode").is_none() {
        let Some(parent) = holder.fields_all().find_map(|field| field.as_struct()) else { return ObjectFlags::default() };
        holder = parent;
    }
    let model = holder.reference("model").or_else(|| root.reference("model"));
    let floating = model.and_then(|model| tags.noted(tags.tag(model)))
        .is_some_and(|model| model.root().has_flag("flags", "should include model in floating shadow"));
    ObjectFlags {
        real_blob: holder.has_flag("flags", "never use imposter for shadow generation"),
        bounds_test: holder.has_flag("flags", "requires shadow bounds visibility test"),
        floating,
    }
}

/// The caster of a blob, an object's imposter (Sapien `0x140C3BA00`).
fn imposter_pass(cx: &MaterialBuild<'_>, desc: &MeshDesc) -> Result<Arc<ShaderPass>, String> {
    ShaderPass::engine(cx, HALO4_RENDER_IMPOSTER_SHADOW_GENERATE, 0)?
        .entry(SHADOW_GENERATE)
        .layout(desc.layout_id())
        .value("vs_render_rigid_imposter", UniformValue::Bool(desc.nodes.len() <= 1))
        .state(PassState::depth_only())
        .build()
}

fn blob_meshes(cx: &MaterialBuild<'_>, sink: &mut SceneSink, count: usize) -> Result<Vec<Vec<u32>>, String> {
    let rows: Vec<_> = sink.scene.instances.iter().filter(|row| row.tags.intersects(DrawableTags::IMPOSTER) && row.object.is_some()).cloned().collect();
    let mut meshes = HashMap::<MeshId, MeshId>::new();
    let mut by_object = vec![Vec::new(); count];
    for row in rows {
        let Some(slots) = row.object.and_then(|object| by_object.get_mut(object.at())) else { continue };
        let mesh = if let Some(&mesh) = meshes.get(&row.mesh) {
            mesh
        } else {
            let mut desc = sink.scene.meshes[row.mesh.0 as usize].desc.clone();
            let passes = imposter_pass(cx, &desc)?;
            let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
            for part in &mut desc.parts {
                part.material = material;
            }
            let mesh = sink.mesh(desc);
            meshes.insert(row.mesh, mesh);
            mesh
        };
        slots.push(sink.instance(crate::render::render_instance::Instance {
            mesh,
            pick: PickId::NONE,
            tags: DrawableTags::SHADOW_CASTER,
            ..row
        }));
    }
    Ok(by_object)
}

#[derive(Clone, Copy)]
struct MapTargets { depth: TargetId, across: TargetId, variance: TargetId }

const OBJECT_MAP: MapTargets = MapTargets { depth: TargetId::ShadowMap, across: TargetId::ShadowVariance0, variance: TargetId::ShadowVariance1 };
const SELF_MAP: MapTargets = MapTargets { depth: TargetId::SelfShadowMap, across: TargetId::SelfShadowVariance0, variance: TargetId::SelfShadowVariance1 };

/// What a box's draws do to the stencil (`set_stencil_mode`, Sapien
/// `0x140BFEF50`), all with the reference [`BOX_MARK`]. Between them the mark
/// stands where a surface is inside the box, and there alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoxFaces {
    /// 2, the far faces: marks the surfaces in front of them.
    Far,
    /// 3, the near faces: takes the mark off the surfaces in front of them.
    Near,
    /// 4: draws where the mark is.
    Marked,
}

/// The bit of the mark. The fade's pattern has the low four and the picture's
/// flags are 0xA0.
const BOX_MARK: u32 = 0x40;

impl BoxFaces {
    fn key(self) -> StencilKey {
        use wgpu::{CompareFunction as C, StencilOperation as O};
        let (compare, pass_op, fail_op, depth_fail_op) = match self {
            Self::Far => (C::Always, O::Zero, O::Zero, O::Replace),
            Self::Near => (C::Equal, O::Keep, O::Keep, O::Zero),
            Self::Marked => (C::Equal, O::Keep, O::Keep, O::Keep),
        };
        let face = wgpu::StencilFaceState { compare, fail_op, depth_fail_op, pass_op };
        StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: BOX_MARK, write_mask: BOX_MARK })
    }

    /// The state of a draw that only marks.
    fn mark_state(self, cull: CullKey) -> PassState {
        PassState { cull, stencil: self.key(), ..PassState::default() }
    }
}

/// The box's place: the vertex shader's `vs_model_world_matrix` is these rows.
const BOX_PLACE: &str = "vs_model_skinning_matrices";
const PARAMETERS: &str = "ps_shadow_parameters";
const PIXEL_SIZE: &str = "ps_pixel_size";
/// How many rows [`PARAMETERS`] has.
const PARAMETER_ROWS: usize = 10;

const ZBUFFER_NAMES: [&str; 3] = ["zbuffer", "zbufferTexture", "zbuffer_texture"];
const NORMAL_NAMES: [&str; 3] = ["normal_buffer", "normal_bufferTexture", "normal_buffer_texture"];
const SHADOW_NAMES: [&str; 3] = ["shadow", "shadowTexture", "shadow_texture"];
const BLUR_NAMES: [&str; 3] = ["ps_texture_sampler", "ps_texture_samplerTexture", "ps_texture_sampler_texture"];

/// `shader` on a mesh of bare positions, which `place` puts in the world.
fn position_pass(cx: &MaterialBuild<'_>, shader: EngineShaderId, place: [[f32; 4]; 3]) -> Result<ShaderPass, String> {
    Ok(ShaderPass::engine(cx, shader, 0)?
        .layout(position_layout().id())
        .value("vs_mesh_position_compression_scale", UniformValue::Vec4([1.0; 4]))
        .value("vs_mesh_position_compression_offset", UniformValue::Vec4([0.0; 4]))
        .value(BOX_PLACE, UniformValue::Rows(&place)))
}

/// The `shadow_apply` of `shader`, which reads `map`. `mask`: the state's blend
/// and channels.
fn apply_pass(cx: &MaterialBuild<'_>, shader: EngineShaderId, map: TargetRef, sampler: SamplerState, mask: &PassState) -> Result<Arc<ShaderPass>, String> {
    let point = SamplerState::point_clamp();
    let name = |names: &[&'static str]| engine_texture(cx, shader, 0, names).map_err(|why| why.to_string());
    let state = PassState { depth_compare: CompareKey::new(wgpu::CompareFunction::Always), stencil: BoxFaces::Marked.key(), ..mask.clone() };
    let pass = position_pass(cx, shader, [[0.0; 4]; 3])?
        .entry(SHADOW_APPLY)
        .state(state)
        .value(PARAMETERS, UniformValue::Rows(&[[0.0; 4]; PARAMETER_ROWS]))
        .texture(name(&ZBUFFER_NAMES)?, MaterialTexture::frame(TargetRef::Depth, point))
        .texture(name(&SHADOW_NAMES)?, MaterialTexture::frame(map, sampler));
    // The floating shadow does not look at the normals.
    match name(&NORMAL_NAMES) {
        Ok(normals) => pass.texture(normals, MaterialTexture::frame(NORMAL, point)),
        Err(_) => pass,
    }
    .build()
}

/// The box that every shadow is drawn with: its marks, then the applies.
#[derive(Clone, Copy)]
struct MaskBoxes(ShadowBoxes);

impl MaskBoxes {
    const FAR: u16 = 0;
    const NEAR: u16 = 1;

    fn passes(cx: &MaterialBuild<'_>, applies: Vec<Arc<ShaderPass>>) -> Result<Vec<Arc<ShaderPass>>, String> {
        let mark = |faces: BoxFaces, cull| {
            position_pass(cx, HALO4_SHADOW_GEOMETRY, [[0.0; 4]; 3])?.entry(SHADOW_APPLY).state(faces.mark_state(cull)).build()
        };
        let mut ways = vec![mark(BoxFaces::Far, CullKey::FRONT)?, mark(BoxFaces::Near, CullKey::BACK)?];
        ways.extend(applies);
        Ok(ways)
    }

    fn load(cx: &MaterialBuild<'_>, sink: &mut SceneSink, applies: Vec<Arc<ShaderPass>>) -> Result<Self, String> {
        Ok(Self(ShadowBoxes::on(sink, cube_mesh(MaterialId(0)), Self::passes(cx, applies)?)))
    }

    /// The far faces, then the near ones (`0x140C38210`).
    fn marks(self, view: &Arc<StageView>, values: &Arc<DrawOverrides>) -> StageDesc {
        let mut stage = self.0.stage(view, &[Self::FAR, Self::NEAR], values);
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.order = DrawOrder::AsListed;
        }
        StageDesc {
            id: StageId::ShadowStencil,
            targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
            stencil_reference: BOX_MARK,
            ..stage
        }
    }

    /// Apply number `apply` into the mask, where the marks are.
    fn apply(self, view: &Arc<StageView>, apply: u16, values: &Arc<DrawOverrides>, map: TargetRef) -> StageDesc {
        StageDesc {
            targets: TargetSet { color: vec![MASK], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            depth_read_only: true,
            stencil_reference: BOX_MARK,
            reads: [TargetRef::Depth, NORMAL, map].map(|target| (target, Read::Material)).to_vec(),
            ..self.0.stage(view, &[Self::NEAR + 1 + apply], values)
        }
    }
}

type Values = Vec<(Option<u32>, &'static str, OverrideValue)>;

/// The unit cube at `bounds`.
fn box_place(bounds: &ShadowBox) -> [[f32; 4]; 3] {
    let ShadowBox { forward, left, up, center, extents: [x, y, z] } = *bounds;
    std::array::from_fn(|axis| [forward[axis] * x, left[axis] * y, up[axis] * z, center[axis]])
}

/// [`PARAMETERS`] with the way from a pixel of `eye` and its stored depth to the
/// map: rows 0, 1, 2 and 5 are what the pixel's column and row, its depth and 1
/// add to the map's texture coordinates, depth and w. `light` is the map's camera
/// with its depth the games' way round; it fills the first `light.size` of
/// `surface` texels.
fn shadow_parameters(eye: &View, light: &View, surface: u32) -> [[f32; 4]; PARAMETER_ROWS] {
    let [x, y, z] = eye.position;
    let from_eye = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, y, z, 1.0]];
    let clip = mat_mul(&mat_mul(&light.view_projection(), &from_eye), &eye.relative_world());
    let share = light.size.map(|side| 0.5 * side as f32 / surface.max(1) as f32);
    let mut rows = [[0.0; 4]; PARAMETER_ROWS];
    for (row, [x, y, z, w]) in [0, 1, 2, 5].into_iter().zip(clip) {
        rows[row] = [(x + w) * share[0], (y + w) * share[1], z, w];
    }
    rows
}

/// What an apply takes besides its textures.
fn apply_values(eye: &View, draw: &ShadowDraw, knockout: f32) -> Arc<DrawOverrides> {
    let mut light = draw.bounds.camera(draw.side);
    turn_depth(&mut light.projection);
    let mut rows = shadow_parameters(eye, &light, MOST_PIXELS);
    let blob = matches!(draw.mode, ShadowMode::Variance { blur: VarianceBlur::Blob, .. });
    let [rescale, offset] = if blob { BLOB_FADE } else { FADE };
    rows[6] = [rescale, offset, 0.0, 0.0];
    rows[8] = [0.0, 0.0, std::f32::consts::SQRT_2 / draw.side.max(1) as f32, knockout];
    rows[9] = [VSM[0], VSM[1], VSM[2], 0.0];
    let back = draw.bounds.forward.map(|axis| -axis);
    // The normals of the buffer are the view's.
    let [x, y, z]: [f32; 3] = std::array::from_fn(|axis| dot(back, [eye.view[0][axis], eye.view[1][axis], eye.view[2][axis]]));
    let texel = 1.0 / MOST_PIXELS as f32;
    let values: Values = vec![
        (None, BOX_PLACE, OverrideValue::Rows(Arc::new(box_place(&draw.bounds)))),
        (None, PARAMETERS, OverrideValue::Rows(Arc::new(rows))),
        (None, "ps_constant_shadow_alpha", OverrideValue::Vec4([(draw.alpha * 2.0).min(1.0); 4])),
        (None, "ps_shadow_direction", OverrideValue::Vec4([x, y, z, 0.0])),
        (None, PIXEL_SIZE, OverrideValue::Vec4([texel, texel, 0.0, 0.0])),
    ];
    Arc::new(DrawOverrides { values, ..DrawOverrides::default() })
}

/// The shaders of the modes that [`object_shadow_mode`] gives, in the order of
/// the box's applies: those of modes 0, 1, 3, 7 and 8, 9 and 10 in the game's
/// table (`0x141E05638`). The first three read the depth, the others its moments.
const APPLIES: [EngineShaderId; 6] =
    [HALO4_SHADOW_APPLY_76, HALO4_SHADOW_APPLY_79, HALO4_SHADOW_APPLY_78, HALO4_SHADOW_APPLY_84, HALO4_SHADOW_APPLY_87, HALO4_SHADOW_APPLY_86];
const OF_DEPTH: usize = 3;

/// Which of [`APPLIES`].
fn apply_of(mode: ShadowMode) -> u16 {
    match mode {
        ShadowMode::Compare(ShadowFilter::Point) | ShadowMode::Projected => 0,
        ShadowMode::Compare(ShadowFilter::Faster | ShadowFilter::Bilinear) => 1,
        // Halo 4's modes give no `HighQuality`, which is Reach's.
        ShadowMode::Compare(ShadowFilter::Fancy | ShadowFilter::HighQuality) => 2,
        ShadowMode::Variance { blur: VarianceBlur::Blob, .. } => 5,
        ShadowMode::Variance { bounds_test: true, .. } => 4,
        ShadowMode::Variance { bounds_test: false, .. } => 3,
    }
}

/// `shadow_generate_variance.fx` by its technique, from `source`.
fn blur_pass(cx: &MaterialBuild<'_>, technique: u16, source: TargetId) -> Result<Arc<ShaderPass>, String> {
    let name = engine_texture(cx, HALO4_SHADOW_GENERATE_VARIANCE, technique, &BLUR_NAMES).map_err(|why| why.to_string())?;
    // The blur down reads between the rows of the one across.
    let sampler = if technique == 2 { SamplerState::LINEAR_CLAMP } else { SamplerState::point_clamp() };
    ShaderPass::engine(cx, HALO4_SHADOW_GENERATE_VARIANCE, technique)?
        .entry(SCREEN_QUAD)
        .layout(corner_layout().id())
        .state(screen_state())
        .texture(name, MaterialTexture::frame(TargetRef::Frame(source), sampler))
        .build()
}

struct Receiver {
    boxes: MaskBoxes,
    /// By the technique: as it is, across, down, a blob's.
    blurs: [ScreenQuad; 4],
    targets: MapTargets,
}

impl Receiver {
    fn applies(cx: &MaterialBuild<'_>, targets: MapTargets) -> Result<Vec<Arc<ShaderPass>>, String> {
        let mask = ShadowRules::HALO4.apply.state(minimum(), [(wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8, 0, 0, 0]);
        let (depth, moments) = (TargetRef::Frame(targets.depth), TargetRef::Frame(targets.variance));
        let pass = |(at, shader): (usize, EngineShaderId)| {
            let (map, sampler) = if at < OF_DEPTH { (depth, SamplerState::point_clamp()) } else { (moments, SamplerState::LINEAR_CLAMP) };
            apply_pass(cx, shader, map, sampler, &mask)
        };
        APPLIES.into_iter().enumerate().map(pass).collect()
    }

    fn blurs(cx: &MaterialBuild<'_>, targets: MapTargets) -> Result<[Arc<ShaderPass>; 4], String> {
        let MapTargets { depth, across, .. } = targets;
        Ok([blur_pass(cx, 0, depth)?, blur_pass(cx, 1, depth)?, blur_pass(cx, 2, across)?, blur_pass(cx, 3, depth)?])
    }

    /// `None`, with a note, if the kit's shaders are of no use.
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, targets: MapTargets) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let made = Self::blurs(materials, targets)
            .and_then(|blurs| Ok((blurs, MaskBoxes::load(materials, sink, Self::applies(materials, targets)?)?)));
        let (blurs, boxes) = match made {
            Ok(made) => made,
            Err(why) => {
                cx.note(format!(r"no object shadows (material_shaders\explicit_shaders\shadows): {why}"));
                return Ok(None);
            }
        };
        let blurs = blurs.map(|pass| ScreenQuad::on(sink, SCREEN_QUAD, pass, stored_corner_mesh));
        Ok(Some(Self { boxes, blurs, targets }))
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(self.targets.depth, DEPTH_FORMAT, [MOST_PIXELS; 2]));
        for id in [self.targets.across, self.targets.variance] {
            out.push(TargetDesc::sized(id, variance_format(cx.caps.unorm16), [MOST_PIXELS; 2]));
        }
    }

    /// The moments of the draw's map, and their blur (Sapien `0x140C3BA00`).
    fn blur(&self, eye: &View, draw: &ShadowDraw) -> Vec<StageDesc> {
        let ShadowMode::Variance { blur, .. } = draw.mode else { return Vec::new() };
        let [map, across, variance] = [self.targets.depth, self.targets.across, self.targets.variance].map(TargetRef::Frame);
        let cleared = draw.side.next_multiple_of(8);
        let stage = |technique: usize, id, source, target, share: f32| {
            let parameters = OverrideValue::Rows(Arc::new(variance_blur(share, MOST_PIXELS)));
            let overrides = DrawOverrides { values: vec![(None, "ps_gaussian_parameters", parameters)], ..DrawOverrides::default() };
            StageDesc {
                scissor: Some([0, 0, cleared, cleared]),
                content: Content::Keep,
                clear: Some(ClearValues { color: Some([1.0, 1.0, 0.0, 0.0]), ..ClearValues::default() }),
                ..self.blurs[technique].draw(id, eye, TargetSet { color: vec![target], ..TargetSet::default() }, &[source], overrides)
            }
        };
        match blur {
            VarianceBlur::None => vec![stage(0, StageId::ShadowBlurDown, map, variance, 1.0)],
            VarianceBlur::Blob => vec![stage(3, StageId::ShadowBlurDown, map, variance, 1.0)],
            VarianceBlur::Twice { share } => {
                let share = f32::from_bits(share);
                vec![stage(1, StageId::ShadowBlurAcross, map, across, share), stage(2, StageId::ShadowBlurDown, across, variance, share)]
            }
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, draws: &[ShadowDraw], slot: Halo4Slot, out: &mut StageList<Halo4Game>) {
        let eye = &cx.input.view;
        let seen = self.boxes.0.seen_from(eye);
        let mut bias = ShadowRules::HALO4.apply.caster;
        if slot == Halo4Slot::SelfShadows && cx.input.studio.as_ref().is_some_and(|studio| studio.switches.back_faces) {
            bias.cull = CullKey::NONE;
        }
        let values = |draw: &ShadowDraw| {
            let factor = draw.object.and_then(|object| match &cx.world.objects.row(object).light {
                ObjectLight::Halo4(light) if slot != Halo4Slot::SelfShadows => Some(knockout(light)),
                _ => None,
            });
            apply_values(eye, draw, factor.unwrap_or(0.0))
        };
        let pass = ShadowPass {
            map: self.targets.depth,
            format: DEPTH_FORMAT,
            generate: ShadowGenerate {
                entry: SHADOW_GENERATE,
                state: Some(bias.map_state()),
                clear: ClearValues { depth: Some(1.0), ..ClearValues::default() },
            },
            blur: &|draw| {
                let mut stages = self.blur(eye, draw);
                stages.push(self.boxes.marks(&seen, &values(draw)));
                stages
            },
            apply: &|draw| {
                let map = match draw.mode {
                    ShadowMode::Compare(_) | ShadowMode::Projected => self.targets.depth,
                    ShadowMode::Variance { .. } => self.targets.variance,
                };
                self.boxes.apply(&seen, apply_of(draw.mode), &values(draw), TargetRef::Frame(map))
            },
        };
        shadow_stages(cx, &pass, draws, &ShadowKeys::default(), slot, out);
    }
}

pub(super) fn minimum() -> BlendKey {
    let minimum = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Min };
    BlendKey::new(Some(wgpu::BlendState { color: minimum, alpha: minimum }))
}

pub struct H4ObjectShadows {
    game: GameId,
    throttles: LevelThrottles,
    casters: CasterSet,
    imposters: Vec<Vec<u32>>,
    flags: Vec<ObjectFlags>,
    bsps: Vec<(bool, f32)>,
    receiver: Receiver,
}

impl H4ObjectShadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level else { return Ok(None) };
        let game = cx.known_game()?;
        let throttles = LevelThrottles::clone(&level.throttles);
        let bsps = level.scenario.bsps.iter().map(|bsp| (bsp.flags.make_all_shadows_blob, bsp.max_shadow_count_scale)).collect();
        let flags = cx.states.objects().definitions.iter().map(|definition| read_flags(cx.tags, definition)).collect();
        let Some(receiver) = Receiver::load(cx, sink, OBJECT_MAP)? else { return Ok(None) };
        let casters = CasterSet::load(cx, sink, &H4Casters, false);
        let count = cx.states.len();
        let imposters = blob_meshes(cx.materials()?, sink, count).unwrap_or_else(|why| {
            cx.note(format!(r"no blob shadows (material_shaders\explicit_shaders\imposters\render_imposter.fx): {why}"));
            vec![Vec::new(); count]
        });
        Ok(Some(Self { game, throttles, casters, imposters, flags, bsps, receiver }))
    }
}

impl FrameFeature<Halo4Game> for H4ObjectShadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        let Some(rules) = ShadowRules::HALO4.object else { return };
        let start = cx.visible.and_then(|visible| visible.start);
        let scale = start.and_then(|cluster| self.bsps.get(usize::from(cluster.bsp)).map(|(_, scale)| *scale)).unwrap_or(1.0);
        let mut throttles = self.throttles.clone();
        throttles.shadow_casters = (throttles.shadow_casters as f32 * scale).floor() as usize;
        if throttles.shadow_casters == 0 {
            return;
        }
        let states = cx.world.objects;
        let objects = states.objects();
        let eye = &cx.input.view;
        let planes = eye.frustum();
        let walk = cx.visible.and_then(|visible| visible.walk.as_deref());
        let mut candidates = Vec::new();
        let mut meshes = Vec::new();
        for (object, placed) in objects.iter() {
            let row = states.row(object);
            let seen = state.objects.choice.get(object.at()).map_or([1.0, 0.0], |lod| [lod.near, lod.far]);
            let visibility_alpha = seen[0].max(seen[1]);
            let flags = placed.definition.and_then(|definition| self.flags.get(definition as usize)).copied().unwrap_or_default();
            // Seen itself, or only listed where its shadow's bounds are what
            // is tested ([`choose_shadows`]; Halo 4 Sapien 0x140B47310).
            let found = match walk {
                Some(walk) if flags.bounds_test => walk.listed.binary_search(&object).is_ok(),
                Some(walk) => walk.casters.binary_search(&object).is_ok(),
                None => flags.bounds_test || sphere_test(&planes, &row.sphere) != SphereTest::Outside,
            };
            if placed.parent.is_some() || !row.shown || !found || visibility_alpha <= 0.0 {
                continue;
            }
            let Some(definition) = objects.definition_of(object) else { continue };
            let kind = definition.shadow.kind(placed.kind, false, row.placed.life, self.game);
            let blob_bsp = row.cluster.and_then(|cluster| self.bsps.get(usize::from(cluster.bsp))).is_some_and(|(blob, _)| *blob);
            let radius = definition.bounds.world(&row.transform).radius;
            let Some((blob, from_center)) = blob_policy(kind, placed.kind, radius, blob_bsp,
                throttles.set.flags.all_shadows_blob, throttles.set.flags.disable_blob_shadows) else { continue };
            let mut casters = Vec::new();
            if blob && !flags.real_blob {
                if let Some(imposters) = self.imposters.get(object.at()) {
                    casters.extend_from_slice(imposters);
                }
            } else {
                self.casters.of_family(states, object, &mut casters);
            }
            casters.retain(|&caster| cx.input.shows(cx.world, caster));
            if casters.is_empty() {
                continue;
            }
            let direction = shadow_direction(&row.light, &rules);
            let bounds = family_box(states, object, direction, from_center);
            let start = match definition.distances {
                ObjectDistances::Reach(lod) => lod.shadow_fade,
                ObjectDistances::None | ObjectDistances::Pixels { .. } | ObjectDistances::Halo2 { .. } | ObjectDistances::Halo3 { .. } => 0.0,
            };
            candidates.push(ShadowCandidate { object, kind: placed.kind, sphere: row.sphere, bounds, fade: DistanceRange { start, end: 0.0 }, contrast: 1.0,
                dead: row.placed.life == Life::PlacedDead, blob,
                // The object's own camo scales its shadow byte, then its
                // effects' camo parts add to it (Halo 4 Sapien 0x140ADFA2C,
                // 0x140648552; H2A 0x140ADE15D, 0x140646442).
                camo: CasterCamo { own: cx.input.camouflage(row), shadow: cx.sim.effects.camo_bytes(object)[1] },
                // Its fade caps the shadow before the camouflage and the
                // effects (0x140ADEA7A).
                seen });
            meshes.push((casters, flags.bounds_test));
        }
        let bias = ShadowRules::HALO4.apply.caster;
        let mut draws = Vec::new();
        for chosen in choose_shadows(eye, &candidates, &rules, &throttles, &mut state.light.shadow_budget, cx.dt) {
            let candidate = &candidates[chosen.candidate as usize];
            let (casters, bounds_test) = &mut meshes[chosen.candidate as usize];
            let (mode, _, side) = object_shadow_mode(eye.sphere_pixels(&candidate.sphere), throttles.shadow_quality, candidate.blob, *bounds_test, false);
            draws.push(ShadowDraw { object: Some(candidate.object), slot: 0, view: bias.map_camera(candidate.bounds.camera(side)), side, bounds: candidate.bounds,
                alpha: chosen.alpha, mode, casters: std::mem::take(casters) });
        }
        state.light.shadows.choose(cx.world, &mut draws);
        out.shadows.objects = draws;
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.receiver.targets(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(view) = cx.game.halo4() {
            self.receiver.stages(cx, &view.shadows.objects, Halo4Slot::Shadows, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        // A later camera can select a different caster layout or another
        // filter.
        let casters: Vec<_> = cx.visible.set.instances.iter().filter_map(|&(slot, _)| {
            let row = cx.world.instance(slot);
            (row.object.is_some() && row.tags.intersects(DrawableTags::SHADOW_CASTER)).then_some(slot)
        }).collect();
        let Some(&first) = casters.first() else { return };
        let bounds = shadow_box([0.0, 0.0, -1.0], cx.input.view.position, 1.0, 1.0, false).1;
        let side = MOST_PIXELS;
        let view = ShadowRules::HALO4.apply.caster.map_camera(bounds.camera(side));
        let modes = [
            ShadowMode::Compare(ShadowFilter::Point),
            ShadowMode::Compare(ShadowFilter::Faster),
            ShadowMode::Variance { blur: VarianceBlur::None, bounds_test: false },
            ShadowMode::Variance { blur: VarianceBlur::Twice { share: 1.0_f32.to_bits() }, bounds_test: true },
            ShadowMode::Variance { blur: VarianceBlur::Blob, bounds_test: false },
        ];
        let draws: Vec<_> = modes.into_iter().enumerate().map(|(i, mode)| ShadowDraw {
            object: None, slot: i as u32, view, side, bounds, alpha: 1.0, mode,
            casters: if i == 0 { casters.clone() } else { vec![first] },
        }).collect();
        self.receiver.stages(cx, &draws, Halo4Slot::Shadows, out);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
        for slots in &mut self.imposters {
            slots.retain(|slot| !edit.retired.contains(slot));
        }
    }
}

/// Blob mode and the exceptional center-based box are separate decisions.
fn blob_policy(kind: ShadowKind, object: ObjectType, radius: f32, blob_bsp: bool, force_blobs: bool, disable_blobs: bool) -> Option<(bool, bool)> {
    let intrinsic = match kind {
        ShadowKind::None | ShadowKind::Volume | ShadowKind::Map => return None,
        ShadowKind::Lightmap => false,
        ShadowKind::Blob => true,
    };
    let forced = blob_bsp && radius < 10.0;
    let blob = intrinsic || forced || force_blobs;
    (!(blob && disable_blobs)).then_some((blob, forced && !intrinsic && object != ObjectType::Vehicle))
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
    use blam_sim::render::render_lightmap_shadows_halo4::SHADOW_APPLY_SHADERS;
    use blam_sim::render::render_view::{look_along, mat_vec, reversed_projection};
    use blam_sim::tag_files::test_kits;

    use crate::cache::texture_table::TextureTable;
    use crate::main::load_pool::RequestSink;
    use crate::render::render_world::MaterialStores;
    use crate::render_methods::material_build::PassStore;

    #[test]
    fn object_and_self_variance_keep_sixteen_bit_unorm_precision() {
        assert_eq!(variance_format(true), wgpu::TextureFormat::Rg16Unorm);
        assert_eq!(variance_format(false), wgpu::TextureFormat::Rg32Float);
        assert_eq!(object_shadow_mode(100.0, 1.0, true, false, false), (ShadowMode::Variance { blur: VarianceBlur::Blob, bounds_test: false }, 10, 66));
    }

    /// Every mode of the game that an object gets is drawn with the shader of
    /// the game's table.
    #[test]
    fn each_mode_has_the_shader_of_the_games_table() {
        for (diameter, blob, bounds_test, cinematic) in [
            (60.0, false, false, false),
            (150.0, false, false, false),
            (300.0, false, false, false),
            (500.0, false, false, false),
            (300.0, false, true, false),
            (300.0, true, false, false),
            (300.0, false, false, true),
        ] {
            let (mode, number, _) = object_shadow_mode(diameter, 1.0, blob, bounds_test, cinematic);
            let shader = APPLIES[usize::from(apply_of(mode))];
            let explicit = format!("explicit shaders[{}]/", SHADOW_APPLY_SHADERS[usize::from(number)]);
            assert!(shader.row().explicit.is_some_and(|path| path.starts_with(&explicit)), "mode {number}: {}", shader.row().file);
        }
        let soft = |diameter| object_shadow_mode(diameter, 1.0, false, false, false).0;
        assert_eq!(soft(300.0), ShadowMode::Variance { blur: VarianceBlur::None, bounds_test: false }, "mode 7 is not blurred");
        assert_eq!(soft(512.0), ShadowMode::Variance { blur: VarianceBlur::Twice { share: 1.0_f32.to_bits() }, bounds_test: false });
    }

    /// The rows of `shadow_apply.fx` find a pixel where the map's camera put
    /// it: the texel, and the depth from 0 at the light's side to 1.
    #[test]
    fn a_pixel_is_in_the_map_where_the_camera_puts_it() {
        let position = [100.0, 50.0, 3.0];
        let forward = [1.0, 0.0, 0.0];
        let eye = View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 4.0 / 3.0, 0.05, None),
            size: [800, 600],
            forward,
            ..View::default()
        };
        let bounds = shadow_box([0.0, 0.6, -0.8], [110.0, 51.0, 2.0], 1.5, 2.0, false).1;
        let mut light = bounds.camera(256);
        turn_depth(&mut light.projection);
        let rows = shadow_parameters(&eye, &light, MOST_PIXELS);
        for local in [[0.0, 0.0, 0.0], [0.5, -0.5, 0.7], [-0.9, 0.8, -0.3]] {
            let world = bounds.world(local);
            let [x, y, z, w] = mat_vec(&eye.view_projection(), [world[0], world[1], world[2], 1.0]);
            let pixel = [(x / w + 1.0) * 400.0, (y / w + 1.0) * 300.0, z / w, 1.0];
            let found: [f32; 4] = std::array::from_fn(|axis| [0, 1, 2, 5].iter().zip(pixel).map(|(&row, by): (&usize, f32)| rows[row][axis] * by).sum());
            let clip = mat_vec(&light.view_projection(), [world[0], world[1], world[2], 1.0]);
            let expected = [(clip[0] / clip[3] + 1.0) * 0.25, (clip[1] / clip[3] + 1.0) * 0.25, 0.5 + 0.5 * local[0]];
            for axis in 0..3 {
                assert!((found[axis] / found[3] - expected[axis]).abs() < 2e-3, "{found:?} for {expected:?}");
            }
        }
    }

    /// The far faces mark what is in front of them and the near ones take it
    /// off what is in front of them, so only a surface in the box is marked.
    #[test]
    fn the_marks_find_what_is_inside_the_box() {
        let run = |key: StencilKey, passes: bool, stencil: u32| {
            let state = key.state();
            let agrees = match state.front.compare {
                wgpu::CompareFunction::Always => true,
                _ => (stencil & state.read_mask) == (BOX_MARK & state.read_mask),
            };
            let operation = match (agrees, passes) {
                (false, _) => state.front.fail_op,
                (true, false) => state.front.depth_fail_op,
                (true, true) => state.front.pass_op,
            };
            let written = match operation {
                wgpu::StencilOperation::Zero => 0,
                wgpu::StencilOperation::Replace => BOX_MARK,
                _ => stencil,
            };
            (stencil & !state.write_mask) | (written & state.write_mask)
        };
        // Whether the far and the near faces are in front of the surface.
        for (far, near, inside) in [(false, false, false), (false, true, true), (true, true, false)] {
            for before in [0x0F, 0xAF, 0x4F] {
                let after = run(BoxFaces::Near.key(), near, run(BoxFaces::Far.key(), far, before));
                assert_eq!((after & BOX_MARK) != 0, inside, "far {far}, near {near}");
                assert_eq!(after & !BOX_MARK, before & !BOX_MARK, "nothing but the mark is written");
            }
        }
    }

    /// With the kits of both games: every shader of an object's shadow and of the
    /// sun's builds, with the values that each draw gives.
    #[test]
    fn the_kits_shaders_draw_the_mask() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(kit) = test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let stores = MaterialStores {
                shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
                passes: PassStore::default(),
                textures: TextureTable::new(kit),
                anisotropy_level: 1.0,
                sink: RequestSink::none(),
            };
            let session = stores.session(&tags);
            let cx = stores.build(game, &tags, &session);
            for targets in [OBJECT_MAP, SELF_MAP] {
                let applies = Receiver::applies(&cx, targets).unwrap_or_else(|why| panic!("{game:?}: {why}"));
                let ways = MaskBoxes::passes(&cx, applies).unwrap_or_else(|why| panic!("{game:?}: {why}"));
                assert_eq!(ways.len(), 2 + APPLIES.len());
                Receiver::blurs(&cx, targets).unwrap_or_else(|why| panic!("{game:?}: {why}"));
            }
            sun::apply_passes(&cx).unwrap_or_else(|why| panic!("{game:?}: {why}"));
            sun::merged_pass(&cx).unwrap_or_else(|why| panic!("{game:?}: {why}"));
            // A name that a shader does not have fails the pass.
            let named = |shader, technique, names: &[(&'static str, UniformValue<'_>)]| {
                let pass = ShaderPass::engine(&cx, shader, technique).unwrap_or_else(|why| panic!("{game:?}: {why}"));
                let pass = names.iter().fold(pass, |pass, &(name, value)| pass.value(name, value));
                pass.layout(corner_layout().id()).entry(SHADOW_APPLY).build().unwrap_or_else(|why| panic!("{game:?}: {why}"));
            };
            let row = UniformValue::Vec4([0.0; 4]);
            named(HALO4_SHADOW_APPLY_84, 0, &[("ps_constant_shadow_alpha", row), ("ps_shadow_direction", row)]);
            named(HALO4_SHADOW_APPLY_78, 0, &[(PIXEL_SIZE, row)]);
            named(HALO4_SHADOW_GENERATE_VARIANCE, 1, &[("ps_gaussian_parameters", UniformValue::Rows(&[[0.0; 4]; 2]))]);
            named(HALO4_RENDER_IMPOSTER_SHADOW_GENERATE, 0, &[("vs_render_rigid_imposter", UniformValue::Bool(true))]);
        }
    }

    #[test]
    fn a_blob_bsp_only_moves_the_start_of_a_converted_nonvehicle() {
        use ObjectType::{Biped, Crate, Vehicle};
        assert_eq!(blob_policy(ShadowKind::Lightmap, Vehicle, 2.0, true, false, false), Some((true, false)));
        assert_eq!(blob_policy(ShadowKind::Lightmap, Biped, 2.0, true, false, false), Some((true, true)));
        assert_eq!(blob_policy(ShadowKind::Lightmap, Biped, 10.0, true, false, false), Some((false, false)));
        assert_eq!(blob_policy(ShadowKind::Blob, Crate, 2.0, true, false, false), Some((true, false)));
        assert_eq!(blob_policy(ShadowKind::Blob, Crate, 2.0, false, false, true), None);
    }
}
