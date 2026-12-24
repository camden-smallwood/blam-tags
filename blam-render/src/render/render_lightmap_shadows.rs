//! Halo 3 and ODST lightmap shadows, ambient shadows, and studio self shadow.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::objects::object_definitions::{LightmapShadowMode, ShadowKind};
use blam_sim::objects::object_distances::{DistanceScales, ObjectDistances};
use blam_sim::objects::object_markers::{MarkerFallback, MarkerRule};
use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectStates};
use blam_sim::objects::placed_state::Life;
use blam_sim::render::rasterizer_performance_throttles::{DistanceRange, LevelThrottles};
use blam_sim::render::render_lightmap_shadows::{CasterCamo, ShadowBox, ShadowCandidate, choose_shadows, shadow_direction};
use blam_sim::render::render_objects_static_lighting::probe_heading;
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, length, minus, sphere_test};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stipple_halo3::{VOLUME_STENCIL, volume_stencil_state};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_reach::{carrier_shown, world_throttles};
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_object_layer::{is_gone, object_throttle};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{
    BOX_ROWS, CasterRules, CasterSet, CasterShape, SHADOW_APPLY, ShadowBoxes, ShadowDraw, ShadowFilter, ShadowGenerate,
    ShadowMode, ShadowPass, box_pass, box_rows, closer_wgsl, is_posed, shadow_light, shadow_stages, solid_caster_pass, studio_toward,
};
use crate::render::render_stages::{ClearValues, Read, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet};
use crate::render::render_view_features::Halo3ShadowsView;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

pub use crate::render::render_shadow_pass::SHADOW_GENERATE;

const SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MAP_SIDE: u32 = 512;
const NORMAL: TargetRef = TargetRef::Frame(TargetId::Normal);
const DARK: TargetRef = TargetRef::Frame(TargetId::Dark);
const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
const SELF_MAP: TargetRef = TargetRef::Frame(TargetId::SelfShadowMap);
const CAPSULE_COUNT: usize = 20;
// Box rows, settings, inscatter scale/offset and view direction.
const APPLY_ROWS: usize = BOX_ROWS + 4;
const AMBIENT_ROWS: usize = APPLY_ROWS + 2 * CAPSULE_COUNT;
const MAP_WAY: u16 = 0;
const AMBIENT_WAY: u16 = 1;
const STENCIL_WAY: u16 = 2;

fn darken() -> BlendKey {
    BlendKey::new(Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    }))
}

const APPLY_WGSL: &str = r"
@group(1) @binding(0) var depth_buffer: texture_2d<f32>;
@group(1) @binding(2) var normal_buffer: texture_2d<f32>;

struct Lit {
    @location(0) color: vec4<f32>,
    @location(1) dark: vec4<f32>,
};

@fragment fn fs_box(@builtin(position) frag: vec4<f32>) -> Lit {
    let pixel = vec2<i32>(frag.xy);
    let depth = textureLoad(depth_buffer, pixel, 0).r;
    if (depth <= 0.0) { discard; }
    let world = seen_at(frag.xy, depth);
    let place = in_box(world);
    if (any(abs(place) > vec3<f32>(1.0))) { discard; }
    let settings = shadow.box_rows[8];
    let toward = -shadow.box_rows[5].xyz;
    let normal = textureLoad(normal_buffer, pixel, 0).xyz * 2.0 - 1.0;
    let cosine = dot(normal, toward);
    TERMS
    let dim = clamp(1.01 - darkness + closer * darkness, 0.0, 1.0);
    let view_depth = dot(world - view.eye.xyz, shadow.box_rows[11].xyz);
    let inscatter = (view_depth * shadow.box_rows[9].xyz + shadow.box_rows[10].xyz) * shadow.exposure.x;
    return Lit(vec4<f32>(inscatter, dim * dim), vec4<f32>(inscatter / max(shadow.exposure.y, 1e-6), dim * dim));
}
";

const MAP_TERMS: &str = r"
    let falloff = clamp(place.x, 0.0, 1.0);
    let darkness = settings.x * (1.0 - falloff * falloff * falloff * falloff) * (ANGLE);
    if (darkness <= 0.001) { discard; }
    let side = shadow.box_rows[4].w;
    let texel = (vec2<f32>(-place.y, place.z) * 0.5 + vec2<f32>(0.5)) * side;
    let closer = percentage_closer(texel, 0.5 - 0.5 * place.x, side, u32(settings.y));
";

// The ambient `albedo_ps` of `shadow_apply.hlsl` projects each elongated
// sphere along the light and attenuates it by world distance. Multiply the
// contributions where several spheres of one model overlap.
const AMBIENT_TERMS: &str = r"
    let darkness = settings.x * clamp(0.6 + 0.4 * cosine, 0.0, 1.0);
    if (darkness <= 0.001) { discard; }
    var closer = 1.0;
    for (var i = 0u; i < u32(settings.y); i++) {
        let center_radius = shadow.box_rows[12u + 2u * i];
        let axis_half_length = shadow.box_rows[13u + 2u * i];
        let to_center = center_radius.xyz - world;
        let distance = length(to_center);
        let perpendicular = cross(to_center, toward);
        let away = length(perpendicular);
        let along = abs(dot(perpendicular / max(away, 1e-6), axis_half_length.xyz));
        let radius = mix(center_radius.w, axis_half_length.w, along);
        let darken = clamp(1.0 - 0.3 * max(away / max(radius, 1e-6), 0.5), 0.0, 1.0);
        let influence = clamp(1.0 - 0.2 * distance / center_radius.w, 0.0, 1.0)
            * clamp(-0.2 + 1.2 * dot(to_center / max(distance, 1e-6), toward), 0.0, 1.0);
        closer *= 1.0 - darken * influence;
    }
";

fn map_source() -> String {
    let terms = MAP_TERMS.replace("ANGLE", ShadowRules::HALO3.apply.angle_wgsl());
    let closest = closer_wgsl("shadow_map");
    format!("@group(1) @binding(4) var shadow_map: texture_2d<f32>;\n{closest}\n{}", APPLY_WGSL.replace("TERMS", &terms))
}

fn apply_pass(map: Option<TargetRef>) -> ShaderPass {
    let point = SamplerState::point_clamp();
    let (source, rows, kinds): (_, _, &'static [TextureKind]) = match map {
        Some(_) => (map_source(), APPLY_ROWS, &[TextureKind::D2, TextureKind::D2, TextureKind::D2]),
        None => (APPLY_WGSL.replace("TERMS", AMBIENT_TERMS), AMBIENT_ROWS, &[TextureKind::D2, TextureKind::D2]),
    };
    let mut pass = box_pass("halo3 shadow apply", Some(&source), rows, kinds)
        .entry(SHADOW_APPLY)
        .state(ShadowRules::HALO3.apply.state(darken(), [7, 7, 0, 0]))
        .texture("depth_buffer", MaterialTexture::frame(TargetRef::Depth, point))
        .texture("normal_buffer", MaterialTexture::frame(NORMAL, point));
    if let Some(map) = map {
        pass = pass.texture("shadow_map", MaterialTexture::frame(map, point));
    }
    pass
}

/// Material recipes for a studio caster and its screen-space apply volume.
/// `layout` includes the vertex streams the caster needs for skinning. The
/// apply reads the scene depth and normals from the box's position-only mesh.
pub fn self_shadow_passes(two_sided: bool, layout: &MeshDesc) -> [ShaderPass; 2] {
    let generate = solid_caster_pass(Some(GameId::Halo3), layout.layout_id(), is_posed(layout));
    let caster = ShadowRules::HALO3.apply.caster;
    let state = PassState { cull: if two_sided { CullKey::NONE } else { caster.cull }, write_mask: [0; 4], ..caster.state() };
    [generate.state(state), apply_pass(Some(SELF_MAP))]
}

fn shadow_filter(pixels: f32, quality: f32) -> ShadowFilter {
    let resolution = pixels.trunc() * quality / MAP_SIDE as f32;
    if resolution <= 0.18 {
        ShadowFilter::Point
    } else if resolution < 1.0 {
        ShadowFilter::Faster
    } else {
        ShadowFilter::Bilinear
    }
}

/// A model's two marker names and radius (`0x140829492`).
struct Capsule {
    markers: [String; 2],
    radius: f32,
}

fn capsules_of(cx: &LoadCx<'_>, object: &TagReference) -> Vec<Capsule> {
    let Some(object) = cx.tags.noted(cx.tags.tag(object)) else { return Vec::new() };
    let Some(holder) = object.root().holder_of("model") else { return Vec::new() };
    let Some(model) = holder.reference("model").and_then(|model| cx.tags.noted(cx.tags.tag(model))) else { return Vec::new() };
    model.root().elements("occlusion spheres").into_iter().filter_map(|row| {
        let radius = row.real("radius");
        (radius.is_finite() && radius > 0.0).then(|| Capsule {
            markers: ["marker 1 name", "marker 2 name"].map(|name| row.string_id(name).to_owned()),
            radius,
        })
    }).take(CAPSULE_COUNT).collect()
}

fn capsule_rows(states: &ObjectStates, object: ObjectIndex, capsule: &Capsule) -> Option<[[f32; 4]; 2]> {
    let model = states.objects().model_of(object)?;
    let state = states.row(object);
    let rule = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 1 };
    let marker = |name: &str| {
        let at = model.find(object, name, &state.permutations, &rule).into_iter().next()?;
        Some(transform_point(&states.marker(&at), [0.0; 3]))
    };
    let a = marker(&capsule.markers[0])?;
    let b = marker(&capsule.markers[1])?;
    let center: [f32; 3] = std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
    let axis = minus(a, b);
    Some([[center[0], center[1], center[2], capsule.radius], [axis[0], axis[1], axis[2], 0.5 * length(axis)]])
}

/// Solid opaque surfaces use the common generator; cutouts and moving
/// materials keep their own shader and vertex layout.
pub(crate) struct Halo3Casters;

/// The rules an edit makes stand-ins by, for the objects it makes
/// ([`EditStandIns`](crate::render::render_shadow_pass::EditStandIns)).
/// Halo 3 and ODST: an object material has a caster entry of its own only
/// for its holes (`gen3_entries/halo3.rs`), so a solid part casts only
/// through a stand-in, which every level of theirs makes at its load
/// ([`Halo3Shadows::load`]). The other games' object materials carry a caster
/// entry for every part that casts, and the rows an edit adds cast by it
/// ([`CasterSet::edited`]).
pub(crate) fn edit_caster_rules(game: GameId) -> Option<&'static dyn CasterRules> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => Some(&Halo3Casters),
        _ => None,
    }
}

impl CasterRules for Halo3Casters {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _tags: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        let moves = material.passes.facts(SHADOW_GENERATE).animates;
        let mut own = false;
        material.passes.passes(&mut |entry, _, pass| own |= entry == SHADOW_GENERATE && (moves || pass.fragment.is_some()));
        Some(if own { CasterShape::Cutout } else { CasterShape::Solid })
    }
}

/// The level's object lightmap shadows. Loaded over the merged scene so the
/// caster index sees the final slots.
pub struct Halo3Shadows {
    game: GameId,
    casters: Arc<CasterSet>,
    boxes: ShadowBoxes,
    capsules: HashMap<TagReference, Vec<Capsule>>,
    throttles: LevelThrottles,
    object_throttle: DistanceScales,
}

impl Halo3Shadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let throttles = world_throttles(cx);
        if cx.kind == WorldKind::Object {
            return Ok(None);
        }
        let structure = !throttles.set.flags.disable_dynamic_lights && !throttles.set.flags.disable_dynamic_light_shadows;
        let casters = Arc::new(CasterSet::load(cx, sink, &Halo3Casters, structure));
        let material = |result: Result<Arc<ShaderPass>, String>| result.map_err(LoadError::Failed);
        let boxes = ShadowBoxes::load(sink, vec![
            material(apply_pass(Some(MAP)).build())?,
            material(apply_pass(None).build())?,
            material(box_pass("halo3 shadow stencil", None, APPLY_ROWS, &[]).entry(VOLUME_STENCIL).state(volume_stencil_state()).build())?,
        ]);
        let mut capsules = HashMap::new();
        for (object, _) in cx.states.objects().iter() {
            let Some(definition) = cx.states.objects().definition_of(object) else { continue };
            if definition.shadow.mode == LightmapShadowMode::Blur {
                capsules.entry(definition.tag.clone()).or_insert_with(|| capsules_of(cx, &definition.tag));
            }
        }
        Ok(Some(Self { game: cx.known_game()?, casters, boxes, capsules, throttles, object_throttle: object_throttle(cx) }))
    }

    pub(crate) fn caster_set(&self) -> Arc<CasterSet> {
        Arc::clone(&self.casters)
    }
}

impl LayerOutput for Halo3Shadows {
    fn rebase(&mut self, at: SceneBase) {
        Arc::make_mut(&mut self.casters).rebase(at.instance);
        self.boxes.rebase(at.instance);
    }
}

fn apply_stage(cx: &FrameContext<'_>, boxes: ShadowBoxes, draw: &ShadowDraw, map: Option<TargetRef>, capsules: &[[[f32; 4]; 2]]) -> StageDesc {
    let view = &cx.input.view;
    let mut rows = box_rows(view, &draw.bounds, draw.side);
    let fog = cx.game.halo3().map(|view| &view.fog);
    let (scale, offset) = fog.map_or(([0.0; 3], [0.0; 3]), |fog| apply_inscatter(fog, view.position, &draw.bounds));
    let row = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
    let quality = match draw.mode {
        ShadowMode::Compare(filter) => filter as u8 as f32,
        ShadowMode::Projected | ShadowMode::Variance { .. } => capsules.len() as f32,
    };
    rows.extend([[draw.alpha, quality, 0.0, 0.0], row(scale), row(offset), row(view.forward)]);
    let way = if map.is_some() { MAP_WAY } else { AMBIENT_WAY };
    if map.is_none() {
        rows.extend(capsules.iter().flatten().copied());
        rows.resize(AMBIENT_ROWS, [0.0; 4]);
    }
    let mut reads = vec![(TargetRef::Depth, Read::Material), (NORMAL, Read::Material)];
    reads.extend(map.map(|map| (map, Read::Material)));
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Hdr, DARK], ..TargetSet::default() },
        reads,
        ..boxes.stage(&boxes.seen_from(view), &[way], rows)
    }
}

fn map_stages(cx: &FrameContext<'_>, boxes: ShadowBoxes, map: TargetId, draws: &[ShadowDraw], out: &mut StageList<Halo3Game>) {
    let pass = ShadowPass {
        map,
        format: SHADOW_MAP_FORMAT,
        generate: ShadowGenerate {
            entry: SHADOW_GENERATE,
            state: Some(ShadowRules::HALO3.apply.caster.state()),
            clear: ClearValues { depth: Some(DEPTH_CLEAR), ..ClearValues::default() },
        },
        blur: &|_| Vec::new(),
        apply: &|draw| {
            let mut stage = apply_stage(cx, boxes, draw, Some(TargetRef::Frame(map)), &[]);
            if map == TargetId::SelfShadowMap {
                stage.id = StageId::SelfShadowApply;
            }
            stage
        },
    };
    shadow_stages(cx, &pass, draws, &Default::default(), Halo3Slot::Shadows, out);
}

impl FrameFeature<Halo3Game> for Halo3Shadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let Some(rules) = ShadowRules::HALO3.object else { return };
        let objects = cx.world.objects.objects();
        let states = cx.world.objects;
        let planes = cx.input.view.frustum();
        let clusters = cx.visible.and_then(|visible| visible.walk.as_deref()).map(|walk| {
            walk.region.clusters.iter().map(|reached| reached.cluster).collect::<std::collections::HashSet<_>>()
        });
        let mut candidates = Vec::new();
        let mut kinds = Vec::new();
        for (object, row) in objects.iter() {
            let state = states.row(object);
            if row.parent.is_some()
                || matches!(row.origin, ObjectOrigin::Sky { .. })
                || !state.shown
                || !carrier_shown(cx.input, objects, object)
                || clusters.as_ref().is_some_and(|clusters| state.cluster.is_some_and(|cluster| !clusters.contains(&cluster)))
            {
                continue;
            }
            let Some(definition) = objects.definition_of(object).filter(|definition| definition.model.is_some()) else { continue };
            let kind = definition.shadow.kind(row.kind, false, state.placed.life, self.game);
            if !matches!(kind, ShadowKind::Lightmap | ShadowKind::Volume) {
                continue;
            }
            let wide = BoundingSphere { radius: state.sphere.radius * rules.sphere_scale, ..state.sphere };
            if sphere_test(&planes, &wide) == SphereTest::Outside || is_gone(states, object, &cx.input.view, self.object_throttle) {
                continue;
            }
            let contrast = match &state.light {
                ObjectLight::Halo3(light) => light.sample.contrast,
                ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => 0.0,
            };
            let start = match &definition.distances {
                ObjectDistances::Halo3 { reduce_to_l1, .. } => *reduce_to_l1,
                ObjectDistances::None | ObjectDistances::Pixels { .. } | ObjectDistances::Halo2 { .. } | ObjectDistances::Reach(_) => 0.0,
            };
            candidates.push(ShadowCandidate {
                object,
                sphere: state.sphere,
                bounds: self.casters.family_box(states, object, shadow_direction(&state.light, &rules)),
                fade: DistanceRange { start, end: 0.0 },
                contrast,
                dead: state.placed.life == Life::PlacedDead && row.kind == ObjectType::Biped,
                blob: false,
                camo: CasterCamo::default(),
                seen: [0.0; 2],
            });
            kinds.push((kind, &definition.tag));
        }
        let chosen = choose_shadows(&cx.input.view, &candidates, &rules, &self.throttles, &mut state.light.shadow_budget, cx.dt);
        let mut draws = Vec::new();
        let mut ambient = Vec::new();
        let mut capsules = Vec::new();
        for chosen in chosen {
            let (Some(candidate), Some(&(kind, tag))) = (candidates.get(chosen.candidate as usize), kinds.get(chosen.candidate as usize)) else { continue };
            let mut draw = ShadowDraw {
                object: Some(candidate.object),
                slot: 0,
                view: ShadowRules::HALO3.apply.caster.camera(candidate.bounds.camera(chosen.side)),
                side: chosen.side,
                bounds: candidate.bounds,
                alpha: chosen.alpha,
                mode: ShadowMode::Compare(shadow_filter(cx.input.view.sphere_pixels(&candidate.sphere), self.throttles.shadow_quality)),
                casters: Vec::new(),
            };
            if kind == ShadowKind::Volume {
                let start = capsules.len();
                capsules.extend(self.capsules.get(tag).into_iter().flatten().filter_map(|capsule| capsule_rows(states, candidate.object, capsule)));
                let count = capsules.len() - start;
                if count != 0 {
                    draw.slot = start as u32;
                    draw.mode = ShadowMode::Projected;
                    ambient.push(draw);
                }
            } else {
                self.casters.of_family(states, candidate.object, &mut draw.casters);
                if !draw.casters.is_empty() {
                    draws.push(draw);
                }
            }
        }
        state.light.shadows.choose(cx.world, &mut draws);
        draws.extend(ambient);
        draws.sort_by_key(|draw| draw.object);
        out.shadows = Halo3ShadowsView { draws, capsules };
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::ShadowMap, SHADOW_MAP_FORMAT, [MAP_SIDE; 2]));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some(view) = cx.game.halo3() else { return };
        for (index, draw) in view.shadows.draws.iter().enumerate() {
            match draw.mode {
                ShadowMode::Compare(_) => map_stages(cx, self.boxes, TargetId::ShadowMap, std::slice::from_ref(draw), out),
                ShadowMode::Projected => {
                    let start = draw.slot as usize;
                    let end = view.shadows.draws[index + 1..].iter().find(|draw| draw.mode == ShadowMode::Projected)
                        .map_or(view.shadows.capsules.len(), |draw| draw.slot as usize);
                    let Some(capsules) = view.shadows.capsules.get(start..end) else { continue };
                    out.push(Halo3Slot::Shadows, apply_stage(cx, self.boxes, draw, None, capsules));
                }
                ShadowMode::Variance { .. } => continue,
            }
            if self.game == GameId::Halo3 {
                push_stencil(cx, self.boxes, draw, out);
            }
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some((object, _)) = cx.world.objects.objects().iter().next() else { return };
        let mut casters = Vec::new();
        self.casters.of_structure(&[], &mut casters);
        for (member, _) in cx.world.objects.objects().iter() {
            casters.extend_from_slice(self.casters.of_object(member));
        }
        casters.sort_unstable();
        let bounds = self.casters.family_box(cx.world.objects, object, [0.0, 0.0, -1.0]);
        let draw = ShadowDraw {
            object: Some(object), slot: 0, view: bounds.camera(MAP_SIDE), side: MAP_SIDE, bounds, alpha: 1.0,
            mode: ShadowMode::Compare(ShadowFilter::Point), casters,
        };
        map_stages(cx, self.boxes, TargetId::ShadowMap, std::slice::from_ref(&draw), out);
        if !self.capsules.is_empty() {
            out.push(Halo3Slot::Shadows, apply_stage(cx, self.boxes, &draw, None, &[]));
        }
        if self.game == GameId::Halo3 {
            push_stencil(cx, self.boxes, &draw, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        Arc::make_mut(&mut self.casters).edited(cx.world.instances, edit);
    }
}

impl Halo3ShadowsView {
    /// Apply the capture override after choosing sizes. Sapien selects Fancy
    /// before testing either resolution threshold (Halo 3 `0x140829D34`,
    /// ODST `0x1408B6DB4`).
    pub(crate) fn for_snapshot(&mut self) {
        for draw in &mut self.draws {
            if matches!(draw.mode, ShadowMode::Compare(_)) {
                draw.mode = ShadowMode::Compare(ShadowFilter::Fancy);
            }
        }
    }
}

fn push_stencil(cx: &FrameContext<'_>, boxes: ShadowBoxes, draw: &ShadowDraw, out: &mut StageList<Halo3Game>) {
    let view = &cx.input.view;
    let mut rows = box_rows(view, &draw.bounds, draw.side);
    rows.resize(APPLY_ROWS, [0.0; 4]);
    let mut stage = boxes.stage(&boxes.seen_from(view), &[STENCIL_WAY], rows);
    if let StageKind::Draw(draw) = &mut stage.kind {
        draw.entry = VOLUME_STENCIL;
    }
    stage.id = StageId::ShadowStencil;
    stage.targets.depth = Some(TargetRef::Depth);
    out.push(Halo3Slot::ShadowStencil, stage);
}

/// The object's self shadow in the studio. The same depth map and position
/// reconstruction as the level shadows, limited to the previewed family.
pub struct Halo3SelfShadow {
    casters: CasterSet,
    boxes: ShadowBoxes,
}

impl Halo3SelfShadow {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.kind != WorldKind::Object || world_throttles(cx).set.flags.disable_self_shadow {
            return Ok(None);
        }
        let mut apply = None;
        let casters = CasterSet::load_with_solids(cx, sink, &Halo3Casters, false, |layout| {
            let [generate, apply_recipe] = self_shadow_passes(false, layout);
            apply.get_or_insert(apply_recipe);
            generate.build()
        });
        // A family made entirely of cutouts keeps its own generation passes.
        let apply = apply.unwrap_or_else(|| apply_pass(Some(SELF_MAP)));
        let boxes = ShadowBoxes::load(sink, vec![apply.build().map_err(LoadError::Failed)?]);
        Ok(Some(Self { casters, boxes }))
    }

    /// The object's own light on a page is the studio's, as its passes take
    /// it, so the shadow falls and darkens by the light the object is lit by.
    fn draws(&self, input: &ViewInput, world: WorldRef<'_>) -> Vec<ShadowDraw> {
        let states = world.objects;
        let mut draws = Vec::new();
        let Some(rules) = ShadowRules::HALO3.object else { return draws };
        let game = world.assets.game.unwrap_or(GameId::Halo3);
        for (object, _) in states.objects().iter().filter(|(_, row)| row.parent.is_none()) {
            let state = states.row(object);
            if !state.shown {
                continue;
            }
            let Some(lit) = shadow_light(game, probe_heading(), studio_toward(input), world.assets.kind, &state.light) else { continue };
            let ObjectLight::Halo3(light) = &lit else { continue };
            // Sapien passes true for self reception when isolating the caster
            // (Halo 3 0x140827935, ODST 0x1408B49C5). The model's PRT settings
            // govern baked transfer, so the studio switch controls this map.
            let mut casters = Vec::new();
            self.casters.of_family(states, object, &mut casters);
            if casters.is_empty() {
                continue;
            }
            let bounds = self.casters.family_box(states, object, shadow_direction(&lit, &rules));
            draws.push(ShadowDraw {
                object: Some(object), slot: 0, view: ShadowRules::HALO3.apply.caster.camera(bounds.camera(MAP_SIDE)),
                side: MAP_SIDE, bounds, alpha: blam_sim::render::render_objects_static_lighting::gen3_shadow_alpha(light.sample.contrast),
                mode: ShadowMode::Compare(ShadowFilter::Bilinear), casters,
            });
        }
        draws
    }
}

impl LayerOutput for Halo3SelfShadow {
    fn rebase(&mut self, at: SceneBase) {
        self.casters.rebase(at.instance);
        self.boxes.rebase(at.instance);
    }
}

impl FrameFeature<Halo3Game> for Halo3SelfShadow {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo3ViewState, out: &mut Halo3View) {
        if cx.input.studio.as_ref().is_some_and(|studio| studio.switches.self_shadow) {
            out.shadows.draws = self.draws(cx.input, cx.world);
        }
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::SelfShadowMap, SHADOW_MAP_FORMAT, [MAP_SIDE; 2]));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if let Some(view) = cx.game.halo3() {
            map_stages(cx, self.boxes, TargetId::SelfShadowMap, &view.shadows.draws, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        map_stages(cx, self.boxes, TargetId::SelfShadowMap, &self.draws(cx.input, cx.world), out);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

/// The apply's inscatter as a line in the pixel's view depth `t`:
/// `inscatter(t) = t·scale + offset` (`submit_visibility_and_render`, Ares
/// `render_lightmap_shadows.cpp:738–775`; the shader's `−pixel_depth ·
/// INSCATTER_SCALE + INSCATTER_OFFSET` with the view-space z negative ahead).
/// `compute_scattering` from `eye` to the box's `shadow_center` (the
/// projection's near face moved along the shadow direction by the box's
/// `up` half extent, as the engine writes it) with the distance biased by
/// ∓|extents|: the near value at `max(d − r, 0)`, the far one at `d + r`.
fn apply_inscatter(c: &AtmosphereConstants, eye: [f32; 3], b: &ShadowBox) -> ([f32; 3], [f32; 3]) {
    let near_face: [f32; 3] = std::array::from_fn(|i| b.center[i] - b.forward[i] * b.extents[0]);
    let shadow_center: [f32; 3] = std::array::from_fn(|i| near_face[i] + b.forward[i] * b.extents[2]);
    let radius = length(b.extents);
    let distance = length(std::array::from_fn(|i| shadow_center[i] - eye[i]));
    let biased = |bias: f32| {
        let mut constants = *c;
        constants[0][3] += bias;
        blam_sim::sky_atm::atmosphere::compute_scattering(&constants, eye, shadow_center).1
    };
    let (near, far) = (biased(-radius), biased(radius));
    let start = (distance - radius).max(0.0);
    let span = 1.0 / (distance + radius - start).max(0.0001);
    let scale: [f32; 3] = std::array::from_fn(|i| (far[i] - near[i]) * span);
    (scale, std::array::from_fn(|i| near[i] - scale[i] * start))
}

pub fn alpha_tested(definition: &blam_tags::render_method::RenderMethodDefinition, options: &[usize]) -> bool {
    blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(definition, options).alpha_tested()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_shadow_pass::tests::assert_valid_box;

    #[test]
    fn gen3_shadow_apply_programs_use_the_shared_box() {
        assert_valid_box(APPLY_ROWS, &map_source());
        assert_valid_box(AMBIENT_ROWS, &APPLY_WGSL.replace("TERMS", AMBIENT_TERMS));
    }

    #[test]
    fn halo3_and_odst_choose_the_filter_by_the_throttled_pixel_diameter() {
        assert_eq!(shadow_filter(92.0, 1.0), ShadowFilter::Point);
        assert_eq!(shadow_filter(93.0, 1.0), ShadowFilter::Faster);
        assert_eq!(shadow_filter(512.0, 0.7), ShadowFilter::Faster);
        assert_eq!(shadow_filter(512.0, 1.0), ShadowFilter::Bilinear);
    }

    #[test]
    fn snapshot_overrides_the_filter_without_changing_map_resolution_or_ambient_shadows() {
        let bounds = blam_sim::render::render_lightmap_shadows::shadow_box([0.0; 3], [0.0, 0.0, -1.0], 1.0, 1.0);
        let draw = |side, mode| ShadowDraw {
            object: None, slot: 0, view: bounds.camera(side), side, bounds, alpha: 1.0, mode, casters: Vec::new(),
        };
        let mut view = Halo3ShadowsView {
            draws: vec![draw(16, ShadowMode::Compare(ShadowFilter::Point)), draw(512, ShadowMode::Projected)],
            capsules: Vec::new(),
        };
        view.for_snapshot();
        assert_eq!(view.draws[0].mode, ShadowMode::Compare(ShadowFilter::Fancy));
        assert_eq!(view.draws[0].side, 16);
        assert_eq!(view.draws[1].mode, ShadowMode::Projected);
    }
}
