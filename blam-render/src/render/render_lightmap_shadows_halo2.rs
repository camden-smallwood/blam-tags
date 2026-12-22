//! Halo 2's 256-texel projected object shadows (Sapien `0x814F50`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use blam_sim::render::render_lightmap_shadows_halo2::{
    HALO2_SHADOW_DARKENING, HALO2_SHADOW_TARGET_SIDE, Halo2LightmapShadow, halo2_shadow_blur_kernel,
};

use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::{MeshPart, PartKind};
use crate::render::render_stages::{ClearValues, PassFilter, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;

use blam_sim::objects::object_definitions::ShadowKind;
use blam_sim::objects::object_distances::ObjectDistances;
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_light_suppression_halo2::Halo2SuppressionCandidate;
use blam_sim::render::render_lightmap_shadows::{ShadowBox, shadow_radii};
use blam_sim::render::render_lightmap_shadows_halo2::{halo2_lightmap_shadow_alpha, object_shadow_fade};
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, distance, dot, length, plus_scaled, scaled, unit_above};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_receivers::{ReceiverKinds, ReceiverQuery, draw_again};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterRules, CasterSet, CasterShape, ShadowDraw, ShadowGenerate, ShadowKeys, ShadowMode, ShadowPass};
use crate::render::render_stages::{DrawOverrides, DrawStage, OverrideValue, Read};
use crate::render::screen_postprocess::ScreenPass;
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render_methods::dx9_material::layer_entry;
use crate::render_methods::render_method_submit::MaterialEntry;

const CLASSIC_MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
const CLASSIC_BLURRED: TargetRef = TargetRef::Frame(TargetId::ShadowMapBlur);
const CLASSIC_SCRATCH: TargetRef = TargetRef::Frame(TargetId::Spare0);
const CLASSIC_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Halo2CasterRules;

impl CasterRules for Halo2CasterRules {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        let mut cutout = false;
        material.passes.passes(&mut |entry, _, pass| {
            cutout |= entry == crate::render::render_shadow_pass::SHADOW_GENERATE && pass.fragment.is_some();
        });
        Some(if cutout { CasterShape::Cutout } else { CasterShape::Solid })
    }
}

/// Projected object shadows use the same stand-ins as the shadow maps of
/// lights, but their receiver blend and blur belong to the lightmap pass.
pub struct Halo2Shadows {
    casters: CasterSet,
    blur: ScreenPass,
}

impl Halo2Shadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if cx.level.is_none() {
            super::render_lightmap_shadows_dx9::install(cx, sink);
            return Ok(None);
        }
        let casters = CasterSet::load(cx, sink, &Halo2CasterRules, true);
        super::render_lightmap_shadows_dx9::install(cx, sink);
        let blur = ScreenPass::new("h2 object shadow blur", 1, 4, r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(textureDimensions(input0));
    var color = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        color += rows[i].z * bilinear(input0, uv + rows[i].xy);
    }
    return color;
}
");
        cx.sink.stage(blur.stage());
        Ok(Some(Self { casters, blur }))
    }

    fn candidates(&self, cx: &ViewContext<'_>) -> Vec<(Halo2SuppressionCandidate, ShadowDraw)> {
        let states = cx.world.objects;
        let objects = states.objects();
        let view = &cx.input.view;
        let scale = view.observer_scale;
        let mut found = Vec::new();
        for (object, row) in objects.iter() {
            let state = states.row(object);
            let Some(definition) = objects.definition_of(object) else { continue };
            if !state.shown || !row.casts_shadow || row.parent.is_some()
                || definition.shadow.kind(row.kind, false, state.placed.life, GameId::Halo2) != ShadowKind::Map
            {
                continue;
            }
            let ObjectLight::Halo2(light) = &state.light else { continue };
            let direction = light.lighting.shadow_direction;
            let opacity = light.lighting.shadow_opacity;
            let Some(forward) = unit_above(direction, 1e-6).filter(|_| opacity > 0.0) else { continue };
            let mut family = Vec::new();
            let mut casters = Vec::new();
            for member in objects.family(object) {
                let member_state = states.row(member);
                if member_state.shown {
                    family.push(member_state.sphere);
                }
            }
            self.casters.of_family(states, object, &mut casters);
            casters.retain(|&slot| {
                let caster = cx.world.instance(slot);
                cx.input.shows(cx.world, slot) && cx.visible.is_none_or(|visible| {
                    visible.set.contains(caster_source(caster, slot))
                })
            });
            if casters.is_empty() {
                continue;
            }
            let own = definition.cull_bounds.world(&state.transform);
            let (across, along) = shadow_radii(own.center, forward, own.radius, &family);
            let radius = family.iter().map(|sphere| distance(own.center, sphere.center) + sphere.radius).fold(own.radius, f32::max);
            let cutoff = match definition.distances {
                ObjectDistances::Halo2 { shadow, .. } => shadow,
                _ => f32::INFINITY,
            };
            let fade = object_shadow_fade(cutoff, radius, distance(own.center, view.position) * scale);
            let Some(light) = Halo2LightmapShadow::new(own.center, along, across, forward).filter(|_| fade > 0.0) else { continue };
            let size = view.sphere_pixels(&BoundingSphere { center: own.center, radius });
            let half = light.cutoff * 0.5;
            let bounds = ShadowBox {
                center: plus_scaled(light.center, forward, half),
                forward, left: light.left, up: light.up, extents: [half, across, across],
            };
            found.push((
                Halo2SuppressionCandidate { key: u64::from(object.0), alpha: fade, size, parent: Some(object.0), ..Halo2SuppressionCandidate::default() },
                ShadowDraw {
                    object: Some(object), view: light.camera(HALO2_SHADOW_TARGET_SIDE), side: HALO2_SHADOW_TARGET_SIDE,
                    bounds, slot: 0, alpha: opacity, mode: ShadowMode::Projected, casters,
                },
            ));
        }
        found
    }

    fn blur(&self, side: u32, key: Option<u64>) -> Vec<StageDesc> {
        let pairs = [(StageId::ShadowBlurAcross, CLASSIC_MAP, CLASSIC_SCRATCH), (StageId::ShadowBlurDown, CLASSIC_SCRATCH, CLASSIC_BLURRED)];
        pairs.into_iter().enumerate().map(|(pass, (stage, source, target))| {
            let kernel = halo2_shadow_blur_kernel(pass, side);
            let mut stage = self.blur.draw(stage, &[source], target, &kernel);
            stage.keep = key;
            stage
        }).collect()
    }
}

pub(super) fn caster_source(caster: &crate::render::render_instance::Instance, slot: u32) -> u32 {
    use crate::render::render_picking::Picked;
    match caster.pick.decode() {
        Picked::Other(7, source) if caster.tags.intersects(DrawableTags::SHADOW_CASTER) => source,
        _ => slot,
    }
}

pub(super) fn projected_key(cx: &FrameContext<'_>, draw: &ShadowDraw) -> u64 {
    let mut key = DefaultHasher::new();
    crate::render::render_shadow_pass::map_key(cx.world, &draw.view, draw.side, draw.mode, &draw.casters).hash(&mut key);
    // A level-of-detail choice can change the stand-in's picture without
    // changing any of the world rows from which the caster key was made.
    for &slot in &draw.casters {
        let source = caster_source(cx.world.instance(slot), slot);
        cx.visible.set.parts_of(source).hash(&mut key);
    }
    key.finish()
}

fn apply_projected(cx: &FrameContext<'_>, draw: &ShadowDraw) -> StageDesc {
    let bounds = draw.bounds;
    let [depth, across, height] = bounds.extents;
    let planes = [bounds.forward, bounds.left, bounds.up].into_iter().zip(bounds.extents)
        .flat_map(|(axis, extent)| [axis, scaled(axis, -1.0)].map(|axis| {
            [axis[0], axis[1], axis[2], dot(axis, bounds.center) + extent]
        })).collect::<Vec<_>>();
    let mut again = draw_again(&ReceiverQuery {
        world: cx.world,
        visible: Some(cx.visible),
        sphere: BoundingSphere { center: bounds.center, radius: length([depth, across, height]) },
        planes: planes.as_slice().try_into().ok(),
        want: ReceiverKinds { structure: true, instances: true, objects: true, transparents: false },
    });
    // Implementation 4 is non-self-shadowing.
    again.instances.retain(|&(slot, _)| {
        let Some(owner) = cx.world.instance(slot).object else { return true };
        cx.world.objects.objects().get(owner).is_none_or(|owner| Some(owner.root) != draw.object)
    });
    let forward = bounds.forward;
    let center = plus_scaled(bounds.center, forward, -depth);
    let radius = depth - 0.5 * forward[0].abs().max(forward[1].abs());
    let rows = Halo2LightmapShadow::new(center, radius, across, forward).map_or([[0.0; 4]; 8], |light| light.constants().rows());
    let overrides = DrawOverrides {
        values: vec![
            (None, "u_shadow", OverrideValue::Rows(rows.into())),
            (None, "shadow_fade", OverrideValue::Vec4([draw.alpha * HALO2_SHADOW_DARKENING, 0.0, 0.0, 0.0])),
        ],
        ..DrawOverrides::default()
    };
    let camera_parts = again.instances.iter().filter_map(|&(slot, _)| {
        Some((slot, Arc::clone(cx.visible.set.parts_of(slot)?)))
    }).collect();
    let visible = VisibleSet::new(again.instances, camera_parts);
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        reads: vec![(CLASSIC_BLURRED, Read::Sample)],
        depth_read_only: true,
        view: Some(Arc::new(StageView { view: cx.input.view, visible: Some(visible), viewport: None })),
        ..StageDesc::draw(StageId::ShadowApply, DrawStage {
            entry: layer_entry(Dx9Layer::ShadowApply),
            select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
            parts: Some(again.parts),
            overrides: Some(Arc::new(overrides)),
            ..DrawStage::default()
        })
    }
}

impl FrameFeature<Halo2Game> for Halo2Shadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo2ViewState, out: &mut Halo2View) {
        let (candidates, draws): (Vec<_>, Vec<_>) = self.candidates(cx).into_iter().unzip();
        let strengths = state.light.suppression.shadows(&candidates, cx.time, cx.dt);
        let cap = ShadowRules::HALO2.classic.map_or(8, |rules| rules.casters);
        let mut draws: Vec<ShadowDraw> = draws.into_iter().zip(candidates).zip(strengths).filter_map(|((mut draw, candidate), strength)| {
            draw.alpha = halo2_lightmap_shadow_alpha(candidate.alpha * strength, draw.alpha)?;
            Some(draw)
        }).take(cap).collect();
        state.light.shadows.choose(cx.world, &mut draws);
        out.shadows.draws = draws;
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if cx.input.all_clusters || cx.game.halo2().is_some_and(|view| !view.shadows.draws.is_empty()) {
            for id in [TargetId::ShadowMap, TargetId::ShadowMapBlur, TargetId::Spare0] {
                out.push(TargetDesc::sized(id, CLASSIC_FORMAT, [HALO2_SHADOW_TARGET_SIDE; 2]));
            }
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        let Some(view) = cx.game.halo2() else { return };
        let pass = ShadowPass {
            map: TargetId::ShadowMap,
            format: CLASSIC_FORMAT,
            generate: ShadowGenerate {
                entry: crate::render::render_shadow_pass::SHADOW_GENERATE,
                state: generate_state(),
                clear: ClearValues { color: Some([1.0; 4]), ..ClearValues::default() },
            },
            blur: &|draw| self.blur(draw.side, Some(projected_key(cx, draw))),
            apply: &|draw| apply_projected(cx, draw),
        };
        crate::render::render_shadow_pass::shadow_stages(cx, &pass, &view.shadows.draws, &ShadowKeys::default(), Halo2Slot::Shadows, out);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        // The opening camera may have no projected shadows, or only casters
        // without a baked lighting stream. Warm every caster layout in the
        // all-clusters recipe, independently of the live shadow budget.
        if !cx.visible.set.instances.iter().any(|&(slot, _)| cx.world.instance(slot).tags.intersects(DrawableTags::SHADOW_CASTER)) {
            return;
        }
        out.push(Halo2Slot::Shadows, StageDesc {
            targets: TargetSet { color: vec![CLASSIC_MAP], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some([1.0; 4]), ..ClearValues::default() }),
            ..StageDesc::draw(StageId::ShadowMap, DrawStage {
                entry: crate::render::render_shadow_pass::SHADOW_GENERATE,
                select: Select { tags: DrawableTags::SHADOW_CASTER, pass: PassFilter::All },
                state_override: Some(generate_state()),
                ..DrawStage::default()
            })
        });
        for stage in self.blur(HALO2_SHADOW_TARGET_SIDE, None) {
            out.push(Halo2Slot::Shadows, stage);
        }
        out.push(Halo2Slot::Shadows, StageDesc {
            targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            reads: vec![(CLASSIC_BLURRED, Read::Sample)],
            depth_read_only: true,
            ..StageDesc::draw(StageId::ShadowApply, DrawStage {
                entry: layer_entry(Dx9Layer::ShadowApply),
                select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
                ..DrawStage::default()
            })
        });
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

impl LayerOutput for Halo2Shadows {
    fn rebase(&mut self, _at: SceneBase) {
        // This feature loads over the merged world; the slots are final.
    }
}

/// The generate pass's state: no blend, depth off, every channel written,
/// nothing culled.
pub fn generate_state() -> PassState {
    PassState {
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}
