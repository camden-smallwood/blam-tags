//! Halo CE's projected object shadows (MCC `0x82FDE0`, `0x85CC60`).

use std::sync::Arc;

use blam_sim::objects::object_attachments_halo1::{HALO1_SHADOW_MAP_SIZE, Halo1ShadowMatrix, halo1_level_of_detail_pixels, halo1_shadow_color_sent};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_lightmap_shadows::ShadowBox;
use blam_sim::render::render_view::{MAT4_IDENTITY, View};
use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags::math::real_math::{Aabb, BoundingSphere, dot, plus_scaled};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_halo1::receivers::{CeReceiverKind, CeReceiverMaterial};
use crate::render::render_mesh::{MeshPart, PartKind};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterRules, CasterSet, CasterShape, SHADOW_GENERATE, ShadowDraw, ShadowGenerate, ShadowKeys, ShadowMode, ShadowPass, shadow_stages};
use crate::render::render_stages::{ClearValues, DrawStage, PassFilter, Read, Select, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::render_structure_halo1::{ReceiverGather, ReceiverVolume};
use crate::render::render_structure_halo1::surfaces::SurfaceGeometry;
use crate::render::screen_postprocess::ScreenPass;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render_methods::render_method_submit::MaterialEntry;

const MAP: TargetRef = TargetRef::Frame(TargetId::ShadowMap);
const BLUR: TargetRef = TargetRef::Frame(TargetId::ShadowMapBlur);
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct CeCasterRules;

impl CasterRules for CeCasterRules {
    fn shape(&self, material: &MaterialEntry, part: &MeshPart, _layer: DrawableTags) -> Option<CasterShape> {
        if part.kind != PartKind::Opaque {
            return None;
        }
        let mut cutout = false;
        material.passes.passes(&mut |entry, _, pass| cutout |= entry == SHADOW_GENERATE && pass.fragment.is_some());
        Some(if cutout { CasterShape::Cutout } else { CasterShape::Solid })
    }
}

pub struct Halo1Shadows {
    walls: Arc<SurfaceGeometry>,
    casters: CasterSet,
    blur: ScreenPass,
}

impl Halo1Shadows {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, walls: Option<&Arc<SurfaceGeometry>>) -> Result<Option<Self>, LoadError> {
        let Some(walls) = walls else { return Ok(None) };
        let walls = Arc::clone(walls);
        let casters = CasterSet::load(cx, sink, &CeCasterRules, false);
        let blur = ScreenPass::new("ce shadow blur", 1, 0, BLUR_WGSL);
        cx.sink.stage(blur.stage());
        Ok(Some(Self { walls, casters, blur }))
    }

    pub fn falling(&self, cx: &ViewContext<'_>, keys: &mut ShadowKeys) -> Vec<ShadowDraw> {
        let states = cx.world.objects;
        let view = &cx.input.view;
        let mut draws = Vec::new();
        for (object, row) in states.objects().iter() {
            let state = states.row(object);
            let ObjectLight::Halo1(light) = &state.light else { continue };
            let (center, radius) = light.sphere;
            if !light.casts_shadow || (!state.shown && row.parent.is_none()) || !radius.is_finite() || radius <= 0.0 {
                continue;
            }
            let mut casters = self.casters.of_object(object).to_vec();
            casters.retain(|&slot| {
                cx.input.shows(cx.world, slot) && cx.visible.is_none_or(|visible| {
                    visible.set.contains(super::render_lightmap_shadows_halo2::caster_source(cx.world.instance(slot), slot))
                })
            });
            if casters.is_empty() {
                continue;
            }
            let matrix = Halo1ShadowMatrix::new(center, radius, light.lighting.shadow_vector);
            let fade = shadow_fade(caster_pixels(&matrix, view), light.lighting.shadow_color);
            if fade <= 0.0 {
                continue;
            }
            let bounds = ShadowBox {
                center: plus_scaled(center, matrix.up, 1.75 * radius),
                forward: matrix.up, left: matrix.forward, up: matrix.left,
                extents: [2.25 * radius, radius, radius],
            };
            draws.push(ShadowDraw {
                object: Some(object), slot: 0, view: camera(&matrix), side: HALO1_SHADOW_MAP_SIZE,
                bounds, alpha: fade, mode: ShadowMode::Projected, casters,
            });
        }
        keys.choose(cx.world, &mut draws);
        draws
    }
}

fn camera(matrix: &Halo1ShadowMatrix) -> View {
    let rows = matrix.map_constants();
    View {
        view: MAT4_IDENTITY,
        projection: std::array::from_fn(|column| std::array::from_fn(|row| rows[row][column])),
        position: matrix.position, forward: matrix.up, size: [HALO1_SHADOW_MAP_SIZE; 2],
        ..View::default()
    }
}

/// How many pixels drive the size fade (`0x82F700`).
fn caster_pixels(matrix: &Halo1ShadowMatrix, view: &View) -> f32 {
    let delta = std::array::from_fn(|axis| matrix.position[axis] - view.position[axis]);
    halo1_level_of_detail_pixels(matrix.radius, dot(delta, view.forward), view.projection[1][1], view.size[1] as f32)
}

fn shadow_fade(pixels: f32, color: [f32; 3]) -> f32 {
    let dark = 1.0 - rgb_brightness_halo1(color);
    ((pixels - 30.0) / 15.0).clamp(0.0, 1.0) * ((dark - 0.19) / 0.11).clamp(0.0, 1.0)
}

fn shadow_volume(matrix: &Halo1ShadowMatrix) -> ReceiverVolume {
    // Tag Test 0x830720 → 0x894360: the sphere for BSP splits and
    // cluster discovery is independent of the oriented receiver box.
    let axes = [matrix.up, matrix.forward, matrix.left];
    let r = matrix.radius;
    let lateral = |k: usize| matrix.forward[k].abs() + matrix.left[k].abs();
    let low = |k: usize| -0.5 * matrix.up[k];
    let high = |k: usize| 4.0 * matrix.up[k];
    let planes = std::array::from_fn(|index| {
        let axis = index / 2;
        // Negate native's inward planes for the outward-plane test.
        let n = axes[axis].map(|value| if index % 2 == 0 { -value } else { value });
        let offset = [0.5, 4.0, 1.0, 1.0, 1.0, 1.0][index] * r;
        let d = (0..3).map(|k| n[k] * matrix.position[k]).sum::<f32>() + offset;
        [n[0], n[1], n[2], d]
    });
    ReceiverVolume {
        sphere: BoundingSphere { center: matrix.position, radius: 4.0 * r },
        bounds: Aabb {
            min: std::array::from_fn(|k| {
                let along = if k == 2 { high(k) } else { low(k).min(high(k)) };
                matrix.position[k] + r * (along - lateral(k))
            }),
            max: std::array::from_fn(|k| {
                let along = if k == 2 { low(k) } else { low(k).max(high(k)) };
                matrix.position[k] + r * (along + lateral(k))
            }),
        },
        planes: Some(planes),
    }
}

impl FrameFeature<Halo1Game> for Halo1Shadows {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo1ViewState, out: &mut Halo1View) {
        out.shadows.draws = self.falling(cx, &mut state.light.shadows);
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if cx.game.halo1().is_some_and(|view| !view.shadows.draws.is_empty()) {
            for id in [TargetId::ShadowMap, TargetId::ShadowMapBlur] {
                out.push(TargetDesc::sized(id, FORMAT, [HALO1_SHADOW_MAP_SIZE; 2]));
            }
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(view) = cx.game.halo1() else { return };
        let apply = |draw: &ShadowDraw| {
            let bounds = draw.bounds;
            let matrix = Halo1ShadowMatrix {
                position: draw.view.position, radius: bounds.extents[1],
                up: bounds.forward, forward: bounds.left, left: bounds.up,
            };
            let color = draw.object.and_then(|object| match &cx.world.objects.row(object).light {
                ObjectLight::Halo1(light) => Some(light.lighting.shadow_color),
                _ => None,
            }).unwrap_or([1.0; 3]);
            let [r, g, b] = halo1_shadow_color_sent(color, draw.alpha);
            let material = CeReceiverMaterial { kind: CeReceiverKind::Shadow, spot: false };
            let overrides = material.draw(matrix.receiver_constants(), [1.0 - r, 1.0 - g, 1.0 - b, 1.0], None);
            let indices = self.walls.receivers(&shadow_volume(&matrix), view.surfaces.as_deref(), &mut ReceiverGather::default()).indices;
            StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                // The receiver entry always samples the blurred map at s0.
                // The draw plan cannot infer reads from multi-entry materials.
                reads: vec![(BLUR, Read::Sample)],
                depth_read_only: true,
                ..StageDesc::draw(StageId::ShadowApply, DrawStage {
                    entry: material.entry(),
                    select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
                    indices: Some(indices), overrides: Some(Arc::new(overrides)), ..DrawStage::default()
                })
            }
        };
        let pass = ShadowPass {
            map: TargetId::ShadowMap, format: FORMAT,
            generate: ShadowGenerate {
                entry: SHADOW_GENERATE,
                state: PassState {
                    depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::Always), cull: CullKey::NONE, ..PassState::opaque()
                },
                clear: ClearValues { color: Some([0.0; 4]), ..ClearValues::default() },
            },
            blur: &|draw| {
                let mut blur = self.blur.draw(StageId::ShadowBlurAcross, &[MAP], BLUR, &[]);
                blur.keep = Some(super::render_lightmap_shadows_halo2::projected_key(cx, draw));
                vec![blur]
            },
            apply: &apply,
        };
        shadow_stages(cx, &pass, &view.shadows.draws, &ShadowKeys::default(), Halo1Slot::Shadows, out);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}

impl LayerOutput for Halo1Shadows {
    fn rebase(&mut self, _at: SceneBase) {}
}

const BLUR_WGSL: &str = r"
fn texel(p: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(input0));
    if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y) {
        return 0.0;
    }
    return textureLoad(input0, p, 0).b;
}

fn tap(p: vec2<i32>, o: vec2<i32>) -> f32 {
    // The block from p + min(o, 0) to p + max(o, 0).
    let a = p + min(o, vec2<i32>(0));
    return (texel(a) + texel(a + vec2<i32>(1, 0)) + texel(a + vec2<i32>(0, 1)) + texel(a + vec2<i32>(1, 1))) * 0.25;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let t0 = tap(p, vec2<i32>(-1, -1));
    let t1 = tap(p, vec2<i32>(1, 1));
    let t2 = tap(p, vec2<i32>(-1, 1));
    let t3 = tap(p, vec2<i32>(1, -1));
    let rgb = (t2 + t3) * 0.25 + (t0 + t1) * 0.25;
    return vec4<f32>(rgb, rgb, rgb, (t0 + t1) * 0.5);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_fade_by_projected_size_and_baked_darkness() {
        assert_eq!(shadow_fade(30.0, [0.0; 3]), 0.0);
        assert_eq!(shadow_fade(37.5, [0.0; 3]), 0.5);
        assert_eq!(shadow_fade(45.0, [0.85; 3]), 0.0);
        assert_eq!(shadow_fade(45.0, [0.0; 3]), 1.0);
    }
}
