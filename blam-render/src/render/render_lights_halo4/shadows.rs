//! The shadow maps of Halo 4's and Halo 2 Anniversary's screen lights: a
//! shadowed spot draws the depth of its casters into a map, and its pixel
//! shader (explicit 187 with the technique's shadow bit) darkens what the map
//! hides.
//!
//! # Which lights (`MidnightLightParfait::RenderSpotlight` M `0x1408DEFC0`)
//!
//! A spot whose definition says `Shadows`, on the screen and artistic: a point
//! light's `Shadows` is cleared as its tag loads, and the physically correct
//! shader (204) reads no map in any of its techniques. No forward spot of
//! either kit has one.
//!
//! # The shadow camera (`sub_1408E0490` M)
//!
//! [`H4ShadowFrame`] has it: the light's own axes, a perspective of its outer
//! cone, near a hundredth of its reach unless the definition has a `shadow
//! near`. Its depth runs from 0 at the light to 1, unlike the frame's.
//!
//! # The map (`RenderShadow` M `0x1408DED10`)
//!
//! Lamp by lamp, each just before its light: cleared to 1, less-equal, no
//! color. The bias is `DynamicLightShadowBias` plus the definition's `Shadow
//! Bias Offset` with a slope of 1.414. The casters are drawn by their own
//! shadow pass, holes and all, with both faces.
//!
//! What casts comes from the light's own visibility collection (Sapien
//! `0x140C5CA20`), never cut by the camera: the structure and its instances,
//! and of the objects, unless the definition says `Ignore Dynamic Objects`,
//! those with a dynamic shadow (types 1 and 2: Halo 4 Sapien `0x140B47310`,
//! Halo 2 Anniversary `0x140B4BA10`). Crates, weapons and scenery have none.
//!
//! The light-instance mesh of the `Lbsp` (`Dynamic Light Shadow Geometry`) is
//! empty in every level of both kits.
//!
//! # The lookup (`RenderSSLightInternal` M `0x1408DE5C0`, `gobo_specular.fx`)
//!
//! `ps_screen_space_light_constants[10..13]` are [`lookup_rows`], `[13].xy` the
//! projection's `(m22, m32)`. The pixel shader takes `r = rows · (light →
//! pixel)`, reads the map at `(r.y, r.x) / r.z` and the depth `−m22 + m32 /
//! r.z` through `midgraph_poisson_shadow_8tap`: eight taps, turned per pixel,
//! each `step(depth, map)`. The taps (`poisson_taps`) are `sub_14090BE60`'s
//! mode 1 scaled by `DynamicLightShadowFilterSize` over the map's side.

use blam_sim::objects::object_definitions::ShadowKind;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_lightmap_shadows::ShadowBox;
use blam_sim::render::render_lights_halo4::{H4ShadowFrame, lookup_rows};
use blam_sim::render::render_view::View;
use blam_sim::structures::structure_lighting_info_halo4::Halo4DynamicLight;
use blam_tags::math::real_math::{BoundingSphere, Plane, SphereTest, plus_scaled, sphere_test};

use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, DepthBiasKey, PassState};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, StageList, StepContext, ViewContext};
use crate::render::render_lights_screen::object_shows;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_shadow_pass::{CasterSet, SHADOW_GENERATE, ShadowDraw, ShadowFilter, ShadowGenerate, ShadowKeys, ShadowMode, ShadowPass, shadow_stages};
use crate::render::render_stages::{ClearValues, StageDesc, TargetDesc};
use crate::render::shadow_rules::LampShadowRules;
use crate::render::views::game_views::Halo4Game;

const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// `DynamicLightShadowFilterSize` (M `0x1424A1EFC`), in texels.
const FILTER_SIZE: f32 = 1.5;
/// The eight taps of `sub_14090BE60`'s mode 1 (`Src_0` M `0x141B88FE0`, then
/// `0x141B88F70`, `…FC0`, `…EA0`, `…FF0`, `…F30`, `…EC0`, `…EE0`).
pub(crate) const POISSON_TAPS: [[f32; 2]; 8] = [
    [0.108_055_6, -0.712_468_5],
    [-0.438_191_4, -0.127_536_4],
    [0.745_647, -0.540_629],
    [0.204_579, 0.098_870_38],
    [-0.649_062_2, -0.716_312_5],
    [0.108_727_8, 0.795_983],
    [0.876_915_4, 0.297_595_4],
    [-0.788_037, 0.452_374_5],
];
/// `MAX_TAPS` of `shadow_apply_poisson_registers.fxh`.
const MAX_TAPS: usize = 12;

/// `ps_midgraph_poisson_shadow_taps` for a map of `side` texels: `(s·x, s·y,
/// s·x, −s·y)`, the last four empty.
pub(super) fn poisson_taps(side: u32) -> [[f32; 4]; MAX_TAPS] {
    let [s, ..] = poisson_info(side);
    let mut taps = [[0.0; 4]; MAX_TAPS];
    for (tap, [x, y]) in taps.iter_mut().zip(POISSON_TAPS) {
        *tap = [s * x, s * y, s * x, -s * y];
    }
    taps
}

/// Scale in texels and the other lanes of `sub_14090BE60`'s mode 1.
pub(super) fn poisson_info(side: u32) -> [f32; 4] {
    [FILTER_SIZE / side.max(1) as f32, 0.0, 3.0, 0.0]
}

/// One light's map: what it is drawn with, and how its shader finds a place in
/// it.
#[derive(Debug, Clone)]
pub(super) struct LampShadow {
    view: View,
    /// What reaches into the map, in front of the light and up to its far
    /// plane.
    planes: Vec<Plane>,
    bounds: ShadowBox,
    side: u32,
    /// `[10..13]` of the light's rows.
    rows: [[f32; 4]; 3],
    /// `[13].xy`.
    projection: [f32; 2],
    objects: bool,
}

impl LampShadow {
    /// `aspect`: of the light's gobo
    /// ([`gobo_aspect`](blam_sim::render::render_lights_halo4::gobo_aspect)).
    /// `None`: the light casts none, or its frame has no width or depth.
    pub fn of(light: &Halo4DynamicLight, aspect: f32, rules: &LampShadowRules) -> Option<Self> {
        let definition = &light.definition;
        if !definition.shadows {
            return None;
        }
        let frame = H4ShadowFrame::of(light, aspect, rules.side)?;
        let across = frame.far * (definition.outer_cone.to_radians() * 0.5).tan();
        let [x, y, z] = frame.axes;
        let forward = z.map(|c| -c);
        Some(Self {
            view: frame.generate_view(rules.bias + definition.shadow_bias),
            planes: frame.frustum(),
            bounds: ShadowBox {
                forward,
                left: x.map(|c| -c),
                up: y,
                center: plus_scaled(frame.eye, forward, 0.5 * frame.far),
                extents: [0.5 * frame.far, across, across],
            },
            side: rules.side,
            rows: lookup_rows(light),
            projection: frame.light_projection(),
            objects: !definition.ignore_dynamic_objects,
        })
    }

    /// Its part of `ps_screen_space_light_constants`.
    pub fn lay(&self, constants: &mut [[f32; 4]; 14]) {
        constants[10..13].copy_from_slice(&self.rows);
        constants[13][..2].copy_from_slice(&self.projection);
    }
}

/// Objects of a view that lamps may draw.
pub(super) type CastingObjects = Vec<(ObjectIndex, BoundingSphere)>;

/// The maps of a world's screen lights.
pub struct H4LampShadows {
    rules: LampShadowRules,
    /// `None`: nothing casts, and no light has a map.
    casters: Option<CasterSet>,
}

impl H4LampShadows {
    pub(super) fn new(rules: LampShadowRules) -> Self {
        Self { rules, casters: None }
    }

    pub(super) fn rules(&self) -> &LampShadowRules {
        &self.rules
    }

    pub(super) fn set_casters(&mut self, casters: CasterSet) {
        self.casters = Some(casters);
    }

    pub(super) fn target(&self) -> TargetDesc {
        TargetDesc::sized(TargetId::LightShadowMap, MAP_FORMAT, [self.rules.side; 2])
    }

    /// Every object that casts into a lamp's map, wherever it is. Each goes by
    /// its own type, also one that hangs on another (`0x140BD48B0` asks for no
    /// parent).
    pub(super) fn objects(&self, cx: &ViewContext<'_>) -> CastingObjects {
        let states = cx.world.objects;
        let objects = states.objects();
        let casts = |index: ObjectIndex, kind| {
            let life = states.row(index).placed.life;
            objects.definition_of(index).is_some_and(|definition| match definition.shadow.kind(kind, false, life, objects.game) {
                ShadowKind::Map | ShadowKind::Lightmap => true,
                ShadowKind::None | ShadowKind::Volume | ShadowKind::Blob => false,
            })
        };
        let shown = objects.iter().filter(|(index, _)| object_shows(cx, *index));
        shown.filter(|(index, object)| casts(*index, object.kind)).map(|(index, _)| (index, states.row(index).sphere)).collect()
    }

    /// Whether a light can have a map at all.
    pub(super) fn has_casters(&self) -> bool {
        self.casters.is_some()
    }

    /// The map of `lamp` in this view, in no slot yet. `None` where nothing
    /// casts: a map without a caster darkens nothing.
    pub(super) fn draw(&self, lamp: &LampShadow, objects: &[(ObjectIndex, BoundingSphere)]) -> Option<ShadowDraw> {
        let set = self.casters.as_ref()?;
        let mut casters = Vec::new();
        set.of_structure(&lamp.planes, &mut casters);
        if lamp.objects {
            let reached = objects.iter().filter(|(_, sphere)| sphere_test(&lamp.planes, sphere) != SphereTest::Outside);
            casters.extend(reached.flat_map(|(object, _)| set.of_object(*object)));
        }
        (!casters.is_empty()).then_some(ShadowDraw {
            object: None,
            slot: 0,
            view: lamp.view,
            side: lamp.side,
            bounds: lamp.bounds,
            alpha: 1.0,
            mode: ShadowMode::Compare(ShadowFilter::Point),
            casters,
        })
    }

    /// Each map of `draws` and then `light`, the light that reads it.
    pub(super) fn stages(&self, cx: &FrameContext<'_>, draws: &[ShadowDraw], slot: Halo4Slot, light: &dyn Fn(&ShadowDraw) -> StageDesc, out: &mut StageList<Halo4Game>) {
        let state = PassState {
            depth_write: true,
            depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
            cull: CullKey::NONE,
            bias: DepthBiasKey::new(0, self.rules.slope),
            write_mask: [0; 4],
            ..PassState::default()
        };
        let pass = ShadowPass {
            map: TargetId::LightShadowMap,
            format: MAP_FORMAT,
            generate: ShadowGenerate { entry: SHADOW_GENERATE, state: Some(state), clear: ClearValues { depth: Some(1.0), ..ClearValues::default() } },
            blur: &|_| Vec::new(),
            apply: light,
        };
        // The graph retains the map by what it holds, rather than by its
        // position in the current light list.
        shadow_stages(cx, &pass, draws, &ShadowKeys::default(), slot, out);
    }

    pub(super) fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        if let Some(casters) = &mut self.casters {
            casters.edited(cx.world.instances, edit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structure_lighting_info_halo4::{Halo4LightDefinition, Halo4LightType};

    use crate::render::shadow_rules::ShadowRules;

    fn spot(shadows: bool) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 0,
            position: [10.0, 0.0, 5.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            light_type: Halo4LightType::Spot,
            definition: Halo4LightDefinition { artistic: true, attenuation_start: 1.0, attenuation_end: 20.0, outer_cone: 70.0, inner_cone: 40.0, shadows, screenspace: true, ..Default::default() },
            colour: [1.0, 1.0, 1.0],
            screen_space: true,
        }
    }

    /// The taps: scaled by 1.5 / 512 and laid out so the shader's dots turn
    /// them by the per-pixel angle (`x' = c·x − s·y`, `y' = s·x + c·y`).
    #[test]
    fn poisson_taps_turn_as_the_shader_reads_them() {
        let taps = poisson_taps(512);
        let scale = 1.5 / 512.0;
        let (c, s) = (0.6f32, 0.8f32);
        for (tap, [x, y]) in taps.iter().zip(POISSON_TAPS) {
            let turned = [c * tap[0] + s * tap[3], s * tap[0] + c * tap[1]];
            assert!((turned[0] - scale * (c * x - s * y)).abs() < 1e-7 && (turned[1] - scale * (s * x + c * y)).abs() < 1e-7);
        }
        assert!(taps[8..].iter().all(|tap| *tap == [0.0; 4]));
    }

    /// The map takes what stands in the cone and nothing above the lamp, and a
    /// definition without `Shadows` has none.
    #[test]
    fn a_map_holds_what_the_lamp_reaches() {
        let rules = ShadowRules::HALO4.lamp.expect("Halo 4's lamps cast shadows");
        assert!(LampShadow::of(&spot(false), 1.0, &rules).is_none());
        let lamp = LampShadow::of(&spot(true), 1.0, &rules).expect("a shadowed spot");
        let reaches = |z: f32| sphere_test(&lamp.planes, &BoundingSphere { center: [10.0, 0.0, z], radius: 0.5 }) != SphereTest::Outside;
        assert!(reaches(0.0) && !reaches(9.0) && !reaches(-20.0));
        assert!(lamp.objects);
        let mut constants = [[0.0; 4]; 14];
        constants[13] = [5.0, 5.0, 1.0, 0.3];
        lamp.lay(&mut constants);
        assert_eq!((constants[10..13].to_vec(), constants[13]), (lamp.rows.to_vec(), [lamp.projection[0], lamp.projection[1], 1.0, 0.3]));
    }
}
