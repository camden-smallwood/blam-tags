//! Halo 2's dynamic lights in a level (W9d): the scenario's `light volumes`
//! and the `light` attachments of placed objects (the engine's
//! `object_attachments_halo2`), drawn on what they reach by `render_lights`
//! (`render_scene` step 9, right after self-illumination).
//!
//! The game (MCC `halo2_tag_test.exe`, M addresses):
//!
//! - **Which lights** (`sub_6BBFE0`): on (`sub_8ED2A0`: size above 0, a
//!   colour not black), not first-person only, in a cluster.
//! - **What they reach** (`render_lights` M `0x6BB660`): per light its own
//!   visibility collection (1) of sections, structure clusters, instances
//!   and objects, each also in the camera's collection. Here: the
//!   structure copies and objects whose bounds meet the light's sphere,
//!   each drawn again as a receiver instance. Receivers carry the rig's
//!   `LIGHT_VOLUME` tag, which the frame's cull never keeps (`cull` skips
//!   [`DrawableTags::RIG`]), so the light stage names its own per view
//!   ([`receivers_in_view`]): those of lights whose sphere meets the view's
//!   frustum, each itself in the frustum. `[deviation]` the camera's portal
//!   walk does not reach the frame builder, so a receiver behind a closed
//!   portal is drawn too; the pass's depth test (equal, against the
//!   lightmap stage's depths over the same vertices) keeps it off every
//!   pixel its source does not own.
//! - **How** (`rasterizer_render_light` M `0x6B9840`): render layer 14
//!   (`lightaccum albedo`, into the texaccum target), then 12 (`lightaccum
//!   diffuse`, the template's `diffuse` layer of the light's `diffuse
//!   contrast`, a sphere's implementation 1). Layer 13 (specular) never
//!   draws for a sphere outside a cinematic: `rasterizer_light_begin` (M
//!   `0x947870`) zeroes the specular colour, and the layer needs it above
//!   0.01. The pass reads the light's position and radius (the stage's
//!   `to_light × −0.5/radius + 0.5` into `LIGHT falloff`, texture extern 9:
//!   `globals.rasterizer data.distance attenuation`, M `0x917510` case 9)
//!   and `LIGHT diffuse color` (the colour × brightness).
//!
//! Every light's albedo passes go in one `h2 light albedo (lights)` stage
//! (layer 14, template layer `light albedo`, into the texaccum target; G-H2)
//! and every light's diffuse passes in the `h2 light diffuse` stage right
//! after it: the albedo a surface writes does not depend on the light, and
//! the diffuse passes add (their own blend), so the game's per-light order
//! (albedo, diffuse, next light) gives the same targets. Of the kit's
//! templates only `tex_bump_one_change_color` has a `light albedo` layer.
//! - **Effects' lights** (H2-FX-AUDIT, the engine's
//!   `lights_halo2::H2LevelEffectLight`): the
//!   started effects' `light` parts on created objects, lit per draw at the
//!   level's clock; a receiver is any surface its largest sphere meets.
//!
//! Not composed (labelled): frustum lights (their gel passes, layer 12
//! implementation 3), the light shadows (layers 10 and 11), and the light's
//! own projected-size cut (`render_lights` drops
//! a light whose projected size is at most 0.07: not applied).

use std::sync::Arc;

use crate::render_methods::render_method_submit_halo2::TEXACCUM_TARGET;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use blam_sim::render::render_view::View;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;
use crate::rasterizer::rasterizer_shader_include::fill;
use crate::render_methods::render_method_submit_dx9::Dx9Compare;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_method_submit_dx9::PASS_GLSL_VERSION;
use crate::render::render_lightmap_shadows_dx9::shadow_pass;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;

/// The diffuse light layer's entry and stage.
pub const LIGHT_DIFFUSE: EntryName = EntryName("h2 light diffuse");
pub const LIGHT_STAGE: &str = "h2 light diffuse";
/// Each light's albedo layer (render layer 14): entry and stage (G-H2).
pub const LIGHT_ALBEDO: EntryName = EntryName("h2 light albedo (lights)");
pub const LIGHT_ALBEDO_STAGE: &str = "h2 light albedo (lights)";
/// The receivers: drawn only by the light stage.
pub const LIGHT_RECEIVER: DrawableTags = DrawableTags::LIGHT_VOLUME;

/// The `LIGHT falloff` volume's sampler: clamped, bilinear `[inferred: the
/// stage's sampler state was not read]`; past the radius the coordinate
/// leaves 0..1 and reads the volume's edge.
pub fn falloff_sampler() -> SamplerState {
    SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] }
}

/// One receiver instance: the light it draws (an index into the level's
/// lights), its placed sphere and its source's fade.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2LightReceiver {
    pub instance: u32,
    pub light: usize,
    pub sphere: BoundingSphere,
    pub fade: FadeRange,
}

/// The receivers `view` draws, with their fade: those whose light's sphere
/// (`lights[receiver.light]`) meets the view's frustum and which are in it
/// themselves, faded as the cull fades their source (module doc).
pub fn receivers_in_view(lights: &[BoundingSphere], receivers: &[H2LightReceiver], view: &View) -> Vec<(u32, f32)> {
    let frustum = view.frustum();
    let seen = |sphere: &BoundingSphere| sphere_test(&frustum, sphere) != SphereTest::Outside;
    let lit: Vec<bool> = lights.iter().map(seen).collect();
    receivers
        .iter()
        .filter(|r| lit.get(r.light).copied().unwrap_or(false) && seen(&r.sphere))
        .map(|r| (r.instance, r.fade.alpha(view, &r.sphere)))
        .filter(|(_, alpha)| *alpha > 0.0)
        .collect()
}

/// `render_lights` (step 9): right after the self-illumination stage (step
/// 8), the `h2 light albedo (lights)` stage (layer 14 into the texaccum
/// target) then the `h2 light diffuse` stage, both drawing `visible` (the
/// receivers this view draws, [`receivers_in_view`]) seen from `view`: their
/// light parts, opaque, back to front. The stages name their instances
/// themselves, because the frame's culled set never holds a receiver
/// (module doc). `false` when the frame has no self-illumination stage (no
/// world) or the level has no receiver (`visible` `None`).
pub fn light_stage_at(frame: &mut FrameDesc, view: View, visible: Option<Vec<(u32, f32)>>) -> bool {
    let Some(at) = frame.stages.iter().position(|stage| stage.name == "h2 self-illumination") else { return false };
    let Some(instances) = visible else { return false };
    let own = Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: None }));
    frame.stages.insert(at + 1, StageDesc {
        name: LIGHT_ALBEDO_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TEXACCUM_TARGET], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: LIGHT_RECEIVER, pass: PassFilter::Opaque },
        entry: LIGHT_ALBEDO,
        order: DrawOrder::BackToFront,
        view: own.clone(),
        ..StageDesc::default()
    });
    frame.stages.insert(at + 2, StageDesc {
        name: LIGHT_STAGE,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: LIGHT_RECEIVER, pass: PassFilter::Opaque },
        entry: LIGHT_DIFFUSE,
        order: DrawOrder::BackToFront,
        view: own,
        ..StageDesc::default()
    });
    true
}

// Halo 2's gel mask pass (from h2/gel_mask): a frustum light's gel alpha
// laid into the target before the light's pass.

/// The gel mask a frustum light with a gel draws first: the gel's alpha into
/// the target's, where the lit pass is.
pub fn gel_mask_pass() -> (Dx9Layer, Dx9DrawPass) {
    (
        Dx9Layer::GelMask,
        Dx9DrawPass {
            channels: [false, false, false, true],
            ..shadow_pass(
                Dx9VertexStage::LightGel,
                fill(
                    include_str!("shaders/gel_mask.frag"),
                    &[("version", &PASS_GLSL_VERSION)],
                ),
                Dx9Compare::Equal,
                false,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The albedo stage goes right after self-illumination, into the
    /// texaccum target, and the diffuse stage right after it, both naming
    /// the receivers they were given; the control: with no receiver nothing
    /// is staged.
    #[test]
    fn the_light_stage_follows_self_illumination() {
        use crate::render::views::render_player_view_halo2::H2LevelOptions;
        use crate::render::views::render_player_view_halo2::h2_level_frame;
        use crate::render::views::render_player_view_halo2::z_target_stage;
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([64, 64]);
        let options = H2LevelOptions { world: true, ..H2LevelOptions::default() };
        let mut frame = h2_level_frame(&view, 0, [0.0; 3], options, z_target_stage(0.01, 1024.0, 0.01));
        let selfillum = frame.stages.iter().position(|s| s.name == "h2 self-illumination").expect("self-illumination");
        assert!(light_stage_at(&mut frame, view, Some(vec![(7, 1.0)])));
        let albedo = &frame.stages[selfillum + 1];
        assert_eq!((albedo.name, albedo.entry, albedo.targets.color.as_slice()), (LIGHT_ALBEDO_STAGE, LIGHT_ALBEDO, &[TEXACCUM_TARGET][..]));
        let named = albedo.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.clone());
        assert_eq!(named, Some(vec![(7, 1.0)]));
        let stage = &frame.stages[selfillum + 2];
        assert_eq!(stage.name, LIGHT_STAGE);
        assert_eq!(stage.select.tags, LIGHT_RECEIVER);
        let named = stage.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.clone());
        assert_eq!(named, Some(vec![(7, 1.0)]), "the stage names its receivers (the cull never keeps one)");
        let mut empty = h2_level_frame(&view, 0, [0.0; 3], options, z_target_stage(0.01, 1024.0, 0.01));
        assert!(!light_stage_at(&mut empty, view, None));
        assert!(!empty.stages.iter().any(|s| s.name == LIGHT_STAGE || s.name == LIGHT_ALBEDO_STAGE));
    }

    /// A receiver in view of a light in view is drawn; the controls: one
    /// behind the camera, and one in view whose light is behind it, are not.
    #[test]
    fn receivers_in_view_need_their_light_in_view() {
        // The default free camera looks along +x.
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([64, 64]);
        let at = |x: f32| BoundingSphere { center: [x, 0.0, 0.0], radius: 1.0 };
        let lights = [at(10.0), at(-10.0)];
        let receiver = |instance, light, x| H2LightReceiver { instance, light, sphere: at(x), fade: FadeRange::default() };
        let receivers = [receiver(1, 0, 10.0), receiver(2, 0, -10.0), receiver(3, 1, 10.0)];
        assert_eq!(receivers_in_view(&lights, &receivers, &view), vec![(1, 1.0)]);
    }
}
