//! Halo 3's and ODST's part of a level's loading card
//! (`render_view_present::warm_frame`): the passes that another cluster,
//! another place of the camera or a toggle turns on, which the camera's own
//! frame need not have.

use std::collections::HashSet;

use blam_sim::render::camera_fx_settings::{CameraFxValues, ScreenFx, SsaoConsole, camera_fx_values};
use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer_stipple_halo3::clear_under_shadow_volumes;
use crate::render::render_distortions::{DistortionResolution, DistortionTargets, apply_stages, distortion_target, half_distortion_stage};
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, TargetRef};
use crate::render::render_structure::Halo3Part;
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess::PostChainOf as _;
use crate::render::vision_mode_odst::insert_visr;

use super::render_player_view::{CameraFxSources, SCENE_COPY, STATIC_LIGHTING, halo3_frame};
use super::render_player_view_odst::{OdstFrameExtras, odst_frame};

impl Halo3Part {
    /// Add to `frame`, the loading card's copy of the camera's, what the
    /// level can draw beside it. The scene's own materials come from the
    /// card's visible set; these are the passes with lists of their own. A
    /// debug color's frame has none of them.
    pub(crate) fn preload_stages(&self, frame: &mut FrameDesc, scene: &Scene, view: &View) {
        if !frame.stages.iter().any(|stage| stage.entry == STATIC_LIGHTING) {
            return;
        }
        let effects = self.frame.effects.as_deref();
        let choices = PostChoices {
            fx: &self.state.camera_fx,
            console: self.state.ssao_console,
            odst: self.odst.is_some(),
            screen_effects: effects.is_some_and(|effects| effects.screen.is_some()),
        };
        choices.add_passes(frame, view);
        if let Some(rig) = &self.rig
            && frame.targets.len() > rig.rig.targets.base as usize
        {
            frame.stages.extend(rig.rig.warm_stages(scene, rig.base, view));
            if self.odst.is_none() {
                clear_under_shadow_volumes(frame);
            }
        }
        // The camera's frame bends the picture by its own setting's weather.
        if let Some(effects) = effects.filter(|effects| effects.counts.distortions > 0)
            && let Some(distortion) = frame.target_named(distortion_target().name)
        {
            let instances = scene.one_per_material(effects.instances(), |_| ()).into_iter().map(|index| (index, 1.0)).collect();
            frame.stages.push(half_distortion_stage(distortion, view, Some(VisibleSet { instances, objects: Vec::new() })));
            let targets = DistortionTargets { color: TargetRef::Hdr, copy: SCENE_COPY, distortion };
            frame.stages.extend(apply_stages(&targets, DistortionResolution::Half));
        }
        if let Some(odst) = &self.odst
            && !odst.visr_shown()
            && let Some(visr) = &odst.visr
        {
            insert_visr(frame, view, visr);
        }
    }
}

/// What picks a level's post chain.
struct PostChoices<'a> {
    fx: &'a CameraFxSources,
    console: SsaoConsole,
    odst: bool,
    /// The level has area screen effects, which color the composite.
    screen_effects: bool,
}

impl PostChoices<'_> {
    /// The camera fx whose post chains differ in their passes or shaders:
    /// each cluster's palette entry or none, Halo 3's own post off (the
    /// view's toggle; ODST's engine never has it), and inside a screen
    /// effect. Their other values are constants.
    fn values(&self, view: &View) -> Vec<CameraFxValues> {
        let entries = self.fx.palette.iter().map(|(entry, layer)| (Some(entry), layer.as_ref()));
        let mut all = Vec::new();
        for (entry, layer) in std::iter::once((None, None)).chain(entries) {
            let mut values = camera_fx_values(layer, self.fx.scenario.as_ref(), self.fx.default.as_ref(), entry);
            values.ssao_console = self.console;
            let values = values.with_view(view);
            if !self.odst {
                all.push(values);
            }
            all.push(values.without_halo3_post());
        }
        if self.screen_effects {
            // Any color at all: the composite reads it from its constants.
            let screen = ScreenFx { contrast: 2.0, ..ScreenFx::default() };
            let colored: Vec<_> = all.iter().map(|&values| CameraFxValues { screen, ..values }).collect();
            all.extend(colored);
        }
        let mut seen = HashSet::new();
        all.retain(|values| seen.insert((values.runs_ssao(), values.runs_lightshafts(), values.grading.enabled, values.screen.colours())));
        all
    }

    /// The level's frame under `values`, no layer in it.
    fn frame(&self, values: &CameraFxValues) -> FrameDesc {
        let post = values.post_chain();
        if self.odst {
            odst_frame(&post, &[], &[], &OdstFrameExtras::default()).0
        } else {
            halo3_frame(&post, &[], &[])
        }
    }

    /// Add to `frame` the full-screen passes it lacks of every post chain.
    fn add_passes(&self, frame: &mut FrameDesc, view: &View) {
        for values in self.values(view) {
            let made = self.frame(&values);
            let own = frame.stages.len();
            for stage in made.stages {
                if stage.kind.full_screen_shader().is_some() {
                    frame.add_full_screen_variant(stage);
                }
            }
            let added: HashSet<_> = frame.stages[own..].iter().filter_map(|stage| stage.kind.full_screen_shader()).collect();
            if !added.is_empty() {
                frame.shaders.extend(made.shaders.into_iter().filter(|shader| added.contains(&shader.id())));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::camera_fx_settings::{CameraFxLayer, PaletteOverride};
    use blam_sim::render::render_view::{DepthConvention, look_along, reversed_infinite_projection};

    fn view() -> View {
        let position = [0.0, 0.0, 0.0];
        let forward = [1.0, 0.0, 0.0];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_infinite_projection(1.2, 16.0 / 9.0, 0.05),
            size: [320, 180],
            forward,
            depth: DepthConvention::Direct,
        }
    }

    /// The full-screen passes of `made` that `frame` lacks, by name.
    fn missing(frame: &FrameDesc, made: &FrameDesc) -> Vec<&'static str> {
        let shaders: HashSet<_> = frame.shaders.iter().map(|shader| shader.id()).collect();
        made.stages
            .iter()
            .filter(|stage| {
                stage.kind.full_screen_shader().is_some_and(|shader| {
                    let listed = frame.stages.iter().any(|known| {
                        known.kind.full_screen_shader() == Some(shader) && known.targets == stage.targets && known.state_override == stage.state_override
                    });
                    !(listed && shaders.contains(&shader))
                })
            })
            .map(|stage| stage.name)
            .collect()
    }

    /// A level whose clusters grade, throw lightshafts or do neither asks
    /// for all of their post chains while it loads, whichever the camera
    /// starts in, and for each with a screen effect's color. The control:
    /// the camera's own frame has only its own. ODST's engine has neither,
    /// so only the color differs there.
    #[test]
    fn a_level_asks_for_every_post_chain_its_clusters_can_have() {
        let layer = |graded: bool, shafts: bool| {
            let mut layer = CameraFxLayer::engine_defaults();
            layer.grading.use_default = false;
            layer.grading.value.enabled = graded;
            layer.lightshafts.use_default = false;
            layer.lightshafts.value.enabled = shafts;
            layer
        };
        let clusters = [(true, false), (false, true), (true, true), (true, true)];
        let fx = CameraFxSources {
            palette: clusters.iter().map(|&(graded, shafts)| (PaletteOverride::default(), Some(layer(graded, shafts)))).collect(),
            ..CameraFxSources::default()
        };
        let view = view();
        let screen = ScreenFx { contrast: 0.5, ..ScreenFx::default() };
        for (odst, screen_effects, chains) in [(false, false, 4), (false, true, 8), (true, false, 1), (true, true, 2)] {
            let choices = PostChoices { fx: &fx, console: SsaoConsole::Off, odst, screen_effects };
            assert_eq!(choices.values(&view).len(), chains, "each chain once (ODST {odst}, screen effects {screen_effects})");
            let start = choices.frame(&camera_fx_values(None, None, None, None).with_view(&view));
            let mut asked = start.clone();
            choices.add_passes(&mut asked, &view);
            for (entry, layer) in &fx.palette {
                let mut values = camera_fx_values(layer.as_ref(), None, None, Some(entry)).with_view(&view);
                if odst {
                    values = values.without_halo3_post();
                }
                if screen_effects {
                    values.screen = screen;
                }
                let made = choices.frame(&values);
                assert_eq!(missing(&asked, &made), Vec::<&str>::new());
                assert_eq!(missing(&start, &made).is_empty(), odst && !screen_effects, "the control");
            }
            let again = asked.stages.len();
            choices.add_passes(&mut asked, &view);
            assert_eq!(asked.stages.len(), again, "nothing twice");
        }
    }

    /// The console's SSAO adds its three passes, the last one blended into
    /// the albedo by the same shader as the one before.
    #[test]
    fn a_pass_drawn_in_two_states_is_asked_for_in_both() {
        let fx = CameraFxSources::default();
        let choices = PostChoices { fx: &fx, console: SsaoConsole::On, odst: false, screen_effects: false };
        let mut asked = choices.frame(&CameraFxValues::default());
        assert!(!asked.stages.iter().any(|stage| stage.name.starts_with("halo3 ssao")), "the control");
        choices.add_passes(&mut asked, &view());
        let added: Vec<_> = asked.stages.iter().map(|stage| stage.name).filter(|name| name.starts_with("halo3 ssao")).collect();
        assert_eq!(added, ["halo3 ssao", "halo3 ssao blur", "halo3 ssao apply"]);
    }
}
