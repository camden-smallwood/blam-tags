//! What the loading pass asks for beyond the opening view: the draws and
//! images a Reach level brings in once the camera moves.

use blam_shade::interface::TextureKind;
use blam_sim::render::camera_fx_settings::CameraFxValues;
use blam_sim::render::render_view::View;

use crate::render::render_planar_fog_reach::{PLANAR_FOG, PLANAR_FOG_FULL};
use crate::render::render_scene::Scene;
use crate::render::render_stages::FrameDesc;
use crate::render::render_transparents::sorted_preload_stage;
use crate::render::render_visibility::VisibleSet;
use crate::render::screen_postprocess_reach::{ReachBloomSettings, reach_bloom_chain};
use crate::render_methods::render_method_submit::MaterialTexture;

use super::{ReachPart, STATIC_LIGHTING};

impl ReachPart {
    /// Add to `frame`, `render_view_present::warm_frame`'s, the per-view
    /// draws the opening camera leaves out: planar fog from inside and
    /// outside, the patchy fog, every camera fx palette entry's bloom.
    pub(crate) fn preload_view_stages(&self, frame: &mut FrameDesc, view: &View) {
        if let Some(fogs) = &self.planar_fogs {
            frame.stages.retain(|stage| !matches!(stage.entry, PLANAR_FOG | PLANAR_FOG_FULL));
            frame.stages.extend(fogs.preload_stages(view));
        }
        if let Some(patchy) = &self.patchy {
            let queued = sorted_preload_stage(frame, view, [patchy.instance]);
            frame.stages.push(patchy.prepass_stage(view));
            frame.stages.extend(queued);
        }
        preload_blooms(frame, self.view_table.by_palette.iter().map(|(_, values)| values).chain([&self.view_table.outside]));
    }

    /// The images a view of another cluster binds and no warmed draw does:
    /// each placement's environment map, each BSP's gust noise.
    pub(crate) fn preload_images(&self, frame: &FrameDesc, scene: &Scene, warm: &VisibleSet, request: &mut impl FnMut(MaterialTexture, TextureKind)) {
        if !frame.stages.iter().any(|stage| stage.entry == STATIC_LIGHTING) {
            return;
        }
        self.warm_cubemaps(scene, warm, |texture| request(texture, TextureKind::Cube));
        if let Some(wind) = self.decorator_wind.as_ref().filter(|_| !self.decorator_spheres.is_empty()) {
            for texture in wind.images() {
                request(texture.clone(), TextureKind::D2);
            }
        }
    }
}

/// The bloom under each of `values`: its shaders hold the camera effects'
/// own scales and colors, so another palette entry's are others.
fn preload_blooms<'a>(frame: &mut FrameDesc, values: impl IntoIterator<Item = &'a CameraFxValues>) {
    for values in values {
        let chain = reach_bloom_chain(&ReachBloomSettings::from_camera_fx(values));
        for shader in chain.shaders {
            if !frame.shaders.iter().any(|known| known.id() == shader.id()) {
                frame.shaders.push(shader);
            }
        }
        for stage in chain.stages {
            frame.add_full_screen_variant(stage);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A palette entry with a bloom of its own adds its passes and their
    /// shaders; one like an entry already asked for adds none.
    #[test]
    fn every_palette_entrys_bloom_is_asked_for_once() {
        let own = CameraFxValues::default();
        let other = CameraFxValues { bloom_intensity: own.bloom_intensity + 1.0, ..own };
        let live = reach_bloom_chain(&ReachBloomSettings::from_camera_fx(&own));
        let mut frame = FrameDesc { stages: live.stages, shaders: live.shaders, ..FrameDesc::default() };
        let (stages, shaders) = (frame.stages.len(), frame.shaders.len());

        preload_blooms(&mut frame, [&own, &own]);
        assert_eq!((frame.stages.len(), frame.shaders.len()), (stages, shaders), "the opening palette entry");

        preload_blooms(&mut frame, [&other, &own, &other]);
        let added: Vec<_> = frame.stages[stages..].iter().map(|stage| stage.name).collect();
        assert_eq!(added, ["reach bloom large down", "reach bloom medium add", "reach bloom small add"], "the passes holding the colors");
        for stage in reach_bloom_chain(&ReachBloomSettings::from_camera_fx(&other)).stages {
            let shader = stage.kind.full_screen_shader();
            assert!(frame.stages.iter().any(|asked| asked.targets == stage.targets && asked.kind.full_screen_shader() == shader), "{}", stage.name);
            assert!(frame.shaders.iter().any(|known| Some(known.id()) == shader), "{}", stage.name);
        }
    }
}
