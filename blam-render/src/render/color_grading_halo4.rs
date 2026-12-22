//! Halo 4 and H2AMP color grading. The bloom curve and final composite
//! bind the same two volumes, with weights captured for the submitted view.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use blam_sim::bitmaps::bitmap_images::{Image, read_gen3_bitmap};
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_sim::effects::screen_effect_halo4::H4LevelScreen;
use blam_sim::render::camera_fx_settings_halo4::{H4CameraFx, H4GradingTransition, H4PostChoice, h4_filmic_params, halo4_post_choice};
use blam_sim::render::render_view::View;
use blam_sim::tag_files::normalize_tag_path;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::game::GameId;

use crate::render::FrameDesc;
use crate::render::screen_postprocess_halo4::{BloomGrading, BloomIntensity, H4BloomLayer, H4BloomSettings, set_resolved_palette_curve};
use crate::render::views::object_view_halo4::{COMPOSITE, grading_texture, set_level_composite};
use crate::render_methods::render_method_submit::{MaterialTexture, MemberValue};

/// A resolved color-grading volume. The bloom curve samples its alpha;
/// the final composite samples the same volume's full color and alpha.
#[derive(Debug, Clone)]
pub(crate) struct GradingLookup {
    pub texture: MaterialTexture,
    pub bloom: BloomGrading,
}

/// A queued level composite, including the LUTs shared with its bloom curve.
#[derive(Debug, Clone)]
pub struct LevelCompositeBindings {
    pub(crate) filmic: [f32; 5],
    pub(crate) screen: Gen3ScreenSettings,
    pub(crate) lookups: Vec<(GradingLookup, f32)>,
    pub(crate) bloom: Option<H4BloomSettings>,
    pub(crate) constants: Arc<[(&'static str, MemberValue)]>,
    pub(crate) textures: Arc<[(usize, MaterialTexture)]>,
}

impl LevelCompositeBindings {
    /// Rebind both passes after a device refused one of the selected LUTs.
    /// The remaining slots keep their original weights and order.
    pub(crate) fn rebind(&self, frame: &mut FrameDesc, composite: usize, lookups: &[(&GradingLookup, f32)]) {
        if let Some(settings) = &self.bloom {
            set_resolved_palette_curve(frame, settings, lookups);
        }
        set_level_composite(&mut frame.stages[composite], self.filmic, lookups, &self.screen, self.bloom);
    }
}

impl GradingLookup {
    fn from_image(game: GameId, image: Arc<Image>) -> Option<Self> {
        let Image::Volume { width, height, depth, rgba } = image.as_ref() else { return None };
        let size = [*width, *height, *depth];
        if size.contains(&0) {
            return None;
        }
        let (scale, offset) = h4_grading_scale_offset(size);
        let offset = if game == GameId::Halo2Amp { [0.0; 3] } else { offset };
        let bloom = BloomGrading::from_rgba(size, rgba, scale, offset);
        Some(Self { texture: grading_texture(Some(image)), bloom })
    }
}

struct Camera {
    filmic: [f32; 5],
    filmic_enabled: bool,
    lookup: Option<usize>,
}

pub(crate) struct LevelGrading {
    /// Unassigned camera, then the entries in camera palette order.
    cameras: Vec<Camera>,
    ids: HashMap<String, usize>,
    /// Failed references still take part in the camera transition. It
    /// is the binding pass that compacts the surviving slots.
    lookups: Vec<Option<GradingLookup>>,
    state: Mutex<GradingState>,
}

#[derive(Default, Clone, Copy)]
struct GradingState {
    transition: Option<H4GradingTransition>,
    elapsed: f32,
}

impl LevelGrading {
    pub fn load(
        reader: &TagLoader,
        game: GameId,
        fx: Option<&H4CameraFx>,
        screen: Option<&H4LevelScreen>,
        notes: &mut Vec<String>,
    ) -> Self {
        let choices = fx.map_or_else(
            || vec![halo4_post_choice(reader, &[r"globals\defaults\default".to_owned()])],
            |fx| fx.post_choices(reader),
        );
        let mut ids = HashMap::new();
        let mut lookups = Vec::new();
        let mut intern = |path: &str| {
            *ids.entry(normalize_tag_path(path)).or_insert_with(|| {
                let lookup = read_gen3_bitmap(reader, path, 0, blam_tags::bitmap::SamplerKind::Volume)
                    .and_then(|(image, ..)| GradingLookup::from_image(game, image));
                if lookup.is_none() {
                    notes.push(format!("color grading: {path}.bitmap did not supply a volume"));
                }
                lookups.push(lookup);
                lookups.len() - 1
            })
        };
        let cameras = choices.into_iter().map(|H4PostChoice { filmic, grading }| Camera {
            filmic: h4_filmic_params(filmic.unwrap_or_default(), false),
            filmic_enabled: filmic.is_some(),
            lookup: grading.as_deref().map(&mut intern),
        }).collect();
        if let Some(screen) = screen {
            for path in screen.grading_paths() {
                intern(path);
            }
        }
        Self { cameras, ids, lookups, state: Mutex::default() }
    }

    fn camera(&self, entry: Option<usize>) -> &Camera {
        entry.and_then(|i| self.cameras[1..].get(i)).unwrap_or(&self.cameras[0])
    }

    /// Every volume a camera or a screen effect here can select.
    pub fn lookups(&self) -> impl Iterator<Item = &GradingLookup> {
        self.lookups.iter().flatten()
    }

    pub fn filmic_enabled(&self) -> bool {
        self.cameras[0].filmic_enabled
    }

    pub fn intensities(&self) -> Vec<BloomIntensity> {
        self.cameras.iter().map(|camera| {
            camera.lookup.and_then(|i| self.lookups[i].as_ref())
                .map_or(BloomIntensity::Alpha, |lookup| BloomIntensity::Graded(lookup.bloom.clone()))
        }).collect()
    }

    /// Only the actual camera update advances the transition. A warm-up
    /// walk, a metering redraw, and another read of the frame cannot.
    pub fn update(&self, entry: Option<usize>, eye: [f32; 3], elapsed: f32) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.elapsed = elapsed;
        state.transition.get_or_insert_default().update(self.camera(entry).lookup, eye);
    }

    pub fn elapsed(&self) -> f32 {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).elapsed
    }

    pub fn bind(&self, frame: &mut FrameDesc, entry: Option<usize>, view: Option<&View>, screen: Option<&H4LevelScreen>, bloom: Option<&H4BloomLayer>) {
        let camera = self.camera(entry);
        let state = *self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (settings, effect) = match screen.zip(view) {
            Some((screen, view)) => screen.sample_after(view, state.elapsed),
            None => (Gen3ScreenSettings::default(), None),
        };
        let effect = effect.and_then(|(path, weight)| Some((*self.ids.get(&normalize_tag_path(path))?, weight)));
        // Before the first view (or for a still assembled without an
        // advance), the selected camera already has full weight.
        let transition = state.transition.unwrap_or_else(|| {
            let mut initial = H4GradingTransition::default();
            initial.update(camera.lookup, view.map_or([0.0; 3], |view| view.position));
            initial
        });
        let lookups: Vec<_> = transition.slots(effect).into_iter()
            .filter_map(|(id, weight)| Some((self.lookups[id?].as_ref()?, weight)))
            .collect();
        if let Some(bloom) = bloom {
            bloom.set_curve(frame, entry, &lookups);
        }
        if let Some(composite) = frame.stages.iter_mut().find(|s| s.entry == COMPOSITE) {
            set_level_composite(composite, camera.filmic, &lookups, &settings, bloom.map(|layer| layer.settings(entry)));
        }
    }
}

/// `SetColorGradingParameters` (X360 0x829B78E0): a lookup of `size` texels
/// a side is read at `x (size - 1) / size + 0.5 / size`, its texel centres.
pub fn h4_grading_scale_offset(
    size: [usize; 3],
) -> ([f32; 3], [f32; 3]) {
    let scale = size.map(|side| (side.max(1) as f32 - 1.0) / side.max(1) as f32);
    let offset = size.map(|side| 0.5 / side.max(1) as f32);
    (scale, offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_stages::{StageDesc, StageKind};
    use crate::render::screen_postprocess_halo4::{H4BloomSettings, swap_bloom};
    use blam_sim::render::camera_fx_settings::{CameraFxSettings, halo4_camera_fx_settings_postprocess};
    use blam_sim::render_methods::render_method_types::Gen3Value;
    use blam_sim::scenario::scenario_level_assembly::{CameraFxInUse, CameraFxPaletteEntry, CameraFxTag};
    use blam_sim::tag_files::test_kits::{kit_loader, kit_source};
    use blam_tags_definitions::runtime::{TagReference, TagStructDecode};

    /// Make a two-camera palette in memory from two independent H2AMP kit
    /// tags. All stages of one queued frame must keep that camera update's
    /// weights even after the next frame has been assembled.
    #[test]
    fn ascension_and_zanzibar_bind_the_same_camera_fade_in_bloom_and_composite() {
        let game = GameId::Halo2Amp;
        let Some(source) = kit_source(game) else { return };
        let reader = kit_loader(&source);
        let tags = [
            r"levels\sway\ca_ascension\post_fx\ca_ascension_camera",
            r"levels\sway\ca_zanzibar\post_fx\zanzibar_default_camera",
        ].map(|path| {
            let tag = reader.load(path, "camera_fx_settings", *b"cfxs").unwrap();
            let (mut settings, _) = CameraFxSettings::decode_root(tag.root(), game);
            let filled = halo4_camera_fx_settings_postprocess(&mut settings).filled;
            CameraFxTag {
                tag: TagReference { group: Some(u32::from_be_bytes(*b"cfxs")), path: path.into() },
                settings,
                filled,
            }
        });
        let fx = H4CameraFx {
            in_use: CameraFxInUse {
                scenario: Some(0),
                tags: tags.into(),
                palette: vec![CameraFxPaletteEntry { settings: Some(1), ..Default::default() }],
                ..Default::default()
            },
            clusters: vec![(0, vec![None, Some(0)])],
        };
        let mut notes = Vec::new();
        let grading = LevelGrading::load(&reader, game, Some(&fx), None, &mut notes);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(grading.lookups.len(), 2, "{:?}", grading.ids);
        assert!(grading.ids.keys().any(|path| path.ends_with("ca_ascension_16_color_grading")));
        assert!(grading.ids.keys().any(|path| path.ends_with("ca_zan_16_color_grading")));
        let settings = H4BloomSettings::NONE;
        let bloom = H4BloomLayer::for_palette(0, settings, &[settings], &grading.intensities());
        let queue = |cluster| {
            let entry = fx.entry_index(Some((0, cluster)));
            grading.update(entry, [0.0; 3], 0.0);
            let mut frame = FrameDesc { stages: bloom.chain(None).stages.clone(), ..Default::default() };
            frame.stages.push(StageDesc { entry: COMPOSITE, ..Default::default() });
            swap_bloom(&mut frame.stages, bloom.chain(entry));
            grading.bind(&mut frame, entry, None, None, Some(&bloom));
            frame
        };
        let start = queue(0);
        let first = queue(1);
        let returned = queue(0);
        for (frame, weights) in [
            (start, vec![1.0]), (first, vec![1.0 - 1.0 / 300.0, 1.0 - (1.0 - 1.0 / 300.0)]), (returned, vec![1.0]),
        ] {
            let curve = frame.stages.iter().find(|s| s.name == "halo4 bloom curve").unwrap();
            let rows = curve.kind.full_screen_constants().unwrap();
            let StageKind::LevelComposite(bindings) = &frame.stages.last().unwrap().kind else {
                panic!("the composite has no camera bindings");
            };
            let (constants, textures) = (&bindings.constants, &bindings.textures);
            let member = |name| &constants.iter().find(|(field, _)| *field == name).unwrap().1;
            assert_eq!(member("lookup_count"), &MemberValue::Value(Gen3Value::Integer(weights.len() as i32)));
            assert_eq!(rows[0][3], weights.len() as f32);
            assert_eq!(textures.len(), weights.len());
            let MemberValue::Value(Gen3Value::FloatArray(bound)) = member("scale_weight") else { panic!("scale and weight") };
            for (i, weight) in weights.into_iter().enumerate() {
                let expected = [15.0 / 16.0, 15.0 / 16.0, 15.0 / 16.0, weight];
                assert_eq!(bound[i], expected);
                assert_eq!(rows[2 + i * 3], expected);
                assert_eq!(rows[3 + i * 3], [0.0; 4], "H2AMP has no half-texel offset");
                let lookup = grading.lookups[i].as_ref().unwrap();
                assert_eq!(textures[i].1.key, lookup.texture.key);
                let start = 7 + rows[1 + i * 3][3] as usize;
                for (pixel, &expected) in lookup.bloom.alpha.iter().enumerate() {
                    let word = rows[start + pixel / 12][pixel / 3 % 4] as u32;
                    assert_eq!((word >> (8 * (pixel % 3))) as u8, expected);
                }
            }
        }
    }
}
