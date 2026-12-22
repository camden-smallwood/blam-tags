//! Color volumes shared by Halo 4 and Halo 2 Anniversary's bloom and composite.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::render::camera_fx_settings::{CameraFxEase, CameraFxTable};
use blam_sim::render::camera_fx_settings_halo4::{H4_FILMIC_CURVE, H4GradingTransition, h4_filmic_params};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::tag_files::Tags;
use blam_tags::bitmap::{Bitmap, decode::decode_to_rgba8};
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::RequestSink;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_view_features::GradingView;
use crate::render::screen_picture_end::GradingTable;

/// Interned references, including volumes that failed to load. The latter
/// participate in the camera's fade but are compacted out before drawing.
#[derive(Default)]
pub struct LevelGrading {
    ids: HashMap<String, usize>,
    tables: Vec<Option<Arc<GradingTable>>>,
    studio: Option<usize>,
}

impl LevelGrading {
    /// All LUTs referenced by the camera table or by effects that can run
    /// here. An object preview uses the same default camera tag as the game.
    pub fn load_world(cx: &LoadCx<'_>, cameras: Option<&CameraFxTable>) -> Result<Self, LoadError> {
        let camera_paths = cameras.into_iter().flat_map(|table| table.h4_grading_references());
        let studio = cx.object.and_then(|_| {
            let tag = cx.tags.tag((b"cfxs", r"globals\defaults\default")).ok()?;
            let reference = tag.root().descend("color_grading")?.reference("color grading texture")?;
            Some(TagReference { group: Some(reference.group), path: reference.name.to_owned() })
        });
        let references = camera_paths.chain(studio.iter()).chain(
            cx.effects.runnable().screens.iter().flat_map(|definition| &definition.effects).filter_map(|effect| effect.grading.as_ref()),
        );
        let mut grading = Self::load(cx.tags, cx.materials()?.textures, cx.sink, references);
        grading.studio = studio.as_ref().and_then(|reference| grading.id(reference));
        Ok(grading)
    }

    pub fn load<'a>(
        tags: &Tags,
        textures: &TextureTable,
        sink: &RequestSink,
        references: impl IntoIterator<Item = &'a TagReference>,
    ) -> Self {
        let mut grading = Self::default();
        for reference in references {
            if reference.path.is_empty() || grading.ids.contains_key(reference.path.as_str()) {
                continue;
            }
            let table = read_table(tags, textures, reference);
            if let Some(table) = &table {
                sink.texture(&table.texture, TextureKind::D3);
            } else {
                tags.note(format!("color grading: {}.bitmap did not supply a volume", reference.path));
            }
            grading.ids.insert(reference.path.clone(), grading.tables.len());
            grading.tables.push(table.map(Arc::new));
        }
        grading
    }

    /// Translate the chosen camera and screen references to the same table IDs.
    /// The caller holds and steps the transition in its `CameraFxEase`.
    pub fn id(&self, reference: &TagReference) -> Option<usize> {
        self.ids.get(reference.path.as_str()).copied()
    }

    pub fn studio_view(&self, screen: Option<(&TagReference, f32)>) -> GradingView {
        let mut transition = H4GradingTransition::default();
        transition.step(self.studio, [0.0; 3], 0.0);
        self.view(&transition, screen, h4_filmic_params(H4_FILMIC_CURVE, false))
    }

    pub fn camera_view(
        &self,
        ease: &mut CameraFxEase,
        camera: Option<&TagReference>,
        screen: Option<(&TagReference, f32)>,
        filmic: Option<[f32; 7]>,
        eye: [f32; 3],
        game_dt: f32,
    ) -> GradingView {
        ease.h4_grading.step(camera.and_then(|reference| self.id(reference)), eye, game_dt);
        self.view(&ease.h4_grading, screen, h4_filmic_params(filmic.unwrap_or_default(), false))
    }

    /// Both passes use this exact pair, including zero-weight slots.
    pub fn view(
        &self,
        transition: &H4GradingTransition,
        screen: Option<(&TagReference, f32)>,
        filmic: [f32; 5],
    ) -> GradingView {
        let effect = screen.and_then(|(tag, weight)| Some((self.id(tag)?, weight)));
        let tables = transition.slots(effect).into_iter().filter_map(|(id, weight)| {
            Some((Arc::clone(self.tables.get(id?)?.as_ref()?), weight))
        }).collect();
        GradingView { tables, filmic }
    }
}

fn read_table(tags: &Tags, textures: &TextureTable, reference: &TagReference) -> Option<GradingTable> {
    let tag = tags.tag(reference).ok()?;
    let bitmap = Bitmap::new(&tag).ok()?;
    let image = bitmap.image(0)?;
    if !image.is_volume() {
        return None;
    }
    let size = [image.width(), image.height(), image.depth()];
    if size.contains(&0) {
        return None;
    }
    let format = image.format().ok()?;
    let mut alpha = Vec::new();
    for slice in 0..size[2] {
        let stored = image.volume_level_bytes(0, slice).ok()?;
        let rgba = decode_to_rgba8(format, size[0], size[1], stored, bitmap.p8_palette()).ok()?;
        alpha.extend(rgba.as_chunks::<4>().0.iter().map(|rgba| rgba[3]));
    }
    let texture = textures.bitmap(tags, Some(reference), DefaultImage::Black, TextureKind::D3, SamplerState::LINEAR_CLAMP);
    let (scale, mut offset) = h4_grading_scale_offset(size.map(|side| side as usize));
    // H2A's final_composite samples scale alone (Sapien 0x140C47F90).
    if tags.game() == Some(GameId::Halo2Amp) {
        offset = [0.0; 3];
    }
    Some(GradingTable { size, texture, scale, offset, alpha: alpha.into() })
}

/// Halo 4 reads the centers of the first through last texels (0x829B78E0).
pub fn h4_grading_scale_offset(size: [usize; 3]) -> ([f32; 3], [f32; 3]) {
    let side = size.map(|side| side.max(1) as f32);
    (side.map(|side| (side - 1.0) / side), side.map(|side| 0.5 / side))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo4_grading_samples_texel_centers_on_each_axis() {
        let (scale, offset) = h4_grading_scale_offset([16, 8, 1]);
        assert_eq!(offset, [0.5 / 16.0, 0.5 / 8.0, 0.5]);
        assert_eq!(scale, [15.0 / 16.0, 7.0 / 8.0, 0.0]);
    }

    #[test]
    fn an_unavailable_volume_keeps_its_place_in_the_camera_fade() {
        let texture = TextureTable::constant(TextureKind::D3, [0; 4], SamplerState::LINEAR_CLAMP);
        let table = Arc::new(GradingTable {
            size: [1; 3], texture, scale: [0.0; 3], offset: [0.5; 3], alpha: Arc::from([0]),
        });
        let grading = LevelGrading { tables: vec![None, Some(Arc::clone(&table))], ..LevelGrading::default() };
        let mut transition = H4GradingTransition::default();
        transition.step(Some(0), [0.0; 3], 0.0);
        transition.step(Some(1), [0.0; 3], 2.5);
        let view = grading.view(&transition, None, [0.0; 5]);
        assert_eq!(view.tables.len(), 1);
        assert!(Arc::ptr_eq(&view.tables[0].0, &table));
        assert_eq!(view.tables[0].1, 0.25);
    }
}
