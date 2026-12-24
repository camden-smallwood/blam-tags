//! Color volumes shared by Halo 4 and Halo 2 Anniversary's bloom and composite.

use std::borrow::Cow;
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
        GradingView { tables, filmic, warm: Vec::new() }
    }

    /// Every volume that loaded.
    pub fn all(&self) -> impl Iterator<Item = &Arc<GradingTable>> {
        self.tables.iter().flatten()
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

/// Whether the device can make `table`'s volume: no side past `max_side`
/// ([`GraphCaps::max_volume`]).
///
/// [`GraphCaps::max_volume`]: crate::render::render_frame_graph::GraphCaps::max_volume
pub fn fits_device(table: &GradingTable, max_side: u32) -> bool {
    table.size.iter().all(|&side| side <= max_side)
}

/// The tables of a fade that the device can bind, as Halo 4 Sapien binds them
/// (0x140C49960): one whose texture it cannot get is passed over, and the next
/// moves up into its slot and takes its weight (0x140C49C0A). The bloom's curve
/// and the composite then go by the count of those left. The device's refusal
/// is noted with the texture (`check_size`, "larger than the device allows").
pub fn bindable_tables(tables: &[(Arc<GradingTable>, f32)], max_side: u32) -> Cow<'_, [(Arc<GradingTable>, f32)]> {
    if tables.iter().all(|(table, _)| fits_device(table, max_side)) {
        return Cow::Borrowed(tables);
    }
    let left = tables.iter().filter(|(table, _)| fits_device(table, max_side)).map(|(table, _)| Arc::clone(table));
    Cow::Owned(left.zip(tables.iter().map(|(_, weight)| *weight)).collect())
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

    /// A volume past the device's 3D limit is left out of the fade: the table
    /// after it takes its slot and its weight, and the count drops. All that fit
    /// stay as they were, borrowed.
    #[test]
    fn a_volume_too_large_for_the_device_is_left_out() {
        let volume = |side: u32| {
            let texture = TextureTable::constant(TextureKind::D3, [0; 4], SamplerState::LINEAR_CLAMP);
            Arc::new(GradingTable { size: [side; 3], texture, scale: [0.0; 3], offset: [0.5; 3], alpha: Arc::from([0]) })
        };
        let (large, small) = (volume(32), volume(16));
        let fade = [(Arc::clone(&large), 0.75), (Arc::clone(&small), 0.25)];
        assert!(matches!(bindable_tables(&fade, 32), Cow::Borrowed(_)));
        let left = bindable_tables(&fade, 16);
        assert_eq!(left.len(), 1);
        assert!(Arc::ptr_eq(&left[0].0, &small));
        assert_eq!(left[0].1, 0.75, "the first slot's weight");
        let reversed = [(Arc::clone(&small), 0.25), (Arc::clone(&large), 0.75)];
        let left = bindable_tables(&reversed, 16);
        assert_eq!((left.len(), left[0].1), (1, 0.25));
        assert!(bindable_tables(&fade, 8).is_empty());
        assert!(fits_device(&small, 16) && !fits_device(&large, 16));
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

    /// A Halo 4 decorator set opened alone grades its picture through the
    /// lookup of the default camera effects (`globals\defaults\default`), as an
    /// object does: with no screen effect, that one table at full weight.
    #[test]
    fn a_halo_4_decorator_set_takes_the_pages_grading() {
        use blam_sim::camera::camera_rules::CameraRules;
        use blam_sim::tag_files::test_kits;

        use crate::harness::world_shot::WorldShot;

        let Some(kit) = test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let names_a_lookup = || -> Option<bool> {
            let tag = tags.tag((b"cfxs", r"globals\defaults\default")).ok()?;
            let reference = tag.root().descend("color_grading")?.reference("color grading texture")?;
            Some(!reference.name.is_empty())
        };
        assert_eq!(names_a_lookup(), Some(true), "the default camera effects name a lookup");
        let set = r"levels\multi\ca_gore_valley\decorators\ca_longbow_juniper_bush\ca_longbow_juniper_bush";
        let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"dctr", set)) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, [320, 200]));
        let frame = shot.frame(&input);
        let view = frame.game.halo4().expect("a Halo 4 view");
        assert!(view.screen.sample.grading.is_none(), "the set has no screen effect");
        assert_eq!(view.grading.tables.len(), 1, "the page's lookup");
        assert_eq!(view.grading.tables[0].1, 1.0);
    }

    /// The composite grades by the centers of a lookup's first and last
    /// texels in Halo 4: the scale and a half texel. Halo 2 Anniversary's
    /// final composite hands its shader the scale alone (Sapien 0x140C47F90:
    /// the three `(n - 1) / n` at 0x140C4814B, 0x140C48168 and 0x140C48185,
    /// the weight at 0x140C48193, and no offset).
    #[test]
    fn the_h4_composite_grades_after_the_curve() {
        const LOOKUP: &str = r"shaders\default_bitmaps\bitmaps\default_16_color_grading";
        for (game, offset) in [(GameId::Halo4, [1.0 / 32.0; 3]), (GameId::Halo2Amp, [0.0; 3])] {
            let Some(kit) = blam_sim::tag_files::test_kits::kit(game) else { continue };
            let tags = kit.tags();
            let textures = TextureTable::new(kit);
            let reference = TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: LOOKUP.to_owned() };
            let table = read_table(&tags, &textures, &reference).unwrap_or_else(|| panic!("{game:?}: {LOOKUP} is a volume"));
            assert_eq!(table.size, [16; 3], "{game:?}");
            assert_eq!(table.scale, [15.0 / 16.0; 3], "{game:?}");
            assert_eq!(table.offset, offset, "{game:?}");
        }
    }
}
