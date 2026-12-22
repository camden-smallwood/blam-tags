//! A bitmap's sequences and sprites as [`BitmapHeader`] reads them: both
//! blocks kept apart, the frame rule the game uses, and the GPU particle frame
//! list. Expected values are the tags' own fields.
//!
//! The kit tests need `BLAM_TEST_HCEEK` and `BLAM_TEST_H3EK` set to the kits'
//! roots.

mod common;

use std::sync::Arc;

use blam_tags::bitmap::{BitmapHeader, BitmapSequence, BitmapSprite, GPU_PARTICLE_MOST_FRAMES, PixelId, decode_level};
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags::tag_files::single_tag_file::TagFile;
use blam_tags::tag_files::tag_group_layout::TagLayout;
use blam_tags::{OpenTag, OpenTags, TagFileName, TagInstances, TagInstancesPolicy, TagLoadError, TagStore, TagVersion};

fn load_halo_ce(rel: &str) -> Option<TagFile> {
    common::kit_classic_tag("BLAM_TEST_HCEEK", "haloce_mcc", "bitmap", rel)
}

fn load_halo_3(rel: &str) -> Option<TagFile> {
    Some(TagFile::read(common::kit("BLAM_TEST_H3EK")?.tags().join(rel)).unwrap())
}

fn header(tag: &TagFile) -> BitmapHeader {
    BitmapHeader::read(&tag.root(), PixelId(0)).unwrap()
}

fn sprite(bitmap_index: i16) -> BitmapSprite {
    BitmapSprite { bitmap_index, ..Default::default() }
}

fn sequence(first_bitmap_index: i16, bitmap_count: i16, sprites: Vec<BitmapSprite>) -> BitmapSequence {
    BitmapSequence { first_bitmap_index, bitmap_count, sprites, ..Default::default() }
}

#[test]
fn a_run_of_images_steps_from_its_first_and_wraps() {
    let run = sequence(3, 4, vec![sprite(9)]);
    assert_eq!(run.frame_bitmap(0), 3);
    assert_eq!(run.frame_bitmap(2), 5);
    assert_eq!(run.frame_bitmap(5), 4);
}

#[test]
fn without_a_run_a_frame_is_its_sprites_image() {
    let sprites = sequence(0, 0, vec![sprite(2), sprite(7)]);
    assert_eq!(sprites.frame_bitmap(1), 7);
    assert_eq!(sprites.frame_bitmap(2), 2);
    assert_eq!(sprites.frame_count(), 2);
}

#[test]
fn an_empty_sequence_shows_the_frame_itself() {
    let empty = sequence(-1, 0, Vec::new());
    assert_eq!(empty.frame_bitmap(0), 0);
    assert_eq!(empty.frame_bitmap(6), 6);
    assert_eq!(empty.frame_count(), 0);
    assert_eq!(sequence(0, 21, Vec::new()).frame_count(), 21);
}

#[test]
fn only_a_real_name_is_shown() {
    let named = |name: &str| BitmapSequence { name: name.to_owned(), ..Default::default() };
    assert_eq!(named("small").display_name(), Some("small"));
    assert_eq!(named("import #8").display_name(), None);
    assert_eq!(named("").display_name(), None);
    assert_eq!(named("import #fire").display_name(), Some("import #fire"));
}

#[test]
fn a_sprites_registration_hangs_from_its_top_left() {
    let sprite = BitmapSprite {
        bitmap_index: 0,
        left: 0.25,
        right: 0.5,
        top: 0.5,
        bottom: 1.0,
        registration_point: [0.125, 0.375],
    };
    assert_eq!(sprite.rect(), [0.25, 0.5, 0.5, 1.0]);
    assert_eq!(sprite.registration_uv(), [0.375, 0.875]);
    assert_eq!(sprite.pixel_rect(256, 128), [64.0, 128.0, 64.0, 128.0]);
}

#[test]
fn the_particle_frame_list_takes_manual_sequences_first_at_the_next_index() {
    let named = |name: &str| BitmapSequence { name: name.to_owned(), ..Default::default() };
    let mut header = BitmapHeader {
        sequences: vec![named("a"), named("b"), named("c")],
        ..Default::default()
    };
    assert_eq!(header.gpu_frame_sequence(0).unwrap().name, "b");
    assert_eq!(header.gpu_frame_sequence(2).unwrap().name, "a");
    header.manual_sequences = vec![named("m0"), named("m1")];
    assert_eq!(header.gpu_frame_sequence(0).unwrap().name, "m1");
    assert_eq!(header.gpu_frame_sequence(1).unwrap().name, "m0");
    assert!(BitmapHeader::default().gpu_frame_sequence(0).is_none());
    assert_eq!(GPU_PARTICLE_MOST_FRAMES, 15);
}

/// 25 one-sprite sequences over four pages; sequence 7's sprite is on the
/// second, and from sequence 8 on tool named them `import #N`.
#[test]
fn halo_ce_sprite_sheet_reads_every_sequence() {
    let Some(tag) = load_halo_ce("ui/hud/bitmaps/combined/hud_msg_icons.bitmap") else {
        return;
    };
    let header = header(&tag);
    assert_eq!(header.sprite_spacing, 4);
    assert_eq!(header.sequences.len(), 25);
    assert!(header.manual_sequences.is_empty());
    assert_eq!(header.images.len(), 4);
    assert_eq!((header.images[3].width, header.images[3].height), (512, 256));
    let seventh = &header.sequences[7];
    assert_eq!(
        seventh.sprites,
        [BitmapSprite {
            bitmap_index: 1,
            left: 0.0,
            right: 0.738_281_25,
            top: 0.0,
            bottom: 0.324_218_75,
            registration_point: [0.369_140_63, 0.212_890_63],
        }]
    );
    assert_eq!(seventh.frame_bitmap(0), 1);
    assert_eq!(header.sequences[3].frame_bitmap(0), 0);
    assert_eq!(header.sequences[8].name, "import #8");
    assert_eq!(header.sequences[8].display_name(), None);
}

/// One sequence whose eight sprites are each on their own page.
#[test]
fn halo_ce_sprites_can_spread_over_pages() {
    let Some(tag) = load_halo_ce("effects/particles/energy/bitmaps/shield c generic.bitmap") else {
        return;
    };
    let header = header(&tag);
    let only = &header.sequences[0];
    assert_eq!((only.first_bitmap_index, only.bitmap_count), (0, 0));
    assert_eq!((0..8).map(|frame| only.frame_bitmap(frame)).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(only.frame_bitmap(9), 1);
}

/// Sequence 62 of the medals is empty (`first -1`, no count, no sprites).
#[test]
fn halo_3_empty_sequence_has_no_frames() {
    let Some(tag) = load_halo_3("ui/chud/bitmaps/medals/medals.bitmap") else {
        return;
    };
    let header = header(&tag);
    let empty = &header.sequences[62];
    assert_eq!((empty.first_bitmap_index, empty.bitmap_count), (-1, 0));
    assert_eq!(empty.frame_count(), 0);
    assert_eq!(header.sequences[0].frame_count(), 1);
}

/// A plate with only manual sequences: the processed block stays empty, and
/// the particle frames come from the manual one.
#[test]
fn halo_3_manual_sequences_stay_apart() {
    let Some(tag) = load_halo_3("fx/particles/atmospheric/_bitmaps/rolling_smoke_plate.bitmap") else {
        return;
    };
    let header = header(&tag);
    assert!(header.sequences.is_empty());
    assert_eq!(header.sprite_spacing, -1);
    assert_eq!(header.manual_sequences.len(), 1);
    let small = &header.manual_sequences[0];
    assert_eq!(small.display_name(), Some("small"));
    assert_eq!(small.sprites.len(), 4);
    assert_eq!(small.sprites[1].rect(), [6.145_025_7, 5.795_026, 6.239_09, 5.889_09]);
    assert_eq!(header.gpu_frame_sequence(0), Some(small));
}

#[test]
fn skimmed_bitmap_levels_read_only_from_the_version_the_header_saw() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    let source = TagSource::LooseFolder {
        root: kit.tags(),
        game: Some(GameId::Halo3),
        definitions_root: common::definitions_root(),
    };
    let open = OpenTags::default();
    let store = TagStore::new(Arc::new(source), TagInstances::new(TagInstancesPolicy { kept_bytes: 0 }), open.clone());
    let name = TagFileName::new(
        u32::from_be_bytes(*b"bitm"),
        "bitmap",
        r"fx\particles\atmospheric\_bitmaps\rolling_smoke_plate",
    );
    let skim = store.view().skim(&name).unwrap();
    let root = skim.root();
    let payload = root.field_path("processed pixel data").unwrap();
    assert!(payload.data_shared().is_none(), "the skim must leave the pixel blob unread");
    let header = BitmapHeader::read(&root, PixelId(0)).unwrap();
    let level = header.first_part_of_level(0, 0).unwrap();
    assert!(level.at.len() < payload.data_at().unwrap().len() || header.levels(0).len() == 1);
    let bytes = store.read_data(&level.at).unwrap();
    let image = decode_level(&level, &bytes).unwrap();
    assert_eq!((image.width, image.height), (level.width as usize, level.height as usize));

    let document = store.view().load(&name).unwrap().tag;
    let root = document.root();
    let blob = root.field_path("processed pixel data").unwrap().data_shared().unwrap();
    let first = header.images[0].pixels_offset as usize;
    assert_eq!(&bytes[..], &blob[first..first + level.at.len()]);
    open.set(skim.key().clone(), OpenTag { tag: document, version: TagVersion::Document { id: 1, revision: 1 } });
    assert!(matches!(store.read_data(&level.at), Err(TagLoadError::Changed { .. })));
    let draft = store.view().skim(&name).unwrap();
    let header = BitmapHeader::read(&draft.root(), PixelId(1)).unwrap();
    let level = header.first_part_of_level(0, 0).unwrap();
    assert_eq!(&store.read_data(&level.at).unwrap()[..], &bytes[..]);
}

/// Every bitmap in every kit that is set up reads into a header without
/// panicking: its typed enums resolve every option the kits store, and its
/// sprites and sequences read. The preview reads every bitmap through this.
#[test]
#[ignore = "reads every bitmap in each kit; run with --ignored"]
fn every_kit_bitmap_reads_its_header() {
    let kits = [
        ("BLAM_TEST_HCEEK", Some("haloce_mcc")),
        ("BLAM_TEST_H2EK", Some("halo2_mcc")),
        ("BLAM_TEST_H3EK", None),
        (common::ODST_KIT, None),
        ("BLAM_TEST_HREK", None),
        ("BLAM_TEST_H4EK", None),
    ];
    let mut failures = Vec::new();
    let mut read = 0usize;
    let mut unreadable: Vec<String> = Vec::new();
    for (env, classic) in kits {
        let Some(kit) = common::kit(env) else { continue };
        let layout = classic
            .map(|game| TagLayout::from_json(common::definitions(game).join("bitmap.json")).unwrap());
        for path in common::walk(&kit.tags(), "bitmap") {
            let bytes = std::fs::read(&path).unwrap();
            let tag = match &layout {
                Some(layout) => read_classic_tag_file(&bytes, layout.clone()).ok(),
                None => TagFile::read_from_bytes(&bytes).ok(),
            };
            let Some(tag) = tag else {
                unreadable.push(path.display().to_string());
                continue;
            };
            read += 1;
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| header(&tag))).is_err() {
                failures.push(path.display().to_string());
            }
        }
    }
    eprintln!("read {read} bitmaps, {} unreadable", unreadable.len());
    for path in unreadable.iter().take(5) {
        eprintln!("  unreadable: {path}");
    }
    assert!(read > 0, "no bitmap was read, so nothing was checked");
    assert!(failures.is_empty(), "{} of {read} panicked, e.g. {:?}", failures.len(), &failures[..failures.len().min(5)]);
}
