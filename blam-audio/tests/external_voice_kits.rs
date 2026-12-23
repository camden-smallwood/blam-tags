//! Real authored external-voice fixtures. Everything is decoded in memory.

use std::path::Path;
use std::sync::Arc;

use blam_audio::media::decode::decode;
use blam_audio::media::{BanksState, LibraryConfig, MediaLibrary, MediaService};
use blam_audio::offline::render_offline;
use blam_audio::session::{AudioSession, SessionConfig};
use blam_audio::wwise::{WwisePackages, wem_media};
use blam_audio::{BLOCK_FRAMES, MIX_RATE};
use blam_sim::game::world_clock::{Tick, TickTime};
use blam_sim::sound::sound_banks::{BankRequest, BankScope};
use blam_sim::sound::sound_commands::{SilenceReason, SoundBatch, SoundOp, VoiceParams};
use blam_sim::sound::sound_definitions::{SoundDefinition, SoundParams};
use blam_sim::sound::sound_ids::{OwnerId, ProducerKind, RequestId, RoleId, WorldId};
use blam_sim::sound::sound_media::{PlannedMedia, WemLocation, wwise_package_dir, wwise_short_id};
use blam_sim::tag_files::TagKit;
use blam_sim::tag_files::test_kits::{kit, kit_root};
use blam_tags::game::GameId;

const TAG: &str = r"sound\dialog\combat\masterchief\default\09_involuntary\ass_grabbed";
const EVENT: &str = "play_euv61_masterchief3d";
const LANGUAGE: &str = "english(us)";

fn ass_grabbed(kit: &TagKit) -> Arc<SoundDefinition> {
    let sound = kit.tags().runtime::<SoundDefinition>(("sound", TAG), &SoundParams::default()).expect("the sound reads");
    assert!(sound.events.external_source && sound.events.override_external_event, "{:?}", sound.notes);
    assert_eq!(sound.events.event.as_deref(), Some(EVENT));
    sound
}

/// A library that does everything in the call.
fn library() -> MediaLibrary {
    MediaLibrary::new(LibraryConfig { workers: 0, ..LibraryConfig::default() })
}

/// Every bank of the packages.
fn all_banks(packages: &Path) -> Arc<BankRequest> {
    Arc::new(BankRequest { packages: Arc::from(packages), language: Some(Arc::from(LANGUAGE)), scope: BankScope::All, packs: None })
}

/// The recording an external source of `file_id` binds.
fn external(packages: &Path, file_id: u32) -> PlannedMedia {
    PlannedMedia { media: Arc::new(wem_media(packages, Some(LANGUAGE), file_id, None, WemLocation::External, false)), localized: None }
}

#[test]
#[ignore = "needs the Halo 4 kit with English Wwise packages; set BLAM_TEST_H4EK"]
fn halo4_ass_grabbed_external_variants_render_offline() {
    let (Some(root), Some(kit)) = (kit_root(GameId::Halo4), kit(GameId::Halo4)) else { return };
    let packages = wwise_package_dir(&root);
    let sound = ass_grabbed(&kit);
    let library = library();
    let every_bank = all_banks(&packages);
    // Held, so that both sessions play from the same banks.
    let banks = library.banks(&every_bank, None);
    assert!(matches!(banks, BanksState::Ready(_)), "load the Halo 4 English banks");
    let event = sound.events.event.as_deref().unwrap();

    for (variant, file_id, frames) in [(0, 3_999_326_682, 20_072), (2, 3_815_374_908, 21_792)] {
        let binding = sound.events.external_voice_binding(variant).expect("the variant names a recording");
        assert_eq!(binding.file_id, file_id);
        let planned = external(&packages, file_id);
        let clip = decode(&planned, &library).expect("decode the selected external WEM");
        assert_eq!((clip.sample_rate, clip.frames), (48_000, frames));
        assert!((0..clip.samples.len()).step_by(65536).any(|start|
            clip.samples.read(start..(start + 65536).min(clip.samples.len())).iter().any(|sample| sample.unsigned_abs() > 32)));

        let world = WorldId { slot: 1, generation: 0 };
        let owner = OwnerId { world, slot: 1, generation: 0 };
        let request = RequestId { world, serial: 1 };
        let role = RoleId { owner, producer: ProducerKind::Audition, ordinal: 0, part: 0 };
        let mut session = AudioSession::new(SessionConfig::default(), MediaService::new(library.clone()));
        session.set_world_game(world, GameId::Halo4);
        let mut batch = SoundBatch::new(world);
        batch.sequence = 1;
        batch.to = Tick(1);
        batch.push(SoundOp::LoadBanks(Arc::clone(&every_bank)));
        batch.push(SoundOp::SetSwitch {
            owner,
            group: wwise_short_id("player_type"),
            value: wwise_short_id("non_player"),
        });
        batch.push(SoundOp::PostEvent {
            request,
            role,
            at: TickTime::at(Tick(0)),
            event_id: wwise_short_id(event),
            event_name: event.to_owned(),
            voice: VoiceParams::default(),
            external: Some(binding),
        });
        assert!(session.submit(batch).is_ok());
        let pcm = render_offline(&mut session, u64::from(MIX_RATE), BLOCK_FRAMES);
        let reports = session.wwise_reports(world);
        let report = reports.iter().find(|report| report.playing == request).expect("external post report");
        assert!(report.voices.iter().any(|&(_, _, id)| id == planned.media.id), "{report:?}");
        assert!(pcm.iter().all(|sample| sample.is_finite()));
        assert!(pcm.iter().any(|sample| sample.abs() > 0.001), "{report:?}");
    }
}

#[test]
#[ignore = "needs the H2AMP kit without external speech media; set BLAM_TEST_H2AEK"]
fn h2amp_ass_grabbed_reports_missing_external_package_media() {
    let (Some(root), Some(kit)) = (kit_root(GameId::Halo2Amp), kit(GameId::Halo2Amp)) else { return };
    let packages = wwise_package_dir(&root);
    let sound = ass_grabbed(&kit);
    let binding = sound.events.external_voice_binding(0).expect("the variant names a recording");
    assert_eq!(binding.file_id, 3_999_326_682);

    // Probe the package route independently of event registration: the
    // shipped kit packages may lack the event as well as the recording.
    let (reason, detail) = decode(&external(&packages, binding.file_id), &library()).expect_err("H2AMP packages must not supply this fixture");
    match WwisePackages::open(&all_banks(&packages)) {
        Ok(_) => {
            assert_eq!(reason, SilenceReason::MissingPackageEntry, "{detail}");
            assert!(detail.contains("3999326682.wem"), "{detail}");
        }
        Err((open_reason, _)) => {
            assert_eq!(open_reason, SilenceReason::BankUnavailable);
            assert_eq!(reason, SilenceReason::BankUnavailable, "{detail}");
        }
    }
}
