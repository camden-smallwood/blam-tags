//! Real authored external-voice fixtures. Everything is decoded in memory.

use blam_audio::media::MediaService;
use blam_audio::media::decode::{BankCache, decode};
use blam_audio::offline::render_offline;
use blam_audio::session::{AudioSession, SessionConfig};
use blam_audio::wwise::{load_now, wem_media};
use blam_audio::{BLOCK_FRAMES, MIX_RATE};
use blam_sim::game::world_clock::{Tick, TickTime};
use blam_sim::sound::sound_commands::{ExternalSourceBinding, SilenceReason, SoundBatch, SoundOp, VoiceParams};
use blam_sim::sound::sound_definitions::{SoundDefinition, SoundReadOptions, read_sound_definition};
use blam_sim::sound::sound_ids::{OwnerId, ProducerKind, RequestId, RoleId, WorldId};
use blam_sim::sound::sound_media::{WemLocation, wwise_package_dir, wwise_short_id};
use blam_sim::sound::sound_world::{EXTERNAL_VOICE_CODEC, EXTERNAL_VOICE_COOKIE};
use blam_sim::tag_files::BackendTags;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

const TAG: &str = r"sound\dialog\combat\masterchief\default\09_involuntary\ass_grabbed";
const EVENT: &str = "play_euv61_masterchief3d";
const LANGUAGE: &str = "english(us)";

fn ass_grabbed(tags: &BackendTags) -> std::sync::Arc<SoundDefinition> {
    let sound = read_sound_definition(tags, TAG, &SoundReadOptions::default());
    assert!(sound.events.external_source && sound.events.override_external_event, "{:?}", sound.notes);
    assert_eq!(sound.events.event.as_deref(), Some(EVENT));
    sound
}

fn binding_for(sound: &SoundDefinition, variant: usize) -> ExternalSourceBinding {
    let row = &sound.events.voice_variants[variant];
    assert!(!row.voice_path.is_empty());
    ExternalSourceBinding {
        cookie: EXTERNAL_VOICE_COOKIE,
        codec: EXTERNAL_VOICE_CODEC,
        file_id: row.file_id,
        variant,
        voice_path: row.voice_path.clone(),
    }
}

#[test]
#[ignore = "needs the Halo 4 kit with English Wwise packages; set BLAM_TEST_H4EK"]
fn halo4_ass_grabbed_external_variants_render_offline() {
    let Some(root) = kit_tags("BLAM_TEST_H4EK") else { return };
    let packages = wwise_package_dir(&root);
    let tags = BackendTags::kit_folder(GameId::Halo4, root, definitions_root());
    let sound = ass_grabbed(&tags);
    let graph = load_now(&packages, Some(LANGUAGE), None).expect("load the Halo 4 English banks");
    let event = sound.events.event.as_deref().unwrap();

    for (variant, file_id, frames) in [(0, 3_999_326_682, 20_072), (2, 3_815_374_908, 21_792)] {
        let binding = binding_for(&sound, variant);
        assert_eq!(binding.file_id, file_id);
        let media = wem_media(&packages, Some(LANGUAGE), file_id, None, WemLocation::External, false);
        let clip = decode(&media, &mut BankCache::new()).expect("decode the selected external WEM");
        assert_eq!((clip.sample_rate, clip.frames), (48_000, frames));
        assert!(clip.samples.iter().any(|sample| sample.abs() > 0.001));

        let world = WorldId { slot: 1, generation: 0 };
        let owner = OwnerId { world, slot: 1, generation: 0 };
        let request = RequestId { world, serial: 1 };
        let role = RoleId { owner, producer: ProducerKind::Audition, ordinal: 0, part: 0 };
        let mut session = AudioSession::new(SessionConfig::default(), MediaService::deterministic());
        session.set_world_game(world, GameId::Halo4);
        session.install_wwise_graph(packages.clone(), Some(LANGUAGE.to_owned()), graph.clone());
        let mut batch = SoundBatch::new(world);
        batch.sequence = 1;
        batch.to = Tick(1);
        batch.push(SoundOp::LoadBanks {
            packages: packages.clone(),
            language: Some(LANGUAGE.to_owned()),
            scenario: None,
            sounds: Vec::new(),
            zone_set: None,
        });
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
        assert!(report.voices.iter().any(|&(_, _, id)| id == media.id), "{report:?}");
        assert!(pcm.iter().all(|sample| sample.is_finite()));
        assert!(pcm.iter().any(|sample| sample.abs() > 0.001), "{report:?}");
    }
}

#[test]
#[ignore = "needs the H2AMP kit without external speech media; set BLAM_TEST_H2AEK"]
fn h2amp_ass_grabbed_reports_missing_external_package_media() {
    let Some(root) = kit_tags("BLAM_TEST_H2AEK") else { return };
    let packages = wwise_package_dir(&root);
    let tags = BackendTags::kit_folder(GameId::Halo2Amp, root, definitions_root());
    let sound = ass_grabbed(&tags);
    let binding = binding_for(&sound, 0);
    assert_eq!(binding.file_id, 3_999_326_682);

    // Probe the package route independently of event registration: the
    // shipped kit packages may lack the event as well as the recording.
    let mut banks = BankCache::new();
    let media = wem_media(&packages, Some(LANGUAGE), binding.file_id, None, WemLocation::External, false);
    let (reason, detail) = decode(&media, &mut banks).expect_err("H2AMP packages must not supply this fixture");
    match banks.wwise(&packages, Some(LANGUAGE)) {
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
