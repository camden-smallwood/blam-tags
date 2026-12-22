//! Ares `main/main_game` (`main_game_load_map`): a scenario's level loaded
//! and its scene built.
//!
//! A load reads the scenario's level through [`BackendTags`] with
//! `blam_sim::scenario::scenario_zone_state::level_load` (Sapien's initial
//! selection, or the zone set or BSP picked), builds its scene (a Halo 3
//! level's with its game frame: materials resolved and their passes
//! translated here, never on a host's UI thread). The host hands in the
//! tag provider (its store, its open documents) and runs the load where it
//! likes (Baboon: a worker job).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use blam_sim::objects::object_placement::CreationOptions;
use blam_sim::scenario::scenario_edit_sync::OdstPlacementRefresh;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::scenario::scenario_level_assembly::{AssemblyOptions, Halo3LevelAssembly, halo3_level_assembly_with_objects};
use blam_sim::scenario::scenario_zone_state::{Level, LevelError, level_load};
use blam_sim::tag_files::BackendTags;
use blam_tags::TagFile;
use blam_tags::game::GameId;

use crate::render::render_structure::{LevelScene, build_halo3_level_scene_through, build_level_scene};
use blam_sim::scenario::scenario_level_assembly_odst::{
    OdstLevelAssembly, odst_level_assembly_with,
};
use crate::render::views::render_player_view::LevelSource;
/// What to load.
#[derive(Clone)]
pub struct LevelRequest {
    /// The kit's tags folder.
    pub tags_root: PathBuf,
    /// The kit's root folder as the kit names it (`KitLayout::root`). None:
    /// the tags folder's parent, as a kit is laid out by default.
    pub kit_root: Option<PathBuf>,
    pub game: GameId,
    pub definitions_root: PathBuf,
    /// The scenario's tag path, `\`-separated, without its extension.
    pub scenario: String,
    /// The editor's copy of the scenario, unsaved edits and all.
    pub document: Option<TagFile>,
    /// `None`: Sapien's initial selection.
    pub selection: Option<BspSelection>,
    /// The host the level is read and drawn for.
    pub host: crate::host::Host,
}

/// A loaded level and its scene.
pub struct LoadedLevel {
    /// Unique per load: the GPU keeps the level's buffers by it.
    pub id: u64,
    pub level: Level,
    /// A Halo 3 level's assembly (E-H): palettes, atmosphere, camera fx, and
    /// what the placement and layer builders read.
    pub assembly: Option<Halo3LevelAssembly>,
    pub scene: Arc<LevelScene>,
    pub selection: Option<BspSelection>,
    pub elapsed: Duration,
    /// Tags read, as `group:path`: the level's in order, then each tag the
    /// scene's own readers asked for.
    pub reads: Vec<String>,
    /// An ODST level's own: its vision mode and VISR classes (O-E).
    pub odst: Option<OdstLoaded>,
    /// Wall time per load step (engine load, assembly, scene and its
    /// dressing's own steps), in order.
    pub steps: Vec<(&'static str, Duration)>,
    /// The scenario's first player starting location: where it stands and
    /// the yaw it faces (radians), if it has one.
    pub spawn: Option<([f32; 3], f32)>,
    /// The editor's subject table (P1-E) as the engine merges the level:
    /// the overlays' markers and the P2 cards' lists. `None` when it would
    /// not read (a warning says why).
    pub subjects: Option<Arc<blam_sim::scenario::scenario_subjects::SubjectTable>>,
    /// The AI layout's shapes (P2-F) as the engine merges the level: zones, areas, hints, patrols.
    pub ai_shapes: Option<Arc<blam_sim::scenario::scenario_ai_shapes::AiShapes>>,
    /// The kit it was read from: a single-object rebuild (P3-C/P3-F) reads
    /// the edited object's tags from it.
    pub source: LevelSource,
    /// What the load's parsed-program memo did (LOAD-PERF C).
    pub memo: blam_shade::hlsl::program_memo::MemoStats,
}

/// What an ODST load keeps beyond Halo 3's assembly.
pub struct OdstLoaded {
    pub vision_mode: Option<blam_sim::scenario::scenario_level_assembly_odst::VisionModeInUse>,
    pub visr_classes: Vec<blam_sim::scenario::scenario_level_assembly_odst::VisrClass>,
    pub warnings: Vec<String>,
}

/// What a load sends back.
pub type LevelLoadResult = Result<Arc<LoadedLevel>, String>;

/// What a load stopped by its cancel flag answers.
pub const LOAD_CANCELLED: &str = "the level load was cancelled";

static NEXT_LEVEL_ID: AtomicU64 = AtomicU64::new(1);

/// Why a level didn't load, for the panel.
pub fn describe_level_error(error: &LevelError) -> String {
    format!("{error:?}")
}

/// Load `request` now, on this thread, reading through `provider` (the
/// host's store with its open documents: the scenario's own copy is
/// `request.document`). Every HLSL program the load parses is kept for the
/// load's other readers (LOAD-PERF C); with `reflection_only` its materials
/// bind from their parameters with no translation (LOAD-PERF E3). Stops
/// with [`LOAD_CANCELLED`] at the next step after `cancel` is set (each
/// step itself runs to its end).
pub fn load_level_through(
    request: LevelRequest,
    creation: &CreationOptions,
    cancel: &std::sync::atomic::AtomicBool,
    provider: BackendTags,
    reflection_only: bool,
) -> LevelLoadResult {
    load_level_through_refresh(request, creation, cancel, provider, reflection_only, None)
}

/// Load after a document edit, preserving ODST's live placements across
/// the host's rebuild. A fresh load or a change of zone set passes `None`.
pub fn load_level_through_refresh(
    request: LevelRequest,
    creation: &CreationOptions,
    cancel: &std::sync::atomic::AtomicBool,
    provider: BackendTags,
    reflection_only: bool,
    refresh: Option<&OdstPlacementRefresh>,
) -> LevelLoadResult {
    let (loaded, memo) =
        blam_shade::hlsl::program_memo::with_level_memo(reflection_only, || load_with_placements(request, creation, cancel, provider, refresh));
    loaded.map(|mut loaded| {
        if let Some(level) = Arc::get_mut(&mut loaded) {
            level.memo = memo;
        }
        loaded
    })
}

/// Load `request` now, on this thread, from the kit's tags folder. A level
/// opens as the game has it with no scripts running: what its scenario
/// places, nothing a script would create (the owner's decision,
/// 2026-12-10).
#[cfg(any(test, feature = "test-support"))]
pub fn load_level(request: LevelRequest) -> LevelLoadResult {
    load_level_with(request, &CreationOptions::default())
}

/// [`load_level`] with the engine's creation options (the game-mode
/// filter, not-automatically-created objects).
#[cfg(any(test, feature = "test-support"))]
pub fn load_level_with(request: LevelRequest, creation: &CreationOptions) -> LevelLoadResult {
    load_level_cancellable(request, creation, &std::sync::atomic::AtomicBool::new(false))
}

/// [`load_level_with`], stopping with [`LOAD_CANCELLED`] at the next step
/// after `cancel` is set.
#[cfg(any(test, feature = "test-support"))]
pub fn load_level_cancellable(request: LevelRequest, creation: &CreationOptions, cancel: &std::sync::atomic::AtomicBool) -> LevelLoadResult {
    let provider = BackendTags::kit_folder(request.game, &request.tags_root, &request.definitions_root);
    load_level_through(request, creation, cancel, provider, true)
}

/// Halo 4's level dress reads through the level's host: the level's tags as
/// its loose kit's, a loader with Game Shaders, a bitmap read as the host's
/// export reads it.
struct LevelH4Host(crate::host::Host);

impl crate::render::views::render_player_view_halo4::H4LevelHost for LevelH4Host {
    fn level_tags(&self, source: &LevelSource) -> BackendTags {
        source.tags()
    }

    fn loader(&self, source: &blam_tags::tag_file_backends::TagSource) -> blam_sim::tag_files::tag_loader::TagLoader {
        crate::host::loader(&self.0, source)
    }

    fn bitmap_loads(&self, source: &blam_tags::tag_file_backends::TagSource, path: &str) -> bool {
        self.0.read_tag(source, path, "bitmap", *b"bitm").is_ok()
    }
}

pub fn load_level_memoized(request: LevelRequest, creation: &CreationOptions, cancel: &std::sync::atomic::AtomicBool, provider: BackendTags) -> LevelLoadResult {
    load_with_placements(request, creation, cancel, provider, None)
}

fn load_with_placements(
    request: LevelRequest,
    creation: &CreationOptions,
    cancel: &std::sync::atomic::AtomicBool,
    mut provider: BackendTags,
    refresh: Option<&OdstPlacementRefresh>,
) -> LevelLoadResult {
    let stopped = || -> Result<(), String> {
        if cancel.load(Ordering::Relaxed) { Err(LOAD_CANCELLED.to_owned()) } else { Ok(()) }
    };
    stopped()?;
    let started = Instant::now();
    let LevelRequest { tags_root, kit_root, game, definitions_root, scenario, document, selection, host } = request;
    if let Some(document) = document {
        provider = provider.with_document("scenario", &scenario, document);
    }
    let mut timings = crate::render::render_structure::Timings::start();
    let mut level = level_load(&provider, &scenario, selection, creation)
        .map_err(|error| describe_level_error(&error))?;
    if let Some(refresh) = refresh {
        // Bounds, attachment masks and active collision now belong to the
        // new document. Assembly, effects, picking and sound must all see
        // the same post-edit object list.
        refresh.apply(&mut level, creation)?;
    }
    timings.step("engine level_load");
    stopped()?;
    // The subject table as the engine merges the level (P1-E), for the
    // overlays and the P2 cards.
    let subjects = match blam_sim::scenario::scenario_subjects::read_subjects_merged(&provider, &scenario) {
        Ok(table) => Some(Arc::new(table)),
        Err(error) => {
            level.warnings.push(format!("the scenario's markers did not read: {error:?}"));
            None
        }
    };
    timings.step("subject table");
    let ai_shapes = match blam_sim::scenario::scenario_ai_shapes::read_ai_shapes_merged(&provider, &scenario) {
        Ok(shapes) => Some(Arc::new(shapes)),
        Err(error) => {
            level.warnings.push(format!("the scenario's AI layout did not read: {error:?}"));
            None
        }
    };
    timings.step("AI shapes");
    stopped()?;
    // The game frame's assembly (every builder: object lighting, decals,
    // decorators), materials and layers are read and translated here, on
    // the worker.
    // The scene's readers open the store for themselves: through this host
    // they read the provider's copies too (the edited scenario above all), so
    // the dressing is of the same tags as the level.
    let documents = provider.share_documents();
    let source = LevelSource { tags_root, game, definitions_root, kit_root, host: host.for_load(documents.clone()) };
    let (assembly, mut scene, odst) = if level.scenario.game == GameId::Halo3Odst {
        // ODST (O-E): ODST's assembly over what the scenario places.
        let warnings = Vec::new();
        let odst = odst_level_assembly_with(&level, &provider, &AssemblyOptions::default());
        timings.step("odst level assembly (engine)");
        let scene = build_halo3_level_scene_through(&level, &source, &odst.assembly, Some(&odst), &provider);
        timings.step("scene build and dressing");
        let OdstLevelAssembly { assembly, vision_mode, visr_classes } = odst;
        (Some(assembly), scene, Some(OdstLoaded { vision_mode, visr_classes, warnings }))
    } else if level.scenario.game == GameId::HaloReach {
        let assembly = blam_sim::scenario::scenario_level_assembly_reach::reach_level_assembly(&level, &provider);
        timings.step("reach level assembly (engine)");
        let scene = crate::render::views::render_player_view_reach::build_reach_level_scene(&level, &source, &assembly);
        timings.step("scene build and dressing");
        (None, scene, None)
    } else if matches!(level.scenario.game, GameId::Halo4 | GameId::Halo2Amp) {
        let scene = crate::render::views::render_player_view_halo4::build_halo4_level_scene_through(
            &level, &source, &LevelH4Host(source.host.clone()), &mut provider,
        );
        timings.step("scene build and dressing");
        (None, scene, None)
    } else if level.scenario.game == GameId::Halo2 {
        let assembly = blam_sim::scenario::scenario_level_assembly_halo2::halo2_level_assembly(&level, &provider);
        timings.step("halo2 level assembly (engine)");
        let scene = crate::render::views::render_player_view_halo2::build_halo2_level_scene(&level, &source, &assembly);
        timings.step("scene build and dressing");
        (None, scene, None)
    } else if level.scenario.game == GameId::HaloCe {
        let assembly = blam_sim::scenario::scenario_level_assembly_halo1::halo1_level_assembly(&level, &provider);
        timings.step("halo1 level assembly (engine)");
        let scene = crate::render::views::render_player_view_halo1::build_halo1_level_scene(&level, &source, assembly);
        timings.step("scene build and dressing");
        level.warnings.extend(scene.ce.as_ref().and_then(|ce| crate::render::views::render_player_view_halo1::plain_warning(&ce.notes)));
        (None, scene, None)
    } else {
        // The object lighting rays meet the placed objects (OBJLIGHT); the
        // scene's effects reuse the same placement from the assembly.
        let assembly = (level.scenario.game == GameId::Halo3).then(|| {
            let objects = blam_sim::physics::collision_models::ObjectCollision::build(&level, &source.tag_source(), source.game);
            halo3_level_assembly_with_objects(&level, &provider, &AssemblyOptions::default(), Some(Arc::new(objects)))
        });
        timings.step("halo3 level assembly (engine)");
        let scene = match &assembly {
            Some(assembly) => build_halo3_level_scene_through(&level, &source, assembly, None, &provider),
            None => build_level_scene(&level),
        };
        timings.step("scene build and dressing");
        (assembly, scene, None)
    };
    stopped()?;
    let spawn = blam_sim::game::players::first_player_spawn(&provider, &scenario);
    scene.walk = crate::render::render_visibility::LevelWalk::with_doors(blam_sim::visibility::visibility_doors_level::level_doors(&level, &provider));
    timings.step("door state");
    let scene = Arc::new(scene);
    let mut steps = timings.done();
    // The dressing's own steps, inside "scene build and dressing".
    if let Some(halo3) = &scene.halo3 {
        steps.extend_from_slice(&halo3.timings);
    }
    if let Some(reach) = &scene.reach {
        steps.extend_from_slice(&reach.timings);
    }
    if let Some(halo4) = &scene.halo4 {
        steps.extend_from_slice(&halo4.timings);
    }
    if let Some(halo2) = &scene.halo2 {
        steps.extend_from_slice(&halo2.timings);
    }
    if let Some(ce) = &scene.ce {
        steps.extend_from_slice(&ce.timings);
    }
    let mut reads = provider.take_reads();
    reads.extend(documents.finish());
    Ok(Arc::new(LoadedLevel {
        id: NEXT_LEVEL_ID.fetch_add(1, Ordering::Relaxed),
        level,
        assembly,
        scene,
        selection,
        elapsed: started.elapsed(),
        reads,
        odst,
        steps,
        spawn,
        subjects,
        ai_shapes,
        source: LevelSource { host, ..source },
        memo: Default::default(),
    }))
}

impl LoadedLevel {
    /// Where the view starts: at the first player spawn, at a standing
    /// eye's height and facing its way, else above and off the structure
    /// ([`starting_camera`](crate::render::render_structure::starting_camera)).
    pub fn start_camera(&self) -> blam_sim::camera::flying_camera::FlyingCamera {
        let overview = crate::render::render_structure::starting_camera(&self.scene.scene);
        let Some((position, yaw)) = self.spawn else { return overview };
        /// A standing biped's eye above its feet, in world units.
        const EYE_HEIGHT: f32 = 0.62;
        blam_sim::camera::flying_camera::FlyingCamera {
            position: crate::render::render_structure::point3d([position[0], position[1], position[2] + EYE_HEIGHT]),
            yaw,
            pitch: 0.0,
            // Walking pace, not the overview's crossing speed.
            speed: overview.speed.min(4.0),
            ..overview
        }
    }
}
