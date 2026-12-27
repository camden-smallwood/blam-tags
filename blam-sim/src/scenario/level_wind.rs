//! The wind of a level, every game.
//!
//! - **Halo CE, Halo 2**: a cluster's weather palette entry names a `wind`
//!   tag, a direction and a strength; effects, flags, antennas and weather
//!   ask for the wind at a point ([`LevelWind::at`]). The state and the
//!   noise are [`wind_halo2`](super::wind_halo2)'s.
//! - **Halo 3 on**: each structure BSP may name a `wind`, the globals name
//!   the default one. The decorators' vertex shaders read it through
//!   constants a view's [`WindClock`] steps.
//! - **Halo 3, ODST cloth and leaves**: the CPU simulation reads the same
//!   procedural wind through [`LevelWind::at`]. It does not use decorator
//!   wind tags and does not depend on the camera's BSP.

use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::TagFunction;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{cross, dot, rotate_about, unit_or_unchanged};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::surroundings::WindUse;
use crate::math::function_definitions::tag_function_at;
use crate::math::random_math::{Random, random_direction3d};
use crate::scenario::level_media::CeFogRegions;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::reference;
use crate::scenario::scenario_zone_state::LoadedBsp;
use crate::scenario::wind_halo2::{PaletteWinds, WindDefinition, WindEntry};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{WeatherPaletteEntry, cluster_palettes};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};

pub use super::wind_halo4::{WindClock, WindRule};

/// The `default bitmaps` row the gusts take without a bitmap of their own.
const DEFAULT_GUST_BITMAP: usize = 10;

/// A `wind` tag of Halo 3 on, finished: the functions of its time and speed
/// (+0 direction, +20 speed, +40 bend, +60 oscillation, +80 frequency), the
/// size of a gust and its bitmap.
#[derive(Debug, Clone)]
pub struct Wind {
    pub(super) direction: Option<TagFunction>,
    pub(super) speed: Option<TagFunction>,
    pub(super) bend: Option<TagFunction>,
    pub(super) oscillation: Option<TagFunction>,
    pub(super) frequency: Option<TagFunction>,
    pub(super) gust_size: f32,
    gust_bitmap: Option<TagReference>,
}

impl RuntimeTag for Wind {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let function = |name: &str| tag_function_at(&root.descend(name)?, "Mapping");
        Ok(Self {
            direction: function("direction"),
            speed: function("speed"),
            bend: function("bend"),
            oscillation: function("oscillation"),
            frequency: function("frequency"),
            // The group's load step: Halo 3 0x1405C7520, ODST 0x140650990,
            // Reach 0x14064D820, Halo 4 0x1406E8B10, H2A 0x1406E7200.
            gust_size: root.real("gust size").clamp(0.001, 1000.0),
            gust_bitmap: reference(root, "gust noise bitmap"),
        })
    }

    fn heap_bytes(&self) -> usize {
        let functions = [&self.direction, &self.speed, &self.bend, &self.oscillation, &self.frequency];
        let functions: usize = functions.into_iter().flatten().map(|function| function.to_bytes().len()).sum();
        functions + self.gust_bitmap.as_ref().map_or(0, |bitmap| bitmap.path.capacity())
    }
}

#[cfg(test)]
impl Wind {
    /// A wind without functions.
    pub(super) fn still(gust_size: f32) -> Self {
        Self { direction: None, speed: None, bend: None, oscillation: None, frequency: None, gust_size, gust_bitmap: None }
    }
}

/// Which entry of the weather palettes blows in a cluster of one BSP.
#[derive(Debug)]
enum ClusterWeather {
    /// Halo CE: each BSP has a palette of its own, `count` entries from
    /// `first` on in the level's list; the fog region of the point wins over
    /// its cluster.
    Halo1 { first: usize, count: usize, regions: CeFogRegions },
    /// Halo 2: rows of the scenario's palette, by cluster.
    Halo2(Vec<Option<usize>>),
}

impl ClusterWeather {
    fn entry(&self, cluster: u16, point: [f32; 3]) -> Option<usize> {
        match self {
            ClusterWeather::Halo1 { first, count, regions } => {
                let entry = regions.weather_at(cluster, point).map(usize::from).filter(|entry| entry < count)?;
                Some(first + entry)
            }
            ClusterWeather::Halo2(clusters) => clusters.get(usize::from(cluster)).copied().flatten(),
        }
    }
}

/// The wind of the level. Halo CE and Halo 2: one state per weather palette
/// entry, stepped at 1/30 s from time 0; the latest 64 steps are kept, and an
/// older moment is read from the oldest of them. Halo 3 on: the forms per
/// BSP; what moves is a [`WindClock`] per view.
#[derive(Debug, Default)]
pub struct LevelWind {
    palette: Option<PaletteWinds>,
    clusters: Vec<(BspIndex, ClusterWeather)>,
    procedural: Option<Mutex<ProceduralWind>>,
    /// By the scenario's `structure bsps`.
    bsps: Vec<Option<Arc<Wind>>>,
    default: Option<Arc<Wind>>,
    default_gusts: Option<TagReference>,
    default_in_bsp: bool,
}

impl LevelWind {
    /// The wind of `scenario` with `bsps` active. A wind that cannot be read
    /// is left out with a note.
    pub fn read(scenario: &ScenarioModel, bsps: &[Arc<LoadedBsp>], tags: &Tags) -> Self {
        // Halo CE's and Halo 2's winds are random walks: a level draws its
        // own, the same each time it is opened.
        let seed = 0x571D_0000 ^ scenario.path.len() as u32;
        match scenario.game {
            GameId::HaloCe => {
                let mut entries = Vec::new();
                let mut clusters = Vec::new();
                for bsp in bsps {
                    let palettes = &bsp.structure.parts.palettes;
                    let Some(environment) = &palettes.halo1 else { continue };
                    let regions = CeFogRegions::read(environment, tags);
                    clusters.push((bsp.index, ClusterWeather::Halo1 { first: entries.len(), count: palettes.weather.len(), regions }));
                    entries.extend(palettes.weather.iter().map(|entry| palette_wind(entry, tags)));
                }
                Self { palette: PaletteWinds::new(entries, seed), clusters, ..Self::default() }
            }
            GameId::Halo2 => {
                let mut entries: Vec<_> = scenario.cluster_palettes.weather.iter().map(|entry| palette_wind(entry, tags)).collect();
                let mut clusters = Vec::new();
                for bsp in bsps {
                    let stored = &bsp.structure.parts.palettes;
                    let palettes = cluster_palettes(scenario, bsp.index, stored);
                    let first = entries.len();
                    if palettes.clusters.iter().any(|cluster| cluster.source.is_none() && cluster.weather.is_some()) {
                        entries.extend(stored.weather.iter().map(|entry| palette_wind(entry, tags)));
                    }
                    let rows = palettes.clusters.iter().map(|cluster| {
                        let row = usize::try_from(cluster.weather?).ok()?;
                        if cluster.source.is_some() {
                            (row < scenario.cluster_palettes.weather.len()).then_some(row)
                        } else {
                            (row < stored.weather.len()).then_some(first + row)
                        }
                    });
                    clusters.push((bsp.index, ClusterWeather::Halo2(rows.collect())));
                }
                Self { palette: PaletteWinds::new(entries, seed), clusters, ..Self::default() }
            }
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
                let form = |wind: &TagReference| tags.noted(tags.runtime::<Wind>(wind, &()));
                let globals = tags.noted(tags.tag((b"matg", r"globals\globals")));
                let rasterizer = tags.noted(tags.tag((b"rasg", r"globals\rasterizer_globals")));
                Self {
                    procedural: matches!(scenario.game, GameId::Halo3 | GameId::Halo3Odst).then(Mutex::default),
                    bsps: scenario.bsps.iter().map(|bsp| bsp.wind.as_ref().and_then(form)).collect(),
                    default: globals.and_then(|globals| reference(globals.root(), "default wind settings")).and_then(|wind| form(&wind)),
                    default_gusts: rasterizer.and_then(|globals| {
                        let rows = globals.root().elements("default bitmaps");
                        reference(*rows.get(DEFAULT_GUST_BITMAP)?, "default bitmaps")
                    }),
                    // Halo 4 (0x1418EDD90) takes the globals' wind if the
                    // camera BSP has no wind reference.
                    default_in_bsp: scenario.game == GameId::Halo4,
                    ..Self::default()
                }
            }
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::default(),
        }
    }

    /// CPU wind at a world-space point, `time` seconds into the level. Halo CE
    /// (0x5E65B0) and Halo 2 return the palette wind in world units per second;
    /// in CE the point's fog region takes precedence over its cluster.
    ///
    /// Halo 3 and ODST return the shared procedural force used by cloth and
    /// leaves. Pass it to those solvers before their own wind scale, without
    /// adding another cloth wind. `cluster`, `point` and the classic palette
    /// flags in `use_` do not affect this force. Repeated queries of the same
    /// moment read the same value, even across views. GPU decorators use
    /// [`Self::at_camera`] and [`WindClock`] instead.
    pub fn at(&self, cluster: Option<ClusterReference>, point: [f32; 3], time: f64, use_: WindUse) -> [f32; 3] {
        if let Some(procedural) = &self.procedural {
            return procedural.lock().unwrap_or_else(PoisonError::into_inner).at(time);
        }
        let entry = cluster.and_then(|cluster| {
            let (_, weather) = self.clusters.iter().find(|(bsp, _)| *bsp == cluster.bsp)?;
            weather.entry(cluster.cluster, point)
        });
        match (&self.palette, entry) {
            (Some(winds), Some(entry)) => winds.at(entry, point, time, use_),
            _ => [0.0; 3],
        }
    }

    /// Halo 3 on: the wind the BSP names.
    pub fn of_bsp(&self, bsp: BspIndex) -> Option<&Arc<Wind>> {
        self.bsps.get(usize::from(bsp))?.as_ref()
    }

    /// Halo 3 on: the globals' `default wind settings`.
    pub fn default_wind(&self) -> Option<&Arc<Wind>> {
        self.default.as_ref()
    }

    /// Texture of the gusts with the camera in `bsp`: its wind's, else row 10
    /// of the rasterizer globals' `default bitmaps`, also in a BSP that names
    /// no wind (Halo 3 0x140C44D30, ODST 0x140CED320).
    pub fn gust_bitmap(&self, bsp: Option<BspIndex>) -> Option<&TagReference> {
        self.at_camera(bsp).and_then(|wind| wind.gust_bitmap.as_ref()).or(self.default_gusts.as_ref())
    }

    /// Halo 3 on: the wind at the camera (Halo 3 0x140C44CC0, ODST
    /// 0x140CED2B0): of the BSP it stands in, in no BSP the globals' default
    /// wind. Halo 4 also takes the globals' wind in a BSP that names none.
    pub fn at_camera(&self, camera: Option<BspIndex>) -> Option<&Arc<Wind>> {
        match camera {
            Some(bsp) if !self.default_in_bsp => self.of_bsp(bsp),
            Some(bsp) => self.of_bsp(bsp).or(self.default_wind()),
            None => self.default_wind(),
        }
    }
}

const PROCEDURAL_TICKS_PER_SECOND: f64 = 30.0;
const PROCEDURAL_HISTORY: usize = 64;
const PROCEDURAL_MAX_CATCH_UP: u64 = 108_000;

/// The cloth wind (Halo 3 0x1409E4280, ODST 0x140A8AB30). Keep one state
/// for the level, independent of how often the solvers request it. A 30 Hz
/// world-time grid stands in for the game's shared frame index; this keeps
/// a paused or secondary view from stepping the random walk again.
#[derive(Debug)]
struct ProceduralWind {
    direction: [f32; 3],
    scale: f32,
    random: Random,
    next_tick: u64,
    forces: [[f32; 3]; PROCEDURAL_HISTORY],
}

impl Default for ProceduralWind {
    fn default() -> Self {
        // The game starts from its shared random stream. Give the preview a
        // repeatable stream of its own.
        Self { direction: [0.0; 3], scale: 0.0, random: Random(1), next_tick: 0, forces: [[0.0; 3]; PROCEDURAL_HISTORY] }
    }
}

impl ProceduralWind {
    fn at(&mut self, time: f64) -> [f32; 3] {
        let tick = u64::from((time.max(0.0) * PROCEDURAL_TICKS_PER_SECOND) as u32);
        self.next_tick = self.next_tick.max(tick.saturating_sub(PROCEDURAL_MAX_CATCH_UP));
        while self.next_tick <= tick {
            self.step(self.next_tick);
            self.next_tick += 1;
        }
        let oldest = self.next_tick.saturating_sub(PROCEDURAL_HISTORY as u64);
        self.forces[tick.max(oldest) as usize % PROCEDURAL_HISTORY]
    }

    fn step(&mut self, tick: u64) {
        let t = tick as f32 * 0.3;
        let mut draw = || self.random.real_random_range(0.0, 1.0);
        if self.direction == [0.0; 3] {
            self.direction = random_direction3d(&mut draw);
        }
        let turn = (t * 0.005).cos();
        let (sin, cos) = (draw() * turn * turn * 0.15).sin_cos();
        self.direction = rotate_about(self.direction, random_direction3d(&mut draw), sin, cos);

        // `real_vector3d_exclude_from_pole_by_angle`: keep the force at least
        // 20 degrees away from world up (0x1409E44CF .. 0x1409E4584).
        let up = [0.0, 0.0, 1.0];
        let angle = dot(up, self.direction).clamp(-1.0, 1.0).acos();
        let minimum = 20.0_f32.to_radians();
        if angle < minimum {
            let axis = unit_or_unchanged(cross(up, self.direction));
            let (sin, cos) = (minimum - angle).sin_cos();
            self.direction = unit_or_unchanged(rotate_about(self.direction, axis, sin, cos));
        }

        let slow = (t * 0.0001).cos();
        let drift = ((t * 0.005).sin() * 0.01 * slow
            + (t * 0.001).cos() * (t * 0.0006).cos() * 0.01 * slow) * 0.4;
        self.scale = (self.scale + drift).clamp(-0.1, 0.1);
        let strength = (self.scale.abs() + 0.0075) * 0.4 * 0.2;
        self.forces[tick as usize % PROCEDURAL_HISTORY] = self.direction.map(|axis| axis * strength);
    }
}

/// The wind a weather palette entry names. `None`: none, or its tag cannot
/// be read.
fn palette_wind(entry: &WeatherPaletteEntry, tags: &Tags) -> Option<WindEntry> {
    let definition = tags.noted(tags.runtime::<WindDefinition>(entry.wind.as_ref()?, &()))?;
    Some(WindEntry { definition: *definition, direction: entry.wind_direction, magnitude: entry.wind_magnitude })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloth_and_leaves_share_one_world_time_wind_even_without_a_wind_tag() {
        let level = LevelWind { procedural: Some(Mutex::default()), ..LevelWind::default() };
        let sample = |time| level.at(None, [0.0; 3], time, WindUse::default());
        let initial = sample(0.0);
        assert_ne!(initial, [0.0; 3]);
        let later = sample(1.0);
        assert_ne!(initial, later);
        let elsewhere = level.at(Some(ClusterReference { bsp: 1, cluster: 2 }), [20.0, 30.0, 40.0], 1.0, WindUse { simple: true, damped: true });
        assert_eq!(later, elsewhere);
        assert_eq!(initial, sample(0.0), "a second consumer reads the earlier state");
        assert_eq!(later, sample(1.0));
        assert!(level.at_camera(None).is_none(), "decorators have no wind tag");
        assert_eq!(LevelWind::default().at(None, [0.0; 3], 1.0, WindUse::default()), [0.0; 3]);
    }

    /// The default wind blows outside the BSPs only: a BSP that names none has
    /// none, and still takes the default gusts.
    #[test]
    fn a_bsp_without_a_wind_has_none() {
        let gusts = |path: &str| Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.to_owned() });
        let wind = |path: &str| Some(Arc::new(Wind { gust_bitmap: gusts(path), ..Wind::still(1.0) }));
        let level = LevelWind { bsps: vec![wind("own"), None], default: wind("default"), default_gusts: gusts("fallback"), ..LevelWind::default() };
        let path = |bsp| level.gust_bitmap(bsp).map(|bitmap| bitmap.path.as_str());
        assert!(level.at_camera(Some(0)).is_some() && level.at_camera(Some(1)).is_none());
        assert!(level.at_camera(None).is_some());
        assert_eq!((path(Some(0)), path(Some(1)), path(None)), (Some("own"), Some("fallback"), Some("default")));

        let halo4 = LevelWind { default_in_bsp: true, ..level };
        assert_eq!(halo4.gust_bitmap(Some(1)).map(|bitmap| bitmap.path.as_str()), Some("default"));
        assert!(halo4.at_camera(Some(1)).is_some_and(|wind| Arc::ptr_eq(wind, halo4.default_wind().expect("global wind"))));
    }
}
