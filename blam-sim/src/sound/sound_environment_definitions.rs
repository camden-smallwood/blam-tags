//! Ares `sound/sound_environment_definitions` and the listener's
//! environment: which background sound and which room (reverb) the
//! listener's location selects, per game (spec §8.1; acoustics.md;
//! native.md §3; reach-transition-gate.md; reach-cluster-defaults.md;
//! h2-rooms.md; h2-camera.md; environment-producers.md).
//!
//! The plan joins, once per prepared scene, what the level's forms say of
//! its active BSPs ([`crate::sound::structure_sound`]: palettes, cluster
//! labels, acoustic sectors and transitions, and which game keeps them
//! where); the host supplies the listener's BSP and cluster each step
//! ([`listener_cluster`] computes it from the level).
//!
//! **Labels, per game**:
//!
//! - Halo CE: each BSP's own palettes, appended to the plan's lists.
//! - Halo 2: the scenario's palettes, the labels from the scenario's record
//!   of the BSP. A BSP with no record keeps its own palettes and labels, as
//!   for Halo CE.
//! - Halo 3 on: one index selects both the background and the room, so
//!   [`EnvironmentPlan::backgrounds`] and [`EnvironmentPlan::environments`]
//!   are parallel. The labels are the scenario's cluster data by tool's
//!   build rule ([`cluster_palettes`]); from Reach on a record's `default
//!   acoustic palette` stands for a NONE label (reach-cluster-defaults.md:
//!   `0x140128E00`).
//!
//! Selection: Halo CE by the listener's cluster; Halo 2, Halo 3 and ODST by
//! the listener's cluster and its acoustic group's portals (the nearest
//! other palettes within their cutoffs: Ares
//! `game_sound_find_cluster_attributes`, h2-groups.md, h3-guardian.md);
//! Reach and the Halo 4 family transition → sector → cluster, the cluster
//! fallback again through the group's portals (native.md §3; Reach MCC
//! `0x1401F4070` calling `0x14015CAC0`, `0x14015CA40`, `0x14015C460`;
//! grind.md `0x14017f090`). Three outcomes are kept apart: an unresolved
//! lookup (no lookup ran: keep the last state), outside every active BSP (a
//! real result: nothing selected) and a real all-`NONE` result. The world
//! asks with the observer's held cluster ([`ListenerCluster::observe`]), so
//! a camera that leaves the map stays in the cluster it left; outside comes
//! up only until the first cluster is found after the structures changed.
//!
//! Each selection carries up to two ambience and two reverb palettes with
//! their distances and the disc (portal or transition face) the secondary is
//! heard through; [`crate::sound::sound_environment_state`] turns them into
//! slewed background loops and reverb slots.
//!
//! Halo CE's selection is a priority contest (Sapien MCC `0x4B4A30`, read
//! from the executable; acoustics.md, environment-producers.md B30): the
//! winning priority starts at −32768; the listener's fog region's fog
//! (`0x4B4090` → `0x4B41C0`, [`EnvironmentPlan::ce_listener_fog`]) is tried
//! first, then the cluster's environment; a candidate needs a `sound
//! environment` and a **strictly greater** `priority` (the environment
//! tag's short at +4) to replace the winner, so the fog wins a tie. The
//! winner supplies both the background and the environment (a cluster with
//! no environment selects nothing), and [`EnvironmentSelection::underwater`]
//! is the winning fog's `is water` (the stepping mode
//! [`crate::sound::sound_environment_state::RoomSlots`] keys on).
//!
//! Not modeled: Halo 4's sector `flags` and `occlusion value` (meaning
//! not read), and the cross-BSP seam neighbors of a group (Ares walks one
//! BSP's portals).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{cross, dot, minus as sub};
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_fog_halo1::fog_definition_read;
use crate::scenario::scenario::ScenarioClusterData;
use crate::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, Halo1FogPlane};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::sound::sound_classes::SoundTables;
use crate::sound::sound_commands::{ListenerState, RoomParams};
use crate::sound::sound_obstruction::H2ClusterDistances;
use crate::sound::sound_rules::SoundRules;
use crate::sound::structure_sound::{RoomDefinition, StructureSound};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{cluster_data_source, cluster_palettes};
use crate::structures::structures::StructureBspModel;
use crate::tag_files::Tags;

/// A background sound palette entry.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BackgroundSound {
    pub name: String,
    /// The `sound_looping` that plays while the listener is in a cluster
    /// naming it.
    pub looping: Option<String>,
    /// The inside layer (H2 `inside cluster sound`), played when inside.
    pub inside: Option<String>,
    /// `scale flags` / cutoff distance and interpolation speed, where read.
    pub cutoff_distance: f32,
    /// In 1/s. Halo 3 on store an `interpolation time` in seconds, read
    /// here as its reciprocal. Halo 2's field is labelled `interpolation
    /// speed:1/sec`, but the game divides the update's time by it: it is a
    /// time in seconds, read here as its reciprocal too (`0x4537A0`,
    /// `0x44F4A0`). 0: none stored (or a time near
    /// zero); the consumer's default applies (Ares
    /// `game_sound.cpp:5482–5494`: two seconds).
    pub interpolation_speed: f32,
    /// Whether the distance scale applies: a nondegenerate (positive)
    /// cutoff. H2 `0x5B68E0` eases `clamp(distance / cutoff)` only for a
    /// nondegenerate cutoff; Reach's secondary target likewise needs a
    /// positive cutoff (reach-ambience-reentry.md).
    pub scale_with_distance: bool,
    /// Halo 2's `interior`, `portal` and `exterior scale` when the row sets
    /// `override default scale` (scale flags bit 0, palette +88..+100;
    /// acoustics.md H2 `0x5B68E0`); `None`: the default scales (1).
    pub scales: Option<[f32; 3]>,
    /// Halo 2's `scale with weather intensity` (scale flags bit 3): the
    /// row's interior, portal and exterior scales follow the current
    /// weather intensity (weather-writers.md, environment-producers.md:
    /// all eight tested rows; unflagged rows stay at their scales). That is
    /// 1 when a level starts (`0x6AAC59`) and only a script changes it
    /// (`weather_change_intensity`), so the preview shows it only.
    pub scale_with_weather: bool,
    /// Halo 2's `use adjacent cluster as portal scale` and `use adjacent
    /// cluster as exterior scale` (scale flags bits 1 and 2, `+88 & 2` and
    /// `+88 & 4`), `[portal, exterior]`: the primary entry takes that
    /// scale from the palette it shares its background with
    /// ([`Halo2TrackedBackground`]). False elsewhere.
    pub adjacent_scales: [bool; 2],
    /// Reach on: the ambience's `weather sound` ("plays when rain is
    /// active, weather rate gets applied to scale"): a second loop on the
    /// row whose scale is the scene's published rain amount
    /// ([`crate::sound::sound_world::SoundStep::rain`]; weather-writers.md
    /// "Reach: use `RainParameters.amount`", weather-order.md "Reach M10":
    /// interior + rain while the amount is positive). `None` where the
    /// layout has no such field (Halo CE through ODST).
    pub weather_sound: Option<String>,
    /// Reach on: the ambience's `entry sound` ("plays when entering this
    /// area") and `exit sound` ("plays when leaving this area"), one-shots
    /// the listener's palette history plays on a change of row: the new
    /// row's entry first, then the old row's exit (environment-producers.md
    /// "Listener history", acoustics.md #18). `None` where the layout has
    /// no such field (Halo CE through ODST palettes).
    pub entry: Option<String>,
    pub exit: Option<String>,
}

/// A Halo 4 / H2AMP `sound_environment`'s Wwise environment (`reverb
/// settings`: `Environment name`, `Wet mix value`, `Player wet mix value`):
/// the aux bus a send feeds is the FNV-1 short id of the name (wwise.md;
/// valhalla-rooms.md: the hallway send on bus `632662379`; h2amp-rooms.md).
#[derive(Debug, Clone, PartialEq)]
pub struct WwiseAux {
    pub name: String,
    pub bus: u32,
    /// The ordinary send level (`0..=1`).
    pub wet: f32,
    /// The player's send level; the preview's listener is not a player
    /// unit, so it is read for the inspector only.
    pub player_wet: f32,
}

/// A sound environment palette entry (a room).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnvironmentEntry {
    pub name: String,
    /// The `sound_environment` tag.
    pub environment: Option<String>,
    pub room: Option<RoomParams>,
    /// Halo 4 / H2AMP: the Wwise environment the room sends to.
    pub aux: Option<WwiseAux>,
    pub cutoff_distance: f32,
    /// In 1/s, as [`BackgroundSound::interpolation_speed`].
    pub interpolation_speed: f32,
    /// Halo CE: the environment tag's block in tag units (its priority and
    /// the twelve values the game steps); `None` for the other titles or a
    /// tag that did not read.
    pub ce: Option<CeSoundEnvironment>,
    /// Reach on: the environment tag's `lowpass settings` (the forced
    /// low-pass; a positive cutoff forces it, acoustic-dsp.md §3). `None`
    /// where the layout has no such struct (the legacy layout of
    /// `underwater.sound_environment`: never read past it).
    pub forced_lowpass: Option<FilterPair>,
}

/// One low-pass filter setting: cutoff in Hz and output gain in dB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterPair {
    pub cutoff_hz: f32,
    pub gain_db: f32,
}

/// Reach's two listener filter pairs: obstruction and occlusion (`sound_mix`
/// `default transmission settings`, the order of the state's four floats at
/// `+624`; reach-reverb-device.md).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterPairs {
    pub obstruction: FilterPair,
    pub occlusion: FilterPair,
}

impl FilterPairs {
    /// The executable's fallback when globals name no `sound_mix`
    /// (`0x1401F49C0`: 1,000 Hz / −6 dB and 500 Hz / −10 dB; acoustic-dsp.md
    /// §3).
    pub const FALLBACK: FilterPairs = FilterPairs { obstruction: FilterPair { cutoff_hz: 1000.0, gain_db: -6.0 }, occlusion: FilterPair { cutoff_hz: 500.0, gain_db: -10.0 } };

    /// Both pairs set to one forced filter.
    pub fn both(pair: FilterPair) -> FilterPairs {
        FilterPairs { obstruction: pair, occlusion: pair }
    }

    /// `(obstruction Hz, obstruction dB, occlusion Hz, occlusion dB)`.
    pub fn values(&self) -> [f32; 4] {
        [self.obstruction.cutoff_hz, self.obstruction.gain_db, self.occlusion.cutoff_hz, self.occlusion.gain_db]
    }

    pub fn from_values(v: [f32; 4]) -> FilterPairs {
        FilterPairs { obstruction: FilterPair { cutoff_hz: v[0], gain_db: v[1] }, occlusion: FilterPair { cutoff_hz: v[2], gain_db: v[3] } }
    }
}

impl Default for FilterPairs {
    fn default() -> FilterPairs {
        FilterPairs::FALLBACK
    }
}

/// A Halo CE `sound_environment` block as `0x4B4A30` reads and steps it, in
/// tag units (the intensities are the stored fractions, not dB).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeSoundEnvironment {
    /// `priority` (+4): the selection contest's key.
    pub priority: i16,
    /// In tag order from +8: room intensity, room intensity hf, room
    /// rolloff, decay time, decay hf ratio, reflections intensity,
    /// reflections delay, reverb intensity, reverb delay, diffusion,
    /// density, hf reference.
    pub values: [f32; 12],
}

impl CeSoundEnvironment {
    /// The block the game uses when no environment wins (Sapien MCC
    /// `0x91DF80`, read from the executable): every intensity 0, decay 1 s,
    /// HF ratio 0.5, reflections delay 0.02 s, reverb delay 0.04 s,
    /// diffusion and density 1, HF reference 5,000 Hz.
    pub const DEFAULT: CeSoundEnvironment = CeSoundEnvironment { priority: 0, values: [0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.02, 0.0, 0.04, 1.0, 1.0, 5000.0] };

    /// The most each value moves in one update while the mode is unchanged
    /// (`0x4B4A30` at `0x4B4C65`–`0x4B4E75`: `current += clamp(target −
    /// current, −s, s)` with the constants at `0x9DFDE4`/`0x9DF74C` (0.03),
    /// `0x9DFE1C` (0.3), `0x9DFE08` (0.1), `0x9DFE04` (0.09), `0x9DFDC0`
    /// (0.003) and `0x9DFED0` (600)).
    pub const STEPS: [f32; 12] = [0.03, 0.03, 0.3, 0.1, 0.03, 0.03, 0.09, 0.03, 0.003, 0.03, 0.03, 600.0];

    /// The block of a `sound_environment` root (`None` without `room
    /// intensity`); a missing value takes [`Self::DEFAULT`]'s.
    pub fn read(s: &TagStruct<'_>) -> Option<CeSoundEnvironment> {
        reverb_value(s, "room intensity")?;
        const NAMES: [&str; 12] = [
            "room intensity",
            "room intensity hf",
            "room rolloff",
            "decay time",
            "decay hf ratio",
            "reflections intensity",
            "reflections delay",
            "reverb intensity",
            "reverb delay",
            "diffusion",
            "density",
            "hf reference",
        ];
        let mut values = Self::DEFAULT.values;
        for (v, name) in values.iter_mut().zip(NAMES) {
            if let Some((x, _)) = reverb_value(s, name)
                && x.is_finite()
            {
                *v = x;
            }
        }
        let priority = s.read_int_any("priority").and_then(|p| i16::try_from(p).ok()).unwrap_or(0);
        Some(CeSoundEnvironment { priority, values })
    }

    /// One update toward `target` with the mode unchanged: each value moves
    /// by at most its [`Self::STEPS`] entry (a non-finite difference takes
    /// the target).
    pub fn step_toward(&mut self, target: &CeSoundEnvironment) {
        self.priority = target.priority;
        for ((v, t), s) in self.values.iter_mut().zip(target.values).zip(Self::STEPS) {
            let d = t - *v;
            *v = if d.is_finite() { *v + d.clamp(-s, s) } else { t };
        }
    }

    /// The room parameters of this block, as [`RoomDefinition`] converts a Halo
    /// CE tag (intensities through `ce_fraction_to_db`, every value
    /// clamped as `fix_sound_environment`).
    pub fn room_params(&self, environment: &str, transition_ms: f32) -> RoomParams {
        let v = self.values;
        let clamp = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { lo };
        RoomParams {
            environment: environment.to_owned(),
            room_db: clamp(ce_fraction_to_db(v[0]), -100.0, 0.0),
            room_hf_db: clamp(ce_fraction_to_db(v[1]), -100.0, 0.0),
            decay_time_s: clamp(v[3], 0.1, 20.0),
            decay_hf_ratio: clamp(v[4], 0.1, 2.0),
            reflections_db: clamp(ce_fraction_to_db(v[5]), -100.0, 10.0),
            reflections_delay_s: clamp(v[6], 0.0, 0.3),
            reverb_db: clamp(ce_fraction_to_db(v[7]), -100.0, 20.0),
            reverb_delay_s: clamp(v[8], 0.0, 0.1),
            diffusion: clamp(v[9], 0.0, 1.0),
            density: clamp(v[10], 0.0, 1.0),
            hf_reference_hz: clamp(v[11], 20.0, 20000.0),
            transition_ms,
        }
    }
}

/// A Halo CE `fog` as the sound environment contest reads it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CeFog {
    pub path: String,
    /// `flags` bit 0 (`is water`): the stepping mode when the fog wins.
    pub is_water: bool,
    /// Added to a fog plane's height when `is water` (`0x4B4090`: fog
    /// +0x74).
    pub distance_to_water_plane: f32,
    /// The fog's `background sound` and `sound environment` as rows of
    /// [`EnvironmentPlan::backgrounds`] / [`EnvironmentPlan::environments`]
    /// (appended for the fog; `None`: NONE).
    pub background: Option<u16>,
    pub environment: Option<u16>,
}

/// One Halo CE BSP's fog tables, as `0x4B4090` reads them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CeBspFog {
    pub bsp: u16,
    /// Per cluster: `clusters[].fog`.
    pub clusters: Vec<Halo1ClusterFog>,
    pub planes: Vec<Halo1FogPlane>,
    /// Per `fog regions` element: its fog (through `fog palette`), an
    /// [`EnvironmentPlan::ce_fogs`] index.
    pub regions: Vec<Option<usize>>,
}

/// Where the listener is, as the host found it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ListenerCluster {
    /// The active BSP and cluster holding the listener; `None` when the
    /// lookup found none (see [`Self::resolved`]).
    pub bsp_cluster: Option<(u16, u16)>,
    /// Whether the lookup ran against the level's active BSPs. `false` (the
    /// default, a host with no level lookup) is *unresolved*: the world
    /// keeps its last environment. `true` with no `bsp_cluster` is *outside
    /// every active BSP*, a real result that selects nothing (sectors and
    /// transitions are still tested for Reach on).
    pub resolved: bool,
}

impl ListenerCluster {
    /// Take this update's lookup the way every title's observer does: a
    /// location in a cluster replaces the last one, a location in none does
    /// not, so a camera that leaves the map keeps the cluster it left
    /// (CE MCC `0x506240`; H2 `tag_test` `0x4433E0`; Ares `observer.cpp`;
    /// ODST `atlas_tag_test` `0x140536430`; Reach Sapien `0x140561B30`;
    /// H4 Sapien `0x140601000`; H2A Sapien `0x1405BFE70`). Start again from
    /// the default when the active structures change: the engine then writes
    /// the location even when it is invalid (CE MCC `0x506560`; Ares
    /// `observer_initialize_for_new_structure_bsp`).
    pub fn observe(&mut self, found: ListenerCluster) {
        if found.bsp_cluster.is_some() || self.bsp_cluster.is_none() {
            *self = found;
        }
    }

    /// The cluster as a [`ClusterReference`]; `None` without one.
    pub fn reference(self) -> Option<ClusterReference> {
        let (bsp, cluster) = self.bsp_cluster?;
        Some(ClusterReference { bsp: u8::try_from(bsp).ok()?, cluster })
    }
}

/// A disc a secondary room or ambience is heard through: a portal (its
/// centroid and bounding radius) or a transition face (its center raised by
/// `h/2`, radius `sqrt(w² + h²)/2`: Reach 360 `0x82F9D030`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundArc {
    pub center: [f32; 3],
    pub radius: f32,
}

/// One palette a selection reaches: the listener's own (distance 0, no
/// arc) or a neighbor's through a portal or a transition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedPalette {
    pub palette: u16,
    /// World units: 0 for the primary; the portal-disc distance plus the
    /// cluster-pair distance (cluster fallback), or the gate distance
    /// (transition).
    pub distance: f32,
    pub arc: Option<SoundArc>,
}

impl SelectedPalette {
    fn primary(palette: u16) -> SelectedPalette {
        SelectedPalette { palette, distance: 0.0, arc: None }
    }
}

/// A selected transition's handoff to the ambience and reverb consumers
/// (reach-transition-gate.md rule 5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionHandoff {
    pub index: usize,
    pub distance: f32,
    /// The face center: `origin + up · h/2`.
    pub center: [f32; 3],
    /// `sqrt(w² + h²) / 2`.
    pub radius: f32,
}

/// What the listener's location selects.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnvironmentSelection {
    /// The background sound palette index and entry (the first of
    /// [`Self::ambiences`]).
    pub background: Option<(u16, BackgroundSound)>,
    /// The first of [`Self::reverbs`].
    pub room: Option<(u16, EnvironmentEntry)>,
    /// How it was chosen: `transition 3`, `sector 1`, `cluster (0, 5)`,
    /// `unresolved`, `outside`, `none`.
    pub reason: String,
    /// The other palette: a selected transition's other side (it occupies
    /// both the ambience and the reverb secondary, reach-transition-gate.md),
    /// else the second ambience or reverb palette a portal reached.
    pub secondary: Option<u16>,
    /// Up to two ambience palettes, nearest first (the primary at distance
    /// 0 when the listener's own palette is set).
    pub ambiences: Vec<SelectedPalette>,
    /// Up to two reverb palettes, nearest first.
    pub reverbs: Vec<SelectedPalette>,
    pub transition: Option<TransitionHandoff>,
    /// No lookup ran: the world keeps its last environment.
    pub unresolved: bool,
    /// The listener is outside every active BSP (and, Reach on, every
    /// sector and transition).
    pub outside: bool,
    /// Halo CE: the winning candidate was a fog whose tag `is water` (the
    /// mode `0x4B4A30` compares: a change copies the environment block, an
    /// unchanged mode steps it). False for a cluster winner, no winner and
    /// the other titles.
    pub underwater: bool,
    /// Halo 2: the tracked background entries' scale inputs
    /// ([`Halo2Backgrounds`]), from the cluster selection; `None` for the
    /// other titles and a selection made another way.
    pub halo2: Option<Halo2Backgrounds>,
    /// Reach's cluster fallback: the listener's distance to the nearest
    /// portal of its cluster's list that does not block sound (`0x14015C460`
    /// state `[1]`, the primary ambience scale's `d₁`). `None`: no such
    /// portal (the game keeps `FLT_MAX`), a sector or transition, or
    /// another title.
    pub reach_portal_distance: Option<f32>,
}

/// Halo 2's background entries as `halo2_tag_test` `0x451D10`
/// (game_sound.cpp:378–3290) tracks them: [`EnvironmentSelection::ambiences`]
/// holds the first two palettes of the cluster query (`0x44CD70`, nearest
/// first) that name a background sound, each background once (a palette
/// whose background an earlier entry already plays, or which names none,
/// is passed over); `entries` is parallel to it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Halo2Backgrounds {
    /// The query's first palette is the listener's own cluster's (`v137`):
    /// the scales blend toward the interior scale, else the exterior, and
    /// the first entry's `inside cluster sound` plays (`+60`).
    pub inside: bool,
    pub entries: Vec<Halo2TrackedBackground>,
}

/// One tracked background entry's scale inputs (`0x451D10`'s 40-byte
/// entry).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Halo2TrackedBackground {
    /// Entry `+0`: the listener's portal-disc distance (`0x529A70`) to the
    /// portal the query reached the entry's palette through, without the
    /// cluster-pair distance its gain uses; 0 without a portal. The
    /// listener's own palette's portal is the group's portal with the least
    /// disc-plus-pair distance among those not blocking sound whose far
    /// cluster has another palette, whatever the cutoffs (`0x44CD70`
    /// `v47`/`v61`); when a later palette of the query shares the primary's
    /// background, the primary takes that palette's portal instead
    /// (game_sound.cpp:3280).
    pub portal_distance: f32,
    /// That later palette's interior scale (its `+92` when it overrides its
    /// scales, else 1, not weather-scaled) replacing the primary's portal
    /// scale (`use adjacent cluster as portal scale`) and exterior scale
    /// (`use adjacent cluster as exterior scale`).
    pub portal_scale: Option<f32>,
    pub exterior_scale: Option<f32>,
}

/// One palette the cluster query reached, with the portal it came through.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ReachedPalette {
    palette: u16,
    distance: f32,
    arc: Option<SoundArc>,
    portal: Option<usize>,
}

/// Which palette a cluster lookup reads: the background (ambience) or the
/// sound environment (reverb). Halo 3 on label both with one acoustics
/// index, but each kind keeps its own cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcousticKind {
    Ambience,
    Reverb,
}

/// A BSP portal as the sound selectors use it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundPortal {
    pub back: u16,
    pub front: u16,
    pub centroid: [f32; 3],
    /// The portal plane's normal.
    pub normal: [f32; 3],
    pub radius: f32,
    /// `no-way` or `no one can hear through this` (flags `0x08` / `0x20`:
    /// h2-groups.md, grind.md; Ares `_cluster_portal_no_way_bit`,
    /// `_cluster_portal_blocks_sound_bit`).
    pub blocks_sound: bool,
}

impl SoundPortal {
    /// The listener's distance to the portal disc (Ares
    /// `structure_distance_to_portal`; acoustic-dsp.md "Portal distance is
    /// not distance to a vertex", 1,344 native checks): with `v = p −
    /// centroid` and `h = v · n`, `|h|` inside the disc's radius, else
    /// `sqrt(h² + (|v − h·n| − r)²)`. A degenerate normal is the distance to
    /// the centroid.
    pub fn disc_distance(&self, p: [f32; 3]) -> f32 {
        let v = sub(p, self.centroid);
        let length = dot(self.normal, self.normal).sqrt();
        if length <= 1e-6 || !length.is_finite() {
            return dot(v, v).sqrt();
        }
        let n = [self.normal[0] / length, self.normal[1] / length, self.normal[2] / length];
        let h = dot(v, n);
        let perpendicular = [v[0] - h * n[0], v[1] - h * n[1], v[2] - h * n[2]];
        let squared = dot(perpendicular, perpendicular);
        let r = self.radius.max(0.0);
        if squared <= r * r { h.abs() } else { (h * h + (squared.sqrt() - r).powi(2)).sqrt() }
    }
}

/// A BSP's encoded cluster-pair distances (`audibility` → `cluster
/// distances`, `cluster distance bounds`; Ares
/// `structure_get_cluster_distance`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClusterDistances {
    pub cluster_count: usize,
    pub bounds: (f32, f32),
    /// The triangular byte table, unsigned (`i*N − i(i+1)/2 + j − i − 1`
    /// for `i < j`).
    pub encoded: Vec<u8>,
}

impl ClusterDistances {
    /// The distance between clusters `a` and `b`: 0 for the same cluster;
    /// byte 0 is 0, 255 is 256, 1–254 interpolate the bounds by
    /// `(byte − 1)/253` (h2-groups.md). A table whose size does not match
    /// the cluster count is not used (0, as Ares without audibility).
    pub fn distance(&self, a: u16, b: u16) -> f32 {
        let n = self.cluster_count;
        let (i, j) = (usize::from(a.min(b)), usize::from(a.max(b)));
        if i == j || j >= n || self.encoded.len() != n * n.saturating_sub(1) / 2 {
            return 0.0;
        }
        let index = i * n - i * (i + 1) / 2 + j - i - 1;
        match self.encoded.get(index).copied() {
            Some(0) | None => 0.0,
            Some(255) => 256.0,
            Some(byte) => self.bounds.0 + (f32::from(byte) - 1.0) / 253.0 * (self.bounds.1 - self.bounds.0),
        }
    }
}

/// One acoustic group: connected clusters with equal palette labels and
/// the portals they record, each once, as designators (index in the low 15
/// bits; the high bit: the far side is the portal's front).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcousticGroup {
    pub palette: Option<u16>,
    pub members: Vec<u16>,
    pub designators: Vec<u16>,
}

/// A BSP's groups for one label kind.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcousticGroups {
    pub groups: Vec<AcousticGroup>,
    /// Per cluster: its group.
    pub cluster_group: Vec<Option<u16>>,
}

impl AcousticGroups {
    /// Build the groups as the native builders do (H2 `0x5ebca0`, H3 Sapien
    /// `0x1406b3800`, H4 `0x1404f8d10`; h2-groups.md, h3-guardian.md,
    /// grind-post.md): clusters in index order seed a group; a stack walks
    /// neighbors with an equal label (`NONE` included); each member's
    /// portals in stored order are recorded once per group, internal ones
    /// included, pointing at the far side. Halo 3 pushes a neighbor already
    /// on the stack and skips it when popped again; ODST
    /// (`check_pending`) checks the stack first, which changes only the
    /// member order.
    pub fn build(labels: &[Option<u16>], cluster_portals: &[Vec<u16>], portals: &[SoundPortal], check_pending: bool) -> AcousticGroups {
        let n = labels.len();
        let mut out = AcousticGroups { groups: Vec::new(), cluster_group: vec![None; n] };
        for start in 0..n {
            if out.cluster_group[start].is_some() {
                continue;
            }
            let Ok(group_index) = u16::try_from(out.groups.len()) else { break };
            let mut group = AcousticGroup { palette: labels[start], ..AcousticGroup::default() };
            let mut stack = vec![start];
            while let Some(c) = stack.pop() {
                if out.cluster_group[c].is_some() {
                    continue;
                }
                out.cluster_group[c] = Some(group_index);
                group.members.push(c as u16);
                for &p in cluster_portals.get(c).map(Vec::as_slice).unwrap_or_default() {
                    let Some(portal) = portals.get(usize::from(p)) else { continue };
                    let far_is_front = usize::from(portal.back) == c;
                    let other = usize::from(if far_is_front { portal.front } else { portal.back });
                    if p <= 0x7FFF && !group.designators.iter().any(|d| d & 0x7FFF == p) {
                        group.designators.push(p | if far_is_front { 0x8000 } else { 0 });
                    }
                    if other < n && labels[other] == labels[c] && out.cluster_group[other].is_none() && !(check_pending && stack.contains(&other)) {
                        stack.push(other);
                    }
                }
            }
            out.groups.push(group);
        }
        out
    }

    /// Cluster `cluster`'s group.
    pub fn of(&self, cluster: u16) -> Option<&AcousticGroup> {
        self.groups.get(usize::from((*self.cluster_group.get(usize::from(cluster))?)?))
    }
}

/// One active BSP's acoustic topology.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AcousticBsp {
    pub bsp: u16,
    pub portals: Vec<SoundPortal>,
    pub distances: Option<ClusterDistances>,
    pub ambience: AcousticGroups,
    pub reverb: AcousticGroups,
}

impl AcousticBsp {
    fn groups(&self, kind: AcousticKind) -> &AcousticGroups {
        match kind {
            AcousticKind::Ambience => &self.ambience,
            AcousticKind::Reverb => &self.reverb,
        }
    }

    fn cluster_distance(&self, a: u16, b: u16) -> f32 {
        self.distances.as_ref().map_or(0.0, |d| d.distance(a, b))
    }
}

/// The −64 dB floor of the ambience gain (Ares `k_minimum_sound_gain_db`).
pub const AMBIENCE_FLOOR: f32 = 0.000_630_957_3;

/// An ambience target's linear gain at `distance` for a palette `cutoff`:
/// `t = clamp(1 − d / max(cutoff, 0.001))`, then a smoothstep in linear
/// amplitude from the −64 dB floor to 0 dB (h2-groups.md, six targets
/// within 0.001 dB; reach-ambience-reentry.md; Ares
/// `scale_real_decibel(_sound_gain_scale_ease_in_out, …)`). Halo 4 and
/// H2AMP treat a zero cutoff as degenerate: −64 dB even at distance 0
/// (environment-producers.md, `m10_crash_audio` 14 and
/// `ca_ascension_audio` 0). Reach does too: its level is
/// `1 − norm(0, cutoff, d)` through curve 4 (`reach_tag_test`
/// `0x1401F4280` → `0x14025AA10` → `0x14025A710`, clamped by
/// `0x14025A960`), and `norm` (`0x1400C63A0`) answers 1 ("outside") for a
/// cutoff within 1e-4 of zero, so a zero cutoff is −64 dB even at distance
/// 0 (research_w9 g0:71 (b)). Reach's primary passes distance 0 (the
/// `xorps` in `0x1401F4280`), so it is 0 dB for any positive cutoff.
pub fn ambience_gain(game: GameId, cutoff: f32, distance: f32) -> f32 {
    let distance = if distance.is_finite() { distance.max(0.0) } else { f32::INFINITY };
    let t = match game {
        GameId::Halo4 | GameId::Halo2Amp if cutoff.is_nan() || cutoff <= 0.0 => 0.0,
        GameId::HaloReach if cutoff.is_nan() || cutoff.abs() < 1e-4 => 0.0,
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::Halo2Amp
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => (1.0 - distance / cutoff.max(0.001)).clamp(0.0, 1.0),
    };
    AMBIENCE_FLOOR + (1.0 - AMBIENCE_FLOOR) * t * t * (3.0 - 2.0 * t)
}

/// A reverb slot's directional image: the azimuth arc the room is heard
/// over (radians, listener-relative, positive to the left), how much of
/// the arc's direction to keep (`pitch_factor`: 1 level, 0 straight above
/// or below) and the gain fraction it blends from (`fallback`).
///
/// Reach builds one per reverb target in environment publication
/// `0x1401F49C0` and turns it into four speaker gains in `0x1405BEA60`
/// (ODST `0x140788410` has the same gain stage); reach-reverb-device.md's
/// 27 device updates check both against the executable
/// (`verify_reach_reverb_device.py` `image` / `surround`;
/// `verify_dsp.py` `azimuth`: 72 controls per executable, wrap and zero
/// width included).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverbImage {
    pub start: f32,
    pub end: f32,
    pub pitch_factor: f32,
    pub fallback: f32,
}

impl ReverbImage {
    /// No secondary room: the whole circle, level, no fallback — unity on
    /// every speaker (`(0, 2π, 1, 0)`, the verifier's no-secondary target).
    pub const FULL: ReverbImage = ReverbImage { start: 0.0, end: std::f32::consts::TAU, pitch_factor: 1.0, fallback: 0.0 };

    /// Reach's image of a slot through the secondary's disc `arc`, the
    /// listener `distance` from it (the handoff's distance), the secondary
    /// palette's reverb `cutoff`. With `d` the unit vector from the disc's
    /// center to the listener (a length under 0.0001 counts as 1), `(u, v)`
    /// its components along the listener's horizontal forward and left,
    /// `h = |d.z|`, `depth = −distance` for the primary and `+distance`
    /// for the secondary, and `f = clamp(depth / max(cutoff, 0.001), −1, 1)`:
    ///
    /// - the half width is `acos(f)`; the secondary's is
    ///   `max(acos(f), atan2(radius, depth)) · (1 − |f|)` and it points the
    ///   other way (toward the disc);
    /// - the arc is `atan2(v, u) ∓ width`, moved by one turn when it leaves
    ///   `[−2π, 2π]`;
    /// - `pitch_factor = 1 − h`; `fallback = h·(1 + |f|)/2` for the primary,
    ///   `h·(1 − |f|)/2` for the secondary.
    ///
    /// The primary's arc widens to the whole circle as the listener moves
    /// away from the disc while the secondary's narrows to nothing.
    pub fn reach(listener: &ListenerState, arc: &SoundArc, distance: f32, cutoff: f32, primary: bool) -> ReverbImage {
        let finite = |x: f32| if x.is_finite() { x } else { 0.0 };
        let d = [finite(listener.position[0]) - arc.center[0], finite(listener.position[1]) - arc.center[1], finite(listener.position[2]) - arc.center[2]];
        let mut length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if length.is_nan() || length < 0.0001 {
            length = 1.0;
        }
        // The listener's yaw: its forward projected on the horizontal.
        let (fx, fy) = (finite(listener.forward[0]), finite(listener.forward[1]));
        let horizontal = (fx * fx + fy * fy).sqrt();
        let (cos_yaw, sin_yaw) = if horizontal > 1.0e-6 { (fx / horizontal, fy / horizontal) } else { (1.0, 0.0) };
        let mut u = (cos_yaw * d[0] + sin_yaw * d[1]) / length;
        let mut v = (-sin_yaw * d[0] + cos_yaw * d[1]) / length;
        let height = (d[2] / length).abs().min(1.0);
        let distance = finite(distance);
        let depth = if primary { -distance } else { distance };
        let fraction = (depth / finite(cutoff).max(0.001)).clamp(-1.0, 1.0);
        let mut width = fraction.acos();
        if !primary {
            width = width.max(finite(arc.radius).atan2(depth)) * (1.0 - fraction.abs());
            u = -u;
            v = -v;
        }
        let angle = v.atan2(u);
        let (mut start, mut end) = (angle - width, angle + width);
        if start < -std::f32::consts::TAU {
            start += std::f32::consts::TAU;
            end += std::f32::consts::TAU;
        } else if end > std::f32::consts::TAU {
            start -= std::f32::consts::TAU;
            end -= std::f32::consts::TAU;
        }
        let fallback = 0.5 * height * if primary { 1.0 + fraction.abs() } else { 1.0 - fraction.abs() };
        ReverbImage { start, end, pitch_factor: 1.0 - height, fallback }
    }

    /// The four speaker gains (front left, front right, rear left, rear
    /// right): each speaker's half-circle window, centered at +45°, −45°,
    /// +135°, −135° and wrapped by a turn either way, overlaps the arc by
    /// `a`; the gain blends from the fallback to `a/π` by the pitch factor,
    /// `fallback + (a/π − fallback)·pitch_factor` (Reach `0x1405BEA60`, ODST
    /// `0x140788410`, Halo 3 `halo3.dll` `0x1801d9210`: h3-guardian-wet.md,
    /// whose verifier's `expected_pan` is this formula, matched by the native
    /// gains to 2e-6; center and LFE are unity).
    pub fn gains(&self) -> [f32; 4] {
        use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
        [FRAC_PI_4, -FRAC_PI_4, 3.0 * FRAC_PI_4, -3.0 * FRAC_PI_4].map(|speaker| {
            let overlap: f32 = [-1.0f32, 0.0, 1.0]
                .iter()
                .map(|turns| {
                    let center = speaker + turns * TAU;
                    (self.end.min(center + FRAC_PI_2) - self.start.max(center - FRAC_PI_2)).max(0.0)
                })
                .sum();
            let gain = self.fallback + (overlap / PI - self.fallback) * self.pitch_factor;
            if gain.is_finite() { gain } else { 0.0 }
        })
    }
}

/// Reach: each reverb target's image, in `selection.reverbs` order (the
/// first is the primary). With a secondary heard through a disc, both
/// slots image that disc at the secondary's distance and its palette's
/// reverb cutoff (`0x1401F49C0`; the verifier's `image(point, sample
/// center, yaw, sample distance, sample radius, secondary cutoff, i == 0)`);
/// otherwise every slot is [`ReverbImage::FULL`]. Other titles: `FULL`.
pub fn reach_reverb_images(game: GameId, plan: &EnvironmentPlan, selection: &EnvironmentSelection, listener: &ListenerState) -> Vec<ReverbImage> {
    let secondary = selection.reverbs.get(1).and_then(|s| s.arc.map(|arc| (s, arc)));
    selection
        .reverbs
        .iter()
        .enumerate()
        .map(|(i, _)| match secondary {
            Some((s, arc)) if game == GameId::HaloReach => {
                let cutoff = plan.environments.get(usize::from(s.palette)).map_or(0.0, |e| e.cutoff_distance);
                ReverbImage::reach(listener, &arc, s.distance, cutoff, i == 0)
            }
            _ => ReverbImage::FULL,
        })
        .collect()
}

/// A transition side's or the listener's acoustic location: a sector, or a
/// BSP and cluster as bytes (Reach `0x14015CE40` compares `(sector, BSP,
/// cluster)`; a sector hit carries invalid BSP and cluster bytes). `None` is
/// NONE; an all-`None` location matches an all-`None` lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AcousticLocation {
    pub sector: Option<u16>,
    pub bsp: Option<u8>,
    pub cluster: Option<u8>,
}

/// One acoustic sector (Reach, Halo 4 family) as the listener tests it.
#[derive(Debug, Clone, PartialEq)]
pub struct SectorVolume {
    pub points: Vec<[f32; 3]>,
    pub height: f32,
    pub sink: f32,
    /// The `acoustics` palette index.
    pub palette: Option<u16>,
    /// The refreshed top and bottom planes: normal and offset (`n·p = d`).
    pub top: ([f32; 3], f32),
    pub bottom: ([f32; 3], f32),
}

impl SectorVolume {
    /// Refresh both planes as Sapien does (Reach `0x140441A80`, Halo 4
    /// `0x14051B8F0`). Replace a near-zero normal with world up and flip any
    /// downward normal before computing its offset at the mean XY and the
    /// appropriate vertex Z extreme.
    pub fn new(points: Vec<[f32; 3]>, top_normal: [f32; 3], bottom_normal: [f32; 3], height: f32, sink: f32, palette: Option<u16>) -> SectorVolume {
        let upward = |n: [f32; 3]| {
            if n.iter().any(|x| !x.is_finite()) || n.iter().all(|x| x.abs() < 0.0001) {
                [0.0, 0.0, 1.0]
            } else if n[2] < 0.0 {
                n.map(|x| -x)
            } else {
                n
            }
        };
        let (top_n, bottom_n) = (upward(top_normal), upward(bottom_normal));
        let count = points.len().max(1) as f32;
        let (mut mx, mut my) = (0.0f32, 0.0f32);
        let (mut max_z, mut min_z) = (f32::NEG_INFINITY, f32::INFINITY);
        for p in &points {
            mx += p[0];
            my += p[1];
            max_z = max_z.max(p[2]);
            min_z = min_z.min(p[2]);
        }
        if points.is_empty() {
            (max_z, min_z) = (0.0, 0.0);
        }
        let (mx, my) = (mx / count, my / count);
        let top = (top_n, dot(top_n, [mx, my, max_z + height]));
        let bottom = (bottom_n, dot(bottom_n, [mx, my, min_z - sink]));
        SectorVolume { points, height, sink, palette, top, bottom }
    }

    /// Reach sector lookup `0x14015DAD0`: the top plane's signed distance
    /// ≤ 0, the bottom's ≥ 0, then the XY polygon by the even-odd crossing
    /// rule. A polygon of fewer than three points holds nothing.
    pub fn contains(&self, p: [f32; 3]) -> bool {
        if self.points.len() < 3 {
            return false;
        }
        if dot(self.top.0, p) - self.top.1 > 0.0 || dot(self.bottom.0, p) - self.bottom.1 < 0.0 {
            return false;
        }
        let (x, y) = (p[0], p[1]);
        let mut inside = false;
        for (a, b) in self.points.iter().zip(self.points.iter().cycle().skip(1)) {
            if (a[1] > y) != (b[1] > y) && x < a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) {
                inside = !inside;
            }
        }
        inside
    }
}

/// One acoustic transition (Reach, Halo 4 family) as the listener gate
/// tests it (Reach `0x14015CE40`, distance `0x14015C2A0`).
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionGate {
    pub center: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The stored field labelled `half width`: the PC gate halves it, so the
    /// face spans `[-width/2, width/2]` laterally.
    pub width: f32,
    /// The stored field labelled `half height`: the full vertical extent
    /// `[0, height]` from the base point.
    pub height: f32,
    /// `sample 0` (negative-normal side), `sample 1` (positive side).
    pub samples: [Option<u16>; 2],
    pub locations: [AcousticLocation; 2],
    /// `sample point offset 0` / `1`: where Halo 4's load resamples each
    /// side's location (grind-post.md), not how far the gate reaches.
    pub offsets: [f32; 2],
    /// The samples and locations as authored in the tag, before Halo 4 /
    /// H2AMP's load resampled them into [`Self::samples`] /
    /// [`Self::locations`] (grind-post.md #6: the runtime uses the derived
    /// locations; the authored ones stay for the inspector). Equal to the
    /// runtime pair for the titles that do not resample.
    pub authored: ([Option<u16>; 2], [AcousticLocation; 2]),
}

impl TransitionGate {
    /// `p` in the transition's frame: along `forward`, along `up × forward`,
    /// along `up` from the base point.
    fn local(&self, p: [f32; 3]) -> [f32; 3] {
        let rel = sub(p, self.center);
        [dot(rel, self.forward), dot(rel, cross(self.up, self.forward)), dot(rel, self.up)]
    }

    /// The gate's distance when the transition is eligible at `p` for the
    /// listener at `here` (reach-transition-gate.md and its verifier's
    /// reference model): a disabled sample excludes it; side 0 (depth `-x`)
    /// uses sample 0's reach, side 1 (depth `x`) sample 1's, where reach is
    /// the larger of the palette's reverb and ambience cutoffs and a missing
    /// sample disables the side. Within depth `[0, reach]` and a face excess
    /// of at most reach, the opposite side's location matching passes; the
    /// same side's location matching passes only inside the unexpanded face.
    /// The distance is `|x| + lateral excess + vertical excess`.
    pub fn distance(&self, p: [f32; 3], here: &AcousticLocation, reach: impl Fn(u16) -> Option<f32>, disabled: impl Fn(u16) -> bool) -> Option<f32> {
        if self.samples.iter().flatten().any(|&s| disabled(s)) {
            return None;
        }
        let [x, y, z] = self.local(p);
        let outside = (y.abs() - self.width * 0.5).max(0.0);
        let vertical = (-z).max(z - self.height).max(0.0);
        let matching = [self.locations[0] == *here, self.locations[1] == *here];
        for (side, depth) in [(0usize, -x), (1, x)] {
            let Some(sample) = self.samples[side] else { continue };
            let Some(r) = reach(sample) else { continue };
            if !(0.0..=r).contains(&depth) {
                continue;
            }
            if outside.max(vertical) <= r && (matching[1 - side] || (matching[side] && outside == 0.0 && vertical == 0.0)) {
                return Some(x.abs() + outside + vertical);
            }
        }
        None
    }

    /// A point in the transition's frame (forward, `up × forward`, up from
    /// the base point) in world space.
    pub fn world(&self, local: [f32; 3]) -> [f32; 3] {
        let side = cross(self.up, self.forward);
        std::array::from_fn(|i| self.center[i] + local[0] * self.forward[i] + local[1] * side[i] + local[2] * self.up[i])
    }

    /// The face center (`origin + up · h/2`) and radius (`sqrt(w² + h²)/2`)
    /// the consumers receive (Reach 360 `0x82F9D030`;
    /// reach-transition-gate.md rule 5).
    pub fn face(&self) -> SoundArc {
        let h = self.height * 0.5;
        SoundArc {
            center: std::array::from_fn(|i| self.center[i] + self.up[i] * h),
            radius: 0.5 * (self.width * self.width + self.height * self.height).sqrt(),
        }
    }

    /// The selected transition's primary and secondary palettes: at or
    /// behind the face (`x ≤ 0`) sample 1 is primary, in front sample 0
    /// (reach-transition-gate.md's verifier: `primary_side = x <= 0`).
    pub fn palettes(&self, p: [f32; 3]) -> (Option<u16>, Option<u16>) {
        let primary = usize::from(self.local(p)[0] <= 0.0);
        (self.samples[primary], self.samples[1 - primary])
    }
}

/// One cluster's background and environment palette indices.
pub type ClusterPalettes = (Option<u16>, Option<u16>);

/// A level's environment data.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnvironmentPlan {
    pub game: Option<GameId>,
    pub backgrounds: Vec<BackgroundSound>,
    pub environments: Vec<EnvironmentEntry>,
    /// Per active BSP (by BSP index), per cluster: the background and
    /// environment palette indices.
    pub clusters: Vec<(u16, Vec<ClusterPalettes>)>,
    pub notes: Vec<String>,
    /// Reach / Halo 4 family: the acoustic sectors in order (merged), their
    /// palette indices into [`Self::backgrounds`] / [`Self::environments`].
    pub sectors: Vec<SectorVolume>,
    /// Reach / Halo 4 family: the acoustic transitions in order (merged).
    pub transitions: Vec<TransitionGate>,
    /// Palette indices the host's live mask disables (Reach: a disabled
    /// palette excludes a sector and a transition, and clears the cluster
    /// fallback; reach-transition-gate.md, reach-cluster-defaults.md).
    pub disabled_palettes: Vec<u16>,
    /// Halo 2 on: each active BSP's portals, cluster distances and acoustic
    /// groups (built here: the loose BSPs' generated group blocks are empty,
    /// h2-groups.md, grind-post.md).
    pub acoustic_bsps: Vec<AcousticBsp>,
    /// Each palette entry's `reverb` `type` (`outside` 0, `inside` 1),
    /// indexed like [`Self::environments`]: ODST's listener acoustics
    /// (`atlas_tag_test` `0x14033AEF0` stores the nearest palette's type at
    /// globals +492, copied to +556 for the class gate `0x14055E800`).
    pub acoustics_types: Vec<Option<u8>>,
    /// Halo CE: each active BSP's fog tables (the listener's fog region).
    pub ce_fog: Vec<CeBspFog>,
    /// Halo CE: the fogs the BSPs' fog palettes name, each once.
    pub ce_fogs: Vec<CeFog>,
    /// Reach: the globals' `sound_mix` default transmission filters (`None`:
    /// no `sound_mix` read; [`FilterPairs::FALLBACK`] applies).
    pub mix_filters: Option<FilterPairs>,
    /// Halo 3, ODST, Reach: the `sound_global_propagation` `underwater
    /// propagation`'s `sound environment` as a room, at
    /// [`UNDERWATER_REVERB_SPEED`] and with no cutoff, which an underwater
    /// listener hears ahead of the palette's (Ares `game_sound.cpp:4553`).
    /// `None` where the globals name none or another title.
    pub underwater: Option<EnvironmentEntry>,
    /// Halo 3 on: per BSP, the palette its cluster labels index, as
    /// `(bsp, base, count)` in [`Self::backgrounds`] / [`Self::environments`]
    /// (the scenario's acoustics palette, or a BSP's own appended one): the
    /// cluster query sorts that whole palette (`qsort_4byte`). A BSP not
    /// listed sorts the whole plan palette.
    pub label_palettes: Vec<(u16, usize, usize)>,
    /// Halo 2: per BSP, the palettes its cluster labels index, `(bsp,
    /// [ambience (base, count), reverb (base, count)])` in
    /// [`Self::backgrounds`] / [`Self::environments`] (the scenario's
    /// palettes `structure_bsp_postprocess` copied into the sbsp, or the
    /// sbsp's own appended ones): the cluster query sorts that whole
    /// palette as Halo 3 does. A BSP not listed sorts the whole plan
    /// palette.
    pub halo2_label_palettes: Vec<(u16, [(usize, usize); 2])>,
}

/// The interpolation speed Ares gives the underwater propagation's reverb
/// (`game_sound.cpp:4559`: `new_reverb.interpolation_speed = 10000.0f`, a
/// jump in practice).
pub const UNDERWATER_REVERB_SPEED: f32 = 10000.0;

/// The default room crossfade when none is stored: two seconds (Ares
/// `game_sound.cpp:5482–5494`; h2-rooms.md's two-second default duration).
const DEFAULT_TRANSITION_MS: f32 = 2000.0;

impl EnvironmentPlan {
    /// The level's environment, joined from the forms of its active BSPs
    /// (`parts.sound`), its scenario (`acoustics`) and the rooms they name.
    /// `previous` is given back when that comes to the same plan, as it does
    /// while those forms are the same.
    pub fn read(level: &Level, tags: &Tags, previous: Option<&Arc<EnvironmentPlan>>) -> Arc<EnvironmentPlan> {
        let plan = Self::joined(level, tags);
        match previous {
            Some(previous) if **previous == plan => previous.clone(),
            Some(_) | None => Arc::new(plan),
        }
    }

    fn joined(level: &Level, tags: &Tags) -> EnvironmentPlan {
        let game = level.scenario.game;
        let mut plan = EnvironmentPlan { game: Some(game), ..Default::default() };
        match game {
            GameId::HaloCe => {
                for b in &level.bsps {
                    plan.append_own_palettes(b);
                    plan.append_ce_fogs(b, tags);
                }
            }
            GameId::Halo2 => plan.join_halo2(level, tags),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => plan.join_acoustics(level),
            GameId::Halo4 | GameId::Halo2Amp => {
                plan.join_acoustics(level);
                resample_transitions(&mut plan, |p| level.cluster_at(p).map(|c| (u16::from(c.bsp), c.cluster)));
            }
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
                plan.notes.push(format!("{game:?}: no environment reader; the listener stays dry"));
                return plan;
            }
        }
        plan.join_rooms(tags);
        if game != GameId::HaloCe {
            plan.join_acoustic_bsps(level);
        }
        if SoundRules::of(game).underwater_propagation
            && let Some(tables) = tags.noted(tags.runtime::<SoundTables>(("globals", "globals\\globals"), &false))
        {
            // Reach's alone; `None` in the other two.
            plan.mix_filters = tables.mix_filters;
            plan.underwater = tables.globals.underwater.as_ref().and_then(|u| u.sound_environment.as_deref()).map(|path| plan.propagation_entry(path, tags));
        }
        plan
    }

    /// The room of each palette entry, asked for and noted once per tag: the
    /// classic parameters, or (Halo 4, H2AMP) the Wwise environment.
    fn join_rooms(&mut self, tags: &Tags) {
        let wwise = self.game.is_some_and(|game| SoundRules::of(game).wwise);
        let mut rooms: HashMap<String, Option<Arc<RoomDefinition>>> = HashMap::new();
        for entry in &mut self.environments {
            let Some(path) = &entry.environment else { continue };
            let room = match rooms.get(path) {
                Some(known) => known.clone(),
                None => {
                    let room = room_definition(path, tags, &mut self.notes);
                    if room.as_ref().is_some_and(|r| r.room.is_none() && r.aux.is_none()) {
                        let what = if wwise { "no Wwise environment name" } else { "no classic room parameters" };
                        self.notes.push(format!("sound_environment {path}: {what} read"));
                    }
                    rooms.insert(path.clone(), room.clone());
                    room
                }
            };
            if let Some(room) = room {
                entry.set_room(&room);
            }
        }
    }

    /// The underwater propagation's `sound environment` `path` as an entry:
    /// its classic room (a Reach forced low-pass where the tag has one), at
    /// [`UNDERWATER_REVERB_SPEED`], no cutoff. The room is `None` (and a
    /// note says so) when the tag gives no classic parameters.
    fn propagation_entry(&mut self, path: &str, tags: &Tags) -> EnvironmentEntry {
        let mut entry = EnvironmentEntry {
            name: "underwater propagation".to_owned(),
            environment: Some(path.to_owned()),
            interpolation_speed: UNDERWATER_REVERB_SPEED,
            ..Default::default()
        };
        if let Some(room) = room_definition(path, tags, &mut self.notes) {
            entry.set_room(&room);
            if entry.room.is_none() {
                self.notes.push(format!("sound_environment {path} (underwater propagation): no classic room parameters read"));
            }
        }
        entry
    }

    /// The fog region holding `position` in cluster `cluster` of BSP `bsp`
    /// (Sapien MCC `0x4B4090`, read from the executable; the game's
    /// `scenario_fog_region_index_from_location`, 3-ce §D.1.2): the
    /// cluster's `fog` NONE gives none; a region index gives that region; a
    /// fog plane (bit 15) gives its `front region` when `n·p − d + w < 0`
    /// strictly, `w` the front region's fog's `distance to water plane` when
    /// that fog `is water`, else 0.
    pub fn ce_fog_region(&self, bsp: u16, cluster: u16, position: [f32; 3]) -> Option<u16> {
        let b = self.ce_fog.iter().find(|b| b.bsp == bsp)?;
        match *b.clusters.get(usize::from(cluster))? {
            Halo1ClusterFog::None => None,
            Halo1ClusterFog::Region(r) => Some(r),
            Halo1ClusterFog::Plane(i) => {
                let plane = b.planes.get(usize::from(i))?;
                let region = plane.front_region?;
                let water = b
                    .regions
                    .get(usize::from(region))
                    .copied()
                    .flatten()
                    .and_then(|f| self.ce_fogs.get(f))
                    .filter(|f| f.is_water)
                    .map_or(0.0, |f| f.distance_to_water_plane);
                let p = plane.plane;
                let height = p[0] * position[0] + p[1] * position[1] + p[2] * position[2] - p[3] + water;
                // `comiss 0, h; jbe none`: a NaN height is none.
                (height < 0.0).then_some(region)
            }
        }
    }

    /// The fog of the listener's fog region (`0x4B41C0`: `fog regions[r]`'s
    /// `fog palette` entry's `fog`).
    pub fn ce_listener_fog(&self, bsp: u16, cluster: u16, position: [f32; 3]) -> Option<&CeFog> {
        let region = self.ce_fog_region(bsp, cluster, position)?;
        let b = self.ce_fog.iter().find(|b| b.bsp == bsp)?;
        self.ce_fogs.get(b.regions.get(usize::from(region)).copied().flatten()?)
    }

    /// Halo CE's contest for the listener in cluster `cluster` of BSP `bsp`
    /// (Sapien MCC `0x4B4A30`, read from the executable at
    /// `0x4B4A4C`–`0x4B4BD8`): the winner's priority starts at −32768; the
    /// fog of the listener's region is tried first, then the cluster; each
    /// needs a `sound environment` and a priority strictly greater than the
    /// winner's. A winning fog supplies its own background and environment
    /// and its `is water` mode; a winning cluster its background (NONE when
    /// missing or out of range) and environment, mode dry. No winner
    /// selects nothing. An environment whose tag did not read competes at
    /// priority 0, a host fallback for a state the game cannot reach: a
    /// referenced tag that fails to load fails the load of the tag naming it
    /// (haloce_mcc_tag_test `tag_load` `0x8AECB0` → the reference pass
    /// `0x8ABDD0`, "failed to load %s tag '%s'"), so a loaded BSP or fog
    /// names a loaded `sound environment` or none.
    fn select_ce(&self, bsp: u16, cluster: u16, position: [f32; 3]) -> EnvironmentSelection {
        let priority = |palette: u16| self.environments.get(usize::from(palette)).and_then(|e| e.ce).map_or(0, |c| c.priority);
        let mut best = i16::MIN;
        let mut winner: Option<(Option<u16>, u16, bool, String)> = None;
        if let Some(fog) = self.ce_listener_fog(bsp, cluster, position)
            && let Some(environment) = fog.environment
            && priority(environment) > best
        {
            best = priority(environment);
            winner = Some((fog.background, environment, fog.is_water, format!("fog {} in cluster ({bsp}, {cluster})", fog.path)));
        }
        if let Some((background, Some(environment))) = self.cluster_row(bsp, cluster)
            && priority(environment) > best
        {
            winner = Some((background, environment, false, format!("cluster ({bsp}, {cluster})")));
        }
        let Some((background, environment, underwater, reason)) = winner else {
            return EnvironmentSelection { reason: "none".to_owned(), ..Default::default() };
        };
        let ambiences = background.map(SelectedPalette::primary).into_iter().collect();
        let mut s = self.selected(ambiences, vec![SelectedPalette::primary(environment)], None, reason);
        s.underwater = underwater;
        s
    }

    /// What `at` selects, given the listener position (for sectors,
    /// transitions and portal distances).
    pub fn select(&self, at: ListenerCluster, position: [f32; 3]) -> EnvironmentSelection {
        // No lookup ran: request no change (spec §8.1 step 1).
        if at.bsp_cluster.is_none() && !at.resolved {
            return EnvironmentSelection { reason: "unresolved".to_owned(), unresolved: true, ..Default::default() };
        }
        if !self.game.is_some_and(|game| SoundRules::of(game).acoustic_volumes) {
            let Some((bsp, cluster)) = at.bsp_cluster else { return outside() };
            let reason = format!("cluster ({bsp}, {cluster})");
            if self.game == Some(GameId::HaloCe) {
                // Halo CE: the fog and cluster contest (`0x4B4A30`), no
                // portals.
                return self.select_ce(bsp, cluster, position);
            }
            // Halo 2, Halo 3, ODST: the listener's palette and the nearest
            // others through its group's portals, two of each (H2
            // `0x451d10` keeps the first two backgrounds; Ares
            // `game_sound_find_cluster_reverbs` two rooms). Halo 2's rooms
            // [traced: `halo2_tag_test` `0x4537A0` asks `0x44E670` for
            // two: the portal walk `reached_palettes` models, read line by
            // line, sorted by `0x51F3D0` with compare `0x450920`, cut at
            // the first palette not reached].
            let reverbs = self.cluster_attributes(bsp, cluster, position, AcousticKind::Reverb, 2);
            if self.game == Some(GameId::Halo2) {
                let (ambiences, halo2) = self.halo2_backgrounds(bsp, cluster, position);
                let mut selected = self.selected(ambiences, reverbs, None, reason);
                if !selected.ambiences.is_empty() {
                    selected.halo2 = Some(halo2);
                }
                return selected;
            }
            let ambiences = self.cluster_attributes(bsp, cluster, position, AcousticKind::Ambience, 2);
            return self.selected(ambiences, reverbs, None, reason);
        }

        // Sectors in order, skipping disabled palettes; the first containing
        // one wins (native.md §3 step 2). Sectors and transitions are tested
        // whether or not the cluster lookup found a cluster
        // (reach-transition-gate.md rule 7: they catch exterior and gap
        // points).
        let sector = self.sectors.iter().position(|s| !self.disabled(s.palette) && s.contains(position));
        let here = match (sector, at.bsp_cluster) {
            (Some(s), _) => AcousticLocation { sector: u16::try_from(s).ok(), bsp: None, cluster: None },
            (None, Some((bsp, cluster))) => AcousticLocation { sector: None, bsp: byte_of(bsp), cluster: byte_of(cluster) },
            (None, None) => AcousticLocation::default(),
        };
        // Transitions first: the smallest gate distance; an exact tie keeps
        // the first row.
        let mut best: Option<(f32, usize)> = None;
        for (i, t) in self.transitions.iter().enumerate() {
            if let Some(d) = t.distance(position, &here, |s| self.reach(s), |s| self.disabled(Some(s)))
                && best.is_none_or(|(b, _)| d < b)
            {
                best = Some((d, i));
            }
        }
        if let Some((distance, i)) = best
            && let Some(t) = self.transitions.get(i)
        {
            // The other side occupies both the ambience and the reverb
            // secondary, heard through the face at the gate distance.
            let (primary, secondary) = t.palettes(position);
            let face = t.face();
            let list: Vec<SelectedPalette> = primary
                .map(SelectedPalette::primary)
                .into_iter()
                .chain(secondary.map(|palette| SelectedPalette { palette, distance, arc: Some(face) }))
                .collect();
            let handoff = TransitionHandoff { index: i, distance, center: face.center, radius: face.radius };
            let mut s = self.selected(list.clone(), list, Some(handoff), format!("transition {i}"));
            s.secondary = secondary;
            return s;
        }
        if let Some(s) = sector
            && let Some(volume) = self.sectors.get(s)
        {
            let list: Vec<SelectedPalette> = volume.palette.map(SelectedPalette::primary).into_iter().collect();
            return self.selected(list.clone(), list, None, format!("sector {s}"));
        }
        // The cluster fallback: its initialized label (the live mask can
        // clear it) and the group's portals within each kind's cutoff
        // (reach-cluster-defaults.md; grind.md `0x14017f090`), the same
        // function in Reach, Halo 4 and H2AMP ([`Self::reach_cluster_state`]).
        let Some((bsp, cluster)) = at.bsp_cluster else { return outside() };
        self.reach_cluster_state(bsp, cluster, position)
    }

    /// The palettes the listener in `cluster` of BSP `bsp` reaches, nearest
    /// first, at most `max` (Ares `game_sound_find_cluster_attributes`,
    /// `game_sound_spatialization.cpp:119–210`; H2 `0x44cd70`, h2-groups.md;
    /// H3 `0x18022ca8c` / `0x18022ce94`, h3-guardian.md, 204 selections):
    /// the listener's palette at distance 0; for each of its group's portals
    /// not blocking sound whose far cluster has another palette, the
    /// cluster-pair distance must be within that palette's cutoff, and the
    /// portal-disc distance plus the pair distance within the cutoff (or the
    /// nearer distance already found for that palette; ties go to the later
    /// portal). Sorted by distance (ties by palette index; Halo 2, Halo 3
    /// and ODST \[traced: H3 MCC `0x18022CA8C` → `qsort_4byte` `0x18013E850`
    /// with compare `0x18022CA44`; ODST `0x1406F5960` → `0x140455AB0` with
    /// `0x1406F6190`; Halo 2 `halo2_tag_test` backgrounds `0x44CD70` and
    /// sound environments `0x44D9E0` → `0x51F3D0` → `0x51F170` (the same
    /// quicksort, read line by line against `qsort_4byte`) with compare
    /// `0x450920` (`d[a] > d[b]`)\]: every entry of the BSP's palette,
    /// untouched ones at `FLT_MAX` (`0x7F7FFFFF`), through the game's
    /// unstable quicksort (`halo3_palette_order`); the titles with acoustic
    /// volumes never come here: their cluster fallback is
    /// `Self::reach_cluster_state`, which sorts with the same quicksort;
    /// a plan with no title, palette index). A BSP without topology gives
    /// the listener's palette only.
    pub fn cluster_attributes(&self, bsp: u16, cluster: u16, position: [f32; 3], kind: AcousticKind, max: usize) -> Vec<SelectedPalette> {
        self.reached_palettes(bsp, cluster, position, kind).into_iter().take(max).map(|r| SelectedPalette { palette: r.palette, distance: r.distance, arc: r.arc }).collect()
    }

    /// [`Self::cluster_attributes`] uncut, each palette with the portal it
    /// was reached through (H2 `0x44CD70`'s out portal indices): a
    /// neighbor's, the portal of its distance; the listener's own
    /// palette's, the portal with the least disc-plus-pair distance among
    /// the group's portals not blocking sound whose far cluster has another
    /// palette, whatever the cutoffs (`v47`, from `FLT_MAX`; ties to the
    /// later portal), `None` without one.
    fn reached_palettes(&self, bsp: u16, cluster: u16, position: [f32; 3], kind: AcousticKind) -> Vec<ReachedPalette> {
        let label = |c: u16| {
            self.cluster_row(bsp, c)
                .and_then(|(ambience, reverb)| match kind {
                    AcousticKind::Ambience => ambience,
                    AcousticKind::Reverb => reverb,
                })
                .filter(|&p| !self.disabled(Some(p)))
        };
        let start = label(cluster);
        let mut touched: Vec<ReachedPalette> = start.map(|palette| ReachedPalette { palette, distance: 0.0, arc: None, portal: None }).into_iter().collect();
        let mut own_best = f32::MAX;
        if let Some(acoustic) = self.acoustic_bsps.iter().find(|a| a.bsp == bsp)
            && let Some(group) = acoustic.groups(kind).of(cluster)
        {
            for &designator in &group.designators {
                let index = usize::from(designator & 0x7FFF);
                let Some(portal) = acoustic.portals.get(index) else { continue };
                let adjacent = if designator & 0x8000 != 0 { portal.front } else { portal.back };
                let far = label(adjacent);
                if portal.blocks_sound || far == start {
                    continue;
                }
                let between = acoustic.cluster_distance(cluster, adjacent);
                let distance = portal.disc_distance(position) + between;
                // `v47 < v49` keeps the best, so a tie (or a NaN) takes
                // this portal.
                if start.is_some() && (distance <= own_best || distance.is_nan()) {
                    own_best = distance;
                    touched[0].portal = Some(index);
                }
                let Some(palette) = far else { continue };
                let cutoff = self.cutoff(kind, palette);
                if between > cutoff {
                    continue;
                }
                let arc = Some(SoundArc { center: portal.centroid, radius: portal.radius });
                let reached = ReachedPalette { palette, distance, arc, portal: Some(index) };
                match touched.iter().position(|t| t.palette == palette) {
                    Some(i) if distance <= touched[i].distance => touched[i] = reached,
                    Some(_) => {}
                    None if distance <= cutoff => touched.push(reached),
                    None => {}
                }
            }
        }
        if let Some((base, count)) = self.quicksort_label_palette(bsp, kind)
            && touched.iter().all(|t| (base..base + count).contains(&usize::from(t.palette)))
        {
            return halo3_palette_order(&touched, base, count);
        }
        touched.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.palette.cmp(&b.palette)));
        touched
    }

    /// Halo 2, Halo 3 and ODST: the palette BSP `bsp`'s cluster labels
    /// index, `(base, count)` ([`Self::halo2_label_palettes`],
    /// [`Self::label_palettes`], else the plan's whole palette of `kind`);
    /// `None` for the other titles.
    fn quicksort_label_palette(&self, bsp: u16, kind: AcousticKind) -> Option<(usize, usize)> {
        let whole = match kind {
            AcousticKind::Ambience => self.backgrounds.len(),
            AcousticKind::Reverb => self.environments.len(),
        };
        match self.game {
            Some(GameId::Halo2) => {
                let slot = usize::from(kind == AcousticKind::Reverb);
                Some(self.halo2_label_palettes.iter().find(|(b, _)| *b == bsp).map_or((0, whole), |(_, palettes)| palettes[slot]))
            }
            Some(GameId::Halo3 | GameId::Halo3Odst) => Some(self.label_palettes.iter().find(|(b, _, _)| *b == bsp).map_or((0, whole), |&(_, base, count)| (base, count))),
            Some(GameId::HaloCe | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => None,
        }
    }

    /// Halo 2's background entries and their scale inputs
    /// ([`Halo2Backgrounds`]; `halo2_tag_test` `0x451D10`): the first two
    /// palettes of [`Self::reached_palettes`] naming a background sound not
    /// already taken; when the query's first palette is the listener's own
    /// and it reached more than one, the primary's portal distance (and its
    /// `use adjacent cluster as …` scales) come from the first later
    /// palette naming the primary's background (game_sound.cpp:3280).
    fn halo2_backgrounds(&self, bsp: u16, cluster: u16, position: [f32; 3]) -> (Vec<SelectedPalette>, Halo2Backgrounds) {
        let reached = self.reached_palettes(bsp, cluster, position, AcousticKind::Ambience);
        let inside = reached.first().is_some_and(|r| r.arc.is_none());
        let looping = |palette: u16| self.backgrounds.get(usize::from(palette)).and_then(|b| b.looping.as_deref());
        let shares = |palette: u16, sound: &str| looping(palette).is_some_and(|s| s.eq_ignore_ascii_case(sound));
        let disc = |portal: Option<usize>| {
            portal
                .and_then(|p| self.acoustic_bsps.iter().find(|a| a.bsp == bsp)?.portals.get(p))
                .map_or(0.0, |p| p.disc_distance(position))
        };
        let mut chosen: Vec<ReachedPalette> = Vec::new();
        for r in &reached {
            let Some(sound) = looping(r.palette) else { continue };
            if chosen.iter().any(|c| shares(c.palette, sound)) {
                continue;
            }
            chosen.push(*r);
            if chosen.len() == 2 {
                break;
            }
        }
        let mut entries: Vec<Halo2TrackedBackground> = chosen.iter().map(|r| Halo2TrackedBackground { portal_distance: disc(r.portal), portal_scale: None, exterior_scale: None }).collect();
        if inside
            && reached.len() > 1
            && let Some(primary) = chosen.first()
            && let Some(sound) = looping(primary.palette)
            && let Some(adjacent) = reached[1..].iter().find(|r| shares(r.palette, sound))
            && let Some(entry) = entries.first_mut()
        {
            entry.portal_distance = disc(adjacent.portal);
            let interior = self.backgrounds.get(usize::from(adjacent.palette)).and_then(|b| b.scales).map_or(1.0, |s| s[0]);
            let [portal, exterior] = self.backgrounds.get(usize::from(primary.palette)).map_or([false; 2], |b| b.adjacent_scales);
            entry.portal_scale = portal.then_some(interior);
            entry.exterior_scale = exterior.then_some(interior);
        }
        let ambiences = chosen.into_iter().map(|r| SelectedPalette { palette: r.palette, distance: r.distance, arc: r.arc }).collect();
        (ambiences, Halo2Backgrounds { inside, entries })
    }

    /// Reach's cluster fallback state `[1]` (`0x14015C460`): from
    /// `FLT_MAX`, the smallest disc distance (`0x14012B180`) from
    /// `position` to a portal of `cluster`'s `kind` group whose flags have
    /// neither `0x08` nor `0x20` ([`SoundPortal::blocks_sound`]), whatever
    /// palette lies beyond it. `None` when no portal counts.
    fn nearest_open_group_portal(&self, bsp: u16, cluster: u16, position: [f32; 3], kind: AcousticKind) -> Option<f32> {
        let acoustic = self.acoustic_bsps.iter().find(|a| a.bsp == bsp)?;
        let group = acoustic.groups(kind).of(cluster)?;
        group
            .designators
            .iter()
            .filter_map(|&d| acoustic.portals.get(usize::from(d & 0x7FFF)))
            .filter(|p| !p.blocks_sound)
            .map(|p| p.disc_distance(position))
            .filter(|d| d.is_finite())
            .min_by(f32::total_cmp)
    }

    /// Reach's cluster fallback, `game_sound_calculate_cluster_acoustic_state`
    /// \[traced: 360 `haloreach_tag_debug` `0x82F9D940`, MCC `reach_tag_test`
    /// `0x14015C460`\], and Halo 4's and H2AMP's, the same function \[traced:
    /// H4 360 `midnight_tag_debug` `0x82DA5E60` (palette at scenario
    /// `+1400`, 128 entries), H4 MCC `0x14017F090` (sort `0x14008A9F0` →
    /// `0x14008A5D0`, the same quicksort, compare `0x14017FA50`), H2AMP MCC
    /// `0x14017A6B0` (compare `0x14017B070`, byte for byte H4's); all three
    /// read the scenario's acoustics palette (stride 152, the larger of
    /// `+96` and `+24` as the reach), the portals' `0x28` flags and the
    /// disabled-palette mask as Reach does\]. Each portal of the listener's group (its sound
    /// cluster's `enclosing portal designators`) whose flags have neither
    /// `0x08` nor `0x20` reaches the palette of the cluster beyond it, the
    /// listener's own palette included (a portal inside the group leads to
    /// it), at the portal-disc distance alone (`structure_distance_to_portal`
    /// plus 0: Reach keeps no cluster distances). A palette keeps the
    /// distance when it is within the palette's larger cutoff (`real_max` of
    /// the ambience `+96` and the reverb `+24`), or within the distance
    /// already kept for it (a tie takes the later portal). Every entry of the
    /// palette the cluster labels index (the scenario's acoustics palette,
    /// [`Self::label_palettes`]) is then sorted by that distance, an
    /// unreached one at `FLT_MAX`, with [`qsort_4byte`]
    /// (`game_sound_distance_compare`, `d[a] > d[b]`). The ambience secondary
    /// is the first entry in that order within its own ambience cutoff, the
    /// reverb secondary the first within its reverb cutoff, each heard
    /// through the portal that reached it; the primary is the cluster's
    /// label. A disabled palette (`scenario_acoustics_get_palette_disabled`)
    /// is masked after the choice: its slot is left empty, not passed on.
    /// State `[1]` is [`Self::nearest_open_group_portal`]. Without a primary
    /// the secondaries lead the lists, as [`Self::selected`] takes them.
    fn reach_cluster_state(&self, bsp: u16, cluster: u16, position: [f32; 3]) -> EnvironmentSelection {
        let label = |c: u16| self.cluster_row(bsp, c).and_then(|(ambience, _)| ambience);
        let (base, count) = self.label_palettes.iter().find(|(b, _, _)| *b == bsp).map_or((0, self.backgrounds.len()), |&(_, base, count)| (base, count));
        let acoustic = self.acoustic_bsps.iter().find(|a| a.bsp == bsp);
        // Per palette entry: the distance kept and the portal it came through.
        let mut reached: Vec<Option<(f32, usize)>> = vec![None; count];
        if let Some(acoustic) = acoustic
            && let Some(group) = acoustic.ambience.of(cluster)
        {
            for &designator in &group.designators {
                let index = usize::from(designator & 0x7FFF);
                let Some(portal) = acoustic.portals.get(index) else { continue };
                if portal.blocks_sound {
                    continue;
                }
                let adjacent = if designator & 0x8000 != 0 { portal.front } else { portal.back };
                let Some(palette) = label(adjacent) else { continue };
                let Some(slot) = usize::from(palette).checked_sub(base).filter(|&i| i < count) else { continue };
                let distance = portal.disc_distance(position);
                let limit = reached[slot].map_or_else(|| self.reach(palette).unwrap_or(0.0), |(kept, _)| kept);
                if distance <= limit {
                    reached[slot] = Some((distance, index));
                }
            }
        }
        let distances: Vec<f32> = reached.iter().map(|r| r.map_or(f32::MAX, |(d, _)| d)).collect();
        let mut order: Vec<usize> = (0..count).collect();
        qsort_4byte(&mut order, |a, b| distances[a] > distances[b]);
        let palette_of = |slot: usize| u16::try_from(base + slot).ok();
        let secondary = |kind: AcousticKind| {
            let slot = order.iter().copied().find(|&i| palette_of(i).is_some_and(|p| distances[i] <= self.cutoff(kind, p)))?;
            let palette = palette_of(slot).filter(|&p| !self.disabled(Some(p)))?;
            let arc = reached[slot].and_then(|(_, index)| acoustic?.portals.get(index)).map(|p| SoundArc { center: p.centroid, radius: p.radius });
            Some(SelectedPalette { palette, distance: distances[slot], arc })
        };
        let primary = label(cluster).filter(|&p| !self.disabled(Some(p))).map(SelectedPalette::primary);
        let ambiences: Vec<SelectedPalette> = primary.into_iter().chain(secondary(AcousticKind::Ambience)).collect();
        let reverbs: Vec<SelectedPalette> = primary.into_iter().chain(secondary(AcousticKind::Reverb)).collect();
        let mut selected = self.selected(ambiences, reverbs, None, format!("cluster ({bsp}, {cluster})"));
        selected.reach_portal_distance = self.nearest_open_group_portal(bsp, cluster, position, AcousticKind::Ambience);
        selected
    }

    /// A palette's cutoff for `kind`.
    fn cutoff(&self, kind: AcousticKind, palette: u16) -> f32 {
        let i = usize::from(palette);
        match kind {
            AcousticKind::Ambience => self.backgrounds.get(i).map_or(0.0, |b| b.cutoff_distance),
            AcousticKind::Reverb => self.environments.get(i).map_or(0.0, |e| e.cutoff_distance),
        }
    }

    /// Cluster `cluster` of BSP `bsp`'s indices.
    fn cluster_row(&self, bsp: u16, cluster: u16) -> Option<(Option<u16>, Option<u16>)> {
        self.clusters.iter().find(|(b, _)| *b == bsp)?.1.get(usize::from(cluster)).copied()
    }

    fn disabled(&self, palette: Option<u16>) -> bool {
        palette.is_some_and(|p| self.disabled_palettes.contains(&p))
    }

    /// A palette's reach for the transition gate: the larger of its reverb
    /// and ambience cutoffs (Reach palette +24 and +96).
    fn reach(&self, palette: u16) -> Option<f32> {
        let i = usize::from(palette);
        match (self.backgrounds.get(i), self.environments.get(i)) {
            (Some(b), Some(e)) => Some(b.cutoff_distance.max(e.cutoff_distance)),
            (Some(b), None) => Some(b.cutoff_distance),
            (None, Some(e)) => Some(e.cutoff_distance),
            (None, None) => None,
        }
    }

    /// The selection of these palettes; `none` when it holds nothing.
    fn selected(&self, ambiences: Vec<SelectedPalette>, reverbs: Vec<SelectedPalette>, transition: Option<TransitionHandoff>, reason: String) -> EnvironmentSelection {
        let ambiences: Vec<SelectedPalette> = ambiences.into_iter().filter(|s| usize::from(s.palette) < self.backgrounds.len()).collect();
        let reverbs: Vec<SelectedPalette> = reverbs.into_iter().filter(|s| usize::from(s.palette) < self.environments.len()).collect();
        if ambiences.is_empty() && reverbs.is_empty() {
            return EnvironmentSelection { reason: "none".to_owned(), ..Default::default() };
        }
        EnvironmentSelection {
            background: ambiences.first().and_then(|s| self.backgrounds.get(usize::from(s.palette)).map(|b| (s.palette, b.clone()))),
            room: reverbs.first().and_then(|s| self.environments.get(usize::from(s.palette)).map(|e| (s.palette, e.clone()))),
            reason,
            secondary: ambiences.get(1).or(reverbs.get(1)).map(|s| s.palette),
            ambiences,
            reverbs,
            transition,
            unresolved: false,
            outside: false,
            underwater: false,
            halo2: None,
            reach_portal_distance: None,
        }
    }
}

/// The listener outside every active BSP (and sector and transition).
fn outside() -> EnvironmentSelection {
    EnvironmentSelection { reason: "outside".to_owned(), outside: true, ..Default::default() }
}

/// A BSP or cluster index as the byte a stored location holds; 255 and
/// above cannot be told from NONE there.
fn byte_of(v: u16) -> Option<u8> {
    u8::try_from(v).ok().filter(|&b| b != 0xFF)
}

/// The active BSP and cluster holding `position`: a resolved lookup, so no
/// cluster means outside every active BSP.
pub fn listener_cluster(level: &Level, position: [f32; 3]) -> ListenerCluster {
    ListenerCluster { bsp_cluster: level.cluster_at(position).map(|c| (u16::from(c.bsp), c.cluster)), resolved: true }
}

/// A reverb field's value and whether it is stored linear (a
/// `real_fraction`). Matched by its clean name without the range in
/// parentheses (`decay time (.1 to 20)` is `decay time`); `custom` fields of
/// the same name (Reach) are passed over.
pub(super) fn reverb_value(s: &TagStruct<'_>, name: &str) -> Option<(f32, bool)> {
    s.fields().find_map(|f| {
        let clean = f.clean_name();
        if !clean.split('(').next().unwrap_or("").trim().eq_ignore_ascii_case(name) {
            return None;
        }
        match f.value()? {
            TagFieldData::Real(v) => Some((v, false)),
            TagFieldData::RealFraction(v) => Some((v, true)),
            _ => None,
        }
    })
}

/// A Halo CE reverb fraction in dB through the EAX millibel parameter
/// `trunc(12000·f − 10000)` (see [`RoomDefinition`]).
pub(super) fn ce_fraction_to_db(fraction: f32) -> f32 {
    if fraction.is_finite() { (12000.0 * fraction - 10000.0).trunc() / 100.0 } else { -100.0 }
}

/// The room crossfade for an interpolation speed in 1/s (0: none stored).
pub(super) fn transition_ms(speed: f32) -> f32 {
    if speed > 1e-4 && speed.is_finite() { 1000.0 / speed } else { DEFAULT_TRANSITION_MS }
}

// ---------------------------------------------------------------------------
// Joining the forms

/// Row `i` of a list whose `count` entries were appended at `base`, as a row
/// of the whole list.
pub(super) fn rebase(i: Option<u16>, base: usize, count: usize) -> Option<u16> {
    let i = usize::from(i?);
    if i < count { u16::try_from(base + i).ok() } else { None }
}

/// The room of the `sound_environment` `path`; one that cannot be read is
/// noted.
fn room_definition(path: &str, tags: &Tags, notes: &mut Vec<String>) -> Option<Arc<RoomDefinition>> {
    match tags.runtime::<RoomDefinition>((b"snde", path), &()) {
        Ok(room) => Some(room),
        Err(error) => {
            notes.push(format!("sound_environment {path}: {error}"));
            None
        }
    }
}

impl EnvironmentEntry {
    /// Take what its tag says, the room at this row's own crossfade.
    fn set_room(&mut self, definition: &RoomDefinition) {
        let environment = self.environment.clone().unwrap_or_default();
        let transition_ms = transition_ms(self.interpolation_speed);
        self.room = match definition.ce {
            // The room the stepping starts from is the block's own.
            Some(ce) => Some(ce.room_params(&environment, transition_ms)),
            None => definition.room.as_ref().map(|room| RoomParams { environment, transition_ms, ..room.clone() }),
        };
        self.ce = definition.ce;
        self.aux.clone_from(&definition.aux);
        self.forced_lowpass = definition.forced_lowpass;
    }
}

/// The BSP's structure reference.
fn structure_of<'a>(level: &'a Level, b: &LoadedBsp) -> Option<&'a TagReference> {
    level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref())
}

impl EnvironmentPlan {
    /// BSP `b`'s own palettes, appended, and its clusters' stored labels into
    /// them: Halo CE, and a BSP the scenario has no record of. Returns where
    /// the two palettes are, `(base, count)`.
    fn append_own_palettes(&mut self, b: &LoadedBsp) -> [(usize, usize); 2] {
        let sound = &b.structure.parts.sound;
        let backgrounds = (self.backgrounds.len(), sound.backgrounds.len());
        let environments = (self.environments.len(), sound.environments.len());
        self.backgrounds.extend_from_slice(&sound.backgrounds);
        self.environments.extend_from_slice(&sound.environments);
        self.acoustics_types.extend_from_slice(&sound.types);
        let rows = sound.clusters.iter().map(|&(ambience, reverb)| (rebase(ambience, backgrounds.0, backgrounds.1), rebase(reverb, environments.0, environments.1))).collect();
        self.clusters.push((u16::from(b.index), rows));
        [backgrounds, environments]
    }

    /// Halo CE: the BSP's fog tables, their regions indexing
    /// [`Self::ce_fogs`].
    fn append_ce_fogs(&mut self, b: &LoadedBsp, tags: &Tags) {
        let sound = &b.structure.parts.sound;
        let Some(fog) = &sound.fog else { return };
        let fogs: Vec<Option<usize>> = sound.fogs.iter().map(|f| self.ce_fog_index(&f.path, tags)).collect();
        self.ce_fog.push(CeBspFog {
            bsp: u16::from(b.index),
            clusters: fog.clusters.clone(),
            planes: fog.planes.clone(),
            regions: fog.regions.iter().map(|region| region.and_then(|i| fogs.get(i).copied().flatten())).collect(),
        });
    }

    /// The [`Self::ce_fogs`] index of the `fog` `path`, read on first use
    /// with its `background sound` and `sound environment` appended to the
    /// plan's palettes as rows named `fog <path>` (`fog palette` → `fog`;
    /// 1-ce §5.2).
    fn ce_fog_index(&mut self, path: &str, tags: &Tags) -> Option<usize> {
        if let Some(i) = self.ce_fogs.iter().position(|f| f.path.eq_ignore_ascii_case(path)) {
            return Some(i);
        }
        let reference = TagReference { group: Some(u32::from_be_bytes(*b"fog ")), path: path.to_owned() };
        let tag = match tags.tag(&reference) {
            Ok(tag) => tag,
            Err(error) => {
                self.notes.push(format!("fog {path}: {error}; its sound environment is not considered"));
                return None;
            }
        };
        let root = tag.root();
        let definition = fog_definition_read(reference, &root);
        let name = format!("fog {path}");
        let background = root.reference("background sound").and_then(|looping| {
            self.backgrounds.push(BackgroundSound { name: name.clone(), looping: Some(looping.name.to_owned()), ..Default::default() });
            u16::try_from(self.backgrounds.len() - 1).ok()
        });
        let environment = root.reference("sound environment").and_then(|environment| {
            self.environments.push(EnvironmentEntry { name, environment: Some(environment.name.to_owned()), ..Default::default() });
            u16::try_from(self.environments.len() - 1).ok()
        });
        self.ce_fogs.push(CeFog { path: path.to_owned(), is_water: definition.is_water, distance_to_water_plane: definition.distance_to_water_plane, background, environment });
        Some(self.ce_fogs.len() - 1)
    }

    /// Halo 2: the scenario's palettes and cluster data, laid over each BSP
    /// as the game's `structure_bsp_postprocess` does at load **[traced:
    /// `halo2_tag_test` `0x4C0210` (tool `0x6ACF30`, the same code),
    /// `0x4BC710`]**: the record whose `bsp` names the BSP
    /// ([`halo2_cluster_data_for`]); its labels direct when current, by
    /// nearest centroid when stale ([`halo2_cluster_data_stale`]). A BSP no
    /// record names keeps its own palettes and labels.
    fn join_halo2(&mut self, level: &Level, tags: &Tags) {
        let acoustics = &level.scenario.acoustics;
        self.backgrounds.extend_from_slice(&acoustics.backgrounds);
        self.environments.extend_from_slice(&acoustics.environments);
        let palettes = [(0, self.backgrounds.len()), (0, self.environments.len())];
        for b in &level.bsps {
            let index = u16::from(b.index);
            let Some((element, record)) = structure_of(level, b).and_then(|r| halo2_cluster_data_for(&level.scenario.cluster_data, r)) else {
                let own = self.append_own_palettes(b);
                self.halo2_label_palettes.push((index, own));
                continue;
            };
            let labels = acoustics.cluster_data.get(element).map_or(&[][..], |(_, labels)| labels.as_slice());
            let stale = halo2_cluster_data_stale(level, tags, element, record, b, &mut self.notes);
            let bounds = &b.structure.parts.palettes.bounds;
            let rows = (0..b.structure.clusters.len())
                .map(|cluster| {
                    let entry = if stale { bounds.get(cluster).and_then(|b| halo2_nearest_centroid(b.center(), &record.centroids)) } else { Some(cluster) };
                    // The game sizes the labels to the centroids first, new
                    // ones NONE.
                    let (ambience, reverb) = entry.filter(|&e| e < record.centroids.len()).and_then(|e| labels.get(e)).copied().unwrap_or_default();
                    (rebase(ambience, 0, palettes[0].1), rebase(reverb, 0, palettes[1].1))
                })
                .collect();
            self.clusters.push((index, rows));
            // The scenario's palettes replaced the BSP's: its labels index
            // them.
            self.halo2_label_palettes.push((index, palettes));
        }
    }

    /// Halo 3 on: the scenario's acoustics palette, sectors and transitions,
    /// and each BSP's labels.
    fn join_acoustics(&mut self, level: &Level) {
        let acoustics = &level.scenario.acoustics;
        self.backgrounds.extend_from_slice(&acoustics.backgrounds);
        self.environments.extend_from_slice(&acoustics.environments);
        self.acoustics_types.extend_from_slice(&acoustics.types);
        self.sectors.extend_from_slice(&acoustics.sectors);
        self.transitions.extend_from_slice(&acoustics.transitions);
        let count = self.backgrounds.len();
        for b in &level.bsps {
            let index = u16::from(b.index);
            if cluster_data_source(&level.scenario, b.index).is_none() {
                // The stored labels index the BSP's own acoustics palette.
                let [(base, count), _] = self.append_own_palettes(b);
                self.label_palettes.push((index, base, count));
                continue;
            }
            let rows = cluster_palettes(&level.scenario, b.index, &b.structure.parts.palettes)
                .clusters
                .iter()
                .map(|cluster| {
                    let label = rebase(cluster.acoustics.and_then(|i| u16::try_from(i).ok()), 0, count);
                    (label, label)
                })
                .collect();
            self.clusters.push((index, rows));
            self.label_palettes.push((index, 0, count));
        }
    }

    /// Each active BSP's sound topology: its portals (the level's portal
    /// graph, with the BSP's `no one can hear through this`), its encoded
    /// cluster distances (Halo 2 through ODST; none from Reach on, where the
    /// pair distance is 0 as Ares without audibility) and the ambience and
    /// reverb groups over the plan's cluster labels.
    fn join_acoustic_bsps(&mut self, level: &Level) {
        let check_pending = self.game == Some(GameId::Halo3Odst);
        for b in &level.bsps {
            let index = u16::from(b.index);
            let Some(graph) = level.portals.bsp(b.index) else {
                self.notes.push(format!("BSP {index}: no portal graph; only the listener's own palette is selected"));
                continue;
            };
            let sound = &b.structure.parts.sound;
            let portals: Vec<SoundPortal> = graph
                .portals
                .iter()
                .enumerate()
                .map(|(i, p)| SoundPortal {
                    back: p.back,
                    front: p.front,
                    centroid: [p.centroid.x, p.centroid.y, p.centroid.z],
                    normal: [p.plane.i, p.plane.j, p.plane.k],
                    radius: p.radius,
                    blocks_sound: p.flags.no_way || sound.silent_portals.get(i).copied().unwrap_or(false),
                })
                .collect();
            let cluster_portals: Vec<Vec<u16>> = graph.clusters.iter().map(|c| c.portals.clone()).collect();
            let rows: &[ClusterPalettes] = self.clusters.iter().find(|(bsp, _)| *bsp == index).map(|(_, r)| r.as_slice()).unwrap_or_default();
            let ambience_labels: Vec<Option<u16>> = (0..cluster_portals.len()).map(|c| rows.get(c).and_then(|r| r.0)).collect();
            let reverb_labels: Vec<Option<u16>> = (0..cluster_portals.len()).map(|c| rows.get(c).and_then(|r| r.1)).collect();
            let ambience = AcousticGroups::build(&ambience_labels, &cluster_portals, &portals, check_pending);
            let reverb = if reverb_labels == ambience_labels { ambience.clone() } else { AcousticGroups::build(&reverb_labels, &cluster_portals, &portals, check_pending) };
            let distances = cluster_distances(sound, graph.clusters.len());
            self.acoustic_bsps.push(AcousticBsp { bsp: index, portals, distances, ambience, reverb });
        }
    }
}

/// `audibility[0]`'s cluster distances, for a BSP of `cluster_count`
/// clusters. An old Halo 2 BSP's `sound PAS data` gives none here: only the
/// obstruction reads it.
fn cluster_distances(sound: &StructureSound, cluster_count: usize) -> Option<ClusterDistances> {
    let (bounds, encoded) = match (sound.distances.as_deref(), &sound.audibility) {
        (Some(H2ClusterDistances::Audibility { bounds, codes, .. }), _) => (*bounds, codes),
        (Some(H2ClusterDistances::LegacyPas { .. }), _) | (None, None) => return None,
        (None, Some(row)) => (row.distance_bounds, &row.distances),
    };
    Some(ClusterDistances { cluster_count, bounds, encoded: encoded.clone() })
}

/// Halo 2: the `scenario cluster data` element `structure_bsp_postprocess`
/// takes for the BSP `bsp`, with its index: the first whose `bsp` names
/// it (`halo2_tag_test` `0x4C0210` compares the element's reference's tag
/// with the BSP's), with or without centroids.
fn halo2_cluster_data_for<'a>(cluster_data: &'a [ScenarioClusterData], bsp: &TagReference) -> Option<(usize, &'a ScenarioClusterData)> {
    cluster_data.iter().enumerate().find(|(_, d)| d.bsp.as_ref().is_some_and(|r| !r.path.is_empty() && r.path.eq_ignore_ascii_case(&bsp.path)))
}

/// Halo 2's staleness of cluster data element `element` (`halo2_tag_test`
/// `0x4BC710`): measured against the scenario BSP at the element's own
/// index, not the BSP that matched it: stale when the element's `bsp
/// checksum` differs from that BSP's import checksum or its centroid count
/// from that BSP's cluster count; not stale when that BSP's reference
/// names no tag.
fn halo2_cluster_data_stale(level: &Level, tags: &Tags, element: usize, d: &ScenarioClusterData, b: &LoadedBsp, notes: &mut Vec<String>) -> bool {
    let Some(r) = level.scenario.bsps.get(element).and_then(|s| s.structure.as_ref()).filter(|r| !r.path.is_empty()) else { return false };
    let measured = match structure_of(level, b) {
        Some(own) if own.path.eq_ignore_ascii_case(&r.path) => b.structure.clone(),
        Some(_) | None => match tags.runtime::<StructureBspModel>(r, &()) {
            Ok(structure) => structure,
            Err(error) => {
                notes.push(format!("BSP {}: cluster data element {element} is measured against {}, which would not read: {error}", b.index, r.path));
                return false;
            }
        },
    };
    d.bsp_checksum != measured.import_checksum as i32 || d.centroids.len() != measured.clusters.len()
}

/// Halo 2's search of a stale record (`halo2_tag_test` `0x4C0210`): the
/// first of `centroids` at the smallest squared distance from `center`,
/// summed y, x, z as the game does, with no test of the centroids or the
/// cluster's bounds.
fn halo2_nearest_centroid(center: RealPoint3d, centroids: &[RealPoint3d]) -> Option<usize> {
    let mut nearest: Option<(f32, usize)> = None;
    for (i, p) in centroids.iter().enumerate() {
        let d = (p.y - center.y) * (p.y - center.y) + (p.x - center.x) * (p.x - center.x) + (p.z - center.z) * (p.z - center.z);
        if d < nearest.map_or(f32::MAX, |(best, _)| best) {
            nearest = Some((d, i));
        }
    }
    nearest.map(|(_, i)| i)
}

/// Halo 4 / H2AMP's fresh-load transition resampling (grind-post.md:
/// `scenario_postprocess` `0x1401161a0` with bit 0 clear → `0x14017ee50` /
/// `0x140180790`, then the BSP connection `0x14017eda0` / `0x14017eeb0`):
/// each side's sample point, `(offset0, 0, h/2)` and `(−offset1, 0, h/2)` in
/// the transition's frame, is tested against the sectors in order; a hit
/// records the sector, clears the cluster reference and replaces the side's
/// palette with the sector's. A side still without a sector or BSP takes the
/// collision cluster at its point and that cluster's palette (a missing
/// palette does not invalidate the location). On Grind this changed 13 of 17
/// rows and made all 17 midpoints eligible.
/// The authored pair stays in [`TransitionGate::authored`].
fn resample_transitions(plan: &mut EnvironmentPlan, cluster_at: impl Fn([f32; 3]) -> Option<(u16, u16)>) {
    let (sectors, clusters) = (&plan.sectors, &plan.clusters);
    for t in &mut plan.transitions {
        let points = [t.world([t.offsets[0], 0.0, t.height * 0.5]), t.world([-t.offsets[1], 0.0, t.height * 0.5])];
        for (side, p) in points.into_iter().enumerate() {
            if let Some(s) = sectors.iter().position(|v| v.contains(p)) {
                t.locations[side] = AcousticLocation { sector: u16::try_from(s).ok(), bsp: None, cluster: None };
                t.samples[side] = sectors[s].palette;
                continue;
            }
            let location = t.locations[side];
            if location.sector.is_none()
                && location.bsp.is_none()
                && let Some((bsp, cluster)) = cluster_at(p)
            {
                t.locations[side] = AcousticLocation { sector: None, bsp: byte_of(bsp), cluster: byte_of(cluster) };
                t.samples[side] = clusters.iter().find(|(b, _)| *b == bsp).and_then(|(_, rows)| rows.get(usize::from(cluster))).and_then(|r| r.0);
            }
        }
    }
}

/// Halo 3 / ODST's order of the palettes the cluster query reached (Ares
/// `game_sound_find_cluster_attributes`, `game_sound_spatialization.cpp:
/// 165–175`): `palette_map` holds each of the palette's `count` entries in
/// index order, an entry not reached at `FLT_MAX` (H3 `0x7F7FFFFF` at
/// `0x18022CA8C`), sorted by [`qsort_4byte`] with `distance[a] >
/// distance[b]` (H3 `0x18022CA44`, ODST `0x1406F6190`); the reached entries
/// are read off in that order.
fn halo3_palette_order(touched: &[ReachedPalette], base: usize, count: usize) -> Vec<ReachedPalette> {
    let reached = |i: usize| touched.iter().find(|t| usize::from(t.palette) == base + i);
    let distances: Vec<f32> = (0..count).map(|i| reached(i).map_or(f32::MAX, |t| t.distance)).collect();
    let mut map: Vec<usize> = (0..count).collect();
    qsort_4byte(&mut map, |a, b| distances[a] > distances[b]);
    map.into_iter().filter_map(reached).copied().collect()
}

/// `qsort_4byte` (Ares `cseries/sort.cpp` `templated_sort<long>::qsort`;
/// \[traced: Halo 3 MCC `0x18013E850`, ODST `atlas_tag_test` `0x140455AB0`\]):
/// the CRT quicksort with an explicit stack and the middle element as
/// pivot, finishing a range of 8 or fewer with `shortsort` (move the first
/// greatest to the end, repeat). Not stable. `greater(a, b)` is the compare.
fn qsort_4byte(base: &mut [usize], greater: impl Fn(usize, usize) -> bool) {
    if base.len() < 2 {
        return;
    }
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let (mut lo, mut hi) = (0, base.len() - 1);
    loop {
        let size = hi - lo + 1;
        if size <= 8 {
            let mut end = hi;
            while end > lo {
                let max = (lo + 1..=end).fold(lo, |max, p| if greater(base[p], base[max]) { p } else { max });
                base.swap(max, end);
                end -= 1;
            }
        } else {
            base.swap(lo + size / 2, lo);
            let (mut loguy, mut higuy) = (lo, hi + 1);
            loop {
                loop {
                    loguy += 1;
                    if loguy > hi || greater(base[loguy], base[lo]) {
                        break;
                    }
                }
                loop {
                    higuy -= 1;
                    if higuy <= lo || greater(base[lo], base[higuy]) {
                        break;
                    }
                }
                if higuy < loguy {
                    break;
                }
                base.swap(loguy, higuy);
            }
            base.swap(lo, higuy);
            // `higuy - 1 - lo >= hi - loguy`, signed.
            if higuy as isize - 1 - lo as isize >= hi as isize - loguy as isize {
                if lo + 1 < higuy {
                    stack.push((lo, higuy - 1));
                }
                if loguy < hi {
                    lo = loguy;
                    continue;
                }
            } else {
                if loguy < hi {
                    stack.push((loguy, hi));
                }
                if lo + 1 < higuy {
                    hi = higuy - 1;
                    continue;
                }
            }
        }
        match stack.pop() {
            Some((l, h)) => (lo, hi) = (l, h),
            None => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `halo2_tag_test` `0x4C0210`: a BSP takes the first cluster data
    /// element whose `bsp` names it, wherever it stands in the block and
    /// though it has no centroids; a BSP no element names takes none.
    #[test]
    fn halo2_cluster_data_is_found_by_its_bsp_reference() {
        let named = |path: &str, centroids: usize| ScenarioClusterData { bsp: Some(TagReference { group: None, path: path.to_owned() }), centroids: vec![Default::default(); centroids], ..Default::default() };
        let data = [named("levels\\a\\b1", 2), named("levels\\a\\b0", 0), named("levels\\a\\b0", 3)];
        let bsp = |path: &str| TagReference { group: None, path: path.to_owned() };
        assert_eq!(halo2_cluster_data_for(&data, &bsp("Levels\\A\\B0")).map(|(i, _)| i), Some(1));
        assert_eq!(halo2_cluster_data_for(&data, &bsp("levels\\a\\b1")).map(|(i, _)| i), Some(0));
        assert!(halo2_cluster_data_for(&data, &bsp("levels\\a\\b2")).is_none());
    }

    /// `halo2_tag_test` `0x4C0210`: the first centroid at the smallest
    /// distance.
    #[test]
    fn halo2_takes_the_first_nearest_centroid() {
        let at = |x: f32| RealPoint3d { x, y: 0.0, z: 0.0 };
        assert_eq!(halo2_nearest_centroid(at(1.0), &[at(9.0), at(2.0), at(0.0)]), Some(1), "a tie keeps the first");
        assert_eq!(halo2_nearest_centroid(at(1.0), &[]), None);
    }

    fn background(name: &str, cutoff: f32) -> BackgroundSound {
        BackgroundSound { name: name.into(), looping: Some(format!("{name}_loop")), inside: None, cutoff_distance: cutoff, interpolation_speed: 0.0, scale_with_distance: cutoff > 0.0, scales: None, scale_with_weather: false, adjacent_scales: [false; 2], weather_sound: None, entry: None, exit: None }
    }

    fn environment(name: &str, cutoff: f32) -> EnvironmentEntry {
        EnvironmentEntry { name: name.into(), environment: Some(name.into()), room: None, aux: None, cutoff_distance: cutoff, interpolation_speed: 0.0, ce: None, forced_lowpass: None }
    }

    /// A 10 × 10 outline at Z 0, stored planes zero (an unprocessed tag).
    fn square(palette: Option<u16>, height: f32, sink: f32) -> SectorVolume {
        let points = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]];
        SectorVolume::new(points, [0.0; 3], [0.0; 3], height, sink, palette)
    }

    fn cluster(bsp: u8, cluster: u8) -> AcousticLocation {
        AcousticLocation { sector: None, bsp: Some(bsp), cluster: Some(cluster) }
    }

    /// A transition at the origin facing +x, its face 4 wide (stored `half
    /// width` 4) and 3 high, cluster (0, 1) behind and (0, 2) in front.
    fn gate(samples: [Option<u16>; 2]) -> TransitionGate {
        TransitionGate { center: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], width: 4.0, height: 3.0, samples, locations: [cluster(0, 1), cluster(0, 2)], offsets: [0.0; 2], authored: (samples, [cluster(0, 1), cluster(0, 2)]) }
    }

    /// Palette 0 reaches 1 (its reverb cutoff), palette 1 reaches 2 (its
    /// ambience cutoff), palette 2 is the cluster label.
    fn reach_plan() -> EnvironmentPlan {
        EnvironmentPlan {
            game: Some(GameId::HaloReach),
            backgrounds: vec![background("a", 0.5), background("b", 2.0), background("c", 0.0)],
            environments: vec![environment("a", 1.0), environment("b", 0.0), environment("c", 0.0)],
            clusters: vec![(0, vec![(None, None), (Some(2), Some(2)), (Some(2), Some(2))])],
            ..Default::default()
        }
    }

    #[test]
    fn a_sector_holds_between_its_sunk_bottom_and_raised_top() {
        let s = square(None, 5.0, 1.0);
        assert!(s.contains([5.0, 5.0, 2.0]));
        assert!(s.contains([5.0, 5.0, 4.9]), "below max Z + height");
        assert!(!s.contains([5.0, 5.0, 5.1]), "above the top plane");
        assert!(s.contains([5.0, 5.0, -0.9]), "the sink lowers the bottom");
        assert!(!s.contains([5.0, 5.0, -1.1]), "below the sunk bottom");
        assert!(!s.contains([11.0, 5.0, 2.0]), "outside the polygon");
        // A sloped outline: the top at the highest vertex Z plus height.
        let sloped = SectorVolume::new(vec![[0.0, 0.0, 0.0], [4.0, 0.0, 2.0], [4.0, 4.0, 2.0], [0.0, 4.0, 0.0]], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 1.0, 0.0, None);
        assert!(sloped.contains([1.0, 1.0, 2.9]) && !sloped.contains([1.0, 1.0, 3.1]));
        // Fewer than three points hold nothing.
        assert!(!SectorVolume::new(vec![[0.0; 3], [1.0, 0.0, 0.0]], [0.0; 3], [0.0; 3], 10.0, 10.0, None).contains([0.5, 0.0, 0.0]));
        assert!(!SectorVolume::new(Vec::new(), [0.0; 3], [0.0; 3], 10.0, 10.0, None).contains([0.0; 3]));
    }

    #[test]
    fn a_sector_flips_a_downward_plane_and_restores_a_near_zero_normal() {
        let points = vec![[0.0; 3], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0], [0.0, 4.0, 0.0]];
        let sector = SectorVolume::new(points, [-0.5, 0.0, -1.0], [0.00005, 0.0, 0.0], 2.0, 1.0, None);
        assert_eq!(sector.top, ([0.5, 0.0, 1.0], 3.0));
        assert_eq!(sector.bottom, ([0.0, 0.0, 1.0], -1.0));
        assert!(sector.contains([2.0, 2.0, 1.5]));
        assert!(!sector.contains([2.0, 2.0, 2.5]));
    }

    #[test]
    fn the_transition_side_picks_its_reach_and_its_primary() {
        let plan = reach_plan();
        let t = gate([Some(0), Some(1)]);
        let reach = |s: u16| plan.reach(s);
        let none = |_: u16| false;
        // Behind the face, listener in the front cluster: side 0 (sample 0,
        // reach 1) passes on the opposite side's location.
        let p = [-0.5, 0.0, 1.0];
        assert_eq!(t.distance(p, &cluster(0, 2), reach, none), Some(0.5));
        assert_eq!(t.palettes(p), (Some(1), Some(0)), "at or behind the face, sample 1 is primary");
        assert_eq!(t.distance([-1.5, 0.0, 1.0], &cluster(0, 2), reach, none), None, "beyond sample 0's reach");
        // In front, sample 1 reaches 2; the same side's location needs the
        // unexpanded face.
        assert_eq!(t.distance([0.5, 0.0, 1.0], &cluster(0, 2), reach, none), Some(0.5));
        assert_eq!(t.palettes([0.5, 0.0, 1.0]), (Some(0), Some(1)));
        assert_eq!(t.distance([0.5, 2.5, 1.0], &cluster(0, 2), reach, none), None, "same side, outside the face");
        assert_eq!(t.distance([0.5, 2.5, 1.0], &cluster(0, 1), reach, none), Some(1.0), "opposite side's location, expanded face");
        assert_eq!(t.distance([0.5, 0.0, 1.0], &cluster(0, 3), reach, none), None, "a location matching neither side");
        // A disabled sample excludes the whole transition; a missing one
        // disables its side.
        assert_eq!(t.distance([0.5, 0.0, 1.0], &cluster(0, 2), reach, |s| s == 0), None);
        assert_eq!(gate([None, Some(1)]).distance([-0.5, 0.0, 1.0], &cluster(0, 2), reach, none), None);
    }

    #[test]
    fn transition_then_sector_then_cluster() {
        let mut plan = reach_plan();
        plan.sectors = vec![square(Some(0), 5.0, 0.0)];
        // In front of x = -1 lies cluster (0, 1); behind, sector 0.
        plan.transitions = vec![TransitionGate { center: [-1.0, 5.0, 0.0], locations: [AcousticLocation { sector: Some(0), ..Default::default() }, cluster(0, 1)], ..gate([Some(0), Some(1)]) }];
        let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 1)) };
        // Outside the sector, 0.5 in front of the face, in its front cluster.
        let s = plan.select(at, [-0.5, 5.0, 1.0]);
        assert_eq!(s.reason, "transition 0");
        assert_eq!((s.background.map(|b| b.0), s.secondary), (Some(0), Some(1)));
        // Deep in the sector, past every transition's reach.
        let s = plan.select(at, [5.0, 5.0, 1.0]);
        assert_eq!((s.reason.as_str(), s.room.map(|r| r.0)), ("sector 0", Some(0)));
        // Disabling the sector's palette skips it (and the transition).
        plan.disabled_palettes = vec![0];
        let s = plan.select(at, [5.0, 5.0, 1.0]);
        assert_eq!((s.reason.as_str(), s.background.map(|b| b.0)), ("cluster (0, 1)", Some(2)));
        // The cluster label masked too: a real NONE.
        plan.disabled_palettes = vec![0, 2];
        assert_eq!(plan.select(at, [5.0, 5.0, 1.0]).reason, "none");
    }

    #[test]
    fn the_nearest_transition_wins_and_a_tie_keeps_the_first() {
        let mut plan = reach_plan();
        let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 2)) };
        let far = TransitionGate { center: [-0.8, 0.0, 0.0], ..gate([Some(0), Some(1)]) };
        let near = TransitionGate { center: [-0.2, 0.0, 0.0], ..gate([Some(1), Some(0)]) };
        plan.transitions = vec![far, near.clone()];
        assert_eq!(plan.select(at, [0.0, 0.0, 1.0]).reason, "transition 1");
        plan.transitions = vec![near.clone(), near];
        assert_eq!(plan.select(at, [0.0, 0.0, 1.0]).reason, "transition 0");
    }

    #[test]
    fn unresolved_is_not_none() {
        let plan = reach_plan();
        let s = plan.select(ListenerCluster::default(), [0.0; 3]);
        assert_eq!((s.reason.as_str(), s.background, s.room, s.unresolved), ("unresolved", None, None, true));
        // The lookup ran and found no cluster: outside, a real result.
        let s = plan.select(ListenerCluster { bsp_cluster: None, resolved: true }, [0.0; 3]);
        assert_eq!((s.reason.as_str(), s.unresolved, s.outside), ("outside", false, true));
        let s = plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((0, 0)) }, [0.0; 3]);
        assert_eq!((s.reason.as_str(), s.background, s.room), ("none", None, None));
        // A cluster the plan has no row for is NONE as well.
        assert_eq!(plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((3, 0)) }, [0.0; 3]).reason, "none");
    }

    #[test]
    fn classic_games_select_by_cluster_with_separate_indices() {
        let plan = EnvironmentPlan {
            game: Some(GameId::HaloCe),
            backgrounds: vec![background("a", 0.0), background("b", 0.0)],
            environments: vec![environment("x", 0.0)],
            clusters: vec![(1, vec![(Some(1), Some(0)), (None, None), (Some(0), None)])],
            sectors: vec![square(Some(0), 100.0, 100.0)],
            ..Default::default()
        };
        let s = plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((1, 0)) }, [5.0, 5.0, 0.0]);
        assert_eq!(s.reason, "cluster (1, 0)", "no sectors before Reach");
        assert_eq!((s.background.map(|b| b.0), s.room.map(|r| r.0)), (Some(1), Some(0)));
        assert_eq!(plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((1, 1)) }, [0.0; 3]).reason, "none");
        // `0x4B4A30`: a cluster without an environment is no candidate, so
        // its background is not selected either.
        assert_eq!(plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((1, 2)) }, [0.0; 3]).reason, "none");
        // Halo 2 keeps the separate indices.
        let h2 = EnvironmentPlan { game: Some(GameId::Halo2), ..plan };
        let s = h2.select(ListenerCluster { resolved: true, bsp_cluster: Some((1, 2)) }, [0.0; 3]);
        assert_eq!((s.background.map(|b| b.0), s.room), (Some(0), None));
    }

    fn ce_environment(name: &str, priority: i16) -> EnvironmentEntry {
        EnvironmentEntry { ce: Some(CeSoundEnvironment { priority, ..CeSoundEnvironment::DEFAULT }), ..environment(name, 0.0) }
    }

    /// B30 `b30a` cluster 0 under fog region 0's `water` (environment-producers.md):
    /// the cluster's `oceancliffs` / `mountains` and the fog's `underwater` pair,
    /// both priorities 0; a water fog plane at z = 0 with its `distance to
    /// water plane` 0.5.
    fn b30(cluster_priority: i16, fog_priority: i16) -> EnvironmentPlan {
        EnvironmentPlan {
            game: Some(GameId::HaloCe),
            backgrounds: vec![background("oceancliffs", 0.0), background("underwater", 0.0)],
            environments: vec![ce_environment("mountains", cluster_priority), ce_environment("underwater", fog_priority)],
            clusters: vec![(0, vec![(Some(0), Some(0)), (Some(0), None)])],
            ce_fog: vec![CeBspFog {
                bsp: 0,
                clusters: vec![Halo1ClusterFog::Plane(0), Halo1ClusterFog::Region(0)],
                planes: vec![Halo1FogPlane { front_region: Some(0), plane: [0.0, 0.0, 1.0, 0.0] }],
                regions: vec![Some(0)],
            }],
            ce_fogs: vec![CeFog { path: "levels\\b30\\water".into(), is_water: true, distance_to_water_plane: 0.5, background: Some(1), environment: Some(1) }],
            ..Default::default()
        }
    }

    fn pair(s: &EnvironmentSelection) -> (Option<String>, Option<String>, bool) {
        (s.background.as_ref().map(|b| b.1.name.clone()), s.room.as_ref().map(|r| r.1.name.clone()), s.underwater)
    }

    #[test]
    fn halo_ce_fog_is_considered_first_and_wins_a_tie() {
        let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 0)) };
        let s = |b: &str, e: &str, wet: bool| (Some(b.to_owned()), Some(e.to_owned()), wet);
        let plan = b30(0, 0);
        // Dry: above the plane.
        assert_eq!(pair(&plan.select(at, [0.0, 0.0, 1.0])), s("oceancliffs", "mountains", false));
        // Wet: under it, both priorities 0, the fog first keeps the tie.
        assert_eq!(pair(&plan.select(at, [0.0, 0.0, -1.0])), s("underwater", "underwater", true));
        // Raising the cluster's priority to 1 restores the dry pair in fog.
        assert_eq!(pair(&b30(1, 0).select(at, [0.0, 0.0, -1.0])), s("oceancliffs", "mountains", false));
        // Strictly greater: a cluster at −1 loses to the fog at −1 too.
        assert_eq!(pair(&b30(-1, -1).select(at, [0.0, 0.0, -1.0])), s("underwater", "underwater", true));
        // The winner starts at −32768: a candidate at −32768 never wins.
        assert_eq!(b30(i16::MIN, i16::MIN).select(at, [0.0, 0.0, -1.0]).reason, "none");
        assert_eq!(pair(&b30(i16::MIN, i16::MIN + 1).select(at, [0.0, 0.0, -1.0])), s("underwater", "underwater", true));
        // Invalid listener: neither.
        assert!(b30(0, 0).select(ListenerCluster { resolved: true, bsp_cluster: None }, [0.0; 3]).outside);
    }

    #[test]
    fn halo_ce_fog_region_from_the_listener() {
        let plan = b30(0, 0);
        // `n·p − d + w < 0`: the water fog's 0.5 lifts the surface.
        assert_eq!(plan.ce_fog_region(0, 0, [0.0, 0.0, -0.6]), Some(0));
        assert_eq!(plan.ce_fog_region(0, 0, [0.0, 0.0, -0.3]), None);
        assert_eq!(plan.ce_fog_region(0, 0, [0.0, 0.0, -0.5]), None, "strictly below");
        // A region cluster is wholly inside, wherever the listener is.
        assert_eq!(plan.ce_fog_region(0, 1, [0.0, 0.0, 100.0]), Some(0));
        assert_eq!(plan.ce_listener_fog(0, 1, [0.0; 3]).map(|f| f.is_water), Some(true));
        // A fog without `is water` adds nothing.
        let mut dry = plan.clone();
        dry.ce_fogs[0].is_water = false;
        assert_eq!(dry.ce_fog_region(0, 0, [0.0, 0.0, -0.3]), Some(0));
        // Cluster 1 has no environment: only the fog competes.
        let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 1)) };
        assert_eq!(pair(&plan.select(at, [0.0; 3])).1.as_deref(), Some("underwater"));
    }

    #[test]
    fn halo_ce_environment_steps_by_bounded_increments() {
        let mut a = CeSoundEnvironment::DEFAULT;
        let target = CeSoundEnvironment { priority: 3, values: [1.0, 0.01, 10.0, 20.0, 2.0, -1.0, 0.3, 0.5, 0.1, 0.0, 0.0, 20000.0] };
        a.step_toward(&target);
        let expected = [0.03, 0.01, 0.3, 1.1, 0.53, -0.03, 0.11, 0.03, 0.043, 0.97, 0.97, 5600.0];
        for (i, (v, e)) in a.values.iter().zip(expected).enumerate() {
            assert!((v - e).abs() < 1e-5, "value {i}: {v} vs {e}");
        }
        assert_eq!(a.priority, 3);
        for _ in 0..1000 {
            a.step_toward(&target);
        }
        assert!(a.values.iter().zip(target.values).all(|(v, t)| (v - t).abs() <= t.abs() * 1e-6), "{:?}", a.values);
        // The room it publishes is the tag conversion's.
        let r = CeSoundEnvironment::DEFAULT.room_params("x", 0.0);
        assert_eq!((r.room_db, r.decay_time_s, r.hf_reference_hz), (-100.0, 1.0, 5000.0));
    }

    #[test]
    fn units_and_rebasing() {
        // Halo CE: trunc(12000·f − 10000) mB (acoustic-dsp.md §3).
        assert_eq!(ce_fraction_to_db(1.0), 20.0);
        assert_eq!(ce_fraction_to_db(0.5), -40.0);
        assert_eq!(ce_fraction_to_db(0.0), -100.0);
        assert_eq!(ce_fraction_to_db(0.123_45), -85.18, "truncated to whole millibels");
        assert_eq!(transition_ms(0.0), DEFAULT_TRANSITION_MS);
        assert_eq!(transition_ms(2.0), 500.0);
        assert_eq!(rebase(Some(2), 3, 4), Some(5));
        assert_eq!(rebase(Some(4), 3, 4), None, "past the palette");
        assert_eq!(rebase(None, 3, 4), None);
        assert_eq!(byte_of(255), None);
    }

    #[test]
    fn sectors_and_transitions_do_not_need_a_cluster() {
        // reach-transition-gate.md rule 7: outside every BSP the sector still
        // catches the point; past it, the listener is outside.
        let mut plan = reach_plan();
        plan.sectors = vec![square(Some(1), 5.0, 0.0)];
        let outside_bsps = ListenerCluster { bsp_cluster: None, resolved: true };
        let s = plan.select(outside_bsps, [5.0, 5.0, 1.0]);
        assert_eq!((s.reason.as_str(), s.background.map(|b| b.0)), ("sector 0", Some(1)));
        let s = plan.select(outside_bsps, [50.0, 5.0, 1.0]);
        assert!(s.outside && s.ambiences.is_empty() && s.reverbs.is_empty());
        // A transition whose far side is the all-NONE location matches a
        // listener outside every BSP and every sector.
        plan.sectors.clear();
        plan.transitions = vec![TransitionGate { locations: [AcousticLocation::default(), cluster(0, 2)], ..gate([Some(0), Some(1)]) }];
        let s = plan.select(outside_bsps, [0.5, 0.0, 1.0]);
        assert_eq!(s.reason, "transition 0");
        let t = s.transition.expect("handoff");
        assert_eq!((t.distance, t.center, t.radius), (0.5, [0.0, 0.0, 1.5], 2.5));
        assert_eq!(s.ambiences.len(), 2, "primary and secondary");
        assert_eq!((s.ambiences[1].palette, s.ambiences[1].distance), (1, 0.5));
        assert_eq!(s.reverbs, s.ambiences, "the other side occupies both secondaries");
    }

    /// Clusters 0 | 1 | 2 in a row along +x, portals at x = 10 (0 → 1) and
    /// x = 20 (1 → 2), each a disc of radius 2 facing +x.
    fn row_bsp(labels: [Option<u16>; 3]) -> (EnvironmentPlan, Vec<SoundPortal>) {
        let portal = |x: f32, back: u16, front: u16| SoundPortal { back, front, centroid: [x, 0.0, 0.0], normal: [1.0, 0.0, 0.0], radius: 2.0, blocks_sound: false };
        let portals = vec![portal(10.0, 0, 1), portal(20.0, 1, 2)];
        let cluster_portals = vec![vec![0], vec![0, 1], vec![1]];
        let labels = labels.to_vec();
        let groups = AcousticGroups::build(&labels, &cluster_portals, &portals, false);
        let plan = EnvironmentPlan {
            game: Some(GameId::Halo3),
            backgrounds: vec![background("a", 3.0), background("b", 3.0), background("c", 30.0)],
            environments: vec![environment("a", 1.0), environment("b", 1.0), environment("c", 1.0)],
            clusters: vec![(0, labels.iter().map(|l| (*l, *l)).collect())],
            acoustic_bsps: vec![AcousticBsp { bsp: 0, portals: portals.clone(), distances: None, ambience: groups.clone(), reverb: groups }],
            ..Default::default()
        };
        (plan, portals)
    }

    #[test]
    fn groups_record_every_portal_once_pointing_at_the_far_side() {
        let (plan, _) = row_bsp([Some(0), Some(0), Some(1)]);
        let groups = &plan.acoustic_bsps[0].ambience;
        // Clusters 0 and 1 share palette 0: one group with the internal
        // portal 0 and the boundary portal 1 (far side front: high bit).
        assert_eq!(groups.groups.len(), 2);
        assert_eq!((groups.groups[0].members.as_slice(), groups.groups[0].designators.as_slice()), (&[0u16, 1][..], &[0x8000u16, 0x8001][..]));
        // Cluster 2's group records portal 1 toward its back side.
        assert_eq!((groups.groups[1].members.as_slice(), groups.groups[1].designators.as_slice()), (&[2u16][..], &[1u16][..]));
        assert_eq!(groups.cluster_group, vec![Some(0), Some(0), Some(1)]);
        // All NONE is one group too (grind-post.md: `(NONE, 33, 87)`).
        let all_none = AcousticGroups::build(&[None, None, None], &[vec![0], vec![0, 1], vec![1]], &row_bsp([None; 3]).1, true);
        assert_eq!((all_none.groups.len(), all_none.groups[0].designators.len()), (1, 2));
    }

    #[test]
    fn reach_cluster_fallback_measures_the_nearest_open_portal() {
        // 0x14015C460: state[1] is the smallest disc distance to a portal of
        // the listener's cluster that does not block sound.
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let (mut plan, _) = row_bsp([Some(0), Some(1), Some(2)]);
            plan.game = Some(game);
            let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 1)) };
            let s = plan.select(at, [18.5, 0.0, 0.0]);
            assert_eq!(s.reach_portal_distance, Some(1.5), "{game:?}");
            plan.acoustic_bsps[0].portals[1].blocks_sound = true;
            assert_eq!(plan.select(at, [18.5, 0.0, 0.0]).reach_portal_distance, Some(8.5), "{game:?}");
        }
    }

    /// Reach's cluster fallback (`game_sound_calculate_cluster_acoustic_state`,
    /// 360 `0x82F9D940`): the listener's own palette is reached through a
    /// portal inside its group like any other, ties follow the game's
    /// quicksort, and a disabled choice is masked rather than passed on.
    /// Halo 4 (360 `0x82DA5E60`, MCC `0x14017F090`) and H2AMP (MCC
    /// `0x14017A6B0`) run the same function.
    #[test]
    fn reach_cluster_fallback_follows_the_games_selection() {
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            cluster_fallback_follows_the_games_selection(game);
        }
    }

    fn cluster_fallback_follows_the_games_selection(game: GameId) {
        let at = ListenerCluster { resolved: true, bsp_cluster: Some((0, 1)) };
        // Clusters 0 and 1 share palette 0 (the internal portal 0 at x =
        // 10); cluster 2 is palette 1 beyond portal 1 at x = 20. From x = 12
        // the own palette is reached at 2, inside its ambience cutoff 3, so
        // it is the ambience secondary though palette 1 (8 away, cutoff 30)
        // was reached too; no entry is within a reverb cutoff of 1.
        let (mut plan, _) = row_bsp([Some(0), Some(0), Some(1)]);
        plan.game = Some(game);
        plan.backgrounds = vec![background("a", 3.0), background("b", 30.0), background("c", 30.0)];
        let s = plan.select(at, [12.0, 0.0, 0.0]);
        let through = SoundArc { center: [10.0, 0.0, 0.0], radius: 2.0 };
        assert_eq!(s.ambiences, vec![SelectedPalette::primary(0), SelectedPalette { palette: 0, distance: 2.0, arc: Some(through) }], "{game:?}");
        assert_eq!(s.reverbs, vec![SelectedPalette::primary(0)], "{game:?}");
        // Palettes 0 and 1 both 5 from x = 15 in cluster 1 (palette 2, not
        // reached): `qsort_4byte` over [5, 5, FLT_MAX] gives [1, 0, 2].
        let (mut plan, _) = row_bsp([Some(0), Some(2), Some(1)]);
        plan.game = Some(game);
        plan.backgrounds = vec![background("a", 30.0), background("b", 30.0), background("c", 30.0)];
        let palettes = |s: &EnvironmentSelection| s.ambiences.iter().map(|p| (p.palette, p.distance)).collect::<Vec<_>>();
        assert_eq!(palettes(&plan.select(at, [15.0, 0.0, 0.0])), vec![(2, 0.0), (1, 5.0)], "{game:?}");
        // The chosen secondary disabled: the slot stays empty; palette 0 is
        // not taken in its place.
        plan.disabled_palettes = vec![1];
        assert_eq!(palettes(&plan.select(at, [15.0, 0.0, 0.0])), vec![(2, 0.0)], "{game:?}");
    }

    #[test]
    fn halo3_ties_follow_the_games_quicksort() {
        // The listener in cluster 1 (palette 0) halfway between portal 0
        // (cluster 0, palette 2) and portal 1 (cluster 2, palette 1): both
        // neighbors at 5. `qsort_4byte` over [0, 1, 2] with distances [0,
        // 5, 5] moves the first greatest (palette 1) to the end: [0, 2, 1].
        let (mut plan, _) = row_bsp([Some(2), Some(0), Some(1)]);
        plan.backgrounds = vec![background("a", 30.0), background("b", 30.0), background("c", 30.0)];
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            plan.game = Some(game);
            let s = plan.cluster_attributes(0, 1, [15.0, 0.0, 0.0], AcousticKind::Ambience, 2);
            assert_eq!(s.iter().map(|s| (s.palette, s.distance)).collect::<Vec<_>>(), vec![(0, 0.0), (2, 5.0)], "{game:?}");
        }
        // Halo 2 sorts the same way (halo2_tag_test 0x44CD70 → 0x51F170,
        // compare 0x450920), for its sound environments too (0x44D9E0).
        plan.game = Some(GameId::Halo2);
        plan.environments = vec![environment("a", 30.0), environment("b", 30.0), environment("c", 30.0)];
        for kind in [AcousticKind::Ambience, AcousticKind::Reverb] {
            let s = plan.cluster_attributes(0, 1, [15.0, 0.0, 0.0], kind, 2);
            assert_eq!(s.iter().map(|s| s.palette).collect::<Vec<_>>(), vec![0, 2], "{kind:?}");
        }
        // A listed Halo 2 palette sorts that range alone, per kind.
        plan.backgrounds.push(background("d", 30.0));
        plan.halo2_label_palettes = vec![(0, [(0, 3), (0, 3)])];
        let s = plan.cluster_attributes(0, 1, [15.0, 0.0, 0.0], AcousticKind::Ambience, 2);
        assert_eq!(s.iter().map(|s| s.palette).collect::<Vec<_>>(), vec![0, 2]);
        // A plan with no title keeps the palette-index tie order (Reach,
        // Halo 4 and H2AMP never come here: their fallback,
        // `reach_cluster_state`, sorts with the quicksort).
        plan.game = None;
        let s = plan.cluster_attributes(0, 1, [15.0, 0.0, 0.0], AcousticKind::Ambience, 2);
        assert_eq!(s.iter().map(|s| s.palette).collect::<Vec<_>>(), vec![0, 1]);
        // A listed palette range sorts that range alone: palettes 0..3 of a
        // plan with an untouched fourth row behave as above.
        plan.game = Some(GameId::Halo3);
        plan.backgrounds.push(background("d", 30.0));
        plan.label_palettes = vec![(0, 0, 3)];
        let s = plan.cluster_attributes(0, 1, [15.0, 0.0, 0.0], AcousticKind::Ambience, 2);
        assert_eq!(s.iter().map(|s| s.palette).collect::<Vec<_>>(), vec![0, 2]);
    }

    #[test]
    fn qsort_4byte_sorts_and_is_not_stable() {
        let distances = [3.0_f32, 1.0, 1.0, 0.0, 2.0, 1.0, 5.0, 1.0, 0.5, 2.0, 1.0, 4.0];
        let mut map: Vec<usize> = (0..distances.len()).collect();
        qsort_4byte(&mut map, |a, b| distances[a] > distances[b]);
        assert!(map.windows(2).all(|w| distances[w[0]] <= distances[w[1]]), "{map:?}");
        let mut sorted = map.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..distances.len()).collect::<Vec<_>>());
        let mut short = vec![0, 1, 2];
        qsort_4byte(&mut short, |a, b| [0.0, 5.0, 5.0][a] > [0.0, 5.0, 5.0][b]);
        assert_eq!(short, vec![0, 2, 1]);
    }

    #[test]
    fn the_cluster_fallback_reaches_neighbors_through_portals() {
        let (plan, _) = row_bsp([Some(0), Some(1), Some(2)]);
        // In cluster 1, 1.5 from portal 1's disc (x = 18.5): palette 2's
        // ambience (cutoff 30) is in reach, palette 0 (cutoff 3) at 8.5 is
        // not; the listener's own palette comes first.
        let near = plan.cluster_attributes(0, 1, [18.5, 0.0, 0.0], AcousticKind::Ambience, 2);
        assert_eq!(near.iter().map(|s| (s.palette, s.distance)).collect::<Vec<_>>(), vec![(1, 0.0), (2, 1.5)]);
        assert_eq!(near[1].arc, Some(SoundArc { center: [20.0, 0.0, 0.0], radius: 2.0 }));
        // Reverb cutoffs are 1: nothing but the primary there.
        assert_eq!(plan.cluster_attributes(0, 1, [18.5, 0.0, 0.0], AcousticKind::Reverb, 2).len(), 1);
        // Inside the reverb cutoff of portal 0's far side.
        let reverbs = plan.cluster_attributes(0, 1, [10.5, 0.0, 0.0], AcousticKind::Reverb, 2);
        assert_eq!(reverbs.iter().map(|s| s.palette).collect::<Vec<_>>(), vec![1, 0]);
        // A sound-blocking portal is skipped.
        let mut blocked = plan.clone();
        blocked.acoustic_bsps[0].portals[0].blocks_sound = true;
        assert_eq!(blocked.cluster_attributes(0, 1, [10.5, 0.0, 0.0], AcousticKind::Reverb, 2).len(), 1);
        // Halo 3 selects both through `select`.
        let s = plan.select(ListenerCluster { resolved: true, bsp_cluster: Some((0, 1)) }, [18.5, 0.0, 0.0]);
        assert_eq!((s.ambiences.len(), s.reverbs.len(), s.secondary), (2, 1, Some(2)));
        // A listener whose own palette is NONE still hears a neighbor.
        let (plan, _) = row_bsp([None, Some(1), Some(1)]);
        let s = plan.cluster_attributes(0, 0, [9.0, 0.0, 0.0], AcousticKind::Ambience, 2);
        assert_eq!(s.iter().map(|s| (s.palette, s.distance)).collect::<Vec<_>>(), vec![(1, 1.0)]);
    }

    /// `halo2_tag_test` `0x451D10` over `0x44CD70`'s results: the
    /// listener's own palette's portal is the least disc-plus-pair distance
    /// among the portals not blocking sound (not the group's nearest
    /// portal); a later palette sharing the primary's background gives the
    /// primary its portal and, flagged, its interior as the primary's
    /// portal or exterior scale; each background is tracked once; an entry's
    /// scale distance is the portal disc alone, its gain distance adds the
    /// cluster pair's.
    #[test]
    fn halo2_tracks_each_background_once_from_its_portal() {
        let (plan, _) = row_bsp([Some(0), Some(1), Some(2)]);
        let mut plan = EnvironmentPlan { game: Some(GameId::Halo2), ..plan };
        let at = |c: u16| ListenerCluster { resolved: true, bsp_cluster: Some((0, c)) };
        // A sound-blocking portal 1 (1.5 away) is not the primary's: portal
        // 0's disc, 8.5 away, is.
        let mut blocked = plan.clone();
        blocked.acoustic_bsps[0].portals[1].blocks_sound = true;
        let s = blocked.select(at(1), [18.5, 0.0, 0.0]);
        assert_eq!(s.ambiences.iter().map(|a| a.palette).collect::<Vec<_>>(), vec![1]);
        let h2 = s.halo2.expect("Halo 2 entries");
        assert!(h2.inside);
        assert_eq!(h2.entries.len(), 1);
        assert!((h2.entries[0].portal_distance - 8.5).abs() < 1e-5, "{h2:?}");
        // Palette 2 plays palette 1's background, overriding its scales;
        // palette 1 takes its adjacent scales. Clusters 0 and 1 are 2 apart.
        plan.backgrounds[2].looping = plan.backgrounds[1].looping.clone();
        plan.backgrounds[2].scales = Some([0.25, 0.5, 0.75]);
        plan.backgrounds[1].adjacent_scales = [true, false];
        plan.acoustic_bsps[0].distances = Some(ClusterDistances { cluster_count: 3, bounds: (2.0, 255.0), encoded: vec![1, 0, 0] });
        // At x = 11: palette 0 through portal 0 (disc 1, gain distance 3,
        // within its cutoff 3), palette 2 through portal 1 (disc 9).
        let s = plan.select(at(1), [11.0, 0.0, 0.0]);
        assert_eq!(s.ambiences.iter().map(|a| (a.palette, a.distance)).collect::<Vec<_>>(), vec![(1, 0.0), (0, 3.0)], "palette 2's background is palette 1's: passed over");
        let h2 = s.halo2.expect("Halo 2 entries");
        assert_eq!(h2.entries.len(), 2);
        assert!((h2.entries[0].portal_distance - 9.0).abs() < 1e-5, "the primary takes palette 2's portal: {h2:?}");
        assert_eq!((h2.entries[0].portal_scale, h2.entries[0].exterior_scale), (Some(0.25), None));
        assert!((h2.entries[1].portal_distance - 1.0).abs() < 1e-5, "the disc alone: {h2:?}");
        assert_eq!((h2.entries[1].portal_scale, h2.entries[1].exterior_scale), (None, None));
        // Halo 3 keeps the first two palettes, duplicates and all.
        let h3 = EnvironmentPlan { game: Some(GameId::Halo3), ..plan.clone() }.select(at(1), [18.5, 0.0, 0.0]);
        assert_eq!(h3.ambiences.iter().map(|a| a.palette).collect::<Vec<_>>(), vec![1, 2]);
        assert!(h3.halo2.is_none());
        let s = plan.select(at(1), [18.5, 0.0, 0.0]);
        assert_eq!(s.ambiences.iter().map(|a| a.palette).collect::<Vec<_>>(), vec![1], "Halo 2: one background, once");
    }

    #[test]
    fn portal_disc_and_cluster_distances() {
        let p = SoundPortal { back: 0, front: 1, centroid: [0.0; 3], normal: [0.0, 0.0, 2.0], radius: 1.0, blocks_sound: false };
        assert_eq!(p.disc_distance([0.5, 0.0, 3.0]), 3.0, "over the disc: the plane distance");
        assert!((p.disc_distance([4.0, 0.0, 4.0]) - 5.0).abs() < 1e-6, "beyond the rim: sqrt(h² + (ρ − r)²)");
        // Four clusters: pairs (0,1) (0,2) (0,3) (1,2) (1,3) (2,3).
        let d = ClusterDistances { cluster_count: 4, bounds: (2.0, 255.0), encoded: vec![0, 1, 254, 255, 127, 3] };
        assert_eq!(d.distance(1, 1), 0.0);
        assert_eq!(d.distance(1, 0), 0.0, "byte 0");
        assert_eq!(d.distance(0, 2), 2.0, "byte 1 is the lower bound");
        assert_eq!(d.distance(3, 0), 255.0, "byte 254 the upper");
        assert_eq!(d.distance(1, 2), 256.0, "byte 255");
        assert!((d.distance(1, 3) - (2.0 + 126.0 / 253.0 * 253.0)).abs() < 1e-4);
        let stale = ClusterDistances { cluster_count: 5, ..d };
        assert_eq!(stale.distance(1, 2), 0.0, "a table of the wrong size is not indexed");
    }

    #[test]
    fn ambience_gains() {
        // h2-groups.md: cutoff 1, distances ±0.25 / ±0.5.
        let db = |g: f32| 20.0 * g.log10();
        assert!(db(ambience_gain(GameId::Halo2, 1.0, 0.0)).abs() < 1e-4);
        let t: f32 = 0.75;
        let expected = AMBIENCE_FLOOR + (1.0 - AMBIENCE_FLOOR) * t * t * (3.0 - 2.0 * t);
        assert!((ambience_gain(GameId::Halo2, 1.0, 0.25) - expected).abs() < 1e-6);
        assert!((db(ambience_gain(GameId::Halo3, 1.0, 1.0)) + 64.0).abs() < 1e-3, "at the cutoff: −64 dB");
        // reach-ambience-reentry.md: d 0.375 with cutoff 2 gives 0.9078.
        assert!((ambience_gain(GameId::HaloReach, 2.0, 0.375) - 0.907_772).abs() < 2e-3);
        // Halo 4 / H2AMP: a zero cutoff is −64 dB even at distance 0; 2 is 0 dB.
        assert!((db(ambience_gain(GameId::Halo4, 0.0, 0.0)) + 64.0).abs() < 1e-3);
        assert!(db(ambience_gain(GameId::Halo2Amp, 2.0, 0.0)).abs() < 1e-4);
        // Reach (`0x1400C63A0`: a cutoff within 1e-4 of zero is "outside"):
        // a zero cutoff is −64 dB even at distance 0; a positive one is
        // 0 dB at the primary's distance 0.
        assert!((db(ambience_gain(GameId::HaloReach, 0.0, 0.0)) + 64.0).abs() < 1e-3, "Reach: zero cutoff");
        assert!((db(ambience_gain(GameId::HaloReach, 0.00005, 0.0)) + 64.0).abs() < 1e-3, "Reach: within 1e-4 of zero");
        assert!(db(ambience_gain(GameId::HaloReach, 3.0, 0.0)).abs() < 1e-4, "Reach's primary at distance 0");
    }

    fn near4(a: [f32; 4], b: [f32; 4]) {
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-3), "{a:?} vs {b:?}");
    }

    #[test]
    fn a_full_image_is_unity_on_every_speaker() {
        near4(ReverbImage::FULL.gains(), [1.0; 4]);
    }

    #[test]
    fn image_gains_blend_the_arc_overlap_from_the_fallback() {
        use std::f32::consts::PI;
        // verify_dsp.py `azimuth`: arc (−π/2, π/2), pitch 0.25, fallback
        // 0.3: front speakers overlap 3/4 of a half circle, rear 1/4.
        let image = ReverbImage { start: -0.5 * PI, end: 0.5 * PI, pitch_factor: 0.25, fallback: 0.3 };
        let front = 0.3 + 0.25 * (0.75 - 0.3);
        let rear = 0.3 + 0.25 * (0.25 - 0.3);
        near4(image.gains(), [front, front, rear, rear]);
        // Wrapped: (π/2, 3π/2) reaches −135° through the next turn.
        let wrapped = ReverbImage { start: 0.5 * PI, end: 1.5 * PI, pitch_factor: 1.0, fallback: 0.0 };
        near4(wrapped.gains(), [0.25, 0.25, 0.75, 0.75]);
        // Zero width keeps only the fallback's share.
        let point = ReverbImage { start: 0.25 * PI, end: 0.25 * PI, pitch_factor: 0.0, fallback: 0.7 };
        near4(point.gains(), [0.7; 4]);
    }

    #[test]
    fn reach_images_point_the_secondary_at_the_disc_and_the_primary_away() {
        // Listener at the origin facing +x; the disc 2 ahead, radius 1;
        // handoff distance 0.5, secondary cutoff 2 (f = ±0.25).
        let listener = ListenerState::default();
        let arc = SoundArc { center: [2.0, 0.0, 0.0], radius: 1.0 };
        let secondary = ReverbImage::reach(&listener, &arc, 0.5, 2.0, false);
        let width = 0.25f32.acos() * 0.75;
        assert!((secondary.start + width).abs() < 1e-4 && (secondary.end - width).abs() < 1e-4, "{secondary:?}");
        assert_eq!((secondary.pitch_factor, secondary.fallback), (1.0, 0.0));
        near4(secondary.gains(), [0.564_67, 0.564_67, 0.064_67, 0.064_67]);
        let primary = ReverbImage::reach(&listener, &arc, 0.5, 2.0, true);
        near4(primary.gains(), [0.330_44, 0.330_44, 0.830_44, 0.830_44]);
        // Turning the listener to face −x swaps front and rear.
        let turned = ListenerState { forward: [-1.0, 0.0, 0.0], ..ListenerState::default() };
        near4(ReverbImage::reach(&turned, &arc, 0.5, 2.0, false).gains(), [0.064_67, 0.064_67, 0.564_67, 0.564_67]);
    }

    #[test]
    fn a_disc_overhead_falls_back_evenly() {
        // Straight above: h = 1, pitch factor 0; at distance 0 the primary's
        // fallback is 1/2 on every speaker.
        let arc = SoundArc { center: [0.0, 0.0, 2.0], radius: 1.0 };
        let image = ReverbImage::reach(&ListenerState::default(), &arc, 0.0, 2.0, true);
        assert_eq!(image.pitch_factor, 0.0);
        near4(image.gains(), [0.5; 4]);
    }

    #[test]
    fn reach_images_follow_the_selection() {
        let plan = EnvironmentPlan { environments: vec![environment("a", 0.0), environment("b", 2.0)], ..EnvironmentPlan::default() };
        let arc = SoundArc { center: [2.0, 0.0, 0.0], radius: 1.0 };
        let selection = EnvironmentSelection {
            reverbs: vec![SelectedPalette::primary(0), SelectedPalette { palette: 1, distance: 0.5, arc: Some(arc) }],
            ..EnvironmentSelection::default()
        };
        let listener = ListenerState::default();
        let images = reach_reverb_images(GameId::HaloReach, &plan, &selection, &listener);
        assert_eq!(images, vec![ReverbImage::reach(&listener, &arc, 0.5, 2.0, true), ReverbImage::reach(&listener, &arc, 0.5, 2.0, false)]);
        assert_eq!(reach_reverb_images(GameId::Halo3, &plan, &selection, &listener), vec![ReverbImage::FULL; 2]);
        let alone = EnvironmentSelection { reverbs: vec![SelectedPalette::primary(0)], ..EnvironmentSelection::default() };
        assert_eq!(reach_reverb_images(GameId::HaloReach, &plan, &alone, &listener), vec![ReverbImage::FULL]);
    }

    #[test]
    fn a_transition_face_and_frame() {
        let t = TransitionGate { up: [0.0, 0.0, 1.0], forward: [0.0, 1.0, 0.0], center: [1.0, 2.0, 3.0], width: 3.0, height: 4.0, ..gate([None, None]) };
        // grind-post.md #1/#6: the resampled side takes the sector's
        // location and palette; the authored pair stays for the inspector.
        let mut plan = EnvironmentPlan { sectors: Vec::new(), transitions: vec![TransitionGate { offsets: [1.0, 1.0], ..gate([Some(3), Some(4)]) }], ..Default::default() };
        let authored = plan.transitions[0].authored;
        resample_transitions(&mut plan, |p| (p[0] > 0.0).then_some((0, 7)));
        let r = &plan.transitions[0];
        assert_eq!(r.authored, authored, "authored kept");
        assert_eq!(r.locations[0], cluster(0, 1), "a located side is not refilled by the BSP pass");
        // forward +y, up +z: the lateral axis up × forward is −x.
        assert_eq!(t.world([1.0, 1.0, 2.0]), [0.0, 3.0, 5.0]);
        assert_eq!(t.face(), SoundArc { center: [1.0, 2.0, 5.0], radius: 2.5 });
    }
}
