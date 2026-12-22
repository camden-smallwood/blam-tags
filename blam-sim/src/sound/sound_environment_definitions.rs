//! Ares `sound/sound_environment_definitions` and the listener's
//! environment: which background sound and which room (reverb) the
//! listener's location selects, per game (spec §8.1; acoustics.md;
//! native.md §3; reach-transition-gate.md; reach-cluster-defaults.md;
//! h2-rooms.md; h2-camera.md; environment-producers.md).
//!
//! The plan is read once per prepared scene from the level (cluster
//! palettes, background sound and sound environment palettes, acoustic
//! sectors and transitions); the host supplies the listener's BSP and
//! cluster each step ([`listener_cluster`] computes it from the level).
//!
//! **Palettes, per game** (definitions `*_mcc/scenario`,
//! `scenario_structure_bsp`):
//!
//! - Halo CE: each sbsp's own `background sound palette` and `sound
//!   environment palette`, selected by its clusters' `background sound` and
//!   `sound environment` (CE `0x4B4A30`: cluster +4 → BSP +508, cluster +6 →
//!   BSP +520). Each BSP's palettes are appended to the plan's lists.
//! - Halo 2: the scenario's `scenario cluster data` (the cluster data
//!   resource's `cluster data` where one loads) with the scenario's
//!   `background sound palette` and `sound environment palette` (h2-camera.md:
//!   the runtime cluster view comes from the scenario assignments; the loose
//!   sbsp's first background is NONE). A BSP with no element keeps its sbsp's
//!   stored selections and palettes, as for Halo CE.
//! - Halo 3 on: the `acoustics palette`; one index selects both the
//!   background (`ambience`) and the room (`reverb`), so the plan's
//!   [`EnvironmentPlan::backgrounds`] and [`EnvironmentPlan::environments`]
//!   are parallel. H3 MCC `0x1405088C0` reads 84-byte acoustics palette rows
//!   (background reference index +40, inside +56); ODST `0x1404B5200` 88-byte
//!   rows. The cluster labels are `ClusterPaletteTable`'s `Acoustics` slot
//!   (the scenario's cluster data by tool's build rule). Halo 3 and ODST's
//!   `OLD background sound palette` / `sound environment palette` are not
//!   read: the listener path reads the acoustics palette.
//! - Reach, Halo 4, H2AMP: as Halo 3, plus each binding's `default acoustic
//!   palette` substituted for a NONE cluster label (reach-cluster-defaults.md:
//!   `0x140128E00`), and the acoustic sectors and transitions.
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
//! Not modelled: Halo 4's sector `flags` and `occlusion value` (meaning
//! not read), and the cross-BSP seam neighbours of a group (Ares walks one
//! BSP's portals).

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{cross, dot, minus as sub};
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_fog_halo1::{fog_definition_read, halo1_tag_ref_field};
use crate::scenario::scenario::MergeLog;
use crate::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, Halo1FogPlane};
use crate::scenario::scenario_lights::{elements_of, has_flag};
use crate::scenario::scenario_resources::resource_references;
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::sound::sound_commands::{ListenerState, RoomParams};
use crate::sound::sound_media::wwise_short_id;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::{
    ClusterBounds, ClusterDataSource, ClusterPaletteKind, ClusterPaletteRow, ClusterPaletteTable, halo2_cluster_palettes_build, read_cluster_bounds, read_sbsp_palettes,
};
use crate::tag_files::BackendTags;

/// A background sound palette entry.
#[derive(Debug, Clone, PartialEq)]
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
    /// time in seconds, read here as its reciprocal too
    /// (`halo2_stored_seconds_as_speed`). 0: none stored (or a time near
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
    /// all eight tested rows; unflagged rows stay at their scales).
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
    /// ([`crate::sound::sound_world::SoundStep::weather`]; weather-writers.md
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
#[derive(Debug, Clone, PartialEq)]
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

    /// The room parameters of this block, as [`read_room`] converts a Halo
    /// CE tag (intensities through [`ce_fraction_to_db`], every value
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
#[derive(Debug, Clone, PartialEq)]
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
/// arc) or a neighbour's through a portal or a transition.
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
    /// neighbours with an equal label (`NONE` included); each member's
    /// portals in stored order are recorded once per group, internal ones
    /// included, pointing at the far side. Halo 3 pushes a neighbour already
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
        _ => (1.0 - distance / cutoff.max(0.001)).clamp(0.0, 1.0),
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
    /// The refreshed top and bottom planes: unit normal and offset (`n·p = d`).
    pub top: ([f32; 3], f32),
    pub bottom: ([f32; 3], f32),
}

impl SectorVolume {
    /// A sector with its planes refreshed as Reach `0x82F9CBB0` does
    /// (native.md §3 step 3): each stored plane's normal (world up when it
    /// reads zero, as an unprocessed loose tag can) anchored at the vertices'
    /// mean XY, the top at the highest vertex Z plus `height`, the bottom at
    /// the lowest vertex Z minus `sink`.
    pub fn new(points: Vec<[f32; 3]>, top_normal: [f32; 3], bottom_normal: [f32; 3], height: f32, sink: f32, palette: Option<u16>) -> SectorVolume {
        let unit = |n: [f32; 3]| {
            let length = dot(n, n).sqrt();
            if length > 1e-6 && length.is_finite() { [n[0] / length, n[1] / length, n[2] / length] } else { [0.0, 0.0, 1.0] }
        };
        let (top_n, bottom_n) = (unit(top_normal), unit(bottom_normal));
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
    /// propagation`'s `sound environment` as a room
    /// ([`EnvironmentPlan::propagation_entry`]), which an underwater
    /// listener hears ahead of the palette's (Ares `game_sound.cpp:4553`).
    /// `None` where the globals name none or another title.
    pub underwater: Option<EnvironmentEntry>,
    /// Halo 3 / ODST: per BSP, the palette its cluster labels index, as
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
    /// Read the level's environment.
    pub fn read(level: &Level, tags: &BackendTags) -> EnvironmentPlan {
        let game = level.scenario.game;
        let mut plan = EnvironmentPlan { game: Some(game), ..Default::default() };
        match game {
            GameId::HaloCe => {
                for b in &level.bsps {
                    read_sbsp_selections(level, tags, b, &mut plan);
                }
            }
            GameId::Halo2 => read_halo2(level, tags, &mut plan),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => read_acoustics(level, tags, &mut plan),
            other => plan.notes.push(format!("{other:?}: no environment reader; the listener stays dry")),
        }
        // Each room once per tag: the classic parameters, or (Halo 4, H2AMP)
        // the Wwise environment.
        let wwise = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
        let mut rooms: HashMap<String, (Option<RoomParams>, Option<WwiseAux>)> = HashMap::new();
        let mut specifics: HashMap<String, (Option<CeSoundEnvironment>, Option<FilterPair>)> = HashMap::new();
        for entry in &mut plan.environments {
            let Some(path) = entry.environment.clone() else { continue };
            let first = !rooms.contains_key(&path);
            let (room, aux) = rooms.entry(path.clone()).or_insert_with(|| (read_room(tags, &path), if wwise { read_aux(tags, &path) } else { None })).clone();
            if first && room.is_none() && aux.is_none() {
                let what = if wwise { "no Wwise environment name" } else { "no classic room parameters" };
                plan.notes.push(format!("sound_environment {path}: {what} read"));
            }
            let speed = entry.interpolation_speed;
            entry.room = room.map(|mut r| {
                r.transition_ms = transition_ms(speed);
                r
            });
            entry.aux = aux;
            let (ce, forced) = *specifics.entry(path.clone()).or_insert_with(|| read_environment_specifics(tags, &path, game));
            entry.ce = ce;
            entry.forced_lowpass = forced;
            if let Some(ce) = entry.ce {
                // The room the stepping starts from is the block's own.
                entry.room = Some(ce.room_params(&path, transition_ms(speed)));
            }
        }
        if game != GameId::HaloCe {
            read_acoustic_bsps(level, tags, &mut plan);
        }
        if game == GameId::HaloReach {
            plan.mix_filters = read_mix_filters(tags, &mut plan.notes);
        }
        plan
    }

    /// The underwater propagation's `sound environment` `path` as an entry:
    /// its classic room (a Halo CE block or a Reach forced low-pass where
    /// the tag has one), at [`UNDERWATER_REVERB_SPEED`], no cutoff. The room
    /// is `None` (and a note says so) when the tag gives no classic
    /// parameters.
    pub fn propagation_entry(tags: &BackendTags, path: &str, game: GameId, notes: &mut Vec<String>) -> EnvironmentEntry {
        let room = read_room(tags, path).map(|mut r| {
            r.transition_ms = transition_ms(UNDERWATER_REVERB_SPEED);
            r
        });
        if room.is_none() {
            notes.push(format!("sound_environment {path} (underwater propagation): no classic room parameters read"));
        }
        let (ce, forced_lowpass) = read_environment_specifics(tags, path, game);
        EnvironmentEntry {
            name: "underwater propagation".to_owned(),
            environment: Some(path.to_owned()),
            room,
            aux: None,
            cutoff_distance: 0.0,
            interpolation_speed: UNDERWATER_REVERB_SPEED,
            ce,
            forced_lowpass,
        }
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
        if !self.game.is_some_and(uses_acoustic_volumes) {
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
    /// quicksort, read line by line against [`qsort_4byte`]) with compare
    /// `0x450920` (`d[a] > d[b]`)\]: every entry of the BSP's palette,
    /// untouched ones at `FLT_MAX` (`0x7F7FFFFF`), through the game's
    /// unstable quicksort (`halo3_palette_order`); the titles with acoustic
    /// volumes never come here: their cluster fallback is
    /// [`Self::reach_cluster_state`], which sorts with the same quicksort;
    /// a plan with no title, palette index). A BSP without topology gives
    /// the listener's palette only.
    pub fn cluster_attributes(&self, bsp: u16, cluster: u16, position: [f32; 3], kind: AcousticKind, max: usize) -> Vec<SelectedPalette> {
        self.reached_palettes(bsp, cluster, position, kind).into_iter().take(max).map(|r| SelectedPalette { palette: r.palette, distance: r.distance, arc: r.arc }).collect()
    }

    /// [`Self::cluster_attributes`] uncut, each palette with the portal it
    /// was reached through (H2 `0x44CD70`'s out portal indices): a
    /// neighbour's, the portal of its distance; the listener's own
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
            _ => None,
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

/// Whether `game` selects by transition → sector → cluster.
fn uses_acoustic_volumes(game: GameId) -> bool {
    matches!(game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp)
}

/// A BSP or cluster index as the byte a stored location holds; 255 and
/// above cannot be told from NONE there.
fn byte_of(v: u16) -> Option<u8> {
    u8::try_from(v).ok().filter(|&b| b != 0xFF)
}

/// The active BSP and cluster holding `position`: a resolved lookup, so no
/// cluster means outside every active BSP.
pub fn listener_cluster(level: &Level, position: [f32; 3]) -> ListenerCluster {
    ListenerCluster { bsp_cluster: crate::structures::structures::cluster_at(level, position).map(|c| (u16::from(c.bsp), c.cluster)), resolved: true }
}

/// Read a `sound_environment` tag's reverb parameters.
///
/// The I3DL2 fields are read by name at the root (Halo CE through ODST, and
/// Reach's legacy layout) or under `reverb settings` (Reach). Halo 2 on
/// store the intensities in dB (`room intensity:dB`); Halo CE stores `room
/// intensity`, `room intensity hf`, `reflections intensity` and `reverb
/// intensity` as `real_fraction`s, which its EAX path turns into the
/// millibel parameter `trunc(12000·f − 10000)` (acoustic-dsp.md §3: CE
/// `0x773C90` → `0x772750`, all 27 local reverb intensities matched), so
/// `f` is `(12000·f − 10000)/100` dB, linear in `f` (0.5 → −40 dB, 1 →
/// +20 dB before the clamps). The delays, decay, ratio, diffusion, density
/// and HF reference are plain reals in every title. A missing
/// field takes Ares' `default_sound_environment`, and every value is clamped
/// as Ares `fix_sound_environment` (`sound_environment_definitions.cpp`,
/// `0x1803889B0`) clamps it. `None` when the tag does not read or holds no
/// `room intensity` (Halo 4 and H2AMP's Wwise layout names a Wwise
/// environment instead). `transition_ms` is the two-second default; the
/// plan sets each entry's from its palette row.
pub fn read_room(tags: &BackendTags, path: &str) -> Option<RoomParams> {
    let path = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("sound_environment") => stem,
        _ => path,
    };
    let tag = tags.read_tag("sound_environment", path).ok()?;
    let root = tag.root();
    let s = if reverb_value(&root, "room intensity").is_some() { root } else { root.field("reverb settings")?.as_struct()? };
    room_from(&s, path)
}

/// A reverb field's value and whether it is stored linear (a
/// `real_fraction`). Matched by its clean name without the range in
/// parentheses (`decay time (.1 to 20)` is `decay time`); `custom` fields of
/// the same name (Reach) are passed over.
fn reverb_value(s: &TagStruct<'_>, name: &str) -> Option<(f32, bool)> {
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
/// `trunc(12000·f − 10000)` (see [`read_room`]).
fn ce_fraction_to_db(fraction: f32) -> f32 {
    if fraction.is_finite() { (12000.0 * fraction - 10000.0).trunc() / 100.0 } else { -100.0 }
}

/// A Halo 4 / H2AMP `sound_environment`'s Wwise environment: `reverb
/// settings`' `Environment name` (its FNV-1 short id is the aux bus) and the
/// two wet levels. `None` without a name (the legacy layout, an empty
/// name).
pub fn read_aux(tags: &BackendTags, path: &str) -> Option<WwiseAux> {
    let path = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("sound_environment") => stem,
        _ => path,
    };
    let tag = tags.read_tag("sound_environment", path).ok()?;
    let root = tag.root();
    let s = root.field("reverb settings")?.as_struct()?;
    aux_from(&s)
}

fn aux_from(s: &TagStruct<'_>) -> Option<WwiseAux> {
    let name = s.fields().find_map(|f| {
        if !f.clean_name().trim().eq_ignore_ascii_case("environment name") {
            return None;
        }
        match f.value()? {
            TagFieldData::StringId(sid) | TagFieldData::OldStringId(sid) => Some(sid.string).filter(|n| !n.is_empty()),
            _ => None,
        }
    })?;
    let level = |field: &str| reverb_value(s, field).map(|(v, _)| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 });
    Some(WwiseAux { bus: wwise_short_id(&name), name, wet: level("wet mix value").unwrap_or(1.0), player_wet: level("player wet mix value").unwrap_or(0.0) })
}

fn room_from(s: &TagStruct<'_>, path: &str) -> Option<RoomParams> {
    reverb_value(s, "room intensity")?;
    let db = |name: &str, default: f32| reverb_value(s, name).map_or(default, |(v, linear)| if linear { ce_fraction_to_db(v) } else { v });
    let plain = |name: &str, default: f32| reverb_value(s, name).map_or(default, |(v, _)| v);
    let clamp = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { lo };
    Some(RoomParams {
        environment: path.to_owned(),
        room_db: clamp(db("room intensity", -100.0), -100.0, 0.0),
        room_hf_db: clamp(db("room intensity hf", -100.0), -100.0, 0.0),
        decay_time_s: clamp(plain("decay time", 1.0), 0.1, 20.0),
        decay_hf_ratio: clamp(plain("decay hf ratio", 1.0), 0.1, 2.0),
        reflections_db: clamp(db("reflections intensity", -100.0), -100.0, 10.0),
        reflections_delay_s: clamp(plain("reflections delay", 0.0), 0.0, 0.3),
        reverb_db: clamp(db("reverb intensity", -100.0), -100.0, 20.0),
        reverb_delay_s: clamp(plain("reverb delay", 0.0), 0.0, 0.1),
        diffusion: clamp(plain("diffusion", 1.0), 0.0, 1.0),
        density: clamp(plain("density", 1.0), 0.0, 1.0),
        hf_reference_hz: clamp(plain("hf reference", 5000.0), 20.0, 20000.0),
        transition_ms: DEFAULT_TRANSITION_MS,
    })
}

/// The room crossfade for an interpolation speed in 1/s.
fn transition_ms(speed: f32) -> f32 {
    if speed > 1e-4 && speed.is_finite() { 1000.0 / speed } else { DEFAULT_TRANSITION_MS }
}

/// An interpolation time in seconds as a speed in 1/s (0: none stored).
fn speed_of_time(seconds: f32) -> f32 {
    if seconds > 1e-4 && seconds.is_finite() { 1.0 / seconds } else { 0.0 }
}

/// Halo 2's palette `interpolation speed` (labelled `1/sec`) as the speed
/// in 1/s the game moves at. **[traced: the game uses the stored value as
/// a time in seconds.]**
/// - Sound environments: `halo2_tag_test` `0x4537A0` copies palette `+52`
///   into the record's `+0`, 2.0 when `|v| < 1e-4`. `0x430E40` steps a
///   slot by `dt / max(+0, 0.001)`, with `dt` the sound manager's `+512`,
///   the frame's milliseconds / 1000 (`0x433160`).
/// - Background sounds: `0x44F4A0` gives `dt / +104`, or `dt / 2.0` when
///   `|v| < 1e-4`. A negative stored time is **not modelled** there (the
///   game divides by it and the slew inverts); it is read as instant, as
///   the environment path's `max(v, 0.001)` makes it.
///
/// 0 when none is stored (the consumer's two-second default), else
/// `1 / max(v, 0.001)`.
pub(crate) fn halo2_stored_seconds_as_speed(stored: Option<f32>) -> f32 {
    match stored {
        Some(v) if v.is_finite() && v.abs() >= 1e-4 => 1.0 / v.max(0.001),
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// Reading

/// A block index as read: negative (and the unsigned NONE) is NONE.
fn index_of(v: Option<i128>) -> Option<u32> {
    v.and_then(|v| u32::try_from(v).ok()).filter(|&v| v != u32::from(u16::MAX) && v != u32::MAX)
}

/// Palette index `i` of a list of `count` entries appended at `base`.
fn rebase(i: Option<u32>, base: usize, count: usize) -> Option<u16> {
    let i = usize::try_from(i?).ok().filter(|&i| i < count)?;
    u16::try_from(base.checked_add(i)?).ok()
}

/// The identity map of `count` palette rows appended at `base`.
fn identity(base: usize, count: usize) -> Vec<Option<u16>> {
    (0..count).map(|i| u16::try_from(base + i).ok()).collect()
}

fn entry_name(e: &TagStruct<'_>) -> String {
    e.read_string("name").or_else(|| e.read_string_id("name")).unwrap_or_default()
}

fn reference(e: &TagStruct<'_>, name: &str) -> Option<String> {
    e.read_tag_ref_with_group(name).map(|(_, path)| path).filter(|p| !p.is_empty())
}

/// A palette row's `entry sound` / `exit sound` as the cue plays it: a
/// `sound` path, or `None` for an empty reference and for a
/// `sound_combiner` (Halo 4 / H2AMP layouts allow `scmb` there). Halo 4
/// (traced): the palette cue (`0x14020BA30` → `0x140205870` →
/// `0x1400D0EC0`) reads the reference with `tag_get('snd!')` and posts it
/// through `0x140204DF0`, which does not resolve a combiner (it reads the
/// combiner's 12-byte root as a sound definition: no rule to play); H2AMP
/// the same (traced 2026-12-18: `0x1402076C0` reads palette `+44` / `+60`
/// into `0x1402014B0` → `0x1400CDB50` → `0x1400CDBD0`, `tag_get('snd!')`,
/// posted through `0x140200A30`, `game_sound.cpp:1389`, H4's `:1388`). The
/// listener history still
/// advances on such a row, as on any miss ([`combiner_cue_notes`] says so
/// in the plan's notes).
fn cue_sound_reference(e: &TagStruct<'_>, name: &str) -> Option<String> {
    e.read_tag_ref_with_group(name).filter(|(group, path)| !path.is_empty() && &group.to_be_bytes() != b"scmb").map(|(_, path)| path)
}

/// The notes for a palette row (`row`, the scenario's or a resource's
/// `acoustics palette` element) whose `entry sound` / `exit sound` names a
/// `sound_combiner` ([`cue_sound_reference`]).
fn combiner_cue_notes(row: &TagStruct<'_>, index: usize) -> Vec<String> {
    let Some(ambience) = row.field("ambience").and_then(|f| f.as_struct()) else { return Vec::new() };
    ["entry sound", "exit sound"]
        .into_iter()
        .filter_map(|name| {
            let (group, path) = ambience.read_tag_ref_with_group(name)?;
            (&group.to_be_bytes() == b"scmb" && !path.is_empty()).then(|| {
                format!(
                    "acoustics palette row {index} `{name}` is sound_combiner `{path}`: the palette cue (0x14020BA30 → 0x1400D0EC0) posts it with tag_get('snd!') through 0x140204DF0, which does not resolve a combiner; not played (the listener history still advances)"
                )
            })
        })
        .collect()
}

fn positive_real(e: &TagStruct<'_>, name: &str) -> f32 {
    e.read_real(name).filter(|v| v.is_finite()).unwrap_or(0.0).max(0.0)
}

/// A Halo CE / Halo 2 `background sound palette` row (flat; Halo CE has no
/// inside sound, cutoff or speed).
fn classic_background(e: &TagStruct<'_>) -> BackgroundSound {
    let cutoff = positive_real(e, "cutoff distance");
    let scale = |name: &str| e.read_real(name).filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0);
    BackgroundSound {
        name: entry_name(e),
        looping: reference(e, "background sound"),
        inside: reference(e, "inside cluster sound"),
        cutoff_distance: cutoff,
        // Halo 2 only: Halo CE's row has no such field.
        interpolation_speed: halo2_stored_seconds_as_speed(e.read_real("interpolation speed")),
        scale_with_distance: cutoff > 0.0,
        scales: has_flag(e, "scale flags", "override default scale").then(|| [scale("interior scale"), scale("portal scale"), scale("exterior scale")]),
        scale_with_weather: has_flag(e, "scale flags", "scale with weather intensity"),
        adjacent_scales: [has_flag(e, "scale flags", "use adjacent cluster as portal scale"), has_flag(e, "scale flags", "use adjacent cluster as exterior scale")],
        weather_sound: None,
        entry: None,
        exit: None,
    }
}

/// A Halo CE / Halo 2 `sound environment palette` row.
fn classic_environment(e: &TagStruct<'_>) -> EnvironmentEntry {
    EnvironmentEntry {
        name: entry_name(e),
        environment: reference(e, "sound environment"),
        room: None,
        aux: None,
        cutoff_distance: positive_real(e, "cutoff distance"),
        // Halo 2 only: Halo CE's row has no such field.
        interpolation_speed: halo2_stored_seconds_as_speed(e.read_real("interpolation speed")),
        ce: None,
        forced_lowpass: None,
    }
}

/// A Halo 3-on ambience's override scales, under either layout name
/// (`scale flags` / `scale flags DEPRICATED!`, and likewise the three
/// scales); `None` without `override default scale`.
fn acoustics_scales(a: &TagStruct<'_>) -> Option<[f32; 3]> {
    let flagged = has_flag(a, "scale flags", "override default scale") || has_flag(a, "scale flags DEPRICATED", "override default scale");
    let scale = |name: &str| {
        a.read_real(name)
            .or_else(|| a.read_real(&format!("{name} DEPRICATED")))
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
    };
    flagged.then(|| [scale("interior scale"), scale("portal scale"), scale("exterior scale")])
}

/// A Halo 3-on `acoustics palette` row: `ambience` is the background,
/// `reverb` the room; each stores an `interpolation time` in seconds.
fn acoustics_entry(e: &TagStruct<'_>) -> (BackgroundSound, EnvironmentEntry) {
    let name = entry_name(e);
    let speed = |s: &TagStruct<'_>| speed_of_time(s.read_real("interpolation time").or_else(|| s.read_real("interpolation speed")).unwrap_or(0.0));
    let background = match e.field("ambience").and_then(|f| f.as_struct()) {
        Some(a) => {
            let cutoff = positive_real(&a, "cutoff distance");
            BackgroundSound {
                name: name.clone(),
                looping: reference(&a, "background sound"),
                inside: reference(&a, "inside cluster sound"),
                cutoff_distance: cutoff,
                interpolation_speed: speed(&a),
                scale_with_distance: cutoff > 0.0,
                // Reach's `scale flags` / `interior`, `portal`, `exterior
                // scale` (named `… DEPRICATED!` in the Reach and Halo 4
                // layouts, still read by `0x1401EEA30`: flag bit 0
                // `override default scale`, +72..+84; research_w9 g0:71).
                scales: acoustics_scales(&a),
                scale_with_weather: false,
                adjacent_scales: [false; 2],
                weather_sound: reference(&a, "weather sound"),
                entry: cue_sound_reference(&a, "entry sound"),
                exit: cue_sound_reference(&a, "exit sound"),
            }
        }
        None => BackgroundSound { name: name.clone(), looping: None, inside: None, cutoff_distance: 0.0, interpolation_speed: 0.0, scale_with_distance: false, scales: None, scale_with_weather: false, adjacent_scales: [false; 2], weather_sound: None, entry: None, exit: None },
    };
    let environment = match e.field("reverb").and_then(|f| f.as_struct()) {
        Some(r) => EnvironmentEntry {
            name,
            environment: reference(&r, "sound environment"),
            room: None,
            aux: None,
            cutoff_distance: positive_real(&r, "cutoff distance"),
            interpolation_speed: speed(&r),
            ce: None,
            forced_lowpass: None,
        },
        None => EnvironmentEntry { name, environment: None, room: None, aux: None, cutoff_distance: 0.0, interpolation_speed: 0.0, ce: None, forced_lowpass: None },
    };
    (background, environment)
}

/// Append `root`'s `acoustics palette`; its base and count.
fn append_acoustics_palette(root: &TagStruct<'_>, plan: &mut EnvironmentPlan) -> (usize, usize) {
    let base = plan.backgrounds.len();
    let rows = elements_of(root, "acoustics palette");
    plan.acoustics_types.resize(base, None);
    for (index, e) in rows.iter().enumerate() {
        plan.notes.extend(combiner_cue_notes(e, index));
        let kind = e.field("reverb").and_then(|f| f.as_struct()).and_then(|r| crate::sound::sound_definitions::enum_name(&r, "type"));
        plan.acoustics_types.push(match kind.as_deref().map(blam_tags::option_display_name).as_deref() {
            Some("outside") => Some(0),
            Some("inside") => Some(1),
            _ => None,
        });
        let (b, env) = acoustics_entry(e);
        plan.backgrounds.push(b);
        plan.environments.push(env);
    }
    (base, rows.len())
}

/// The scenario resource of group `group` (a primary, not a per-BSP layer),
/// read; `None` when the scenario names none or it does not read (its
/// inline blocks are then kept, as the merge keeps them).
fn read_resource(tags: &BackendTags, root: TagStruct<'_>, group: &str, notes: &mut Vec<String>) -> Option<blam_tags::TagFile> {
    let (r, _) = resource_references(root, tags.game()).into_iter().find(|(r, per_bsp)| !per_bsp && crate::tag_files::reference_group_name(r) == group)?;
    match tags.read_reference(&r) {
        Ok(tag) => Some(tag),
        Err(error) => {
            notes.push(format!("{group} {}: {error}; the scenario's inline blocks are used", r.path));
            None
        }
    }
}

/// The BSP's structure reference.
fn structure_of<'a>(level: &'a Level, b: &LoadedBsp) -> Option<&'a TagReference> {
    level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref())
}

/// Halo CE, and a Halo 2 BSP without scenario cluster data: the sbsp's own
/// palettes (appended) and its clusters' stored `background sound` and
/// `sound environment`.
fn read_sbsp_selections(level: &Level, tags: &BackendTags, b: &LoadedBsp, plan: &mut EnvironmentPlan) {
    let game = level.scenario.game;
    let empty = || (u16::from(b.index), vec![(None, None); b.structure.clusters.len()]);
    let Some(r) = structure_of(level, b) else {
        plan.notes.push(format!("BSP {}: no structure reference", b.index));
        plan.clusters.push(empty());
        return;
    };
    let tag = match tags.read_reference(r) {
        Ok(tag) => tag,
        Err(error) => {
            plan.notes.push(format!("BSP {}: {} would not read: {error}", b.index, r.path));
            plan.clusters.push(empty());
            return;
        }
    };
    let root = tag.root();
    let backgrounds = elements_of(&root, "background sound palette");
    let environments = elements_of(&root, "sound environment palette");
    let (bg_base, env_base) = (plan.backgrounds.len(), plan.environments.len());
    plan.backgrounds.extend(backgrounds.iter().map(classic_background));
    plan.environments.extend(environments.iter().map(classic_environment));
    if game == GameId::HaloCe {
        let fog = read_ce_fog(tags, &root, u16::from(b.index), plan);
        plan.ce_fog.push(fog);
    }
    let (rows, _) = read_sbsp_palettes(game, root);
    let rows = rows
        .iter()
        .map(|row| {
            (
                rebase(row[ClusterPaletteKind::BackgroundSound.slot()], bg_base, backgrounds.len()),
                rebase(row[ClusterPaletteKind::SoundEnvironment.slot()], env_base, environments.len()),
            )
        })
        .collect();
    plan.clusters.push((u16::from(b.index), rows));
}

/// A Halo CE BSP's fog tables (`clusters[].fog`, `fog planes`, `fog
/// regions` → `fog palette` → `fog`; 1-ce §5.2), each fog read once into
/// [`EnvironmentPlan::ce_fogs`] with its `background sound` and `sound
/// environment` appended to the plan's palettes as rows named `fog <path>`.
fn read_ce_fog(tags: &BackendTags, root: &TagStruct<'_>, bsp: u16, plan: &mut EnvironmentPlan) -> CeBspFog {
    let index16 = |v: Option<i128>| v.and_then(|v| u16::try_from(v).ok()).filter(|&v| v != u16::MAX);
    let clusters = elements_of(root, "clusters").iter().map(|c| Halo1ClusterFog::from_stored(c.read_int_any("fog").and_then(|v| i16::try_from(v).ok()).unwrap_or(-1))).collect();
    let planes = elements_of(root, "fog planes")
        .iter()
        .map(|e| {
            let p = e.read_plane3d("plane");
            Halo1FogPlane { front_region: index16(e.read_int_any("front region")), plane: [p.i, p.j, p.k, p.d] }
        })
        .collect();
    let palette: Vec<Option<usize>> = elements_of(root, "fog palette").iter().map(|e| halo1_tag_ref_field(e, "fog").and_then(|r| ce_fog_index(tags, &r, plan))).collect();
    let regions = elements_of(root, "fog regions").iter().map(|e| index16(e.read_int_any("fog palette")).and_then(|p| palette.get(usize::from(p)).copied().flatten())).collect();
    CeBspFog { bsp, clusters, planes, regions }
}

/// The [`EnvironmentPlan::ce_fogs`] index of fog `r`, read on first use.
fn ce_fog_index(tags: &BackendTags, r: &TagReference, plan: &mut EnvironmentPlan) -> Option<usize> {
    if r.path.is_empty() {
        return None;
    }
    if let Some(i) = plan.ce_fogs.iter().position(|f| f.path.eq_ignore_ascii_case(&r.path)) {
        return Some(i);
    }
    let tag = match tags.read_reference(r) {
        Ok(tag) => tag,
        Err(error) => {
            plan.notes.push(format!("fog {}: {error}; its sound environment is not considered", r.path));
            return None;
        }
    };
    let root = tag.root();
    let definition = fog_definition_read(r.clone(), &root);
    let name = format!("fog {}", r.path);
    let background = reference(&root, "background sound").and_then(|looping| {
        plan.backgrounds.push(BackgroundSound {
            name: name.clone(),
            looping: Some(looping),
            inside: None,
            cutoff_distance: 0.0,
            interpolation_speed: 0.0,
            scale_with_distance: false,
            scales: None,
            scale_with_weather: false,
            adjacent_scales: [false; 2],
            weather_sound: None,
            entry: None,
            exit: None,
        });
        u16::try_from(plan.backgrounds.len() - 1).ok()
    });
    let environment = reference(&root, "sound environment").and_then(|environment| {
        plan.environments.push(EnvironmentEntry { name, environment: Some(environment), room: None, aux: None, cutoff_distance: 0.0, interpolation_speed: 0.0, ce: None, forced_lowpass: None });
        u16::try_from(plan.environments.len() - 1).ok()
    });
    plan.ce_fogs.push(CeFog { path: r.path.clone(), is_water: definition.is_water, distance_to_water_plane: definition.distance_to_water_plane, background, environment });
    Some(plan.ce_fogs.len() - 1)
}

/// A `sound_environment`'s Halo CE block ([`CeSoundEnvironment::read`],
/// Halo CE only) and its forced low-pass (`lowpass settings`: `cutoff
/// frequency`, `output gain`; read by name, so a legacy layout without the
/// struct gives `None`).
fn read_environment_specifics(tags: &BackendTags, path: &str, game: GameId) -> (Option<CeSoundEnvironment>, Option<FilterPair>) {
    let stem = match path.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("sound_environment") => stem,
        _ => path,
    };
    let Ok(tag) = tags.read_tag("sound_environment", stem) else { return (None, None) };
    let root = tag.root();
    let ce = if game == GameId::HaloCe { CeSoundEnvironment::read(&root) } else { None };
    let forced = root.field("lowpass settings").and_then(|f| f.as_struct()).and_then(|s| filter_pair(&s));
    (ce, forced)
}

/// A `cutoff frequency` / `output gain` struct (the `custom` fields of the
/// same names are passed over).
fn filter_pair(s: &TagStruct<'_>) -> Option<FilterPair> {
    let (cutoff_hz, _) = reverb_value(s, "cutoff frequency")?;
    let (gain_db, _) = reverb_value(s, "output gain")?;
    Some(FilterPair { cutoff_hz, gain_db })
}

/// Reach: the globals' `sound globals[0].sound mix`'s `default transmission
/// settings` (obstruction, occlusion), which `0x1401F49C0` reads at globals
/// +980 → +60; `None` when there is no `sound_mix` (the executable then
/// uses [`FilterPairs::FALLBACK`]).
fn read_mix_filters(tags: &BackendTags, notes: &mut Vec<String>) -> Option<FilterPairs> {
    let globals = tags.read_tag_shared("globals", "globals\\globals").ok()?;
    let root = globals.root();
    let path = elements_of(&root, "sound globals").first()?.read_tag_ref_path("sound mix").filter(|p| !p.is_empty())?;
    let mix = match tags.read_tag("sound_mix", &path) {
        Ok(tag) => tag,
        Err(error) => {
            notes.push(format!("sound_mix {path}: {error}; the fallback filters apply"));
            return None;
        }
    };
    let mix_root = mix.root();
    let transmission = mix_root.field("default transmission settings")?.as_struct()?;
    let pair = |name: &str| transmission.field(name).and_then(|f| f.as_struct()).and_then(|s| filter_pair(&s));
    Some(FilterPairs { obstruction: pair("obstruction settings")?, occlusion: pair("occlusion settings")? })
}

/// Halo 2: the scenario's (or its cluster data resource's) palettes and
/// cluster data, built per BSP as the game's `structure_bsp_postprocess`
/// builds them at load **[traced: `halo2_tag_test` `0x4C0210` (tool
/// `0x6ACF30`, the same code), `0x4BC710`]**: the element whose `bsp`
/// names the BSP ([`halo2_cluster_data_for`]); its selections direct when
/// current, by nearest centroid when stale ([`halo2_cluster_data_stale`],
/// [`halo2_cluster_palettes_build`]). A BSP no element names keeps its own
/// palettes and selections.
fn read_halo2(level: &Level, tags: &BackendTags, plan: &mut EnvironmentPlan) {
    match tags.read_tag_shared("scenario", &level.scenario.path) {
        Ok(scenario) => {
            let resource = read_resource(tags, scenario.root(), "scenario_cluster_data_resource", &mut plan.notes);
            let layer = match &resource {
                Some(t) => t.root(),
                None => scenario.root(),
            };
            // Appended first, at base 0: the model's cluster indices are
            // rebased against the merged palettes from 0.
            plan.backgrounds.extend(elements_of(&layer, "background sound palette").iter().map(classic_background));
            plan.environments.extend(elements_of(&layer, "sound environment palette").iter().map(classic_environment));
        }
        Err(error) => plan.notes.push(format!("scenario {}: {error}", level.scenario.path)),
    }
    let (bg_count, env_count) = (plan.backgrounds.len(), plan.environments.len());
    for b in &level.bsps {
        let Some((element, d)) = structure_of(level, b).and_then(|r| halo2_cluster_data_for(&level.scenario.cluster_data, r)) else {
            // The sbsp's own palettes, appended: its labels index them.
            let (bg_base, env_base) = (plan.backgrounds.len(), plan.environments.len());
            read_sbsp_selections(level, tags, b, plan);
            let palettes = [(bg_base, plan.backgrounds.len() - bg_base), (env_base, plan.environments.len() - env_base)];
            plan.halo2_label_palettes.push((u16::from(b.index), palettes));
            continue;
        };
        let widen = |v: &[Option<u16>]| v.iter().map(|i| i.map(u32::from)).collect::<Vec<_>>();
        // Halo 2's `background sounds` is the model's `acoustics` (the
        // lineage the later `acoustics{background sounds}` continues).
        let backgrounds = if d.acoustics.is_empty() { d.background_sounds.as_slice() } else { d.acoustics.as_slice() };
        let n = d.centroids.len();
        let source = ClusterDataSource {
            bsp_checksum: d.bsp_checksum,
            centroids: d.centroids.clone(),
            acoustics: vec![None; n],
            background_sounds: widen(backgrounds),
            sound_environments: widen(d.sound_environments.as_slice()),
            weather: vec![None; n],
            atmospheric: vec![None; n],
            camera_fx: vec![None; n],
        };
        let bounds: Vec<ClusterBounds> = b
            .structure
            .clusters
            .iter()
            .map(|c| ClusterBounds { x: (c.bounds[0].lower, c.bounds[0].upper), y: (c.bounds[1].lower, c.bounds[1].upper), z: (c.bounds[2].lower, c.bounds[2].upper) })
            .collect();
        let stale = halo2_cluster_data_stale(level, tags, element, d, b, &mut plan.notes);
        let built = halo2_cluster_palettes_build(&source, stale, &bounds);
        let rows: Vec<(Option<u16>, Option<u16>)> = built.clusters.iter().map(|e| (rebase(e.background_sound, 0, bg_count), rebase(e.sound_environment, 0, env_count))).collect();
        plan.clusters.push((u16::from(b.index), rows));
        // The scenario's palettes replaced the sbsp's: its labels index them.
        plan.halo2_label_palettes.push((u16::from(b.index), [(0, bg_count), (0, env_count)]));
    }
}

/// Halo 2: the `scenario cluster data` element `structure_bsp_postprocess`
/// takes for the BSP `bsp`, with its index: the first whose `bsp` names
/// it (`halo2_tag_test` `0x4C0210` compares the element's reference's tag
/// with the sbsp's), with or without centroids.
fn halo2_cluster_data_for<'a>(cluster_data: &'a [crate::scenario::scenario::ScenarioClusterData], bsp: &TagReference) -> Option<(usize, &'a crate::scenario::scenario::ScenarioClusterData)> {
    cluster_data.iter().enumerate().find(|(_, d)| d.bsp.as_ref().is_some_and(|r| !r.path.is_empty() && r.path.eq_ignore_ascii_case(&bsp.path)))
}

/// Halo 2's staleness of cluster data element `element` (`halo2_tag_test`
/// `0x4BC710`): measured against the scenario BSP at the element's own
/// index, not the BSP that matched it: stale when the element's `bsp
/// checksum` differs from that BSP's import checksum or its centroid count
/// from that BSP's cluster count; not stale when that BSP's reference
/// names no tag.
fn halo2_cluster_data_stale(level: &Level, tags: &BackendTags, element: usize, d: &crate::scenario::scenario::ScenarioClusterData, b: &LoadedBsp, notes: &mut Vec<String>) -> bool {
    let Some(r) = level.scenario.bsps.get(element).and_then(|s| s.structure.as_ref()).filter(|r| !r.path.is_empty()) else { return false };
    let (checksum, clusters) = match structure_of(level, b) {
        Some(own) if own.path.eq_ignore_ascii_case(&r.path) => (b.structure.import_checksum as i32, b.structure.clusters.len()),
        _ => match tags.read_reference(r) {
            Ok(tag) => {
                let (checksum, bounds, _) = read_cluster_bounds(tag.root(), level.scenario.game);
                (checksum, bounds.len())
            }
            Err(error) => {
                notes.push(format!("BSP {}: cluster data element {element} is measured against {}, which would not read: {error}", b.index, r.path));
                return false;
            }
        },
    };
    d.bsp_checksum != checksum || d.centroids.len() != clusters
}

/// Read one sector, its palette index mapped through `palette`.
fn read_sector(e: &TagStruct<'_>, palette: &[Option<u16>]) -> SectorVolume {
    let points = elements_of(e, "points").iter().map(|p| p.read_point3d("position").to_array()).collect();
    let top = e.read_plane3d("top plane");
    let bottom = e.read_plane3d("bottom plane");
    let index = index_of(e.read_int_any("acoustics")).and_then(|i| palette.get(usize::try_from(i).ok()?).copied().flatten());
    SectorVolume::new(points, [top.i, top.j, top.k], [bottom.i, bottom.j, bottom.k], e.read_real("height").unwrap_or(0.0), e.read_real("sink").unwrap_or(0.0), index)
}

/// Read one transition, its palette and sector indices mapped.
fn read_transition(e: &TagStruct<'_>, palette: &[Option<u16>], sector_base: usize, sector_count: usize) -> TransitionGate {
    let map = |i: Option<u32>| i.and_then(|i| palette.get(usize::try_from(i).ok()?).copied().flatten());
    // `bsp index` / `cluster index` are chars: the unsigned byte, 0xFF NONE.
    let byte = |v: Option<i128>| v.map(|v| (v & 0xFF) as u8).filter(|&b| b != 0xFF);
    let location = |name: &str| {
        let Some(l) = e.field(name).and_then(|f| f.as_struct()) else { return AcousticLocation::default() };
        let cluster = l.field("cluster reference").and_then(|f| f.as_struct());
        AcousticLocation {
            sector: rebase(index_of(l.read_int_any("sector index")), sector_base, sector_count),
            bsp: cluster.as_ref().and_then(|c| byte(c.read_int_any("bsp index"))),
            cluster: cluster.as_ref().and_then(|c| byte(c.read_int_any("cluster index"))),
        }
    };
    let samples = [map(index_of(e.read_int_any("sample 0"))), map(index_of(e.read_int_any("sample 1")))];
    let locations = [location("location 0"), location("location 1")];
    TransitionGate {
        center: e.read_point3d("center").to_array(),
        forward: e.read_point3d("forward").to_array(),
        up: e.read_point3d("up").to_array(),
        width: e.read_real("half width").unwrap_or(0.0),
        height: e.read_real("half height").unwrap_or(0.0),
        samples,
        locations,
        offsets: [e.read_real("sample point offset 0").unwrap_or(0.0), e.read_real("sample point offset 1").unwrap_or(0.0)],
        authored: (samples, locations),
    }
}

/// `source`'s sectors and transitions, their palette indices through
/// `palette`, appended.
fn append_volumes(source: &TagStruct<'_>, palette: &[Option<u16>], plan: &mut EnvironmentPlan) {
    let sector_base = plan.sectors.len();
    let sectors = elements_of(source, "acoustic sectors");
    plan.sectors.extend(sectors.iter().map(|e| read_sector(e, palette)));
    let transitions = elements_of(source, "acoustic transitions");
    plan.transitions.extend(transitions.iter().map(|e| read_transition(e, palette, sector_base, sectors.len())));
}

/// Halo 3 on: the acoustics palette, per-BSP defaults, cluster labels and
/// (Reach on) the sectors and transitions.
fn read_acoustics(level: &Level, tags: &BackendTags, plan: &mut EnvironmentPlan) {
    let game = level.scenario.game;
    let mut scenario_palette: Option<(usize, usize)> = None;
    match tags.read_tag_shared("scenario", &level.scenario.path) {
        Ok(scenario) if matches!(game, GameId::Halo4 | GameId::Halo2Amp) => {
            // The root, then each child in pre-order, every block appended and
            // its indices rebased (`ScenarioTagMerger::Merge`, see
            // `scenario_children_halo4`), as `scenario.rs` rebases the
            // cluster labels. A transition's BSP index stays in the root's
            // space (the child has no BSP block to map it through).
            let children = crate::scenario::scenario_children_halo4::load_children(tags, scenario.root(), &mut MergeLog::default());
            let mut roots = vec![scenario.root()];
            roots.extend(children.iter().map(|(child, _)| child.root()));
            for root in &roots {
                let (base, count) = append_acoustics_palette(root, plan);
                append_volumes(root, &identity(base, count), plan);
            }
        }
        Ok(scenario) => {
            // The cluster data resource replaces the inline cluster data and
            // its palettes (`scenario.rs` reads the layer owning cluster data).
            let resource = read_resource(tags, scenario.root(), "scenario_cluster_data_resource", &mut plan.notes);
            let layer = resource.as_ref().map_or_else(|| scenario.root(), |t| t.root());
            let (base, count) = append_acoustics_palette(&layer, plan);
            scenario_palette = Some((base, count));
            if game == GameId::HaloReach {
                // Sectors and transitions: the sound scenery resource's when it
                // has the blocks, else the inline ones (as
                // `sound_acoustics_definitions::acoustic_transitions`). Their
                // indices name that tag's own palette.
                let sound = read_resource(tags, scenario.root(), "scenario_sound_scenery_resource", &mut plan.notes)
                    .filter(|t| t.root().field("acoustic transitions").and_then(|f| f.as_block()).is_some());
                // Without a sound scenery resource the scenario's own volumes
                // stand: the cluster data resource replaces the palette
                // (resource field type 1) and remaps nothing.
                match &sound {
                    Some(t) => {
                        let map = map_palette(&t.root(), &layer, base, count);
                        append_volumes(&t.root(), &map, plan);
                    }
                    None => append_volumes(&scenario.root(), &identity(base, count), plan),
                }
            }
        }
        Err(error) => plan.notes.push(format!("scenario {}: {error}", level.scenario.path)),
    }

    let table = ClusterPaletteTable::read(level, Some(tags));
    plan.notes.extend(table.notes.iter().cloned());
    let palette_count = plan.backgrounds.len();
    let acoustics = |row: &ClusterPaletteRow| row[ClusterPaletteKind::Acoustics.slot()];
    for b in &level.bsps {
        let rows: &[ClusterPaletteRow] = table.bsps.iter().find(|r| r.bsp == b.index).map(|r| r.clusters.as_slice()).unwrap_or_default();
        let labels: Vec<Option<u16>> = if level.scenario.cluster_data.get(usize::from(b.index)).is_some() {
            // The default belongs to the postprocessed row, including on
            // reassignment. ClusterPaletteTable has already applied it.
            if let Some((base, count)) = scenario_palette {
                plan.label_palettes.push((u16::from(b.index), base, count));
            }
            rows.iter().map(|row| rebase(acoustics(row), 0, palette_count)).collect()
        } else {
            // No scenario element: the sbsp's stored labels index its own
            // acoustics palette (`ClusterPaletteTable`'s stored sound slots).
            let appended = match structure_of(level, b).map(|r| tags.read_reference(r)) {
                Some(Ok(tag)) => Some(append_acoustics_palette(&tag.root(), plan)),
                Some(Err(error)) => {
                    plan.notes.push(format!("BSP {}: its sbsp would not read for its acoustics palette: {error}", b.index));
                    None
                }
                None => None,
            };
            if let Some((base, count)) = appended {
                plan.label_palettes.push((u16::from(b.index), base, count));
            }
            rows.iter().map(|row| appended.and_then(|(base, count)| rebase(acoustics(row), base, count))).collect()
        };
        plan.clusters.push((u16::from(b.index), labels.into_iter().map(|l| (l, l)).collect()));
    }
    if matches!(game, GameId::Halo4 | GameId::Halo2Amp) {
        resample_transitions(plan, |p| crate::structures::structures::cluster_at(level, p).map(|c| (u16::from(c.bsp), c.cluster)));
    }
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

/// Each active BSP's sound topology: its portals (from the level's portal
/// graph, with the sound-blocking flags read by name from the sbsp's
/// `cluster portals`), its encoded cluster distances (`audibility`, Halo 2
/// through ODST; none from Reach on, where the pair distance is 0 as Ares
/// without audibility) and the ambience and reverb groups over the plan's
/// cluster labels.
fn read_acoustic_bsps(level: &Level, tags: &BackendTags, plan: &mut EnvironmentPlan) {
    let check_pending = plan.game == Some(GameId::Halo3Odst);
    for b in &level.bsps {
        let index = u16::from(b.index);
        let Some(graph) = level.portals.bsp(b.index) else {
            plan.notes.push(format!("BSP {index}: no portal graph; only the listener's own palette is selected"));
            continue;
        };
        let sbsp = structure_of(level, b).and_then(|r| tags.read_reference(r).ok());
        let root = sbsp.as_ref().map(|t| t.root());
        let blocking: Vec<bool> = root
            .as_ref()
            .map(|r| elements_of(r, "cluster portals").iter().map(|p| has_flag(p, "flags", "no-way") || has_flag(p, "flags", "no one can hear through this")).collect())
            .unwrap_or_default();
        let distances = root.as_ref().and_then(|r| elements_of(r, "audibility").into_iter().next()).map(|a| {
            let bounds = a.read_real_bounds("cluster distance bounds");
            ClusterDistances {
                cluster_count: graph.clusters.len(),
                bounds: (bounds.lower, bounds.upper),
                encoded: elements_of(&a, "cluster distances").iter().map(|e| e.read_int_any("encoded data").map_or(0, |v| (v & 0xFF) as u8)).collect(),
            }
        });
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
                blocks_sound: blocking.get(i).copied().unwrap_or(false),
            })
            .collect();
        let cluster_portals: Vec<Vec<u16>> = graph.clusters.iter().map(|c| c.portals.clone()).collect();
        let rows: &[(Option<u16>, Option<u16>)] = plan.clusters.iter().find(|(bsp, _)| *bsp == index).map(|(_, r)| r.as_slice()).unwrap_or_default();
        let ambience_labels: Vec<Option<u16>> = (0..cluster_portals.len()).map(|c| rows.get(c).and_then(|r| r.0)).collect();
        let reverb_labels: Vec<Option<u16>> = (0..cluster_portals.len()).map(|c| rows.get(c).and_then(|r| r.1)).collect();
        let ambience = AcousticGroups::build(&ambience_labels, &cluster_portals, &portals, check_pending);
        let reverb = if reverb_labels == ambience_labels { ambience.clone() } else { AcousticGroups::build(&reverb_labels, &cluster_portals, &portals, check_pending) };
        plan.acoustic_bsps.push(AcousticBsp { bsp: index, portals, distances, ambience, reverb });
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

/// A sound scenery resource's `acoustics palette` mapped onto the
/// scenario's (`dest`, the layer whose `count` rows were appended at
/// `base`), as Reach merges the resource \[traced: 360
/// `scenario_resource_merge` `0x832E8308` and
/// `scenario_resource_prepare_block_for_merge` `0x832E8B78`: the sound
/// scenery resource (`sound_scenery_resource_private_definition`, merged
/// after the cluster data resource, whose type-1 field has replaced the
/// scenario's palette) lists the palette as field type 4, which copies
/// nothing and maps each row through `tag_block_find_element` with no
/// compare, `tag_block_match_element_recursive` `0x82F590B0`, before
/// `tag_block_indexes_adjust` rewrites the resource's palette indices; a
/// resource with no rows over a nonempty palette is not remapped\]: each
/// row to the first scenario row equal to it field for field, else `NONE`.
/// Nothing is appended.
fn map_palette(source: &TagStruct<'_>, dest: &TagStruct<'_>, base: usize, count: usize) -> Vec<Option<u16>> {
    let rows = elements_of(source, "acoustics palette");
    if rows.is_empty() && count > 0 {
        return identity(base, count);
    }
    let scenario = elements_of(dest, "acoustics palette");
    rows.iter().map(|row| scenario.iter().take(count).position(|d| same_element(d, row)).and_then(|i| u16::try_from(base + i).ok())).collect()
}

/// `tag_block_match_element_recursive` (Reach 360 `0x82F590B0`): two
/// elements of one layout match when every field does: a tag reference by
/// its group and name, a block by its count and each element, a struct or
/// array field by field, any other field by value.
fn same_element(a: &TagStruct<'_>, b: &TagStruct<'_>) -> bool {
    a.fields().count() == b.fields().count()
        && a.fields().zip(b.fields()).all(|(x, y)| {
            if let (Some(x), Some(y)) = (x.as_struct(), y.as_struct()) {
                return same_element(&x, &y);
            }
            if let (Some(x), Some(y)) = (x.as_block(), y.as_block()) {
                return x.len() == y.len() && (0..x.len()).all(|i| x.element(i).zip(y.element(i)).is_some_and(|(x, y)| same_element(&x, &y)));
            }
            if let (Some(x), Some(y)) = (x.as_array(), y.as_array()) {
                return x.len() == y.len() && (0..x.len()).all(|i| x.element(i).zip(y.element(i)).is_some_and(|(x, y)| same_element(&x, &y)));
            }
            x.value() == y.value()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `halo2_tag_test` `0x4C0210`: a BSP takes the first cluster data
    /// element whose `bsp` names it, wherever it stands in the block and
    /// though it has no centroids; a BSP no element names takes none.
    #[test]
    fn halo2_cluster_data_is_found_by_its_bsp_reference() {
        use crate::scenario::scenario::ScenarioClusterData;
        let named = |path: &str, centroids: usize| ScenarioClusterData { bsp: Some(TagReference { group: None, path: path.to_owned() }), centroids: vec![Default::default(); centroids], ..Default::default() };
        let data = [named("levels\\a\\b1", 2), named("levels\\a\\b0", 0), named("levels\\a\\b0", 3)];
        let bsp = |path: &str| TagReference { group: None, path: path.to_owned() };
        assert_eq!(halo2_cluster_data_for(&data, &bsp("Levels\\A\\B0")).map(|(i, _)| i), Some(1));
        assert_eq!(halo2_cluster_data_for(&data, &bsp("levels\\a\\b1")).map(|(i, _)| i), Some(0));
        assert!(halo2_cluster_data_for(&data, &bsp("levels\\a\\b2")).is_none());
    }

    /// `halo2_tag_test` `0x4537A0` / `0x430E40` (sound environments) and
    /// `0x44F4A0` (backgrounds): Halo 2's stored `interpolation speed` is a
    /// time in seconds; nothing stored (`|v| < 1e-4`) is the two-second
    /// default; a negative time is instant (`max(v, 0.001)`).
    #[test]
    fn halo2_interpolation_speed_is_stored_as_seconds() {
        use crate::sound::sound_environment_state::interpolation_seconds;
        let seconds = |v: Option<f32>| interpolation_seconds(halo2_stored_seconds_as_speed(v));
        assert!((seconds(Some(0.5)) - 0.5).abs() < 1e-6, "0.5 stored: half a second, not two");
        assert!((seconds(Some(4.0)) - 4.0).abs() < 1e-5, "4 stored: four seconds, not a quarter");
        assert_eq!(seconds(Some(0.0)), 2.0);
        assert_eq!(seconds(Some(0.00005)), 2.0);
        assert_eq!(seconds(None), 2.0);
        assert_eq!(seconds(Some(f32::NAN)), 2.0);
        assert!((seconds(Some(-1.0)) - 0.001).abs() < 1e-6);
        // The room crossfade follows the same time.
        assert!((transition_ms(halo2_stored_seconds_as_speed(Some(0.5))) - 500.0).abs() < 1e-3);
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
        assert_eq!(transition_ms(speed_of_time(0.5)), 500.0);
        assert_eq!(rebase(Some(2), 3, 4), Some(5));
        assert_eq!(rebase(Some(4), 3, 4), None, "past the palette");
        assert_eq!(index_of(Some(-1)), None);
        assert_eq!(index_of(Some(65535)), None);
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

    /// A Reach `scenario` whose `acoustics palette` holds one row per
    /// `(background sound, ambience cutoff)`.
    fn reach_palette_tag(rows: &[(&str, f32)]) -> blam_tags::TagFile {
        use blam_tags::{TagFile, TagReferenceData};
        let path = blam_tags::test_kits::definitions_root().join("haloreach_mcc").join("scenario.json");
        let mut tag = TagFile::new(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for (i, (sound, cutoff)) in rows.iter().enumerate() {
            let mut root = tag.root_mut();
            {
                let mut field = root.field_mut("acoustics palette").expect("a Reach scenario has an acoustics palette");
                let mut block = field.as_block_mut().expect("the palette is a block");
                block.add_element();
            }
            let reference = TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"lsnd"), (*sound).to_owned())) });
            assert!(root.field_path_mut(&format!("acoustics palette[{i}]/ambience/background sound")).expect("a background sound").set(reference).is_ok());
            assert!(root.field_path_mut(&format!("acoustics palette[{i}]/ambience/cutoff distance")).expect("an ambience cutoff").set(TagFieldData::Real(*cutoff)).is_ok());
        }
        tag
    }

    /// Reach 360 `scenario_resource_prepare_block_for_merge` `0x832E8B78`:
    /// the sound scenery resource's palette (field type 4) maps each row to
    /// the first scenario row equal field for field
    /// (`tag_block_match_element_recursive`), else `NONE`, and appends
    /// nothing; a resource with no rows keeps its indices.
    #[test]
    fn a_sound_scenery_palette_maps_onto_equal_scenario_rows() {
        let scenario = reach_palette_tag(&[("sound\\a", 5.0), ("sound\\b", 5.0)]);
        let mut plan = EnvironmentPlan { game: Some(GameId::HaloReach), ..Default::default() };
        let (base, count) = append_acoustics_palette(&scenario.root(), &mut plan);
        assert_eq!((base, count), (0, 2));
        // An equal row, one differing only in its cutoff, one not present.
        let resource = reach_palette_tag(&[("sound\\b", 5.0), ("sound\\b", 6.0), ("sound\\c", 5.0)]);
        assert_eq!(map_palette(&resource.root(), &scenario.root(), base, count), vec![Some(1), None, None]);
        let empty = reach_palette_tag(&[]);
        assert_eq!(map_palette(&empty.root(), &scenario.root(), base, count), vec![Some(0), Some(1)]);
    }

    #[test]
    fn halo3_ties_follow_the_games_quicksort() {
        // The listener in cluster 1 (palette 0) halfway between portal 0
        // (cluster 0, palette 2) and portal 1 (cluster 2, palette 1): both
        // neighbours at 5. `qsort_4byte` over [0, 1, 2] with distances [0,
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
    fn the_cluster_fallback_reaches_neighbours_through_portals() {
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
        // A listener whose own palette is NONE still hears a neighbour.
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

    /// Kit (H4, H2AMP): a palette row whose `entry sound` / `exit sound`
    /// names a `sound_combiner` reads as no cue sound and is noted, one note
    /// a combiner reference; every other reference reads as itself.
    #[test]
    #[ignore = "needs the Halo 4 / H2AMP editing kits (BLAM_TEST_H4EK, BLAM_TEST_H2AEK)"]
    fn kit_combiner_palette_cues_are_dropped_and_noted() {
        use crate::tag_files::test_kits::{definitions_root, kit_source, tags_under};
        use std::sync::Arc;
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let Some(source) = kit_source(game) else { continue };
            let tags = BackendTags::new(Arc::new(source), game, &definitions_root());
            let root = tags.tags().to_path_buf();
            let mut combiners = 0usize;
            for path in tags_under(&root, &root, "scenario") {
                let Ok(tag) = tags.read_tag_shared("scenario", &path) else { continue };
                for (index, row) in elements_of(&tag.root(), "acoustics palette").iter().enumerate() {
                    let Some(ambience) = row.field("ambience").and_then(|f| f.as_struct()) else { continue };
                    let mut expected = 0usize;
                    for name in ["entry sound", "exit sound"] {
                        let Some((group, reference)) = ambience.read_tag_ref_with_group(name).filter(|(_, p)| !p.is_empty()) else {
                            assert_eq!(cue_sound_reference(&ambience, name), None);
                            continue;
                        };
                        if &group.to_be_bytes() == b"scmb" {
                            expected += 1;
                            assert_eq!(cue_sound_reference(&ambience, name), None, "{path} row {index} {name}");
                        } else {
                            assert_eq!(cue_sound_reference(&ambience, name), Some(reference), "{path} row {index} {name}");
                        }
                    }
                    assert_eq!(combiner_cue_notes(row, index).len(), expected, "{path} row {index}");
                    combiners += expected;
                }
            }
            eprintln!("{game:?}: {combiners} palette cue references name a sound_combiner");
        }
    }
}
