//! The palettes a structure BSP's clusters index, and which entry each cluster
//! takes: fog, weather, atmosphere, camera effects and sound.
//!
//! Loose BSP tags hold no entries (atmosphere −1 in all 2,320 Halo 3 kit
//! clusters, palettes empty). What was painted is the scenario's `scenario
//! cluster data`, one record a BSP, and the scenario's palettes. The games lay
//! it over the clusters when they load the BSP: Halo 2 `0x5D2570`, Halo 3 MCC
//! `tool.exe` `structure_bsp_build_cluster_data_from_scenario` `0x140938200`
//! (staleness test `0x1408157F0`), ODST `halo3odst_mcc_tool.exe`
//! `0x14099CB50`. Halo CE has neither: its BSP holds palettes and entries.
//!
//! - [`StructurePalettes`]: what the BSP tag itself says, read once with it;
//! - [`ScenarioPalettes`]: the scenario's palettes, its layers joined;
//! - [`cluster_data_source`]: the scenario's record of a BSP;
//! - [`cluster_palettes`]: the entry of each cluster, for every game;
//! - [`ClusterPaletteTable`]: the same as one table, for the debug views.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::TagReference;

use crate::render::render_objects_static_lighting_halo1::RenderLighting;
use crate::scenario::scenario::{ScenarioClusterData, ScenarioModel};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly_halo1::{
    Halo1Cluster, Halo1ClusterFog, Halo1FogPlane, Halo1FogRegion, Halo1LensFlareMarker, Halo1Material, Halo1Mirror, Halo1ShaderFacts,
};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_parts::StructurePartContext;

/// A cluster's `bounds x/y/z`: `(lower, upper)` per axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterBounds {
    pub x: (f32, f32),
    pub y: (f32, f32),
    pub z: (f32, f32),
}

impl ClusterBounds {
    /// The six values in tag order: x lower, x upper, y lower, y upper, z
    /// lower, z upper.
    pub fn values(&self) -> [f32; 6] {
        [self.x.0, self.x.1, self.y.0, self.y.1, self.z.0, self.z.1]
    }

    /// The midpoint, as tool computes it (`(upper + lower) · 0.5`).
    pub fn center(&self) -> RealPoint3d {
        RealPoint3d { x: (self.x.1 + self.x.0) * 0.5, y: (self.y.1 + self.y.0) * 0.5, z: (self.z.1 + self.z.0) * 0.5 }
    }
}

/// One cluster's selections. Every index is into the scenario's matching
/// palette, or the BSP's own where the scenario has no record of the BSP;
/// `None` is NONE.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterPaletteEntry {
    /// The `scenario cluster data` element this cluster took, if any.
    pub source: Option<u32>,
    /// cluster `acoustics` (short).
    pub acoustics: Option<u32>,
    /// cluster `background sound` (short).
    pub background_sound: Option<u32>,
    /// cluster `sound environment` (short).
    pub sound_environment: Option<u32>,
    /// cluster `weather` (short).
    pub weather: Option<u32>,
    /// cluster `atmosphere index` (Halo 2: `scenario atmospheric fog
    /// index`): a byte (the low byte of the palette index; 0xFF is NONE).
    pub atmosphere: Option<u8>,
    /// cluster `camera fx index`: a byte, as `atmosphere`.
    pub camera_fx: Option<u8>,
}

/// The palette selections of one BSP's clusters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterPalettes {
    /// The scenario's record was saved for another build of this BSP
    /// (checksum or centroid count differs), so clusters took the entry of
    /// the nearest centroid.
    pub stale: bool,
    /// Per sbsp cluster, in order.
    pub clusters: Vec<ClusterPaletteEntry>,
}

/// The scenario's record that belongs to `bsp`, for fog, weather and sound
/// alike. `None`: the BSP keeps the entries it stores.
///
/// Halo 3 and ODST line the records up with the BSPs by their reference
/// (ODST `0x14044DB30`), and Halo 2 takes the first record that names the BSP
/// (`halo2_tag_test` `0x4C0210`). In the other games record `i` belongs to
/// BSP `i`.
pub fn cluster_data_source(scenario: &ScenarioModel, bsp: BspIndex) -> Option<&ScenarioClusterData> {
    let structure = scenario.bsps.get(usize::from(bsp)).and_then(|b| b.structure.as_ref());
    source_of(&scenario.cluster_data, scenario.game, usize::from(bsp), structure)
}

fn source_of<'a>(records: &'a [ScenarioClusterData], game: GameId, bsp: usize, structure: Option<&TagReference>) -> Option<&'a ScenarioClusterData> {
    let own = records.get(bsp);
    match game {
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => {
            let structure = structure.filter(|s| !s.path.is_empty())?;
            let names = |record: &&ScenarioClusterData| record.bsp.as_ref().is_some_and(|r| r.path.eq_ignore_ascii_case(&structure.path));
            if game == GameId::Halo2 {
                return records.iter().find(names);
            }
            // Two rows can name one BSP; the one at the BSP's own place wins.
            own.filter(names).or_else(|| records.iter().find(names))
        }
        GameId::HaloCe | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => own,
    }
}

/// Whether `data` was saved for another build of the BSP (tool `0x1408157F0`,
/// Halo 2 `0x5EB430`): the stored checksum differs from the BSP's `import info
/// checksum`, or the centroid count from its cluster count.
fn cluster_data_is_stale(data: &ScenarioClusterData, bsp_checksum: i32, cluster_count: usize) -> bool {
    data.halo2_stale.unwrap_or(data.bsp_checksum != bsp_checksum || data.centroids.len() != cluster_count)
}

/// Halo 2 stores the checksum in the pad after `import info`, with the
/// cluster checksum as a fallback when the pad is empty.
pub(crate) fn halo2_structure_checksum(root: &TagStruct<'_>) -> i32 {
    let stored = root.raw().get(12..16).and_then(|bytes| bytes.first_chunk()).map_or(0, |bytes| i32::from_le_bytes(*bytes));
    if stored != 0 {
        return stored;
    }
    root.descend("clusters[0]").map_or(0, |cluster| cluster.int("checksum from structure") as i32)
}

/// The low byte of a palette index, as the games store it in a char field;
/// 0xFF (NONE) is `None`.
fn byte_index(v: Option<u32>) -> Option<u8> {
    let b = v.map_or(0xFF, |i| (i & 0xFF) as u8);
    (b != 0xFF).then_some(b)
}

/// The nearest-centroid search of the stale branch: the cluster's bounds
/// center against every centroid whose components are all below 1.8e19,
/// squared distance summed y, x, z as tool does, first strictly smallest
/// wins. A cluster with any bound at `f32::MAX` takes none.
fn nearest_centroid(bounds: &ClusterBounds, centroids: &[RealPoint3d]) -> Option<u32> {
    if bounds.values().contains(&f32::MAX) {
        return None;
    }
    nearest_of(bounds.center(), centroids.iter().enumerate().filter(|(_, p)| p.x < 1.8e19 && p.y < 1.8e19 && p.z < 1.8e19))
}

/// Halo 2's nearest-centroid search (`0x5D2BFF`-`0x5D2D52`;
/// `halo2_tag_test` `0x4C0210`, tool `0x6ACF30`): the cluster's bounds
/// center against every centroid, with neither of Halo 3's tests (no
/// centroid bound, no open-bounds cluster).
fn nearest_centroid_halo2(bounds: &ClusterBounds, centroids: &[RealPoint3d]) -> Option<u32> {
    nearest_of(bounds.center(), centroids.iter().enumerate())
}

/// The first of `centroids` (with their indices) at the strictly smallest
/// squared distance from `c`, summed y, x, z as both titles do.
fn nearest_of<'a>(c: RealPoint3d, centroids: impl Iterator<Item = (usize, &'a RealPoint3d)>) -> Option<u32> {
    let mut best = f32::MAX;
    let mut found = None;
    for (i, p) in centroids {
        let d = (p.y - c.y) * (p.y - c.y) + (p.x - c.x) * (p.x - c.x) + (p.z - c.z) * (p.z - c.z);
        if best > d {
            best = d;
            found = Some(i as u32);
        }
    }
    found
}

/// The entries a record gives the clusters of a BSP with these bounds.
///
/// - stale ([`cluster_data_is_stale`]): each cluster takes the record's entry
///   of the centroid nearest its bounds' center; otherwise cluster `c` takes
///   entry `c`;
/// - tool first resizes the six per-cluster blocks to the centroid count (new
///   elements NONE), so an entry at or past the count, or none, sets all six
///   selections NONE;
/// - atmosphere and camera fx keep only the low byte.
fn palettes_of_record(data: &ScenarioClusterData, game: GameId, bsp_checksum: i32, bounds: &[ClusterBounds]) -> ClusterPalettes {
    let stale = cluster_data_is_stale(data, bsp_checksum, bounds.len());
    let nearest: fn(&ClusterBounds, &[RealPoint3d]) -> Option<u32> = match game {
        GameId::Halo2 => nearest_centroid_halo2,
        GameId::HaloCe | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => nearest_centroid,
    };
    // Halo 2's `background sounds` block is the later games' `acoustics`, and
    // the scenario model keeps it there.
    let backgrounds = if game == GameId::Halo2 && !data.acoustics.is_empty() { &data.acoustics } else { &data.background_sounds };
    let acoustics: &[Option<u16>] = if game == GameId::Halo2 { &[] } else { &data.acoustics };
    let at = |list: &[Option<u16>], entry: usize| list.get(entry).copied().flatten().map(u32::from);
    let clusters = bounds
        .iter()
        .enumerate()
        .map(|(c, b)| {
            let source = if stale { nearest(b, &data.centroids) } else { Some(c as u32) };
            let Some(entry) = source.map(|s| s as usize).filter(|&s| s < data.centroids.len()) else { return ClusterPaletteEntry::default() };
            ClusterPaletteEntry {
                source,
                acoustics: at(acoustics, entry),
                background_sound: at(backgrounds, entry),
                sound_environment: at(&data.sound_environments, entry),
                weather: at(&data.weather, entry),
                atmosphere: byte_index(at(&data.atmosphere, entry)),
                camera_fx: byte_index(at(&data.camera_fx, entry)),
            }
        })
        .collect();
    let mut result = ClusterPalettes { stale, clusters };
    // Reach 0x140128E00, H4 0x14015AB20, H2A 0x140156130: a cluster without a
    // usable centroid or acoustics takes the record's default.
    if let Some(default) = data.default_acoustic_palette {
        for c in &mut result.clusters {
            c.acoustics.get_or_insert(u32::from(default));
        }
    }
    result
}

/// The entries of every cluster of BSP `bsp`, whose own part is `palettes`:
/// from the scenario's record ([`cluster_data_source`]), else as the BSP
/// stores them.
pub fn cluster_palettes(scenario: &ScenarioModel, bsp: BspIndex, palettes: &StructurePalettes) -> ClusterPalettes {
    match cluster_data_source(scenario, bsp) {
        Some(data) => palettes_of_record(data, scenario.game, palettes.import_checksum, &palettes.bounds),
        None => ClusterPalettes { stale: false, clusters: palettes.rows.iter().map(stored_entry).collect() },
    }
}

/// A BSP's own row as an entry.
fn stored_entry(row: &ClusterPaletteRow) -> ClusterPaletteEntry {
    use ClusterPaletteKind::*;
    ClusterPaletteEntry {
        source: None,
        acoustics: row[Acoustics.slot()],
        background_sound: row[BackgroundSound.slot()],
        sound_environment: row[SoundEnvironment.slot()],
        weather: row[Weather.slot()],
        // At most one of the two is there: Halo 2 has the fog, Halo 3 on the
        // atmosphere.
        atmosphere: byte_index(row[Atmosphere.slot()].or(row[AtmosphericFog.slot()])),
        camera_fx: byte_index(row[CameraFx.slot()]),
    }
}

/// An entry as `game`'s row.
fn row_of(game: GameId, e: &ClusterPaletteEntry) -> ClusterPaletteRow {
    use ClusterPaletteKind::*;
    let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
    row[Acoustics.slot()] = e.acoustics;
    row[BackgroundSound.slot()] = e.background_sound;
    row[SoundEnvironment.slot()] = e.sound_environment;
    row[Weather.slot()] = e.weather;
    let air = if game == GameId::Halo2 { AtmosphericFog } else { Atmosphere };
    row[air.slot()] = e.atmosphere.map(u32::from);
    row[CameraFx.slot()] = e.camera_fx.map(u32::from);
    row
}

// ---------------------------------------------------------------------------
// The scenario's palettes

/// Palettes the cluster entries index, layers joined: the index of a child's
/// cluster is moved by the entries before it ([`Self::append`]).
#[derive(Debug, Clone, Default)]
pub struct ScenarioPalettes {
    pub atmosphere: Vec<AtmospherePaletteEntry>,
    pub camera_fx: Vec<CameraFxRow>,
    /// Halo 2's weather systems, read as the BSP's. Halo CE's palette is in
    /// the BSP ([`StructurePalettes::weather`]). From Halo 3 on a row has a
    /// name and, in Reach and Halo 4, its `rain`.
    pub weather: Vec<WeatherPaletteEntry>,
    /// Halo 2's `atmospheric fog palette`: each row's `patchy fog`. The rest
    /// of a row is stored in place. Halo CE's `fog palette` is in the BSP
    /// ([`Halo1StructureEnvironment::fogs`]).
    pub fog: Vec<Option<TagReference>>,
    /// Halo 2's `planar fog palette`.
    pub planar_fog: Vec<Option<TagReference>>,
}

/// One row of `atmosphere` (in a cluster data resource: `atmosphere palette`).
#[derive(Debug, Clone, PartialEq)]
pub struct AtmospherePaletteEntry {
    pub name: Option<String>,
    /// Halo 3, ODST: an `atmosphere settings` element of the scenario's
    /// `sky_atm_parameters`. Reach still stores the number and reads the tag.
    pub setting: Option<u16>,
    /// Reach on.
    pub tag: Option<TagReference>,
}

/// One row of `camera fx palette`, as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraFxRow {
    pub name: Option<String>,
    /// `cluster camera_fx tag`; empty: the default.
    pub tag: Option<TagReference>,
    pub force_exposure: bool,
    pub force_auto_exposure: bool,
    pub override_exposure_bounds: bool,
    /// Replaces the inherent bloom and the intensity. No game reads the flag
    /// `override bloom intensity`.
    pub override_inherent_bloom: bool,
    /// In stops, as the bounds.
    pub forced_exposure: f32,
    /// `exposure min`, `exposure max`.
    pub exposure_bounds: (f32, f32),
    pub inherent_bloom: f32,
    pub bloom_intensity: f32,
}

/// How many entries the palettes held before a layer was appended: what the
/// indices of that layer's cluster data are moved by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PaletteBases {
    pub atmosphere: u16,
    pub camera_fx: u16,
    pub weather: u16,
}

impl ScenarioPalettes {
    /// Append the palettes of one layer: a scenario or a cluster data
    /// resource. Halo 4 and Halo 2 Anniversary join those of all their child
    /// scenarios; the other games have one owner.
    pub fn append(&mut self, layer: &TagStruct<'_>, game: GameId) -> PaletteBases {
        let bases = PaletteBases { atmosphere: self.atmosphere.len() as u16, camera_fx: self.camera_fx.len() as u16, weather: self.weather.len() as u16 };
        let stored_setting = match game {
            GameId::Halo3 | GameId::Halo3Odst => true,
            GameId::HaloCe | GameId::Halo2 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
        };
        // The scenario's block and the resource's have different names; a tag
        // has one of them.
        let atmosphere = ["atmosphere", "atmosphere palette"].into_iter().flat_map(|block| layer.elements(block));
        self.atmosphere.extend(atmosphere.map(|e| AtmospherePaletteEntry {
            name: name_of(&e),
            setting: if stored_setting { index16(&e, "Atmosphere Setting Index") } else { None },
            tag: reference(&e, "atmosphere"),
        }));
        self.camera_fx.extend(layer.elements("camera fx palette").iter().map(CameraFxRow::read));
        self.weather.extend(layer.elements("weather palette").iter().map(WeatherPaletteEntry::read));
        self.fog.extend(layer.elements("atmospheric fog palette").iter().map(|e| reference(e, "patchy fog")));
        self.planar_fog.extend(layer.elements("planar fog palette").iter().map(|e| reference(e, "planar fog")));
        bases
    }
}

impl CameraFxRow {
    fn read(e: &TagStruct<'_>) -> CameraFxRow {
        let flag = |option: &str| e.has_flag("flags", option);
        CameraFxRow {
            name: name_of(e),
            tag: reference(e, "cluster camera_fx tag"),
            force_exposure: flag("force exposure"),
            force_auto_exposure: flag("force auto-exposure"),
            override_exposure_bounds: flag("override exposure bounds"),
            override_inherent_bloom: flag("override inherent bloom"),
            forced_exposure: e.real("forced exposure"),
            exposure_bounds: (e.real("exposure min"), e.real("exposure max")),
            inherent_bloom: e.real("inherent bloom"),
            bloom_intensity: e.real("bloom intensity"),
        }
    }
}

/// A reference field; `None` when it is empty or missing.
fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

/// An index stored in a plain number: NONE and a missing field are `None`.
fn index16(s: &TagStruct<'_>, name: &str) -> Option<u16> {
    u16::try_from(s.int_or(name, -1)).ok().filter(|&v| v != u16::MAX)
}

fn name_of(e: &TagStruct<'_>) -> Option<String> {
    Some(e.string_id("name")).filter(|n| !n.is_empty()).map(str::to_owned)
}

// ---------------------------------------------------------------------------
// The BSP's own palettes

/// What a structure BSP says about its clusters' surroundings, read while its
/// tag is open.
#[derive(Clone, Debug, Default)]
pub struct StructurePalettes {
    /// `import info checksum`: what a record of the scenario was saved for.
    pub import_checksum: i32,
    /// Per cluster, the entries it stores.
    pub rows: Vec<ClusterPaletteRow>,
    /// The names of the BSP's own palettes' entries (Halo CE, Halo 2).
    pub names: [Vec<String>; PALETTE_SLOTS],
    /// Per cluster.
    pub bounds: Vec<ClusterBounds>,
    /// Halo CE, Halo 2.
    pub weather: Vec<WeatherPaletteEntry>,
    pub weather_polyhedra: Arc<[WeatherPolyhedron]>,
    pub halo1: Option<Arc<Halo1StructureEnvironment>>,
}

impl StructurePalettes {
    pub fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        let (rows, names) = read_sbsp_palettes(cx.game, root);
        // From Halo 3 on the BSP's weather blocks have no reader in the games.
        let (weather, weather_polyhedra) = match cx.game {
            GameId::HaloCe | GameId::Halo2 => weather_palette_read(root),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Default::default(),
        };
        StructurePalettes {
            import_checksum: if cx.game == GameId::Halo2 { halo2_structure_checksum(root) } else { root.int("import info checksum") as i32 },
            rows,
            names,
            bounds: cx
                .clusters
                .iter()
                .map(|c| {
                    let [x, y, z] = c.bounds.map(|b| (b.lower, b.upper));
                    ClusterBounds { x, y, z }
                })
                .collect(),
            weather,
            weather_polyhedra: weather_polyhedra.into(),
            halo1: (cx.game == GameId::HaloCe).then(|| Arc::new(Halo1StructureEnvironment::read(root))),
        }
    }
}

/// The per-cluster palette fields of a BSP's `clusters`, and the names of its
/// palettes' entries.
///
/// Every BSP from Halo 3 on stores `acoustics`; Halo 3 and ODST also
/// `background sound` and `sound environment`. They index the BSP's own
/// palettes. Loose kit BSPs hold NONE in all of them.
fn read_sbsp_palettes(game: GameId, root: &TagStruct<'_>) -> (Vec<ClusterPaletteRow>, [Vec<String>; PALETTE_SLOTS]) {
    use ClusterPaletteKind::*;
    type Fields = &'static [(ClusterPaletteKind, &'static str)];
    let (fields, palettes): (Fields, Fields) = match game {
        GameId::HaloCe => (
            &[(Fog, "fog"), (BackgroundSound, "background sound"), (SoundEnvironment, "sound environment"), (Weather, "weather")],
            &[(Fog, "fog palette"), (BackgroundSound, "background sound palette"), (SoundEnvironment, "sound environment palette"), (Weather, "weather palette")],
        ),
        GameId::Halo2 => (
            &[(BackgroundSound, "background sound"), (SoundEnvironment, "sound environment"), (Weather, "weather"), (AtmosphericFog, "scenario atmospheric fog index")],
            &[(BackgroundSound, "background sound palette"), (SoundEnvironment, "sound environment palette"), (Weather, "weather palette")],
        ),
        GameId::Halo3 | GameId::Halo3Odst => (
            &[
                (Acoustics, "acoustics"),
                (BackgroundSound, "background sound"),
                (SoundEnvironment, "sound environment"),
                (Weather, "weather"),
                (Atmosphere, "atmosphere index"),
                (CameraFx, "camera fx index"),
            ],
            &[],
        ),
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            (&[(Acoustics, "acoustics"), (Weather, "weather index"), (Atmosphere, "atmosphere index"), (CameraFx, "camera fx index")], &[])
        }
        GameId::CampaignEvolved => (&[(Acoustics, "acoustics")], &[]),
        GameId::Halo5 | GameId::HaloCeSpeartest => (&[], &[]),
    };
    let rows = root
        .elements("clusters")
        .iter()
        .map(|cluster| {
            let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
            for &(kind, field) in fields {
                row[kind.slot()] = u32::try_from(cluster.int_or(field, -1)).ok();
            }
            row
        })
        .collect();
    let mut names: [Vec<String>; PALETTE_SLOTS] = Default::default();
    for &(kind, block) in palettes {
        names[kind.slot()] = root.elements(block).iter().map(|e| e.string_id("name").to_owned()).collect();
    }
    (rows, names)
}

/// One `weather palette` entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherPaletteEntry {
    pub name: String,
    /// Halo CE `particle system`, Halo 2 `weather system`, Reach on `rain`.
    pub particle_system: Option<TagReference>,
    pub wind: Option<TagReference>,
    pub wind_direction: [f32; 3],
    pub wind_magnitude: f32,
}

impl WeatherPaletteEntry {
    fn read(e: &TagStruct<'_>) -> WeatherPaletteEntry {
        WeatherPaletteEntry {
            name: e.string_id("name").to_owned(),
            particle_system: ["particle system", "weather system", "rain"].into_iter().find_map(|field| reference(e, field)),
            wind: reference(e, "wind"),
            wind_direction: e.read_vec3("wind direction").to_array(),
            wind_magnitude: e.real("wind magnitude"),
        }
    }
}

/// One `weather polyhedra` element: a bounding sphere and planes; a point on
/// the positive side of every plane is inside.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherPolyhedron {
    pub center: [f32; 3],
    pub radius: f32,
    /// `(n, d)`.
    pub planes: Vec<[f32; 4]>,
}

impl WeatherPolyhedron {
    /// Whether `p` is inside: `n·p − d >= 0` on every plane.
    pub fn contains(&self, p: [f32; 3]) -> bool {
        self.inside_planes(p, 0.0)
    }

    /// Halo 2's test of a drop (`0x80F960`): inside the sphere, and inside
    /// every plane with 0.0001 to spare.
    pub fn contains_drop(&self, p: [f32; 3]) -> bool {
        distance_squared(self.center, p) < self.radius * self.radius && self.inside_planes(p, 0.0001)
    }

    fn inside_planes(&self, p: [f32; 3], margin: f32) -> bool {
        !self.planes.is_empty() && self.planes.iter().all(|q| q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] >= margin)
    }
}

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// A structure BSP's weather palette and polyhedra.
pub fn weather_palette_read(root: &TagStruct<'_>) -> (Vec<WeatherPaletteEntry>, Vec<WeatherPolyhedron>) {
    let palette = root.elements("weather palette").iter().map(WeatherPaletteEntry::read).collect();
    let polyhedra = root
        .elements("weather polyhedra")
        .iter()
        .map(|e| WeatherPolyhedron {
            center: e.read_point3d("bounding sphere center").to_array(),
            radius: e.real("bounding sphere radius"),
            planes: e.elements("planes").iter().map(plane_of).collect(),
        })
        .collect();
    (palette, polyhedra)
}

/// An element's `plane` as `(n, d)`.
fn plane_of(e: &TagStruct<'_>) -> [f32; 4] {
    let p = e.read_plane3d("plane");
    [p.i, p.j, p.k, p.d]
}

/// The most polyhedra Halo CE collects for a frame (HCEX
/// `weather_polyhedra_find` `0x8373C750`; past them it logs "too many weather
/// polyhedra visible.").
const HALO1_VISIBLE_POLYHEDRA: usize = 8;

/// Polyhedra that can hold a drop near the camera, as indices into `all`:
/// those whose sphere, widened by the longest side of the weather box, holds
/// the camera. Halo CE stops at the first eight in the tag's order; Halo 2
/// takes every one (`0x80F960`).
pub fn weather_polyhedra_near(all: &[WeatherPolyhedron], game: GameId, camera: [f32; 3], box_side: f32) -> Vec<u32> {
    let most = match game {
        GameId::HaloCe => HALO1_VISIBLE_POLYHEDRA,
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => all.len(),
    };
    all.iter()
        .enumerate()
        .filter(|(_, p)| distance_squared(p.center, camera) < (p.radius + box_side) * (p.radius + box_side))
        .map(|(i, _)| i as u32)
        .take(most)
        .collect()
}

/// Halo CE: what drawing and fog need of the BSP tag beside its geometry.
#[derive(Clone, Debug, Default)]
pub struct Halo1StructureEnvironment {
    pub clusters: Vec<Halo1Cluster>,
    pub fog_planes: Vec<Halo1FogPlane>,
    pub fog_regions: Vec<Halo1FogRegion>,
    /// The `fog` tag of each `fog palette` entry.
    pub fogs: Vec<Option<TagReference>>,
    /// `lens flares`, one a row: a marker names its row. An empty reference
    /// has no path.
    pub lens_flares: Vec<TagReference>,
    pub lens_flare_markers: Vec<Halo1LensFlareMarker>,
    /// In draw order (lightmap, then material), as
    /// [`StructureBspModel::materials`](crate::structures::structures::StructureBspModel::materials).
    /// `shader_facts` is empty here: they are the shaders' tags', which the
    /// level's assembly opens.
    pub materials: Vec<Halo1Material>,
    /// The BSP's `default *` lighting with its count forced to 2, when its
    /// `default ambient color` red is not 0.
    pub default_lighting: Option<RenderLighting>,
}

impl Halo1StructureEnvironment {
    fn read(root: &TagStruct<'_>) -> Halo1StructureEnvironment {
        Halo1StructureEnvironment {
            clusters: root.elements("clusters").iter().map(halo1_cluster).collect(),
            fog_planes: root.elements("fog planes").iter().map(|e| Halo1FogPlane { front_region: index16(e, "front region"), plane: plane_of(e) }).collect(),
            fog_regions: root
                .elements("fog regions")
                .iter()
                .map(|e| Halo1FogRegion { fog_palette: index16(e, "fog palette"), weather_palette: index16(e, "weather palette") })
                .collect(),
            fogs: root.elements("fog palette").iter().map(|e| reference(e, "fog")).collect(),
            lens_flares: root.elements("lens flares").iter().map(|e| reference(e, "lens flare").unwrap_or_default()).collect(),
            lens_flare_markers: root.elements("lens flare markers").iter().map(halo1_lens_flare_marker).collect(),
            materials: halo1_materials(root),
            default_lighting: (root.rgb("default ambient color")[0] != 0.0)
                .then(|| RenderLighting { distant_light_count: 2, ..RenderLighting::read(root, "default ") }),
        }
    }
}

fn halo1_cluster(c: &TagStruct<'_>) -> Halo1Cluster {
    let count = |name: &str| (c.int(name) as i16).max(0) as u16;
    Halo1Cluster {
        sky: index16(c, "sky"),
        fog: Halo1ClusterFog::from_stored(c.int_or("fog", -1) as i16),
        weather: index16(c, "weather"),
        lens_flare_markers: (count("first lens flare marker index"), count("lens flare marker count")),
        mirrors: c
            .elements("mirrors")
            .iter()
            .map(|m| Halo1Mirror {
                plane: plane_of(m),
                shader: reference(m, "shader"),
                vertices: m.elements("vertices").iter().map(|v| v.read_point3d("point").to_array()).collect(),
            })
            .collect(),
    }
}

fn halo1_lens_flare_marker(e: &TagStruct<'_>) -> Halo1LensFlareMarker {
    let byte = |name: &str| f32::from(e.int(name) as i8) * (1.0 / 127.0);
    let d = [byte("direction i-component"), byte("direction j-component"), byte("direction k-component")];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    Halo1LensFlareMarker {
        position: e.read_point3d("position").to_array(),
        direction: if len > 0.0 { d.map(|c| c / len) } else { d },
        lens_flare: (e.int("lens flare index") & 0xFF) as u8,
    }
}

fn halo1_materials(root: &TagStruct<'_>) -> Vec<Halo1Material> {
    let lit = root.reference("lightmap bitmaps").is_some();
    let mut out = Vec::new();
    for (lightmap, element) in root.elements("lightmaps").iter().enumerate() {
        let bitmap = index16(element, "bitmap").filter(|_| lit);
        out.extend(element.elements("materials").iter().map(|m| Halo1Material {
            lightmap: lightmap as u16,
            lightmap_bitmap: bitmap,
            shader: reference(m, "shader"),
            shader_facts: Halo1ShaderFacts::default(),
            shader_permutation: m.int("shader permutation") as i16,
            coplanar: m.has_flag("flags", "coplanar"),
            fog_plane: m.has_flag("flags", "fog plane"),
            centroid: m.read_point3d("centroid").to_array(),
            plane: plane_of(m),
            lighting: RenderLighting::read(m, ""),
            breakable_surface: m.int_or("breakable surface", -1) as i16,
        }));
    }
    out
}

// ---------------------------------------------------------------------------
// The palettes a game has

/// One per-cluster palette a game's Sapien paints (the union over the
/// games; [`Self::of_game`] lists each game's):
/// - Halo CE "Cluster properties": Fog, Background sound, Sound
///   environment, Weather;
/// - Halo 2 "Cluster palettes": Background sound, Sound environment,
///   Weather, Atmospheric fog;
/// - Halo 3, ODST, Reach: Acoustics, Weather, Atmosphere, CameraFX;
/// - Halo 4 and H2AMP: Acoustics, Atmosphere, CameraFX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ClusterPaletteKind {
    Fog,
    BackgroundSound,
    SoundEnvironment,
    Weather,
    AtmosphericFog,
    Acoustics,
    Atmosphere,
    CameraFx,
}

impl ClusterPaletteKind {
    pub const ALL: [ClusterPaletteKind; 8] = [
        ClusterPaletteKind::Fog,
        ClusterPaletteKind::BackgroundSound,
        ClusterPaletteKind::SoundEnvironment,
        ClusterPaletteKind::Weather,
        ClusterPaletteKind::AtmosphericFog,
        ClusterPaletteKind::Acoustics,
        ClusterPaletteKind::Atmosphere,
        ClusterPaletteKind::CameraFx,
    ];

    /// The palettes `game`'s Sapien paints, in its hierarchy's order.
    pub fn of_game(game: GameId) -> &'static [ClusterPaletteKind] {
        use ClusterPaletteKind::*;
        match game {
            GameId::HaloCe => &[Fog, BackgroundSound, SoundEnvironment, Weather],
            GameId::Halo2 => &[BackgroundSound, SoundEnvironment, Weather, AtmosphericFog],
            GameId::Halo3 | GameId::Halo3Odst => &[Acoustics, Weather, Atmosphere, CameraFx],
            GameId::HaloReach => &[Acoustics, Atmosphere, CameraFx, Weather],
            GameId::Halo4 | GameId::Halo2Amp => &[Acoustics, Atmosphere, CameraFx],
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => &[],
        }
    }

    /// Its slot in a per-cluster row ([`Self::ALL`] order).
    pub fn slot(self) -> usize {
        self as usize
    }

    /// The palette's name, as Sapien's hierarchy shows it.
    pub fn label(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "Fog",
            ClusterPaletteKind::BackgroundSound => "Background sound",
            ClusterPaletteKind::SoundEnvironment => "Sound environment",
            ClusterPaletteKind::Weather => "Weather",
            ClusterPaletteKind::AtmosphericFog => "Atmospheric fog",
            ClusterPaletteKind::Acoustics => "Acoustics",
            ClusterPaletteKind::Atmosphere => "Atmosphere",
            ClusterPaletteKind::CameraFx => "CameraFX",
        }
    }

    /// The coloring's name in the coloring lists.
    pub fn coloring_label(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "Cluster palette: Fog",
            ClusterPaletteKind::BackgroundSound => "Cluster palette: Background sound",
            ClusterPaletteKind::SoundEnvironment => "Cluster palette: Sound environment",
            ClusterPaletteKind::Weather => "Cluster palette: Weather",
            ClusterPaletteKind::AtmosphericFog => "Cluster palette: Atmospheric fog",
            ClusterPaletteKind::Acoustics => "Cluster palette: Acoustics",
            ClusterPaletteKind::Atmosphere => "Cluster palette: Atmosphere",
            ClusterPaletteKind::CameraFx => "Cluster palette: CameraFX",
        }
    }

    /// The key [`Self::key`] gives back, for the level shot's
    /// `BABOON_LEVEL_COLOUR` and the hierarchy.
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_key(key: &str) -> Option<ClusterPaletteKind> {
        Self::ALL.into_iter().find(|k| k.key() == key)
    }

    /// A short key: `fog`, `background_sound`, `sound_environment`,
    /// `weather`, `atmospheric_fog`, `acoustics`, `atmosphere`, `camera_fx`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn key(self) -> &'static str {
        match self {
            ClusterPaletteKind::Fog => "fog",
            ClusterPaletteKind::BackgroundSound => "background_sound",
            ClusterPaletteKind::SoundEnvironment => "sound_environment",
            ClusterPaletteKind::Weather => "weather",
            ClusterPaletteKind::AtmosphericFog => "atmospheric_fog",
            ClusterPaletteKind::Acoustics => "acoustics",
            ClusterPaletteKind::Atmosphere => "atmosphere",
            ClusterPaletteKind::CameraFx => "camera_fx",
        }
    }
}

// ---------------------------------------------------------------------------
// The table

/// The palettes a row holds, one slot per [`ClusterPaletteKind`].
pub const PALETTE_SLOTS: usize = ClusterPaletteKind::ALL.len();

/// One cluster's palette entries, by [`ClusterPaletteKind::slot`]; `None` is
/// NONE (unpainted) or a palette the game does not have.
pub type ClusterPaletteRow = [Option<u32>; PALETTE_SLOTS];

/// One active BSP's rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BspPaletteRows {
    pub bsp: BspIndex,
    /// [`ClusterPalettes::stale`].
    pub stale: bool,
    /// Per cluster, in the BSP's order.
    pub clusters: Vec<ClusterPaletteRow>,
}

/// Every active cluster's palette entries, and the entries' names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterPaletteTable {
    pub game: Option<GameId>,
    pub bsps: Vec<BspPaletteRows>,
    /// Per palette slot: the entries' names, in palette order, where read
    /// (an entry past the list is shown by its index).
    pub names: [Vec<String>; PALETTE_SLOTS],
    /// Entries that clusters name and their palette does not have.
    pub notes: Vec<String>,
}

/// How many clusters take each entry of one palette, and how many take
/// none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PaletteCounts {
    pub entries: std::collections::BTreeMap<u32, usize>,
    pub unpainted: usize,
}

impl ClusterPaletteTable {
    /// The entry of `kind` that cluster `c` takes.
    pub fn entry(&self, c: ClusterReference, kind: ClusterPaletteKind) -> Option<u32> {
        self.row(c).and_then(|row| row[kind.slot()])
    }

    /// Cluster `c`'s row.
    pub fn row(&self, c: ClusterReference) -> Option<&ClusterPaletteRow> {
        self.bsps.iter().find(|b| b.bsp == c.bsp)?.clusters.get(usize::from(c.cluster))
    }

    /// Every cluster and its row.
    pub fn clusters(&self) -> impl Iterator<Item = (ClusterReference, &ClusterPaletteRow)> + '_ {
        self.bsps
            .iter()
            .flat_map(|b| b.clusters.iter().enumerate().map(move |(c, row)| (ClusterReference { bsp: b.bsp, cluster: c as u16 }, row)))
    }

    /// How many clusters take each entry of `kind`.
    pub fn counts(&self, kind: ClusterPaletteKind) -> PaletteCounts {
        let mut out = PaletteCounts::default();
        for (_, row) in self.clusters() {
            match row[kind.slot()] {
                Some(e) => *out.entries.entry(e).or_default() += 1,
                None => out.unpainted += 1,
            }
        }
        out
    }

    /// The clusters that take no entry of `kind`.
    pub fn unpainted(&self, kind: ClusterPaletteKind) -> Vec<ClusterReference> {
        self.clusters().filter(|(_, row)| row[kind.slot()].is_none()).map(|(c, _)| c).collect()
    }

    /// Entry `index` of `kind` as the card names it.
    pub fn entry_name(&self, kind: ClusterPaletteKind, index: u32) -> String {
        match self.names[kind.slot()].get(index as usize).filter(|n| !n.is_empty()) {
            Some(name) => format!("{index}: {name}"),
            None => format!("{index}"),
        }
    }

    /// The table of `level`'s active BSPs.
    pub fn of(level: &Level) -> ClusterPaletteTable {
        let scenario = &*level.scenario;
        let game = scenario.game;
        let mut table = ClusterPaletteTable { game: Some(game), names: scenario_names(scenario), ..Default::default() };
        for b in &level.bsps {
            let own = &b.structure.parts.palettes;
            // Without a record the BSP's own rows, which also have Halo CE's
            // fog.
            let (stale, clusters) = match cluster_data_source(scenario, b.index) {
                Some(_) => {
                    let built = cluster_palettes(scenario, b.index, own);
                    (built.stale, built.clusters.iter().map(|e| row_of(game, e)).collect())
                }
                None => (false, own.rows.clone()),
            };
            for (names, stored) in table.names.iter_mut().zip(&own.names) {
                if names.is_empty() {
                    names.clone_from(stored);
                }
            }
            table.bsps.push(BspPaletteRows { bsp: b.index, stale, clusters });
        }
        table.notes = table.missing_entries();
        table
    }

    /// One note for each entry past the end of a palette whose names are
    /// known.
    fn missing_entries(&self) -> Vec<String> {
        let mut notes = Vec::new();
        for kind in ClusterPaletteKind::ALL {
            let known = self.names[kind.slot()].len();
            if known == 0 {
                continue;
            }
            for (entry, clusters) in self.counts(kind).entries.range(known as u32..) {
                notes.push(format!("{}: {clusters} clusters name entry {entry}, the palette has {known}", kind.label()));
            }
        }
        notes
    }
}

/// The entries' names of the scenario's palettes; a palette it does not have
/// is empty.
fn scenario_names(scenario: &ScenarioModel) -> [Vec<String>; PALETTE_SLOTS] {
    use ClusterPaletteKind::*;
    let file = |r: &TagReference| r.path.rsplit('\\').next().unwrap_or(&r.path).to_owned();
    // A row's label is its name; without one, or in Reach's and Halo 4's
    // atmosphere palette, it is the tag it names.
    let labeled = |name: &str, tag: Option<&TagReference>| if name.is_empty() { tag.map(file).unwrap_or_default() } else { name.to_owned() };
    let palettes = &scenario.cluster_palettes;
    let mut names: [Vec<String>; PALETTE_SLOTS] = Default::default();
    names[Weather.slot()] = palettes.weather.iter().map(|e| labeled(&e.name, e.particle_system.as_ref())).collect();
    names[Atmosphere.slot()] = palettes.atmosphere.iter().map(|e| e.tag.as_ref().map(file).or_else(|| e.name.clone()).unwrap_or_default()).collect();
    names[AtmosphericFog.slot()] = palettes.fog.iter().map(|r| r.as_ref().map(file).unwrap_or_default()).collect();
    names[CameraFx.slot()] = palettes.camera_fx.iter().map(|e| labeled(e.name.as_deref().unwrap_or_default(), e.tag.as_ref())).collect();
    let backgrounds = || scenario.acoustics.backgrounds.iter().map(|b| b.name.clone()).collect();
    match scenario.game {
        // One `acoustics palette` row holds both sounds from Halo 3 on.
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved => names[Acoustics.slot()] = backgrounds(),
        GameId::Halo2 => {
            names[BackgroundSound.slot()] = backgrounds();
            names[SoundEnvironment.slot()] = scenario.acoustics.environments.iter().map(|e| e.name.clone()).collect();
        }
        GameId::HaloCe | GameId::Halo5 | GameId::HaloCeSpeartest => {}
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(c: (f32, f32, f32)) -> ClusterBounds {
        ClusterBounds { x: (c.0 - 1.0, c.0 + 1.0), y: (c.1 - 1.0, c.1 + 1.0), z: (c.2 - 1.0, c.2 + 1.0) }
    }

    fn data(checksum: i32, centroids: &[(f32, f32, f32)], atmosphere: &[Option<u16>]) -> ScenarioClusterData {
        ScenarioClusterData {
            bsp_checksum: checksum,
            centroids: centroids.iter().map(|&(x, y, z)| RealPoint3d { x, y, z }).collect(),
            atmosphere: atmosphere.to_vec(),
            camera_fx: vec![Some(0); centroids.len()],
            ..Default::default()
        }
    }

    #[test]
    fn current_data_indexes_directly_and_stale_data_by_centroid() {
        let b = [bounds((0.0, 0.0, 0.0)), bounds((10.0, 0.0, 0.0))];
        // Centroids listed in the other order: direct indexing and nearest
        // centroid must disagree.
        let d = data(7, &[(10.0, 0.0, 0.0), (0.0, 0.0, 0.0)], &[Some(1), Some(2)]);
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo4] {
            let current = palettes_of_record(&d, game, 7, &b);
            assert!(!current.stale);
            assert_eq!(current.clusters.iter().map(|c| c.atmosphere).collect::<Vec<_>>(), [Some(1), Some(2)]);
            let stale = palettes_of_record(&d, game, 8, &b);
            assert!(stale.stale);
            assert_eq!(stale.clusters.iter().map(|c| c.atmosphere).collect::<Vec<_>>(), [Some(2), Some(1)]);
            assert_eq!(stale.clusters[0].camera_fx, Some(0));
        }
    }

    #[test]
    fn halo2_fog_and_weather_use_the_record_slots_staleness() {
        let b = [bounds((0.0, 0.0, 0.0)), bounds((10.0, 0.0, 0.0))];
        let mut d = data(7, &[(10.0, 0.0, 0.0), (0.0, 0.0, 0.0)], &[Some(1), Some(2)]);
        d.weather = vec![Some(3), Some(4)];
        let entries = |data: &ScenarioClusterData, drawn_checksum| {
            palettes_of_record(data, GameId::Halo2, drawn_checksum, &b).clusters.into_iter().map(|c| (c.atmosphere, c.weather)).collect::<Vec<_>>()
        };
        d.halo2_stale = Some(false);
        assert_eq!(entries(&d, 8), [(Some(1), Some(3)), (Some(2), Some(4))]);
        d.halo2_stale = Some(true);
        assert_eq!(entries(&d, 7), [(Some(2), Some(4)), (Some(1), Some(3))]);
    }

    #[test]
    fn short_blocks_and_open_bounds_give_none() {
        let b = [bounds((0.0, 0.0, 0.0)), ClusterBounds { x: (f32::MAX, f32::MAX), ..bounds((0.0, 0.0, 0.0)) }];
        // Fewer atmosphere entries than centroids: the rest is NONE.
        let d = data(1, &[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)], &[Some(3)]);
        let p = palettes_of_record(&d, GameId::Halo3, 2, &b);
        assert_eq!(p.clusters[0].atmosphere, Some(3));
        assert_eq!(p.clusters[1], ClusterPaletteEntry::default());
    }

    /// Halo 2 searches among all centroids: one past Halo 3's 1.8e19 bound and
    /// a cluster with open bounds both match.
    #[test]
    fn halo2_matches_every_centroid_and_every_cluster() {
        // Cluster 1's bounds hold `f32::MAX` but center on the origin.
        let b = [bounds((1.82e19, 0.0, 0.0)), ClusterBounds { x: (-f32::MAX, f32::MAX), ..bounds((0.0, 0.0, 0.0)) }];
        let d = data(1, &[(1.82e19, 0.0, 0.0), (5.0, 0.0, 0.0)], &[Some(3), Some(4)]);
        let h3 = palettes_of_record(&d, GameId::Halo3, 2, &b);
        assert_eq!(h3.clusters.iter().map(|c| c.source).collect::<Vec<_>>(), [Some(1), None]);
        let h2 = palettes_of_record(&d, GameId::Halo2, 2, &b);
        assert_eq!(h2.clusters.iter().map(|c| c.source).collect::<Vec<_>>(), [Some(0), Some(1)]);
        assert_eq!(h2.clusters[0].atmosphere, Some(3));
        // No centroids: every cluster NONE.
        assert!(palettes_of_record(&data(1, &[], &[]), GameId::Halo2, 1, &b).clusters.iter().all(|c| *c == ClusterPaletteEntry::default()));
    }

    /// The three sound selections pass through like the other three, so a
    /// painted cluster never reads as NONE; Halo 2's backgrounds are in the
    /// model's `acoustics`.
    #[test]
    fn sound_selections_pass_through() {
        let b = [bounds((0.0, 0.0, 0.0)), bounds((10.0, 0.0, 0.0))];
        let mut d = data(3, &[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)], &[]);
        d.acoustics = vec![Some(4), None];
        d.background_sounds = vec![Some(1), Some(2)];
        d.sound_environments = vec![None, Some(5)];
        let sounds = |p: ClusterPalettes| p.clusters.iter().map(|c| (c.acoustics, c.background_sound, c.sound_environment)).collect::<Vec<_>>();
        assert_eq!(sounds(palettes_of_record(&d, GameId::Halo3, 3, &b)), [(Some(4), Some(1), None), (None, Some(2), Some(5))]);
        assert_eq!(sounds(palettes_of_record(&d, GameId::Halo2, 3, &b)), [(None, Some(4), None), (None, None, Some(5))]);
        // A record's default fills the clusters that name none.
        d.default_acoustic_palette = Some(9);
        assert_eq!(sounds(palettes_of_record(&d, GameId::HaloReach, 3, &b)), [(Some(4), Some(1), None), (Some(9), Some(2), Some(5))]);
    }

    /// Records in another order than the BSPs, and one that names a BSP the
    /// scenario does not have.
    #[test]
    fn a_record_belongs_to_the_bsp_it_names() {
        let named = |path: &str, checksum| ScenarioClusterData { bsp: Some(TagReference { group: None, path: path.to_owned() }), ..data(checksum, &[], &[]) };
        let records = [named("map\\b", 2), named("MAP\\A", 1), named("other\\c", 3)];
        let source = |game, bsp: usize, path: &str| source_of(&records, game, bsp, Some(&TagReference { group: None, path: path.to_owned() })).map(|d| d.bsp_checksum);
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            assert_eq!(source(game, 0, "map\\a"), Some(1), "{game:?}");
            assert_eq!(source(game, 1, "map\\b"), Some(2), "{game:?}");
            assert_eq!(source(game, 2, "map\\c"), None, "{game:?}");
        }
        assert_eq!(source(GameId::HaloReach, 2, "map\\c"), Some(3));
        assert_eq!(source(GameId::Halo4, 3, "map\\d"), None);
    }

    #[test]
    fn halo1_collects_eight_polyhedra_and_halo2_all_in_reach() {
        let mut all: Vec<WeatherPolyhedron> = (0..10).map(|i| WeatherPolyhedron { center: [i as f32, 0.0, 0.0], radius: 1.0, planes: Vec::new() }).collect();
        all[0].center = [100.0, 0.0, 0.0];
        assert_eq!(weather_polyhedra_near(&all, GameId::HaloCe, [0.0; 3], 20.0), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(weather_polyhedra_near(&all, GameId::Halo2, [0.0; 3], 20.0), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(weather_polyhedra_near(&all, GameId::Halo2, [0.0; 3], 1.5), [1, 2]);
    }

    /// Halo 2's drop: the sphere counts, and a point on a plane is outside.
    #[test]
    fn a_drop_must_be_inside_the_sphere_and_past_every_plane() {
        // The half space z >= 1 of a sphere of radius 2 about the origin.
        let p = WeatherPolyhedron { center: [0.0; 3], radius: 2.0, planes: vec![[0.0, 0.0, 1.0, 1.0]] };
        assert!(p.contains([0.0, 0.0, 1.0]) && !p.contains_drop([0.0, 0.0, 1.0]));
        assert!(p.contains_drop([0.0, 0.0, 1.5]));
        assert!(p.contains([0.0, 0.0, 3.0]) && !p.contains_drop([0.0, 0.0, 3.0]));
    }

    #[test]
    fn entries_past_a_palette_are_noted_once_each() {
        let mut row: ClusterPaletteRow = [None; PALETTE_SLOTS];
        row[ClusterPaletteKind::Weather.slot()] = Some(2);
        row[ClusterPaletteKind::Acoustics.slot()] = Some(7);
        let mut table = ClusterPaletteTable { bsps: vec![BspPaletteRows { clusters: vec![row; 3], ..Default::default() }], ..Default::default() };
        // No names of a palette are known: nothing to compare with.
        assert!(table.missing_entries().is_empty());
        table.names[ClusterPaletteKind::Weather.slot()] = vec!["rain".to_owned(), "snow".to_owned()];
        assert_eq!(table.missing_entries(), ["Weather: 3 clusters name entry 2, the palette has 2"]);
    }
}
