//! What a level load reads of the parts of its scenario that it takes in once
//! for all its places, as one hash per part (no Ares counterpart).
//!
//! [`ScenarioModel::updated`](crate::scenario::scenario::ScenarioModel) loads
//! the level again only where a row's hash changed, so an edit of something
//! the load does not read (a palette entry's name, a value whose flag is off,
//! a palette row nothing uses, the letter case of a reference) costs no load.
//! A row hashes what the level's readers take of the model's part, and the
//! few fields the load reads from the scenario's tags itself. A reader that
//! starts to read another field needs it here.
//!
//! A row hashes what a value does, not how it is stored: a value counts only
//! where its flag is set, a reference by its name in any letter case.

use std::hash::{DefaultHasher, Hash, Hasher};

use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::TagReference;

use crate::ai::ai_flocks::FlockInstance;
use crate::game::game_rules::GameRules;
use crate::scenario::scenario::{LightPlacement, PlacementSource, ScenarioCubemap, ScenarioDecal, ScenarioModel, ScenarioParts};
use crate::scenario::scenario_fog_halo2::read_fog_palette;
use crate::scenario::scenario_layers::{Category, ScenarioLayers, reference};
use crate::scenario::scenario_settings::{ScenarioSettings, StructureDesign};
use crate::scenario::scenario_sky::ScenarioSky;
use crate::structures::structure_cluster_palettes::ScenarioPalettes;

/// How many [`DigestRow`]s there are.
const ROWS: usize = 9;

/// A part of the scenario the level reads once for all its places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DigestRow {
    Skies,
    Lights,
    Decals,
    Cubemaps,
    ClusterPalettes,
    Dumplings,
    DetailObjects,
    ChocolateMountain,
    Settings,
}

impl DigestRow {
    /// In the order a change is told by.
    pub const ALL: [Self; ROWS] = [
        Self::Skies,
        Self::Lights,
        Self::Decals,
        Self::Cubemaps,
        Self::ClusterPalettes,
        Self::Dumplings,
        Self::DetailObjects,
        Self::ChocolateMountain,
        Self::Settings,
    ];

    const fn at(self) -> usize {
        self as usize
    }

    /// The part a reload for it names.
    pub fn part(self) -> ScenarioParts {
        match self {
            Self::Skies => ScenarioParts::SKIES,
            Self::Lights => ScenarioParts::LIGHTS,
            Self::Decals => ScenarioParts::DECALS,
            Self::Cubemaps => ScenarioParts::CUBEMAPS,
            Self::ClusterPalettes | Self::Dumplings => ScenarioParts::CLUSTER_PALETTES,
            Self::DetailObjects => ScenarioParts::PALETTES,
            Self::ChocolateMountain => ScenarioParts::NONE,
            Self::Settings => ScenarioParts::SETTINGS,
        }
    }

    /// Why the level is loaded again.
    pub fn why(self) -> &'static str {
        match self {
            Self::Skies => "the skies changed",
            Self::Lights => "the light volumes changed",
            Self::Decals => "the decals changed",
            Self::Cubemaps => "the cube maps changed",
            Self::ClusterPalettes | Self::Dumplings => "a palette of the clusters changed",
            Self::DetailObjects => "the detail object palette changed",
            Self::ChocolateMountain => "the zone set's chocolate mountain changed",
            Self::Settings => "the scenario's own fields changed",
        }
    }
}

/// A part of the model as its reader gave it.
pub(crate) enum Part<'a> {
    Settings(&'a ScenarioSettings),
    Skies(&'a [ScenarioSky]),
    Lights(&'a [LightPlacement]),
    Decals(&'a [ScenarioDecal]),
    Cubemaps(&'a [ScenarioCubemap]),
    Palettes(&'a ScenarioPalettes),
    DetailObjects(&'a [Option<TagReference>]),
}

impl Part<'_> {
    fn row(&self) -> DigestRow {
        match self {
            Part::Settings(_) => DigestRow::Settings,
            Part::Skies(_) => DigestRow::Skies,
            Part::Lights(_) => DigestRow::Lights,
            Part::Decals(_) => DigestRow::Decals,
            Part::Cubemaps(_) => DigestRow::Cubemaps,
            Part::Palettes(_) => DigestRow::ClusterPalettes,
            Part::DetailObjects(_) => DigestRow::DetailObjects,
        }
    }

    fn hash(&self, game: GameId) -> u64 {
        let mut d = Digest::default();
        match self {
            Part::Settings(settings) => d.settings(settings),
            Part::Skies(skies) => d.skies(skies),
            Part::Lights(lights) => d.lights(lights),
            Part::Decals(decals) => d.decals(decals),
            Part::Cubemaps(cubemaps) => d.cubemaps(cubemaps),
            Part::Palettes(palettes) => d.palettes(game, palettes),
            // Only Halo CE's assembly reads the palette (`halo1_level_assembly`).
            Part::DetailObjects(references) => match game {
                GameId::HaloCe => {
                    d.count(references.len());
                    references.iter().for_each(|r| d.reference(r.as_ref()));
                }
                GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {}
            },
        }
        d.0.finish()
    }
}

/// A scenario's hashes, by [`DigestRow`]: of the model's parts, and of what
/// the load reads of the tags beside them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LevelDigest {
    parts: [u64; ROWS],
    tags: [u64; ROWS],
}

impl LevelDigest {
    /// The hashes of a model just read from `layers`, before any step of the
    /// level changed its parts (the attach pass works out the skies' BSPs).
    pub(crate) fn read(model: &ScenarioModel, layers: &ScenarioLayers) -> Self {
        let mut digest = Self::default();
        for part in [
            Part::Settings(&model.settings),
            Part::Skies(model.skies.as_slice()),
            Part::Lights(model.light_volumes.as_slice()),
            Part::Decals(model.decals.as_slice()),
            Part::Cubemaps(model.cubemaps.as_slice()),
            Part::Palettes(&model.cluster_palettes),
            Part::DetailObjects(model.detail_objects.as_slice()),
        ] {
            digest.note(model.game, &part);
        }
        digest.read_tags(layers, |_| true);
        digest
    }

    /// The hash of a part read again.
    pub(crate) fn note(&mut self, game: GameId, part: &Part<'_>) {
        self.parts[part.row().at()] = part.hash(game);
    }

    /// What the load reads of the tags themselves, again for the rows
    /// `again` names.
    pub(crate) fn read_tags(&mut self, layers: &ScenarioLayers, again: impl Fn(DigestRow) -> bool) {
        for row in DigestRow::ALL.into_iter().filter(|row| again(*row)) {
            let mut d = Digest::default();
            match row {
                DigestRow::ClusterPalettes => halo2_fog_palette(&mut d, layers),
                DigestRow::Decals => halo4_decal_extras(&mut d, layers),
                DigestRow::Dumplings => dumplings(&mut d, layers),
                DigestRow::ChocolateMountain => chocolate_mountains(&mut d, layers),
                DigestRow::Skies | DigestRow::Lights | DigestRow::Cubemaps | DigestRow::DetailObjects | DigestRow::Settings => {}
            }
            self.tags[row.at()] = d.0.finish();
        }
    }

    /// The first row that differs in `other`, another reading of the same
    /// scenario.
    pub fn change(&self, other: &Self) -> Option<DigestRow> {
        DigestRow::ALL.into_iter().find(|row| self.parts[row.at()] != other.parts[row.at()] || self.tags[row.at()] != other.tags[row.at()])
    }
}

/// Whether two readings of the flocks place the same boids. A flock's name
/// only labels it.
pub(crate) fn same_flocks(one: &[FlockInstance], other: &[FlockInstance]) -> bool {
    let hash = |flocks: &[FlockInstance]| {
        let mut d = Digest::default();
        d.count(flocks.len());
        for flock in flocks {
            d.text(&FlockInstance { name: String::new(), ..flock.clone() });
        }
        d.0.finish()
    };
    hash(one) == hash(other)
}

// ---------------------------------------------------------------------------
// What the load reads of the tags beside the model

/// Halo 2's `atmospheric fog palette`, whole, of the tag that holds the
/// clusters' data (`Halo2FogLevel::read`).
fn halo2_fog_palette(d: &mut Digest, layers: &ScenarioLayers) {
    match layers.game() {
        GameId::Halo2 => {
            let owner = layers.owner(Category::ClusterData, PlacementSource::Scenario);
            let palette = read_fog_palette(&owner.tag.root());
            d.count(palette.len());
            for mut entry in palette {
                // Only labels it.
                entry.name = None;
                entry.patchy.tag = entry.patchy.tag.map(folded);
                d.text(&entry);
            }
        }
        GameId::HaloCe | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {}
    }
}

/// What `structure_runtime_decals_halo4` reads of each decal beside the model:
/// its `flags` bit 0 (force planar) and `cull angle`.
fn halo4_decal_extras(d: &mut Digest, layers: &ScenarioLayers) {
    match layers.game() {
        GameId::Halo4 | GameId::Halo2Amp => {
            for layer in layers.sources(Category::Decals) {
                let decals = layer.tag.root().elements("decals");
                d.count(decals.len());
                for e in decals {
                    let force_planar = e.read_int_any("flags").unwrap_or(0) & 1 != 0;
                    d.0.write_u8(u8::from(force_planar));
                    d.reals(&[e.read_real("cull angle").unwrap_or(0.0)]);
                }
            }
        }
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 => {}
    }
}

/// The volumes `dumplings_load` reads of every layer that holds them: Reach's
/// atmosphere and weather ones, Halo 4's and Halo 2 Anniversary's atmosphere
/// ones, whose palette numbers move by the `atmosphere` rows of the layers
/// before. Their center and cull radius are worked out, not read.
fn dumplings(d: &mut Digest, layers: &ScenarioLayers) {
    let (blocks, moved): (&[(&str, &str)], bool) = match layers.game() {
        GameId::HaloReach => (&[("atmosphere dumplings", "atmosphere"), ("weather dumplings", "weather")], false),
        GameId::Halo4 | GameId::Halo2Amp => (&[("atmosphere dumplings", "atmosphere")], true),
        GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 => return,
    };
    for &(block, index) in blocks {
        for layer in layers.sources(Category::Dumplings) {
            let root = layer.tag.root();
            let volumes = root.elements(block);
            d.count(volumes.len());
            for e in volumes {
                e.index(index).hash(&mut d.0);
                let Some(volume) = e.field("dumpling").and_then(|f| f.as_struct()) else {
                    d.0.write_u8(0);
                    continue;
                };
                d.0.write_u8(1);
                for list in ["inner points", "outer points"] {
                    let points: Vec<RealPoint3d> = volume.elements(list).iter().map(|p| p.read_point3d("position")).collect();
                    d.count(points.len());
                    d.points(&points);
                }
                d.reals(&[volume.real("height"), volume.real("sink"), volume.real("inner value"), volume.real("outer value")]);
            }
            if moved {
                d.count(root.elements("atmosphere").len());
            }
        }
    }
}

/// Halo 3 and ODST: the mountain each zone set's `chocalate mountain override`
/// picks, as `level_mountain` reads it (Halo 3 Sapien `0x1407FFC90`). The
/// scenario's own mountain is a setting.
fn chocolate_mountains(d: &mut Digest, layers: &ScenarioLayers) {
    match layers.game() {
        GameId::Halo3 | GameId::Halo3Odst => {
            let root = layers.scenario().tag.root();
            let mountains = root.elements("chocalate mountains");
            let sets = root.elements("zone sets");
            d.count(sets.len());
            for set in sets {
                let picked = set.index("chocalate mountain override").and_then(|row| mountains.get(row));
                d.reference(picked.and_then(|row| reference(*row, "chocalate mountain")).as_ref());
            }
        }
        GameId::HaloCe | GameId::Halo2 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {}
    }
}

// ---------------------------------------------------------------------------
// What the level reads of the model's parts

impl Digest {
    /// Every field: the settings hold only what a level reads.
    fn settings(&mut self, settings: &ScenarioSettings) {
        let ScenarioSettings {
            map_type,
            map_id,
            local_north,
            flags,
            structure_seams,
            lightmap,
            global_lighting,
            performance_throttles,
            atmosphere,
            atmosphere_globals,
            camera_effects,
            area_screen_effect,
            ssao,
            chocolate_mountain,
            vision_mode,
            effect_hacks,
            structure_designs,
            largest_decal_memory_kb,
            decal_depth_bias_override,
            sandbox_origin,
            player_profiles,
            interpolators,
        } = settings;
        self.text(map_type);
        map_id.hash(&mut self.0);
        self.reals(&[*local_north, *decal_depth_bias_override]);
        self.reals(sandbox_origin);
        self.text(flags);
        let references = [
            structure_seams,
            lightmap,
            global_lighting,
            performance_throttles,
            atmosphere,
            atmosphere_globals,
            camera_effects,
            area_screen_effect,
            ssao,
            chocolate_mountain,
            vision_mode,
            &effect_hacks[0],
            &effect_hacks[1],
        ];
        for reference in references {
            self.reference(reference.as_ref());
        }
        self.count(structure_designs.len());
        for StructureDesign { tag, bsp } in structure_designs {
            self.reference(Some(tag));
            bsp.hash(&mut self.0);
        }
        largest_decal_memory_kb.hash(&mut self.0);
        self.text(player_profiles);
        self.count(interpolators.len());
        for (name, value) in interpolators {
            name.hash(&mut self.0);
            self.reals(&[*value]);
        }
    }

    /// Each sky's tag, name, stored BSPs and cloud texture; the cloud's
    /// scale, speed and direction are the first sky's alone (Reach
    /// 0x140B1D450, `lighting_interface_reach::gel`).
    fn skies(&mut self, skies: &[ScenarioSky]) {
        self.count(skies.len());
        for sky in skies {
            self.reference(sky.sky.as_ref());
            sky.name.hash(&mut self.0);
            sky.active_on_bsps.hash(&mut self.0);
            self.reference(sky.cloud.as_ref().and_then(|cloud| cloud.texture.as_ref()));
        }
        if let Some(cloud) = skies.first().and_then(|sky| sky.cloud.as_ref()) {
            self.reals(&[cloud.scale, cloud.speed, cloud.direction]);
        }
    }

    /// The shape of `custom geometry` is read only where the flag is set
    /// (`with_custom_geometry`, `custom_shape`).
    fn lights(&mut self, lights: &[LightPlacement]) {
        self.count(lights.len());
        for light in lights {
            self.reference(light.definition.as_ref());
            light.name.hash(&mut self.0);
            self.points(&[light.position]);
            self.reals(&[light.rotation.yaw, light.rotation.pitch, light.rotation.roll]);
            self.text(&light.flags);
            self.text(&light.device);
            let data = &light.data;
            for flag in [data.custom_geometry, data.cinematic_only, data.lightmap_only] {
                self.0.write_u8(u8::from(flag));
            }
            self.reals(&data.target);
            if data.custom_geometry {
                self.0.write_u8(u8::from(data.frustum));
                self.reals(&[data.width, data.height_scale, data.field_of_view, data.falloff_distance, data.cutoff_distance]);
            }
        }
    }

    /// The palette is read through the decals that name its rows.
    fn decals(&mut self, decals: &[ScenarioDecal]) {
        self.count(decals.len());
        for decal in decals {
            self.reference(decal.definition.as_ref());
            self.points(&[decal.position]);
            match &decal.rotation {
                Some(q) => self.reals(&[1.0, q.i, q.j, q.k, q.w]),
                None => self.0.write_u8(0),
            }
            decal.yaw_pitch.hash(&mut self.0);
            self.reals(&[decal.scale.0, decal.scale.1]);
            decal.manual_bsps.hash(&mut self.0);
        }
    }

    /// A cube map's name only labels it.
    fn cubemaps(&mut self, cubemaps: &[ScenarioCubemap]) {
        self.count(cubemaps.len());
        for cubemap in cubemaps {
            self.points(&[cubemap.position]);
            self.count(cubemap.reference_points.len());
            self.points(&cubemap.reference_points);
            cubemap.manual_bsps.hash(&mut self.0);
        }
    }

    /// An entry's name only labels it (the cluster cards read it from the
    /// model). A camera effect's override is read only where its flag is set,
    /// and the bloom ones only where the game reads them
    /// (`camera_fx_settings::choose_values`, `PaletteOverride::from`).
    fn palettes(&mut self, game: GameId, palettes: &ScenarioPalettes) {
        self.count(palettes.atmosphere.len());
        for entry in &palettes.atmosphere {
            entry.setting.hash(&mut self.0);
            self.reference(entry.tag.as_ref());
        }
        let bloom = GameRules::of(Some(game)).exposure.camera_fx.bloom_override;
        self.count(palettes.camera_fx.len());
        for row in &palettes.camera_fx {
            self.reference(row.tag.as_ref());
            let inherent = bloom && row.override_inherent_bloom;
            let intensity = bloom && (row.override_inherent_bloom || row.override_bloom_intensity);
            for flag in [row.force_exposure, row.force_auto_exposure, row.override_exposure_bounds, inherent, intensity] {
                self.0.write_u8(u8::from(flag));
            }
            if row.force_exposure || row.force_auto_exposure {
                self.reals(&[row.forced_exposure]);
            }
            if row.override_exposure_bounds {
                self.reals(&[row.exposure_bounds.0, row.exposure_bounds.1]);
            }
            if inherent {
                self.reals(&[row.inherent_bloom]);
            }
            if intensity {
                self.reals(&[row.bloom_intensity]);
            }
        }
        self.count(palettes.weather.len());
        for entry in &palettes.weather {
            self.reference(entry.particle_system.as_ref());
            self.reference(entry.wind.as_ref());
            self.reals(&entry.wind_direction);
            self.reals(&[entry.wind_magnitude]);
        }
        for references in [&palettes.fog, &palettes.planar_fog] {
            self.count(references.len());
            references.iter().for_each(|r| self.reference(r.as_ref()));
        }
    }
}

// ---------------------------------------------------------------------------
// Hashing

#[derive(Default)]
struct Digest(DefaultHasher);

impl Digest {
    fn count(&mut self, count: usize) {
        self.0.write_usize(count);
    }

    fn reals(&mut self, values: &[f32]) {
        for &value in values {
            // Either zero is the same number.
            self.0.write_u32(if value == 0.0 { 0 } else { value.to_bits() });
        }
    }

    fn points(&mut self, points: &[RealPoint3d]) {
        for p in points {
            self.reals(&[p.x, p.y, p.z]);
        }
    }

    /// References compare as the tag systems compare names: in any case. An
    /// empty one is none.
    fn reference(&mut self, reference: Option<&TagReference>) {
        match reference.filter(|r| !r.path.is_empty()) {
            Some(r) => {
                self.0.write_u8(1);
                r.group.hash(&mut self.0);
                r.path.to_ascii_lowercase().hash(&mut self.0);
            }
            None => self.0.write_u8(0),
        }
    }

    /// A reader's own value, by its debug text.
    fn text(&mut self, value: &impl std::fmt::Debug) {
        format!("{value:?}").hash(&mut self.0);
    }
}

fn folded(mut reference: TagReference) -> TagReference {
    reference.path.make_ascii_lowercase();
    reference
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_cluster_palettes::CameraFxRow;

    fn row() -> CameraFxRow {
        CameraFxRow {
            name: None,
            tag: None,
            force_exposure: false,
            force_auto_exposure: false,
            override_exposure_bounds: false,
            override_inherent_bloom: false,
            override_bloom_intensity: false,
            forced_exposure: 0.0,
            exposure_bounds: (0.0, 0.0),
            inherent_bloom: 0.0,
            bloom_intensity: 0.0,
        }
    }

    fn hash(game: GameId, rows: Vec<CameraFxRow>) -> u64 {
        Part::Palettes(&ScenarioPalettes { camera_fx: rows, ..ScenarioPalettes::default() }).hash(game)
    }

    /// The bloom of a camera effect counts where its flag is set, and ODST
    /// reads neither bloom override (`ExposureRules::ODST`).
    #[test]
    fn a_camera_effect_counts_what_its_flags_and_game_read() {
        let base = hash(GameId::Halo3, vec![row()]);
        assert_eq!(hash(GameId::Halo3, vec![CameraFxRow { bloom_intensity: 2.0, name: Some("a".into()), ..row() }]), base);
        assert_ne!(hash(GameId::Halo3, vec![CameraFxRow { bloom_intensity: 2.0, override_bloom_intensity: true, ..row() }]), base);
        assert_ne!(hash(GameId::Halo3, vec![CameraFxRow { override_inherent_bloom: true, ..row() }]), base);
        let odst = hash(GameId::Halo3Odst, vec![row()]);
        assert_eq!(hash(GameId::Halo3Odst, vec![CameraFxRow { override_inherent_bloom: true, inherent_bloom: 3.0, ..row() }]), odst);
    }

    /// A reference in another letter case, or an empty one, reads the same.
    #[test]
    fn a_reference_reads_in_any_letter_case() {
        let named = |path: &str| ScenarioSettings { camera_effects: Some(TagReference { group: Some(1), path: path.into() }), ..ScenarioSettings::default() };
        let hash = |settings: &ScenarioSettings| Part::Settings(settings).hash(GameId::Halo3);
        assert_eq!(hash(&named(r"levels\Sky")), hash(&named(r"LEVELS\sky")));
        assert_ne!(hash(&named(r"levels\sky")), hash(&named(r"levels\other")));
        assert_eq!(hash(&named("")), hash(&ScenarioSettings::default()));
    }
}
