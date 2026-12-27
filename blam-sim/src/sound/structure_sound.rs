//! What sound takes from the tags a level is made of, read while they are
//! open and kept with the level's own forms:
//!
//! - [`StructureSound`]: one `scenario_structure_bsp`'s palettes, cluster
//!   rows, fogs, distances and instance registration;
//! - [`ScenarioAcoustics`]: the scenario's, its layers joined as the game
//!   joins them;
//! - [`SoundPlacement`]: a placed sound scenery's volume and distances;
//! - [`RoomDefinition`]: one `sound_environment` tag.
//!
//! [`EnvironmentPlan`](crate::sound::sound_environment_definitions::EnvironmentPlan)
//! joins them for the active BSPs and reads no field itself.
//!
//! **Palettes, per game** (definitions `*_mcc/scenario`,
//! `scenario_structure_bsp`):
//!
//! - Halo CE: each BSP's own `background sound palette` and `sound
//!   environment palette`, selected by its clusters' `background sound` and
//!   `sound environment` (CE `0x4B4A30`: cluster +4 to BSP +508, cluster +6
//!   to BSP +520).
//! - Halo 2: the same two palettes of the scenario (of its cluster data
//!   resource where it names one) with the labels of `cluster data`; the
//!   loose BSP's first background is NONE (h2-camera.md).
//! - Halo 3 on: the `acoustics palette`; one row holds the background
//!   (`ambience`) and the room (`reverb`), so the two lists are parallel. H3
//!   MCC `0x1405088C0` reads 84-byte rows (background reference index +40,
//!   inside +56); ODST `0x1404B5200` 88-byte rows. Halo 3's and ODST's `OLD
//!   background sound palette` / `sound environment palette` are not read:
//!   the listener path reads the acoustics palette.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::tag_files::tag_groups::TagReferenceAt;
use blam_tags_definitions::runtime::TagReference;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::{Category, LayerKind, OpenLayer, ScenarioLayers};
use crate::scenario::scenario_level_assembly_halo1::{Halo1ClusterFog, Halo1FogPlane};
use crate::sound::game_sound_spatialization::PlacementOverride;
use crate::sound::sound_classes::Halo3MultiplayerMix;
use crate::sound::sound_commands::RoomParams;
use crate::sound::sound_definitions::DistanceEnvelope;
use crate::sound::sound_environment_definitions::{
    AcousticLocation, BackgroundSound, CeBspFog, CeFog, CeSoundEnvironment, ClusterPalettes, EnvironmentEntry, FilterPair, SectorVolume, TransitionGate, WwiseAux, ce_fraction_to_db, rebase, reverb_value,
    transition_ms,
};
use crate::sound::sound_media::wwise_short_id;
use crate::sound::sound_obstruction::{AudibilityRow, H2ClusterDistances, InstanceIndex, InstanceRegistrationTags, RegistrationInstance, SuperNodeParent};
use crate::sound::sound_rules::SoundRules;
use crate::sound::sound_scenery::SoundVolume;
use crate::structures::structure_parts::StructurePartContext;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};

// ---------------------------------------------------------------------------
// One structure BSP

/// What sound needs of one `scenario_structure_bsp` beside its collision,
/// portals and PVS: `StructureParts::sound`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StructureSound {
    pub cluster_count: usize,
    /// The BSP's own palettes: Halo CE's and Halo 2's `background sound
    /// palette` and `sound environment palette`; from Halo 3 on the
    /// `acoustics palette`, one row of which fills both. From Halo 2 on the
    /// scenario's count, and these only for a BSP it has no record of.
    pub backgrounds: Vec<BackgroundSound>,
    pub environments: Vec<EnvironmentEntry>,
    /// Halo 3 on, as [`ScenarioAcoustics::types`].
    pub types: Vec<Option<u8>>,
    /// Per cluster, the stored rows: `(background, environment)`.
    pub clusters: Vec<ClusterPalettes>,
    /// Halo CE. `bsp` is 0: a BSP tag does not know its place in the
    /// scenario. The regions index [`Self::fogs`].
    pub fog: Option<CeBspFog>,
    /// Halo CE: the fogs the `fog palette` names, each once, by path alone.
    /// What the fog tag says is read by the plan.
    pub fogs: Vec<CeFog>,
    /// Halo CE: `sound PAS data` (`structure_bsp_cluster_encoded_sound_data`,
    /// BSP +532 in `haloce_mcc_tag_test` `0x891490`), whatever its length.
    pub sound_pas: Option<Arc<[u8]>>,
    /// Halo 2: `audibility[0]`'s cluster distances, else the `sound PAS
    /// data` of an old BSP. `None`: it has neither.
    pub distances: Option<Arc<H2ClusterDistances>>,
    /// Halo 2: `audibility[0]`'s `encoded door pas`.
    pub door_pas: Option<EncodedDoorPas>,
    /// Halo 3 on: `acoustics sound cluster index` per cluster, -1 for none.
    pub sound_clusters: Vec<i32>,
    /// Halo 3, ODST: `audibility[0]`, with clusters for rooms.
    pub audibility: Option<Arc<AudibilityRow>>,
    /// Reach: the kd membership, or what is needed to build it.
    pub instances: Option<ReachInstanceMembership>,
    /// The BSP's own sectors and transitions. No game's layout has them:
    /// they are the scenario's.
    pub sectors: Vec<SectorVolume>,
    pub transitions: Vec<TransitionGate>,
    /// Halo 2 on, per cluster portal: `no one can hear through this`. The
    /// other flags are in the portal graph.
    pub silent_portals: Vec<bool>,
}

/// Halo 2's `encoded door pas`: rows `2d` and `2d + 1` for door portal `d`,
/// each one bit per cluster. Not checked against the BSP's portals here.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedDoorPas {
    pub door_portals: u32,
    pub words: Arc<[u32]>,
}

/// Which instances a Reach cluster holds for the wide obstruction mask.
#[derive(Debug, Clone, PartialEq)]
pub enum ReachInstanceMembership {
    /// The saved `instance kd hierarchy`.
    Stored(Arc<InstanceIndex>),
    /// It has no nodes, as in every loose kit BSP (Sword Base saves 1,795
    /// placements and empty hash and node blocks): the game builds the index
    /// when it loads the BSP (`reach_tag_test` `0x140141E80` from
    /// `0x14008B1E0` / `0x14008B230`), and these are its inputs.
    Registration(Arc<InstanceRegistrationTags>),
}

impl StructureSound {
    /// Called while the BSP is open. Asks for no other tag; a field that
    /// cannot be read is one line in `cx.notes` and its default.
    pub fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        let clusters = root.elements("clusters");
        let mut out = StructureSound { cluster_count: clusters.len(), ..Default::default() };
        match cx.game {
            GameId::HaloCe => {
                out.read_classic(root, &clusters);
                out.read_fogs(root, &clusters);
                out.sound_pas = root.field("sound PAS data").and_then(|f| f.as_data()).map(Arc::from);
                // Its portals' one flag is the AI's.
                return out;
            }
            GameId::Halo2 => {
                out.read_classic(root, &clusters);
                // A BSP with neither source is noted where the distances are
                // used.
                out.distances = H2ClusterDistances::read(root).ok().map(Arc::new);
                out.door_pas = root.elements("audibility").first().map(|row| EncodedDoorPas {
                    door_portals: u32::try_from(row.int("door portal count")).unwrap_or(0),
                    words: row.elements("encoded door pas").iter().map(|e| e.int("encoded data") as u32).collect(),
                });
            }
            GameId::Halo3 | GameId::Halo3Odst => {
                out.read_acoustics(root, &clusters, cx);
                out.audibility = root.elements("audibility").first().map(|row| Arc::new(AudibilityRow::read(row)));
            }
            GameId::HaloReach => {
                out.read_acoustics(root, &clusters, cx);
                out.instances = Some(instance_membership(root));
            }
            GameId::Halo4 | GameId::Halo2Amp => out.read_acoustics(root, &clusters, cx),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return out,
        }
        out.silent_portals = root.elements("cluster portals").iter().map(|p| p.has_flag("flags", "no one can hear through this")).collect();
        out
    }

    /// Halo CE, Halo 2: two palettes, a label into each.
    fn read_classic(&mut self, root: &TagStruct<'_>, clusters: &[TagStruct<'_>]) {
        self.backgrounds = root.elements("background sound palette").iter().map(classic_background).collect();
        self.environments = root.elements("sound environment palette").iter().map(classic_environment).collect();
        self.clusters = clusters.iter().map(|c| (index16(c, "background sound"), index16(c, "sound environment"))).collect();
    }

    /// Halo 3 on: one palette, one label.
    fn read_acoustics(&mut self, root: &TagStruct<'_>, clusters: &[TagStruct<'_>], cx: &StructurePartContext<'_>) {
        let mut palette = AcousticsPalette::default();
        palette.append(&root.elements("acoustics palette"), &|note| cx.notes.note(note));
        (self.backgrounds, self.environments, self.types) = (palette.backgrounds, palette.environments, palette.types);
        self.clusters = clusters
            .iter()
            .map(|c| {
                let label = index16(c, "acoustics");
                (label, label)
            })
            .collect();
        self.sound_clusters = clusters.iter().map(|c| c.int_or("acoustics sound cluster index", -1) as i32).collect();
    }

    /// Halo CE's fog tables: `clusters[].fog`, `fog planes`, `fog regions`
    /// through `fog palette`.
    fn read_fogs(&mut self, root: &TagStruct<'_>, clusters: &[TagStruct<'_>]) {
        let fogs = &mut self.fogs;
        let palette: Vec<Option<usize>> = root
            .elements("fog palette")
            .iter()
            .map(|e| {
                let path = e.reference("fog")?.name;
                if let Some(known) = fogs.iter().position(|f| f.path.eq_ignore_ascii_case(path)) {
                    return Some(known);
                }
                fogs.push(CeFog { path: path.to_owned(), ..Default::default() });
                Some(fogs.len() - 1)
            })
            .collect();
        self.fog = Some(CeBspFog {
            bsp: 0,
            clusters: clusters.iter().map(|c| Halo1ClusterFog::from_stored(i16::try_from(c.int_or("fog", -1)).unwrap_or(-1))).collect(),
            planes: root
                .elements("fog planes")
                .iter()
                .map(|e| {
                    let p = e.read_plane3d("plane");
                    Halo1FogPlane { front_region: index16(e, "front region"), plane: [p.i, p.j, p.k, p.d] }
                })
                .collect(),
            regions: root.elements("fog regions").iter().map(|e| palette.get(e.index("fog palette")?).copied().flatten()).collect(),
        });
    }
}

/// Reach: the saved hierarchy's registration, else what building one takes.
fn instance_membership(root: &TagStruct<'_>) -> ReachInstanceMembership {
    if let Some(kd) = root.field("instance kd hierarchy").and_then(|f| f.as_struct()) {
        let nodes: Vec<(i32, Vec<u16>)> = kd
            .elements("nodes")
            .iter()
            .map(|n| {
                let placements = n.elements("collidable headers").iter().filter_map(|h| u16::try_from(h.int_or("instance index", -1)).ok()).collect();
                (n.int_or("cluster index", -1) as i32, placements)
            })
            .collect();
        if !nodes.is_empty() {
            return ReachInstanceMembership::Stored(Arc::new(InstanceIndex::from_kd_nodes(&nodes, kd.elements("hash data").len())));
        }
    }
    ReachInstanceMembership::Registration(Arc::new(InstanceRegistrationTags {
        parents: root
            .elements("super node parent mappings")
            .iter()
            .map(|m| SuperNodeParent {
                parent_super_node: i16::try_from(m.int_or("parent_super_node_index", -1)).unwrap_or(-1),
                parent_internal_node: i8::try_from(m.int_or("parent_internal_node_index", -1)).unwrap_or(-1),
                above: m.has_flag("flags", "above"),
                // A long: its bits as stored.
                traversal_geometry_mask: m.int("has_traversal_geometry_mask") as u32,
                first_traversal_geometry: i16::try_from(m.int_or("first_traversal_geometry_index", -1)).unwrap_or(-1),
            })
            .collect(),
        recursable_masks: root.elements("super node recursable_masks").iter().map(|m| m.int("mask") as u16).collect(),
        traversal_portals: root
            .elements("structure_super_node_traversal_geometry_block")
            .iter()
            .map(|g| g.elements("portal_indices").iter().filter_map(|i| u16::try_from(i.int_or("index", -1)).ok()).collect())
            .collect(),
        instances: root.elements("instanced geometry instances").iter().map(registration_instance).collect(),
    }))
}

fn registration_instance(r: &TagStruct<'_>) -> RegistrationInstance {
    let axis = |axis: char| [r.real(&format!("bounds {axis}0")), r.real(&format!("bounds {axis}1"))];
    RegistrationInstance {
        bounds: ['x', 'y', 'z'].map(axis),
        center: r.read_point3d("world bounding sphere center").to_array(),
        radius: r.real("world bounding sphere radius"),
        // Longs: their bits as stored.
        seam_bits: std::array::from_fn(|k| r.int(&format!("seam bit vector {k}")) as u32),
        render_only: r.has_flag("flags", "render only"),
        does_not_block_aoe: r.has_flag("flags", "does not block aoe damage"),
        pathfinding_none: r.option("pathfinding policy") == "none",
    }
}

// ---------------------------------------------------------------------------
// The scenario

/// The scenario's, with `scenario_cluster_data_resource` and
/// `scenario_sound_scenery_resource` laid over it. Halo 2 on.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScenarioAcoustics {
    /// Halo 2's `background sound palette` and `sound environment palette`;
    /// from Halo 3 on the `acoustics palette`, one row of which fills both.
    pub backgrounds: Vec<BackgroundSound>,
    pub environments: Vec<EnvironmentEntry>,
    /// Halo 3 on, per palette row: its `reverb`'s `type`, `outside` 0 and
    /// `inside` 1.
    pub types: Vec<Option<u8>>,
    /// Reach, Halo 4, H2A, in block order; their palette indices are into
    /// the lists above.
    pub sectors: Vec<SectorVolume>,
    /// Reach, Halo 4, H2A, in block order, as the tag has them: Halo 4 and
    /// H2A sample both sides again when a level is loaded
    /// ([`EnvironmentPlan::read`](crate::sound::sound_environment_definitions::EnvironmentPlan::read)).
    pub transitions: Vec<TransitionGate>,
    /// Halo 2: per `cluster data` row its BSP and labels, in the order of
    /// `ScenarioModel::cluster_data`.
    pub cluster_data: Vec<(TagReference, Vec<ClusterPalettes>)>,
    /// Halo 3 on: per zone set its audibility row and portal maps.
    pub zone_sets: Vec<Arc<ZoneSetAudibility>>,
    /// Halo 4, H2A: the soundbanks the scenario names, in the order the
    /// loader asks for them.
    pub sound_banks: Vec<ScenarioSoundBank>,
    /// Halo 3: the multiplayer mix, when the scenario is one.
    pub multiplayer_mix: Option<Arc<Halo3MultiplayerMix>>,
    /// Reach: `rain` of each `weather palette` row, in block order. Empty
    /// elsewhere: Halo 4 and H2A draw no rain.
    pub rain: Vec<Option<TagReference>>,
}

/// One zone set's saved rooms and doors.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneSetAudibility {
    /// The `zone set audibility` element its `audibility index` names; one
    /// without rooms when none is saved.
    pub row: AudibilityRow,
    /// Per scenario BSP, its game portals' physical portals: `game portal to
    /// portal map`, which Reach continues in `occluding portal to portal
    /// map` (`0x140459D30`). Read through the zone set's `pvs index`
    /// (h3-audibility.md: Sapien `0x1406EB510`), so they are there without a
    /// saved row too.
    pub portal_maps: Vec<(BspIndex, Arc<[i16]>)>,
}

/// One `soundbank` a scenario names: the four `Scenario sound bank` slots
/// in order, then each zone set's `cinematic soundbank`
/// (mission-recovery.md, h2amp-mount.md, map-loading.md).
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioSoundBank {
    /// Its `Sound bank list`; the loader picks one. Empty when the tag could
    /// not be read or lists none.
    pub names: Vec<Arc<str>>,
    /// The zone sets that ask for it, one bit each; all for a slot of the
    /// scenario.
    pub zone_sets: u64,
    /// The scenario's `type` is `multiplayer`, so the globals' multiplayer
    /// bank is wanted in place of the campaign's. The same in every row; a
    /// multiplayer scenario that names no bank has one row without names.
    pub multiplayer: bool,
}

/// The maxima of Halo 4's and H2A's merged blocks: `ScenarioTagMerger`
/// (`0x1401B2440`) leaves out the elements past them.
const MOST_ACOUSTICS: usize = 128;
const MOST_SECTORS: usize = 300;
const MOST_TRANSITIONS: usize = 300;

impl ScenarioAcoustics {
    /// Called while the layers are open. `tags`: the multiplayer mix reads
    /// the globals and two units, Halo 4 and H2A the soundbanks' lists of
    /// names.
    pub fn read(layers: &ScenarioLayers, tags: &Tags) -> Self {
        let mut out = ScenarioAcoustics::default();
        let scenario = &layers.scenario().tag;
        match layers.game() {
            GameId::Halo2 => out.read_halo2(layers),
            GameId::Halo3 => {
                out.read_owned_palette(layers, tags);
                out.multiplayer_mix = Halo3MultiplayerMix::read(tags, scenario.key().name.as_str()).map(Arc::new);
            }
            GameId::Halo3Odst => {
                out.read_owned_palette(layers, tags);
            }
            GameId::HaloReach => {
                let owner = out.read_owned_palette(layers, tags);
                out.read_reach_volumes(layers, owner);
                out.rain = owner.map_or_else(Vec::new, |owner| owner.tag.root().elements("weather palette").iter().map(|e| e.reference("rain").map(tag_reference)).collect());
            }
            GameId::Halo4 | GameId::Halo2Amp => {
                out.read_children(layers, tags);
                out.sound_banks = sound_banks(&scenario.root(), tags);
            }
            GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {}
        }
        if SoundRules::of(layers.game()).room_propagation {
            out.zone_sets = zone_sets(&scenario.root());
        }
        out
    }

    /// Halo 2: the palettes and cluster records of the layer that owns the
    /// cluster data.
    fn read_halo2(&mut self, layers: &ScenarioLayers) {
        let Some(owner) = layers.sources(Category::ClusterData).next() else { return };
        let root = owner.tag.root();
        self.backgrounds = root.elements("background sound palette").iter().map(classic_background).collect();
        self.environments = root.elements("sound environment palette").iter().map(classic_environment).collect();
        // The scenario and the resource name the block differently; a tag has
        // one of the two.
        let records = ["scenario cluster data", "cluster data"].into_iter().flat_map(|block| root.elements(block));
        self.cluster_data = records
            .map(|record| {
                let labels = |block: &str| record.elements(block).iter().map(|e| index16(e, "type")).collect::<Vec<_>>();
                let (backgrounds, environments) = (labels("background sounds"), labels("sound environments"));
                let at = |list: &[Option<u16>], i: usize| list.get(i).copied().flatten();
                let clusters = (0..backgrounds.len().max(environments.len())).map(|i| (at(&backgrounds, i), at(&environments, i))).collect();
                (record.reference("bsp").map(tag_reference).unwrap_or_default(), clusters)
            })
            .collect();
    }

    /// Halo 3, ODST, Reach: the palette of the layer that owns the cluster
    /// data, which is given back. A resource replaces the scenario's.
    fn read_owned_palette<'l>(&mut self, layers: &'l ScenarioLayers, tags: &Tags) -> Option<&'l OpenLayer> {
        let owner = primary(layers, Category::ClusterData)?;
        self.append_palette(&owner.tag.root().elements("acoustics palette"), tags);
        Some(owner)
    }

    /// Reach: the sectors and transitions of the sound scenery resource when
    /// it has the blocks, else the scenario's own. The indices name that
    /// tag's own palette; without a sound scenery resource the scenario's
    /// volumes stand as they are, since the cluster data resource replaces
    /// the palette (resource field type 1) and remaps nothing.
    fn read_reach_volumes(&mut self, layers: &ScenarioLayers, palette: Option<&OpenLayer>) {
        let Some(owner) = primary(layers, Category::SoundScenery) else { return };
        let root = owner.tag.root();
        let count = self.backgrounds.len();
        if owner.kind == LayerKind::Resource && root.field("acoustic transitions").and_then(|f| f.as_block()).is_some() {
            let scenario = palette.map_or_else(Vec::new, |palette| palette.tag.root().elements("acoustics palette"));
            let map = map_palette(&root.elements("acoustics palette"), &scenario);
            self.append_volumes(&root.elements("acoustic sectors"), &root.elements("acoustic transitions"), &map);
        } else {
            let root = layers.scenario().tag.root();
            self.append_volumes(&root.elements("acoustic sectors"), &root.elements("acoustic transitions"), &identity(0, count));
        }
    }

    /// Halo 4, H2A: the scenario, then each child in pre-order, every block
    /// appended and its indices moved by what was there before
    /// (`ScenarioTagMerger::Merge` `0x1401B2440`), as the cluster labels
    /// are. A transition's BSP index stays in the root's space: a child has
    /// no BSP block to map it through.
    fn read_children(&mut self, layers: &ScenarioLayers, tags: &Tags) {
        for layer in layers.all() {
            let root = layer.tag.root();
            let fitting = |block: &str, have: usize, most: usize| {
                let mut rows = root.elements(block);
                let room = most.saturating_sub(have);
                if rows.len() > room {
                    tags.note(format!("{}: {} rows of `{block}` are past the merged block's {most} and left out", layer.tag.key().name.as_str(), rows.len() - room));
                    rows.truncate(room);
                }
                rows
            };
            let base = self.backgrounds.len();
            let palette = fitting("acoustics palette", base, MOST_ACOUSTICS);
            let sectors = fitting("acoustic sectors", self.sectors.len(), MOST_SECTORS);
            let transitions = fitting("acoustic transitions", self.transitions.len(), MOST_TRANSITIONS);
            self.append_palette(&palette, tags);
            self.append_volumes(&sectors, &transitions, &identity(base, palette.len()));
        }
    }

    fn append_palette(&mut self, rows: &[TagStruct<'_>], tags: &Tags) {
        let mut palette = AcousticsPalette::default();
        palette.append(rows, &|note| tags.note(note));
        self.backgrounds.extend(palette.backgrounds);
        self.environments.extend(palette.environments);
        self.types.extend(palette.types);
    }

    /// One tag's sectors and transitions, its palette index `i` being row
    /// `palette[i]` here.
    fn append_volumes(&mut self, sectors: &[TagStruct<'_>], transitions: &[TagStruct<'_>], palette: &[Option<u16>]) {
        let base = self.sectors.len();
        self.sectors.extend(sectors.iter().map(|e| read_sector(e, palette)));
        self.transitions.extend(transitions.iter().map(|e| read_transition(e, palette, base, sectors.len())));
    }
}

/// The layer that owns `category`, not one of its layers for one BSP.
/// `None`: the resource the scenario names could not be read.
fn primary(layers: &ScenarioLayers, category: Category) -> Option<&OpenLayer> {
    layers.sources(category).find(|layer| !matches!(layer.kind, LayerKind::BspLayer(_)))
}

/// Per zone set of `scenario`, its saved audibility and portal maps.
fn zone_sets(scenario: &TagStruct<'_>) -> Vec<Arc<ZoneSetAudibility>> {
    let audibility = scenario.elements("zone set audibility");
    let pvs = scenario.elements("zone set pvs");
    let portal_maps = |pvs: &TagStruct<'_>| {
        let of_bsp = |map: &TagStruct<'_>| {
            let portals = ["game portal to portal map", "occluding portal to portal map"].into_iter().flat_map(|block| map.elements(block));
            portals.map(|e| i16::try_from(e.int_or("portal index", -1)).unwrap_or(-1)).collect::<Arc<[i16]>>()
        };
        let maps = pvs.elements("portal=>device mapping");
        maps.iter().enumerate().map_while(|(bsp, map)| Some((BspIndex::try_from(bsp).ok()?, of_bsp(map)))).collect()
    };
    scenario
        .elements("zone sets")
        .iter()
        .map(|set| {
            Arc::new(ZoneSetAudibility {
                row: set.index("audibility index").and_then(|i| audibility.get(i)).map(AudibilityRow::read).unwrap_or_default(),
                portal_maps: set.index("pvs index").and_then(|i| pvs.get(i)).map(portal_maps).unwrap_or_default(),
            })
        })
        .collect()
}

/// The soundbanks `scenario` names ([`ScenarioSoundBank`]). A zone set asks
/// for its `cinematic soundbank` only while its `cinematic zones` mask is
/// not zero.
fn sound_banks(scenario: &TagStruct<'_>, tags: &Tags) -> Vec<ScenarioSoundBank> {
    let multiplayer = scenario.option("type") == "multiplayer";
    let names = |bank: TagReferenceAt<'_>| -> Vec<Arc<str>> {
        let Some(bank) = tags.noted(tags.tag(bank)) else { return Vec::new() };
        bank.root().elements("Sound bank list").iter().map(|row| row.string_id("Sound bank name")).filter(|name| !name.is_empty()).map(Arc::from).collect()
    };
    let slots = ["Scenario sound bank", "Scenario sound bank Number 2", "Scenario sound bank Number 3", "Scenario sound bank Number 4"];
    let mut banks: Vec<ScenarioSoundBank> =
        slots.into_iter().filter_map(|slot| scenario.reference(slot)).map(|bank| ScenarioSoundBank { names: names(bank), zone_sets: u64::MAX, multiplayer }).collect();
    for (i, set) in scenario.elements("zone sets").iter().enumerate() {
        let bit = u32::try_from(i).ok().and_then(|i| 1u64.checked_shl(i));
        if let (Some(zone_sets), Some(bank)) = (bit, set.reference("cinematic soundbank"))
            && set.int("cinematic zones") != 0
        {
            banks.push(ScenarioSoundBank { names: names(bank), zone_sets, multiplayer });
        }
    }
    if multiplayer && banks.is_empty() {
        banks.push(ScenarioSoundBank { names: Vec::new(), zone_sets: u64::MAX, multiplayer });
    }
    banks
}

// ---------------------------------------------------------------------------
// One placement

/// One sound scenery element: its volume, and what it overrides of its
/// definition's distances. Halo 2 on.
///
/// The override ([`PlacementOverride`]) carries every field the element
/// authors, each overriding on its own (producers.md: Ares
/// `game_sound.cpp:3094–3151`, positive minimum, maximum, inner and outer
/// cone **independently**, the outer cone gain when below unity; Reach
/// `0x140263140` replaces each nonzero field of its `override distance
/// parameters` independently, spatial.md):
///
/// - Halo 2 / 3 / ODST: `override distance bounds` (minimum, maximum).
/// - Reach on: `override distance parameters` (the whole
///   `sound_distance_parameters_struct`: don't obstruct, don't play, attack,
///   minimum, sustain begin and end, maximum, sustain dB).
/// - Every title: `override cone angle bounds` (inner, outer) and
///   `override outer cone gain` dB.
///
/// [`Self::distances`] is `None` when nothing overrides. A minimum-only
/// override is kept so [`sound_distance_bounds`] can apply the game's rule.
///
/// [`sound_distance_bounds`]: crate::sound::game_sound_spatialization::sound_distance_bounds
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundPlacement {
    pub volume: SoundVolume,
    pub distances: Option<PlacementOverride>,
}

impl SoundPlacement {
    /// `None`: the element has no `sound_scenery` struct (Halo CE, and every
    /// other kind of object).
    pub fn read(element: &TagStruct<'_>) -> Option<Self> {
        let s = element.descend("sound_scenery")?;
        let height = s.real("height");
        let volume = match &*s.option("volume type") {
            "vertical cylinder" => SoundVolume::Cylinder { height },
            "pill" => SoundVolume::Pill { height },
            _ => SoundVolume::Sphere,
        };
        let mut over = PlacementOverride::default();
        if let Some(parameters) = s.field("override distance parameters").and_then(|f| f.as_struct()) {
            over.minimum = parameters.real("minimum distance");
            over.maximum = parameters.real("maximum distance");
            over.envelope = DistanceEnvelope {
                dont_obstruct: parameters.real("don't obstruct distance"),
                dont_play: parameters.real("don't play distance"),
                attack: parameters.real("attack distance"),
                sustain_begin: parameters.real("sustain begin distance"),
                sustain_end: parameters.real("sustain end distance"),
                sustain_db: parameters.real("sustain db"),
            };
        } else {
            [over.minimum, over.maximum] = s.bounds("override distance bounds");
        }
        [over.inner_cone_angle, over.outer_cone_angle] = s.bounds("override cone angle bounds");
        over.outer_cone_gain_db = s.real("override outer cone gain");
        Some(SoundPlacement { volume, distances: (!over.is_empty()).then_some(over) })
    }
}

// ---------------------------------------------------------------------------
// One room

/// One `sound_environment` tag. What its load step does in each game: CE
/// `0x5337E0`, H2 `0x6CBFB0`, H3 `0x1405C7860`, ODST `0x140650CE0`, Reach
/// `0x14064DDE0`, H4 `0x1406E8F40`, H2A `0x1406E7630`.
///
/// **The classic room** ([`Self::room`]). The I3DL2 fields are read by name
/// at the root (Halo CE through ODST, and Reach's legacy layout) or under
/// `reverb settings` (Reach). Halo 2 on store the intensities in dB (`room
/// intensity:dB`); Halo CE stores `room intensity`, `room intensity hf`,
/// `reflections intensity` and `reverb intensity` as `real_fraction`s, which
/// its EAX path turns into the millibel parameter `trunc(12000·f − 10000)`
/// (acoustic-dsp.md §3: CE `0x773C90` → `0x772750`, all 27 local reverb
/// intensities matched), so `f` is `(12000·f − 10000)/100` dB, linear in `f`
/// (0.5 → −40 dB, 1 → +20 dB before the clamps). The delays, decay, ratio,
/// diffusion, density and HF reference are plain reals in every title. A
/// missing field takes Ares' `default_sound_environment`, and every value is
/// clamped as Ares `fix_sound_environment`
/// (`sound_environment_definitions.cpp`, `0x1803889B0`) clamps it. `None`
/// when the tag holds no `room intensity`: Halo 4's and H2AMP's layout names
/// a Wwise environment instead. `transition_ms` is the two-second default;
/// the plan sets each entry's from its palette row.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomDefinition {
    pub room: Option<RoomParams>,
    /// Halo CE: the block in tag units.
    pub ce: Option<CeSoundEnvironment>,
    /// Reach on: `lowpass settings` (`cutoff frequency`, `output gain`).
    /// `None` where the layout has no such struct (the legacy layout of
    /// `underwater.sound_environment`).
    pub forced_lowpass: Option<FilterPair>,
    /// Halo 4, H2A: `reverb settings`' `Environment name`, whose FNV-1 short
    /// id is the aux bus, and the two wet levels. `None` without a name (the
    /// legacy layout, an empty name).
    pub aux: Option<WwiseAux>,
}

impl RuntimeTag for RoomDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let settings = root.field("reverb settings").and_then(|f| f.as_struct());
        let classic = if reverb_value(&root, "room intensity").is_some() { Some(root) } else { settings };
        Ok(RoomDefinition {
            room: classic.and_then(|s| room_from(&s, cx.key().name.as_str())),
            ce: if cx.game() == Some(GameId::HaloCe) { CeSoundEnvironment::read(&root) } else { None },
            forced_lowpass: root.field("lowpass settings").and_then(|f| f.as_struct()).and_then(|s| filter_pair(&s)),
            aux: if cx.rules().sound.wwise { settings.and_then(|s| aux_from(&s)) } else { None },
        })
    }

    fn heap_bytes(&self) -> usize {
        self.room.as_ref().map_or(0, |r| r.environment.capacity()) + self.aux.as_ref().map_or(0, |a| a.name.capacity())
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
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
        transition_ms: transition_ms(0.0),
    })
}

/// A `cutoff frequency` / `output gain` struct (the `custom` fields of the
/// same names are passed over).
fn filter_pair(s: &TagStruct<'_>) -> Option<FilterPair> {
    let (cutoff_hz, _) = reverb_value(s, "cutoff frequency")?;
    let (gain_db, _) = reverb_value(s, "output gain")?;
    Some(FilterPair { cutoff_hz, gain_db })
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

// ---------------------------------------------------------------------------
// Rows

fn tag_reference(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

/// The path of a reference field.
fn path_of(s: &TagStruct<'_>, name: &str) -> Option<String> {
    s.reference(name).map(|r| r.name.to_owned())
}

/// A row index; NONE and a missing field are `None`.
fn index16(s: &TagStruct<'_>, name: &str) -> Option<u16> {
    s.index(name).and_then(|i| u16::try_from(i).ok()).filter(|&i| i != u16::MAX)
}

/// The map of a palette whose `count` rows were appended at `base` to where
/// they are now.
fn identity(base: usize, count: usize) -> Vec<Option<u16>> {
    (0..count).map(|i| u16::try_from(base + i).ok()).collect()
}

/// A fraction of a palette row, 1 where the layout has none.
fn scale(s: &TagStruct<'_>, name: &str) -> f32 {
    let scale = s.real_or(name, s.real_or(&format!("{name} DEPRICATED"), 1.0));
    if scale.is_finite() { scale.clamp(0.0, 1.0) } else { 1.0 }
}

fn override_scales(s: &TagStruct<'_>) -> [f32; 3] {
    ["interior scale", "portal scale", "exterior scale"].map(|name| scale(s, name))
}

/// Halo 2's palette `interpolation speed` (labelled `1/sec`) as the speed
/// in 1/s the game moves at. **[traced: the game uses the stored value as
/// a time in seconds.]**
/// - Sound environments: `halo2_tag_test` `0x4537A0` copies palette `+52`
///   into the record's `+0`, 2.0 when `|v| < 1e-4`. `0x430E40` steps a
///   slot by `dt / max(+0, 0.001)`, with `dt` the sound manager's `+512`,
///   the frame's milliseconds / 1000 (`0x433160`).
/// - Background sounds: `0x44F4A0` gives `dt / +104`, or `dt / 2.0` when
///   `|v| < 1e-4`. A negative stored time is **not modeled** there (the
///   game divides by it and the slew inverts); it is read as instant, as
///   the environment path's `max(v, 0.001)` makes it.
///
/// 0 when none is stored (the consumer's two-second default), else
/// `1 / max(v, 0.001)`.
fn halo2_stored_seconds_as_speed(stored: f32) -> f32 {
    if stored.is_finite() && stored.abs() >= 1e-4 { 1.0 / stored.max(0.001) } else { 0.0 }
}

/// An interpolation time in seconds as a speed in 1/s (0: none stored).
fn speed_of_time(seconds: f32) -> f32 {
    if seconds > 1e-4 && seconds.is_finite() { 1.0 / seconds } else { 0.0 }
}

/// A Halo CE / Halo 2 `background sound palette` row (flat; Halo CE's has a
/// name and a loop, no inside sound, cutoff, speed or scale).
fn classic_background(e: &TagStruct<'_>) -> BackgroundSound {
    let cutoff = e.real("cutoff distance").max(0.0);
    let flag = |option: &str| e.has_flag("scale flags", option);
    BackgroundSound {
        name: e.string_id("name").to_owned(),
        looping: path_of(e, "background sound"),
        inside: path_of(e, "inside cluster sound"),
        cutoff_distance: cutoff,
        interpolation_speed: halo2_stored_seconds_as_speed(e.real("interpolation speed")),
        scale_with_distance: cutoff > 0.0,
        scales: flag("override default scale").then(|| override_scales(e)),
        scale_with_weather: flag("scale with weather intensity"),
        adjacent_scales: [flag("use adjacent cluster as portal scale"), flag("use adjacent cluster as exterior scale")],
        ..Default::default()
    }
}

/// A Halo CE / Halo 2 `sound environment palette` row.
fn classic_environment(e: &TagStruct<'_>) -> EnvironmentEntry {
    EnvironmentEntry {
        name: e.string_id("name").to_owned(),
        environment: path_of(e, "sound environment"),
        cutoff_distance: e.real("cutoff distance").max(0.0),
        interpolation_speed: halo2_stored_seconds_as_speed(e.real("interpolation speed")),
        ..Default::default()
    }
}

/// `acoustics palette` rows as the three parallel lists they fill.
#[derive(Default)]
struct AcousticsPalette {
    backgrounds: Vec<BackgroundSound>,
    environments: Vec<EnvironmentEntry>,
    types: Vec<Option<u8>>,
}

impl AcousticsPalette {
    /// A row's `ambience` is the background, its `reverb` the room; each
    /// stores an `interpolation time` in seconds.
    fn append(&mut self, rows: &[TagStruct<'_>], note: &dyn Fn(String)) {
        let speed = |s: &TagStruct<'_>| speed_of_time(s.real_or("interpolation time", s.real("interpolation speed")));
        for (index, row) in rows.iter().enumerate() {
            let name = row.string_id("name");
            let mut background = BackgroundSound { name: name.to_owned(), ..Default::default() };
            if let Some(a) = row.field("ambience").and_then(|f| f.as_struct()) {
                combiner_cue_notes(&a, index).into_iter().for_each(note);
                let cutoff = a.real("cutoff distance").max(0.0);
                background = BackgroundSound {
                    looping: path_of(&a, "background sound"),
                    inside: path_of(&a, "inside cluster sound"),
                    cutoff_distance: cutoff,
                    interpolation_speed: speed(&a),
                    scale_with_distance: cutoff > 0.0,
                    // Reach's and Halo 4's layouts call the flags and the
                    // three scales `… DEPRICATED!`, and `0x1401EEA30` still
                    // reads them (flag bit 0, +72..+84).
                    scales: ["scale flags", "scale flags DEPRICATED"].iter().any(|flags| a.has_flag(flags, "override default scale")).then(|| override_scales(&a)),
                    weather_sound: path_of(&a, "weather sound"),
                    entry: cue_sound_reference(&a, "entry sound"),
                    exit: cue_sound_reference(&a, "exit sound"),
                    ..background
                };
            }
            let mut environment = EnvironmentEntry { name: name.to_owned(), ..Default::default() };
            let mut kind = None;
            if let Some(r) = row.field("reverb").and_then(|f| f.as_struct()) {
                environment.environment = path_of(&r, "sound environment");
                environment.cutoff_distance = r.real("cutoff distance").max(0.0);
                environment.interpolation_speed = speed(&r);
                kind = match &*r.option("type") {
                    "outside" => Some(0),
                    "inside" => Some(1),
                    _ => None,
                };
            }
            self.backgrounds.push(background);
            self.environments.push(environment);
            self.types.push(kind);
        }
    }
}

/// A palette row's `entry sound` / `exit sound` as the cue plays it: a
/// `sound` path, or `None` for an empty reference and for a
/// `sound_combiner` (Halo 4 / H2AMP layouts allow `scmb` there). Halo 4
/// (traced): the palette cue (`0x14020BA30` → `0x140205870` →
/// `0x1400D0EC0`) reads the reference with `tag_get('snd!')` and posts it
/// through `0x140204DF0`, which does not resolve a combiner (it reads the
/// combiner's 12-byte root as a sound definition: no rule to play); H2AMP
/// the same (traced: `0x1402076C0` reads palette `+44` / `+60` into
/// `0x1402014B0` → `0x1400CDB50` → `0x1400CDBD0`, `tag_get('snd!')`, posted
/// through `0x140200A30`, `game_sound.cpp:1389`, H4's `:1388`). The
/// listener history still advances on such a row, as on any miss
/// ([`combiner_cue_notes`] says so).
fn cue_sound_reference(ambience: &TagStruct<'_>, name: &str) -> Option<String> {
    ambience.reference(name).filter(|r| &r.group.to_be_bytes() != b"scmb").map(|r| r.name.to_owned())
}

/// The notes for the `acoustics palette` row `index` whose `entry sound` /
/// `exit sound` names a `sound_combiner` ([`cue_sound_reference`]).
fn combiner_cue_notes(ambience: &TagStruct<'_>, index: usize) -> Vec<String> {
    ["entry sound", "exit sound"]
        .into_iter()
        .filter_map(|name| {
            let r = ambience.reference(name).filter(|r| &r.group.to_be_bytes() == b"scmb")?;
            Some(format!(
                "acoustics palette row {index} `{name}` is sound_combiner `{}`: the palette cue (0x14020BA30 → 0x1400D0EC0) posts it with tag_get('snd!') through 0x140204DF0, which does not resolve a combiner; not played (the listener history still advances)",
                r.name
            ))
        })
        .collect()
}

/// One sector, its palette index mapped through `palette`.
fn read_sector(e: &TagStruct<'_>, palette: &[Option<u16>]) -> SectorVolume {
    let points = e.elements("points").iter().map(|p| p.read_point3d("position").to_array()).collect();
    let top = e.read_plane3d("top plane");
    let bottom = e.read_plane3d("bottom plane");
    SectorVolume::new(points, [top.i, top.j, top.k], [bottom.i, bottom.j, bottom.k], e.real("height"), e.real("sink"), mapped(e, "acoustics", palette))
}

/// The palette index in `name`, mapped through `palette`.
fn mapped(e: &TagStruct<'_>, name: &str, palette: &[Option<u16>]) -> Option<u16> {
    palette.get(e.index(name)?).copied().flatten()
}

/// One transition, its palette and sector indices mapped.
fn read_transition(e: &TagStruct<'_>, palette: &[Option<u16>], sector_base: usize, sector_count: usize) -> TransitionGate {
    // `bsp index` / `cluster index` are chars: the unsigned byte, 0xFF NONE.
    let byte = |s: &TagStruct<'_>, name: &str| Some(s.int_or(name, -1) as u8).filter(|&b| b != 0xFF);
    let location = |name: &str| {
        let Some(l) = e.field(name).and_then(|f| f.as_struct()) else { return AcousticLocation::default() };
        let cluster = l.field("cluster reference").and_then(|f| f.as_struct());
        AcousticLocation {
            sector: rebase(index16(&l, "sector index"), sector_base, sector_count),
            bsp: cluster.as_ref().and_then(|c| byte(c, "bsp index")),
            cluster: cluster.as_ref().and_then(|c| byte(c, "cluster index")),
        }
    };
    let samples = [mapped(e, "sample 0", palette), mapped(e, "sample 1", palette)];
    let locations = [location("location 0"), location("location 1")];
    let [i, j, k] = e.read_point3d("up").to_array();
    // Reach 0x140440630, Halo 4 0x14051A6A0, H2A 0x140518830.
    let up = if i * i + j * j + k * k == 0.0 { [0.0, 0.0, 1.0] } else { [i, j, k] };
    TransitionGate {
        center: e.read_point3d("center").to_array(),
        forward: e.read_point3d("forward").to_array(),
        up,
        width: e.real("half width"),
        height: e.real("half height"),
        samples,
        locations,
        offsets: [e.real("sample point offset 0"), e.real("sample point offset 1")],
        authored: (samples, locations),
    }
}

/// A sound scenery resource's `acoustics palette` mapped onto the
/// scenario's, as Reach merges the resource \[traced: 360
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
fn map_palette(resource: &[TagStruct<'_>], scenario: &[TagStruct<'_>]) -> Vec<Option<u16>> {
    if resource.is_empty() {
        return identity(0, scenario.len());
    }
    resource.iter().map(|row| scenario.iter().position(|d| same_element(d, row)).and_then(|i| u16::try_from(i).ok())).collect()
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

    #[test]
    fn a_transition_uses_world_up_only_when_the_stored_vector_is_zero() {
        use blam_tags::TagFile;
        let path = blam_tags::test_kits::definitions_root().join("haloreach_mcc").join("scenario.json");
        let mut tag = TagFile::new(&path).expect("Reach scenario");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("acoustic transitions").expect("transition block");
            let mut block = field.as_block_mut().expect("transition rows");
            block.add_element();
            block.add_element();
            let mut row = block.element_mut(1).expect("the second transition");
            row.field_mut("up").expect("up vector").set(TagFieldData::RealPoint3d(blam_tags::math::RealPoint3d { x: 0.0, y: 2.0, z: 0.0 })).expect("a three-component up vector");
        }
        let rows = tag.root().elements("acoustic transitions");
        assert_eq!(read_transition(&rows[0], &[], 0, 0).up, [0.0, 0.0, 1.0]);
        assert_eq!(read_transition(&rows[1], &[], 0, 0).up, [0.0, 2.0, 0.0]);
    }

    /// `halo2_tag_test` `0x4537A0` / `0x430E40` (sound environments) and
    /// `0x44F4A0` (backgrounds): Halo 2's stored `interpolation speed` is a
    /// time in seconds; nothing stored (`|v| < 1e-4`) is the two-second
    /// default; a negative time is instant (`max(v, 0.001)`).
    #[test]
    fn halo2_interpolation_speed_is_stored_as_seconds() {
        use crate::sound::sound_environment_state::interpolation_seconds;
        let seconds = |v: f32| interpolation_seconds(halo2_stored_seconds_as_speed(v));
        assert!((seconds(0.5) - 0.5).abs() < 1e-6, "0.5 stored: half a second, not two");
        assert!((seconds(4.0) - 4.0).abs() < 1e-5, "4 stored: four seconds, not a quarter");
        assert_eq!(seconds(0.0), 2.0);
        assert_eq!(seconds(0.00005), 2.0);
        assert_eq!(seconds(f32::NAN), 2.0);
        assert!((seconds(-1.0) - 0.001).abs() < 1e-6);
        // The room crossfade follows the same time.
        assert!((transition_ms(halo2_stored_seconds_as_speed(0.5)) - 500.0).abs() < 1e-3);
        assert_eq!(transition_ms(speed_of_time(0.5)), 500.0);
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

    #[test]
    fn a_palette_row_fills_the_background_and_the_room() {
        let tag = reach_palette_tag(&[("sound\\a", 5.0), ("sound\\b", 0.0)]);
        let mut palette = AcousticsPalette::default();
        palette.append(&tag.root().elements("acoustics palette"), &|note| panic!("{note}"));
        let loops: Vec<_> = palette.backgrounds.iter().map(|b| (b.looping.as_deref(), b.cutoff_distance, b.scale_with_distance)).collect();
        assert_eq!(loops, [(Some("sound\\a"), 5.0, true), (Some("sound\\b"), 0.0, false)]);
        assert_eq!((palette.environments.len(), palette.types.len()), (2, 2));
    }

    /// Reach 360 `scenario_resource_prepare_block_for_merge` `0x832E8B78`:
    /// the sound scenery resource's palette (field type 4) maps each row to
    /// the first scenario row equal field for field
    /// (`tag_block_match_element_recursive`), else `NONE`, and appends
    /// nothing; a resource with no rows keeps its indices.
    #[test]
    fn a_sound_scenery_palette_maps_onto_equal_scenario_rows() {
        let scenario = reach_palette_tag(&[("sound\\a", 5.0), ("sound\\b", 5.0)]);
        let scenario = scenario.root().elements("acoustics palette");
        // An equal row, one differing only in its cutoff, one not present.
        let resource = reach_palette_tag(&[("sound\\b", 5.0), ("sound\\b", 6.0), ("sound\\c", 5.0)]);
        assert_eq!(map_palette(&resource.root().elements("acoustics palette"), &scenario), vec![Some(1), None, None]);
        assert_eq!(map_palette(&[], &scenario), vec![Some(0), Some(1)]);
    }

    /// Kit (H4, H2AMP): a palette row whose `entry sound` / `exit sound`
    /// names a `sound_combiner` reads as no cue sound and is noted, one note
    /// a combiner reference; every other reference reads as itself.
    #[test]
    #[ignore = "needs the Halo 4 / H2AMP editing kits (BLAM_TEST_H4EK, BLAM_TEST_H2AEK)"]
    fn kit_combiner_palette_cues_are_dropped_and_noted() {
        use crate::tag_files::test_kits::{kit, kit_root, tags_under};
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let (Some(kit), Some(root)) = (kit(game), kit_root(game)) else { continue };
            let tags = kit.tags();
            let mut combiners = 0usize;
            for path in tags_under(&root, &root, "scenario") {
                let Ok(tag) = tags.tag((b"scnr", path.as_str())) else { continue };
                for (index, row) in tag.root().elements("acoustics palette").iter().enumerate() {
                    let Some(ambience) = row.field("ambience").and_then(|f| f.as_struct()) else { continue };
                    let mut expected = 0usize;
                    for name in ["entry sound", "exit sound"] {
                        let named = ambience.reference(name);
                        let combiner = named.is_some_and(|r| &r.group.to_be_bytes() == b"scmb");
                        let played = named.filter(|_| !combiner).map(|r| r.name.to_owned());
                        assert_eq!(cue_sound_reference(&ambience, name), played, "{path} row {index} {name}");
                        expected += usize::from(combiner);
                    }
                    assert_eq!(combiner_cue_notes(&ambience, index).len(), expected, "{path} row {index}");
                    combiners += expected;
                }
            }
            eprintln!("{game:?}: {combiners} palette cue references name a sound_combiner");
        }
    }
}
