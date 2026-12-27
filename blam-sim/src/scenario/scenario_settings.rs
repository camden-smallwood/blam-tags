//! The scenario's own fields: what a level reads of the root struct itself,
//! beside its blocks. They are read once per load, with
//! [`ScenarioModel`](crate::scenario::scenario::ScenarioModel).

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::math::function_definitions::tag_function_at;
use crate::objects::object_functions::names::FunctionName;
use crate::scenario::scenario::PlacementSource;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_layers::{Category, LayerKind, ScenarioLayers, reference};
use crate::tag_files::Tags;

/// The scenario's own fields. A field its game does not have is empty.
#[derive(Debug, Clone, Default)]
pub struct ScenarioSettings {
    /// `type`, by option name.
    pub map_type: MapType,
    pub map_id: i32,
    /// Radians.
    pub local_north: f32,
    pub flags: ScenarioFlags,
    pub structure_seams: Option<TagReference>,
    /// `new lightmaps` (Halo 3 on). Halo 2's lightmap is the BSP row's.
    pub lightmap: Option<TagReference>,
    /// Halo 2's `global lighting`.
    pub global_lighting: Option<TagReference>,
    pub performance_throttles: Option<TagReference>,
    /// Halo 3, ODST and Reach: `atmospheric` (`skya`).
    pub atmosphere: Option<TagReference>,
    /// Reach on. Of the first layer that names one.
    pub atmosphere_globals: Option<TagReference>,
    /// Halo 3 on. Of the first layer that names one.
    pub camera_effects: Option<TagReference>,
    /// `global screen effect`.
    pub area_screen_effect: Option<TagReference>,
    pub ssao: Option<TagReference>,
    pub chocolate_mountain: Option<TagReference>,
    /// ODST's `vision mode override`.
    pub vision_mode: Option<TagReference>,
    /// ODST's `tchou shader effect HACK`, then the one for saved films.
    pub effect_hacks: [Option<TagReference>; 2],
    pub structure_designs: Vec<StructureDesign>,
    /// Halo 4 and Halo 2 Anniversary; 0 is the default size.
    pub largest_decal_memory_kb: i32,
    /// Halo 4 and Halo 2 Anniversary; 0 is no override.
    pub decal_depth_bias_override: f32,
    pub sandbox_origin: [f32; 3],
    /// Player starting profiles, in the game's merged order.
    pub player_profiles: Vec<PlayerProfile>,
    /// `scenario_interpolator1` to `32` at their start values, for the
    /// materials that name one (Halo 4 0x140C26550, 0x1406EAB60): row N of
    /// `interpolators` (Halo 3, ODST) or of the `scenario_interpolator` tag
    /// (Reach on), its function at 0. Only scripts start one, so they stand.
    pub interpolators: Vec<(FunctionName, f32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerProfile {
    pub source: PlacementSource,
    pub block_index: u32,
    pub name: String,
}

/// `solo`, `multiplayer`, `main menu`, `multiplayer shared`, `single player
/// shared`, `sounds shared`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MapType {
    #[default]
    Solo,
    Multiplayer,
    MainMenu,
    MultiplayerShared,
    SinglePlayerShared,
    SoundsShared,
}

impl MapType {
    fn of(option: &str) -> Self {
        match option {
            "multiplayer" => MapType::Multiplayer,
            "main menu" => MapType::MainMenu,
            "multiplayer shared" => MapType::MultiplayerShared,
            "single player shared" => MapType::SinglePlayerShared,
            "sounds shared" => MapType::SoundsShared,
            // `solo`, and what a damaged tag holds.
            _ => MapType::Solo,
        }
    }
}

/// The `flags` a level reads. One its game does not have is `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScenarioFlags {
    pub cortana_hack: bool,
    pub color_correction: bool,
    pub always_draw_sky: bool,
    pub big_vehicle_center_point: bool,
    pub eldo_like_object_lighting: bool,
    pub in_space: bool,
    pub survival: bool,
}

impl ScenarioFlags {
    /// Only the options that `game`'s scenario has are asked for.
    fn read(root: TagStruct<'_>, game: GameId) -> Self {
        let set = |option: &str| root.has_flag("flags", option);
        match game {
            GameId::HaloCe => Self { cortana_hack: set("cortana hack"), color_correction: set("color correction (ntsc->srgb)"), ..Self::default() },
            GameId::Halo2 => Self { cortana_hack: set("cortana hack"), always_draw_sky: set("always draw sky"), ..Self::default() },
            GameId::Halo3 | GameId::Halo3Odst => Self {
                big_vehicle_center_point: set("big vehicle use center point for light sampling"),
                eldo_like_object_lighting: set("use eldo-like objects lighting sampling"),
                survival: set("survival"),
                ..Self::default()
            },
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Self {
                always_draw_sky: set("always draw sky"),
                big_vehicle_center_point: set("big vehicle use center point for light sampling"),
                in_space: set("in space"),
                survival: set("survival"),
                ..Self::default()
            },
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Self::default(),
        }
    }
}

/// A structure design (water, soft ceilings, planar fog) of the level.
#[derive(Debug, Clone, PartialEq)]
pub struct StructureDesign {
    /// Empty where a row of `structure designs` names none.
    pub tag: TagReference,
    /// Halo 3, ODST: the BSP whose row names it. Reach on: `None`, and its
    /// place in the list is its bit in a zone set's `structure design zone
    /// flags`.
    pub bsp: Option<BspIndex>,
}

/// The most rows `structure designs` holds.
const MAXIMUM_STRUCTURE_DESIGNS: usize = 8;

impl ScenarioSettings {
    /// The settings of the open scenario. `camera effects`, `atmosphere
    /// globals` and `structure designs` count the child scenarios of Halo 4
    /// and Halo 2 Anniversary; every other field is the scenario's own.
    pub(crate) fn read(layers: &ScenarioLayers, tags: &Tags) -> Self {
        let game = layers.game();
        let root = layers.scenario().tag.root();
        let own = |name: &str| reference(root, name);
        let first = |name: &str| layers.sources(Category::Scenario).find_map(|layer| reference(layer.tag.root(), name));
        let origin = root.read_point3d("sandbox origin point");
        Self {
            map_type: MapType::of(&root.option("type")),
            map_id: i32::try_from(root.int("map id")).unwrap_or(0),
            local_north: root.real("local north"),
            flags: ScenarioFlags::read(root, game),
            structure_seams: own("structure seams"),
            lightmap: own("new lightmaps"),
            global_lighting: own("global lighting"),
            performance_throttles: own("performance throttles"),
            // Reach calls the field `old atmosphere`.
            atmosphere: own("atmospheric").or_else(|| own("old atmosphere")),
            atmosphere_globals: first("atmosphere globals"),
            camera_effects: first("camera effects"),
            area_screen_effect: own("global screen effect"),
            ssao: own("global ssao"),
            chocolate_mountain: own("chocalate mountain"),
            vision_mode: own("vision mode override"),
            effect_hacks: [own("tchou shader effect HACK"), own("saved film tchou shader effect HACK")],
            structure_designs: structure_designs(layers, tags),
            largest_decal_memory_kb: i32::try_from(root.int("largest zoneset static decal memory size")).unwrap_or(0),
            decal_depth_bias_override: root.real("decal depth bias override (USE WITH CAUTION)"),
            sandbox_origin: [origin.x, origin.y, origin.z],
            player_profiles: player_profiles(layers),
            interpolators: interpolators(root, game, tags),
        }
    }
}

fn player_profiles(layers: &ScenarioLayers) -> Vec<PlayerProfile> {
    let mut profiles = Vec::new();
    for layer in layers.sources(Category::Scenario) {
        let Some(block) = layer.tag.root().field("player starting profile").and_then(|field| field.as_block()) else { continue };
        // Halo 4 and H2A append each child's profiles up to the block limit
        // (0x1408E2740); profile indices still belong to the original tag.
        let maximum = block.definition().max_count() as usize;
        let remaining = if layer.kind == LayerKind::Child && maximum != 0 {
            maximum.saturating_sub(profiles.len())
        } else {
            block.len()
        };
        profiles.extend(block.iter().take(remaining).enumerate().map(|(index, row)| PlayerProfile {
            source: layer.source,
            block_index: index as u32,
            name: row.read_string("name").or_else(|| row.read_string_id("name")).filter(|name| !name.is_empty()).unwrap_or_else(|| format!("profile {index}")),
        }));
    }
    profiles
}

fn structure_designs(layers: &ScenarioLayers, tags: &Tags) -> Vec<StructureDesign> {
    match layers.game() {
        GameId::Halo3 | GameId::Halo3Odst => {
            let bsps = layers.scenario().tag.root().elements("structure bsps");
            let designs = bsps.into_iter().zip(0..=BspIndex::MAX);
            designs.filter_map(|(row, bsp)| Some(StructureDesign { tag: reference(row, "structure design")?, bsp: Some(bsp) })).collect()
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            // An empty row keeps its place: zone sets name rows by number.
            let row = |row: TagStruct<'_>| StructureDesign { tag: reference(row, "structure design").unwrap_or_default(), bsp: None };
            let mut designs: Vec<StructureDesign> =
                layers.sources(Category::Scenario).flat_map(|layer| layer.tag.root().elements("structure designs")).map(row).collect();
            if designs.len() > MAXIMUM_STRUCTURE_DESIGNS {
                tags.note(format!("structure designs: {} rows with the child scenarios', the first {MAXIMUM_STRUCTURE_DESIGNS} are used", designs.len()));
                designs.truncate(MAXIMUM_STRUCTURE_DESIGNS);
            }
            designs
        }
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Vec::new(),
    }
}

/// Each interpolator's name for a material, and its value until a script
/// starts it. A row without a function is left out.
fn interpolators(root: TagStruct<'_>, game: GameId, tags: &Tags) -> Vec<(FunctionName, f32)> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => start_values(root),
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            let Some(named) = reference(root, "interpolators") else { return Vec::new() };
            tags.noted(tags.tag(&named)).map_or_else(Vec::new, |tag| start_values(tag.root()))
        }
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Vec::new(),
    }
}

fn start_values(holder: TagStruct<'_>) -> Vec<(FunctionName, f32)> {
    let rows = holder.elements("interpolators").into_iter().zip(1..);
    rows.filter_map(|(row, number): (_, u32)| {
        let function = tag_function_at(&row.descend("function")?, "function")?;
        Some((FunctionName::of(&format!("scenario_interpolator{number}")), function.evaluate(0.0, 0.0)))
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_type_is_found_by_its_name() {
        assert_eq!(MapType::of("solo"), MapType::Solo);
        assert_eq!(MapType::of("main menu"), MapType::MainMenu);
        assert_eq!(MapType::of("sounds shared"), MapType::SoundsShared);
        // A number past the list has no name.
        assert_eq!(MapType::of(""), MapType::Solo);
    }
}
