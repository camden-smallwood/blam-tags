//! What object lighting reads of an object's definition and of its `.model`,
//! as one record for every game. The options are asked for by name and only in
//! the games whose tags have them; what a game lacks is false.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::tag_files::tag_fields::TagFieldType;

use crate::game::game_rules::GameRules;
use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_lightmap_halo4::Sh27;

/// The flags object lighting reads.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObjectLightingFlags {
    /// Halo CE: the light is sampled at the object's center and nowhere
    /// around it: bipeds, vehicles, weapons, equipment, and machines flagged
    /// `elevator` ("lighting based on what's around, rather than what's
    /// below").
    pub sample_center_only: bool,
    /// No game's tags have an option for it.
    pub not_affected_by_dynamic_lights: bool,
    /// `search cardinal direction lightmaps on failure`, also set by a Halo 2
    /// elevator machine.
    pub search_cardinal: bool,
    /// Halo 2's `use static massive lightmap sample`: one light averaged over
    /// many rays when the level loads, kept from then on.
    pub averaged_at_load: bool,
    /// Halo 2: the model's `new damage info` has an element, so that even
    /// plain scenery is created at map load.
    pub model_has_damage_info: bool,
    /// No game's tags have an option for it.
    pub does_not_use_air_probes: bool,
    /// Which objects another one's light rays meet is a rule by type and by
    /// scenery policy, not an option of the tag.
    pub blocks_light_rays: bool,
    /// No game's tags have an option for it.
    pub sample_enclosing_sphere: bool,
    /// No game's tags have an option for it.
    pub from_ground: bool,
    /// Halo 2: [`ObjectLightmapMode::Dynamic`] for scenery whose `lightmapping
    /// policy` says so. Which scenery is lit per vertex, the lightmap says of
    /// each placement.
    pub lightmap_mode: ObjectLightmapMode,
    /// Halo 4 and Halo 2 Anniversary author their probes in the level (`aulp`)
    /// and give one to an object by its place, so no definition brings one.
    pub authored_probe: Option<AuthoredProbe>,
    pub sweetener: Sweetener,
    /// Halo CE's `brighter than it should be`.
    pub brighter: bool,
    /// The model's `model use sky lighting` (Halo 3, ODST, Reach).
    pub sky_lighting: bool,
    /// The model's `model use airprobe lighting` (Halo 3, ODST), later `model
    /// use airprobe lighting first`.
    pub air_probes_first: bool,
    /// The model's `locked precomputed probes` (Reach on).
    pub locked_probes: bool,
    /// `object samples lightprobes only` (Halo 4, Halo 2 Anniversary).
    pub probes_only: bool,
    /// `object uses only own static lightmap` (Halo 4, Halo 2 Anniversary).
    pub own_static_lightmap_only: bool,
    /// `object is always on the ceiling` (Reach on).
    pub always_on_ceiling: bool,
    /// `sample enviroment lighting only ignore object lighting` (Reach on).
    pub environment_only: bool,
    /// Halo 2 Anniversary: a weapon with a material flagged `allways own
    /// lightprobe (weapons only)`, which is never lit by its carrier's light
    /// (Sapien 0x140B4BE50, 0x140C4F380).
    pub own_lightprobe: bool,
    /// A vehicle of a type that flies
    /// ([`LightingRules::flying_types`](crate::render::render_objects_static_lighting::LightingRules)),
    /// whose light is not asked of the ground below it.
    pub flying: bool,
}

/// Which lightmap layer a Halo 2 object draws with
/// (`render_visible_section_get_lightmap_mode`, tag_test 0x6C2830).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ObjectLightmapMode {
    /// Scenery with a `scenery object info` entry; the index into it.
    PerVertex(u16),
    /// The object's own light record.
    Dynamic,
    #[default]
    Default,
}

/// An authored light probe (`aulp`) of Halo 4 or Halo 2 Anniversary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuthoredProbe {
    pub authored_scale: f32,
    pub generated_scale: f32,
    pub sh: Sh27,
    /// Turned with the camera.
    pub camera_space: bool,
    pub minimum_direct: f32,
}

/// An object's `sweetener size`. Halo 2 has no `default`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Sweetener {
    #[default]
    Default,
    Small,
    Medium,
    Large,
}

impl ObjectLightingFlags {
    /// Of a definition: `root` its tag's root, `object` the object struct in
    /// it, `model` the root of its `.model` (Halo CE has none).
    pub(super) fn read(
        root: &TagStruct<'_>,
        object: &TagStruct<'_>,
        model: Option<&TagStruct<'_>>,
        kind: ObjectType,
        game: GameId,
    ) -> Self {
        let flag = |option: &str| object.has_flag("flags", option);
        let model_flag = |option: &str| model.is_some_and(|model| model.has_flag("flags", option));
        let mut out = Self::default();
        match game {
            GameId::HaloCe => {
                out.brighter = flag("brighter than it should be");
                out.sample_center_only = match kind {
                    ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Equipment => true,
                    ObjectType::Machine => root.has_flag("flags", "elevator"),
                    _ => false,
                };
                // Halo CE has neither a sweetener nor a flying type.
                return out;
            }
            GameId::Halo2 => {
                out.averaged_at_load = flag("use static massive lightmap sample");
                out.model_has_damage_info = model.is_some_and(|model| !model.elements("new damage info").is_empty());
                if kind == ObjectType::Scenery && root.option("lightmapping policy").eq_ignore_ascii_case("dynamic") {
                    out.lightmap_mode = ObjectLightmapMode::Dynamic;
                }
            }
            GameId::Halo3 | GameId::Halo3Odst => {
                out.sky_lighting = model_flag("model use sky lighting");
                out.air_probes_first = model_flag("model use airprobe lighting");
            }
            GameId::HaloReach | GameId::CampaignEvolved => {
                out.sky_lighting = model_flag("model use sky lighting");
                out.read_probe_flags(flag, model_flag);
            }
            GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => {
                out.probes_only = flag("object samples lightprobes only");
                out.own_static_lightmap_only = flag("object uses only own static lightmap");
                out.read_probe_flags(flag, model_flag);
            }
        }
        // Halo 2's elevator initialization sets the flag that enables the
        // five lightmap rays (0xA3F050, 0xA5DC79).
        out.search_cardinal = flag("search cardinal direction lightmaps on failure")
            || (game == GameId::Halo2 && kind == ObjectType::Machine && root.has_flag("flags", "elevator"));
        out.sweetener = Sweetener::read(object);
        out.flying = kind == ObjectType::Vehicle
            && vehicle_type(root).is_some_and(|kind| GameRules::of(Some(game)).objects.lighting.flying_types & (1 << kind) != 0);
        out
    }

    /// What Reach, Halo 4 and Halo 2 Anniversary share.
    fn read_probe_flags(&mut self, flag: impl Fn(&str) -> bool, model_flag: impl Fn(&str) -> bool) {
        self.air_probes_first = model_flag("model use airprobe lighting first");
        self.locked_probes = model_flag("locked precomputed probes");
        self.always_on_ceiling = flag("object is always on the ceiling");
        self.environment_only = flag("sample enviroment lighting only ignore object lighting");
    }
}

impl Sweetener {
    fn read(object: &TagStruct<'_>) -> Self {
        match &*object.option("sweetener size") {
            "small" => Self::Small,
            "medium" => Self::Medium,
            "large" => Self::Large,
            _ => Self::Default,
        }
    }
}

/// A vehicle's type, a bit of a mask: the place of the first block of its
/// `physics types` that has an element (`vehicle_get_type`; in Halo 3 tank,
/// jeep, plane, alien scout, alien fighter, turret, mantis, vtol, chopper,
/// guardian). Halo 2 has no such struct.
fn vehicle_type(vehicle: &TagStruct<'_>) -> Option<u32> {
    let types = vehicle.field("physics types")?.as_struct()?;
    let place = types
        .fields()
        .filter(|field| field.field_type() == TagFieldType::Block)
        .position(|field| field.as_block().is_some_and(|block| !block.is_empty()))?;
    u32::try_from(place).ok().filter(|place| *place < u32::BITS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_definitions::object_struct;
    use crate::tag_files::test_kits;
    use blam_tags::TagFile;

    fn empty(game: GameId, group: &str) -> TagFile {
        let schema = test_kits::definitions_root().join(game.as_str()).join(format!("{group}.json"));
        TagFile::new(&schema).expect("the definition reads")
    }

    fn flags(tag: &TagFile, kind: ObjectType, game: GameId) -> ObjectLightingFlags {
        let root = tag.root();
        let object = object_struct(root, 0).expect("an object struct");
        ObjectLightingFlags::read(&root, &object, None, kind, game)
    }

    /// Halo CE lights what moves by its center alone; a machine only as an
    /// elevator.
    #[test]
    fn halo1_samples_what_moves_at_its_center() {
        let biped = flags(&empty(GameId::HaloCe, "biped"), ObjectType::Biped, GameId::HaloCe);
        assert!(biped.sample_center_only);
        let machine = flags(&empty(GameId::HaloCe, "device_machine"), ObjectType::Machine, GameId::HaloCe);
        assert_eq!(machine, ObjectLightingFlags::default());
    }

    /// A definition that sets nothing has no flag in any game. In Halo 2 its
    /// `sweetener size` is still `small`, the field's first option.
    #[test]
    fn an_empty_definition_sets_no_flag() {
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(flags(&empty(game, "vehicle"), ObjectType::Vehicle, game), ObjectLightingFlags::default(), "{game:?}");
        }
        let scenery = flags(&empty(GameId::Halo2, "scenery"), ObjectType::Scenery, GameId::Halo2);
        assert_eq!(scenery, ObjectLightingFlags { sweetener: Sweetener::Small, ..Default::default() });
    }
}
