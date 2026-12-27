//! What a scenario's chocolate mountain does to the light of a placed object
//! at draw, for each type of object. Objects only: the structure's instances
//! never take it in any of these games.
//!
//! - Halo 2 (`chocolate_mountain`, `gldf`): how the light the object took from
//!   the lightmap becomes its two lights, its ambient and its shadow
//!   ([`LightingVariables`]).
//! - Halo 3 and ODST (`apply_chocalate_mountain_lighting`, H3 MCC Sapien
//!   `0x1407FFC90`, ODST `0x140889830`; Ares
//!   `render/chocalate_mountain_definitions.cpp`): one `min luminance` per
//!   type; above 0 the light's ravi constants are scaled by
//!   `max(√(min / E) / L, 1)` ([`halo3_lighting_scale`]).
//! - Reach (haloreach.dll `0x1802A2148`, Sapien `0x140B326C0`): five values
//!   per type: a minimum luminance, a contrast clamp, bounce to ambient and
//!   a bounce scale ([`crate::render::chocolate_mountain_definitions_reach::reach_mountain`]).
//!
//! Halo 4 and Halo 2 Anniversary have no chocolate mountain (no `chmt`
//! group, no scenario field, nothing per type in their
//! `setup_object_lighting_for_pass`).

use blam_tags::game::GameId;
use blam_tags::tag_files::tag_field_names::clean_field_name;
use blam_tags::tag_function::H2Function;
use blam_tags::{TagFieldType, TagLoadError, TagStruct};

use crate::geometry::geometry_sampling::Sh9Light;
use crate::objects::object_placement::ObjectType;
use crate::objects::object_types::object_type_definitions;
use crate::render::chocolate_mountain_definitions_reach::chocolate_mountain_postprocess;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// The `chmt` group by its tags' extension.
pub const CHOCOLATE_MOUNTAIN_GROUP: &str = "chocolate_mountain_new";

/// One `per object type settings` element (`s_per_object_type_mountain_data`,
/// Reach's 20 bytes; Halo 3 and ODST store only `min luminance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainData {
    pub min_luminance: f32,
    pub max_contrast: f32,
    /// What the contrast changes by from near to far, as Reach's step
    /// `chocolate_mountain_postprocess` leaves the field.
    pub max_contrast_distant: f32,
    pub bounce_to_ambient: f32,
    pub bounce_scale: f32,
}

impl MountainData {
    /// Reach's values with no tag or no element for the type
    /// (`0x1802A2148`'s initial values): no minimum, no contrast, bounce
    /// to ambient 2, bounce scale 1.
    pub const REACH_NONE: MountainData = MountainData { min_luminance: -1.0, max_contrast: 0.0, max_contrast_distant: 0.0, bounce_to_ambient: 2.0, bounce_scale: 1.0 };
}

/// A level's chocolate mountain, one form for the two groups.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChocolateMountain {
    /// `chocolate_mountain_new`'s elements by the game's object type index
    /// ([`object_type_index`]).
    pub per_type: Vec<MountainData>,
    /// Halo 2's `chocolate_mountain`.
    pub lighting_variables: Vec<LightingVariables>,
}

impl ChocolateMountain {
    /// The element of `kind` in `game`, if the block holds one.
    pub fn for_type(&self, game: GameId, kind: ObjectType) -> Option<MountainData> {
        object_type_index(game, kind).and_then(|i| self.per_type.get(i).copied())
    }

    /// The element for Halo 2 object type index `type_index`: the **last**
    /// element whose `object affected` has bit `type + 1` or bit 0 (the
    /// loop keeps overwriting, asserting on a second match; M `0x8FCD70`).
    pub fn element_for(&self, type_index: u32) -> Option<&LightingVariables> {
        self.lighting_variables.iter().rev().find(|e| e.object_affected & (1 << (type_index + 1)) != 0 || e.object_affected & 1 != 0)
    }
}

impl RuntimeTag for ChocolateMountain {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let step: fn(MountainData) -> MountainData = match cx.game() {
            Some(GameId::HaloReach) => chocolate_mountain_postprocess,
            Some(
                GameId::HaloCe
                | GameId::Halo2
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::Halo4
                | GameId::Halo2Amp
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest,
            )
            | None => |stored: MountainData| stored,
        };
        Ok(Self {
            per_type: root.elements("per object type settings").iter().map(|element| step(mountain_data(element))).collect(),
            lighting_variables: root.elements("lighting variables").iter().map(lighting_variables).collect(),
        })
    }

    fn heap_bytes(&self) -> usize {
        let functions = self.lighting_variables.iter().flat_map(LightingVariables::functions).flatten();
        size_of_val(self.per_type.as_slice())
            + size_of_val(self.lighting_variables.as_slice())
            + functions.map(|function| function.to_bytes().len()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// `kind`'s index in `game`'s object type enum (the index the game reads
/// the block at: the object header's type byte), from the game's
/// `object_type_definitions` ([`object_type_definitions`]); `None` outside
/// Halo 3, ODST and Reach, which alone have a chocolate mountain.
pub fn object_type_index(game: GameId, kind: ObjectType) -> Option<usize> {
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach) {
        return None;
    }
    object_type_definitions(game).iter().position(|d| d.object_type == kind)
}

fn mountain_data(e: &TagStruct<'_>) -> MountainData {
    MountainData {
        min_luminance: e.read_real("min luminance").unwrap_or(0.0),
        max_contrast: e.read_real("max contrast").unwrap_or(0.0),
        max_contrast_distant: e.read_real("max contrast distant").unwrap_or(0.0),
        bounce_to_ambient: e.read_real("bounce to ambient").unwrap_or(0.0),
        bounce_scale: e.read_real("bounce scale").unwrap_or(0.0),
    }
}

// ---------------------------------------------------------------------------
// Halo 2

/// A `mapping_function` of Halo 2's, or none.
pub type MappingFunction = Option<H2Function>;

/// One `lighting variables` element (160 bytes).
#[derive(Debug, Clone, Default)]
pub struct LightingVariables {
    /// `object affected`: bit 0 `all`, bit `type + 1` for each type.
    pub object_affected: u32,
    pub brightness_offset: f32,
    pub primary_min: [f32; 3],
    pub primary_max: [f32; 3],
    /// Degrees.
    pub primary_exclusion_angle: f32,
    pub primary_function: MappingFunction,
    pub secondary_min_lightmap: [f32; 3],
    pub secondary_max_lightmap: [f32; 3],
    pub secondary_min_diffuse: [f32; 3],
    pub secondary_max_diffuse: [f32; 3],
    /// Degrees.
    pub secondary_z_rotation: f32,
    pub secondary_function: MappingFunction,
    pub ambient_min: [f32; 3],
    pub ambient_max: [f32; 3],
    pub ambient_function: MappingFunction,
    pub shadow_function: MappingFunction,
}

impl LightingVariables {
    fn functions(&self) -> [&MappingFunction; 4] {
        [&self.primary_function, &self.secondary_function, &self.ambient_function, &self.shadow_function]
    }

    fn colors(&self) -> [[f32; 3]; 8] {
        [
            self.primary_min,
            self.primary_max,
            self.secondary_min_lightmap,
            self.secondary_max_lightmap,
            self.secondary_min_diffuse,
            self.secondary_max_diffuse,
            self.ambient_min,
            self.ambient_max,
        ]
    }
}

/// Functions are equal when their stored bytes are.
impl PartialEq for LightingVariables {
    fn eq(&self, other: &Self) -> bool {
        let numbers = |of: &Self| [of.brightness_offset, of.primary_exclusion_angle, of.secondary_z_rotation];
        let bytes = |of: &Self| of.functions().map(|function| function.as_ref().map(|function| function.to_bytes()));
        self.object_affected == other.object_affected
            && numbers(self) == numbers(other)
            && self.colors() == other.colors()
            && bytes(self) == bytes(other)
    }
}

/// The function of `holder`'s struct `name`. An editor field of the same name
/// stands before it.
fn function_named(holder: &TagStruct<'_>, name: &str) -> MappingFunction {
    let function = holder
        .fields()
        .filter(|field| field.field_type() == TagFieldType::Struct)
        .find(|field| clean_field_name(field.name()).eq_ignore_ascii_case(name))?
        .as_struct()?;
    let bytes: Option<Vec<u8>> =
        function.field("data")?.as_block()?.iter().map(|byte| byte.read_int_any("Value").map(|value| value as i8 as u8)).collect();
    H2Function::parse(&bytes?).ok()
}

fn lighting_variables(element: &TagStruct<'_>) -> LightingVariables {
    let mut out = LightingVariables {
        object_affected: element.read_int_any("object affected").unwrap_or(0) as u32,
        brightness_offset: element.real("Lightmap brightness offset"),
        ..LightingVariables::default()
    };
    if let Some(primary) = element.descend("primary light") {
        out.primary_min = primary.rgb("Min lightmap color");
        out.primary_max = primary.rgb("Max lightmap color");
        out.primary_exclusion_angle = primary.real("exclusion angle from up");
        out.primary_function = function_named(&primary, "function");
    }
    if let Some(secondary) = element.descend("secondary light") {
        out.secondary_min_lightmap = secondary.rgb("Min lightmap color");
        out.secondary_max_lightmap = secondary.rgb("Max lightmap color");
        out.secondary_min_diffuse = secondary.rgb("Min diffuse sample");
        out.secondary_max_diffuse = secondary.rgb("Max diffuse sample");
        out.secondary_z_rotation = secondary.real("z axis rotation");
        out.secondary_function = function_named(&secondary, "function");
    }
    if let Some(ambient) = element.descend("ambient light") {
        out.ambient_min = ambient.rgb("Min lightmap sample");
        out.ambient_max = ambient.rgb("Max lightmap sample");
        out.ambient_function = function_named(&ambient, "function");
    }
    if let Some(shadows) = element.descend("lightmap shadows") {
        out.shadow_function = function_named(&shadows, "function 1");
    }
    out
}

// ---------------------------------------------------------------------------
// Halo 3 and ODST

/// `m_chocalate_mountain_scale` (H3 Sapien `0x1407FFC90`): `√(min / E)` for
/// `min > 0`, E the view's render exposure (`m_render_exposure`); −1 (off)
/// otherwise.
pub fn halo3_mountain_scale(min_luminance: f32, render_exposure: f32) -> f32 {
    if min_luminance > 0.0 && render_exposure > 0.0 { (min_luminance / render_exposure).sqrt() } else { -1.0 }
}

/// The scale `setup_object_lighting_for_entry_point` hands
/// `calculate_and_set_ravi_constants` (H3 Sapien `0x14082C940`, Ares
/// `render/lighting_interface.cpp:261`): with `mountain > 0`, `max(mountain
/// / max(L, 0.001), 1)`, `L` the first four SH terms' absolute values
/// weighted (0.212656, 0.715158, 0.0721856); else 1.
pub fn halo3_lighting_scale(mountain: f32, light: &Sh9Light) -> f32 {
    if mountain <= 0.0 {
        return 1.0;
    }
    let [r, g, b] = &light.sh.0;
    let l: f32 = (0..4).map(|i| r[i].abs() * 0.212_656 + g[i].abs() * 0.715_158 + b[i].abs() * 0.072_185_6).sum();
    (mountain / l.max(0.001)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The last element that names the type or `all` wins.
    #[test]
    fn halo_2_takes_the_last_element_of_a_type() {
        let e = |bits: u32| LightingVariables { object_affected: bits, ..LightingVariables::default() };
        let g = ChocolateMountain { lighting_variables: vec![e(0b10 | 1 << 13), e(1 << 7)], ..Default::default() };
        assert_eq!(g.element_for(0).map(|x| x.object_affected), Some(0b10 | 1 << 13));
        assert_eq!(g.element_for(6).map(|x| x.object_affected), Some(1 << 7));
        assert!(g.element_for(1).is_none());
        let all = ChocolateMountain { lighting_variables: vec![e(0b10), e(1)], ..Default::default() };
        assert_eq!(all.element_for(0).map(|x| x.object_affected), Some(1));
    }

    #[test]
    fn object_types_resolve_by_each_games_enum() {
        assert_eq!(object_type_index(GameId::Halo3, ObjectType::Scenery), Some(6));
        assert_eq!(object_type_index(GameId::Halo3Odst, ObjectType::Scenery), Some(7), "ODST's arg_device moves it");
        assert_eq!(object_type_index(GameId::HaloReach, ObjectType::Crate), Some(10));
        assert_eq!(object_type_index(GameId::Halo4, ObjectType::Scenery), None, "control: Halo 4 has none");
    }

    /// Halo 3: a dim object under a positive minimum is raised to √(min/E)
    /// over its luminance; a bright one, or a type at 0, is left alone.
    #[test]
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    fn halo3_raises_a_dim_object_to_the_minimum() {
        let mut dim = Sh9Light::default_sample();
        dim.sh.0 = [[0.0; 9]; 3];
        for c in 0..3 {
            dim.sh.0[c][0] = 0.01;
        }
        let m = halo3_mountain_scale(0.25, 1.0);
        assert_eq!(m, 0.5);
        let l = 0.01 * (0.212_656 + 0.715_158 + 0.072_185_6);
        assert!((halo3_lighting_scale(m, &dim) - 0.5 / l).abs() < 1e-3);
        let mut bright = dim;
        for c in 0..3 {
            bright.sh.0[c][0] = 10.0;
        }
        assert_eq!(halo3_lighting_scale(m, &bright), 1.0, "already above the minimum");
        assert_eq!(halo3_mountain_scale(0.0, 1.0), -1.0, "control: a zero minimum is off");
        assert_eq!(halo3_lighting_scale(-1.0, &dim), 1.0);
    }
}
