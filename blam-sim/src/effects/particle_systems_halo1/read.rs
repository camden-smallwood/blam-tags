//! Reading a Halo CE particle system (`pctl`): its particle types, their
//! states and those of their particles.

use crate::bitmaps::bitmap_group_halo1::{CeSpriteFrame, CeSpriteSheet, read_secondary_map, read_sprite_sheet};
use crate::effects::classic_effects::CeSpriteLook;
use crate::physics::point_physics::PointPhysicsDefinition;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::tag_fields::{has_flag_after, nth_field};
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// A particle type's `flags`, by name. Each kind of state's
/// `... forward/backward` shares its name with the other's, so each is the
/// option after its loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParticleTypeFlags {
    pub type_states_loop: bool,
    pub type_states_bounce: bool,
    pub particle_states_loop: bool,
    pub particle_states_bounce: bool,
    pub die_in_air: bool,
    pub die_in_water: bool,
    pub die_on_ground: bool,
    pub rotational_sideways: bool,
    pub disabled: bool,
    pub tint_by_effect_color: bool,
    pub initial_count_scales: bool,
    pub minimum_count_scales: bool,
    pub creation_rate_scales: bool,
    pub scale_scales: bool,
    pub animation_rate_scales: bool,
    pub rotation_rate_scales: bool,
}

impl ParticleTypeFlags {
    pub fn read(entry: TagStruct<'_>) -> Self {
        let set = |option: &str| entry.has_flag("flags", option);
        Self {
            type_states_loop: set("type states loop"),
            type_states_bounce: has_flag_after(entry, "flags", "type states loop"),
            particle_states_loop: set("particle states loop"),
            particle_states_bounce: has_flag_after(entry, "flags", "particle states loop"),
            die_in_air: set("particles die in air"),
            die_in_water: set("particles die in water"),
            die_on_ground: set("particles die on ground"),
            rotational_sideways: set("rotational sprites animate sideways"),
            disabled: set("disabled"),
            tint_by_effect_color: set("tint by effect color"),
            initial_count_scales: set("initial count scales with effect"),
            minimum_count_scales: set("minimum count scales with effect"),
            creation_rate_scales: set("creation rate scales with effect"),
            scale_scales: set("scale scales with effect"),
            animation_rate_scales: set("animation rate scales with effect"),
            rotation_rate_scales: set("rotation rate scales with effect"),
        }
    }
}

/// `particle creation physics`: where a new particle starts and how fast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationPhysics {
    Default,
    Explosion,
    Jet,
}

impl CreationPhysics {
    pub fn read(holder: TagStruct<'_>) -> Self {
        match &*holder.option("particle creation physics") {
            "explosion" => Self::Explosion,
            "jet" => Self::Jet,
            _ => Self::Default,
        }
    }
}

/// A type state's multipliers, as `particle_system_type_state_interpolated_variables`
/// keeps them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TypeVariables {
    pub scale: f32,
    pub animation: f32,
    pub rotation: f32,
    /// Alpha, red, green, blue.
    pub color: [f32; 4],
    pub radius: f32,
    /// The minimum particle count.
    pub minimum: f32,
    /// The particle creation rate.
    pub rate: f32,
}

impl TypeVariables {
    /// `self` weighted by `weight`, `other` by the rest.
    pub fn mix(&self, other: &Self, weight: f32) -> Self {
        let mix = |a: f32, b: f32| a * weight + b * (1.0 - weight);
        Self {
            scale: mix(self.scale, other.scale),
            animation: mix(self.animation, other.animation),
            rotation: mix(self.rotation, other.rotation),
            color: std::array::from_fn(|channel| mix(self.color[channel], other.color[channel])),
            radius: mix(self.radius, other.radius),
            minimum: mix(self.minimum, other.minimum),
            rate: mix(self.rate, other.rate),
        }
    }
}

/// A particle's own: scale, animation rate, rotation rate and color.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParticleVariables {
    pub scale: f32,
    pub animation: f32,
    pub rotation: f32,
    /// Alpha, red, green, blue.
    pub color: [f32; 4],
}

impl ParticleVariables {
    /// `self` weighted by `weight`, `other` by the rest.
    pub fn mix(&self, other: &Self, weight: f32) -> Self {
        let mix = |a: f32, b: f32| a * weight + b * (1.0 - weight);
        Self {
            scale: mix(self.scale, other.scale),
            animation: mix(self.animation, other.animation),
            rotation: mix(self.rotation, other.rotation),
            color: std::array::from_fn(|channel| mix(self.color[channel], other.color[channel])),
        }
    }
}

/// A state of a particle type.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeState {
    pub duration: [f32; 2],
    pub transition: [f32; 2],
    pub variables: TypeVariables,
    pub creation_physics: CreationPhysics,
}

/// A state of a type's particles.
#[derive(Debug, Clone, PartialEq)]
pub struct CeParticleState {
    pub duration: [f32; 2],
    pub transition: [f32; 2],
    /// Its sprites: index in [`CeParticleSystemDefinition::sheets`], and how
    /// many the sequence has that a particle picks one of. None for a state
    /// with no bitmap, or one that won't read: it draws nothing, but keeps its
    /// place and time in the state list.
    pub sheet: Option<(u16, usize)>,
    pub sequence: i32,
    pub scale: [f32; 2],
    pub animation_rate: [f32; 2],
    pub rotation_rate: [f32; 2],
    /// Alpha, red, green, blue, lower and upper.
    pub colors: [[f32; 4]; 2],
    pub radius: f32,
    pub physics: Option<Arc<PointPhysicsDefinition>>,
    pub look: Arc<CeSpriteLook>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParticleType {
    pub flags: ParticleTypeFlags,
    pub initial_count: i32,
    /// `complex sprite render modes` is `rotational`, not `simple`.
    pub rotational: bool,
    pub radius: f32,
    pub initial_physics: CreationPhysics,
    pub constants: [f32; 3],
    pub states: Vec<TypeState>,
    pub particle_states: Vec<CeParticleState>,
}

/// A `particle_system` tag as the load steps leave it.
#[derive(Debug, Clone)]
pub struct CeParticleSystemDefinition {
    pub tag: TagReference,
    /// `point physics`, which moves a system on no object.
    pub physics: Option<Arc<PointPhysicsDefinition>>,
    pub types: Vec<ParticleType>,
    /// Every bitmap its particle states name, once each.
    pub sheets: Vec<Arc<CeSpriteSheet>>,
}

impl RuntimeTag for CeParticleSystemDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let mut sheets = Vec::new();
        let types: Vec<ParticleType> = root.elements("particle types").iter().map(|entry| ParticleType::read(*entry, &mut sheets, cx)).collect();
        // `particle_system_initialize`: every type needs a state, and one at
        // least.
        if types.is_empty() || types.iter().any(|kind| kind.states.is_empty()) {
            return Err(TagLoadError::NotUsable {
                file: format!("{}.particle_system", cx.key().name),
                why: "it has no particle type, or one without a state".into(),
            });
        }
        Ok(Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() },
            physics: read_physics(root, cx),
            types,
            sheets,
        })
    }

    fn heap_bytes(&self) -> usize {
        let states = |kind: &ParticleType| {
            size_of::<ParticleType>()
                + kind.states.capacity() * size_of::<TypeState>()
                + kind.particle_states.capacity() * size_of::<CeParticleState>()
        };
        let sprites = |sheet: &Arc<CeSpriteSheet>| {
            sheet.sizes.capacity() * size_of::<[f32; 2]>()
                + sheet.sequences.iter().map(|sequence| sequence.capacity() * size_of::<CeSpriteFrame>()).sum::<usize>()
        };
        self.types.iter().map(states).sum::<usize>() + self.sheets.iter().map(sprites).sum::<usize>()
    }
}

fn read_physics(holder: TagStruct<'_>, cx: &BuildContext<'_>) -> Option<Arc<PointPhysicsDefinition>> {
    cx.noted(cx.runtime::<PointPhysicsDefinition>(holder.reference("point physics")?, &()))
}

/// A `radius multiplier`, where the load steps of both kinds of state make 1 of
/// nothing and less (types' 0x5A54A0, particles' 0x5A54C0).
fn radius_multiplier(state: TagStruct<'_>) -> f32 {
    let radius = state.real("radius multiplier");
    if radius > 0.0 { radius } else { 1.0 }
}

/// A color with its alpha first.
fn alpha_first(holder: TagStruct<'_>, name: &str) -> [f32; 4] {
    let [red, green, blue, alpha] = holder.argb(name);
    [alpha, red, green, blue]
}

impl ParticleType {
    fn read(entry: TagStruct<'_>, sheets: &mut Vec<Arc<CeSpriteSheet>>, cx: &BuildContext<'_>) -> Self {
        let rotational = entry.option("complex sprite render modes") == "rotational";
        let constants = entry.elements("physics constants");
        // Every state is kept, drawn or not: the state machine steps through
        // them by index, so leaving one out would renumber the rest and lose
        // its time.
        let states = entry.elements("particle states");
        let particle_states = states.iter().map(|state| CeParticleState::read(*state, rotational, sheets, cx)).collect();
        Self {
            flags: ParticleTypeFlags::read(entry),
            initial_count: entry.int("initial particle count") as i32,
            rotational,
            radius: entry.real("radius"),
            initial_physics: CreationPhysics::read(entry),
            constants: std::array::from_fn(|at| constants.get(at).map_or(0.0, |constant| constant.real("k"))),
            states: entry.elements("states").iter().map(|state| TypeState::read(*state)).collect(),
            particle_states,
        }
    }
}

impl TypeState {
    fn read(state: TagStruct<'_>) -> Self {
        Self {
            duration: state.bounds("duration bounds"),
            transition: state.bounds("transition time bounds"),
            variables: TypeVariables {
                scale: state.real("scale multiplier"),
                animation: state.real("animation_rate_multiplier"),
                rotation: state.real("rotation rate multiplier"),
                color: alpha_first(state, "color multiplier"),
                radius: radius_multiplier(state),
                minimum: state.real("minimum particle count"),
                rate: state.real("particle creation rate"),
            },
            creation_physics: CreationPhysics::read(state),
        }
    }
}

impl CeParticleState {
    fn read(state: TagStruct<'_>, rotational: bool, sheets: &mut Vec<Arc<CeSpriteSheet>>, cx: &BuildContext<'_>) -> Self {
        let bitmap = state.reference("bitmaps");
        let sheet = bitmap.and_then(|bitmap| {
            let known = sheets.iter().position(|sheet| sheet.bitmap.path.eq_ignore_ascii_case(bitmap.name));
            let at = match known {
                Some(at) => at,
                None => {
                    sheets.push(Arc::new(read_sprite_sheet(cx, bitmap.name)?));
                    sheets.len() - 1
                }
            };
            Some((u16::try_from(at).ok()?, &sheets[at]))
        });
        let sequence = state.int("sequence index") as i32;
        let bitmap = sheet.map(|(_, sheet)| sheet.bitmap.clone()).unwrap_or_default();
        Self {
            duration: state.bounds("duration bounds"),
            transition: state.bounds("transition time bounds"),
            // A rotational sprite picks from the sequence after its own, which
            // shows it end on.
            sheet: sheet.map(|(at, sheet)| (at, sheet.count(sequence.saturating_add(i32::from(rotational))))),
            sequence,
            scale: state.bounds("scale"),
            animation_rate: state.bounds("animation rate"),
            rotation_rate: state.bounds("rotation rate"),
            colors: ["color 1", "color 2"].map(|name| alpha_first(state, name)),
            radius: radius_multiplier(state),
            physics: read_physics(state, cx),
            look: CeSpriteLook::read(state, bitmap, nth_field(state, "bitmap", 0).and_then(|field| read_secondary_map(cx, state, field))),
        }
    }
}
