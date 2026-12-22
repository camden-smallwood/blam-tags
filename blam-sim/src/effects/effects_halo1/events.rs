//! How many particles an event lets go, and when in its duration.

use blam_tags::TagStruct;

/// An effect particle's `distribution function`: how its count is let go
/// over the event. A field with no option is `start`; one whose number has
/// no name takes the last, as the game's switch does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distribution {
    Start,
    End,
    Constant,
    Buildup,
    Falloff,
    BuildupAndFalloff,
}

impl Distribution {
    pub fn read(entry: TagStruct<'_>) -> Self {
        let Some(field) = entry.field("distribution function") else {
            return Self::Start;
        };
        match entry.read_enum_option("distribution function").as_deref() {
            Some("start") => Self::Start,
            Some("end") => Self::End,
            Some("constant") => Self::Constant,
            Some("buildup") => Self::Buildup,
            Some("falloff") => Self::Falloff,
            _ if field.value().is_none() => Self::Start,
            _ => Self::BuildupAndFalloff,
        }
    }
}

/// `effect_evaluate_function_integral`: the share of an event's particles
/// let go by `fraction` of it; -1 is before it began.
pub fn integral(function: Distribution, fraction: f32) -> f32 {
    if fraction == -1.0 {
        return 0.0;
    }
    match function {
        Distribution::Start => 1.0,
        Distribution::End => {
            if fraction >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        Distribution::Constant => fraction,
        Distribution::Buildup => fraction * fraction,
        Distribution::Falloff => (2.0 - fraction) * fraction,
        Distribution::BuildupAndFalloff => (3.0 - 2.0 * fraction) * fraction * fraction,
    }
}

/// `effect_update` keeps an event's particle count in a byte, cast from the
/// rolled count: truncated toward zero, then only its low eight bits, so 300
/// makes 44 and a count past 255 can make none.
pub fn event_particle_count(rolled: f32) -> f32 {
    f32::from(rolled as i32 as u8)
}
