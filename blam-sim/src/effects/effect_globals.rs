//! Halo: Reach's `effect_globals`: how much of each thing effects make may
//! stand at once, and what of it is held back for the parts that matter more.
//!
//! Addresses are of Reach MCC Sapien.
//!
//! - **What is left for a priority** (0x1406408A0). The budget less what every
//!   higher priority holds back, each the larger of its count and its share.
//! - **Without the tag** no level runs: the game stops with
//!   [`MISSING`] (0x1405C7930). Here nothing is made that needs it.
//! - **Without the entry of a type** the game adds one that holds nothing back,
//!   whose budget is in its code alone (0x140640730): no limit here.
//!
//! `[deviation]` the game writes budgets of its own over `overall budget`
//! (0x140640730); what the tag says counts here. The kit's tag says the same of
//! decals.

use std::sync::Arc;

use blam_tags::{TagLoadError, TagStruct};

use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// What the game says when `globals` names no `effect globals`.
const MISSING: &str = "Your level is missing effect globals!  Please hook it up in the game globals tag";

/// `global_effect_priority_enum`, the least first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EffectPriority {
    #[default]
    Normal,
    High,
    Essential,
}

impl EffectPriority {
    const COUNT: usize = 3;

    /// The option of `holder`'s field `name`; without one it is normal.
    pub(crate) fn read(holder: TagStruct<'_>, name: &str) -> Self {
        match &*holder.option(name) {
            "high" => Self::High,
            "essential" => Self::Essential,
            _ => Self::Normal,
        }
    }
}

/// The types of `effect_holdback_type_enum` that limit decals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecalHoldback {
    System,
    Decal,
    Vertex,
    Index,
}

impl DecalHoldback {
    const COUNT: usize = 4;

    fn of_option(name: &str) -> Option<Self> {
        Some(match name {
            "type_decal_system" => Self::System,
            "type_decal" => Self::Decal,
            "type_decal_vertex" => Self::Vertex,
            "type_decal_index" => Self::Index,
            _ => return None,
        })
    }
}

/// What a priority keeps for itself.
#[derive(Debug, Clone, Copy, Default)]
struct Held {
    /// `absolute count`.
    count: i64,
    /// `relative percentage`.
    percent: f32,
}

/// `How many available at this priority`, by priority.
fn available(budget: i64, held: [Held; EffectPriority::COUNT]) -> [usize; EffectPriority::COUNT] {
    let mut out = [0; EffectPriority::COUNT];
    let mut taken = 0i64;
    for (out, held) in out.iter_mut().zip(held).rev() {
        *out = usize::try_from(budget - budget.min(taken)).unwrap_or(0);
        let share = (budget as f32 * held.percent / 100.0) as i64;
        taken = taken.saturating_add(held.count.max(share));
    }
    out
}

/// A finished `effect_globals` tag, as far as decals need it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectGlobals {
    /// By [`DecalHoldback`] and [`EffectPriority`].
    decals: [[usize; EffectPriority::COUNT]; DecalHoldback::COUNT],
}

/// No limit on anything.
impl Default for EffectGlobals {
    fn default() -> Self {
        Self { decals: [[usize::MAX; EffectPriority::COUNT]; DecalHoldback::COUNT] }
    }
}

impl EffectGlobals {
    /// The one `globals` names. `None`, with a note: there is none.
    pub fn of_kit(tags: &Tags) -> Option<Arc<Self>> {
        let globals = tags.noted(tags.tag((b"matg", r"globals\globals")))?;
        let Some(tag) = globals.root().reference("effect globals") else {
            tags.note(MISSING);
            return None;
        };
        tags.noted(tags.runtime::<Self>(tag, &()))
    }

    /// How many of `what` may stand for one more of `priority` to be made, that
    /// one with them.
    pub fn available(&self, what: DecalHoldback, priority: EffectPriority) -> usize {
        self.decals[what as usize][priority as usize]
    }
}

impl RuntimeTag for EffectGlobals {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let mut out = Self::default();
        for holdback in tag.root().elements("holdbacks") {
            let Some(what) = DecalHoldback::of_option(&holdback.option("holdback type")) else { continue };
            let mut held = [Held::default(); EffectPriority::COUNT];
            for priority in holdback.elements("priorities") {
                held[EffectPriority::read(priority, "priority type") as usize] =
                    Held { count: priority.int("absolute count"), percent: priority.real("relative percentage") };
            }
            out.decals[what as usize] = available(holdback.int("overall budget"), held);
        }
        Ok(out)
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;

    /// Each priority finds what the higher ones left, by count or by share,
    /// whichever is more; the highest finds all.
    #[test]
    fn a_priority_finds_what_the_higher_ones_leave() {
        let held = |count, percent| Held { count, percent };
        assert_eq!(available(256, [Held::default(); 3]), [256; 3]);
        assert_eq!(available(200, [held(0, 0.0), held(30, 5.0), held(10, 25.0)]), [120, 150, 200]);
        assert_eq!(available(200, [held(90, 0.0), Held::default(), Held::default()]), [200; 3], "none stands under the lowest");
        assert_eq!(available(200, [Held::default(), held(150, 0.0), held(100, 0.0)]), [0, 100, 200], "no less than none");
    }

    /// The kit's own tag, which holds nothing back of its decals.
    #[test]
    fn the_kits_tag_limits_decals() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
        let globals = EffectGlobals::of_kit(&kit.tags()).expect("the kit's effect globals");
        for (what, most) in [(DecalHoldback::System, 256), (DecalHoldback::Decal, 2048), (DecalHoldback::Vertex, 12288), (DecalHoldback::Index, 40960)] {
            for priority in [EffectPriority::Normal, EffectPriority::High, EffectPriority::Essential] {
                assert_eq!(globals.available(what, priority), most, "{what:?} {priority:?}");
            }
        }
    }
}
