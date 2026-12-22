//! Per-level performance throttles and per-view draw budgets.

use blam_tags::{TagLoadError, TagStruct};
use blam_tags::game::GameId;

use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{LoadedTag, Tags};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PerformanceThrottles {
    pub sets: Vec<ThrottleSet>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ThrottleSet {
    pub flags: ThrottleFlags,
    pub max_shadow_casters: Option<u16>,
    pub shadow_quality_lod: Option<f32>,
    pub max_screen_lights: Option<u16>,
    pub max_cpu_lights: Option<u16>,
    pub max_gpu_lights: Option<u16>,
    pub max_forward_lights: Option<u16>,
    /// Halo 4/H2A's signed effect-light admission threshold; nonpositive disables it.
    pub max_effect_lights: Option<i32>,
    pub effect_lod_scale: Option<f32>,
    pub object_lod_scale: Option<f32>,
    pub instance_lod_scale: Option<f32>,
    /// `instance fade modifier` scales pieces instanced by an object's model.
    pub object_instance_fade_modifier: Option<f32>,
    pub decorator_fade_scale: Option<f32>,
    pub object_imposter_cutoff_offset: Option<f32>,
    pub object_detail_fade_modifier: Option<f32>,
    pub max_ragdolls: Option<u16>,
    pub water_tessellation: Option<f32>,
    pub anisotropy_level: Option<f32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThrottleFlags {
    pub disable_motion_blur: bool,
    pub disable_fxaa: bool,
    pub disable_light_shafts: bool,
    pub disable_patchy_fog: bool,
    pub disable_dynamic_lights: bool,
    pub disable_dynamic_light_shadows: bool,
    pub disable_ssao: bool,
    pub disable_blob_shadows: bool,
    pub all_shadows_blob: bool,
    pub disable_self_shadow: bool,
    pub disable_decorator_type_instances: bool,
    pub disable_object_attachment_lights: bool,
    pub disable_particles_continue_offscreen: bool,
}

impl ThrottleSet {
    fn read(row: TagStruct<'_>) -> Self {
        let flag = |name| row.has_flag("flags", name);
        let real = |name| row.read_real(name);
        let count = |name| row.read_int_any(name).and_then(|n| u16::try_from(n).ok());
        Self {
            flags: ThrottleFlags {
                disable_motion_blur: flag("disable motion blur"),
                disable_fxaa: flag("disable anti aliasing") || flag("disable fxaa"),
                disable_light_shafts: flag("disable light shafts"),
                disable_patchy_fog: flag("disable patchy fog"),
                disable_dynamic_lights: flag("disable dynamic lights"),
                disable_dynamic_light_shadows: flag("disable dynamic lights shadow"),
                disable_ssao: flag("disable ssao"),
                disable_blob_shadows: flag("disable blob shadows"),
                all_shadows_blob: flag("all shadows blob"),
                disable_self_shadow: flag("disable self shadow"),
                disable_decorator_type_instances: flag("disable decorator type instances"),
                disable_object_attachment_lights: flag("disable object attachment lights"),
                disable_particles_continue_offscreen: flag("disable particles continue offscreen"),
            },
            max_shadow_casters: count("max shadow casting objects"),
            shadow_quality_lod: real("shadow quality lod"),
            max_screen_lights: count("max screenspace dynamic lights"),
            max_cpu_lights: count("max cpu dynamic lights"),
            max_gpu_lights: count("max gpu dynamic lights"),
            max_forward_lights: count("max forward dynamic lights"),
            max_effect_lights: row.read_int_any("max effect lights (screenspace)").and_then(|n| i32::try_from(n).ok()),
            effect_lod_scale: real("effect lod distance scale"),
            object_lod_scale: real("object lod threshold modifier").or_else(|| real("object fade modifier")),
            instance_lod_scale: real("structure instance lod modifier").or_else(|| real("IO fade modifier")),
            object_instance_fade_modifier: real("instance fade modifier"),
            decorator_fade_scale: real("decorator fade dist scale"),
            object_imposter_cutoff_offset: real("object imposter cutoff offset"),
            object_detail_fade_modifier: real("object detail fade modifier"),
            max_ragdolls: count("max ragdolls"),
            water_tessellation: real("water tessellation scale").or_else(|| real("water lod")),
            anisotropy_level: real("anisotropy level"),
        }
    }
}

impl RuntimeTag for PerformanceThrottles {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        Ok(Self {
            sets: cx.own()?.root().elements("Performance Throttles").into_iter().map(ThrottleSet::read).collect(),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.sets.capacity() * std::mem::size_of::<ThrottleSet>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl PerformanceThrottles {
    pub fn level(tags: &Tags, scenario: &LoadedTag) -> LevelThrottles {
        let read = |root: TagStruct<'_>, field| {
            let reference = root.reference(field)?;
            let tag = tags.noted(tags.runtime::<Self>(reference, &()))?;
            tag.sets.first().cloned()
        };
        let set = read(scenario.root(), "performance throttles").or_else(|| {
            let globals = tags.tag((b"matg", "globals\\globals")).ok()?;
            let rasterizer = tags.noted(tags.tag(globals.root().reference("rasterizer_globals_ref")?))?;
            read(rasterizer.root(), "default performance throttles")
        }).unwrap_or_default();
        LevelThrottles::from_set(tags.game(), set)
    }
}

#[derive(Debug, Clone)]
pub struct LevelThrottles {
    pub set: ThrottleSet,
    pub shadow_casters: usize,
    pub shadow_quality: f32,
    pub screen_lights: usize,
    pub rerender_lights: usize,
    pub inline_lights: usize,
    pub forward_lights: usize,
}

impl LevelThrottles {
    fn from_set(game: Option<GameId>, mut set: ThrottleSet) -> Self {
        let (shadows, quality, screen, rerender, inline, forward) = match game {
            Some(GameId::Halo3 | GameId::Halo3Odst) => (5, 0.7, 0, 2, 6, 0),
            Some(GameId::HaloReach) => (5, 1.0, 32, 2, 6, 0),
            Some(GameId::Halo4 | GameId::Halo2Amp) => (4, 1.0, 20, 0, 0, 20),
            Some(GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5) | None => (0, 1.0, 0, 0, 0, 0),
        };
        // Reach's fog passes do not consult this bit (Sapien 0x140B718A0).
        if game == Some(GameId::HaloReach) {
            set.flags.disable_patchy_fog = false;
        }
        Self {
            shadow_casters: usize::from(set.max_shadow_casters.unwrap_or(shadows)),
            shadow_quality: set.shadow_quality_lod.unwrap_or(quality),
            screen_lights: usize::from(set.max_screen_lights.unwrap_or(screen)),
            rerender_lights: usize::from(set.max_cpu_lights.unwrap_or(rerender)),
            inline_lights: usize::from(set.max_gpu_lights.unwrap_or(inline)),
            forward_lights: usize::from(set.max_forward_lights.unwrap_or(forward)),
            set,
        }
    }

    pub fn anisotropy_level(&self) -> f32 {
        self.set.anisotropy_level.unwrap_or(1.0)
    }
}

impl Default for LevelThrottles {
    fn default() -> Self {
        Self::from_set(None, ThrottleSet::default())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StepGate {
    waited: f32,
}

impl StepGate {
    pub fn due(&mut self, dt: f32) -> bool {
        const STEP: f32 = 1.0 / 60.0;
        if dt == 0.0 {
            return true;
        }
        if !dt.is_finite() || dt < 0.0 {
            return false;
        }
        self.waited += dt;
        if self.waited < STEP {
            return false;
        }
        self.waited %= STEP;
        true
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BudgetRules {
    pub limit: usize,
    pub over_twice: f32,
    pub over: f32,
    pub restore: BudgetRestore,
    pub least: f32,
    pub most: f32,
    pub dead_band: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum BudgetRestore {
    Blend { keep: f32, add: f32 },
    Times(f32),
}

#[derive(Debug, Clone, Copy)]
pub struct BudgetState {
    pub scale: f32,
    pub started: bool,
    pub gate: StepGate,
}

impl Default for BudgetState {
    fn default() -> Self {
        Self { scale: 1.0, started: false, gate: StepGate::default() }
    }
}

impl BudgetState {
    pub fn step(&mut self, count: usize, rules: &BudgetRules) {
        self.started = true;
        let next = if count > rules.limit.saturating_mul(2) {
            self.scale * rules.over_twice
        } else if count > rules.limit {
            self.scale * rules.over
        } else if rules.dead_band > 0 && count >= rules.limit.saturating_sub(rules.dead_band) {
            self.scale
        } else {
            match rules.restore {
                BudgetRestore::Blend { keep, add } => keep * self.scale + add,
                BudgetRestore::Times(factor) => self.scale * factor,
            }
        };
        self.scale = next.clamp(rules.least, rules.most);
    }

    pub fn settle(&mut self, frames: usize, rules: &BudgetRules, mut count: impl FnMut(f32) -> usize) {
        for _ in 0..frames {
            let previous = self.scale;
            self.step(count(previous), rules);
            if self.scale == previous {
                break;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DistanceRange {
    pub start: f32,
    pub end: f32,
}

impl DistanceRange {
    pub fn alpha(&self, distance: f32) -> f32 {
        if self.end == 0.0 && self.start == 0.0 || distance <= self.start {
            1.0
        } else if distance >= self.end {
            0.0
        } else {
            (self.end - distance) / (self.end - self.start)
        }
    }

    pub fn scaled(self, by: f32) -> Self {
        Self { start: self.start * by, end: self.end * by }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_rate_frames_are_gated_and_late_frames_do_not_catch_up() {
        let mut gate = StepGate::default();
        assert!(!gate.due(1.0 / 120.0));
        assert!(gate.due(1.0 / 120.0));
        assert!(gate.due(4.0 / 60.0));
        assert!(!gate.due(1.0 / 120.0));
        assert!(gate.due(0.0));
    }

    #[test]
    fn halo4_holds_at_one_under_budget_and_recovers_below_that() {
        let rules = BudgetRules {
            limit: 4,
            over_twice: 1.1,
            over: 1.01,
            restore: BudgetRestore::Blend { keep: 0.99, add: 0.01 },
            least: 1.0,
            most: f32::MAX,
            dead_band: 1,
        };
        let mut budget = BudgetState::default();
        budget.step(9, &rules);
        assert_eq!(budget.scale, 1.1);
        budget.step(4, &rules);
        budget.step(3, &rules);
        assert_eq!(budget.scale, 1.1);
        budget.step(2, &rules);
        assert!(budget.scale < 1.1 && budget.scale >= 1.0);
    }

    #[test]
    fn only_missing_fields_get_defaults() {
        let raw = ThrottleSet { effect_lod_scale: Some(0.9), max_shadow_casters: Some(0), ..ThrottleSet::default() };
        let level = LevelThrottles::from_set(Some(GameId::Halo3Odst), raw);
        assert_eq!(level.shadow_casters, 0);
        assert_eq!(level.set.effect_lod_scale, Some(0.9));
        assert_eq!(level.rerender_lights, 2);
        assert_eq!(level.inline_lights, 6);
        assert_eq!(level.anisotropy_level(), 1.0);
    }
}
