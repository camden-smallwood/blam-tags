//! The one rule set for random inputs: which of the numbers a running thing holds (its "correlations") each `random` input of a tag
//! reads. The definition keeps the slot, the running world the number.

use crate::effects::particles::property::{EditableProperty, ParticleInput, PropertyInput};

/// One kind of `random` in an input list: a particle's own, its system's, a profile's.
#[derive(Debug, Clone, Copy)]
pub struct RandomInput<I: 'static> {
    /// What the tag says: `particle random`.
    pub random: I,
    /// The numbers it stands for, lowest state first: `particle correlation 1` on.
    pub seeds: &'static [I],
    /// Which of them are handed out again, in turn, when all are taken. Empty: the input reads nothing.
    pub reuse: &'static [I],
}

/// An input list whose randoms [`allocate_seeds`] can hand out.
pub trait SeededInput: PropertyInput + PartialEq + 'static {
    const RANDOMS: &'static [RandomInput<Self>];
    /// Whether what a constant property names counts as taken. Halo 4's tracers leave it out.
    const CONSTANTS_TAKE: bool = true;

    /// The input's bit in a mask of taken states; 0 for what is no seed. An input list with more in its mask gives its own.
    fn state_bit(self) -> u32 {
        Self::RANDOMS.iter().flat_map(|kind| kind.seeds).position(|seed| *seed == self).map_or(0, |at| 1 << at)
    }

    /// What it reads after the postprocess, where that is something else than its name says.
    fn kept(self, _rule: SeedRule) -> Self {
        self
    }
}

/// How the load step of a group hands the numbers out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedRule {
    /// Halo 2's particles: one after the other from the first, whatever the tag names itself; an unread range takes one too.
    InTurnHalo2,
    /// Halo 3's and ODST's emitters (`effect_postprocess`, Halo 3 MCC Sapien 0x1405BFAF0, ODST 0x140645E30): their allocator
    /// (0x1406DD320, ODST 0x14076C980) gives the state after the highest one in the mask, which is built as they go: what a
    /// property names itself is not marked first. A range takes one only when the function is ranged, a modifier only when there is
    /// one. Past the last state of its kind it hands that kind's states out again in order (tables 0x140FD9BF8 and 0x140FD9C18, ODST
    /// 0x141097988 and 0x1410979A8) by one counter for both kinds (dword_14465354C, ODST dword_143F843BC), from 0. `particle
    /// rotation` reads the 0 their `update_states_internal` writes (halo3.dll 0x180221B18, ODST 0x1406D46B0).
    InTurn,
    /// Halo 3's and ODST's particles (Halo 3 MCC Sapien 0x1405C17E0): the same, with every property's own states marked first
    /// (0x140741F50 for each of the seven).
    InTurnMarked,
    /// The parameters of one of their movement controllers (Halo 3 MCC Sapien 0x1405C2DF0, ODST 0x140649110): the same, with a mask
    /// for each controller from nothing, and each parameter's own states marked just before its randoms get theirs (0x140742100).
    InTurnEach,
    /// Reach's, Halo 4's and H2A's particles (Reach tool 0x14106CFA0): the highest one free, all properties' own states taken first.
    HighestFree,
    /// The parameters of one of their movement controllers (`fully_index_parameters_and_postprocess`, Reach tool 0x140DD92D0): the
    /// same, but each parameter's own states are taken just before its randoms get theirs.
    HighestFreeEach,
    /// Trails, light volumes and tracers of Halo 3 on: the one after the highest taken, all properties' own states taken first
    /// (Halo 3 0x1406E00D0, ODST 0x14076F9A0, Reach tool 0x14106F5E0, Halo 4 X 0x8382B928).
    AfterHighest,
}

impl SeedRule {
    /// Whether all properties' own states are taken before any random is given one.
    fn marks_first(self) -> bool {
        matches!(self, Self::HighestFree | Self::AfterHighest | Self::InTurnMarked)
    }

    /// Whether each property's own states are taken just before its randoms are given theirs.
    fn marks_each(self) -> bool {
        matches!(self, Self::HighestFreeEach | Self::InTurnEach)
    }

    /// Halo 3's and ODST's allocator, whose reuses go round the states in order.
    fn halo3(self) -> bool {
        matches!(self, Self::InTurn | Self::InTurnMarked | Self::InTurnEach)
    }
}

/// Where the shipped Reach tool's counter of reuses starts (`dword_1428F5DE4`). Every game counts on over all the tags of a session, so
/// which seed is shared depends on the order of loading; here each allocation starts anew, so a tag always gives the same slots.
const FIRST_REUSE: usize = 4;

/// What a property reads: its input, its range when the function is ranged, its modifier when it has one.
fn states_of<I: SeededInput>(property: &EditableProperty<I>) -> u32 {
    if !I::CONSTANTS_TAKE && property.function.is_constant() {
        return 0;
    }
    let range = if property.function.is_ranged() { property.range.state_bit() } else { 0 };
    let modifier = if property.adds.is_some() { property.modifier.state_bit() } else { 0 };
    property.input.state_bit() | range | modifier
}

/// Gives each `random` input of `properties`, in their order, a number of its own: first the input, then the range, then the modifier.
/// A constant takes none; an unranged function's range and an absent modifier take none (but [`SeedRule::InTurnHalo2`]'s ranges).
/// `used`: states taken before (another tag's, by [`SeededInput::state_bit`]). Returns the mask with everything taken now.
pub fn allocate_seeds<I: SeededInput>(properties: &mut [&mut EditableProperty<I>], rule: SeedRule, used: u32) -> u32 {
    let names = I::RANDOMS.iter().fold(0, |bits, kind| bits | kind.random.state_bit());
    let mut taken = Taken { used: used & !names, turns: vec![0; I::RANDOMS.len()], reuses: 0, rule };
    if rule.marks_first() {
        taken.used |= properties.iter().fold(0, |bits, property| bits | states_of(property)) & !names;
    }
    for property in properties {
        if rule.marks_each() {
            taken.used |= states_of(property) & !names;
        }
        if property.function.is_constant() {
            continue;
        }
        let ranged = rule == SeedRule::InTurnHalo2 || property.function.is_ranged();
        taken.give(&mut property.input);
        if ranged {
            taken.give(&mut property.range);
        }
        if property.adds.is_some() {
            taken.give(&mut property.modifier);
        }
    }
    taken.used
}

struct Taken {
    used: u32,
    /// Handed out so far, by kind of random.
    turns: Vec<usize>,
    /// One counter for all kinds.
    reuses: usize,
    rule: SeedRule,
}

impl Taken {
    fn give<I: SeededInput>(&mut self, input: &mut I) {
        *input = input.kept(self.rule);
        let Some(at) = I::RANDOMS.iter().position(|kind| kind.random == *input) else { return };
        let kind = &I::RANDOMS[at];
        let is_taken = |seed: &I| self.used & seed.state_bit() != 0;
        let free = match self.rule {
            SeedRule::InTurnHalo2 => {
                let turn = self.turns[at];
                self.turns[at] += 1;
                kind.seeds.get(turn % kind.seeds.len().max(1)).copied()
            }
            SeedRule::HighestFree | SeedRule::HighestFreeEach => kind.seeds.iter().rev().copied().find(|seed| !is_taken(seed)),
            SeedRule::AfterHighest | SeedRule::InTurn | SeedRule::InTurnMarked | SeedRule::InTurnEach => {
                kind.seeds.get(kind.seeds.iter().rposition(is_taken).map_or(0, |highest| highest + 1)).copied()
            }
        };
        *input = free.unwrap_or_else(|| {
            let (table, first) = match self.rule {
                rule if rule.halo3() => (kind.seeds, 0),
                SeedRule::AfterHighest => (kind.reuse, 0),
                _ => (kind.reuse, FIRST_REUSE),
            };
            let again = table.get((first + self.reuses) % table.len().max(1)).copied();
            self.reuses += 1;
            again.unwrap_or(I::UNSET)
        });
        self.used |= input.state_bit();
    }
}

impl SeededInput for ParticleInput {
    /// The reuse tables are Reach tool's, 0x141FFF3C0 (states 22, 7, 23, 6, 24, 5, 25, 4) and 0x141FFF3E0 (27, 26, 9, 8).
    const RANDOMS: &'static [RandomInput<Self>] = {
        use ParticleInput::{Random, Seed, SystemRandom, SystemSeed};
        &[
            RandomInput {
                random: Random,
                seeds: &[Seed(0), Seed(1), Seed(2), Seed(3), Seed(4), Seed(5), Seed(6), Seed(7)],
                reuse: &[Seed(4), Seed(3), Seed(5), Seed(2), Seed(6), Seed(1), Seed(7), Seed(0)],
            },
            RandomInput {
                random: SystemRandom,
                seeds: &[SystemSeed(0), SystemSeed(1), SystemSeed(2), SystemSeed(3)],
                reuse: &[SystemSeed(3), SystemSeed(2), SystemSeed(1), SystemSeed(0)],
            },
        ]
    };

    /// Reach's `particle_state_list.hlsl` numbers, which a particle's mask of used states is in.
    fn state_bit(self) -> u32 {
        ParticleInput::state_bit(self)
    }

    fn kept(self, rule: SeedRule) -> Self {
        if self == Self::Rotation && rule != SeedRule::InTurnHalo2 { Self::Other } else { self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ParticleInput::{Age, Lod, Random, Rotation, Seed, SystemRandom, SystemSeed};

    /// An unranged identity curve with distinct clamp endpoints.
    fn property(input: ParticleInput, range: ParticleInput, modifier: Option<ParticleInput>) -> EditableProperty<ParticleInput> {
        use blam_tags::TagFunction;
        use blam_tags::tag_function::{FunctionType, H2Function};
        let mut function = H2Function::new(FunctionType::Identity);
        function.set_clamp_range(0.0, 1.0).expect("a scalar function");
        let function = std::sync::Arc::new(TagFunction::H2(function));
        EditableProperty { input, range, adds: modifier.map(|_| true), modifier: modifier.unwrap_or(ParticleInput::Other), function, ends: [[0.0; 3]; 2], scale: 1.0 }
    }

    /// What the tag names itself is never handed out by the later rules, and always by the oldest.
    #[test]
    fn a_named_seed_is_left_alone() {
        let run = |rule| {
            let mut properties = [property(Random, Lod, None), property(Seed(7), Lod, Some(SystemRandom)), property(Random, Lod, None)];
            allocate_seeds(&mut properties.iter_mut().collect::<Vec<_>>(), rule, 0);
            properties.map(|property| (property.input, property.modifier))
        };
        assert_eq!(run(SeedRule::HighestFree).map(|(input, _)| input), [Seed(6), Seed(7), Seed(5)]);
        assert_eq!(run(SeedRule::HighestFree)[1].1, SystemSeed(3));
        // After the highest: none is left, so the reuses go round.
        assert_eq!(run(SeedRule::AfterHighest).map(|(input, _)| input), [Seed(4), Seed(7), Seed(3)]);
        assert_eq!(run(SeedRule::InTurn).map(|(input, _)| input), [Seed(0), Seed(7), Seed(1)]);
    }

    /// An unread range takes a seed only in Halo 2. Halo 3 MCC Sapien's
    /// `effect_postprocess` (0x1405BFAF0) seeds a range only when 0x1404746A0
    /// says the function is ranged.
    #[test]
    fn only_halo2_gives_an_unread_range_a_seed() {
        for (rule, given) in [(SeedRule::InTurnHalo2, (Seed(0), Seed(1))), (SeedRule::InTurn, (Random, Seed(0))), (SeedRule::AfterHighest, (Random, Seed(0)))] {
            let mut read = [property(Age, Random, None), property(Random, Lod, None)];
            allocate_seeds(&mut read.iter_mut().collect::<Vec<_>>(), rule, 0);
            assert_eq!((read[0].range, read[1].input), given, "{rule:?}");
        }
    }

    /// Halo 3's emitter marks nothing a property names before handing out the
    /// state after the highest (0x1405BFAF0 only ORs in the particle's mask);
    /// its particle marks all seven properties' states first (0x1405C17E0,
    /// 0x140741F50); a movement controller marks each parameter's just before
    /// seeding it (0x1405C2DF0, 0x140742100).
    #[test]
    fn halo3_marks_named_seeds_as_its_postprocess_does() {
        let named_between = || vec![property(Random, Lod, None), property(Seed(2), Lod, None), property(Random, Lod, None)];
        assert_eq!(given(named_between(), SeedRule::InTurn).0, [Seed(0), Seed(2), Seed(1)]);
        assert_eq!(given(named_between(), SeedRule::InTurnMarked).0, [Seed(3), Seed(2), Seed(4)]);
        assert_eq!(given(named_between(), SeedRule::InTurnEach).0, [Seed(0), Seed(2), Seed(3)]);

        let named_with_modifier = || property(SystemSeed(2), Lod, Some(SystemRandom));
        let modifier = |rule| {
            let mut read = named_with_modifier();
            allocate_seeds(&mut [&mut read], rule, 0);
            read.modifier
        };
        assert_eq!(modifier(SeedRule::InTurn), SystemSeed(0));
        assert_eq!(modifier(SeedRule::InTurnEach), SystemSeed(3));
    }

    #[test]
    fn only_halo2_reads_a_particles_rotation() {
        for (rule, kept) in [(SeedRule::InTurnHalo2, Rotation), (SeedRule::InTurn, ParticleInput::Other), (SeedRule::HighestFree, ParticleInput::Other)] {
            let mut read = property(Rotation, Lod, None);
            allocate_seeds(&mut [&mut read], rule, 0);
            assert_eq!(read.input, kept);
        }
    }

    /// The inputs `rule` gives `properties`, in order.
    fn given(mut properties: Vec<EditableProperty<ParticleInput>>, rule: SeedRule) -> (Vec<ParticleInput>, u32) {
        let used = allocate_seeds(&mut properties.iter_mut().collect::<Vec<_>>(), rule, 0);
        (properties.iter().map(|property| property.input).collect(), used)
    }

    /// Halo 3's randoms take the seeds one after the other, and past the last
    /// of their kind start again at the first. Halo 3 MCC Sapien 0x1406DD320
    /// hands out the state after the highest taken (4 to 7, then 21 to 24), so
    /// a run with nothing named goes in turn; when all eight are taken it reuses
    /// from the table at 0x140FD9BF8 by a counter that starts at 0.
    #[test]
    fn randoms_take_seeds_in_turn_and_wrap() {
        let randoms = |input, count| (0..count).map(|_| property(input, Lod, None)).collect::<Vec<_>>();
        let (particle, _) = given(randoms(Random, 9), SeedRule::InTurn);
        assert_eq!(particle, [Seed(0), Seed(1), Seed(2), Seed(3), Seed(4), Seed(5), Seed(6), Seed(7), Seed(0)]);
        let (system, _) = given(randoms(SystemRandom, 5), SeedRule::InTurn);
        assert_eq!(system, [SystemSeed(0), SystemSeed(1), SystemSeed(2), SystemSeed(3), SystemSeed(0)]);
        let (mixed, _) = given(vec![property(Random, Lod, None), property(Age, Lod, None), property(Random, Lod, None)], SeedRule::InTurn);
        assert_eq!(mixed, [Seed(0), Age, Seed(1)]);
        // One counter for both kinds: the ninth particle random took the first
        // reuse, so the fifth system random takes the second.
        let (both, _) = given(randoms(Random, 9).into_iter().chain(randoms(SystemRandom, 5)).collect(), SeedRule::InTurn);
        assert_eq!(both[8..], [Seed(0), SystemSeed(0), SystemSeed(1), SystemSeed(2), SystemSeed(3), SystemSeed(1)]);
    }

    /// Reach MCC Sapien 0x1409290E0: the highest free particle state of 4 to 7
    /// and 22 to 25, then the reuse table at 0x141A9E840 (22, 7, 23, 6, 24, 5,
    /// 25, 4) from its counter, which starts at 4 (dword_1422E2084).
    #[test]
    fn reach_hands_out_the_highest_free_seed_then_reuses_from_the_fifth() {
        let (taken, _) = given((0..10).map(|_| property(Random, Lod, None)).collect(), SeedRule::HighestFree);
        assert_eq!(
            taken,
            [Seed(7), Seed(6), Seed(5), Seed(4), Seed(3), Seed(2), Seed(1), Seed(0), Seed(6), Seed(1)],
            "states 25 to 22, 7 to 4, then the table's 24 and 5"
        );
    }

    /// A movement controller's parameters (`fully_index_parameters_and_postprocess`)
    /// mark each parameter's own states just before its randoms are seeded: a
    /// parameter reading `system correlation 2` (state 9) keeps 9 from its own
    /// modifier, but not from a parameter seeded before it.
    #[test]
    fn a_reach_controller_marks_each_parameter_before_seeding_it() {
        let random = || property(SystemRandom, SystemRandom, None);
        let named = property(SystemSeed(1), SystemRandom, Some(SystemRandom));
        let (_, used) = given(vec![random(), random(), named.clone()], SeedRule::HighestFreeEach);
        let mut parameters = [random(), random(), named];
        allocate_seeds(&mut parameters.iter_mut().collect::<Vec<_>>(), SeedRule::HighestFreeEach, 0);
        assert_eq!(parameters.each_ref().map(|parameter| parameter.input), [SystemSeed(3), SystemSeed(2), SystemSeed(1)]);
        assert_eq!(parameters[2].modifier, SystemSeed(0), "state 8, since 9 is the parameter's own");
        let states = [27, 26, 9, 8].iter().fold(0, |used, state| used | 1 << state);
        assert_eq!(used, states);

        // Read by name last, state 27 is still free for the first parameter;
        // marked up front, as the emitter's properties are, it is not.
        let last = || property(SystemSeed(3), Lod, None);
        let (each, _) = given(vec![random(), random(), last()], SeedRule::HighestFreeEach);
        assert_eq!(each, [SystemSeed(3), SystemSeed(2), SystemSeed(3)]);
        let (front, _) = given(vec![random(), random(), last()], SeedRule::HighestFree);
        assert_eq!(front, [SystemSeed(2), SystemSeed(1), SystemSeed(3)]);
    }
}
