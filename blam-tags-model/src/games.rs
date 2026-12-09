//! The games whose definitions are merged, and how each is read.

/// An MCC game with tag definitions in `definitions/<dir>/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum Game {
    Halo1,
    Halo2,
    Halo3,
    Halo3Odst,
    HaloReach,
    Halo4,
    Halo2Amp,
}

impl Game {
    /// Every game, oldest first. The order is also the order a merged
    /// field's per-game names are listed in.
    pub const ALL: [Game; 7] = [
        Game::Halo1,
        Game::Halo2,
        Game::Halo3,
        Game::Halo3Odst,
        Game::HaloReach,
        Game::Halo4,
        Game::Halo2Amp,
    ];

    /// The folder under `definitions/`.
    pub fn dir(self) -> &'static str {
        match self {
            Game::Halo1 => "haloce_mcc",
            Game::Halo2 => "halo2_mcc",
            Game::Halo3 => "halo3_mcc",
            Game::Halo3Odst => "halo3odst_mcc",
            Game::HaloReach => "haloreach_mcc",
            Game::Halo4 => "halo4_mcc",
            Game::Halo2Amp => "halo2amp_mcc",
        }
    }

    /// A short name for reports and generated attributes.
    pub fn short(self) -> &'static str {
        match self {
            Game::Halo1 => "halo1",
            Game::Halo2 => "halo2",
            Game::Halo3 => "halo3",
            Game::Halo3Odst => "halo3odst",
            Game::HaloReach => "haloreach",
            Game::Halo4 => "halo4",
            Game::Halo2Amp => "halo2amp",
        }
    }

    /// Classic tags (CE, H2): flat bodies, and definitions dumped from the
    /// old tools, which carry no struct guids.
    pub fn is_classic(self) -> bool {
        matches!(self, Game::Halo1 | Game::Halo2)
    }

    /// Bit for a [`GameMask`].
    pub fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// A set of games.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GameMask(pub u8);

impl GameMask {
    pub fn insert(&mut self, game: Game) {
        self.0 |= game.bit();
    }

    pub fn contains(self, game: Game) -> bool {
        self.0 & game.bit() != 0
    }

    pub fn len(self) -> u32 {
        self.0.count_ones()
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The games in the set, oldest first.
    pub fn games(self) -> impl Iterator<Item = Game> {
        Game::ALL.into_iter().filter(move |g| self.contains(*g))
    }

    /// `halo3+haloreach`, for reports.
    pub fn describe(self) -> String {
        self.games().map(Game::short).collect::<Vec<_>>().join("+")
    }
}
