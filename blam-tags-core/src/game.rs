//! Engine/game identity for a tag and the asset-format versions each
//! game uses.
//!
//! This is the single dispatch point for engine-specific asset
//! extraction: it decides which tag-structure reader to use and which
//! JMS/ASS text-format version to emit. The classic engines (Halo CE,
//! Halo 2) carry their own older render/collision tag structures and
//! older JMS/ASS versions; the gen3+ MCC engines (Halo 3, ODST, Reach,
//! Halo 4, H2A) share one structure and one version pair.

use crate::tag_files::tag_files_dx9::ClassicEngine;
use crate::tag_files::single_tag_file::TagFile;

/// The Halo game (engine generation) a tag belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Game {
    /// Halo 1 / Combat Evolved (Anniversary). `gbxmodel` render geometry,
    /// JMS version 8200, no ASS (its BSP source is also JMS).
    Halo1,
    /// Halo 2. `render_model` (section-based) geometry, JMS version 8210,
    /// ASS version 2.
    Halo2,
    /// Halo 3 and the later gen3/gen4 MCC engines (ODST, Reach, Halo 4,
    /// H2A) — they share `render_model` (per-mesh-temporary) geometry,
    /// JMS version 8213, and ASS version 7.
    Halo3,
}

/// Which game a tag set belongs to, identified by its game id: the editing
/// kit folder name (`"halo4_mcc"`), or `"haloce_evolved"` for Halo: Campaign
/// Evolved.
///
/// This is a *different axis* from [`Game`]: [`Game`] is the tag-format
/// generation derived from the tag bytes, and H3, ODST, Reach, H4 and H2A all
/// share `Game::Halo3` because their `render_model`/JMS/ASS structures are
/// identical. The game id captures which of those engines a tag set is for —
/// a distinction the tag bytes don't encode, but that matters for engine
/// details like the HDR tonemap (H3/Reach use a cubic curve, H4 a Hable
/// filmic). It comes from the loading context (the editing kit or the
/// installed game), not the tag, so it's parsed from the game-id string
/// rather than `of(tag)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GameId {
    /// Halo: Combat Evolved in MCC (`haloce_mcc`): classic big-endian tags.
    HaloCe,
    /// Halo 2 in MCC (`halo2_mcc`): classic tags.
    Halo2,
    /// Halo 2 Anniversary Multiplayer (`halo2amp_mcc`).
    Halo2Amp,
    /// Halo 3 (`halo3_mcc`).
    Halo3,
    /// Halo 3: ODST (`halo3odst_mcc`).
    Halo3Odst,
    /// Halo: Reach (`haloreach_mcc`).
    HaloReach,
    /// Halo 4 (`halo4_mcc`).
    Halo4,
    /// Halo: Campaign Evolved (`haloce_evolved`): Reach-format tags, little
    /// endian, stored in Unreal IoStore containers. Not Halo CE in MCC.
    CampaignEvolved,
    /// Halo 5: Guardians (`halo5_guardians`, its definitions folder and
    /// `_meta.json` game): extracted native `ucsh` tags, read and patched in
    /// place (see the `halo5` module, built with the `halo5` feature), never
    /// created. It has no editing kit, no MCC tools and no installed game
    /// to mount, so it is not in [`GameId::ALL`].
    Halo5,
    /// Halo: Combat Evolved as its 1999 tools wrote it (`haloce_speartest`,
    /// "Speartest"): classic tags in the
    /// [`HaloCeSpeartest`](ClassicEngine::HaloCeSpeartest) form, in a folder
    /// per group and named without an extension. No kit of MCC's reads them,
    /// so it is not in [`GameId::ALL`].
    HaloCeSpeartest,
}

impl GameId {
    /// Every game that has an editing kit or an installed game to load, in
    /// release order (Campaign Evolved last). [`GameId::Halo5`] and
    /// [`GameId::HaloCeSpeartest`] are not here: their tags are only ever
    /// opened as extracted files, so lists of kits, tools, emblems or installs
    /// leave them out. [`GameId::from_id`] still reads their ids.
    pub const ALL: [GameId; 8] = [
        GameId::HaloCe,
        GameId::Halo2,
        GameId::Halo2Amp,
        GameId::Halo3,
        GameId::Halo3Odst,
        GameId::HaloReach,
        GameId::Halo4,
        GameId::CampaignEvolved,
    ];

    /// Parse a game id (`"halo4_mcc"`, `"haloce_evolved"`). Exact and
    /// case-sensitive, as ids are written; `None` for anything else.
    pub fn from_id(id: &str) -> Option<GameId> {
        GameId::ALL.into_iter().chain([GameId::Halo5, GameId::HaloCeSpeartest]).find(|game| game.as_str() == id)
    }

    /// The game id, as [`GameId::from_id`] reads it.
    pub const fn as_str(self) -> &'static str {
        match self {
            GameId::HaloCe => "haloce_mcc",
            GameId::Halo2 => "halo2_mcc",
            GameId::Halo2Amp => "halo2amp_mcc",
            GameId::Halo3 => "halo3_mcc",
            GameId::Halo3Odst => "halo3odst_mcc",
            GameId::HaloReach => "haloreach_mcc",
            GameId::Halo4 => "halo4_mcc",
            GameId::CampaignEvolved => "haloce_evolved",
            GameId::Halo5 => "halo5_guardians",
            GameId::HaloCeSpeartest => crate::tag_files::tag_files_dx9::SPEARTEST_DEFINITIONS,
        }
    }

    /// The tag-format generation this game's tags use. Halo 5 reads as
    /// [`Game::Halo3`], as [`Game::of`] classifies its tags: not classic.
    pub fn generation(self) -> Game {
        match self {
            GameId::HaloCe | GameId::HaloCeSpeartest => Game::Halo1,
            GameId::Halo2 => Game::Halo2,
            _ => Game::Halo3,
        }
    }

    /// Whether this game's tags are classic (Halo CE, 1999 or MCC, or Halo 2):
    /// headers and layouts that predate the self-describing MCC format.
    pub fn is_classic(self) -> bool {
        matches!(self, GameId::HaloCe | GameId::Halo2 | GameId::HaloCeSpeartest)
    }

    /// Which `blay` payload version this game's layout writer emits: 4 for
    /// Halo 4 and Halo 2 Anniversary Multiplayer, 3 for every other game.
    /// (Halo 5 tags save by patching their native bytes and never write a
    /// layout; 3 is only the default.)
    /// A constant in each engine's writer, not in the schema; see the
    /// measurements on the definitions importer's `persist_layout_version`.
    pub fn layout_version(self) -> u32 {
        match self {
            GameId::Halo4 | GameId::Halo2Amp => 4,
            _ => 3,
        }
    }

    /// The classic engine this game's tags are written in: Halo CE's, or Halo
    /// 2's current (`Halo2V4`) layout, the one MCC's tools write. `None` for
    /// the games that are not [classic](GameId::is_classic).
    pub fn classic_engine(self) -> Option<crate::tag_files::tag_files_dx9::ClassicEngine> {
        match self {
            GameId::HaloCe => Some(crate::tag_files::tag_files_dx9::ClassicEngine::HaloCe),
            GameId::Halo2 => Some(crate::tag_files::tag_files_dx9::ClassicEngine::Halo2V4),
            GameId::HaloCeSpeartest => Some(crate::tag_files::tag_files_dx9::ClassicEngine::HaloCeSpeartest),
            _ => None,
        }
    }

    /// Whether this is Halo: Campaign Evolved.
    pub fn is_campaign_evolved(self) -> bool {
        self == GameId::CampaignEvolved
    }

    /// The engine family whose code this game's runs; `None` for a game with
    /// no MCC engine of its own to follow (Campaign Evolved, Halo 5, the 1999
    /// Halo CE).
    pub fn family(self) -> Option<GameFamily> {
        match self {
            GameId::HaloCe => Some(GameFamily::Halo1),
            GameId::Halo2 => Some(GameFamily::Halo2),
            GameId::Halo3 | GameId::Halo3Odst => Some(GameFamily::Halo3),
            GameId::HaloReach => Some(GameFamily::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(GameFamily::Halo4),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }
}

/// The engine generations whose code differs ([`GameId::family`]): one family
/// serves several games where their engine code is the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GameFamily {
    /// Halo CE.
    Halo1,
    /// Halo 2.
    Halo2,
    /// Halo 3 and ODST.
    Halo3,
    /// Halo: Reach.
    Reach,
    /// Halo 4 and Halo 2 Anniversary Multiplayer.
    Halo4,
}

impl GameFamily {
    /// Halo CE's or Halo 2's: the families whose engines draw through D3D9
    /// (the `_dx9` files); the others are gen3.
    pub fn is_dx9(self) -> bool {
        matches!(self, GameFamily::Halo1 | GameFamily::Halo2)
    }
}

/// A set of games: a bit per [`GameId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameSet(u32);

impl GameSet {
    const fn bit(game: GameId) -> u32 {
        1 << (game as u32)
    }

    pub const NONE: GameSet = GameSet(0);
    /// The seven MCC games.
    pub const ALL: GameSet = GameSet::from_games(&[
        GameId::HaloCe,
        GameId::Halo2,
        GameId::Halo2Amp,
        GameId::Halo3,
        GameId::Halo3Odst,
        GameId::HaloReach,
        GameId::Halo4,
    ]);
    /// Halo 4 and Halo 2 Anniversary Multiplayer, which runs on its engine.
    pub const H4: GameSet = GameSet::from_games(&[GameId::Halo4, GameId::Halo2Amp]);
    /// Every MCC game but Halo CE.
    pub const H2_ON: GameSet = GameSet::ALL.without(GameId::HaloCe);
    /// Halo 3 and its descendants (ODST, Reach, Halo 4, Halo 2 Anniversary
    /// Multiplayer).
    pub const H3_ON: GameSet = GameSet::H2_ON.without(GameId::Halo2);

    pub const fn from_games(games: &[GameId]) -> GameSet {
        let mut mask = 0;
        let mut i = 0;
        while i < games.len() {
            mask |= GameSet::bit(games[i]);
            i += 1;
        }
        GameSet(mask)
    }

    pub const fn with(self, game: GameId) -> GameSet {
        GameSet(self.0 | GameSet::bit(game))
    }

    pub const fn without(self, game: GameId) -> GameSet {
        GameSet(self.0 & !GameSet::bit(game))
    }

    pub const fn contains(self, game: GameId) -> bool {
        self.0 & GameSet::bit(game) != 0
    }

    /// Whether something made for these games is there for tags of `game`.
    /// Tags whose game is not known get only what all of [`GameSet::ALL`]
    /// have.
    pub fn admits(self, game: Option<GameId>) -> bool {
        match game {
            Some(game) => self.contains(game),
            None => self.0 & GameSet::ALL.0 == GameSet::ALL.0,
        }
    }
}

impl std::fmt::Display for GameId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Written as its game id string, the same text prefs and `_meta.json` hold.
impl serde::Serialize for GameId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Read from its game id string; an id [`GameId::from_id`] does not know is
/// an error naming it (read `Option<GameId>` or a `String` where newer ids
/// must survive).
impl<'de> serde::Deserialize<'de> for GameId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<GameId, D::Error> {
        let id = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        GameId::from_id(&id).ok_or_else(|| serde::de::Error::custom(UnknownGameId(id.into_owned())))
    }
}

impl std::str::FromStr for GameId {
    type Err = UnknownGameId;

    fn from_str(id: &str) -> Result<GameId, UnknownGameId> {
        GameId::from_id(id).ok_or_else(|| UnknownGameId(id.to_owned()))
    }
}

/// A game id that [`GameId::from_id`] does not know.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownGameId(pub String);

impl std::fmt::Display for UnknownGameId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown game id `{}`", self.0)
    }
}

impl std::error::Error for UnknownGameId {}

impl Game {
    /// Classify a tag by its container engine: classic Halo CE (and its 1999
    /// Speartest form) → Halo1,
    /// classic Halo 2 (any sub-version) → Halo2, MCC self-describing →
    /// Halo3.
    pub fn of(tag: &TagFile) -> Game {
        match tag.classic_engine() {
            Some(ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest) => Game::Halo1,
            Some(_) => Game::Halo2,
            None => Game::Halo3,
        }
    }

    /// The JMS text-format version this game's tools read/write.
    pub fn jms_version(self) -> u16 {
        match self {
            Game::Halo1 => 8200,
            Game::Halo2 => 8210,
            Game::Halo3 => 8213,
        }
    }

    /// The ASS text-format version, or `None` for Halo 1 (no ASS format —
    /// Halo 1 BSP source is JMS).
    pub fn ass_version(self) -> Option<u16> {
        match self {
            Game::Halo1 => None,
            Game::Halo2 => Some(2),
            Game::Halo3 => Some(7),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Game, GameFamily, GameId, GameSet};

    #[test]
    fn every_game_id_reads_back_as_itself() {
        let every: Vec<GameId> = GameId::ALL.into_iter().chain([GameId::Halo5, GameId::HaloCeSpeartest]).collect();
        for &game in &every {
            assert_eq!(GameId::from_id(game.as_str()), Some(game));
            assert_eq!(game.to_string().parse::<GameId>(), Ok(game));
            let json = serde_json::to_string(&game).unwrap();
            assert_eq!(json, format!("\"{}\"", game.as_str()));
            assert_eq!(serde_json::from_str::<GameId>(&json).unwrap(), game);
        }
        let ids: std::collections::HashSet<_> = every.iter().map(|g| g.as_str()).collect();
        assert_eq!(ids.len(), every.len());
        assert_eq!(GameId::Halo5.as_str(), crate::text::HALO5_DEFINITIONS);
    }

    #[test]
    fn halo_5_is_read_but_not_listed_with_the_kit_games() {
        assert_eq!(GameId::from_id("halo5_guardians"), Some(GameId::Halo5));
        assert!(!GameId::ALL.contains(&GameId::Halo5));
        assert!(!GameId::Halo5.is_classic());
        assert_eq!(GameId::Halo5.generation(), Game::Halo3);
    }

    #[test]
    fn an_unknown_id_fails_to_deserialize_and_names_itself() {
        let error = serde_json::from_str::<GameId>("\"halo6_mcc\"").unwrap_err();
        assert!(error.to_string().contains("halo6_mcc"), "{error}");
    }

    #[test]
    fn an_unknown_or_differently_cased_id_is_refused() {
        assert_eq!(GameId::from_id("halo5_mcc"), None);
        assert_eq!(GameId::from_id("HALO3_MCC"), None);
        assert_eq!(GameId::from_id(""), None);
        assert!("halo5_mcc".parse::<GameId>().is_err());
    }

    #[test]
    fn only_halo_ce_and_halo_2_are_classic() {
        let classic: Vec<_> = GameId::ALL.into_iter().filter(|g| g.is_classic()).collect();
        assert_eq!(classic, [GameId::HaloCe, GameId::Halo2]);
        assert_eq!(GameId::HaloCe.generation(), Game::Halo1);
        assert_eq!(GameId::Halo2.generation(), Game::Halo2);
        assert_eq!(GameId::CampaignEvolved.generation(), Game::Halo3);
        assert!(GameId::CampaignEvolved.is_campaign_evolved());
        assert!(!GameId::HaloCe.is_campaign_evolved());
    }

    #[test]
    fn a_set_admits_its_games_and_an_unknown_game_only_if_it_has_all() {
        assert!(GameSet::H4.contains(GameId::Halo2Amp) && !GameSet::H4.contains(GameId::HaloReach));
        assert!(GameSet::H3_ON.contains(GameId::Halo3Odst) && !GameSet::H3_ON.contains(GameId::Halo2));
        assert!(!GameSet::ALL.contains(GameId::CampaignEvolved) && !GameSet::ALL.contains(GameId::Halo5));
        assert_eq!(GameSet::NONE.with(GameId::Halo4).without(GameId::Halo4), GameSet::NONE);
        assert!(GameSet::ALL.with(GameId::CampaignEvolved).admits(None) && !GameSet::H2_ON.admits(None));
        assert!(GameSet::H2_ON.admits(Some(GameId::Halo2)) && !GameSet::H2_ON.admits(Some(GameId::HaloCe)));
    }

    #[test]
    fn every_kit_game_has_a_family_and_the_others_none() {
        assert_eq!(GameId::Halo3Odst.family(), Some(GameFamily::Halo3));
        assert_eq!(GameId::Halo2Amp.family(), Some(GameFamily::Halo4));
        assert_eq!(GameId::CampaignEvolved.family(), None);
        assert_eq!(GameId::Halo5.family(), None);
        assert!(GameFamily::Halo2.is_dx9() && !GameFamily::Halo3.is_dx9());
    }
}
