//! Where things hang on an object: a marker of its model, or its own place,
//! held by a node so that it follows the pose. Every game asks its objects one
//! question, "which markers of this name does the object draw" (Halo CE's
//! `object_get_marker_by_name`, later `object_get_markers_by_string_id`), and
//! every reader of the answer has its own rule for an empty name, for a name
//! the model lacks and for how many markers it takes. The question is
//! [`ObjectModel::find`]; the rules are data, one row per [`MarkerUse`] and
//! game.

use crate::game::game_rules::GameRules;
use crate::objects::object_definitions::ObjectModel;
use crate::objects::object_placement::ObjectIndex;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

/// A place on an object that follows its pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerAt {
    pub object: ObjectIndex,
    /// Index in `ObjectModel::markers`; `None`: a root or an origin.
    pub marker: Option<u16>,
    pub node: u16,
    /// In the node's space.
    pub local: [f32; 12],
    pub follow: Follow,
}

/// What of its node a place follows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Follow {
    /// Place and turn: a marker as the object's own things use it.
    #[default]
    Node,
    /// An effect location's `use parent position but world orientation`: the
    /// node gives its position alone, no turn and scale 1, and the marker's
    /// `local` place and axes are laid on that as if the node stood along the
    /// world's axes (`effect_get_node_matrix`: halo3.dll 0x180154CE0, Reach
    /// 360 0x82EB7100, Halo 4 Sapien 0x14064D2E0, Halo 2 Anniversary
    /// 0x14064B1C0).
    NodePosition,
    /// An effect location's `use world orientation`: the marker's place as it
    /// is posed, with the world's axes in place of its own (Halo 4 Sapien
    /// 0x140A5D510, Halo 2 Anniversary 0x140A5C05E).
    WorldPosition,
}

/// What a marker name means to one kind of reader in one game
/// (`GameRules::objects`, its `markers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkerRule {
    /// For an empty name.
    pub empty: MarkerFallback,
    /// For a name no drawn marker has.
    pub missing: MarkerFallback,
    /// At most so many markers of a name.
    pub most: u8,
}

/// The one place a reader gets where no marker answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerFallback {
    /// None: the thing isn't there.
    None,
    /// The object's own origin, held by node 0 as the default pose has it.
    Origin,
    /// Node 0 itself, posed: of the object that owns the thing, so a variant
    /// child's own and never its parent's (Halo 2 0x9C5970, Halo 3
    /// 0x140944640, ODST 0x1409DF950).
    Root,
}

/// Who asks for a marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerUse {
    Trail,
    Light,
    Flare,
    Particles,
    Child,
    EffectLocation,
    Sound,
    Antenna,
    Cloth,
}

impl MarkerRule {
    pub fn of(game: GameId, use_: MarkerUse) -> &'static MarkerRule {
        &GameRules::of(Some(game)).objects.markers.rows[use_ as usize]
    }
}

impl ObjectModel {
    /// The places `object`, which draws `permutations` of this model, gives
    /// for `name` (letter case aside) under `rule`: its markers in the game's
    /// search order, or the rule's fallback. A marker of a permutation the
    /// object doesn't draw is not there. An object without a model asks an
    /// empty `ObjectModel` and gets the fallbacks.
    pub fn find(
        &self,
        object: ObjectIndex,
        name: &str,
        permutations: &[Option<u16>],
        rule: &MarkerRule,
    ) -> Vec<MarkerAt> {
        // A marker without a name is nobody's answer to an empty name.
        let fallback = if name.is_empty() {
            rule.empty
        } else {
            let found: Vec<MarkerAt> = self
                .drawn_markers(name, permutations)
                .take(usize::from(rule.most))
                .map(|(index, marker)| MarkerAt {
                    object,
                    marker: Some(index),
                    node: marker.node,
                    local: marker.local,
                    follow: Follow::Node,
                })
                .collect();
            if !found.is_empty() {
                return found;
            }
            rule.missing
        };
        let local = match fallback {
            MarkerFallback::None => return Vec::new(),
            MarkerFallback::Origin => self.origin_on_node_zero(),
            MarkerFallback::Root => IDENTITY_TRANSFORM,
        };
        vec![MarkerAt { object, marker: None, node: 0, local, follow: Follow::Node }]
    }

    /// The object's origin in the space of node 0 at the default pose: what
    /// the node's inverse bind takes the origin's frame to.
    fn origin_on_node_zero(&self) -> [f32; 12] {
        self.nodes.first().map_or(IDENTITY_TRANSFORM, |node| {
            let rows = &node.inverse_bind;
            std::array::from_fn(|at| rows[at % 3][at / 3])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::render_model_markers::RenderModelPreviewNode;
    use crate::objects::object_definitions::ModelMarker;
    use blam_tags::math::matrix_math::translation;

    fn marker(name: &str, permutation: Option<u16>, node: u16, x: f32) -> ModelMarker {
        ModelMarker {
            group: name.to_owned(),
            region: permutation.map(|_| 0),
            permutation,
            node,
            frame: translation([x, 0.0, 0.0]),
            local: translation([x, 0.0, 0.0]),
        }
    }

    fn model(markers: Vec<ModelMarker>) -> ObjectModel {
        // Node 0 stands one unit above the object's origin.
        let node = RenderModelPreviewNode {
            inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]],
            ..Default::default()
        };
        ObjectModel { markers, nodes: vec![node].into(), ..Default::default() }
    }

    const OBJECT: ObjectIndex = ObjectIndex(7);

    /// `object_get_markers_by_string_id` in Halo 2: a name the model lacks is
    /// nothing, an empty one is node 0, and each reader stops at its count.
    #[test]
    fn halo2_readers_take_their_own_number_of_markers() {
        let ten = model((0..10).map(|at| marker("Exhaust", None, 2, at as f32)).collect());
        let count = |name: &str, use_| ten.find(OBJECT, name, &[], MarkerRule::of(GameId::Halo2, use_)).len();
        for use_ in [MarkerUse::Trail, MarkerUse::Light, MarkerUse::Flare] {
            assert_eq!(count("barrel", use_), 0, "{use_:?}");
            assert_eq!(count("", use_), 1, "{use_:?}");
        }
        assert_eq!(count("exhaust", MarkerUse::Trail), 4);
        assert_eq!(count("exhaust", MarkerUse::Light), 1);
        assert_eq!(count("exhaust", MarkerUse::Flare), 10);
    }

    /// A variant child of Halo 2, Halo 3 and ODST hangs on node 0 where the
    /// parent lacks its marker; Reach and later make no such child.
    #[test]
    fn a_missing_marker_is_the_root_for_a_halo_3_child_and_nothing_for_reachs() {
        let model = model(vec![marker("gun", None, 3, 1.0)]);
        let child = |game, name: &str| model.find(OBJECT, name, &[], MarkerRule::of(game, MarkerUse::Child));
        let root = MarkerAt { object: OBJECT, marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node };
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            assert_eq!(child(game, "turret"), [root], "{game:?}");
        }
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert!(child(game, "turret").is_empty(), "{game:?}");
        }
        let found = child(GameId::Halo3, "GUN");
        assert_eq!((found[0].marker, found[0].node, found[0].local[9]), (Some(0), 3, 1.0));
    }

    /// Only what the object draws: a marker of another permutation is not
    /// there, one of no region always is. Its index is the model's.
    #[test]
    fn a_marker_of_a_hidden_permutation_is_not_there() {
        let model = model(vec![marker("lamp", Some(0), 1, 1.0), marker("lamp", Some(1), 1, 2.0), marker("lamp", None, 1, 3.0)]);
        let all = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 16 };
        let at = |drawn: Option<u16>| -> Vec<Option<u16>> {
            model.find(OBJECT, "lamp", &[drawn], &all).iter().map(|found| found.marker).collect()
        };
        assert_eq!(at(Some(1)), [Some(1), Some(2)]);
        assert_eq!(at(None), [Some(2)]);
        assert!(model.find(OBJECT, "", &[None], &all).is_empty());
    }

    /// The origin and the root are two places where node 0 doesn't stand at
    /// the object's origin.
    #[test]
    fn the_origin_is_held_by_node_zero() {
        let rule = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::Root, most: 1 };
        let model = model(Vec::new());
        assert_eq!(model.find(OBJECT, "", &[], &rule)[0].local, translation([0.0, 0.0, -1.0]));
        assert_eq!(model.find(OBJECT, "lamp", &[], &rule)[0].local, IDENTITY_TRANSFORM);
        assert_eq!(ObjectModel::default().find(OBJECT, "", &[], &rule)[0].local, IDENTITY_TRANSFORM);
    }
}
