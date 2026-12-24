//! Where the parts of a running effect stand: its locations looked up on what
//! it hangs on (`effect_build_locations`), and a part's own frame in one of
//! them (`effect_get_part_to_node`).

use crate::effects::effect_rules::EffectRules;
use crate::effects::effects::definition::{EffectLocation, PartPlacement};
use crate::objects::object_definitions::ObjectModel;
use crate::objects::object_markers::{Follow, MarkerAt, MarkerFallback, MarkerRule};
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, affine_inverse, compose, frame, transform_vector, translation};
use blam_tags::math::real_math::{cross, perpendicular, unit_by_reciprocal};

/// `k_maximum_effect_location_markers`.
pub(super) const MOST_MARKERS: usize = 16;

/// A place that moves with what its effect hangs on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PlaceAt {
    /// On an object, whose pose it follows.
    Object(MarkerAt),
    /// On what no object holds (`EffectHost::World`, `EffectHost::Flight`), in
    /// its space.
    Host { local: [f32; 12], follow: Follow },
}

impl PlaceAt {
    /// The place `inner` of its own space.
    pub fn holding(self, inner: &[f32; 12]) -> Self {
        match self {
            Self::Object(at) => Self::Object(MarkerAt { local: compose(&at.local, inner), ..at }),
            Self::Host { local, follow } => Self::Host { local: compose(&local, inner), follow },
        }
    }

    /// The marker it is, for one on an object.
    pub fn marker(&self) -> Option<&MarkerAt> {
        match self {
            Self::Object(at) => Some(at),
            Self::Host { .. } => None,
        }
    }
}

/// Where a place of a host stands whose own frame is `host`.
pub(crate) fn on_host(host: &[f32; 12], local: &[f32; 12], follow: Follow) -> [f32; 12] {
    match follow {
        Follow::Node => compose(host, local),
        Follow::NodePosition => compose(&translation([host[9], host[10], host[11]]), local),
        Follow::WorldPosition => {
            let posed = compose(host, local);
            translation([posed[9], posed[10], posed[11]])
        }
    }
}

/// `matrix4x3_rotation_from_angles` at no roll: forward, left and up.
pub fn part_rotation(yaw: f32, pitch: f32) -> [[f32; 3]; 3] {
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    let (sin_pitch, cos_pitch) = pitch.sin_cos();
    [
        [cos_pitch * cos_yaw, sin_yaw, sin_pitch * cos_yaw],
        [-cos_pitch * sin_yaw, cos_yaw, -sin_pitch * sin_yaw],
        [-sin_pitch, 0.0, cos_pitch],
    ]
}

/// `effect_get_part_to_node`: a part's own frame in its location's.
pub fn part_frame(place: &PartPlacement) -> [f32; 12] {
    frame(part_rotation(place.yaw, place.pitch), place.offset, 1.0)
}

/// The frame `effect_marker_list_get_marker` builds on a direction in the
/// node's space (halo3.dll 0x18014FE30; Ares `effects.cpp:4396`): forward
/// along it, unit; up `perpendicular3d` of it (halo3.dll 0x18009F954, the
/// same branches and ties as [`perpendicular`]), unit; left `up × forward`
/// (`matrix4x3_from_point_and_vectors`, 0x18011F958). Forward, left, up.
pub fn vector_axes(direction: [f32; 3]) -> [[f32; 3]; 3] {
    let forward = unit_by_reciprocal(direction);
    let up = unit_by_reciprocal(perpendicular(forward));
    [forward, cross(up, forward), up]
}

/// The axes of a place that looks along `forward` at the point an event
/// happened: up stays the world's but for one that looks up or down.
fn axes_of_vector(forward: [f32; 3]) -> [[f32; 3]; 3] {
    let [x, y, z] = forward;
    if z.abs() > 0.5 {
        [forward, [0.0, 1.0, 0.0], [-z, 0.0, x]]
    } else {
        [forward, [-y, x, 0.0], [0.0, 0.0, 1.0]]
    }
}

/// Where a vector of `build_common_effect_vectors` points, on an object facing
/// along x with nothing under it but the ground. Anything else, such as
/// `root`, is the object's own forward.
fn event_vector(name: &str) -> [f32; 3] {
    match name {
        "gravity" => [0.0, 0.0, -1.0],
        "up" | "normal" => [0.0, 0.0, 1.0],
        "backward" => [-1.0, 0.0, 0.0],
        _ => [1.0, 0.0, 0.0],
    }
}

/// A location's name that stands for the marker the effect hangs on.
const REPLACE: &str = "replace";
/// The object's own place, whatever the marker.
pub(super) const ORIGIN: MarkerRule = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::Origin, most: 1 };

fn is_root(name: &str) -> bool {
    name.eq_ignore_ascii_case("root")
}

/// The object an effect is started on, as its locations are looked up on it.
pub(super) struct Wearer<'a> {
    pub game: GameId,
    pub rules: &'a EffectRules,
    pub at: MarkerAt,
    /// The name of the marker it hangs on; empty: none was asked for.
    pub marker: &'a str,
    pub model: &'a ObjectModel,
    pub permutations: &'a [Option<u16>],
    /// An attachment's: it carries vectors of its own, and a location whose
    /// marker the model lacks is nowhere. An event's effect stands at the
    /// object's origin there.
    pub attached: bool,
    /// Its nodes in the world now.
    pub node: &'a dyn Fn(u16) -> [f32; 12],
}

impl Wearer<'_> {
    /// The places of `location`, at most [`MOST_MARKERS`].
    pub fn places(&self, location: &EffectLocation) -> Vec<PlaceAt> {
        let replaced = location.marker.eq_ignore_ascii_case(REPLACE);
        let name = if replaced { self.marker } else { location.marker.as_str() };
        if let Some(at) = self.vector(name) {
            return vec![PlaceAt::Object(MarkerAt { follow: location.follow, ..at })];
        }
        let rule = if replaced && is_root(name) && self.game != GameId::HaloCe {
            MarkerRule { missing: MarkerFallback::Origin, ..location.rule }
        } else {
            location.rule
        };
        let mut found = self.model.find(self.at.object, name, self.permutations, &rule);
        if replaced && name.is_empty() {
            found = vec![self.at];
        }
        if found.is_empty() && !self.attached && self.game != GameId::HaloCe {
            let origin = self.model.find(self.at.object, "", &[], &ORIGIN);
            let turn = frame(axes_of_vector(event_vector(name)), [0.0; 3], 1.0);
            found.extend(origin.into_iter().map(|at| MarkerAt { local: compose(&at.local, &turn), ..at }));
        }
        found.truncate(MOST_MARKERS);
        found.into_iter().map(|at| PlaceAt::Object(MarkerAt { follow: location.follow, ..at })).collect()
    }

    /// The effect's own vector of that name: `build_gravity_effect_vectors`
    /// gives an attachment's effect `gravity`, straight down, and `up`,
    /// straight up, at the object's origin in Halo 3 and later. A
    /// location takes one before any marker (Reach 360 0x82EADD50). The
    /// direction is the world's as the effect is made, then the node's.
    fn vector(&self, name: &str) -> Option<MarkerAt> {
        let named = |vector: &str| name.eq_ignore_ascii_case(vector);
        let down = match (named("gravity"), named("up")) {
            (true, _) => -1.0,
            (_, true) => 1.0,
            (false, false) => return None,
        };
        // Where the vectors stand at the attachment's marker, a marker of that
        // very name is the marker.
        if !(self.attached && self.rules.vectors && (self.rules.vectors_at_origin || !name.eq_ignore_ascii_case(self.marker))) {
            return None;
        }
        let at = if self.rules.vectors_at_origin {
            self.model.find(self.at.object, "", &[], &ORIGIN).into_iter().next()?
        } else {
            self.at
        };
        let to_node = affine_inverse(&(self.node)(at.node));
        let axes = vector_in(&to_node, [0.0, 0.0, down], self.rules.vector_up_in_world);
        let place = [at.local[9], at.local[10], at.local[11]];
        Some(MarkerAt { marker: None, local: frame(axes, place, 1.0), ..at })
    }
}

/// The axes of a world `direction` in the space `to_space` leads to. With `up_in_world` they are built in the
/// world and turned whole.
fn vector_in(to_space: &[f32; 12], direction: [f32; 3], up_in_world: bool) -> [[f32; 3]; 3] {
    let turned = |vector: [f32; 3]| unit_by_reciprocal(transform_vector(to_space, vector));
    if up_in_world { vector_axes(direction).map(turned) } else { vector_axes(turned(direction)) }
}

/// The places of `location` on a host that no object holds: its own place, for
/// it has no markers. Halo 4 gives an effect at a flag one vector, the flag,
/// so there every name is the flag's frame, `gravity` and `up` too; the effect
/// a projectile carries is attached to it and has the vectors of one
/// (`flight`, the projectile's frame as it is made).
pub(super) fn host_places(location: &EffectLocation, rules: &EffectRules, flight: Option<&[f32; 12]>) -> Vec<PlaceAt> {
    let direction = match location.marker.as_str() {
        name if name.eq_ignore_ascii_case("gravity") => Some([0.0, 0.0, -1.0]),
        name if name.eq_ignore_ascii_case("up") => Some([0.0, 0.0, 1.0]),
        _ => None,
    };
    let local = match (flight, direction) {
        (Some(flight), Some(direction)) if rules.vectors => {
            frame(vector_in(&affine_inverse(flight), direction, rules.vector_up_in_world), [0.0; 3], 1.0)
        }
        _ => IDENTITY_TRANSFORM,
    };
    vec![PlaceAt::Host { local, follow: location.follow }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::effects::definition::PartFacing;
    use crate::objects::object_definitions::ModelMarker;
    use crate::objects::object_markers::MarkerUse;
    use crate::objects::object_placement::ObjectIndex;
    use blam_tags::math::matrix_math::transform_point;

    fn model(names: &[&str]) -> ObjectModel {
        let marker = |name: &&str| ModelMarker {
            group: (*name).to_owned(),
            region: None,
            permutation: None,
            node: 0,
            frame: translation([1.0, 0.0, 0.0]),
            local: translation([1.0, 0.0, 0.0]),
        };
        ObjectModel { markers: names.iter().map(marker).collect(), ..Default::default() }
    }

    fn location(game: GameId, marker: &str) -> EffectLocation {
        EffectLocation { marker: marker.to_owned(), rule: *MarkerRule::of(game, MarkerUse::EffectLocation), follow: Follow::Node }
    }

    fn places(model: &ObjectModel, rules: &EffectRules, attached: bool, name: &str) -> Vec<MarkerAt> {
        // The node lies on its side: its x is the world's z.
        let node = |_: u16| frame([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], [0.0; 3], 1.0);
        let at = MarkerAt { object: ObjectIndex(3), marker: Some(0), node: 0, local: translation([1.0, 0.0, 0.0]), follow: Follow::Node };
        let wearer = Wearer { game: GameId::Halo3, rules, at, marker: "fire", model, permutations: &[], attached, node: &node };
        wearer.places(&location(GameId::Halo3, name)).iter().filter_map(|place| place.marker().copied()).collect()
    }

    /// `replace` is the marker the effect hangs on, a name the model lacks is
    /// nowhere for an attachment and the object's origin for an event's effect.
    #[test]
    fn a_location_is_looked_up_by_what_started_the_effect() {
        let model = model(&["fire", "smoke", "smoke"]);
        let rules = &EffectRules::HALO3;
        assert_eq!(places(&model, rules, true, "replace").len(), 1);
        assert_eq!(places(&model, rules, true, "smoke").len(), 2);
        assert!(places(&model, rules, true, "spark").is_empty());
        let origin = places(&model, rules, false, "normal");
        assert_eq!(origin.len(), 1);
        assert_eq!(transform_vector(&origin[0].local, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
    }

    /// `effect_new_looping` builds `up` at the object's origin in Halo 3,
    /// Reach (X 0x82EA77B8), and Halo 4 (X 0x82F08FB0).
    #[test]
    fn an_attachments_up_is_the_worlds() {
        let model = model(&["fire"]);
        for rules in [&EffectRules::HALO3, &EffectRules::REACH, &EffectRules::HALO4] {
            let up = places(&model, rules, true, "up");
            let node = frame([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], [0.0; 3], 1.0);
            let forward = transform_vector(&compose(&node, &up[0].local), [1.0, 0.0, 0.0]);
            assert!((forward[2] - 1.0).abs() < 1e-5, "{forward:?}");
            assert_eq!(up[0].local[9], 0.0);
        }
        assert!(places(&model, &EffectRules::HALO2, true, "up").is_empty(), "Halo 2's effects have no vectors");
    }

    /// A part's offset is in its location's axes, and its turn on top of them.
    #[test]
    fn a_part_stands_in_its_location() {
        let place = PartPlacement { offset: [2.0, 0.0, 0.0], yaw: std::f32::consts::FRAC_PI_2, pitch: 0.0, face: PartFacing::Location };
        let turned = PlaceAt::Host { local: frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3], 1.0), follow: Follow::Node };
        let PlaceAt::Host { local, .. } = turned.holding(&part_frame(&place)) else { panic!("it stays on its host") };
        let at = transform_point(&local, [0.0; 3]);
        assert!((at[0]).abs() < 1e-6 && (at[1] - 2.0).abs() < 1e-6, "{at:?}");
        let forward = transform_vector(&local, [1.0, 0.0, 0.0]);
        assert!((forward[0] + 1.0).abs() < 1e-6, "{forward:?}");
    }

    /// The places of a location named `name` on an object at rest, hung on
    /// its marker `marker`.
    fn hung_on(model: &ObjectModel, marker: &str, attached: bool, name: &str) -> Vec<MarkerAt> {
        let node = |_: u16| IDENTITY_TRANSFORM;
        let at = MarkerAt { object: ObjectIndex(3), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node };
        let wearer = Wearer { game: GameId::Halo3, rules: &EffectRules::HALO3, at, marker, model, permutations: &[], attached, node: &node };
        wearer.places(&location(GameId::Halo3, name)).iter().filter_map(|place| place.marker().copied()).collect()
    }

    /// An attachment's location whose marker the model lacks is nowhere; one
    /// that asks for the marker it hangs on stands there even when that is the
    /// root, which the model has as no marker.
    #[test]
    fn a_looping_effect_needs_its_marker_unless_it_asks_for_the_root() {
        let model = model(&["fire"]);
        assert!(hung_on(&model, "root", true, "fx_vent").is_empty());
        let root = hung_on(&model, "root", true, "replace");
        assert_eq!(root.len(), 1, "{root:?}");
        assert_eq!(transform_point(&root[0].local, [0.0; 3]), [0.0; 3], "at the object's origin");
    }

    /// An event's effect takes a marker the model has, even one named as a
    /// vector, before the vector at the origin; only where it is missing does
    /// the origin stand in.
    #[test]
    fn a_real_marker_of_that_name_wins() {
        let with = hung_on(&model(&["up"]), "", false, "up");
        assert_eq!(with.len(), 1);
        assert_eq!(transform_point(&with[0].local, [0.0; 3]), [1.0, 0.0, 0.0], "the marker");
        let without = hung_on(&model(&[]), "", false, "up");
        assert_eq!(transform_point(&without[0].local, [0.0; 3]), [0.0; 3], "the control: the origin, facing up");
        assert_eq!(transform_vector(&without[0].local, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
    }

    /// No offset and no turn: the part is its location.
    #[test]
    fn a_part_with_no_placement_is_its_location() {
        let place = PartPlacement { offset: [0.0; 3], yaw: 0.0, pitch: 0.0, face: PartFacing::Location };
        assert_eq!(part_frame(&place), IDENTITY_TRANSFORM);
        let location = PlaceAt::Host { local: frame([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [1.0, 2.0, 3.0], 1.0), follow: Follow::Node };
        assert_eq!(location.holding(&part_frame(&place)), location);
    }

    /// `matrix4x3_rotation_from_angles`: yaw turns forward toward left, pitch
    /// toward up.
    #[test]
    fn yaw_turns_toward_left_and_pitch_toward_up() {
        let quarter = std::f32::consts::FRAC_PI_2;
        let [forward, _, _] = part_rotation(quarter, 0.0);
        assert!((forward[1] - 1.0).abs() < 1e-6 && forward[0].abs() < 1e-6, "{forward:?}");
        let [forward, _, up] = part_rotation(0.0, quarter);
        assert!((forward[2] - 1.0).abs() < 1e-6 && forward[0].abs() < 1e-6, "{forward:?}");
        assert!((up[0] + 1.0).abs() < 1e-6, "{up:?}");
    }
}
