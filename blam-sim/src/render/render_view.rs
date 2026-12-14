//! The view and the pose every game's sprites and attachments are placed by:
//! where the camera is, and where a posed node puts a point.


/// Where the preview's camera sits and faces: what sprites, flares and
/// screen-facing quads are turned toward.
#[derive(Debug, Clone, Copy)]
pub struct ViewFrame {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
}

/// A point and direction on `node`, where the pose puts them.
pub fn posed_on(
    node: usize,
    position: [f32; 3],
    direction: [f32; 3],
    bones: Option<&[[f32; 4]]>,
) -> ([f32; 3], [f32; 3]) {
    let Some(rows) = bones.and_then(|bones| bones.get(node * 3..node * 3 + 3)) else {
        return (position, direction);
    };
    let [x, y, z] = position;
    let [i, j, k] = direction;
    let place = |row: &[f32; 4]| row[0] * x + row[1] * y + row[2] * z + row[3];
    let turn = |row: &[f32; 4]| row[0] * i + row[1] * j + row[2] * k;
    (
        [place(&rows[0]), place(&rows[1]), place(&rows[2])],
        [turn(&rows[0]), turn(&rows[1]), turn(&rows[2])],
    )
}

/// How an effect part on a node follows the node's pose.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum PartFollow {
    /// Placed and turned by the node, as any part is.
    #[default]
    Turned,
    /// `use parent position but world orientation`: `effect_get_node_matrix`
    /// (Reach 0x82eb7100, Ares `effects.cpp` 6588-6612) takes the node's
    /// origin alone, never its turn, so the part's direction keeps still.
    /// With an `anchor` (the node's bind origin, a Reach object's own
    /// markers, [`crate::objects::object_markers::MarkerFrame::unturned`]) the part was laid
    /// out unturned about it, and only the anchor is posed: the rest keeps
    /// its offset. Without one (an attached object's markers, which the rigid
    /// attach maps onto the parent's node) the place is the posed marker's.
    World { anchor: Option<[f32; 3]> },
    /// At one of its effect's world vectors (`effect_new_looping`'s `up` and
    /// `gravity`, halo3.dll 0x18014D0B8; Ares `effects.cpp:1602`): the
    /// location is the world's direction at the object's origin, which
    /// `effect_marker_list_get_marker` (Ares `effects.cpp:4396`) turns into
    /// the node's space when the effect is made, so it was laid out on the
    /// world's axes whatever way the object faced; from then on the node
    /// turns it as any part.
    Vector,
}

/// The turn and scale an object is placed with (its `to_world` less the
/// position): what a part that kept the world's axes when its effect was
/// made is taken back through ([`PartFollow::placed_by`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementTurn {
    /// The object's unit forward, left and up in the world.
    axes: [[f32; 3]; 3],
    scale: f32,
}

impl PlacementTurn {
    /// The turn and scale of `to_world` (its three axes, then its origin).
    pub fn of(to_world: &[f32; 12]) -> Self {
        let axis = |k: usize| [to_world[3 * k], to_world[3 * k + 1], to_world[3 * k + 2]];
        let scale = crate::math::bounds::max_axis_scale(to_world);
        let axes = std::array::from_fn(|k| crate::math::bounds::normalize(axis(k)));
        Self { axes, scale: if scale > 0.0 { scale } else { 1.0 } }
    }

    /// A world direction in the object's space.
    pub fn unturn(&self, direction: [f32; 3]) -> [f32; 3] {
        self.axes.map(|axis| (0..3).map(|k| axis[k] * direction[k]).sum())
    }
}

impl PartFollow {
    /// A part of an effect that is, or is not, world-oriented, with no anchor.
    pub fn of(world_oriented: bool) -> Self {
        if world_oriented {
            Self::World { anchor: None }
        } else {
            Self::Turned
        }
    }

    /// A part that is not world-oriented: at one of its effect's world
    /// vectors ([`crate::effects::effects::ObjectEffect::on_vector`]) or at a
    /// marker.
    pub fn of_location(on_vector: bool) -> Self {
        if on_vector {
            Self::Vector
        } else {
            Self::Turned
        }
    }

    /// Whether the node turns its direction.
    pub fn turns(self) -> bool {
        !matches!(self, Self::World { .. })
    }

    /// Whether its frame was laid out on the world's axes, not its object's,
    /// when its effect was made, so that a turned placement does not turn it.
    pub fn keeps_world_axes(self) -> bool {
        self != Self::Turned
    }

    /// Where a part laid out at `position` on its object at rest (the
    /// preview's object space, which knows no placement) goes in the space of
    /// an object placed with `turn`, for the placement to land it where the
    /// game makes it; none for a part that turns with its object, which is
    /// where it was. Its directions go through [`PlacementTurn::unturn`].
    /// - `Vector`: about the object's origin, where the vector is, and scaled
    ///   by the object, as the node's space the location is kept in is.
    /// - `World` with an anchor: about it, unscaled: `effect_get_node_matrix`
    ///   (Ares `effects.cpp:6588`) puts the location's node-local frame on
    ///   the node's world origin with no turn and scale 1.
    /// - `World` without one (an attached object's markers): the place turns
    ///   with the object, as the parent's marker it was mapped onto does.
    pub fn placed_by(self, turn: &PlacementTurn, position: [f32; 3]) -> Option<[f32; 3]> {
        match self {
            Self::Turned => None,
            Self::Vector => Some(turn.unturn(position)),
            Self::World { anchor: Some(anchor) } => {
                let offset = turn.unturn(std::array::from_fn(|k| position[k] - anchor[k]));
                Some(std::array::from_fn(|k| anchor[k] + offset[k] / turn.scale))
            }
            Self::World { anchor: None } => Some(position),
        }
    }

    /// Where the pose puts `position`, on `node`.
    pub fn place(
        self,
        node: usize,
        position: [f32; 3],
        bones: Option<&[[f32; 4]]>,
    ) -> [f32; 3] {
        match self {
            Self::World {
                anchor: Some(anchor),
            } => {
                let (posed, _) = posed_on(node, anchor, [0.0; 3], bones);
                std::array::from_fn(|axis| posed[axis] + position[axis] - anchor[axis])
            }
            _ => posed_on(node, position, [0.0; 3], bones).0,
        }
    }

    /// Where the pose puts `position` and which way `direction` then faces.
    pub fn pose(
        self,
        node: usize,
        position: [f32; 3],
        direction: [f32; 3],
        bones: Option<&[[f32; 4]]>,
    ) -> ([f32; 3], [f32; 3]) {
        let direction = if self.turns() {
            posed_on(node, position, direction, bones).1
        } else {
            direction
        };
        (self.place(node, position, bones), direction)
    }
}

/// [`PartFollow::pose`] for a part that keeps only whether it is
/// world-oriented.
pub fn posed_part(
    node: usize,
    position: [f32; 3],
    direction: [f32; 3],
    bones: Option<&[[f32; 4]]>,
    world_oriented: bool,
) -> ([f32; 3], [f32; 3]) {
    PartFollow::of(world_oriented).pose(node, position, direction, bones)
}


#[cfg(test)]
mod tests {
    use crate::render::render_view::PartFollow;

    /// Node 0 turned a quarter about up and moved to x 5.
    const TURNED: [[f32; 4]; 3] = [[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    /// WP19-a-S4-03: an anchored world-oriented part moves with its node's
    /// origin and keeps its offset and direction; an unanchored one keeps the
    /// posed place; a turned one turns.
    #[test]
    fn an_anchored_part_keeps_its_offset_from_the_posed_origin() {
        let bones = Some(&TURNED[..]);
        let anchored = PartFollow::World {
            anchor: Some([1.0, 0.0, 0.0]),
        };
        let (place, direction) = anchored.pose(0, [1.0, 2.0, 0.0], [1.0, 0.0, 0.0], bones);
        // The origin goes to (5, 1, 0); the part stays two along y from it.
        assert_eq!(place, [5.0, 3.0, 0.0]);
        assert_eq!(direction, [1.0, 0.0, 0.0]);
        let (place, direction) =
            PartFollow::of(true).pose(0, [1.0, 2.0, 0.0], [1.0, 0.0, 0.0], bones);
        assert_eq!(place, [3.0, 1.0, 0.0]);
        assert_eq!(direction, [1.0, 0.0, 0.0]);
        let (place, direction) =
            PartFollow::of(false).pose(0, [1.0, 2.0, 0.0], [1.0, 0.0, 0.0], bones);
        assert_eq!(place, [3.0, 1.0, 0.0]);
        assert_eq!(direction, [0.0, 1.0, 0.0]);
        // At rest, an anchored part is where it was laid out.
        assert_eq!(anchored.place(0, [1.0, 2.0, 0.0], None), [1.0, 2.0, 0.0]);
    }
}
