//! The view and the pose every game's sprites and attachments are placed by:
//! where the camera is, and where a posed node puts a point; and the
//! projection a camera's result is drawn through (Ares
//! `render/views/render_view`).
//!
//! The view a frame is drawn from ([`View`]), and the projections the
//! cameras use.
//!
//! Matrices are column major, `m[column][row]`, as WGSL and GLSL read a
//! `mat4x4`. Clip space keeps OpenGL's orientation (y up: every shader of
//! the renderer appends `y = -y`, so a picture's row 0 is its lowest, and
//! front faces are `FrontFace::Cw`). Depth is reversed, near 1 and far 0
//! under `GreaterEqual`, and the matrix writes wgpu's `0..w` itself: a
//! matrix in OpenGL's `-w..w` mapped with `(z + w) / 2` afterward would
//! cancel in `z + w` and misorder surfaces a thousand units away.

use crate::camera::orbiting_camera::{OrbitProjection, eye_position, rotate_view_vector, unrotate_view_vector};
use blam_tags::math::real_math::{BoundingSphere, Plane, cross, dot, length, unit_or_unchanged as normalize, minus as sub};

/// Where the camera sits and faces: what sprites, flares and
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
    /// With an `anchor` (the node's bind origin for a Reach object's own
    /// markers), the part was laid out unturned about it. Only the anchor
    /// is posed: the rest keeps its offset. Without one (an attached object's
    /// markers, which the rigid attach maps onto the parent's node) the place
    /// is the posed marker's.
    World { anchor: Option<[f32; 3]> },
    /// At one of its effect's world vectors, `direction` in the world
    /// (`effect_new_looping`'s `up` and `gravity`, halo3.dll 0x18014D0B8;
    /// Ares `effects.cpp:1602`), at the object's origin. When the effect is
    /// made `effect_marker_list_get_marker` (halo3.dll 0x18014FE30, Ares
    /// `effects.cpp:4396`) turns the direction into the node's space, and
    /// only then builds the frame on it: forward along it, up
    /// `perpendicular3d` of it there, so the frame's second axis follows the
    /// object's turn. From then on the node turns it as any part. The
    /// preview lays it out on an object at rest ([`PartPlacement`] puts the
    /// turn in). Reach's builds it the same way (sapien 0x1405C0EE0). With
    /// `up_in_world` (Halo 4: `build_gravity_effect_vectors`, sapien
    /// 0x140645570, sets the vector's up in the world, and 0x14064E210 turns
    /// the whole frame into the node's space) the frame is the world's.
    Vector { direction: [f32; 3], up_in_world: bool },
}

/// How a part laid out on its object at rest (the preview's object space,
/// which knows no placement) is moved in that space for an object placed
/// with a [`PlacementTurn`], so that the placement lands it where the game
/// makes it ([`PartFollow::placed_by`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartPlacement {
    /// What its directions go through, column by column.
    turn: [[f32; 3]; 3],
    /// Its points about this, divided by the scale: none keeps them.
    about: Option<([f32; 3], f32)>,
}

impl PartPlacement {
    pub fn direction(&self, direction: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| (0..3).map(|axis| self.turn[axis][k] * direction[axis]).sum())
    }

    pub fn point(&self, point: [f32; 3]) -> [f32; 3] {
        let Some((about, scale)) = self.about else { return point };
        let offset = self.direction(std::array::from_fn(|k| point[k] - about[k]));
        std::array::from_fn(|k| about[k] + offset[k] / scale)
    }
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
        let scale = blam_tags::math::matrix_math::max_axis_scale(to_world);
        let axes = std::array::from_fn(|k| blam_tags::math::real_math::unit_or_unchanged(axis(k)));
        Self { axes, scale: if scale > 0.0 { scale } else { 1.0 } }
    }

    /// A world direction in the object's space.
    pub fn unturn(&self, direction: [f32; 3]) -> [f32; 3] {
        self.axes.map(|axis| (0..3).map(|k| axis[k] * direction[k]).sum())
    }
}

/// `m`'s rows as columns.
fn transposed(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|column| std::array::from_fn(|row| m[row][column]))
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

    /// Whether the node turns its direction.
    pub fn turns(self) -> bool {
        !matches!(self, Self::World { .. })
    }

    /// Whether its frame was laid out on the world's axes, not its object's,
    /// when its effect was made, so that a turned placement does not turn it.
    pub fn keeps_world_axes(self) -> bool {
        self != Self::Turned
    }

    /// How a part laid out on its object at rest moves for an object placed
    /// with `turn` ([`PartPlacement`]); none for a part that turns with its
    /// object, which is where it was.
    /// - `Vector`: about the object's origin and scaled by the object (the
    ///   node's space keeps the location), from the frame laid out at rest to
    ///   the one the game builds on the direction turned into the object's
    ///   space ([`vector_axes`](crate::effects::effects::placement::vector_axes));
    ///   with `up_in_world`, to the world's frame turned back whole.
    /// - `World` with an anchor: about it, unscaled: `effect_get_node_matrix`
    ///   (halo3.dll 0x180154CE0, Ares `effects.cpp:6588`) puts the location's
    ///   node-local frame on the node's world origin with no turn and scale 1.
    /// - `World` without one (an attached object's markers): the place turns
    ///   with the object, as the parent's marker it was mapped onto does;
    ///   its directions keep the world's.
    pub fn placed_by(self, turn: &PlacementTurn) -> Option<PartPlacement> {
        let unturn = turn.axes;
        match self {
            Self::Turned => None,
            Self::Vector { up_in_world: true, .. } => Some(PartPlacement { turn: transposed(unturn), about: Some(([0.0; 3], 1.0)) }),
            Self::Vector { direction, up_in_world: false } => {
                let at_rest = crate::effects::effects::placement::vector_axes(direction);
                let placed = crate::effects::effects::placement::vector_axes(turn.unturn(direction));
                // `placed · at_restᵀ`, column by column.
                let column = |k: usize| {
                    std::array::from_fn(|row| (0..3).map(|axis| placed[axis][row] * at_rest[axis][k]).sum())
                };
                Some(PartPlacement { turn: std::array::from_fn(column), about: Some(([0.0; 3], 1.0)) })
            }
            Self::World { anchor } => Some(PartPlacement {
                turn: transposed(unturn),
                about: anchor.map(|anchor| (anchor, turn.scale)),
            }),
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


/// A 4x4 matrix, column major: `m[column][row]`.
pub type Mat4 = [[f32; 4]; 4];

/// The depth buffer's units: a 24-bit depth's steps (the depth bias's unit).
pub const DEPTH_UNITS: f32 = (1 << 24) as f32;

pub const MAT4_IDENTITY: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// `a · b`.
pub fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| a[k][r] * b[c][k]).sum()))
}

/// `m · v`.
pub fn mat_vec(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|r| (0..4).map(|c| m[c][r] * v[c]).sum())
}

/// Row `r` of `m`.
pub fn mat_row(m: &Mat4, r: usize) -> [f32; 4] {
    [m[0][r], m[1][r], m[2][r], m[3][r]]
}

/// `m`'s inverse, or `None` when it has none. Worked out in `f64`: a
/// projection's far plane leaves rows of very different sizes.
pub fn invert(m: &Mat4) -> Option<Mat4> {
    // Rows of `m` beside rows of the identity, brought to the identity
    // beside the inverse.
    let mut rows: [[f64; 8]; 4] = std::array::from_fn(|r| {
        std::array::from_fn(|c| if c < 4 { f64::from(m[c][r]) } else if c - 4 == r { 1.0 } else { 0.0 })
    });
    for column in 0..4 {
        let pivot = (column..4).max_by(|&a, &b| rows[a][column].abs().total_cmp(&rows[b][column].abs()))?;
        let value = rows[pivot][column];
        if !value.is_finite() || value.abs() < 1e-12 {
            return None;
        }
        rows.swap(column, pivot);
        for cell in &mut rows[column] {
            *cell /= value;
        }
        let from = rows[column];
        for (r, row) in rows.iter_mut().enumerate() {
            if r != column {
                let factor = row[column];
                for (cell, source) in row.iter_mut().zip(from) {
                    *cell -= factor * source;
                }
            }
        }
    }
    Some(std::array::from_fn(|c| std::array::from_fn(|r| rows[r][c + 4] as f32)))
}

/// A camera's view of a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// The eye, world space.
    pub position: [f32; 3],
    /// World to the camera's space.
    pub view: Mat4,
    /// The camera's space to clip space.
    pub projection: Mat4,
    /// Pixels.
    pub size: [u32; 2],
    /// The unit direction the camera looks, world space.
    pub forward: [f32; 3],
    /// What the view's distance tests multiply by
    /// ([`CameraRules::fov_scale`](crate::camera::camera_rules::CameraRules::fov_scale));
    /// 1 for a light's view and an object preview's.
    pub fov_scale: f32,
    /// The observer's own scale, for particle distances
    /// ([`CameraRules::observer_scale`](crate::camera::camera_rules::CameraRules::observer_scale));
    /// 1 where [`Self::fov_scale`] is not a camera's.
    pub observer_scale: f32,
    /// Reach's visibility scale before any screenshot tile cuts the projection.
    /// None for views whose collector uses `fov_scale`.
    pub projection_lod: Option<f32>,
}

impl Default for View {
    /// A view of nothing, whose distances are not scaled.
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            view: [[0.0; 4]; 4],
            projection: [[0.0; 4]; 4],
            size: [0; 2],
            forward: [0.0; 3],
            fov_scale: 1.0,
            observer_scale: 1.0,
            projection_lod: None,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ViewFrustum {
    planes: [Plane; 6],
    count: usize,
}

impl ViewFrustum {
    pub(crate) fn planes(&self) -> &[Plane] {
        &self.planes[..self.count]
    }
}

impl View {
    pub fn view_projection(&self) -> Mat4 {
        mat_mul(&self.projection, &self.view)
    }

    /// Row `r` of [`Self::view_projection`], without the other three.
    fn clip_row(&self, r: usize) -> [f32; 4] {
        std::array::from_fn(|c| (0..4).map(|k| self.projection[k][r] * self.view[c][k]).sum())
    }

    /// The eye and the direction it looks, in the camera's own space.
    fn axis(&self) -> ([f32; 4], [f32; 4]) {
        let ([x, y, z], [i, j, k]) = (self.position, self.forward);
        (mat_vec(&self.view, [x, y, z, 1.0]), mat_vec(&self.view, [i, j, k, 0.0]))
    }

    /// The four numbers that turn a stored depth back into a distance from
    /// [`Self::position`] along [`Self::forward`]:
    /// `(k[0] + k[1] * depth) / (k[2] + k[3] * depth)`. The same form holds
    /// with a far plane, with none and for an object view without an eye.
    pub fn depth_to_distance(&self) -> [f32; 4] {
        // Along the axis clip z and w are both linear in the distance:
        // depth = (z0 + z1 d) / (w0 + w1 d).
        let (eye, along) = self.axis();
        let of = |row: [f32; 4], v: [f32; 4]| (0..4).map(|i| row[i] * v[i]).sum::<f32>();
        let (z, w) = (mat_row(&self.projection, 2), mat_row(&self.projection, 3));
        [of(z, eye), -of(w, eye), -of(z, along), of(w, along)]
    }

    /// `[a, b]` of `1 / distance = a + b * depth`, the form the games' depth
    /// fades take ([`Self::depth_to_distance`] of a view that has an eye).
    /// `None` without one, where depth is no such function of the distance.
    pub fn inverse_distance(&self) -> Option<[f32; 2]> {
        let [numerator, _, constant, slope] = self.depth_to_distance();
        (slope != 0.0 && numerator.abs() > 1e-12).then_some([constant / numerator, slope / numerator])
    }

    /// The matrix that takes `(pixel x, pixel y, depth, 1)` to the world less
    /// [`Self::position`], homogeneous: divide by its w. Pixels are the
    /// target's own (row 0 at the top, centers at .5), so clip
    /// `y / w = 2 y / height - 1` (the shaders turn y). Made without the
    /// eye's place in the matrix, so a point near the eye comes back exactly
    /// however far out the eye is. A view with no inverse gives the identity.
    pub fn relative_world(&self) -> Mat4 {
        // The view of a world whose origin is the eye.
        let mut view = self.view;
        view[3] = self.axis().0;
        let Some(inverse) = invert(&mat_mul(&self.projection, &view)) else {
            return MAT4_IDENTITY;
        };
        let [width, height] = self.size.map(|side| side.max(1) as f32);
        let pixel_to_clip = [[2.0 / width, 0.0, 0.0, 0.0], [0.0, 2.0 / height, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, -1.0, 0.0, 1.0]];
        mat_mul(&inverse, &pixel_to_clip)
    }

    /// The same camera with other planes: depth 1 at `near` and 0 at `far`
    /// (or at infinity), the picture otherwise the same. A view without an
    /// eye, whose depth is no function of a near distance, keeps its own.
    pub fn with_planes(&self, near: f32, far: Option<f32>) -> View {
        let w = mat_row(&self.projection, 3);
        // Clip w is the distance times this.
        let scale = if w == [0.0, 0.0, -1.0, 0.0] {
            1.0
        } else {
            let along = self.axis().1;
            (0..4).map(|i| w[i] * along[i]).sum::<f32>()
        };
        let mut view = *self;
        if scale <= 1e-12 {
            return view;
        }
        let [slope, constant] = reversed_depth(near, far);
        for (column, w) in w.into_iter().enumerate() {
            view.projection[column][2] = slope * w;
        }
        view.projection[3][2] += constant * scale;
        view
    }

    /// `p`'s clip position, before the shader's fix-ups.
    pub fn clip(&self, p: [f32; 3]) -> [f32; 4] {
        mat_vec(&self.view_projection(), [p[0], p[1], p[2], 1.0])
    }

    /// How far `p` lies in front of the eye, along the view direction.
    pub fn depth_of(&self, p: [f32; 3]) -> f32 {
        dot(self.forward, sub(p, self.position))
    }

    /// The view's culling volume: the side planes and the near plane (the
    /// far plane too where the projection has one), facing out, in the
    /// engine's plane form.
    pub fn frustum(&self) -> Vec<Plane> {
        self.frustum_planes().planes().to_vec()
    }

    pub(crate) fn frustum_planes(&self) -> ViewFrustum {
        let m = self.view_projection();
        let [r0, r1, r2, r3] = [0, 1, 2, 3].map(|r| mat_row(&m, r));
        let add = |a: [f32; 4], b: [f32; 4], s: f32| -> [f32; 4] { std::array::from_fn(|i| a[i] + s * b[i]) };
        // The far plane, whose normal is nothing where there is none, and the
        // near one, follow the four sides.
        let inside = [add(r3, r0, 1.0), add(r3, r0, -1.0), add(r3, r1, 1.0), add(r3, r1, -1.0), r2, add(r3, r2, -1.0)];
        let mut frustum = ViewFrustum::default();
        for v in inside {
            let n = length([v[0], v[1], v[2]]);
            if n > 1e-12 {
                frustum.planes[frustum.count] = [-v[0] / n, -v[1] / n, -v[2] / n, v[3] / n];
                frustum.count += 1;
            }
        }
        frustum
    }

    /// A sphere's projected diameter in pixels, as
    /// `render_projection_sphere_diameter_in_pixels` measures it (Ares
    /// `render/render_cameras.cpp:625`, MCC `0x1806B9ED0`):
    /// `2·r·world_to_screen_size_y / max(|view z|, 0.1)`, with
    /// `world_to_screen_size_y = height / (2·tan(fov_y / 2))`. Read off the
    /// matrix, that is half the height times the clip y row's length, over
    /// clip w (the view depth under a perspective projection).
    pub fn sphere_pixels(&self, sphere: &BoundingSphere) -> f32 {
        let (row_y, row_w) = (self.clip_row(1), self.clip_row(3));
        let scale = length([row_y[0], row_y[1], row_y[2]]) * self.size[1] as f32 * 0.5;
        let c = sphere.center;
        let w = (row_w[0] * c[0] + row_w[1] * c[1] + row_w[2] * c[2] + row_w[3]).abs().max(0.1);
        2.0 * sphere.radius * scale / w
    }

    /// A view of the orbiting camera's projection ([`OrbitProjection`]): the
    /// matrix form of [`clip_position`], whose clip w is the distance along
    /// the view in world units, as a level's camera has it.
    pub fn of_orbit(camera: &OrbitProjection, size: [u32; 2]) -> View {
        let s = camera.scale;
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .map(|e| rotate_view_vector(camera.yaw, camera.pitch, e).map(|x| x * s));
        let mut view = MAT4_IDENTITY;
        for (c, axis) in axes.iter().enumerate() {
            view[c] = [axis[0], axis[1], axis[2], 0.0];
        }
        let center = camera.center;
        let t: [f32; 3] = std::array::from_fn(|r| -(0..3).map(|c| axes[c][r] * center[c]).sum::<f32>());
        view[3] = [t[0], t[1], t[2], 1.0];
        let (cs, off, persp) = (camera.clip_scale, camera.clip_offset, camera.perspective);
        let (ds, dm) = (camera.depth_scale, camera.depth_map);
        let units = camera.clip_units();
        let projection = [
            [cs[0], 0.0, 0.0, 0.0],
            [off[0] * persp, off[1] * persp, ds * dm[0], persp],
            [0.0, cs[1], 0.0, 0.0],
            [off[0], off[1], dm[1], 1.0],
        ]
        .map(|column| column.map(|value| value * units));
        View {
            position: eye_position(camera),
            view,
            projection,
            size,
            forward: unrotate_view_vector(camera.yaw, camera.pitch, [0.0, 1.0, 0.0]),
            fov_scale: 1.0,
            observer_scale: 1.0,
            projection_lod: None,
        }
    }
}

/// World to OpenGL eye space (x right, y up, looking down -z) for an eye at
/// `position` looking along `forward` with `up` above it.
pub fn look_along(position: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize(forward);
    let r = normalize(cross(f, up));
    let u = cross(r, f);
    let rows = [r, u, f.map(|x| -x)];
    let mut m = MAT4_IDENTITY;
    for (row, axis) in rows.iter().enumerate() {
        for c in 0..3 {
            m[c][row] = axis[c];
        }
        m[3][row] = -dot(*axis, position);
    }
    m
}

/// Clip z over the distance `d` along the view, `slope * d + constant` with
/// clip w `d`: depth 1 at `near`, 0 at `far` or at infinity.
fn reversed_depth(near: f32, far: Option<f32>) -> [f32; 2] {
    match far {
        Some(far) => {
            let range = far - near;
            [-near / range, near * far / range]
        }
        None => [0.0, near],
    }
}

/// A perspective projection with reversed depth: `near (far - d) /
/// (d (far - near))` at distance `d`, 1 at the near plane and 0 at the far
/// one, the way each Sapien builds it (Halo CE `0x5400D0`, Halo 3
/// `0x1407DFFB0`, Reach `0x140B14500`: `m22 = n / (f - n)`,
/// `m32 = n f / (f - n)`); without a far plane `near / d`. x and y keep
/// OpenGL's orientation.
pub fn reversed_projection(fov_y: f32, aspect: f32, near: f32, far: Option<f32>) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    let [slope, constant] = reversed_depth(near, far);
    [[f / aspect, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, -slope, -1.0], [0.0, 0.0, constant, 0.0]]
}

/// Where the orbiting camera puts `point` in clip space.
pub fn clip_position(
    camera: &OrbitProjection,
    point: [f32; 3],
) -> [f32; 4] {
    let scaled = std::array::from_fn(|axis| (point[axis] - camera.center[axis]) * camera.scale);
    let view = rotate_view_vector(camera.yaw, camera.pitch, scaled);
    let w = 1.0 + view[1] * camera.perspective;
    [
        view[0] * camera.clip_scale[0] + camera.clip_offset[0] * w,
        view[2] * camera.clip_scale[1] + camera.clip_offset[1] * w,
        view[1] * camera.depth_scale * camera.depth_map[0] + camera.depth_map[1],
        w,
    ]
    .map(|value| value * camera.clip_units())
}

/// The frame sprites face from `camera`'s eye.
pub fn camera_view_frame(camera: &OrbitProjection) -> ViewFrame {
    let along = |vector| unrotate_view_vector(camera.yaw, camera.pitch, vector);
    ViewFrame {
        eye: eye_position(camera),
        forward: along([0.0, 1.0, 0.0]),
        right: along([1.0, 0.0, 0.0]),
        up: along([0.0, 0.0, 1.0]),
    }
}

/// The world-space frame of `view`, as [`camera_view_frame`] gives the object
/// view's: the eye, the forward axis, right (the view's first row) and up
/// (right × forward), each unit length. Both the level's free camera (rows
/// right, up, back) and the object view's (right, forward, up) agree.
pub fn view_frame_of(view: &View) -> ViewFrame {
    let m = &view.view;
    let right = normalize([m[0][0], m[1][0], m[2][0]]);
    let forward = normalize(view.forward);
    let up = normalize(cross(right, forward));
    ViewFrame { eye: view.position, forward, right, up }
}

#[cfg(test)]
mod tests {
    use crate::render::render_view::PartFollow;

    /// Node 0 turned a quarter about up and moved to x 5.
    const TURNED: [[f32; 4]; 3] = [[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    /// An anchored world-oriented part moves with its node's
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

#[cfg(test)]
mod projection_tests {
    use super::*;
    use blam_tags::math::real_math::plane_distance;

    fn looking_down_x(near: f32, far: Option<f32>) -> View {
        let position = [0.0, 0.0, 0.0];
        let forward = [1.0, 0.0, 0.0];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 2.0, near, far),
            size: [200, 100],
            forward,
            ..View::default()
        }
    }

    fn an_orbit(perspective: f32) -> OrbitProjection {
        OrbitProjection {
            center: [1.0, -2.0, 0.5],
            scale: 1.7,
            yaw: 0.6,
            pitch: -0.3,
            clip_scale: [0.4, 0.7],
            clip_offset: [0.1, -0.05],
            depth_scale: 0.02,
            depth_map: [-0.4, 0.45],
            perspective,
        }
    }

    #[test]
    fn the_projection_writes_reversed_depth() {
        let view = looking_down_x(0.01, None);
        let depth = |view: &View, d: f32| {
            let clip = view.clip([d, 0.0, 0.0]);
            clip[2] / clip[3]
        };
        assert!((depth(&view, 0.01) - 1.0).abs() < 1e-6, "the near plane is depth 1");
        assert!(depth(&view, 1.0e6) < 1e-7 && depth(&view, 1.0e6) > 0.0, "far is near 0");
        assert!((depth(&view, 10.0) - 0.001).abs() < 1e-9, "depth is near / distance");
        // Up stays up (OpenGL orientation) and Halo's left (+y) is clip -x.
        assert!(view.clip([10.0, 0.0, 1.0])[1] > 0.0);
        assert!(view.clip([10.0, 1.0, 0.0])[0] < 0.0);
        assert_eq!(view.depth_of([10.0, 3.0, 4.0]), 10.0);

        // With a far plane depth reaches 0 there, by the game's own formula.
        let (near, far) = (0.06f32, 1024.0f32);
        let view = looking_down_x(near, Some(far));
        assert!((depth(&view, near) - 1.0).abs() < 1e-6);
        assert!(depth(&view, far).abs() < 1e-7);
        let want = near * (far - 100.0) / (100.0 * (far - near));
        assert!((depth(&view, 100.0) - want).abs() < 1e-8);
    }

    /// Two surfaces 0.002 apart at 10,000 units get two different 32-bit
    /// depths, the nearer the greater, with and without a far plane: a
    /// 32-bit float depth buffer stores each as it is and tells them apart.
    /// The control: standard depth (`f/(f−n)·(1 − n/d)`) at the same
    /// distances rounds both to one number.
    #[test]
    fn reversed_depth_resolves_two_thousandths_at_ten_thousand_units() {
        let (near, far, distance, apart) = (0.01f32, 1.0e5f32, 10_000.0f32, 0.002f32);
        let depth = |view: &View, d: f32| {
            let clip = view.clip([d, 0.0, 0.0]);
            clip[2] / clip[3]
        };
        for far_plane in [None, Some(far)] {
            let view = looking_down_x(near, far_plane);
            let (front, back) = (depth(&view, distance), depth(&view, distance + apart));
            assert!(front > back, "{far_plane:?}: {front} against {back}");
        }
        let standard = |d: f32| far / (far - near) * (1.0 - near / d);
        assert_eq!(standard(distance), standard(distance + apart), "the control: standard depth can't tell them apart");
    }

    #[test]
    fn frustum_planes_face_out() {
        let view = looking_down_x(0.01, None);
        let planes = view.frustum();
        assert_eq!(planes.len(), 5, "four sides and the near plane; no far plane");
        let inside = |p| planes.iter().all(|plane| plane_distance(plane, p) <= 0.0);
        assert!(inside([10.0, 0.0, 0.0]));
        assert!(inside([1.0e5, 0.0, 0.0]), "nothing is too far");
        assert!(!inside([-10.0, 0.0, 0.0]), "behind");
        assert!(!inside([0.005, 0.0, 0.0]), "nearer than the near plane");
        // 90° vertical: z = 10 at 10 ahead is on the top plane; aspect 2
        // gives a horizontal half-angle of atan(2).
        assert!(inside([10.0, 0.0, 9.9]) && !inside([10.0, 0.0, 10.1]));
        assert!(inside([10.0, -19.9, 0.0]) && !inside([10.0, -20.1, 0.0]));

        let planes = looking_down_x(0.0078125, Some(10240.0)).frustum();
        assert_eq!(planes.len(), 6, "and the far plane");
        let inside = |p| planes.iter().all(|plane| plane_distance(plane, p) <= 0.0);
        assert!(inside([10.0, 0.0, 0.0]) && inside([10230.0, 0.0, 0.0]));
        assert!(!inside([10250.0, 0.0, 0.0]), "past the far plane");
        assert!(!inside([0.005, 0.0, 0.0]) && !inside([-10.0, 0.0, 0.0]));
    }

    /// The matrix's depth, turned back by the four numbers, is the distance
    /// ahead: without a far plane, with one, and in both object views.
    #[test]
    fn a_stored_depth_turns_back_into_its_distance() {
        let mut turned = looking_down_x(0.0078125, Some(10240.0));
        turned.position = [120.0, -45.0, 8.0];
        turned.forward = normalize([0.6, 0.7, -0.2]);
        turned.view = look_along(turned.position, turned.forward, [0.0, 0.0, 1.0]);
        let views = [
            looking_down_x(0.01, None),
            looking_down_x(0.06, Some(1024.0)),
            turned,
            View::of_orbit(&an_orbit(0.08), [640, 480]),
            View::of_orbit(&OrbitProjection { depth_map: [-0.0625, 0.5], ..an_orbit(0.0) }, [640, 480]),
        ];
        for (index, view) in views.iter().enumerate() {
            let k = view.depth_to_distance();
            // The eye of an object view may stand far off, so its points are
            // named from the model's side of it.
            let start = view.depth_of([1.0, -2.0, 0.5]).max(0.0);
            let from = if index < 3 { 0.0 } else { start };
            for ahead in [0.5, 2.0, 7.5] {
                let distance = from + ahead;
                let point: [f32; 3] = std::array::from_fn(|i| view.position[i] + view.forward[i] * distance);
                let clip = view.clip(point);
                let depth = clip[2] / clip[3];
                let back = (k[0] + k[1] * depth) / (k[2] + k[3] * depth);
                assert!((back - distance).abs() < 0.02, "view {index} at {distance}: {back}");
            }
        }
    }

    /// Other planes change depth alone, and a view with its own planes given
    /// again is itself.
    #[test]
    fn other_planes_change_nothing_but_depth() {
        let view = looking_down_x(0.0078125, Some(1024.0));
        assert_eq!(view.with_planes(0.0078125, Some(1024.0)), view);
        assert_eq!(view.with_planes(0.01, None), looking_down_x(0.01, None));
        let orbit = View::of_orbit(&an_orbit(0.08), [640, 480]);
        let moved = orbit.with_planes(0.5, Some(200.0));
        let at = |view: &View, d: f32| view.clip(std::array::from_fn(|i| view.position[i] + view.forward[i] * d));
        for (distance, want) in [(0.5, 1.0), (200.0, 0.0)] {
            let clip = at(&moved, distance);
            assert!((clip[2] / clip[3] - want).abs() < 1e-3, "depth at {distance}: {}", clip[2] / clip[3]);
        }
        let (before, after) = (at(&orbit, 9.0), at(&moved, 9.0));
        assert_eq!([before[0], before[1], before[3]], [after[0], after[1], after[3]]);
        // Control: a view without an eye has no near distance.
        let flat = View::of_orbit(&an_orbit(0.0), [640, 480]);
        assert_eq!(flat.with_planes(0.5, Some(200.0)), flat);
    }

    /// A pixel and its depth lead back to the point they were drawn from,
    /// measured from the eye, however far out the eye is.
    #[test]
    fn a_pixel_leads_back_to_its_place() {
        let forward = normalize([0.6, 0.7, -0.2]);
        let position = [1234.5, -2345.25, 57.0];
        let view = View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(0.8, 1.5, 0.0078125, Some(10240.0)),
            size: [1200, 800],
            forward,
            ..View::default()
        };
        let place = view.relative_world();
        for (column, row, distance) in [(600.5, 400.5, 5.0), (20.5, 780.5, 5.0), (1100.5, 30.5, 60.0)] {
            // The pixel's ray, made without the matrix under test.
            let half = (0.8f32 * 0.5).tan();
            let (x, y) = ((2.0 * column / 1200.0 - 1.0) * half * 1.5, (2.0 * row / 800.0 - 1.0) * half);
            let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
            let up = cross(right, forward);
            let want: [f32; 3] = std::array::from_fn(|i| (forward[i] + right[i] * x + up[i] * y) * distance);
            let depth = 0.0078125 * (10240.0 - distance) / (distance * (10240.0 - 0.0078125));
            let got = mat_vec(&place, [column, row, depth, 1.0]);
            for (axis, want) in want.into_iter().enumerate() {
                let got = got[axis] / got[3];
                assert!((got - want).abs() < distance * 1e-4, "axis {axis} at ({column}, {row}): {got}, not {want}");
            }
        }
    }

    #[test]
    fn a_matrix_times_its_inverse_is_the_identity() {
        let view = looking_down_x(0.0078125, Some(10240.0));
        let m = view.view_projection();
        let product = mat_mul(&m, &invert(&m).unwrap());
        for (column, values) in product.iter().enumerate() {
            for (row, value) in values.iter().enumerate() {
                let want = if row == column { 1.0 } else { 0.0 };
                assert!((value - want).abs() < 1e-4, "{column}, {row}: {value}");
            }
        }
        // Control: two rows alike have none.
        let mut flat = m;
        for column in &mut flat {
            column[1] = column[0];
        }
        assert_eq!(invert(&flat), None);
    }

    /// An object page's clip w is the distance along its view in world units,
    /// which the games' soft fades take it for, in perspective and
    /// orthographic, near and far, and for a window of the picture.
    #[test]
    fn an_orbits_clip_w_is_the_distance_along_the_view() {
        use crate::camera::orbiting_camera::OrbitingCamera;
        use blam_tags::math::RealRectangle2d;

        for perspective in [true, false] {
            for scale in [0.2, 1.0, 30.0] {
                let camera = OrbitingCamera {
                    viewport: RealRectangle2d { x0: 0.0, x1: 640.0, y0: 0.0, y1: 480.0 },
                    center: [1.0, -2.0, 0.5],
                    radius: 0.7,
                    depth_radius: 0.9,
                    yaw: 0.6,
                    pitch: -0.3,
                    scale,
                    perspective,
                };
                let whole = camera.projection();
                for projection in [whole, whole.windowed([-0.5, 0.0, 0.0, 0.5])] {
                    let view = View::of_orbit(&projection, [640, 480]);
                    let eye = length(sub(view.position, camera.center));
                    for behind in [0.0, 0.3, 0.9] {
                        let point: [f32; 3] = std::array::from_fn(|i| camera.center[i] + view.forward[i] * behind);
                        let clip = view.clip(point);
                        let said = eye + behind;
                        assert!((clip[3] - said).abs() < 1e-5 * said, "{perspective} at {scale}: {}, not {said}", clip[3]);
                        let k = view.depth_to_distance();
                        let depth = clip[2] / clip[3];
                        let back = (k[0] + k[1] * depth) / (k[2] + k[3] * depth);
                        assert!((back - said).abs() < 1e-3 * said.min(1.0) + 1e-5 * said, "{perspective} at {scale}: {back}, not {said}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_orbit_view_is_the_orbit_clip_position() {
        let camera = an_orbit(0.08);
        let view = View::of_orbit(&camera, [640, 480]);
        for p in [[0.0, 0.0, 0.0], [3.0, 1.0, -2.0], [-5.0, 7.0, 4.0]] {
            let want = clip_position(&camera, p);
            let ours = view.clip(p);
            for (i, (want, got)) in want.iter().zip(ours).enumerate() {
                assert!((want - got).abs() < 1e-4, "component {i} of {p:?}: {want}, not {got}");
            }
        }
    }
}
