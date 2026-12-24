//! Emitters: their shapes, custom points, triggers and axes, how an emitter is
//! read, where it stands and how far it reaches.

use crate::effects::particles::emitter_terms_halo4::EmitterTerms;
use crate::effects::particles::global_force::ParticleGlobalForce;
use crate::effects::particles::look::ParticleLook;
use crate::effects::particles::movement::{
    ParticleCollider, ParticleFlock, ParticleMovements, ParticlePhysics, ParticleTurbulence, ParticleWind,
};
use crate::effects::particles::property::{ParticleProperty, ParticleState};
use crate::effects::particles::rules::{
    DirectionBlend, EmitterRadius, FrictionParameter, ParticleController, ParticleRules, ParticleUpdate, any_flag,
    flagged_controllers, particle_update,
};
use crate::effects::particles::seeds::{SeedRule, allocate_seeds};
use crate::math::random_math::Random;
use crate::tag_files::Tags;
use blam_tags::TagStruct;
use blam_tags::math::matrix_math::{euler_basis, matrix3x3_rotation_to_quaternion, quaternion_basis};
use blam_tags::math::real_math::{basis_apply, clamped_unit, plus};
use blam_tags::math::{RealEulerAngles3d, RealQuaternion};

/// `c_particle_emitter_definition`'s emission shapes, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmissionShape {
    Sprayer,
    Disc,
    Globe,
    Implode,
    Tube,
    Halo,
    Debris,
    Line,
    ImpactContour,
    ImpactArea,
    Breakable,
    /// ODST's: from the points of the emitter's `custom shape`.
    CustomPoints,
    /// Reach's: anywhere in a box `emission radius` out each way.
    Cube,
    /// Reach's: along x from -1 to 1, out to `emission radius` around it.
    Cylinder,
    /// Reach's: as `Line`, drawn from the local random seed.
    UnweightedLine,
    /// Reach's: a box of `emission radius` that `axis scale` flattens.
    Plane,
    /// Halo 4's `planar orbit`: on a circle of `emission radius` about the
    /// emitter's x, heading along the circle.
    PlanarOrbit,
    /// Halo 4's `sphere orbit`: on a sphere of `emission radius`, heading
    /// square to the way out.
    SphereOrbit,
}

/// ODST's `s_particle_emitter_custom_points::s_point`, decompressed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CustomPoint {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

/// A `particle_emitter_custom_points`.
fn read_custom_points(tags: &Tags, emitter: TagStruct<'_>) -> Vec<CustomPoint> {
    let Some(tag) = emitter.reference("custom shape").and_then(|shape| tags.noted(tags.tag(shape))) else {
        return Vec::new();
    };
    let root = tag.root();
    let (scale, offset) = (root.read_vec3("compression scale"), root.read_vec3("compression offset"));
    let word = |point: &TagStruct<'_>, name: &str| point.int(name) as f32;
    root.elements("points")
        .iter()
        .map(|point| CustomPoint {
            position: [
                word(point, "position_x") * scale.i + offset.i,
                word(point, "position_y") * scale.j + offset.j,
                word(point, "position_z") * scale.k + offset.k,
            ],
            normal: ["normal_x", "normal_y", "normal_z"].map(|name| word(point, name) / 127.0),
        })
        .collect()
}

/// `initialize_particle`'s custom shape: `emission radius` chooses the point
/// and `emission angle` how far its normal leans to a random direction, in a
/// straight line rather than around the sphere.
pub fn emit_from_points(
    points: &[CustomPoint],
    radius: f32,
    angle_degrees: f32,
    random: &mut Random,
) -> ([f32; 3], [f32; 3]) {
    if points.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let at = ((points.len() as f32 * radius) as i32).clamp(0, points.len() as i32 - 1) as usize;
    let point = points[at];
    let stray = (angle_degrees / 180.0).clamp(0.0, 1.0);
    let toward = random.direction();
    (
        point.position,
        std::array::from_fn(|axis| (1.0 - stray) * point.normal[axis] + stray * toward[axis]),
    )
}

impl EmissionShape {
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "sprayer" => Self::Sprayer,
            "disc" => Self::Disc,
            "globe" => Self::Globe,
            "implode" => Self::Implode,
            "tube" => Self::Tube,
            "halo" => Self::Halo,
            "debris" => Self::Debris,
            "line" => Self::Line,
            "custom points" => Self::CustomPoints,
            "impact contour" => Self::ImpactContour,
            "impact area" => Self::ImpactArea,
            "breakable surface" => Self::Breakable,
            "cube" => Self::Cube,
            "cylinder" => Self::Cylinder,
            "unweighted line" => Self::UnweightedLine,
            "plane" => Self::Plane,
            "planar orbit" => Self::PlanarOrbit,
            "sphere orbit" => Self::SphereOrbit,
            // Among the rest, `boat hull surface` and `jetwash`: Reach's
            // `particle_simulation_initialize_particle`, which needs a boat
            // or a jetwash simulation the preview does not run.
            _ => return None,
        })
    }
}

/// `e_particle_attachment_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleTrigger {
    Birth,
    Death,
    Collision,
    /// Halo 2's `attached particle systems`: made with the particle, they
    /// follow it, and their age runs over its lifespan (`sub_5E0850`).
    Carried,
}

/// `emission_axis_enum`, for what turns about an axis of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleAxis {
    Constant,
    Cone,
    Disc,
    Globe,
}

impl ParticleAxis {
    pub fn named(name: &str) -> Self {
        match name {
            "cone" => Self::Cone,
            "disc" => Self::Disc,
            "globe" => Self::Globe,
            _ => Self::Constant,
        }
    }

    /// `initialize_particle`'s, about `reference` of x, y and z: the turn
    /// drawn before the cone (Ares `particle_system_definitions.cpp` 365-367).
    pub fn pick(self, reference: usize, angle: f32, random: &mut Random) -> [f32; 3] {
        let [i, j, k] = match self {
            Self::Constant => [1.0, 0.0, 0.0],
            Self::Cone => {
                let turn = random.range(0.0, std::f32::consts::TAU);
                let cone = random.range(0.0, angle.to_radians());
                [cone.cos(), turn.sin() * cone.sin(), turn.cos() * cone.sin()]
            }
            Self::Disc => {
                let turn = random.range(0.0, std::f32::consts::TAU);
                [0.0, turn.sin(), turn.cos()]
            }
            Self::Globe => random.direction(),
        };
        match reference {
            1 => [k, i, j],
            2 => [j, k, i],
            _ => [i, j, k],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Emitter {
    pub update: ParticleUpdate,
    /// Its self-acceleration goes straight from one end to the other, on the
    /// card and on the processor ([`ParticleRules::card_lerps`]).
    pub card_lerps: bool,
    /// `becomes gpu when at rest`: a particle that stops moves on to the card.
    pub card_at_rest: bool,
    /// What a pulse's count may fall short of a whole particle by and still
    /// make one: Halo 2's `c_particle_emitter::pulse` (0x68d160) spawns while
    /// `count + 0.0001 >= 1`; Halo 3's floors it.
    pub spawn_slack: f32,
    pub controllers: Vec<ParticleController>,
    pub shape: EmissionShape,
    pub points: Vec<CustomPoint>,
    pub scroll: [f32; 2],
    pub axis: ParticleAxis,
    pub reference_axis: usize,
    pub axis_angle: ParticleProperty,
    pub offset: ParticleProperty,
    pub direction: ParticleProperty,
    pub radius: ParticleProperty,
    pub angle: ParticleProperty,
    pub starting: ParticleProperty,
    pub most: ParticleProperty,
    pub rate: ParticleProperty,
    pub lifespan: ParticleProperty,
    pub acceleration: ParticleProperty,
    pub speed: ParticleProperty,
    pub rotation: ParticleProperty,
    pub rotation_rate: ParticleProperty,
    pub size: ParticleProperty,
    pub scale: ParticleProperty,
    pub tint: ParticleProperty,
    pub alpha: ParticleProperty,
    pub black_point: ParticleProperty,
    pub physics: Option<ParticlePhysics>,
    pub flock: Option<ParticleFlock>,
    /// The `wind` movement of Halo 2, and of Reach on.
    pub wind: Option<ParticleWind>,
    pub collider: Option<ParticleCollider>,
    /// Halo 2's `looping particle`: another only when none are left.
    pub one_at_a_time: bool,
    /// Halo 2's `persistent particle`: age comes round, and nothing dies of it.
    pub persistent: bool,
    /// Without Halo 2's `spread between ticks`, a tick's all start at its end.
    pub bunched: bool,
    /// Halo 2's rotation is all in `rotation`, and what spins it reads the
    /// `particle rotation` input.
    pub rotation_given: bool,
    /// Reach's `volume emitter particle velocities are random`.
    pub volume_random: bool,
    /// Reach's `axis scale`; ones elsewhere.
    pub axis_scale: [f32; 3],
    /// Reach's `turbulence` movement, which only the card runs.
    pub turbulence: Option<ParticleTurbulence>,
    /// Halo 4's `global force` movement and the emitter's attractors and
    /// repulsors.
    pub global_force: Option<ParticleGlobalForce>,
    /// What Halo 4's update adds.
    pub update_terms: Option<EmitterTerms>,
    /// The radius `c_particle_emitter::submit` tests against the view
    /// around the emitter (with its location's bounding sphere). The load step
    /// uses the tag's estimate or recomputes it according to [`EmitterRadius`].
    pub bounding_radius: f32,
}

/// A particle's own radius, in units of its size: a quad's √2/2, or the largest
/// coordinate of its model's bounds (Halo 3 0x1405C2760, Reach 0x140641C80, Halo
/// 4 0x1406DB2F0: the greatest of the six bounds, which the model's outermost
/// vertices touch).
pub(crate) fn particle_radius(look: &ParticleLook) -> f32 {
    if let Some(radius) = look.model_radius {
        return radius;
    }
    let vertices = look.model.iter().flat_map(|model| model.iter()).flatten();
    let reach = vertices.flat_map(|vertex| vertex.position.to_array()).map(f32::abs).fold(0.0, f32::max);
    if reach > 0.0 { reach } else { std::f32::consts::FRAC_1_SQRT_2 }
}

/// What an emitter takes from the system it is read for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmitterScales {
    /// The effect's share of the size scale.
    pub effect: f32,
    /// [`EmitterTerms::size_scale`]: that times the system's own.
    pub system: f32,
    /// [`particle_radius`] of its look.
    pub particle: f32,
}

/// The radius an emitter is tested against the view with, before its location's
/// is added (Ares `particle_emitter.cpp:459`; Halo 4 X 0x82A66720 reads +44), as
/// `effect_postprocess` leaves it at load. `calc_bounding_radius` (Halo 3
/// 0x1406CC880, ODST 0x1407538A0, Reach 0x14093CE20, Halo 4 0x140A536A0) writes
///
/// `emission radius + size · particle radius · scale + life · v + life² · a`
///
/// over what the tag stored: each the property's `get_max` (0x140741EA0: the
/// larger end of its range, the low end of a constant), `v` the initial
/// velocity's, `a` the self-acceleration's less the `get_min` of the physics
/// movement's friction, and `life` the lifespan's, shortened to `v / −a` where
/// `a` is negative. Halo 4's takes the effect's size scale and the larger of the
/// emitter's scale x and y too. The `bounding radius override` stands in for it
/// in no game: each load writes the worked radius over the estimate for every
/// emitter, and `submit` adds that to its location's radius. Halo 3:
/// `effect_postprocess` 0x1405BFD97 calls 0x1406CC880, which stores +8 (the
/// estimate), and `submit` reads +8 (0x1407A2222); the override, at +0Ch, is
/// on neither path. ODST 0x1407538A0 stores its estimate the same way. Halo 4
/// Sapien 0x1406B55DD to 0x140A536A0 stores +2Ch, and `submit` adds +2Ch
/// (0x140A5F88F); H2A 0x1406B3DBD to 0x140A51F80; the override, at +30h, is on
/// neither path.
fn bounding_radius(emitter: TagStruct<'_>, read: &Emitter, scales: EmitterScales, rule: EmitterRadius) -> f32 {
    let friction = match rule {
        EmitterRadius::Stored => return emitter.real("bounding radius estimate"),
        EmitterRadius::Worked { friction } => friction,
        EmitterRadius::Scaled => FrictionParameter::ById,
    };
    let least_friction = read.physics.as_ref().map_or(0.0, |physics| {
        let second = match friction {
            FrictionParameter::Second => second_physics_parameter(emitter),
            FrictionParameter::ById => None,
        };
        second.as_ref().unwrap_or(&physics.air_friction).range_least()
    });
    let (effect, widest) = match rule {
        EmitterRadius::Stored | EmitterRadius::Worked { .. } => (1.0, 1.0),
        EmitterRadius::Scaled => {
            let axes = read.update_terms.as_ref().and_then(|terms| terms.scale.as_ref());
            (scales.effect, axes.map_or(1.0, |[x, y]| x.range_most().max(y.range_most())))
        }
    };
    let speed = read.speed.range_most().abs();
    let pull = read.acceleration.range_most().abs() - least_friction;
    let mut life = read.lifespan.range_most();
    if pull < 0.0 {
        life = life.min(-(speed / pull));
    }
    let size = scales.particle * effect * read.size.range_most() * read.scale.range_most() * widest;
    (read.radius.range_most() + size + (life * life * pull + speed * life)) * effect
}

/// The second parameter of an emitter's own `physics` movement, whatever its id.
fn second_physics_parameter(emitter: TagStruct<'_>) -> Option<ParticleProperty> {
    let movement = emitter.descend("particle movement")?;
    let physics = movement.elements("movements").into_iter().find(|entry| entry.option("type") == "physics")?;
    let second = physics.elements("parameters").into_iter().nth(1)?;
    second.descend("property").and_then(ParticleProperty::unallocated)
}

/// Whether the view, or an earlier step's, sees an emitter at `at`:
/// `visibility_volume_test_sphere` with its bounding radius and its location's
/// (`c_particle_emitter::submit`: Halo 3 Sapien 0x1407A2020, test at
/// 0x1407A2204; ODST 0x140826FB0, 0x140827157; Reach 0x140968160, 0x140968349;
/// Halo 4 0x140A5F630, 0x140A5F847; Halo 2 Anniversary 0x140A5DF10,
/// 0x140A5E156). The six planes of the view's projection are all it asks: no
/// cluster, PVS or portal. One test for the draw and for what the next step
/// does off the screen.
pub(crate) fn emitter_in_view(planes: &[[f32; 4]], emitter: &Emitter, at: [f32; 3], location_radius: f32) -> bool {
    let radius = emitter.bounding_radius + location_radius;
    planes.iter().all(|plane| plane[0] * at[0] + plane[1] * at[1] + plane[2] * at[2] - plane[3] <= radius)
}

/// An emitter's properties, in tag order.
const EMITTER_PROPERTIES: [&str; 18] = [
    "translational offset",
    "relative direction",
    "emission radius",
    "emission angle",
    "emission axis angle",
    "particle starting count",
    "particle max count",
    "particle emission rate",
    "particle lifespan",
    "particle self-acceleration",
    "particle initial velocity",
    "particle rotation",
    "particle initial rotation rate",
    "particle size",
    "particle scale",
    "particle tint",
    "particle alpha",
    "particle alpha black point",
];

/// `emission axis angle`'s place in [`EMITTER_PROPERTIES`]. Every game's
/// `effect_postprocess` gives seeds in tag order (Reach tool 0x140DD5070, Halo 3
/// MCC Sapien 0x1405BFAF0, ODST 0x140645E30).
#[cfg(test)]
const AXIS_ANGLE: usize = 4;

/// Reach's emitter `axis scale`, which tool's postprocess makes ones when it
/// is all nothing.
fn later_axis_scale(raw: [f32; 3]) -> [f32; 3] {
    if raw == [0.0; 3] { [1.0; 3] } else { raw }
}

/// Gives every random input its number, in the order of the game's postprocess.
/// `apart`: the states Halo 4's global force took.
fn allocate(
    properties: &mut [ParticleProperty; 18],
    movements: &mut ParticleMovements,
    terms: Option<&mut EmitterTerms>,
    look: &ParticleLook,
    rules: &ParticleRules,
    apart: u32,
) {
    if rules.postprocess_seeds {
        // `get_used_particle_states` (tool 0x140DD9B40) of the movement, the
        // emitter's own postprocess (0x140AE36E0), then its particle's.
        let taken = movements.allocate_apart(SeedRule::HighestFreeEach) | apart | look.used_states;
        let mut own: Vec<_> = properties.iter_mut().collect();
        if let Some(terms) = terms {
            if let Some([x, y]) = &mut terms.scale {
                own.splice(15..15, [x, y]);
            }
            own.extend(terms.white_point.iter_mut());
        }
        allocate_seeds(&mut own, SeedRule::HighestFree, taken);
        return;
    }
    // Halo 3 MCC Sapien's `effect_postprocess` (0x1405BFAF0; ODST 0x140645E30)
    // starts the emitter's mask from its particle's (`or [rbx], r13d`, from the
    // particle's +0x170) and seeds the eighteen properties in tag order. The
    // movement controllers are seeded by their own postprocess (0x1405C2DF0,
    // ODST 0x140649110), each with a mask of its own that the emitter's does
    // not see.
    movements.allocate_apart(SeedRule::InTurnEach);
    allocate_seeds(&mut properties.iter_mut().collect::<Vec<_>>(), SeedRule::InTurn, look.used_states);
}

impl Emitter {
    /// An emitter of Halo 3 or later, of `look`'s particles, in `system`. None
    /// for a shape no preview runs, or without its properties.
    pub(crate) fn read(
        tags: &Tags,
        rules: &ParticleRules,
        (system, emitter): (TagStruct<'_>, TagStruct<'_>),
        look: &ParticleLook,
        scales: EmitterScales,
    ) -> Option<Self> {
        let shape = EmissionShape::named(&emitter.option("emission shape"))?;
        let system_flagged = |wanted: &str| any_flag(system, "flags", &[wanted]);
        let mut properties: [ParticleProperty; 18] = EMITTER_PROPERTIES
            .iter()
            .map(|name| emitter.descend(name).and_then(ParticleProperty::unallocated))
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()?;
        if rules.actual_material {
            // `c_particle_emitter_definition::postprocess` (0x140A527C0):
            // emitter-only inputs for offset/counts/rate, spawn inputs for shape,
            // lifespan, and launch velocity. Evolving properties may read either.
            const EMITTER: u32 = 0xFC21_7B0A;
            const SPAWN: u32 = 0x0FED_7FFE;
            const ANY: u32 = 0x0FFF_FFFF;
            let allowed = [EMITTER, EMITTER, SPAWN, SPAWN, SPAWN, EMITTER, EMITTER, EMITTER, SPAWN, ANY, SPAWN, ANY, SPAWN, ANY, ANY, ANY, ANY, ANY];
            for (property, allowed) in properties.iter_mut().zip(allowed) {
                property.only_states(allowed);
            }
            // Defaults for the empty constant mappings at 0x141D749E0.
            for index in [7, 8, 13, 14, 16] {
                properties[index] = properties[index].clone().one_where_empty();
            }
        }
        let movement = emitter.descend("particle movement");
        let movement_flagged = |wanted: &str| movement.is_some_and(|movement| any_flag(movement, "flags", &[wanted]));
        let (update, card_at_rest) = particle_update(system_flagged, look.any_attachments, movement_flagged);
        let mut movements = movement.map(|movement| ParticleMovements::read(tags, movement, rules)).unwrap_or_default();
        let (global_force, apart) = match ParticleGlobalForce::read(tags, emitter).filter(|_| rules.postprocess_seeds) {
            Some((force, taken)) => (Some(force), taken),
            None => (None, 0),
        };
        let mut update_terms = rules.emitter_terms.then(|| {
            EmitterTerms::read(emitter, system_flagged("particles live forever"), system_flagged("disable velocity"), scales.system)
        });
        allocate(&mut properties, &mut movements, update_terms.as_mut(), look, rules, apart);
        let [
            offset,
            mut direction,
            radius,
            angle,
            axis_angle,
            starting,
            most,
            rate,
            lifespan,
            acceleration,
            speed,
            rotation,
            rotation_rate,
            size,
            scale,
            tint,
            alpha,
            black_point,
        ] = properties;
        if rules.direction == DirectionBlend::Turns
            && let Some(authored) = emitter.descend("relative direction")
        {
            direction.ends = ["Direction at 0", "Direction at 1"].map(|name| {
                let angles = authored.read_euler2d(name);
                [angles.yaw, angles.pitch, 0.0]
            });
        }
        let scroll = emitter.read_vec2("uv scrolling");
        let axis_scale = emitter.read_point3d("axis scale").to_array();
        let ParticleMovements { physics, flock, wind, collider, turbulence } = movements;
        let mut read = Self {
            update,
            card_lerps: rules.card_lerps,
            card_at_rest,
            spawn_slack: 0.0,
            controllers: flagged_controllers(movement_flagged),
            shape,
            points: read_custom_points(tags, emitter),
            scroll: [scroll.i, scroll.j],
            axis: ParticleAxis::named(&emitter.option("particle axis (for models)")),
            reference_axis: match &*emitter.option("particle reference axis") {
                "y" => 1,
                "z" => 2,
                _ => 0,
            },
            axis_angle,
            offset,
            direction,
            radius,
            angle,
            starting,
            most,
            rate,
            lifespan,
            acceleration,
            speed,
            rotation,
            rotation_rate,
            size,
            scale,
            tint,
            alpha,
            black_point,
            physics,
            flock,
            wind,
            collider,
            one_at_a_time: false,
            persistent: false,
            bunched: false,
            rotation_given: false,
            volume_random: rules.random_volume_velocities
                && any_flag(emitter, "emitter flags", &["volume emitter particle velocities are random"]),
            axis_scale: if rules.scales_axes { later_axis_scale(axis_scale) } else { [1.0; 3] },
            turbulence,
            global_force,
            update_terms,
            bounding_radius: 0.0,
        };
        read.bounding_radius = bounding_radius(emitter, &read, scales, rules.emitter_radius);
        Some(read)
    }

    /// `c_particle_emitter::calc_matrix` (Halo 3 0x1407A0410, ODST 0x1408253A0,
    /// Reach 0x1409661E0, Halo 4 0x140A5D510): its direction turns the location,
    /// and its offset moves along that. An object's scale reaches it in its
    /// location's place alone; the axes stay units.
    pub(crate) fn frame(&self, blend: DirectionBlend, (origin, axes): ([f32; 3], [[f32; 3]; 3]), state: &ParticleState) -> ([f32; 3], [[f32; 3]; 3]) {
        let along = |direction: [f32; 3]| {
            let direction = clamped_unit(direction);
            turn_of(direction[1].atan2(direction[0]), direction[2].asin())
        };
        let turn = match blend {
            DirectionBlend::Around => along(self.direction.around(state)),
            DirectionBlend::Straight => {
                // Reach calc_matrix (0x1409661E0) calls 0x140436E10 with
                // zero roll. Pitch tilts forward before yaw turns the frame.
                // The same basis rotates the offset and the launch velocity.
                let [x, y, z] = clamped_unit(self.direction.vector(state));
                let (sy, cy) = y.atan2(x).sin_cos();
                let (sp, cp) = z.clamp(-1.0, 1.0).asin().sin_cos();
                [[cy * cp, sy * cp, sp], [-sy, cy, 0.0], [-cy * sp, -sy * sp, cp]]
            }
            DirectionBlend::Turns => {
                let [from, to] = self.direction.ends.map(|[yaw, pitch, _]| {
                    let [i, j, k, w] = matrix3x3_rotation_to_quaternion(turn_of(yaw, pitch));
                    RealQuaternion { i, j, k, w }
                });
                quaternion_basis(from.nlerp(to, self.direction.scalar(state)))
            }
        };
        let turned = turn.map(|row| basis_apply(&axes, row));
        (plus(origin, basis_apply(&turned, self.offset.vector(state))), turned)
    }
}

/// Forward, left and up of a yaw and a pitch.
fn turn_of(yaw: f32, pitch: f32) -> [[f32; 3]; 3] {
    euler_basis(RealEulerAngles3d { yaw, pitch, roll: 0.0 })
}

#[cfg(any(test, feature = "test-support"))]
impl Emitter {
    /// A sprayer with every property at a constant: it makes one particle a
    /// second that lives a second, on the processor, and has no movement.
    pub fn for_test() -> Self {
        let constant = |value: f32| ParticleProperty::fixed(value).expect("a constant");
        Self {
            update: ParticleUpdate::Cpu,
            card_lerps: false,
            card_at_rest: false,
            spawn_slack: 0.0,
            controllers: Vec::new(),
            shape: EmissionShape::Sprayer,
            points: Vec::new(),
            scroll: [0.0; 2],
            axis: ParticleAxis::Constant,
            reference_axis: 0,
            axis_angle: constant(0.0),
            offset: constant(0.0),
            direction: ParticleProperty { ends: [[1.0, 0.0, 0.0]; 2], ..constant(0.0) },
            radius: constant(0.0),
            angle: constant(0.0),
            starting: constant(0.0),
            most: constant(0.0),
            rate: constant(1.0),
            lifespan: constant(1.0),
            acceleration: constant(0.0),
            speed: constant(1.0),
            rotation: constant(0.0),
            rotation_rate: constant(0.0),
            size: constant(1.0),
            scale: constant(1.0),
            tint: constant(1.0),
            alpha: constant(1.0),
            black_point: constant(0.0),
            physics: None,
            flock: None,
            wind: None,
            collider: None,
            one_at_a_time: false,
            persistent: false,
            bunched: false,
            rotation_given: false,
            volume_random: false,
            axis_scale: [1.0; 3],
            turbulence: None,
            global_force: None,
            update_terms: None,
            bounding_radius: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emitter_pointing(ends: [[f32; 3]; 2], share: f32) -> Emitter {
        let constant = |value: f32| ParticleProperty::fixed(value).expect("a constant");
        let direction = ParticleProperty { ends, ..constant(share) };
        Emitter { direction, ..Emitter::for_test() }
    }

    /// m10's first river crest points past vertical, so reconstructing the
    /// direction gives a half-turn of yaw and a pitch of -85 degrees.
    #[test]
    fn reach_m10_crest_offset_and_launch_follow_the_same_turn() {
        let (sp, cp) = (-95.0_f32).to_radians().sin_cos();
        let mut emitter = emitter_pointing([[cp, 0.0, sp]; 2], 0.0);
        emitter.offset.ends = [[-1.6, 0.0, -0.4]; 2];
        let (s, c) = 15.0_f32.to_radians().sin_cos();
        let marker = ([166.78473, 91.93161, 6.500116], [[0.0, 0.0, 1.0], [c, -s, 0.0], [s, c, 0.0]]);
        let (origin, axes) = emitter.frame(DirectionBlend::Straight, marker, &ParticleState::default());
        let velocity = axes[0].map(|v| v * 3.5);
        let near = |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-4);
        assert!(near(origin, [167.18824, 93.43754, 7.03804]), "{origin:?}");
        assert!(near(velocity, [-0.90242, -3.36788, -0.30505]), "{velocity:?}");
    }

    /// Halo 3 (and ODST, by its rules) lets no `bounding radius override` stand
    /// in for the worked radius: `calc_bounding_radius` (Sapien 0x1406CC880,
    /// called at 0x1405BFD97) stores +8 over the estimate and `submit` reads +8
    /// (0x1407A2222); the override, at +0Ch, is read by neither. An emitter
    /// with an override of 9 works its radius out as one without.
    #[test]
    fn halo3_emitters_never_read_the_bounding_radius_override() {
        use blam_tags::{TagFieldData, TagFile};
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo3_mcc/effect.json")).expect("the effect layout");
        for block in ["events", "events[0]/particle systems", "events[0]/particle systems[0]/emitters"] {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(block).expect(block);
            field.as_block_mut().expect(block).add_element();
        }
        let scales = EmitterScales { effect: 1.0, system: 1.0, particle: std::f32::consts::FRAC_1_SQRT_2 };
        let radius = |tag: &TagFile| {
            let emitter = tag.root().elements("events")[0].elements("particle systems")[0].elements("emitters")[0];
            bounding_radius(emitter, &Emitter::for_test(), scales, ParticleRules::HALO3.emitter_radius)
        };
        let worked = radius(&tag);
        let path = "events[0]/particle systems[0]/emitters[0]/bounding radius override";
        tag.root_mut().field_path_mut(path).expect(path).set(TagFieldData::Real(9.0)).expect(path);
        assert_eq!(radius(&tag), worked, "the override is not read");
        assert!((worked - (1.0 + std::f32::consts::FRAC_1_SQRT_2)).abs() < 1e-6, "life times speed and the particle's own: {worked}");
        assert_eq!(ParticleRules::ODST.emitter_radius, ParticleRules::HALO3.emitter_radius);
    }

    /// Two opposite angles meet halfway in the turn between them, where two
    /// directions meet in a point.
    #[test]
    fn each_games_direction_goes_its_own_way_between_its_ends() {
        let level = ([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let forward = |ends, share, blend| emitter_pointing(ends, share).frame(blend, level, &ParticleState::default()).1[0];
        let near = |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-4);
        let quarter = std::f32::consts::FRAC_PI_2;
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let angles = [[quarter, 0.0, 0.0], [0.0; 3]];
        assert!(near(forward(angles, 0.0, DirectionBlend::Turns), [0.0, 1.0, 0.0]));
        assert!(near(forward(angles, 0.5, DirectionBlend::Turns), [half, half, 0.0]));
        let vectors = [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]];
        let straight = forward(vectors, 0.5, DirectionBlend::Straight);
        assert!(near(straight, clamped_unit([0.5, 1.5, 0.0])), "{straight:?}");
    }

    #[test]
    fn a_custom_shape_picks_its_point_by_radius_and_strays_by_angle() {
        let mut random = Random(1);
        let point = |x: f32| CustomPoint { position: [x, 0.0, 0.0], normal: [0.0, 0.0, 1.0] };
        let points = [point(1.0), point(2.0), point(3.0), point(4.0)];
        assert_eq!(emit_from_points(&points, 0.0, 0.0, &mut random), (point(1.0).position, [0.0, 0.0, 1.0]));
        assert_eq!(emit_from_points(&points, 0.5, 0.0, &mut random).0, point(3.0).position);
        assert_eq!(emit_from_points(&points, 1.0, 0.0, &mut random).0, point(4.0).position, "the last, not past it");
        assert_eq!(emit_from_points(&points, -1.0, 0.0, &mut random).0, point(1.0).position);
        let (_, strayed) = emit_from_points(&points, 0.0, 90.0, &mut random);
        assert_ne!(strayed, [0.0, 0.0, 1.0]);
        assert_eq!(emit_from_points(&[], 0.5, 0.0, &mut random), ([0.0; 3], [0.0; 3]));
    }

    #[test]
    fn a_line_runs_along_y_and_a_breakable_has_nothing_of_its_own() {
        use crate::effects::particles::sim::emit;
        let mut random = Random(3);
        let (place, _) = emit(EmissionShape::Line, 2.0, 0.0, false, &mut random);
        assert_eq!(place[0], 0.0);
        assert!(place[1].abs() <= 2.0 && place[1] != 0.0, "{place:?}");
        assert_eq!(emit(EmissionShape::Breakable, 2.0, 30.0, false, &mut random), ([0.0; 3], [0.0; 3]));
    }

    #[test]
    fn a_reference_axis_rotates_the_picked_axis_round() {
        let mut random = Random(1);
        assert_eq!(ParticleAxis::Constant.pick(0, 0.0, &mut random), [1.0, 0.0, 0.0]);
        assert_eq!(ParticleAxis::Constant.pick(1, 0.0, &mut random), [0.0, 1.0, 0.0]);
        assert_eq!(ParticleAxis::Constant.pick(2, 0.0, &mut random), [0.0, 0.0, 1.0]);
    }

    /// The cone's turn about the axis is drawn before its tilt.
    #[test]
    fn a_cone_axis_draws_its_turn_first() {
        let mut draws = Random(31);
        let turn = draws.range(0.0, std::f32::consts::TAU);
        let cone = draws.range(0.0, 40f32.to_radians());
        let axis = ParticleAxis::Cone.pick(0, 40.0, &mut Random(31));
        assert_eq!(axis, [cone.cos(), turn.sin() * cone.sin(), turn.cos() * cone.sin()]);
    }

    /// An `axis scale` of all nothing is ones after the postprocess.
    #[test]
    fn reachs_axis_scale_of_nothing_is_ones() {
        assert_eq!(later_axis_scale([0.0; 3]), [1.0; 3]);
        assert_eq!(later_axis_scale([0.0, 2.0, 2.0]), [0.0, 2.0, 2.0]);
    }

    /// An unranged property that reads `particle random`.
    fn random_property() -> ParticleProperty {
        use blam_tags::TagFunction;
        use blam_tags::tag_function::{FunctionType, H2Function};
        use crate::effects::particles::property::ParticleInput;
        let mut function = H2Function::new(FunctionType::Identity);
        function.set_clamp_range(0.0, 1.0).expect("a scalar function");
        ParticleProperty {
            input: ParticleInput::Random,
            range: ParticleInput::Other,
            adds: None,
            modifier: ParticleInput::Other,
            function: std::sync::Arc::new(TagFunction::H2(function)),
            ends: [[0.0; 3]; 2],
            scale: 1.0,
        }
    }

    /// The seeds an emitter's eighteen random properties get, in tag order.
    fn seeded(rules: &ParticleRules) -> Vec<crate::effects::particles::property::ParticleInput> {
        let mut properties: [ParticleProperty; 18] = std::array::from_fn(|_| random_property());
        allocate(&mut properties, &mut ParticleMovements::default(), None, &ParticleLook::for_test(), rules, 0);
        properties.iter().map(|property| property.input).collect()
    }

    /// Every game seeds an emitter's properties in tag order, the axis angle
    /// fifth. Reach (tool 0x140DD5070, Sapien 0x1409290E0) hands out the highest
    /// free state, so the fifth gets state 7. Halo 3 MCC Sapien's
    /// `effect_postprocess` (0x1405BFAF0) calls the allocator (0x1406DD320)
    /// for the properties at +0x18, +0x50, +0x88, +0xA8, +0xC8 (`emission axis
    /// angle`), +0xE8 on, and ODST's (0x140645E30, allocator 0x14076C980) for
    /// +0x28 on in the same order: the state after the highest taken, so
    /// the fifth gets the fifth seed.
    #[test]
    fn every_game_seeds_the_emission_axis_angle_fifth() {
        use crate::effects::particles::property::ParticleInput::Seed;
        assert_eq!(EMITTER_PROPERTIES[AXIS_ANGLE], "emission axis angle");
        assert_eq!(seeded(&ParticleRules::REACH)[4], Seed(3), "the fifth: state 7");
        for rules in [&ParticleRules::HALO3, &ParticleRules::ODST] {
            let seeds = seeded(rules);
            assert_eq!(seeds[..8], [Seed(0), Seed(1), Seed(2), Seed(3), Seed(4), Seed(5), Seed(6), Seed(7)], "in tag order");
            assert_eq!(seeds[AXIS_ANGLE], Seed(4));
        }
    }

    /// The first emitter of `effect`'s first system in `game`'s kit.
    fn kit_emitter(tags: &Tags, effect: &str) -> std::sync::Arc<Emitter> {
        use crate::effects::particles::system::ParticleSystemDefinition;
        let tag = tags.tag((b"effe", effect)).unwrap_or_else(|error| panic!("{effect}: {error}"));
        let event = tag.root().elements("events")[0];
        let system = event.elements("particle systems")[0];
        let read = ParticleSystemDefinition::read(system, event, 1.0, tags).expect("a particle system that reads");
        std::sync::Arc::clone(&read.emitters[0])
    }

    /// With `BLAM_TEST_H3EK`: plain physics goes on the card, colliding stays
    /// on the processor, and a template's movements need the emitter's own
    /// flags. halochunk_impact's emitter flags `physics` alone and its particle
    /// has no attachments; its physics parameters are clamped from 0, 2 and 1;
    /// tentacle_erupt's flags `collide with structure`; flood_spew's flags
    /// nothing, under the `_default` template.
    #[test]
    fn kit_emitters_update_where_tool_puts_them_and_move_as_their_flags_say() {
        use crate::effects::particles::property::ParticleState;
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo3) else { return };
        let tags = kit.tags();
        let plain = kit_emitter(&tags, r"fx\cinematics\120lc_activation\02\shot_03\halochunk_impact");
        assert_eq!(plain.update, ParticleUpdate::Gpu);
        assert_eq!(plain.controllers, [ParticleController::Physics]);
        let state = ParticleState { system_age: 0.5, effect_a: 1.0, effect_b: 1.0, lod: 1.0, ..Default::default() };
        let physics = plain.physics.as_ref().map(|physics| physics.on_card(&state, 1.0));
        assert_eq!(physics, Some([0.0, 2.0, 1.0]), "gravity, air and rotational friction");

        let colliding = kit_emitter(&tags, r"fx\cinematics\100ld_confront_truth\07\shot_04\tentacle_erupt");
        assert_eq!(colliding.update, ParticleUpdate::Cpu);
        assert!(colliding.controllers.contains(&ParticleController::Collider));

        let unflagged = kit_emitter(&tags, r"fx\cinematics\040lb_cov_flee\08\shot_4\flood_spew");
        assert!(unflagged.controllers.is_empty(), "{:?}", unflagged.controllers);
        assert!(unflagged.physics.is_none(), "the template's physics is not the emitter's");
    }

    /// With `BLAM_TEST_HREK`: fly_swarm's one emitter is a `plane` of axis scale
    /// (0, 2, 2) whose movement flags `physics` and `turbulence`, and its
    /// particle has no attachments, so it runs on the card with its turbulence.
    #[test]
    fn kit_reach_swarm_emits_from_a_flattened_plane_with_turbulence() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloReach) else { return };
        let tags = kit.tags();
        let plane = kit_emitter(&tags, r"fx\fx_library\ambient\nature\bug_swarm\fly_swarm");
        assert_eq!(plane.shape, EmissionShape::Plane);
        assert_eq!(plane.axis_scale, [0.0, 2.0, 2.0]);
        assert_eq!(plane.update, ParticleUpdate::Gpu);
        assert!(plane.turbulence.is_some(), "its turbulence");
    }
}
