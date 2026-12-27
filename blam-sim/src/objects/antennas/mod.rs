//! Posed antennas share a sprite record and keep their physics in the world.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::bitmap::{BitmapHeader, PastEnd, speartest_sprite_scale};
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, Plane, SphereTest, UNSET, cross, length as vector_length, minus, nonzero_unit, rotate_about_axis_first, sphere_test};
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effect_world::{CarriedNow, PartKey, PartLocation, RunningPart, WorldStep};
use crate::effects::light_volumes::VolumeQuad;
use crate::effects::particles::shader::SpriteShader;
use crate::game::world_clock::Discontinuity;
use crate::objects::object_attachments::Carried;
use crate::objects::object_functions::names::FunctionsAt;
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::ObjectStates;
use crate::physics::point_physics::{PhysicsConstants, PointPhysicsDefinition};
use crate::render::render_view::{View, ViewFrame, view_frame_of};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

mod antenna_halo1;
mod antenna_reach;
mod antenna_speartest;
pub(crate) mod spring;
#[cfg(test)]
mod antenna_halo1_tests;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone)]
pub struct AntennaDefinition {
    pub tag: TagReference,
    pub marker: String,
    pub bitmap: Option<TagReference>,
    pub vertices: Vec<AntennaVertex>,
    pub curve: Option<AntennaCurve>,
    pub spring: Option<AntennaSpring>,
    pub fade_pixels: f32,
    pub shader: Option<Arc<SpriteShader>>,
    classic: bool,
    /// The 1999 Halo CE's: its links are moved by numbers of their own.
    speartest: Option<antenna_speartest::ChainForces>,
    /// Its links move on their own (Halo CE; Halo 2 from two vertices on,
    /// 0xA66C90), and sleep while nobody draws them.
    chained: bool,
    total_length: f32,
    constants: &'static PhysicsConstants,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AntennaSpring {
    pub strength: f32,
    pub length: f32,
    pub physics: Option<Arc<PointPhysicsDefinition>>,
}

pub(crate) fn reference(root: TagStruct<'_>, name: &str) -> Option<TagReference> {
    root.reference(name).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
}

pub(crate) fn own_reference(cx: &BuildContext<'_>) -> TagReference {
    TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() }
}

impl RuntimeTag for AntennaDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let game = cx.game().unwrap_or(GameId::HaloReach);
        let (classic, wide) = match game {
            GameId::HaloCe | GameId::HaloCeSpeartest => (true, false),
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => (false, false),
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => (false, true),
        };
        let speartest = (game == GameId::HaloCeSpeartest).then(|| antenna_speartest::ChainForces::read(&root));
        let trim = if speartest.is_some() { 0.0 } else if wide { antenna_reach::REACH_ANTENNA_TRIM } else { ANTENNA_TRIM };
        let bitmap = reference(root, if speartest.is_some() { "texture" } else { "bitmaps" });
        let header = bitmap.as_ref().and_then(|bitmap| cx.noted(cx.runtime::<BitmapHeader>(bitmap, &())));
        let real = |name| root.read_real(name).unwrap_or(0.0);
        let listed = root.elements("vertices");
        let total: f32 = listed.iter().map(|vertex| vertex.read_real("length").unwrap_or(0.0)).sum();
        let has_curve = root.field("point of bend").is_some();
        let curve = has_curve.then(|| AntennaCurve {
            total_length: total.max(0.0001),
            point_of_bend: real("point of bend"),
            starting_bend: real("starting bend"),
            ending_bend: real("ending bend"),
        });
        let physics = root.reference("physics").and_then(|physics| cx.noted(cx.runtime::<PointPhysicsDefinition>(physics, &())));
        let chained = classic || game == GameId::Halo2 && listed.len() > 1;
        let spring = (chained || has_curve).then(|| AntennaSpring {
            strength: real("spring strength coefficient"),
            length: curve.map_or(total, |curve| curve.total_length),
            physics,
        });
        let fade_pixels = antenna_halo1::ANTENNA_FADE_PIXELS;
        let (falloff, cutoff) = (real("falloff pixels"), real("cutoff pixels"));
        // The 1999 build's goes by the distance, view by view.
        let fade = if speartest.is_some() || !classic && falloff == cutoff { 1.0 } else { (fade_pixels - cutoff) / (falloff - cutoff) };
        let fade = if fade >= 0.0 { fade.min(1.0) } else { 0.0 };
        // The length of a link is that of its sprite, whose image has a scale.
        let sprite_scale = match (&speartest, &bitmap) {
            (Some(_), Some(bitmap)) => cx.noted(cx.tag(bitmap)).and_then(|tag| speartest_sprite_scale(&tag.root())).unwrap_or(1.0),
            _ => 1.0,
        };
        let count = listed.len();
        let mut hermite_t = 0.0;
        let vertices = listed.into_iter().enumerate().map(|(index, vertex)| {
            let length = vertex.read_real("length").unwrap_or(0.0);
            if let Some(curve) = curve {
                // Halo 3 0x1409DE2C0 and Reach 0x141152D20 weight the
                // parameter by vertex index and force the final point to 1.
                let spread = count as f32 / 20.0;
                let weight = 1.0 - spread + 2.0 * spread * (index as f32 / count as f32);
                hermite_t += weight * (length / curve.total_length);
                if index + 1 == count {
                    hermite_t = 1.0;
                }
            }
            let sequence = vertex.read_int_any("sequence index").unwrap_or(0).max(0) as usize;
            let sprite = header.as_deref().and_then(|header| antenna_sprite(header, sequence, trim, cx.rules().bitmaps.past_end));
            let [red, green, blue, alpha] = vertex.argb("color");
            AntennaVertex {
                offset: vertex_rest_offset(vertex.read_euler2d("angles"), length),
                color: [red, green, blue, if classic { alpha * fade } else if has_curve { alpha } else { fade }],
                rect: sprite.map_or([0.0; 4], |sprite| sprite.rect),
                registration: sprite.map_or([0.0; 2], |sprite| sprite.registration),
                scale: sprite.map_or(0.0, |sprite| length / sprite.covered * sprite_scale),
                covered: sprite.map_or(0.0, |sprite| sprite.covered),
                hermite_t,
                width: if wide { sprite.map(|sprite| real("texel to world width scale") * sprite.width) } else { None },
                image: sprite.map_or(0, |sprite| sprite.index),
                strength: vertex.read_real("spring strength coefficient").unwrap_or(0.0),
            }
        }).collect();
        Ok(Self {
            tag: own_reference(cx),
            marker: root.read_string_id("attachment marker name").or_else(|| root.read_string("attachment marker name")).unwrap_or_default(),
            bitmap, vertices, curve, spring, fade_pixels, shader: None, classic, speartest, chained,
            constants: PhysicsConstants::of(game), total_length: total,
        })
    }

    fn heap_bytes(&self) -> usize {
        self.tag.path.capacity() + self.marker.capacity()
            + self.bitmap.as_ref().map_or(0, |bitmap| bitmap.path.capacity())
            + self.vertices.capacity() * size_of::<AntennaVertex>()
    }

    fn same(&self, old: &Self) -> bool {
        let shader = match (&self.shader, &old.shader) {
            (None, None) => true,
            (Some(current), Some(previous)) => Arc::ptr_eq(current, previous),
            (Some(_), None) | (None, Some(_)) => false,
        };
        shader && self.tag == old.tag && self.marker == old.marker && self.bitmap == old.bitmap
            && self.vertices == old.vertices && self.curve == old.curve && self.spring == old.spring
            && self.fade_pixels == old.fade_pixels && self.classic == old.classic
            && self.chained == old.chained && self.speartest == old.speartest
            && self.total_length == old.total_length && self.constants == old.constants
    }
}

/// The last draw resets this counter (Halo CE antenna 0x734C50, flag 0x732A00;
/// Halo 2 antenna 0xA66EE0, 0xA67F00).
#[derive(Debug, Default)]
pub(crate) struct ClassicSleep(u8);

impl ClassicSleep {
    /// Never drawn: the first draw settles it.
    pub(crate) const UNDRAWN: Self = Self(6);

    pub(crate) fn wake(&mut self, visible: bool) -> bool {
        let settle = visible && self.0 > 5;
        if visible {
            self.0 = 0;
        }
        settle
    }

    pub(crate) fn tick(&mut self) -> bool {
        self.0 = self.0.saturating_add(1);
        self.0 < 5
    }

    pub(crate) fn needs_step(&self) -> bool {
        self.0 <= 5
    }
}

/// Whether a view draws what `object` hangs on, and with it the widget: the
/// root's sphere decides, not where the widget is (Halo CE 0x66FAC0 and
/// 0x5E72C0, Halo 2 0x8210B0). Its clusters are not asked for here, so a widget
/// behind a wall stays awake. With no view there is nothing to sleep for.
pub(crate) fn carrier_in_view(frustums: &[Vec<Plane>], states: &ObjectStates, object: ObjectIndex) -> bool {
    let root = states.objects().get(object).map_or(object, |placed| placed.root);
    let bounds = &states.row(root).sphere;
    frustums.is_empty() || frustums.iter().any(|planes| sphere_test(planes, bounds) != SphereTest::Outside)
}

/// Owned placement snapshot for view-independent simulation.
pub(crate) struct PosedWidget<D> {
    pub(crate) carried: Carried<D>,
    pub(crate) frame: [f32; 12],
    pub(crate) cluster: Option<ClusterReference>,
    pub(crate) bounds: BoundingSphere,
    pub(crate) shown: bool,
    change_color: Option<[f32; 3]>,
    scales: [crate::objects::object_functions::names::FunctionValue; 2],
    age: f32,
    time: f64,
}

impl<D> PosedWidget<D> {
    pub(crate) fn new(carried: Carried<D>) -> Self {
        Self {
            frame: carried.at.local,
            carried,
            cluster: None,
            bounds: BoundingSphere { center: [0.0; 3], radius: 0.0 },
            shown: false,
            change_color: None,
            scales: [crate::objects::object_functions::names::FunctionValue::ON; 2],
            age: 0.0,
            time: 0.0,
        }
    }

    pub(crate) fn follow(&mut self, cx: &WorldStep<'_>) {
        let object = self.carried.at.object;
        let row = cx.states.row(object);
        let now = cx.states.now(&self.carried);
        self.shown = row.shown;
        self.frame = now.frame;
        self.cluster = cx.around.cluster(self.origin()).or(row.cluster);
        self.change_color = now.change_color;
        self.scales = now.scales;
        self.age = now.age;
        self.time = now.time;
    }

    pub(crate) fn origin(&self) -> [f32; 3] {
        [self.frame[9], self.frame[10], self.frame[11]]
    }

    pub(crate) fn part(&self, key: PartKey) -> RunningPart<'_, D> {
        RunningPart {
            key, definition: &self.carried.definition, location: PartLocation::known(self.cluster), bounds: self.bounds, through_walls: false,
            now: CarriedNow {
                object: Some(self.carried.at.object), frame: self.frame, functions: FunctionsAt::EMPTY,
                change_color: self.change_color, scales: self.scales, time: self.time, age: self.age, made_by_effect: false,
            },
        }
    }
}

#[derive(Default)]
pub struct AntennaWorld {
    runs: BTreeMap<PartKey, AntennaRun>,
    next: u32,
}

struct AntennaRun {
    posed: PosedWidget<AntennaDefinition>,
    chain: antenna_halo1::Chain,
    tip: Option<spring::Tip>,
    sleep: ClassicSleep,
    points: Vec<[f32; 3]>,
}

impl AntennaWorld {
    /// Halo CE and Halo 2 have room for 24 (0x7348D0) and 12 (0xA67660) and
    /// make no more. Not followed: Death Island's vehicles have 44.
    pub(crate) fn new(antennas: Vec<Carried<AntennaDefinition>>) -> Self {
        let mut world = Self::default();
        world.replace(&[], antennas);
        world
    }

    pub(crate) fn replace(&mut self, family: &[ObjectIndex], antennas: Vec<Carried<AntennaDefinition>>) {
        self.runs.retain(|_, run| !family.contains(&run.posed.carried.at.object));
        for antenna in antennas {
            let key = PartKey { run: antenna.at.object.0, slot: self.next };
            self.next += 1;
            self.runs.insert(key, AntennaRun {
                posed: PosedWidget::new(antenna), chain: Default::default(), tip: None, sleep: ClassicSleep::UNDRAWN, points: Vec::new(),
            });
        }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let mut frustums = None;
        for run in self.runs.values_mut() {
            run.posed.follow(cx);
            let def = &run.posed.carried.definition;
            let origin = run.posed.origin();
            let forward = nonzero_unit([run.posed.frame[0], run.posed.frame[1], run.posed.frame[2]]).unwrap_or([1.0, 0.0, 0.0]);
            let rest_length = def.spring.as_ref().map_or(def.total_length, |spring| spring.length);
            run.posed.bounds = BoundingSphere { center: origin, radius: rest_length * 2.0 };
            let step = cx.moment.step;
            if matches!(step.discontinuity, Some(Discontinuity::Start | Discontinuity::Seek)) {
                run.chain = Default::default();
                run.tip = None;
                run.sleep = ClassicSleep::UNDRAWN;
            }
            if def.chained {
                if run.chain.is_empty() {
                    run.chain.reset(origin, forward, &def.vertices);
                }
                let planes = frustums.get_or_insert_with(|| cx.moment.eyes.iter().map(View::frustum).collect::<Vec<_>>());
                let visible = run.posed.shown && carrier_in_view(planes, cx.states, run.posed.carried.at.object);
                if let Some(forces) = &def.speartest {
                    // 0x442DF0 a tick, 0x442D70 before it is drawn again.
                    let ticks = if step.ticks() > 0 && run.sleep.tick() { step.ticks() } else { 0 };
                    for _ in 0..ticks {
                        run.chain.step_speartest(def, forces, origin, forward, 1.0);
                    }
                    if run.sleep.wake(visible) {
                        run.chain.step_speartest(def, forces, origin, forward, 5.0);
                    }
                    continue;
                }
                if step.ticks() > 0 && run.sleep.tick() {
                    let dt = step.seconds().min(1.0 / 15.0) as f32;
                    run.chain.step(def, origin, forward, cx.around, cx.moment.time, dt);
                }
                if run.sleep.wake(visible) {
                    // 0x734C50 and 0xA66EE0 settle three times at 0.05 seconds
                    // before drawing.
                    for _ in 0..3 {
                        run.chain.step(def, origin, forward, cx.around, cx.moment.time, 0.05);
                    }
                }
            } else if let (Some(curve), Some(spring)) = (&def.curve, &def.spring) {
                if def.vertices.len() < 2 {
                    continue;
                }
                let tip = run.tip.get_or_insert_with(|| spring::Tip::at_rest(origin, forward, spring));
                for _ in step.each_tick() {
                    tip.step(origin, forward, spring, cx.around, def.constants, step.tick_rate.recip().min(0.0333));
                }
                curve.points(origin, forward, tip.place, def.vertices.iter().map(|vertex| vertex.hermite_t), &mut run.points);
            } else {
                rest_chain(origin, forward, &def.vertices, &mut run.points);
            }
        }
    }

    pub fn moves(&self) -> bool {
        self.runs.values().any(|run| {
            let definition = &run.posed.carried.definition;
            run.posed.shown && definition.spring.is_some() && (!definition.chained || run.sleep.needs_step())
        })
    }

    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, AntennaDefinition>> {
        self.runs.iter().filter(|(_, run)| run.posed.shown && run.points().len() > 1).map(|(&key, run)| run.posed.part(key))
    }

    pub fn quads(&self, key: PartKey, view: &View, out: &mut Vec<VolumeQuad>) {
        if let Some(run) = self.runs.get(&key).filter(|run| run.posed.shown) {
            run.posed.carried.definition.quads(run.points(), &view_frame_of(view), out);
        }
    }
}

impl AntennaRun {
    fn points(&self) -> &[[f32; 3]] {
        if self.posed.carried.definition.chained { self.chain.points() } else { &self.points }
    }
}

fn rest_chain(mut origin: [f32; 3], mut forward: [f32; 3], vertices: &[AntennaVertex], points: &mut Vec<[f32; 3]>) {
    points.clear();
    points.push(origin);
    for vertex in vertices {
        let offset = aimed(vertex.offset, forward);
        origin = blam_tags::math::real_math::plus(origin, offset);
        forward = nonzero_unit(offset).unwrap_or(forward);
        points.push(origin);
    }
}

impl AntennaDefinition {
    fn quads(&self, points: &[[f32; 3]], view: &ViewFrame, out: &mut Vec<VolumeQuad>) {
        let left = match (&self.speartest, points.first()) {
            (Some(forces), Some(&marker)) => forces.left(vector_length(minus(marker, view.eye))),
            _ => 1.0,
        };
        if left <= 0.0 {
            return;
        }
        for (vertex, pair) in self.vertices.iter().zip(points.windows(2)) {
            let [start, end] = [pair[0], pair[1]];
            let offset = minus(end, start);
            let length = vector_length(offset);
            if length < UNSET || vertex.covered <= 0.0 || vertex.color[3] <= 0.0 {
                continue;
            }
            let link = offset.map(|axis| axis / length);
            let (across, scales, order, color) = if let Some(width) = vertex.width {
                if width <= 0.0 {
                    continue;
                }
                (cross(minus(start, view.eye), link), [length / vertex.covered, width], BUILD_SPRITE_ORDER, vertex.color.map(|value| value.clamp(0.0, 1.0)))
            } else {
                let sight = if self.speartest.is_some() { minus(start, view.eye) } else if self.classic { minus(view.eye, start) } else { view.forward };
                let scale = if self.curve.is_some() { length / vertex.covered } else { vertex.scale };
                (cross(link, sight), [scale; 2], STRIP_ORDER, [vertex.color[0], vertex.color[1], vertex.color[2], vertex.color[3] * left])
            };
            let across = across.map(|axis| axis / vector_length(across).max(UNSET));
            let corners = sprite_corners(start, link, across, vertex, scales, order)
                .map(|[x, y, z, u, v]| ([x, y, z], [u, v]));
            out.push(VolumeQuad { corners, color, image: vertex.image });
        }
    }
}

/// The first sprite of an antenna vertex's sequence, as `antenna_new` and
/// `get_vertex_scale_by_distance` size it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AntennaSprite {
    /// Left, right, top and bottom, across the bitmap.
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    /// The image of the bitmap it is cut from.
    pub index: u16,
    /// What of the bitmap's width a sprite runs along.
    pub covered: f32,
    /// That image's width, in texels.
    pub width: f32,
}

/// What Halo CE, 2 and 3 take off a sprite's pixels besides its spacing.
const ANTENNA_TRIM: f32 = 1.0;

/// `antenna_new`'s scale for a sprite, or none where a bitmap has no such
/// sprite to draw: its `pixels`, `width · (right - left) - 2 · spacing -
/// trim`, must be more than none.
fn antenna_sprite(
    bitmap: &BitmapHeader,
    sequence: usize,
    trim: f32,
    past_end: PastEnd,
) -> Option<AntennaSprite> {
    let sprite = bitmap.sequences.get(sequence)?.sprites.first()?;
    let index = sprite.bitmap_index as u16;
    let (_, image) = bitmap.image(u32::from(index), past_end)?;
    let width = f32::from(image.width);
    let spacing = f32::from(bitmap.sprite_spacing);
    let rect = sprite.rect();
    let pixels = (rect[1] - rect[0]) * width - spacing * 2.0 - trim;
    (pixels > 0.0).then_some(AntennaSprite {
        rect,
        registration: sprite.registration_point,
        index,
        covered: pixels / width,
        width,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct AntennaVertex {
    pub image: u16,
    strength: f32,
    /// `sub_A63CD0`: where the next vertex lies, with +Z the way this one points.
    pub offset: [f32; 3],
    pub color: [f32; 4],
    /// Left, right, top and bottom of the sprite, across the bitmap.
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    /// World units per width of the bitmap: `antenna_new` runs the sprite the
    /// length of the link.
    pub scale: f32,
    /// What of the bitmap's width a sprite runs along.
    pub covered: f32,
    /// Where along the curve this link ends, for an antenna that has one.
    pub hermite_t: f32,
    /// Reach's: how wide the sprite is, in world units, as `build_sprite`
    /// scales its `texel to world width scale` by the bitmap's width; none
    /// where the sprite has no pixels to draw.
    pub width: Option<f32>,
}

/// Halo 3's antenna: one curve through two points, with each link a stretch of
/// it, as `antenna_get_hermite_vectors` sets it up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntennaCurve {
    pub total_length: f32,
    pub point_of_bend: f32,
    pub starting_bend: f32,
    pub ending_bend: f32,
}

impl AntennaCurve {
    /// Where `antenna_update`'s spring rests the far end: straight out of the
    /// marker, with no gravity or motion on it.
    pub fn rest(&self, origin: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|axis| origin[axis] + direction[axis] * self.total_length)
    }

    /// `c_hermite::evaluate` from `origin` to the far end at `end`, as
    /// `antenna_get_hermite_vectors` sets it up.
    fn points(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        end: [f32; 3],
        at: impl Iterator<Item = f32>,
        points: &mut Vec<[f32; 3]>,
    ) {
        let along = |distance: f32| -> [f32; 3] {
            std::array::from_fn(|axis| origin[axis] + direction[axis] * distance)
        };
        let bend = along(self.total_length * self.point_of_bend);
        let start_tangent = direction.map(|axis| axis * self.starting_bend);
        let end_tangent: [f32; 3] =
            std::array::from_fn(|axis| (end[axis] - bend[axis]) * self.ending_bend);
        points.clear();
        points.push(origin);
        points.extend(at.map(|t| -> [f32; 3] {
            let (square, cube) = (t * t, t * t * t);
            let h1 = 2.0 * cube - 3.0 * square + 1.0;
            let h2 = -2.0 * cube + 3.0 * square;
            let h3 = cube - 2.0 * square + t;
            let h4 = cube - square;
            std::array::from_fn(|axis| {
                h1 * origin[axis]
                    + h2 * end[axis]
                    + h3 * start_tangent[axis]
                    + h4 * end_tangent[axis]
            })
        }));
    }
}

/// A vertex's rest offset from its `angles` and `length`, as a vector of the
/// link's own frame (+Z toward the next vertex at a pitch of 0). Halo CE's
/// tool fills the vertex's runtime offset this way in the vertex block's
/// postprocess (MCC `haloce_mcc_tool` 0x525120: `cos(yaw) · length ·
/// sin(pitch)`, `sin(yaw) · length · sin(pitch)`, `cos(pitch) · length`, in
/// that order), and Halo 2's and Halo 3's links take the same.
pub fn vertex_rest_offset(
    angles: blam_tags::math::RealEulerAngles2d,
    length: f32,
) -> [f32; 3] {
    [
        angles.yaw.cos() * length * angles.pitch.sin(),
        angles.yaw.sin() * length * angles.pitch.sin(),
        angles.pitch.cos() * length,
    ]
}

/// `offset`, with its +Z swung onto `direction`, as `antenna_update_points`
/// lays out a link.
pub fn aimed(offset: [f32; 3], direction: [f32; 3]) -> [f32; 3] {
    let length = vector_length(direction);
    if length < UNSET {
        return offset;
    }
    let [x, y, z] = direction.map(|axis| axis / length);
    let axis = [-y, x, 0.0];
    let width = vector_length(axis);
    let axis = if width < UNSET {
        [0.0, 1.0, 0.0]
    } else {
        axis.map(|a| a / width)
    };
    rotate_about_axis_first(offset, axis, width, z)
}

/// Which of a sprite's `rect` edges (left, right, top, bottom) each corner
/// takes, u then v: left bottom, right bottom, left top, right top.
pub const STRIP_ORDER: [[usize; 2]; 4] = [[0, 3], [1, 3], [0, 2], [1, 2]];

/// `build_sprite`'s strip: right top, right bottom, left top, left bottom.
pub const BUILD_SPRITE_ORDER: [[usize; 2]; 4] = [[1, 2], [1, 3], [0, 2], [0, 3]];

/// A link's sprite: its corners from `start`, along `link` and to `across`,
/// each texel of `vertex`'s rect off its registration point scaled by
/// `scales` (along, across), in `order`, as place then texel.
pub fn sprite_corners(
    start: [f32; 3],
    link: [f32; 3],
    across: [f32; 3],
    vertex: &AntennaVertex,
    [along_scale, side_scale]: [f32; 2],
    order: [[usize; 2]; 4],
) -> [[f32; 5]; 4] {
    let [left, _, top, _] = vertex.rect;
    let [x, y] = vertex.registration;
    order.map(|[u, v]| {
        let (u, v) = (vertex.rect[u], vertex.rect[v]);
        let along = (u - (left + x)) * along_scale;
        let side = (top + y - v) * side_scale;
        let place: [f32; 3] =
            std::array::from_fn(|axis| start[axis] + link[axis] * along + across[axis] * side);
        [place[0], place[1], place[2], u, v]
    })
}
