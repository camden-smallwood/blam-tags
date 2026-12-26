//! What the engine gives every shader: the row of a view and the row of an
//! instance, which the executor keeps and every pass of the family reads.
//!
//! The names, places and lifetimes of the constants are the tables of
//! `blam_shade::engine_constants`. This module has their values: `given` is the
//! one place that says what a constant holds, for all families, and a game's
//! function fills what it reads (`ViewValues`, `ObjectValues`). Nothing is
//! looked up by name; which members a family's rows have is found once
//! (`FamilyPlan`).
//!
//! What a material or a stage gives for itself is not here: the `Material` and
//! `Draw` blocks are theirs.
//!
//! The light of an instance comes from one of four places, in this order:
//!
//! 1. the studio, where a lone object's light follows the camera or is off;
//! 2. its object's row;
//! 3. the row its piece of the level has in [`PieceLights`];
//! 4. the game's default light.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::{ConstantFamily, ConstantRow, ConstantTable, EngineConstant};
use blam_shade::interface::{BlockLifetime, UniformBlock};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_lights_halo4::H4LightFunction;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectType};
use blam_sim::objects::object_states::{ObjectLight, ObjectState};
use blam_sim::render::lighting_interface::ProbeLighting;
use blam_sim::render::lighting_interface_halo4::{analytic_light_rows, probe_sh_constants};
use blam_sim::render::lighting_interface_reach::per_vertex_lighting_offset_signed;
use blam_sim::render::render_lights::{SIMPLE_LIGHT_SLOTS, SimpleLightRows};
use blam_sim::render::render_objects_static_lighting::{probe_heading, studio_light};
use blam_sim::render::render_objects_static_lighting_halo4::{Halo4ObjectLight, default_sh, h4_turned_vmf};
use blam_sim::render::render_objects_static_lighting_reach::{ReachObjectLight, light_heading};
use blam_sim::render::render_view::{Mat4, View, view_frame_of};
use blam_sim::render_methods::material_submit_halo4::object_parameters;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_lightmap_halo4::{CLEARED_VMF, DEFAULT_LIGHTING, Halo4Vmf, Sh27};
use blam_sim::sky_atm::atmosphere::{AtmosphereConstants, DISABLED};
use blam_sim::structures::structure_lighting_info_halo4::{Halo4AnalyticLight, Halo4LightingInfo};
use blam_sim::visibility::visibility_collection::object_lod_distance;
use blam_tags::game::GameId;

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::lighting_interface_reach::gel::ReachGel;
use crate::effects::rain_reach::{PieceWetness, SurfaceWetness, WetnessAtlas};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_instance::{Instance, InstanceLighting};
use crate::render::render_lights_screen::InlineLights;
use crate::render::render_stages::TargetRef;
use crate::render::render_view_features::view_exposures;
use crate::render::render_world::{WorldKind, WorldRef};
use crate::render::screen_postprocess_halo2::view_planes;
use crate::render::views::game_views::{Halo3View, Halo4View, ReachView};
use crate::render::views::render_view_frame::{GameView, ViewFrame};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{MaterialTexture, ObjectRows, ViewVariant};

// ---------------------------------------------------------------------------
// What others make for the rows

/// Rain on surfaces, stand-ins and decorators alike. Dry is
/// `Wetness::default()`.
#[derive(Debug, Clone)]
pub struct Wetness {
    /// How wet the level is, 0 to 1. Above 0 the shaders' wet branch is on
    /// (Reach Sapien `0x140B69AF0`).
    pub amount: f32,
    /// In the order the game sends them:
    ///
    /// - `k_vs_wetness_constants`: the default without a BSP texture. A BSP
    ///   piece supplies the atlas width, vertex offset and positive w.
    /// - `k_ps_wetness_coefficients`: wetness, the game's seconds, how much the
    ///   cubemap takes over, the rain's strength.
    /// - `k_ps_rain_ripple_coefficients`: scale of the ripple picture, its size
    ///   with the margin, how much a splash reflects, its speed.
    pub rows: [[f32; 4]; 3],
    /// Baked shelter from the scenario's lightmap.
    pub surface: Option<Arc<SurfaceWetness>>,
    /// What the rain at the camera leaves of the light: 1 all of it (`dim of
    /// point light`, `dim of imposters`, `dim of decorators`). The first is for
    /// the analytical light of the level's pieces and the bounce light of
    /// objects (haloreach.dll `0x14087DB80`, `0x180292B0C`).
    pub dim_point_light: f32,
    pub dim_imposters: f32,
    pub dim_decorators: f32,
}

impl Wetness {
    pub(crate) const NO_VERTEX_TEXTURE: [f32; 4] = [0.0, 0.0, 0.0, -1.0];

    fn piece(&self, slot: u32, world: WorldRef<'_>) -> Option<(PieceWetness, Option<&WetnessAtlas>)> {
        let origin = *world.assets.origins.instances.get(slot as usize)?;
        self.surface.as_ref()?.piece(origin)
    }
}

impl Default for Wetness {
    fn default() -> Self {
        Self {
            amount: 0.0, rows: [Self::NO_VERTEX_TEXTURE, [0.0; 4], [0.0; 4]], surface: None,
            dim_point_light: 1.0, dim_imposters: 1.0, dim_decorators: 1.0,
        }
    }
}

impl PartialEq for Wetness {
    /// Two pictures are the same by what they name, not by their pixels.
    fn eq(&self, other: &Self) -> bool {
        let same_surface = match (&self.surface, &other.surface) {
            (Some(own), Some(theirs)) => Arc::ptr_eq(own, theirs),
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
        };
        let dims = |wetness: &Self| [wetness.dim_point_light, wetness.dim_imposters, wetness.dim_decorators];
        self.amount == other.amount && self.rows == other.rows && dims(self) == dims(other) && same_surface
    }
}

/// Exposure and self-illumination of one view, the same for every layer it
/// draws ([`view_exposures`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewExposures {
    pub exposure: [f32; 4],
    pub alt_exposure: [f32; 4],
}

/// Textures the engine binds, by role. A material's slot names the role; the
/// answer comes, in this order, from the stage's
/// [`DrawOverrides`](crate::render::render_stages::DrawOverrides), the
/// material's [`SurfaceInputs`](crate::render_methods::material_build::SurfaceInputs),
/// the instance's light ([`light_texture`]) and the view ([`view_texture`]).
pub use blam_sim::render_methods::render_method_forms::ExternTexture;

/// By instance slot of a sky that goes with the camera: its root node's place
/// and its parallax
/// ([`sky_follow`](blam_sim::render::render_sky_reach::sky_follow)).
pub type SkyFollow = HashMap<u32, ([f32; 3], f32)>;

/// `transform` of a sky's part as a camera at `camera` sees it
/// (`adjust_sky_object_position`, Reach Sapien `0x140BAE970`, Halo 4 Sapien
/// `0x140C7BB20`): parallax 0 keeps the sky on the camera, 1 leaves it in the
/// world.
pub fn sky_follow_transform(mut transform: [f32; 12], root: [f32; 3], parallax: f32, camera: [f32; 3]) -> [f32; 12] {
    let [.., x, y, z] = &mut transform;
    for (place, (camera, root)) in [x, y, z].into_iter().zip(camera.into_iter().zip(root)) {
        *place += (camera - root) * (1.0 - parallax);
    }
    transform
}

// ---------------------------------------------------------------------------
// The light of the level's pieces

/// What a load found for the row of every piece of a level that no object row
/// lights: clusters, placed instances and the parts of a sky. A piece without a
/// row takes the game's default light.
#[derive(Debug, Clone, Default)]
pub struct PieceLights {
    /// Index in `lights` by instance slot, [`NO_LIGHT`] for none.
    by_slot: Vec<u32>,
    lights: Vec<PieceLight>,
    /// Halo 4 and Halo 2 Anniversary, by BSP, ascending.
    bsps: Vec<(BspIndex, Halo4BspLight)>,
    skies: SkyFollow,
}

const NO_LIGHT: u32 = u32::MAX;

/// The light of one piece.
#[derive(Debug, Clone)]
pub enum PieceLight {
    /// Halo 3 and ODST: the probe of an instance or a sky.
    Halo3(ProbeLighting),
    Reach(ReachPieceLight),
    /// Halo 2 Anniversary too.
    Halo4(Halo4PieceLight),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachPieceLight {
    pub dual_vmf: [[f32; 4]; 4],
    /// Toward the analytical light.
    pub direction: [f32; 3],
    /// Before the rain of a view dims it ([`Wetness::dim_point_light`], Reach
    /// Sapien `0x140B7C990`).
    pub color: [f32; 3],
    /// False for a lamp near the piece.
    pub directional: bool,
    /// The sky whose clouds the light falls through; `None`: no clouds.
    pub gel_sky: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4PieceLight {
    pub bsp: BspIndex,
    /// A piece lit by one probe. `None`: by the lightmap, or not at all.
    pub probe: Option<(Halo4Vmf, Sh27)>,
    pub lamp: Option<Halo4AnalyticLight>,
    /// The sun is its analytic light (`SUN_ANALYTICAL_LIGHT`).
    pub floating_sun: bool,
}

/// What the pieces and objects of one Halo 4 BSP share.
#[derive(Debug, Clone, Default)]
pub struct Halo4BspLight {
    /// The way the sun's light falls, as the lightmap stores it and
    /// `floating_shadow.fxh` negates it, and its intensity by the lightmap's
    /// scale constant.
    pub sun: Option<([f32; 3], [f32; 3])>,
    pub sharpening: [f32; 4],
    pub info: Arc<Halo4LightingInfo>,
    /// The gobo picture by definition of `info`.
    pub gobos: Vec<Option<MaterialTexture>>,
}

impl PieceLights {
    /// `rows` by instance slot, in any order; a slot has one row.
    pub fn new(rows: Vec<(u32, PieceLight)>, mut bsps: Vec<(BspIndex, Halo4BspLight)>, skies: SkyFollow) -> Self {
        let slots = rows.iter().map(|(slot, _)| *slot as usize + 1).max().unwrap_or(0);
        let mut by_slot = vec![NO_LIGHT; slots];
        let mut lights = Vec::with_capacity(rows.len());
        for (slot, light) in rows {
            by_slot[slot as usize] = lights.len() as u32;
            lights.push(light);
        }
        bsps.sort_by_key(|(bsp, _)| *bsp);
        Self { by_slot, lights, bsps, skies }
    }

    fn of(&self, slot: u32) -> Option<&PieceLight> {
        // NO_LIGHT is past the end of any list.
        self.lights.get(*self.by_slot.get(slot as usize)? as usize)
    }

    fn bsp(&self, bsp: BspIndex) -> Option<&Halo4BspLight> {
        let at = self.bsps.binary_search_by_key(&bsp, |(known, _)| *known).ok()?;
        self.bsps.get(at).map(|(_, light)| light)
    }

    /// The way each BSP's sun falls.
    #[cfg(test)]
    pub(crate) fn sun_directions(&self) -> Vec<[f32; 3]> {
        self.bsps.iter().filter_map(|(_, light)| light.sun.map(|(direction, _)| direction)).collect()
    }
}

fn piece_lights(world: WorldRef<'_>) -> &PieceLights {
    &world.assets.piece_lights
}

// ---------------------------------------------------------------------------
// The rows

/// Key: (stage view, family, variant). `out` is
/// `ConstantTable::of(family).view_size` long.
pub fn write_view_row(family: ConstantFamily, variant: ViewVariant, view: &View, frame: &ViewFrame, out: &mut [u8]) {
    let values = view_values(family, variant, view, frame);
    let from = Sources { view: &values, object: &ObjectValues::NOTHING, tree_timer: tree_timer(family, frame.time) };
    plan_of(family).view.write(&from, out);
}

/// Key: (view, instance, mesh, family, rows), shared by every entry of the
/// mesh. `nodes`: `MeshDesc::nodes`, the pose's nodes in the mesh's order: a
/// mesh with one node gets one matrix.
///
/// It is a row for each view because the simple lights, the exposure in the
/// light rows and the light that follows the camera are the view's. Set
/// `reach_inline` for Reach's blended surface entry.
#[expect(clippy::too_many_arguments, reason = "the object row takes the pass, mesh, world and view inputs separately")]
pub fn write_object_row(
    family: ConstantFamily,
    rows: ObjectRows,
    slot: u32,
    nodes: &[u16],
    world: WorldRef<'_>,
    frame: &ViewFrame,
    reach_inline: bool,
    out: &mut [u8],
) {
    let plan = &plan_of(family).object;
    if rows == ObjectRows::None || plan.constants.is_empty() {
        out.fill(0);
        return;
    }
    let thing = Thing::at(slot, world);
    let values = object_values(family, &thing, frame, reach_inline);
    plan.write(&Sources { view: &ViewValues::NOTHING, object: &values, tree_timer: tree_timer(family, frame.time) }, out);

    let transform = thing.transform(frame);
    let pose = thing.object.and_then(|object| object.pose.as_deref()).unwrap_or_default();
    if let Some(places) = out.get_mut(plan.block.size as usize..) {
        write_nodes(rows, nodes, &transform, pose, places);
    }
}

/// The kept row is good while this number is the one it was written with. It
/// covers all that [`write_object_row`] reads beside its key: the instance's own
/// row, its object's revision, its simple lights, the exposure where the
/// family's light rows hold it, the studio's light, and the clock only for what
/// moves with it.
pub fn object_row_stamp(family: ConstantFamily, slot: u32, world: WorldRef<'_>, frame: &ViewFrame, reach_inline: bool) -> u64 {
    let plan = plan_of(family);
    let mut stamp = Stamp(0);
    if plan.object.constants.is_empty() {
        return stamp.0;
    }
    let thing = Thing::at(slot, world);
    stamp.number(frame.world.get());
    stamp.number(world.instances.row_revision(slot));
    if let Some(object) = thing.instance.object.filter(|_| thing.object.is_some()) {
        stamp.number(world.objects.revision(object));
    }
    if let Some(toward) = frame.studio_light {
        stamp.floats(&toward);
        // Halo 4's lobes turn toward the camera itself.
        stamp.floats(&frame.view.forward);
    }
    if piece_lights(world).skies.contains_key(&slot) {
        stamp.floats(&frame.view.position);
    }
    if plan.clocked {
        stamp.float(frame.time);
    }
    match &frame.game {
        GameView::Halo1(_) | GameView::Halo2(_) => {}
        GameView::Halo3(view) => {
            stamp.lights(simple_lights(slot, Some(&view.lights.inline), &view.lights.simple));
            halo3_stamp(&mut stamp, &thing, frame, view);
        }
        GameView::Reach(view) => {
            stamp.lights(simple_lights(slot, reach_inline.then_some(&*view.lights.inline), &view.lights.simple));
            reach_stamp(&mut stamp, &thing, frame, view);
        }
        GameView::Halo4(view) => {
            if frame.studio_light.is_none() {
                stamp.floats(&halo4_sun_extents(view));
            }
            if lamp_of(&thing).is_some_and(|(bsp, lamp)| lamp_moves(world, bsp, lamp)) {
                stamp.float(frame.time);
            }
        }
    }
    stamp.0
}

/// How many variants a frame's view values have, so that rows can be reserved
/// before drawing.
pub fn view_variants(family: ConstantFamily, frame: &ViewFrame) -> u16 {
    match family {
        ConstantFamily::Plain | ConstantFamily::Dx9 => 1,
        ConstantFamily::Halo3 => 2 + frame.game.halo3().map_or(0, |view| view.custom_fog.len() as u16),
        ConstantFamily::Reach | ConstantFamily::Halo4 => 2,
    }
}

/// Which members the rows of a family have.
struct FamilyPlan {
    view: RowPlan,
    /// Without the nodes, which follow it.
    object: RowPlan,
    /// A value of the object's row runs with the clock.
    clocked: bool,
}

struct RowPlan {
    block: UniformBlock,
    /// Of `block.members`, in their order.
    constants: Vec<EngineConstant>,
}

impl FamilyPlan {
    fn of(family: ConstantFamily) -> Self {
        let table = ConstantTable::of(family);
        let object = RowPlan::of(table, BlockLifetime::Object);
        let nothing = Sources { view: &ViewValues::NOTHING, object: &ObjectValues::NOTHING, tree_timer: [0.0; 4] };
        let clocked = object.constants.iter().any(|constant| matches!(given(*constant, &nothing), Given::Clock(_)));
        Self { view: RowPlan::of(table, BlockLifetime::View), object, clocked }
    }
}

impl RowPlan {
    fn of(table: &ConstantTable, lifetime: BlockLifetime) -> Self {
        let kept = || table.rows.iter().filter(move |row| row.lifetime == lifetime && row.constant != EngineConstant::Nodes);
        Self {
            block: UniformBlock { size: kept().map(ConstantRow::size).sum(), members: kept().map(ConstantRow::member).collect() },
            constants: kept().map(|row| row.constant).collect(),
        }
    }

    fn write(&self, from: &Sources<'_>, out: &mut [u8]) {
        let mut writer = UniformWriter::new(&self.block, out);
        for (member, constant) in self.block.members.iter().zip(&self.constants) {
            match given(*constant, from) {
                Given::View(value) | Given::Object(value) | Given::Clock(value) => writer.write(member, value),
                Given::Elsewhere => {}
            }
        }
    }
}

fn plan_of(family: ConstantFamily) -> &'static FamilyPlan {
    static PLAIN: LazyLock<FamilyPlan> = LazyLock::new(|| FamilyPlan::of(ConstantFamily::Plain));
    static HALO3: LazyLock<FamilyPlan> = LazyLock::new(|| FamilyPlan::of(ConstantFamily::Halo3));
    static REACH: LazyLock<FamilyPlan> = LazyLock::new(|| FamilyPlan::of(ConstantFamily::Reach));
    static HALO4: LazyLock<FamilyPlan> = LazyLock::new(|| FamilyPlan::of(ConstantFamily::Halo4));
    static DX9: LazyLock<FamilyPlan> = LazyLock::new(|| FamilyPlan::of(ConstantFamily::Dx9));
    match family {
        ConstantFamily::Plain => &PLAIN,
        ConstantFamily::Halo3 => &HALO3,
        ConstantFamily::Reach => &REACH,
        ConstantFamily::Halo4 => &HALO4,
        ConstantFamily::Dx9 => &DX9,
    }
}

/// The row that sways trees; the other families have none.
fn tree_timer(family: ConstantFamily, time: f32) -> [f32; 4] {
    match family {
        ConstantFamily::Halo3 => (Gen3Rules::HALO3.tree_timer)(time),
        ConstantFamily::Reach => (Gen3Rules::REACH.tree_timer)(time),
        ConstantFamily::Plain | ConstantFamily::Halo4 | ConstantFamily::Dx9 => [0.0; 4],
    }
}

// ---------------------------------------------------------------------------
// What each constant holds

/// What the constants are taken from.
struct Sources<'a> {
    view: &'a ViewValues,
    object: &'a ObjectValues,
    tree_timer: [f32; 4],
}

/// A constant's value, by whose it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Given<'a> {
    View(UniformValue<'a>),
    Object(UniformValue<'a>),
    /// The clock's alone, so either row can hold it.
    Clock(UniformValue<'a>),
    /// A material's or a draw's: no kept row has it.
    Elsewhere,
}

/// All that a View row is made from; a game leaves what it does not have.
struct ViewValues {
    clip: [f32; 16],
    previous_clip: [f32; 16],
    /// Rows: forward, left, up, the eye.
    axes: [f32; 16],
    /// Rows: right, up, back, the eye.
    camera_to_world: [f32; 16],
    /// w: the frame's exposure.
    eye: [f32; 4],
    params: [f32; 4],
    forward: [f32; 4],
    left: [f32; 4],
    up: [f32; 4],
    /// Soft surfaces and holograms: from depth to distance, and the axis it is
    /// measured along.
    depth: [f32; 4],
    depth_forward: [f32; 4],
    /// Halo 4's form of the same.
    fade_depth: [f32; 4],
    exposure: [f32; 4],
    alt_exposure: [f32; 4],
    /// Width, height and their inverses.
    size: [f32; 4],
    time: [f32; 4],
    atmosphere: [[f32; 4]; 10],
    atmosphere_extra: [f32; 4],
    fog_on: bool,
    fog_light_on: bool,
    /// Reach: four rows that place a point in the fog table, three of the fog
    /// light.
    fog_table: [[f32; 4]; 4],
    fog_light: [[f32; 4]; 3],
    wet: bool,
    cloud_motion: [f32; 4],
    shadow_mask: bool,
    /// Halo 4/H2A: world-to-frustum rows of the floating sun's outer cascade.
    sun_frustum: [[f32; 4]; 3],
}

impl ViewValues {
    const NOTHING: Self = Self {
        clip: [0.0; 16],
        previous_clip: [0.0; 16],
        axes: [0.0; 16],
        camera_to_world: [0.0; 16],
        eye: [0.0; 4],
        params: [0.0; 4],
        forward: [0.0; 4],
        left: [0.0; 4],
        up: [0.0; 4],
        depth: [0.0; 4],
        depth_forward: [0.0; 4],
        fade_depth: [0.0; 4],
        exposure: [0.0; 4],
        alt_exposure: [0.0; 4],
        size: [0.0; 4],
        time: [0.0; 4],
        atmosphere: [[0.0; 4]; 10],
        atmosphere_extra: [0.0; 4],
        fog_on: false,
        fog_light_on: false,
        fog_table: [[0.0; 4]; 4],
        fog_light: [[0.0; 4]; 3],
        wet: false,
        cloud_motion: [0.0; 4],
        shadow_mask: false,
        sun_frustum: [[0.0; 4]; 3],
    };
}

/// All that an Object row is made from but the nodes.
struct ObjectValues {
    wetness: [[f32; 4]; 3],
    /// Of positions, their offset, and of texture coordinates: our vertices are
    /// whole already.
    compression: [[f32; 4]; 3],
    /// Halo 3: the ten rows of a probe. Reach and Halo 4: two lobes in the first
    /// four.
    lighting: [[f32; 4]; 10],
    /// Halo 4: the probe's harmonics.
    harmonics: [[f32; 4]; 8],
    dominant: [[f32; 4]; 2],
    /// Reach: direction, intensity.
    analytic: [[f32; 4]; 2],
    bounce: [[f32; 4]; 2],
    directional: bool,
    /// Where a mesh finds its baked light by vertex.
    first_vertex: [f32; 4],
    /// [`analytic_light_rows`].
    lamp: [[f32; 4]; 8],
    floating_sun: bool,
    sun: [[f32; 4]; 2],
    sharpening: [f32; 4],
    gel: [[f32; 4]; 3],
    light_count: f32,
    lights: [[f32; 4]; LIGHT_ROWS],
    change_colors: [[f32; 3]; 4],
    parameters: [[f32; 4]; 4],
    sphere: [f32; 4],
    shield: [f32; 4],
    camouflage: [f32; 4],
    /// Halo 3's row of [`Gen3Rules::environment_blend`].
    environment_blend: [f32; 4],
}

const LIGHT_ROWS: usize = SIMPLE_LIGHT_SLOTS * 5;

impl ObjectValues {
    const NOTHING: Self = Self {
        wetness: [Wetness::NO_VERTEX_TEXTURE, [0.0; 4], [0.0; 4]],
        compression: [[1.0; 4], [0.0; 4], [1.0, 1.0, 0.0, 0.0]],
        lighting: [[0.0; 4]; 10],
        harmonics: [[0.0; 4]; 8],
        dominant: [[0.0; 4]; 2],
        analytic: [[0.0; 4]; 2],
        bounce: [[0.0; 4]; 2],
        directional: false,
        first_vertex: [0.0; 4],
        lamp: [[0.0; 4]; 8],
        floating_sun: false,
        sun: [[0.0; 4]; 2],
        sharpening: [0.0; 4],
        gel: [[0.0; 4]; 3],
        light_count: 0.0,
        lights: [[0.0; 4]; LIGHT_ROWS],
        change_colors: [[1.0; 3]; 4],
        parameters: [[0.0; 4]; 4],
        sphere: [0.0, 0.0, 0.0, 1.0],
        shield: [0.0; 4],
        camouflage: [0.0; 4],
        environment_blend: [1.0; 4],
    };
}

/// What `constant` holds, in every family that has it.
fn given<'a>(constant: EngineConstant, from: &Sources<'a>) -> Given<'a> {
    use EngineConstant as C;
    use Given::{Clock, Elsewhere, Object, View};
    use UniformValue::{Bool, Float, Matrix, Rows, Vec4};

    let (view, object) = (from.view, from.object);
    let color = |[red, green, blue]: [f32; 3]| Object(Vec4([red, green, blue, 1.0]));
    match constant {
        // The camera. A `float3` takes the first three lanes.
        C::DrawViewProjection | C::ViewProjection => View(Matrix(&view.clip)),
        C::DrawEye | C::CameraPosition => View(Vec4(view.eye)),
        C::DrawParams => View(Vec4(view.params)),
        C::PreviousViewProjection => View(Matrix(&view.previous_clip)),
        C::View => View(Matrix(&view.axes)),
        C::CameraToWorld | C::WorldspaceNormalAxis => View(Matrix(&view.camera_to_world)),
        C::CameraForward => View(Vec4(view.forward)),
        C::CameraLeft => View(Vec4(view.left)),
        C::CameraUp => View(Vec4(view.up)),
        C::GlobalDepthConstants => View(Vec4(view.depth)),
        C::GlobalCameraForward => View(Vec4(view.depth_forward)),
        C::DepthConstants => View(Vec4(view.fade_depth)),
        C::FloatingShadowInverseFrustumTransform => View(Rows(&view.sun_frustum)),

        // The view.
        C::Exposure => View(Vec4(view.exposure)),
        C::AltExposure => View(Vec4(view.alt_exposure)),
        C::Time => View(Vec4(view.time)),
        C::TextureSize | C::GlobalViewportRes | C::GlobalRenderResolution => View(Vec4(view.size)),
        C::GlobalRenderPixelSize => {
            let [_, _, across, down] = view.size;
            View(Vec4([across, down, 0.0, 0.0]))
        }
        C::ScreenspaceXform | C::GlobalViewportResMultipliers => View(Vec4([1.0, 1.0, 0.0, 0.0])),
        C::GlobalViewportBoundsUv => View(Vec4([0.0, 0.0, 1.0, 1.0])),
        // No clip plane, no bias, the whole view as one tile, and no picture
        // that this one is blended with.
        C::ClipPlane
        | C::GlobalMipBias
        | C::GlobalViewportTopLeftPixel
        | C::GlobalIsTextureInViewportFlags
        | C::TilingVposOffset
        | C::AntialiasScalars
        | C::CameraVelocity => View(Vec4([0.0; 4])),

        // Switches the engine sets once.
        C::AlwaysTrue | C::ActuallyCalcAlbedo | C::PixelKillEnabled => View(Bool(true)),
        C::ShaderPcSpecularEnabled => View(Float(1.0)),
        C::LdrGamma2 | C::HdrGamma2 | C::EnableImposterCapture => View(Bool(false)),
        C::ShaderPcAlbedoLighting | C::RenderDebugMode | C::HiddenFromCompiler | C::TessellationParameter => View(Vec4([0.0; 4])),

        // Fog and weather.
        C::AtmosphereConstant0 => View(Vec4(view.atmosphere[0])),
        C::AtmosphereConstant1 => View(Vec4(view.atmosphere[1])),
        C::AtmosphereConstant2 => View(Vec4(view.atmosphere[2])),
        C::AtmosphereConstant3 => View(Vec4(view.atmosphere[3])),
        C::AtmosphereConstant4 => View(Vec4(view.atmosphere[4])),
        C::AtmosphereConstant5 => View(Vec4(view.atmosphere[5])),
        C::AtmosphereConstant6 => View(Vec4(view.atmosphere[6])),
        C::AtmosphereConstant7 => View(Vec4(view.atmosphere[7])),
        C::AtmosphereConstant8 => View(Vec4(view.atmosphere[8])),
        C::AtmosphereConstant9 => View(Vec4(view.atmosphere[9])),
        C::AtmosphereConstantExtra => View(Vec4(view.atmosphere_extra)),
        C::AtmosphereFogEnable | C::EnableAtmFog => View(Bool(view.fog_on)),
        C::AtmosphereFogLightEnable => View(Bool(view.fog_light_on)),
        C::LutConstants => View(Rows(&view.fog_table)),
        C::FogConstants => View(Rows(&view.fog_light)),
        // Planar fog is a pass of its own.
        C::PlanarFogConstant0 | C::PlanarFogConstant1 => View(Vec4([0.0; 4])),
        C::EnableWetEffect => View(Bool(view.wet)),
        C::WetnessConstants => Object(Vec4(object.wetness[0])),
        C::WetnessCoefficients => Object(Vec4(object.wetness[1])),
        C::RainRippleCoefficients => Object(Vec4(object.wetness[2])),
        C::CloudMotion => View(Vec4(view.cloud_motion)),
        C::ShadowMaskEnabled => View(Bool(view.shadow_mask)),
        // A flat picture reflects by the world's own axes, up and north
        // exchanged (Reach Sapien `0x140B593D0`, cases 21 to 23).
        C::FlatEnvmapMatrixX => View(Vec4([1.0, 0.0, 0.0, 0.0])),
        C::FlatEnvmapMatrixY => View(Vec4([0.0, 0.0, 1.0, 0.0])),
        C::FlatEnvmapMatrixZ => View(Vec4([0.0, 1.0, 0.0, 0.0])),

        // The object and its place.
        C::PositionCompressionScale => Object(Vec4(object.compression[0])),
        C::PositionCompressionOffset => Object(Vec4(object.compression[1])),
        C::UvCompressionScaleOffset => Object(Vec4(object.compression[2])),
        C::MeshLightmapCompressConstant | C::PerVertexLightingOffset => Object(Vec4(object.first_vertex)),
        // For a blend with the last picture, which we do not make.
        C::ObjectVelocity => Object(Vec4([0.0; 4])),
        C::PrimaryChangeColor => color(object.change_colors[0]),
        C::SecondaryChangeColor => color(object.change_colors[1]),
        C::TertiaryChangeColor => color(object.change_colors[2]),
        C::QuaternaryChangeColor => color(object.change_colors[3]),
        C::TreeAnimationCoeff => Clock(Vec4(from.tree_timer)),
        C::BoundSphere => Object(Vec4(object.sphere)),
        C::ShieldDynamicQuantities => Object(Vec4(object.shield)),
        C::ActiveCamoFactor => Object(Vec4(object.camouflage)),
        C::MaterialObjectParameters => Object(Rows(&object.parameters)),

        // Its light.
        C::LightingConstant0 => Object(Vec4(object.lighting[0])),
        C::LightingConstant1 => Object(Vec4(object.lighting[1])),
        C::LightingConstant2 => Object(Vec4(object.lighting[2])),
        C::LightingConstant3 => Object(Vec4(object.lighting[3])),
        C::LightingConstant4 => Object(Vec4(object.lighting[4])),
        C::LightingConstant5 => Object(Vec4(object.lighting[5])),
        C::LightingConstant6 => Object(Vec4(object.lighting[6])),
        C::LightingConstant7 => Object(Vec4(object.lighting[7])),
        C::LightingConstant8 => Object(Vec4(object.lighting[8])),
        C::LightingConstant9 => Object(Vec4(object.lighting[9])),
        C::LightingConstants => Object(Rows(&object.lighting[..4])),
        C::ModelShLighting => Object(Rows(&object.harmonics)),
        C::DominantLightDirection => Object(Vec4(object.dominant[0])),
        C::DominantLightIntensity => Object(Vec4(object.dominant[1])),
        C::AnalyticalLightDirection => Object(Vec4(object.analytic[0])),
        C::AnalyticalLightIntensity => Object(Vec4(object.analytic[1])),
        C::AnalyticalGelXform => Object(Rows(&object.gel)),
        C::BounceLightDirection => Object(Vec4(object.bounce[0])),
        C::BounceLightIntensity => Object(Vec4(object.bounce[1])),
        C::IsUberLightDirectional => Object(Bool(object.directional)),
        C::AnalyticLightPosition => Object(Vec4(object.lamp[0])),
        C::AnalyticLightIntensity => Object(Vec4(object.lamp[1])),
        C::AnalyticLightGoboRotationMatrix0 => Object(Vec4(object.lamp[2])),
        C::AnalyticLightGoboRotationMatrix1 => Object(Vec4(object.lamp[3])),
        C::AnalyticLightGoboRotationMatrix2 => Object(Vec4(object.lamp[4])),
        C::UsingAnalyticLight => Object(Bool(object.lamp[5][0] != 0.0)),
        C::UsingAnalyticLightGobo => Object(Bool(object.lamp[5][1] != 0.0)),
        C::UsingFloatingSun => Object(Bool(object.floating_sun)),
        C::UsingStaticLightmapOnly => Object(Bool(false)),
        C::FloatingShadowLightDirection => Object(Vec4(object.sun[0])),
        C::FloatingShadowLightIntensity => Object(Vec4(object.sun[1])),
        C::StaticFloatingShadowSharpening => Object(Vec4(object.sharpening)),
        // Reach and Halo 4 read the count as a whole number; Halo 3 has a row,
        // z the rows a light takes.
        C::SimpleLightCount => Object(Vec4([object.light_count, 0.0, 5.0, 0.0])),
        C::SimpleLights => Object(Rows(&object.lights)),
        // Halo 3's alone: Reach's is the material's, by the cubemaps.
        C::DynamicEnvironmentBlend => Object(Vec4(object.environment_blend)),

        // Written after the row ([`write_nodes`]).
        C::Nodes
        // The material's.
        | C::LightmapCompressConstant0
        | C::LightmapCompressConstant1
        | C::LightmapCompressConstant2
        | C::LightmapCompressConstantUsingDxt
        | C::VertexLightmapCompressConstant
        | C::LightmapScaleConstants
        | C::EnableSharpenedFalloff
        | C::DebugAmbientIntensity
        | C::ForgeLightmapPackingConstant
        | C::ForgeLightmapCompressConstant
        | C::VertexForgeLightmapPackingConstant
        | C::MaterialBlendConstant
        | C::MaterialShaderTransforms
        // One draw's.
        | C::Fade
        | C::Sprite
        | C::StippleThreshold
        | C::DecoratorSunDirection
        | C::DecoratorSunColor
        | C::DistortBounds
        | C::ConstantShadowAlpha
        | C::ShadowProjection
        | C::ShadowDirection
        | C::ShadowPixelSize
        | C::DynamicLightShadowing
        | C::DynamicLightClipPlane
        | C::DynamicLights
        | C::DynamicLightGobo
        | C::DynamicLightGoboRotation
        | C::DynamicLightPhysicallyCorrect
        | C::LightRotation
        | C::CloudConstant
        | C::MaterialGenericParameters
        | C::VertexMaterialGenericParameters
        | C::RenderRigidImposter
        | C::ImposterChangingColor0
        | C::ImposterChangingColor1
        | C::ImposterChangingColor2
        | C::ImposterChangingColor3 => Elsewhere,
    }
}

/// [`given`] without values: whose a constant is.
#[cfg(test)]
pub(super) fn whose(constant: EngineConstant) -> Given<'static> {
    given(constant, &Sources { view: &ViewValues::NOTHING, object: &ObjectValues::NOTHING, tree_timer: [0.0; 4] })
}

// ---------------------------------------------------------------------------
// The view

fn view_values(family: ConstantFamily, variant: ViewVariant, view: &View, frame: &ViewFrame) -> ViewValues {
    let camera = camera_values(view, frame);
    match family {
        ConstantFamily::Plain => camera,
        ConstantFamily::Dx9 => {
            // Halo 2's `zwriteout.z` (tag_test `0x69EF35`).
            let [near, far] = view_planes(view);
            let [_, width, height, time] = camera.params;
            ViewValues { params: [far - near, width, height, time], ..camera }
        }
        ConstantFamily::Halo3 => {
            let fog = halo3_fog(variant, frame.game.halo3());
            let mut atmosphere = [[0.0; 4]; 10];
            atmosphere[..6].copy_from_slice(&fog[..6]);
            ViewValues { atmosphere, atmosphere_extra: fog[6], ..camera }
        }
        ConstantFamily::Reach => reach_view(variant, frame, camera),
        ConstantFamily::Halo4 => halo4_view(variant, frame, camera),
    }
}

/// What every family takes from the camera, the clock and the exposure.
fn camera_values(view: &View, frame: &ViewFrame) -> ViewValues {
    let clip = view.view_projection();
    // The picture before is the frame's own camera's; a light's view has none.
    let of_the_frame = view.view == frame.view.view && view.projection == frame.view.projection;
    let previous = frame.previous.filter(|_| of_the_frame).map_or(clip, |previous| previous.view_projection);
    let axes = view_frame_of(view);
    let ([fx, fy, fz], [rx, ry, rz], [ux, uy, uz], [x, y, z]) = (axes.forward, axes.right, axes.up, view.position);
    let [width, height] = view.size.map(|pixels| pixels.max(1) as f32);
    let exposures = view_exposures(frame);
    let depth = depth_constants(view);
    ViewValues {
        clip: flat(&clip),
        previous_clip: flat(&previous),
        axes: [fx, -rx, ux, x, fy, -ry, uy, y, fz, -rz, uz, z, 0.0, 0.0, 0.0, 1.0],
        camera_to_world: [rx, ux, -fx, x, ry, uy, -fy, y, rz, uz, -fz, z, 0.0, 0.0, 0.0, 1.0],
        eye: [x, y, z, frame.exposure.value],
        params: [0.0, width, height, frame.time],
        forward: [fx, fy, fz, 0.0],
        left: [-rx, -ry, -rz, 0.0],
        up: [ux, uy, uz, 0.0],
        depth: depth.unwrap_or_default(),
        depth_forward: if depth.is_some() { [fx, fy, fz, 0.0] } else { [0.0; 4] },
        fade_depth: fade_depth_constants(view),
        exposure: exposures.exposure,
        alt_exposure: exposures.alt_exposure,
        size: [width, height, width.recip(), height.recip()],
        time: [frame.time, 0.0, 0.0, 0.0],
        ..ViewValues::NOTHING
    }
}

fn flat(matrix: &Mat4) -> [f32; 16] {
    std::array::from_fn(|at| matrix[at / 4][at % 4])
}

/// `global_depth_constants`: `compute_depth_fade` takes `1 / (z - y x depth)` as
/// the distance along the view and reads neither x nor w. `None` for a view
/// without an eye, where depth is no such distance.
fn depth_constants(view: &View) -> Option<[f32; 4]> {
    view.inverse_distance().map(|[constant, slope]| [0.0, -slope, constant, 0.0])
}

/// `psDepthConstants`: `ComputeDepthFade` takes `1 / (x + y x (1 - depth))` as
/// the distance; z scales the pixel's place to the depth picture's. The view's
/// real planes, the finite far one too (Sapien `0x140BE8F40`).
pub(crate) fn fade_depth_constants(view: &View) -> [f32; 4] {
    let [constant, slope] = view.inverse_distance().unwrap_or_default();
    [constant + slope, -slope, 1.0, 0.0]
}

/// The atmosphere of a view of Halo 3 or ODST by [`ViewVariant`].
fn halo3_fog(variant: ViewVariant, view: Option<&Halo3View>) -> AtmosphereConstants {
    let Some(view) = view.filter(|_| variant.0 != 1) else { return DISABLED };
    let custom = usize::from(variant.0).checked_sub(2).and_then(|setting| view.custom_fog.get(setting));
    let fog = custom.unwrap_or(&view.fog);
    // An object alone has no atmosphere at all.
    if *fog == AtmosphereConstants::default() { DISABLED } else { *fog }
}

fn reach_view(variant: ViewVariant, frame: &ViewFrame, camera: ViewValues) -> ViewValues {
    let Some(view) = frame.game.reach() else { return camera };
    let fog = &view.fog.fog;
    let fog_on = variant.0 == 0 && fog.enabled;
    let [table @ .., direction, color, falloff] = if fog_on { fog.constants } else { AtmosphereConstants::default() };
    ViewValues {
        fog_on,
        fog_table: table,
        fog_light: [direction, color, falloff],
        wet: view.wetness.amount > 0.0,
        // `0x140B1D450`: the first sky's clouds, for the grass.
        cloud_motion: view.gel.as_ref().map_or([0.0; 4], |gel| gel.motion),
        shadow_mask: has_target(frame, TargetId::ShadowMask),
        ..camera
    }
}

/// Halo 4 and Halo 2 Anniversary.
fn halo4_view(variant: ViewVariant, frame: &ViewFrame, camera: ViewValues) -> ViewValues {
    let Some(view) = frame.game.halo4() else { return camera };
    let sun_frustum = view.shadows.sun.as_ref().and_then(|sun| sun.receiver_frustum()).map_or([[0.0; 4]; 3], |(rows, _)| rows);
    let camera = ViewValues { sun_frustum, ..camera };
    let fog = &view.fog.fog;
    if variant.0 != 0 || !fog.enabled {
        return camera;
    }
    let mut atmosphere = [[0.0; 4]; 10];
    atmosphere[..7].copy_from_slice(&fog.constants);
    let fog_light_on = fog.halo4.as_ref().is_some_and(|screen| screen.fog_type & 4 != 0);
    ViewValues { atmosphere, fog_on: true, fog_light_on, ..camera }
}

fn halo4_sun_extents(view: &Halo4View) -> [f32; 2] {
    view.shadows.sun.as_ref().and_then(|sun| sun.receiver_extents()).unwrap_or_default()
}

fn has_target(frame: &ViewFrame, id: TargetId) -> bool {
    frame.stages.targets.iter().any(|target| target.id == id)
}

// ---------------------------------------------------------------------------
// The object

/// An instance with what its row is made from.
struct Thing<'a> {
    slot: u32,
    world: WorldRef<'a>,
    instance: &'a Instance,
    object: Option<&'a ObjectState>,
    piece: Option<&'a PieceLight>,
}

impl<'a> Thing<'a> {
    fn at(slot: u32, world: WorldRef<'a>) -> Self {
        Self { slot, world, instance: world.instance(slot), object: world.object_of(slot), piece: piece_lights(world).of(slot) }
    }

    fn transform(&self, frame: &ViewFrame) -> [f32; 12] {
        let placed = self.object.map_or(self.instance.transform, |object| object.transform);
        match piece_lights(self.world).skies.get(&self.slot) {
            Some(&(root, parallax)) => sky_follow_transform(placed, root, parallax, frame.view.position),
            None => placed,
        }
    }

    /// The light of the object it belongs to; `None` for a piece of the level
    /// and for what is not lit.
    fn object_light(&self) -> Option<&'a ObjectLight> {
        self.object.map(|object| &object.light)
    }

    fn lit_by(&self, game: GameId, heading: f32, toward: Option<[f32; 3]>) -> LitBy {
        lit_by(game, heading, toward, self.object_light(), self.world.assets.kind)
    }
}

/// The light a thing whose object has `own` is drawn by: the studio's turned
/// toward `toward` (zero: the studio's light is off), else its own, else on an
/// object page the studio's default. The self shadows of a page take the same.
pub(crate) fn lit_by(game: GameId, heading: f32, toward: Option<[f32; 3]>, own: Option<&ObjectLight>, kind: WorldKind) -> LitBy {
    if let Some([x, y, z]) = toward {
        return if [x, y, z] == [0.0; 3] { LitBy::Nothing } else { LitBy::Object(studio_light(game, y.atan2(x) - heading)) };
    }
    match own {
        None | Some(ObjectLight::None) if kind == WorldKind::Object => LitBy::Object(studio_light(game, 0.0)),
        None | Some(ObjectLight::None) => LitBy::Place,
        Some(light) => LitBy::Object(light.clone()),
    }
}

/// Where the light of a thing comes from.
pub(crate) enum LitBy {
    /// The studio's light is off.
    Nothing,
    Object(ObjectLight),
    /// Its piece of the level.
    Place,
}

fn object_values(family: ConstantFamily, thing: &Thing<'_>, frame: &ViewFrame, reach_inline: bool) -> ObjectValues {
    match family {
        ConstantFamily::Plain | ConstantFamily::Dx9 => ObjectValues::NOTHING,
        ConstantFamily::Halo3 => frame.game.halo3().map_or(ObjectValues::NOTHING, |view| halo3_object(thing, frame, view)),
        ConstantFamily::Reach => frame.game.reach().map_or(ObjectValues::NOTHING, |view| reach_object(thing, frame, view, reach_inline)),
        ConstantFamily::Halo4 => halo4_object(thing, frame),
    }
}

/// `value` as the engine packs it: one byte, cut.
fn byte(value: f32) -> f32 {
    f32::from((value.clamp(0.0, 1.0) * 255.0) as u8) / 255.0
}

/// The lights an instance takes inline: its own, else the view's.
fn simple_lights<'a>(slot: u32, inline: Option<&'a InlineLights>, of_the_view: &'a SimpleLightRows) -> &'a [[f32; 4]] {
    let own = inline.and_then(|inline| {
        let at = inline.by_slot.binary_search_by_key(&slot, |(known, _, _)| *known).ok()?;
        let (_, first, count) = *inline.by_slot.get(at)?;
        let first = first as usize;
        inline.rows.get(first..first + usize::from(count).min(SIMPLE_LIGHT_SLOTS))
    });
    match own {
        Some(rows) => rows.as_flattened(),
        None => &of_the_view.rows[..(of_the_view.count as usize).min(SIMPLE_LIGHT_SLOTS) * 5],
    }
}

/// [`ObjectValues::light_count`] and [`ObjectValues::lights`].
fn light_rows(lights: &[[f32; 4]]) -> (f32, [[f32; 4]; LIGHT_ROWS]) {
    let mut rows = [[0.0; 4]; LIGHT_ROWS];
    for (row, light) in rows.iter_mut().zip(lights) {
        *row = *light;
    }
    ((lights.len() / 5) as f32, rows)
}

fn change_colors(thing: &Thing<'_>) -> [[f32; 3]; 4] {
    // White where no object is behind the draw.
    thing.object.map_or([[1.0; 3]; 4], |object| object.change_colors)
}

/// `none` in the place of no camouflage, else how much of it there is.
///
/// The amount is the one that made the object an element of camouflage: its
/// own, else that of what it hangs on, as the frame takes it. The game sets the
/// factor once for all parts of the element from that element's amount (Halo 3
/// Sapien: the amount at 0x14086028D, the factor 0x14085D6ED to 0x14085D736;
/// ODST 0x1408D23B0; Reach 0x140BDF2FC), so the frame and the material never
/// differ.
fn camouflage(thing: &Thing<'_>, frame: &ViewFrame, none: [f32; 4]) -> [f32; 4] {
    let [_, across, down, last] = none;
    match thing.object.map(|object| byte(held_camouflage(thing, frame, object))) {
        Some(factor) if factor > 0.0 => [factor, across, down, last],
        Some(_) | None => none,
    }
}

/// How camouflaged the thing's object is: its own amount, else that of the
/// nearest object it hangs on that has one.
fn held_camouflage(thing: &Thing<'_>, frame: &ViewFrame, own: &ObjectState) -> f32 {
    let states = thing.world.objects;
    let parent = |object: ObjectIndex| states.objects().get(object).and_then(|row| row.parent);
    let holder = thing.instance.object.and_then(parent);
    let amount = |object: ObjectIndex| (object.at() < states.len()).then(|| frame.camouflage(states.row(object)));
    worn_camouflage(frame.camouflage(own), holder, amount, parent, states.len())
}

/// `own` where there is some, else the amount of the nearest of `holder` and
/// those it hangs on (`parent`) that has some, at most `limit` of them. 0 where
/// none has any. `amount`: `None` for an object that is not there, which ends
/// the walk.
pub(super) fn worn_camouflage(
    own: f32, mut holder: Option<ObjectIndex>, amount: impl Fn(ObjectIndex) -> Option<f32>,
    parent: impl Fn(ObjectIndex) -> Option<ObjectIndex>, limit: usize,
) -> f32 {
    if own > 0.0 {
        return own;
    }
    for _ in 0..limit {
        let Some((object, worn)) = holder.and_then(|object| Some((object, amount(object)?))) else { break };
        if worn > 0.0 {
            return worn;
        }
        holder = parent(object);
    }
    0.0
}

// Halo 3 and ODST.

fn halo3_object(thing: &Thing<'_>, frame: &ViewFrame, view: &Halo3View) -> ObjectValues {
    let light = halo3_light(thing, frame, view);
    let (light_count, lights) = light_rows(simple_lights(thing.slot, Some(&view.lights.inline), &view.lights.simple));
    let sphere = thing.object.map_or(ObjectValues::NOTHING.sphere, |object| {
        let ([x, y, z], radius) = (object.sphere.center, object.sphere.radius);
        [x, y, z, radius]
    });
    ObjectValues {
        lighting: light.constants,
        dominant: [light.dominant_direction, light.dominant_intensity],
        light_count,
        lights,
        change_colors: change_colors(thing),
        sphere,
        shield: shield_quantities(thing, frame.time),
        camouflage: camouflage(thing, frame, Gen3Rules::HALO3.camo_factor),
        environment_blend: (Gen3Rules::HALO3.environment_blend)([None; 2], thing.object.map_or(1.0, |object| object.cubemaps.blend)),
        ..ObjectValues::NOTHING
    }
}

fn halo3_light(thing: &Thing<'_>, frame: &ViewFrame, view: &Halo3View) -> ProbeLighting {
    const DARK: ProbeLighting =
        ProbeLighting { constants: [[0.0; 4]; 10], dominant_direction: [0.0, 0.0, 1.0, 1.0], dominant_intensity: [0.0, 0.0, 0.0, 1.0] };

    let game = thing.world.assets.game.unwrap_or(GameId::Halo3);
    match thing.lit_by(game, probe_heading(), frame.studio_light) {
        LitBy::Nothing => DARK,
        LitBy::Object(light) => {
            let ObjectLight::Halo3(light) = light else { return view.default_light.0 };
            let [render_exposure, ..] = view_exposures(frame).exposure;
            let ([x, y, z], [r, g, b]) = (light.sample.dominant_direction, light.sample.dominant_intensity);
            ProbeLighting {
                constants: light.constants_at(render_exposure),
                dominant_direction: [x, y, z, 1.0],
                dominant_intensity: [r, g, b, 1.0],
            }
        }
        LitBy::Place => halo3_piece(thing).copied().unwrap_or(view.default_light.0),
    }
}

fn halo3_piece<'a>(thing: &Thing<'a>) -> Option<&'a ProbeLighting> {
    match thing.piece {
        Some(PieceLight::Halo3(probe)) => Some(probe),
        Some(PieceLight::Reach(_) | PieceLight::Halo4(_)) | None => None,
    }
}

/// `shield_dynamic_quantities` (halo3.dll `0x1806E43C0`, `0x1805757F0`): the
/// clock, the damage just taken, and the overshield, each packed to a byte. Only
/// bipeds, vehicles and giants have a shield that shows; at rest nothing reads
/// the clock.
fn shield_quantities(thing: &Thing<'_>, time: f32) -> [f32; 4] {
    static DAMAGE: LazyLock<FunctionName> = LazyLock::new(|| FunctionName::of("current_shield_damage"));
    static OVERSHIELD: LazyLock<FunctionName> = LazyLock::new(|| FunctionName::of("object_overshield_amount"));

    let Some(index) = thing.instance.object.filter(|_| thing.object.is_some()) else { return [0.0; 4] };
    let states = thing.world.objects;
    let shows = states.objects().get(index).is_some_and(|object| matches!(object.kind, ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant));
    if !shows {
        return [0.0; 4];
    }
    let damage = byte(states.function(index, *DAMAGE).or_zero());
    let overshield = byte(states.function(index, *OVERSHIELD).or_zero() / 5.0) * 5.0;
    if damage == 0.0 && overshield == 0.0 { [0.0; 4] } else { [time, damage, overshield, 0.0] }
}

fn halo3_stamp(stamp: &mut Stamp, thing: &Thing<'_>, frame: &ViewFrame, view: &Halo3View) {
    if let Some(ObjectLight::Halo3(light)) = thing.object_light() {
        if light.mountain_min_luminance > 0.0 {
            let [render_exposure, ..] = view_exposures(frame).exposure;
            stamp.float(render_exposure);
        }
    } else if halo3_piece(thing).is_none() {
        let ProbeLighting { constants, dominant_direction, dominant_intensity } = &view.default_light.0;
        stamp.rows(constants);
        stamp.rows(&[*dominant_direction, *dominant_intensity]);
    }
    stamp.floats(&shield_quantities(thing, frame.time));
}

// Reach.

/// A Reach light as a draw sets it.
struct ReachLit {
    dual_vmf: [[f32; 4]; 4],
    direction: [f32; 3],
    intensity: [f32; 3],
    directional: bool,
    bounce: [[f32; 4]; 2],
    gel_sky: Option<u8>,
}

impl ReachLit {
    const DARK: Self = Self {
        dual_vmf: [[0.0, 0.0, 1.0, 0.0], [0.0; 4], [0.0, 0.0, 1.0, 0.0], [0.0; 4]],
        direction: [0.0, 0.0, 1.0],
        intensity: [0.0; 3],
        directional: true,
        bounce: [[0.0; 4]; 2],
        gel_sky: None,
    };

    fn of_piece(piece: &ReachPieceLight, view: &ReachView) -> Self {
        let ReachPieceLight { dual_vmf, direction, color, directional, gel_sky } = *piece;
        let intensity = color.map(|channel| channel * view.wetness.dim_point_light);
        Self { dual_vmf, direction, intensity, directional, bounce: [[0.0; 4]; 2], gel_sky }
    }

    /// An object's light as this view sees it: the chocolate mountain goes by
    /// the view's exposure and how far the object is (haloreach.dll
    /// `0x180291FF8`).
    fn of_object(light: &ReachObjectLight, thing: &Thing<'_>, frame: &ViewFrame, view: &ReachView) -> Self {
        let (distance, render_exposure) = reach_view_of(thing, frame);
        let drawn = light.for_view(distance, view.wetness.dim_point_light, render_exposure);
        Self {
            dual_vmf: drawn.dual_vmf,
            direction: drawn.direction,
            intensity: drawn.intensity,
            directional: true,
            bounce: drawn.bounce.map_or([[0.0; 4]; 2], |(direction, [r, g, b])| [direction, [r, g, b, 0.0]]),
            gel_sky: drawn.gel_sky,
        }
    }
}

fn reach_wetness(wetness: &Wetness, thing: &Thing<'_>, frame: &ViewFrame) -> [[f32; 4]; 3] {
    if wetness.amount <= 0.0 {
        // Imposters and decorators use the dry exposure without a wet switch
        // (MCC 0x140B69A20).
        let [exposure, ..] = view_exposures(frame).exposure;
        return [Wetness::NO_VERTEX_TEXTURE, [1.0, 1.3 * exposure, 1.0, 1.0], [0.0; 4]];
    }
    let [no_texture, mut coefficients, mut ripples] = wetness.rows;
    let vertex = match wetness.piece(thing.slot, thing.world) {
        Some((PieceWetness::Vertices(offset), atlas)) => atlas.and_then(|atlas| atlas.row(offset)).unwrap_or(no_texture),
        Some((PieceWetness::Probe(probe), _)) => {
            // MCC 0x140B67A70 passes the probe as both multipliers to
            // 0x140B69AF0, before the ripple strength is clamped.
            let strength = coefficients[3];
            coefficients[0] *= probe;
            coefficients[3] *= probe;
            let base = (5.0 * strength).clamp(0.0, 1.0);
            let local = (5.0 * coefficients[3]).clamp(0.0, 1.0);
            if base > 0.0 {
                for lane in &mut ripples[..3] {
                    *lane *= local / base;
                }
            }
            no_texture
        }
        None => no_texture,
    };
    [vertex, coefficients, ripples]
}

fn reach_object(thing: &Thing<'_>, frame: &ViewFrame, view: &ReachView, reach_inline: bool) -> ObjectValues {
    let light = reach_light(thing, frame, view);
    let mut lighting = [[0.0; 4]; 10];
    lighting[..4].copy_from_slice(&light.dual_vmf);
    // Without a cloud picture the shader multiplies by white, wherever it reads.
    let clouds = view.gel.as_deref().filter(|gel| light.gel_sky.is_some_and(|sky| gel.image(sky).is_some()));
    let (light_count, lights) = light_rows(simple_lights(thing.slot, reach_inline.then_some(&*view.lights.inline), &view.lights.simple));
    let ([x, y, z], [r, g, b]) = (light.direction, light.intensity);
    ObjectValues {
        wetness: reach_wetness(&view.wetness, thing, frame),
        lighting,
        analytic: [[x, y, z, 0.0], [r, g, b, 0.0]],
        bounce: light.bounce,
        directional: light.directional,
        first_vertex: match thing.instance.lighting {
            InstanceLighting::PerVertex { offset, scale, .. } => per_vertex_lighting_offset_signed(offset as i32 as f32, scale),
            InstanceLighting::None | InstanceLighting::PerPixel { .. } | InstanceLighting::Probe(_) | InstanceLighting::Prt => [0.0; 4],
        },
        gel: clouds.map_or([[0.0; 4]; 3], |gel| gel.rows(light.direction)),
        light_count,
        lights,
        change_colors: change_colors(thing),
        camouflage: camouflage(thing, frame, Gen3Rules::REACH.camo_factor),
        ..ObjectValues::NOTHING
    }
}

fn reach_light(thing: &Thing<'_>, frame: &ViewFrame, view: &ReachView) -> ReachLit {
    let light = match thing.lit_by(GameId::HaloReach, light_heading(), frame.studio_light) {
        LitBy::Nothing => return ReachLit::DARK,
        LitBy::Object(light) => light,
        LitBy::Place => match reach_piece(thing) {
            Some(piece) => return ReachLit::of_piece(piece, view),
            None => studio_light(GameId::HaloReach, 0.0),
        },
    };
    let ObjectLight::Reach(light) = light else { return ReachLit::DARK };
    ReachLit::of_object(&light, thing, frame, view)
}

fn reach_piece<'a>(thing: &Thing<'a>) -> Option<&'a ReachPieceLight> {
    match thing.piece {
        Some(PieceLight::Reach(piece)) => Some(piece),
        Some(PieceLight::Halo3(_) | PieceLight::Halo4(_)) | None => None,
    }
}

/// What an object's light asks of the view: its distance as the level of detail
/// counts it, and the render exposure.
fn reach_view_of(thing: &Thing<'_>, frame: &ViewFrame) -> (f32, f32) {
    let sphere = thing.world.sphere(thing.slot);
    let distance = object_lod_distance(&frame.view, sphere.center, sphere.radius) * frame.view.fov_scale;
    let [_, _, render_exposure, _] = view_exposures(frame).exposure;
    (distance, render_exposure)
}

/// The sky whose clouds a thing's light falls through. The studio's light has
/// none.
fn reach_gel_sky(thing: &Thing<'_>, frame: &ViewFrame) -> Option<u8> {
    if frame.studio_light.is_some() {
        None
    } else if let Some(ObjectLight::Reach(light)) = thing.object_light() {
        light.gel_sky
    } else {
        reach_piece(thing)?.gel_sky
    }
}

fn reach_stamp(stamp: &mut Stamp, thing: &Thing<'_>, frame: &ViewFrame, view: &ReachView) {
    if let Some(ObjectLight::Reach(_)) = thing.object_light() {
        let (distance, render_exposure) = reach_view_of(thing, frame);
        stamp.floats(&[distance, render_exposure]);
    }
    stamp.float(view.wetness.dim_point_light);
    stamp.rows(&reach_wetness(&view.wetness, thing, frame));
    let drifting = |gel: &&ReachGel| reach_gel_sky(thing, frame).is_some_and(|sky| gel.image(sky).is_some());
    if let Some(gel) = view.gel.as_deref().filter(drifting) {
        stamp.floats(&[gel.scale, gel.speed, gel.direction]);
        if gel.speed != 0.0 {
            stamp.float(gel.time);
        }
    }
}

// Halo 4 and Halo 2 Anniversary.

fn halo4_object(thing: &Thing<'_>, frame: &ViewFrame) -> ObjectValues {
    let mut values = ObjectValues {
        compression: [[1.0, 1.0, 1.0, 0.0], [0.0; 4], [1.0, 1.0, 0.0, 0.0]],
        first_vertex: match thing.instance.lighting {
            InstanceLighting::PerVertex { offset, .. } => [0.0, 0.0, offset as f32, 0.0],
            // Model AO pages have their authored offset rebased into the
            // picture. MCC H4 0x140C4E340 / H2A 0x140C4EF60 pass 1 for the
            // object's optional probe analytic term (vmf.fxh uses .w).
            InstanceLighting::None | InstanceLighting::PerPixel { .. } | InstanceLighting::Probe(_) | InstanceLighting::Prt => {
                [0.0, 0.0, 0.0, if thing.object.is_some() { 1.0 } else { 0.0 }]
            }
        },
        ..ObjectValues::NOTHING
    };
    for (row, color) in values.parameters.iter_mut().zip(object_parameters(change_colors(thing), color_count(thing))) {
        *row = color;
    }
    for (row, value) in values.harmonics.iter_mut().zip(default_sh()) {
        *row = value;
    }
    if let Some(toward) = frame.studio_light {
        // Both lobes stand upright, so they turn toward the camera and not
        // about the vertical.
        let lobes = if toward == [0.0; 3] { CLEARED_VMF } else { h4_turned_vmf(frame.view.forward.map(|axis| -axis)) };
        values.lighting[..4].copy_from_slice(&lobes);
        return values;
    }

    let lights = piece_lights(thing.world);
    let bsp = halo4_bsp(thing);
    let shared = bsp.and_then(|bsp| lights.bsp(bsp));
    let mut lobes = DEFAULT_LIGHTING;
    let mut sun = None;
    if let Some(light) = halo4_object_light(thing) {
        lobes = light.vmf;
        values.harmonics = light.sh_constants();
        sun = light.sun;
    } else if let Some(piece) = halo4_piece(thing) {
        if let Some((probe, harmonics)) = &piece.probe {
            lobes = *probe;
            values.harmonics = probe_sh_constants(harmonics);
        }
        sun = shared.and_then(|shared| shared.sun).filter(|_| piece.floating_sun);
    }
    values.lighting[..4].copy_from_slice(&lobes);
    // `vmf.fxh` uses .w for the cascade's edge fade. The BSP keeps
    // ownership of the light direction, intensity and sharpening.
    let [along, across] = frame.game.halo4().map_or([0.0; 2], halo4_sun_extents);
    let ([x, y, z], [r, g, b]) = sun.unwrap_or_default();
    values.floating_sun = sun.is_some();
    values.sun = [[x, y, z, across], [r, g, b, along]];
    values.sharpening = shared.map_or([0.0; 4], |shared| shared.sharpening);
    if let Some((bsp, lamp)) = lamp_of(thing) {
        let info = bsp.and_then(|bsp| lights.bsp(bsp)).map(|shared| &*shared.info);
        values.lamp = analytic_light_rows(Some(lamp), info, frame.time);
        if gobo_of(thing.world, bsp, lamp).is_none() {
            // The switch is on only with the picture bound.
            values.lamp[5][1] = 0.0;
        }
    }
    values
}

fn halo4_object_light<'a>(thing: &Thing<'a>) -> Option<&'a Halo4ObjectLight> {
    if let Some(ObjectLight::Halo4(light)) = thing.object_light() { Some(light) } else { None }
}

fn halo4_piece<'a>(thing: &Thing<'a>) -> Option<&'a Halo4PieceLight> {
    match thing.piece {
        Some(PieceLight::Halo4(piece)) => Some(piece),
        Some(PieceLight::Halo3(_) | PieceLight::Reach(_)) | None => None,
    }
}

/// The BSP whose lighting a thing takes.
fn halo4_bsp(thing: &Thing<'_>) -> Option<BspIndex> {
    if let Some(light) = halo4_object_light(thing) {
        return light.sample.as_ref()?.bsp;
    }
    if let Some(piece) = halo4_piece(thing) {
        return Some(piece.bsp);
    }
    match thing.instance.lighting {
        InstanceLighting::PerPixel { bsp, .. } | InstanceLighting::PerVertex { bsp, .. } => Some(bsp),
        InstanceLighting::None | InstanceLighting::Probe(_) | InstanceLighting::Prt => thing.instance.cluster.map(|(bsp, _)| bsp),
    }
}

/// The baked analytic light of a thing and the BSP it stands in.
fn lamp_of<'a>(thing: &Thing<'a>) -> Option<(Option<BspIndex>, &'a Halo4AnalyticLight)> {
    let lamp = match halo4_object_light(thing) {
        Some(light) => light.analytic.as_ref(),
        None => halo4_piece(thing).and_then(|piece| piece.lamp.as_ref()),
    };
    Some((halo4_bsp(thing), lamp.filter(|lamp| !lamp.is_sun)?))
}

/// Whether the clock changes the rows of `lamp`.
fn lamp_moves(world: WorldRef<'_>, bsp: Option<BspIndex>, lamp: &Halo4AnalyticLight) -> bool {
    let definition = || piece_lights(world).bsp(bsp?)?.info.definitions.get(lamp.definition? as usize);
    definition().is_some_and(|definition| {
        let functions = &definition.functions;
        [&functions.intensity, &functions.rotation].into_iter().any(|function| function.as_ref().is_some_and(H4LightFunction::animates))
    })
}

fn gobo_of<'a>(world: WorldRef<'a>, bsp: Option<BspIndex>, lamp: &Halo4AnalyticLight) -> Option<&'a MaterialTexture> {
    piece_lights(world).bsp(bsp?)?.gobos.get(lamp.definition? as usize)?.as_ref()
}

/// How many change colors the object's definition has: its `change colors`
/// block's count, up to four (`render_object_update_change_colors`, Halo 4
/// X360 debug 0x82934148), not how many initial permutations they hold.
fn color_count(thing: &Thing<'_>) -> u8 {
    let definition = || thing.world.objects.objects().definition_of(thing.instance.object?);
    definition().map_or(0, |definition| definition.change_colors.shader_count())
}

// ---------------------------------------------------------------------------
// The nodes

/// A node of `Nodes`: three rows of a transform.
const NODE_BYTES: usize = 48;

/// Fills the nodes that `out` has room for.
///
/// A rigid stage declares one node, the one its mesh hangs on; a skinned stage
/// declares them all, and slot `k` is the pose's node `nodes[k]`. A slot without
/// a node stays at the object's own place.
pub(super) fn write_nodes(rows: ObjectRows, nodes: &[u16], transform: &[f32; 12], pose: &[[f32; 4]], out: &mut [u8]) {
    let poses = pose.as_chunks::<3>().0;
    let still = bytemuck::cast::<[[f32; 4]; 3], [u8; NODE_BYTES]>(still_node(transform));
    let written = match rows {
        ObjectRows::None => 0,
        ObjectRows::Rigid => 1,
        ObjectRows::Skinned => usize::MAX,
    };
    for (slot, out) in out.as_chunks_mut::<NODE_BYTES>().0.iter_mut().take(written).enumerate() {
        let posed = nodes.get(slot).and_then(|node| poses.get(usize::from(*node)));
        *out = posed.map_or(still, |node| bytemuck::cast(placed_node(transform, node)));
    }
}

fn still_node(transform: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|row| [transform[row], transform[3 + row], transform[6 + row], transform[9 + row]])
}

/// `node` of the pose, placed by `transform`.
fn placed_node(transform: &[f32; 12], node: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    still_node(transform).map(|[x, y, z, moved]| {
        std::array::from_fn(|column| x * node[0][column] + y * node[1][column] + z * node[2][column] + if column == 3 { moved } else { 0.0 })
    })
}

// ---------------------------------------------------------------------------
// The stamp

/// One number for all that a row was written with.
struct Stamp(u64);

impl Stamp {
    fn number(&mut self, number: u64) {
        self.0 = (self.0.rotate_left(5) ^ number).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn float(&mut self, value: f32) {
        self.number(u64::from(value.to_bits()));
    }

    fn floats(&mut self, values: &[f32]) {
        for value in values {
            self.float(*value);
        }
    }

    fn rows(&mut self, rows: &[[f32; 4]]) {
        self.floats(rows.as_flattened());
    }

    fn lights(&mut self, rows: &[[f32; 4]]) {
        self.number(rows.len() as u64);
        self.rows(rows);
    }
}

// ---------------------------------------------------------------------------
// The engine's textures

/// The answer of the view: a target of the frame while the frame makes it, and
/// the pictures its game's view holds. `None` for what is baked, the engine's
/// own bitmaps, and what follows an instance's light ([`light_texture`]).
///
/// A shader that names a sampler of its own keeps that one; what stands here is
/// the engine's.
pub fn view_texture(which: ExternTexture, frame: &ViewFrame) -> Option<MaterialTexture> {
    let smooth = SamplerState::bilinear_clamp();
    let target = |id: TargetId, sampler: SamplerState| has_target(frame, id).then(|| MaterialTexture::frame(TargetRef::Frame(id), sampler));
    match which {
        ExternTexture::SceneColor | ExternTexture::CamoSource => target(TargetId::Behind, smooth),
        // ODST's `bitmap extern RTT mode` 6 (Sapien `0x1408A6C50`): the view's
        // last whole picture where the frame keeps it.
        ExternTexture::SceneCopy => target(TargetId::PreviousPicture, smooth).or_else(|| target(TargetId::Behind, smooth)),
        ExternTexture::Depth => Some(MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp())),
        // A level is drawn with the planes the shader has compiled in. An object
        // page has planes of its own, and turns its depth into theirs.
        ExternTexture::SoftFadeDepth => target(TargetId::SoftFadeDepth, SamplerState::point_clamp())
            .or_else(|| Some(MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))),
        ExternTexture::Albedo => target(TargetId::Albedo, SamplerState::point_clamp()),
        ExternTexture::Normal => target(TargetId::Normal, SamplerState::point_clamp()),
        ExternTexture::ShadowMask => target(TargetId::ShadowMask, SamplerState::point_clamp()),
        ExternTexture::DarkMask => target(TargetId::Dark, SamplerState::point_clamp()),
        ExternTexture::RippleSlope => target(TargetId::RippleSlope, smooth),
        // Halo CE's is the mirror's picture.
        ExternTexture::WaterReflection => target(TargetId::WaterReflection, smooth).or_else(|| target(TargetId::MirrorColor, smooth)),
        ExternTexture::FogTable => target(TargetId::FogTable, smooth),
        ExternTexture::ScopeCamera => target(TargetId::ScopeScreen, smooth),
        // The grass has the first sky's clouds, whatever lights it.
        ExternTexture::CloudTexture => frame.game.reach()?.gel.as_ref()?.image(0).cloned(),
        ExternTexture::SunGel
        | ExternTexture::AnalyticGobo
        | ExternTexture::LightmapDirection
        | ExternTexture::LightmapIntensity
        | ExternTexture::LightmapDominant
        | ExternTexture::LightmapAnalytic
        | ExternTexture::LightmapBump
        | ExternTexture::LightmapRefinement
        | ExternTexture::SharpenFalloff
        | ExternTexture::LightmapOverlayMicro
        | ExternTexture::LightmapOverlayMacro
        | ExternTexture::VertexLight
        | ExternTexture::VertexOcclusion
        | ExternTexture::VertexWetness
        | ExternTexture::DynamicCube0
        | ExternTexture::DynamicCube1
        | ExternTexture::TableCc0236
        | ExternTexture::TableDd0236
        | ExternTexture::TableC78d78
        | ExternTexture::Normalization
        | ExternTexture::Default(_) => None,
    }
}

/// The frame targets [`view_texture`] may answer `which` with, whichever the
/// frame has. The draw plan needs them: a target that no planned draw samples
/// is not kept for the stage that binds it.
pub fn view_texture_targets(which: ExternTexture) -> &'static [TargetId] {
    match which {
        ExternTexture::SceneColor | ExternTexture::CamoSource => &[TargetId::Behind],
        ExternTexture::SceneCopy => &[TargetId::PreviousPicture, TargetId::Behind],
        ExternTexture::Albedo => &[TargetId::Albedo],
        ExternTexture::Normal => &[TargetId::Normal],
        ExternTexture::ShadowMask => &[TargetId::ShadowMask],
        ExternTexture::DarkMask => &[TargetId::Dark],
        ExternTexture::RippleSlope => &[TargetId::RippleSlope],
        ExternTexture::WaterReflection => &[TargetId::WaterReflection, TargetId::MirrorColor],
        ExternTexture::FogTable => &[TargetId::FogTable],
        ExternTexture::ScopeCamera => &[TargetId::ScopeScreen],
        ExternTexture::SoftFadeDepth => &[TargetId::SoftFadeDepth],
        _ => &[],
    }
}

/// The answer of the light that falls on an instance, asked before the view's:
/// the clouds of a Reach light's sky, the pattern of a Halo 4 lamp. It goes with
/// the rows [`write_object_row`] gives the same instance.
pub fn light_texture(which: ExternTexture, slot: u32, world: WorldRef<'_>, frame: &ViewFrame) -> Option<MaterialTexture> {
    if which == ExternTexture::VertexWetness {
        let (PieceWetness::Vertices(offset), Some(atlas)) =
            frame.game.reach()?.wetness.piece(slot, world)? else { return None };
        atlas.row(offset)?;
        Some(atlas.texture.clone())
    } else if which == ExternTexture::SunGel {
        let view = frame.game.reach()?;
        let sky = reach_gel_sky(&Thing::at(slot, world), frame)?;
        view.gel.as_ref()?.image(sky).cloned()
    } else if which == ExternTexture::AnalyticGobo && frame.studio_light.is_none() {
        let (bsp, lamp) = lamp_of(&Thing::at(slot, world))?;
        gobo_of(world, bsp, lamp).cloned()
    } else {
        None
    }
}
