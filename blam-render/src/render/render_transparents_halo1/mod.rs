//! Halo CE's object sprites on the wgpu renderer (SW-CE): the GL preview's
//! transparent groups (`ce/draw/sprites.rs` `ce_groups`, drawn by
//! `draw_ce_group` and sorted in by `draw_ce_transparents`) for an object
//! preview: its effects' particles and particle systems, its attached
//! particle systems, glows, contrails, lightning, antennas and light
//! volumes, from the same simulations (`ce::slot::CeSimulations`), so the
//! GL preview is their pixel oracle.
//!
//! - **Groups**, as `ce_groups` builds them (the GL module's doc and its
//!   engine citations hold the rules): the sprites of a bolt, a particle
//!   state's draw, a glow, a contrail, the particles of each definition, in
//!   the order each group first appears; then a group per antenna image and
//!   one per light volume. Each sorts by `z_sort` from its centroid (the
//!   mean of its corners, a bolt's the middle of its bounds, a light
//!   volume's its marker), `sort bias` a quarter unit nearer
//!   (`_rasterizer_dynamic_unlit_geometry_draw`).
//! - **Runs**: consecutive sprites of a group that share a map, look and
//!   second map draw in one call. The GL preview draws a sprite with a second
//!   map alone because its rows and radius are uniforms; here they ride in
//!   each sprite's records, so sprites of one second map share the call (the
//!   order, and so the blending, is the same).
//! - **Feed**: the object view's scene is built once and baked every frame
//!   (SW-1's `ObjectDraw`), and the sprites change every frame. So the
//!   scene holds [`SPRITE_SLOTS`] placeholder parts of one instance; each
//!   bake steps the simulations to the frame and deals the frame's runs to
//!   the slots in order (a run past [`SPRITES_PER_SLOT`] takes the next
//!   slot too). A slot's material answers its run's state, maps, block and
//!   records (a storage buffer the vertex stage reads by vertex index); a
//!   slot with no run has no pass. Every part sorts from the origin with an
//!   offset that makes its key its run's `z_sort` from the baked camera, so
//!   the executor's back-to-front order is `draw_ce_transparents`' one sort
//!   of the model's transparent parts and the groups; when the transparents
//!   do not sort them in (`ce_sorts_transparents`), every key ties and the
//!   groups draw in the order `ce_groups` gives (`draw_own_sprites`).
//! - **Effect sprites** (`ce/draw/shaders/effect.{vert,frag}`,
//!   `fx/eff_common.h`): the map times the colour (a nonlinear tint mixes
//!   from the map's fourth power), a second map over the sprite or the
//!   screen, or a zsprite's depth moved toward the eye by the second map's
//!   green, then the colour's alpha folded in as `sub_85F3B0` does for each
//!   framebuffer blend; blend `srcblend_table`/`destblend_table`/
//!   `blendop_table` (`FramebufferBlend::gl`).
//! - **Plain sprites** (antennas; light volumes added): colour times map
//!   through the flare program's plain branch, `SRCALPHA` over
//!   `INVSRCALPHA`, or `ONE` for a light volume (`rasterizer_widget_begin(5,
//!   1)`).
//! - **State** (`ce_group_state`): the model's depth tested at or nearer
//!   (reversed here) and not written, no culling, colour written, alpha
//!   not.
//!
//! The lights the effects make light the model's passes this frame
//! ([`CeSpriteFeed::points`], `ce_point_lights_with`). Not here: their
//! lens flares and the object lights' flares (the GL preview's
//! `draw_flares`).

pub mod sort;
pub use sort::*;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::render_methods::render_method_submit_halo1::materials::image_texture;
use crate::render_methods::render_method_submit_halo1::materials::solid;
use blam_sim::render::render_blend_halo1::FramebufferBlend;
use blam_sim::objects::lights_halo1::CeLight;
use blam_sim::effects::effects_halo1::simulations::CeSimulations;
use blam_sim::bitmaps::bitmap_group_halo1::CeSecondaryDraw;
use blam_sim::render::render_view::clip_position;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::render::render_quads::AntennaQuad;
use blam_sim::render::render_view::ViewFrame;
use blam_sim::render::render_view::camera_view_frame;
use blam_sim::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::PassState;
use crate::rasterizer::ShaderId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::interface::TextureKind as InterfaceTextureKind;

/// The groups' own stage's entry, for a frame whose transparents do not
/// sort them in (`draw_own_sprites`).
pub const SPRITES: EntryName = EntryName("ce object sprites");
/// The placeholder parts a scene holds for the sprites.
pub const SPRITE_SLOTS: usize = 48;
/// The sprites a slot draws at most.
pub const SPRITES_PER_SLOT: usize = 1024;
/// A slot's indices: six records a sprite.
const SLOT_INDICES: u32 = (SPRITES_PER_SLOT * 6) as u32;
/// Floats in a sprite corner's record (six `vec4`s).
pub const RECORD_FLOATS: usize = 24;
/// How much nearer `sort bias` sorts a group (`_rasterizer_dynamic_unlit_geometry_draw`).
pub const CE_SORT_BIAS: f32 = 0.25;
/// The zsprite stream's corners in `build_sprite`'s vertex order (left
/// bottom, right bottom, right top, left top), as the GL preview pairs them
/// with a sprite's strip corners.
pub const ZSPRITE_UNITS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
/// A strip quad's two triangles, each wound as the strip winds it.
pub const STRIP_TRIANGLES: [usize; 6] = [0, 1, 2, 2, 1, 3];

/// What a run of sprites draws with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunLook {
    /// Through the `effect` shader: its framebuffer blend, nonlinear tint,
    /// and second map's mode (0 none, 1 over the sprite, 2 over the screen,
    /// 3 zsprite).
    Effect { blend: FramebufferBlend, nonlinear: bool, mode: i32 },
    /// Colour times map, blended over, or added for a light volume.
    Plain { additive: bool },
}

/// One sprite of a group.
#[derive(Debug, Clone)]
pub struct CeObjectSprite {
    pub image: Arc<Image>,
    pub look: RunLook,
    pub secondary: Option<CeSecondaryDraw>,
    /// Each corner's colour, in strip order.
    pub colors: [[f32; 4]; 4],
    /// Each corner's place and map coordinates, in strip order.
    pub corners: [[f32; 5]; 4],
}

/// One of the groups `rasterizer_transparent_geometry_draw` sorts.
#[derive(Debug, Clone)]
pub struct CeSpriteGroup {
    pub centroid: [f32; 3],
    pub sort_bias: bool,
    pub sprites: Vec<CeObjectSprite>,
}

impl CeSpriteGroup {
    /// `z_sort` from `view`: how far ahead of the eye the centroid lies,
    /// negated, `sort bias` a quarter unit nearer.
    pub fn z_sort(&self, view: &ViewFrame) -> f32 {
        let along: f32 = (0..3).map(|axis| (self.centroid[axis] - view.eye[axis]) * view.forward[axis]).sum();
        if self.sort_bias { CE_SORT_BIAS - along } else { -along }
    }
}

/// Which source a sprite group comes from, in the groups' keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpriteSource {
    Lightning,
    EffectSystem,
    System,
    Glow,
    Contrail,
    Particle,
}

/// The mean of the quads' corners: `build_sprites_end`'s centroid.
pub fn mean_corner<'a>(quads: impl Iterator<Item = &'a [[f32; 5]; 4]>) -> [f32; 3] {
    let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
    for corner in quads.flatten() {
        for axis in 0..3 {
            sum[axis] += corner[axis];
        }
        count += 1.0;
    }
    sum.map(|axis| axis / count.max(1.0))
}

/// The middle of the quads' bounds, as `lightning_submit` takes a bolt's.
fn bounds_middle<'a>(quads: impl Iterator<Item = &'a [[f32; 5]; 4]>) -> [f32; 3] {
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for corner in quads.flatten() {
        for axis in 0..3 {
            low[axis] = low[axis].min(corner[axis]);
            high[axis] = high[axis].max(corner[axis]);
        }
    }
    std::array::from_fn(|axis| if low[axis] <= high[axis] { (low[axis] + high[axis]) * 0.5 } else { 0.0 })
}

/// Sprites gathered into the groups the game submits them in, in the order
/// each group first appears (the GL preview's `CeSpriteGroups`).
#[derive(Default)]
pub struct Groups {
    groups: Vec<(bool, bool, Vec<CeObjectSprite>)>,
    by_key: HashMap<(SpriteSource, usize, usize), usize>,
}

impl Groups {
    pub fn push(&mut self, key: (SpriteSource, usize, usize), sort_bias: bool, by_bounds: bool, sprite: CeObjectSprite) {
        let at = *self.by_key.entry(key).or_insert_with(|| {
            self.groups.push((sort_bias, by_bounds, Vec::new()));
            self.groups.len() - 1
        });
        self.groups[at].2.push(sprite);
    }

    pub fn finish(self) -> Vec<CeSpriteGroup> {
        self.groups
            .into_iter()
            .map(|(sort_bias, by_bounds, sprites)| {
                let corners = sprites.iter().map(|sprite| &sprite.corners);
                let centroid = if by_bounds { bounds_middle(corners) } else { mean_corner(corners) };
                CeSpriteGroup { centroid, sort_bias, sprites }
            })
            .collect()
    }
}

pub fn effect_sprite(image: Arc<Image>, blend: FramebufferBlend, nonlinear: bool, secondary: Option<CeSecondaryDraw>, colors: [[f32; 4]; 4], corners: [[f32; 5]; 4]) -> CeObjectSprite {
    let mode = secondary.as_ref().map_or(0, |draw| draw.anchor.shader_mode());
    CeObjectSprite { image, look: RunLook::Effect { blend, nonlinear, mode }, secondary, colors, corners }
}

fn plain_sprite(image: Arc<Image>, additive: bool, quad: &AntennaQuad) -> CeObjectSprite {
    CeObjectSprite { image, look: RunLook::Plain { additive }, secondary: None, colors: [quad.color; 4], corners: quad.corners }
}

/// Whether the frame draws the object's sprites (`draws_object_sprites`:
/// Game Shaders, and a feature that draws in the sprite pass).
pub fn draws_object_sprites(frame: &ModelGpuFrame) -> bool {
    frame.game_shaders && frame.preview.any_feature(|list| list.draws_sprites())
}

/// Halo CE's simulations for one object view, which run on from frame to
/// frame (the GL preview's `CeSlot` without its maps).
#[derive(Default)]
pub struct CeObjectSimulations {
    pub simulations: CeSimulations,
    ground: Option<f32>,
    /// The lights the effects made this frame, by effect and light.
    pub frame_lights: Vec<(usize, usize, CeLight)>,
    /// Whether a played event effect still runs after the last step
    /// (`runs_played`): what the GL preview's `CeSlot::events_running`
    /// holds, which keeps the view drawing ([`events_running`]).
    pub events_running: bool,
}

/// The loads (`geometry_id`) whose played event effects still ran when an
/// object view last stepped them: the wgpu half of `ce::draw::sprites`'
/// `ce_events_running`, which the GL renderer's slots answer under GL.
/// Only those running are kept, so the list stays as short as the plays.
static EVENTS_RUNNING: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Note whether the played event effects on the load `geometry_id` still run.
pub fn note_events_running(geometry_id: u64, running: bool) {
    let mut list = EVENTS_RUNNING.lock().unwrap_or_else(PoisonError::into_inner);
    let at = list.iter().position(|id| *id == geometry_id);
    match (at, running) {
        (None, true) => list.push(geometry_id),
        (Some(at), false) => {
            list.swap_remove(at);
        }
        _ => {}
    }
}

/// Whether a played event effect on the load `geometry_id` still ran when
/// an object view last stepped it (see [`EVENTS_RUNNING`]).
pub fn events_running(geometry_id: u64) -> bool {
    EVENTS_RUNNING.lock().unwrap_or_else(PoisonError::into_inner).contains(&geometry_id)
}

/// A flag's first vertex and its vertices (position, normal) as they
/// stand at a frame's time.
pub type MovedFlag = (usize, Vec<([f32; 3], [f32; 3])>);

impl CeObjectSimulations {
    /// Where particles land (`particle_ground`), found once.
    fn ground(&mut self, frame: &ModelGpuFrame) -> f32 {
        *self.ground.get_or_insert_with(|| blam_sim::effects::particles::particle_ground(&frame.preview))
    }

    /// `move_ce_flags`: each flag's first vertex and its vertices (position,
    /// normal) as they stand at the frame's time.
    pub fn move_flags(&mut self, frame: &ModelGpuFrame) -> Vec<MovedFlag> {
        if frame.preview.ce.flags.is_empty() {
            return Vec::new();
        }
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let ground = self.ground(frame);
        self.simulations.flags.advance(&frame.preview.ce.flags, bones, ground, frame.time, frame.geometry_id)
    }

    /// `CeGame::prepare`'s effects: `advance_ce_effects` up to the frame's
    /// time, and the lights they made. The point lights with those lights
    /// when there are any (`ce_point_lights_with`).
    pub fn advance_effects(&mut self, frame: &ModelGpuFrame) -> Option<Vec<[[f32; 4]; CE_POINT_LIGHT_ROWS]>> {
        self.frame_lights.clear();
        let effects = &frame.preview.ce.effects;
        if effects.is_empty() {
            // Plays are counted per effect of the object's own: none, none played.
            self.events_running = false;
            return None;
        }
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let states = &frame.ce.objects;
        let inputs = |object: u8| {
            let state = states.get(object as usize);
            blam_sim::effects::effects_halo1::CeObjectInputs {
                active: state.map_or([false; 4], |state| state.active),
                outputs: state.map_or([0.0; 4], |state| state.outputs),
                change_colors: state.map_or([[1.0; 3]; 4], |state| state.change_colors),
            }
        };
        let ground = self.ground(frame);
        let others = self.simulations.pctl.particle_count();
        let to = blam_sim::effects::effects_halo1::CeAdvanceTo { bones, ground, time: frame.time, load: frame.geometry_id };
        self.simulations.particles.advance(effects, &frame.ce.plays, inputs, to, others);
        self.events_running = self.simulations.particles.runs_played(effects.len());
        self.frame_lights = self.simulations.particles.lights(effects);
        let made: Vec<CeLight> = self.frame_lights.iter().map(|(_, _, light)| light.clone()).collect();
        (!made.is_empty()).then(|| frame.ce_point_lights_with(&made))
    }

    /// `ce_groups`: the object's effects, particle systems, glows,
    /// contrails, lightning, antennas and light volumes brought up to the
    /// frame, as the groups the game submits them in, for a view `width`
    /// pixels wide. A sprite whose map is missing is left out, as the GL
    /// preview leaves out one whose map did not upload.
    pub fn groups(&mut self, frame: &ModelGpuFrame, width: u32) -> Vec<CeSpriteGroup> {
        let camera = &frame.camera;
        let view = camera_view_frame(camera);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let effects = &frame.preview.ce.effects;
        let states = &frame.ce.objects;
        let ground = self.ground(frame);
        let half_width = width.max(1) as f32 * 0.5;
        // `render_frustum_sphere_diameter_in_pixels`.
        let pixels = |center: [f32; 3], radius: f32| {
            let middle = clip_position(camera, center);
            let side = clip_position(camera, std::array::from_fn(|axis| center[axis] + view.right[axis] * radius));
            ((side[0] / side[3] - middle[0] / middle[3]).abs() * half_width * 2.0).max(0.0)
        };
        let pixel_of = |center: [f32; 3]| 2.0 / pixels(center, 1.0).max(0.0001);
        let contrails = &frame.preview.ce.contrails;
        let switched = |object: u8| states.get(object as usize).map_or(([0.0; 4], [false; 4]), |state| (state.outputs, state.active));
        self.simulations.contrails.advance(contrails, switched, bones, ground, frame.time, frame.geometry_id);
        let change_colors = |object: u8| frame.ce.state_of(object).1;
        let defs: HashMap<usize, Arc<blam_sim::effects::effects_halo1::CeEffectDef>> =
            blam_sim::effects::effects_halo1::reachable_defs(effects).into_iter().map(|def| (blam_sim::effects::effects_halo1::def_key(&def), def)).collect();
        let mut sprites = Groups::default();
        // Made afresh every frame, as the game draws it.
        let seed = (frame.time * 1000.0) as u32;
        let mut bolts = Vec::new();
        for (index, lightning) in frame.preview.ce.lightning.iter().enumerate() {
            let seed = seed.wrapping_add(index as u32 * 7919);
            let (outputs, colors) = frame.ce.state_of(lightning.object);
            lightning.quads(&outputs, &colors, bones, &view, seed, &mut bolts);
            for quad in bolts.drain(..) {
                let sprite = effect_sprite(lightning.image.clone(), lightning.blend, lightning.nonlinear_tint, None, quad.colors, quad.corners);
                sprites.push((SpriteSource::Lightning, index, 0), lightning.sort_bias, true, sprite);
            }
        }
        // `particle_systems_render`, for those effects' parts made.
        for (effect, system, quad) in self.simulations.particles.system_quads(effects, &view, pixel_of) {
            let image = defs
                .get(&effect)
                .and_then(|def| def.systems.get(system))
                .and_then(|system| system.sheets.get(quad.sheet))
                .and_then(|sheet| sheet.images.get(quad.image))
                .cloned()
                .flatten();
            if let Some(image) = image {
                let sprite = effect_sprite(image, quad.blend, quad.nonlinear_tint, quad.secondary, [quad.color; 4], quad.corners);
                sprites.push((SpriteSource::EffectSystem, quad.group, 0), quad.sort_bias, false, sprite);
            }
        }
        // And those on the object's attachments.
        let systems = &frame.preview.ce.particle_systems;
        if !systems.is_empty() {
            let inputs = |object: u8| {
                let state = states.get(usize::from(object));
                (
                    state.map_or([0.0; 4], |state| state.outputs),
                    state.map_or([false; 4], |state| state.active),
                    state.map_or([[1.0; 3]; 4], |state| state.change_colors),
                )
            };
            let others = self.simulations.particles.system_particle_count();
            let to = blam_sim::effects::effects_halo1::CeAdvanceTo { bones, ground, time: frame.time, load: frame.geometry_id };
            self.simulations.pctl.advance(systems, inputs, to, others);
            for quad in self.simulations.pctl.quads(systems, &view, pixel_of) {
                let image = systems
                    .get(quad.system)
                    .and_then(|system| system.def.sheets.get(quad.sheet))
                    .and_then(|sheet| sheet.images.get(quad.image))
                    .cloned()
                    .flatten();
                if let Some(image) = image {
                    let sprite = effect_sprite(image, quad.blend, quad.nonlinear_tint, quad.secondary, [quad.color; 4], quad.corners);
                    sprites.push((SpriteSource::System, quad.group, 0), quad.sort_bias, false, sprite);
                }
            }
        }
        // `glow_render`, through `global_shader_effect_additive`; `glow_update`
        // reads an output only while it is on.
        let glows = &frame.preview.ce.glows;
        let read_if_on = |object: u8| -> [f32; 4] {
            let (outputs, active) = switched(object);
            std::array::from_fn(|slot| if active[slot] { outputs[slot] } else { 0.0 })
        };
        self.simulations.glows.advance(glows, read_if_on, bones, frame.time, frame.geometry_id);
        for (index, quad) in self.simulations.glows.quads(glows, &view, pixel_of) {
            if let Some(glow) = glows.get(index) {
                let sprite = effect_sprite(glow.image.clone(), FramebufferBlend::Add, false, None, quad.colors, quad.corners);
                sprites.push((SpriteSource::Glow, index, 0), false, false, sprite);
            }
        }
        for quad in self.simulations.contrails.quads(contrails, change_colors, &view) {
            let Some(contrail) = contrails.get(quad.contrail) else { continue };
            if let Some(image) = contrail.def.images.get(quad.image).cloned().flatten() {
                let sprite = effect_sprite(image, contrail.def.blend, contrail.def.nonlinear_tint, None, quad.colors, quad.corners);
                sprites.push((SpriteSource::Contrail, quad.contrail, 0), contrail.def.sort_bias, false, sprite);
            }
        }
        for quad in self.simulations.particles.quads(effects, bones, &view, pixels) {
            let image =
                defs.get(&quad.effect).and_then(|def| def.particles.get(quad.def)).and_then(|particle| particle.images.get(quad.image)).cloned().flatten();
            if let Some(image) = image {
                let sprite = effect_sprite(image, quad.blend, quad.nonlinear_tint, quad.secondary, [quad.color; 4], quad.corners);
                sprites.push((SpriteSource::Particle, quad.effect, quad.def), quad.sort_bias, false, sprite);
            }
        }
        let mut groups = sprites.finish();
        // `antenna_render_proper`: a group for each image its sprites come
        // from, at the mean of that group's sprites.
        for antenna in &frame.preview.ce.antennas {
            let drawn = antenna.quads(bones, &view);
            for (image, map) in antenna.images.iter().enumerate() {
                let quads: Vec<&AntennaQuad> = drawn.iter().filter(|(of, _)| *of == image).map(|(_, quad)| quad).collect();
                if quads.is_empty() {
                    continue;
                }
                let centroid = mean_corner(quads.iter().map(|quad| &quad.corners));
                let sprites = quads.into_iter().map(|quad| plain_sprite(map.clone(), false, quad)).collect();
                groups.push(CeSpriteGroup { centroid, sort_bias: false, sprites });
            }
        }
        // `light_volume_submit`: one group each, at its marker.
        for volume in &frame.preview.ce.light_volumes {
            let (outputs, active) = switched(volume.object);
            let quads = volume.quads(&outputs, active, bones, &view);
            if quads.is_empty() {
                continue;
            }
            let sprites = quads.iter().map(|quad| plain_sprite(volume.image.clone(), true, quad)).collect();
            groups.push(CeSpriteGroup { centroid: volume.marker(bones), sort_bias: false, sprites });
        }
        groups
    }
}

/// One frame's run of sprites, as a slot draws it.
#[derive(Debug, Clone)]
pub struct SpriteRun {
    pub look: RunLook,
    pub image: Arc<Image>,
    pub second: Option<Arc<Image>>,
    pub records: StorageData,
    pub sprites: usize,
    /// The sort key its slot takes.
    pub z_sort: f32,
}

/// Whether two sprites draw in one call: one map, look and second map.
fn same_run(a: &CeObjectSprite, b: &CeObjectSprite) -> bool {
    let second = |sprite: &CeObjectSprite| sprite.secondary.as_ref().map(|draw| Arc::as_ptr(&draw.map) as usize);
    Arc::ptr_eq(&a.image, &b.image) && a.look == b.look && second(a) == second(b)
}

/// A sprite's six records (two triangles of its strip): place, map
/// coordinates and zsprite corner, colour, the second map's two rows, and
/// its zsprite radius.
pub fn sprite_records(sprite: &CeObjectSprite, out: &mut Vec<f32>) {
    let (rows, radius) = sprite.secondary.as_ref().map_or(([[0.0; 4]; 2], 0.0), |draw| (draw.rows, draw.radius));
    for corner in STRIP_TRIANGLES {
        let [x, y, z, u, v] = sprite.corners[corner];
        let [a, b] = ZSPRITE_UNITS[corner];
        out.extend_from_slice(&[x, y, z, 1.0, u, v, a, b]);
        out.extend_from_slice(&sprite.colors[corner]);
        out.extend_from_slice(&rows[0]);
        out.extend_from_slice(&rows[1]);
        out.extend_from_slice(&[radius, 0.0, 0.0, 0.0]);
    }
}

/// `groups` as the runs the slots draw, in order: each group's runs (a run
/// cut every [`SPRITES_PER_SLOT`] sprites), keyed by the group's `z_sort`
/// from `view`, or all 0 when `sorted_in` is false (the groups then draw in
/// the order given).
pub fn sprite_runs(groups: &[CeSpriteGroup], view: &ViewFrame, sorted_in: bool) -> Vec<SpriteRun> {
    let mut runs = Vec::new();
    for group in groups {
        let z_sort = if sorted_in { group.z_sort(view) } else { 0.0 };
        let mut start = 0;
        while start < group.sprites.len() {
            let first = &group.sprites[start];
            let mut end = start + 1;
            while end < group.sprites.len() && end - start < SPRITES_PER_SLOT && same_run(first, &group.sprites[end]) {
                end += 1;
            }
            let mut floats = Vec::with_capacity((end - start) * 6 * RECORD_FLOATS);
            for sprite in &group.sprites[start..end] {
                sprite_records(sprite, &mut floats);
            }
            let bytes: Vec<u8> = floats.iter().flat_map(|value| value.to_le_bytes()).collect();
            runs.push(SpriteRun {
                look: first.look,
                image: first.image.clone(),
                second: first.secondary.as_ref().map(|draw| draw.map.image.clone()),
                records: StorageData::new(Arc::from(bytes)),
                sprites: end - start,
                z_sort,
            });
            start = end;
        }
    }
    runs
}

/// What the slots draw this frame.
#[derive(Default)]
struct FeedState {
    simulations: CeObjectSimulations,
    runs: Vec<SpriteRun>,
    /// `dot(forward, eye)` of the camera the runs were keyed from.
    eye_along: f32,
    /// Runs past the slots this frame.
    left_out: usize,
    points: Option<Vec<[[f32; 4]; CE_POINT_LIGHT_ROWS]>>,
}

/// The sprites' simulations and this frame's runs (module doc).
pub struct CeSpriteFeed {
    state: Mutex<FeedState>,
    /// Whether the groups sort in with the transparents.
    sorted_in: bool,
}

impl CeSpriteFeed {
    pub fn new(sorted_in: bool) -> Self {
        Self { state: Mutex::new(FeedState::default()), sorted_in }
    }

    /// Whether the groups sort in with the transparents.
    pub fn sorted_in(&self) -> bool {
        self.sorted_in
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FeedState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `with` on the simulations (the flags step with the scene's
    /// build).
    pub fn with_simulations<R>(&self, with: impl FnOnce(&mut CeObjectSimulations) -> R) -> R {
        with(&mut self.lock().simulations)
    }

    /// `frame` at `width` pixels: the effects stepped (their lights kept
    /// for [`Self::points`]), then the groups built and dealt to the slots
    /// (none when the frame draws no sprites).
    pub fn bake(&self, frame: &ModelGpuFrame, width: u32) {
        let mut guard = self.lock();
        let state = &mut *guard;
        state.points = state.simulations.advance_effects(frame);
        note_events_running(frame.geometry_id, state.simulations.events_running);
        let view = camera_view_frame(&frame.camera);
        let runs = if draws_object_sprites(frame) {
            let groups = state.simulations.groups(frame, width);
            sprite_runs(&groups, &view, self.sorted_in)
        } else {
            Vec::new()
        };
        state.left_out = runs.len().saturating_sub(SPRITE_SLOTS);
        state.runs = runs;
        state.eye_along = (0..3).map(|axis| view.forward[axis] * view.eye[axis]).sum();
    }

    /// The point lights with the lights the effects made this frame, when
    /// they made any.
    pub fn points(&self) -> Option<Vec<[[f32; 4]; CE_POINT_LIGHT_ROWS]>> {
        self.lock().points.clone()
    }

    /// This frame's runs: how many, the sprites they hold, and how many were
    /// past the slots.
    #[cfg(any(test, feature = "test-support"))]
    pub fn counts(&self) -> (usize, usize, usize) {
        let state = self.lock();
        (state.runs.len().min(SPRITE_SLOTS), state.runs.iter().take(SPRITE_SLOTS).map(|run| run.sprites).sum(), state.left_out)
    }

    fn run(&self, slot: usize) -> Option<(SpriteRun, f32)> {
        let state = self.lock();
        state.runs.get(slot).map(|run| (run.clone(), state.eye_along))
    }
}

/// The sprite stages: each corner read from the slot's records by vertex
/// index (past them, a point: nothing drawn), `effect.frag` or the flare
/// program's plain branch in the fragment stage.
pub const SPRITE_WGSL: &str = r#"
struct Draw {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    // x: 1 when the matrix writes OpenGL depth (apply the fix-up).
    params: vec4<f32>,
    // x: the framebuffer blend's number, y: 1 for a nonlinear tint,
    // z: the second map's mode, w: 1 for plain colour times map.
    kind: vec4<f32>,
    // y, z: how far clip z and w move per unit away from the eye.
    zsprite: vec4<f32>,
};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var map: texture_2d<f32>;
@group(1) @binding(1) var map_sampler: sampler;
@group(1) @binding(2) var second: texture_2d<f32>;
@group(1) @binding(3) var second_sampler: sampler;

struct Record {
    position: vec4<f32>,
    // The map's coordinates, then the zsprite stream's corner.
    uv_unit: vec4<f32>,
    color: vec4<f32>,
    row0: vec4<f32>,
    row1: vec4<f32>,
    // x: the zsprite radius.
    extra: vec4<f32>,
};
@group(2) @binding(0) var<storage, read> records: array<Record>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) unit: vec2<f32>,
    // The clip position before the renderer's fix-ups (the GL preview's
    // `v_clip`).
    @location(2) gl_clip: vec4<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) row0: vec4<f32>,
    @location(5) @interpolate(flat) row1: vec4<f32>,
    @location(6) @interpolate(flat) radius: f32,
};

@vertex
fn vs_sprite(@location(0) unused: f32, @builtin(vertex_index) index: u32) -> VsOut {
    var out: VsOut;
    out.position = vec4<f32>(0.0, 0.0, 0.0, 1.0) + vec4<f32>(unused * 0.0);
    if (index >= arrayLength(&records)) {
        return out;
    }
    let r = records[index];
    let clip = draw.view_proj * vec4<f32>(r.position.xyz, 1.0);
    var p = clip;
    if (draw.params.x > 0.5) {
        p.z = (p.z + p.w) * 0.5;
    }
    p.y = -p.y;
    out.position = p;
    out.uv = r.uv_unit.xy;
    out.unit = r.uv_unit.zw;
    out.gl_clip = clip;
    out.color = r.color;
    out.row0 = r.row0;
    out.row1 = r.row1;
    out.radius = r.extra.x;
    return out;
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_sprite(i: VsOut) -> FsOut {
    var out: FsOut;
    out.depth = i.position.z;
    let mode = i32(draw.kind.z + 0.5);
    let t0 = textureSample(map, map_sampler, i.uv);
    var at = vec4<f32>(i.uv, 0.0, 1.0);
    if (mode == 2) {
        at = vec4<f32>(i.gl_clip.xy / i.gl_clip.w, 1.0, 1.0);
    }
    var second_uv = vec2<f32>(dot(at, i.row0), dot(at, i.row1));
    if (mode == 3) {
        second_uv = i.unit;
    }
    let t1 = textureSample(second, second_sampler, second_uv);
    let c = i.color;
    if (draw.kind.w > 0.5) {
        out.color = vec4<f32>(c.rgb * t0.rgb, c.a * t0.a);
        return out;
    }
    let square = t0.rgb * t0.rgb;
    var r0 = vec4<f32>(t0.rgb * c.rgb, t0.a);
    if (draw.kind.y > 0.5) {
        r0 = vec4<f32>(mix(square * square, t0.rgb, c.rgb), t0.a);
    }
    if (mode == 1 || mode == 2) {
        r0 = r0 * t1;
    }
    if (mode == 3) {
        // The map's green says how far toward the eye the pixel stands,
        // never through the near plane.
        var toward = i.radius * t1.g;
        if (draw.zsprite.z > 0.0) {
            toward = min(toward, max((i.gl_clip.w - 0.001) / draw.zsprite.z, 0.0));
        }
        let z = i.gl_clip.z - toward * draw.zsprite.y;
        let w = i.gl_clip.w - toward * draw.zsprite.z;
        if (draw.params.x > 0.5) {
            out.depth = (z / w) * 0.5 + 0.5;
        } else {
            out.depth = z / w;
        }
    }
    // `sub_85F3B0` draws min with the multiply shader, and subtract and max
    // with the add one.
    let a = c.a;
    let blend = i32(draw.kind.x + 0.5);
    if (blend == 0) {
        r0.a = r0.a * a;
    } else if (blend == 1 || blend == 5) {
        r0 = vec4<f32>(mix(vec3<f32>(1.0), r0.rgb, a), r0.a);
    } else if (blend == 2) {
        r0 = vec4<f32>(mix(vec3<f32>(0.5), r0.rgb, a), r0.a);
    } else if (blend == 3 || blend == 4 || blend == 6) {
        r0 = vec4<f32>(r0.rgb * a, r0.a);
    } else if (blend == 7) {
        r0 = r0 * a;
    }
    out.color = r0;
    return out;
}
"#;

fn sprite_stage(entry: &str) -> ShaderStage {
    ShaderStage { label: "ce object sprite", source: StageSource::Wgsl(Arc::from(SPRITE_WGSL)), entry: entry.to_owned() }
}

/// `ce_group_state` with the run's blend: the depth tested at or nearer
/// (reversed) and not written, no culling, colour but not alpha written.
pub fn sprite_state(look: RunLook) -> PassState {
    let blend = match look {
        RunLook::Effect { blend, .. } => crate::render_methods::render_method_submit_halo1::materials::blend_state(blend.gl()),
        RunLook::Plain { additive } => {
            let destination = if additive { wgpu::BlendFactor::One } else { wgpu::BlendFactor::OneMinusSrcAlpha };
            let component = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: destination, operation: wgpu::BlendOperation::Add };
            wgpu::BlendState { color: component, alpha: component }
        }
    };
    PassState {
        blend: [BlendKey::new(Some(blend)); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
        ..PassState::default()
    }
}

/// `kind` of the block: blend number, nonlinear, mode, plain.
pub fn kind_of(look: RunLook) -> [f32; 4] {
    match look {
        RunLook::Effect { blend, nonlinear, mode } => [blend.shader_number() as f32, if nonlinear { 1.0 } else { 0.0 }, mode as f32, 0.0],
        RunLook::Plain { .. } => [0.0, 0.0, 0.0, 1.0],
    }
}

/// The material's part of a sprite draw's block: `kind`, then how far clip
/// z and w move per unit away from the eye (the zsprite's
/// `C_ZSPRITE_PARAMS` rates), from the view the stage draws.
fn sprite_block(look: RunLook, view: &blam_sim::render::render_view::View) -> Vec<u8> {
    let eye = view.clip(view.position);
    let ahead = view.clip(std::array::from_fn(|axis| view.position[axis] + view.forward[axis]));
    let values = kind_of(look).into_iter().chain([0.0, ahead[2] - eye[2], ahead[3] - eye[3], 0.0]);
    values.flat_map(f32::to_le_bytes).collect()
}

/// One part of a level's Halo CE effect scenery (CE-FX-AUDIT): the object
/// view's `effect` program ([`SPRITE_WGSL`], `fx/eff_common.h`) for one
/// map, look and second map, its records ([`sprite_records`], world space)
/// from `feed`'s part `part` per view. So a level's sprites take what the
/// object view's do: the second map over the sprite or the screen, a
/// zsprite's depth (`effect_zsprite.vsh` with `eff_*_z.psh`, drawn when
/// the second map is anchored `zsprite`:
/// `rasterizer_transparent_geometry_group_draw` MCC `0x85F3B0`), a
/// nonlinear tint, and every framebuffer blend's own factors.
pub struct CeFedSprites {
    entry: EntryName,
    look: RunLook,
    image: Arc<Image>,
    second: Option<Arc<Image>>,
    feed: Arc<dyn crate::effects::particle_emitter_material::CornerFeed>,
    part: usize,
    sort_offset: f32,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl CeFedSprites {
    /// `look` with `image` (and `second`) drawing `feed`'s part `part`
    /// under `entry`, its sort key moved by `sort_offset`.
    pub fn new(
        entry: EntryName,
        look: RunLook,
        image: Arc<Image>,
        second: Option<Arc<Image>>,
        feed: Arc<dyn crate::effects::particle_emitter_material::CornerFeed>,
        part: usize,
        sort_offset: f32,
    ) -> Self {
        Self { entry, look, image, second, feed, part, sort_offset, vertex: sprite_stage("vs_sprite"), fragment: sprite_stage("fs_sprite") }
    }
}

impl MaterialPasses for CeFedSprites {
    fn corner_stride(&self, _: EntryName) -> Option<usize> {
        Some(RECORD_FLOATS * 4)
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        (entry == self.entry).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: Some(self.fragment.id()),
            layout: placeholder_layout().id(),
            interface: None,
            state: sprite_state(self.look),
        })
    }

    fn draw_textures(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != self.entry {
            return Vec::new();
        }
        let second = self.second.as_ref().map_or_else(|| solid(InterfaceTextureKind::D2, None), image_texture);
        vec![image_texture(&self.image), second]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry != self.entry {
            return Vec::new();
        }
        sprite_block(self.look, draw.view)
    }

    /// The part's records; a view with none gets one zero record, as the
    /// stage's `array<Record>` binding needs at least one (its six indices
    /// then make a triangle of no area: nothing drawn).
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        if entry != self.entry {
            return Vec::new();
        }
        let records = self.feed.corners(self.part, draw.view);
        if records.bytes.len() >= RECORD_FLOATS * 4 {
            return vec![records];
        }
        vec![StorageData::new(Arc::from(vec![0u8; RECORD_FLOATS * 4]))]
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn sort_offset(&self) -> f32 {
        self.sort_offset
    }

    /// The group's own place for `view` (`build_sprites_end`: a group sorts
    /// from the mean of its sprites' corners, `sort bias` a quarter unit
    /// nearer, `_rasterizer_dynamic_unlit_geometry_draw`): the mean of this
    /// part's strip corners in the view, moved by the offset toward the eye
    /// (a point, no plane). None while it has no sprite: its part's point.
    fn view_sort(&self, view: &blam_sim::render::render_view::View) -> Option<([f32; 3], crate::render::render_mesh::SortPlane)> {
        let centroid = match self.feed.sort_point(self.part, view) {
            Some(point) => point,
            None => records_centroid(&self.feed.corners(self.part, view).bytes)?,
        };
        let nearer = -self.sort_offset;
        let point = std::array::from_fn(|k| centroid[k] - view.forward[k] * nearer);
        Some((point, crate::render::render_mesh::SortPlane::default()))
    }
}

/// The mean of the strip corners of `bytes`' sprites ([`sprite_records`]:
/// six records a sprite, strip corners 0, 1, 2 then 2, 1, 3), or none.
pub fn records_centroid(bytes: &[u8]) -> Option<[f32; 3]> {
    let sprite_bytes = 6 * RECORD_FLOATS * 4;
    let sprites = bytes.len() / sprite_bytes;
    if sprites == 0 {
        return None;
    }
    let float = |at: usize| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let mut sum = [0.0f64; 3];
    for sprite in 0..sprites {
        for record in [0usize, 1, 2, 5] {
            let at = sprite * sprite_bytes + record * RECORD_FLOATS * 4;
            for (k, total) in sum.iter_mut().enumerate() {
                *total += f64::from(float(at + 4 * k));
            }
        }
    }
    let count = (sprites * 4) as f64;
    Some(sum.map(|total| (total / count) as f32))
}

/// One slot's material: whatever run the feed deals it this frame.
pub struct CeSpriteSlot {
    slot: usize,
    entry: EntryName,
    feed: Arc<CeSpriteFeed>,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl CeSpriteSlot {
    pub fn register(&self, cache: &mut ShaderCache) {
        cache.register(self.vertex.clone());
        cache.register(self.fragment.clone());
    }
}

impl MaterialPasses for CeSpriteSlot {
    fn corner_stride(&self, _: EntryName) -> Option<usize> {
        Some(RECORD_FLOATS * 4)
    }

    /// None for a slot the frame deals no run.
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        if entry != self.entry {
            return None;
        }
        let (run, _) = self.feed.run(self.slot)?;
        Some(PassRef { vertex: self.vertex.id(), fragment: Some(self.fragment.id()), layout: placeholder_layout().id(), interface: None, state: sprite_state(run.look) })
    }

    fn draw_textures(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let Some((run, _)) = self.feed.run(self.slot).filter(|_| entry == self.entry) else { return Vec::new() };
        let second = run.second.as_ref().map_or_else(|| solid(InterfaceTextureKind::D2, None), image_texture);
        vec![image_texture(&run.image), second]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let Some((run, _)) = self.feed.run(self.slot).filter(|_| entry == self.entry) else { return Vec::new() };
        sprite_block(run.look, draw.view)
    }

    fn draw_storage(&self, entry: EntryName, _draw: &DrawContext<'_>) -> Vec<StorageData> {
        match self.feed.run(self.slot).filter(|_| entry == self.entry) {
            Some((run, _)) => vec![run.records],
            None => vec![StorageData::new(Arc::from(Vec::new()))],
        }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    /// Every part sorts from the origin: this offset makes its key its run's
    /// `z_sort` (`SortKey`: `dot(forward, eye) − offset` from the origin).
    fn sort_offset(&self) -> f32 {
        self.feed.run(self.slot).map_or(0.0, |(run, eye_along)| eye_along - run.z_sort)
    }
}

/// What [`add_sprite_slots`] put in a scene.
pub struct CeSpriteSlots {
    pub feed: Arc<CeSpriteFeed>,
    pub materials: Vec<Arc<CeSpriteSlot>>,
    /// The slots' scene instance.
    pub instance: u32,
}

/// The sprite slots into `scene`: one mesh of [`SPRITE_SLOTS`] placeholder
/// parts (each [`SPRITES_PER_SLOT`] sprites of indices over one unread
/// float a vertex), each part its slot's material, answering `entry`; one
/// instance tagged `OBJECT` at the identity (the records are world space).
/// `feed` carries a scene's simulations into the next (a scene built again
/// for its flags), else a new one starts.
pub fn add_sprite_slots(scene: &mut Scene, entry: EntryName, feed: Arc<CeSpriteFeed>) -> CeSpriteSlots {
    let (vertex, fragment) = (sprite_stage("vs_sprite"), sprite_stage("fs_sprite"));
    let mut materials = Vec::with_capacity(SPRITE_SLOTS);
    let mut parts = Vec::with_capacity(SPRITE_SLOTS);
    let mut indices = Vec::with_capacity(SPRITE_SLOTS * SLOT_INDICES as usize);
    for slot in 0..SPRITE_SLOTS {
        let material = Arc::new(CeSpriteSlot { slot, entry, feed: Arc::clone(&feed), vertex: vertex.clone(), fragment: fragment.clone() });
        let id = MaterialId(scene.materials.len() as u32);
        scene.materials.push(MaterialEntry { passes: material.clone() });
        materials.push(material);
        let start = indices.len() as u32;
        indices.extend(0..SLOT_INDICES);
        parts.push(MeshPart { index_start: start, index_count: SLOT_INDICES, material: id, kind: PartKind::Transparent, sort: Some(SortPoint { position: [0.0; 3], farther: 0.0, plane: None }) });
    }
    // Sprites go wherever the effects take them: no bounds to cull by.
    let reach = 1.0e5;
    let mesh = MeshDesc {
        layout: placeholder_layout(),
        vertices: Arc::from(vec![0u8; SLOT_INDICES as usize * 4]),
        indices: Arc::from(indices),
        parts,
        streams: Vec::new(),
        bounds: Aabb { min: [-reach; 3], max: [reach; 3] },
    };
    scene.meshes.push(MeshEntry { desc: mesh });
    scene.instances.push(Instance {
        mesh: MeshId(scene.meshes.len() as u32 - 1),
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: DrawableTags::OBJECT,
        pick: PickId::NONE,
    });
    CeSpriteSlots { feed, materials, instance: scene.instances.len() as u32 - 1 }
}
