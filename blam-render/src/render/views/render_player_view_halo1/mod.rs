//! A Halo CE level composed for the level view, on the load's worker, from
//! the level and CE-E's assembly (`halo1_level_assembly`), as
//! `halo3_compose` composes Halo 3's. Owned by LV-C.
//!
//! The scene, in `render_window`'s order (MCC `0x827110`, 1-ce §1.2;
//! `games::halo_ce::structure::ce_level_frame`):
//!
//! - the sky the camera's cluster sees (pass 1), drawn by the view's own
//!   stage at the camera, scaled 1/1024, depth test off
//!   (`games::halo_ce::level_objects`);
//! - placed objects (pass 3), each model meshed once, lit by the engine's
//!   `render_lighting` for the object, their transparent parts in the
//!   shared sort;
//! - the structure: lightmaps (5), the diffuse multiply (10), the
//!   submitted transparents (14) and the fog pass (15), its transparent
//!   materials sorted from their stored `centroid`s and in their shader's
//!   slot (`draw before water`, water, the rest: 18, 21);
//! - the runtime decals by layer (9, 11, 19; `games::halo_ce::decals`);
//! - cleared to the view's atmospheric fog colour, which the level view's
//!   camera sets each frame ([`CePart::update`]), as it sets the fog every
//!   fogged pass reads.
//!
//! - detail objects (20) in the camera's cell window
//!   (`games::halo_ce::detail_objects`), FX's Halo CE weather layer for the
//!   camera's palette entry (queued with the sorted transparents, 21), and
//!   the objects' per-object fog constants under the "ComplexFog" technique
//!   (3-ce §A.2.5).
//!
//! - the reflection lightmap mask, the cube-map reflections and, with a
//!   mirror in view, the mirror reflections (13) and type-2 glass's mirror
//!   sampling;
//! - the fog screen (22, `games::halo_ce::fog_screen`) when the camera's
//!   eye is inside a planar fog with screen layers, and the lens flares
//!   (23, `games::halo_ce::flares`) of the visible sky's lights and the
//!   structure's markers, both last and both only in the main view (the
//!   game draws neither into the mirror target).
//!
//! - object shadows (7, `games::halo_ce::shadows`): per caster seen this
//!   frame, its 128² map from a mirror of its object, the blur, then the
//!   structure triangles in its box darkened; and the dynamic lights'
//!   diffuse pass (8, `games::halo_ce::dynamic_lights`): the structure
//!   triangles in each object-attached dynamic light's sphere, added; both
//!   between the lightmaps (5) and the decal layers 2–3 (9), in the main
//!   view and the mirror's (W10b); the dynamic lights' specular pass (12,
//!   `games::halo_ce::specular_lights`): the same lights' specular
//!   environments in their sphere at twice the radius, after decal layers
//!   primary and secondary, before the reflection mask (G-CE). Objects run
//!   their functions on the scene clock, draw their `modifier shader` over every part and take the two
//!   dynamic lights that reach them (`games::halo_ce::level_objects`).
//!
//! The colour-correction blit (`_rasterizer_windows_end` MCC `0x83F9B0`,
//! 1-ce §7) is the identity unless `scenario.flags` sets `color correction`,
//! which no kit scenario does: it is left out, and a level that sets it is
//! noted. A mirror in view renders the frame again from the mirrored camera
//! into the mirror target, sampled by `dynamic mirror` environments' pass
//! 13. The sun glow follows the flares (`rasterizer_lens_flares_draw` →
//! `sub_850360`, `games::halo_ce::sun_glow`: per `sun` flare drawn, its
//! mask against the depth, the copies into the 64² targets 6 and 7, four
//! blurs and sixteen quads added), and an animated sky's overlays run on
//! the scene clock (`games::halo_ce::sky_animation`) (G-CE2). Not composed
//! yet: attachments other than lights (effects and particle systems come
//! through W11's effect scenery).

pub mod level_view;
pub use level_view::*;

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly;
use blam_sim::scenario::scenario_zone_state::Level;

use crate::render::render_structure::InstanceOrigin;
use crate::render::render_structure::LevelScene;
use crate::render::render_structure::MeshOrigin;
use crate::render::render_structure::Timings;
use crate::render::render_structure::build_level_scene;
use blam_sim::render::render_view::View;
use crate::render::views::render_player_view::LevelSource;
use crate::effects::decals_halo1::PlacedDecals;
use crate::effects::decals_halo1::ce_place_decals;
use crate::render::render_objects_halo1::CeLevelObjects;
use crate::render::render_objects_halo1::CeObjectBuilder;
use crate::render::render_objects_halo1::ce_place_level_objects;
use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render::render_structure_halo1::CeLevelPart;
use crate::render::render_structure_halo1::CeStructureBuilder;
use crate::render::render_structure_halo1::ce_bsp_structure;
use crate::render::render_structure_halo1::ce_level_frame;
use crate::render::render_structure_halo1::ce_sky_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::render_methods::render_method_submit::skinned_layout;
use crate::render_methods::render_method_submit_halo1::materials::DECAL;
use crate::render_methods::render_method_submit_halo1::materials::OPAQUE;
use crate::render_methods::render_method_submit_halo1::materials::TRANSPARENT;
use crate::render::render_structure_halo1::DIFFUSE;
use crate::render::render_structure_halo1::IMMEDIATE;
use crate::render::render_structure_halo1::LIGHTMAP;
use crate::render::render_structure_halo1::MIRROR_GLASS;
use crate::render::render_structure_halo1::TRANSPARENT_WATER;
use crate::render::render_structure_halo1::structure_layout;
use crate::rasterizer::ShaderId;
use crate::rasterizer::VertexLayoutId;
use crate::render::render_debug_structure::material_colour;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::StorageData;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_stages::FrameDesc;
use crate::render::render_plain::PlainMaterial;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::StageDesc;
use blam_sim::render::render_view::{Mat4, look_along};
use blam_sim::math::bounds::normalize;
use crate::render::render_structure_halo1::CeStructureMaterial;
use crate::render::render_structure_halo1::MIRROR_COLOR;
use crate::render::render_structure_halo1::MIRROR_DEPTH;
use crate::render::render_structure_halo1::ce_mirror_glass_stage;
use crate::render::render_structure_halo1::ce_mirror_reflection_stage;
use crate::render::render_structure_halo1::mirror_targets;
use blam_sim::scenario::scenario_level_assembly_halo1::halo1_render_camera_mirror;
use crate::effects::effects::particle_stage;
use crate::effects::weather_particle_systems_halo1::CeWeatherLayer;
use crate::structures::structure_detail_objects_halo1::level::CeDetailObjects;
use crate::structures::structure_detail_objects_halo1::level::ce_detail_stage;
use crate::structures::structure_detail_objects_halo1::level::ce_place_detail_objects;
use crate::render::views::render_player_view_halo1::level_view::CeViewValues;
use crate::render::render_lens_flares_halo1::CeFlares;
use crate::render::render_lens_flares_halo1::ce_flare_stage;
use crate::render::render_lens_flares_halo1::ce_place_flares;
use blam_sim::visibility::visibility_portal_traversal_halo1::visible_mirror;
use crate::render::render_fog_halo1::PlacedFogScreen;
use crate::render::render_fog_halo1::ce_fog_screen_stage;
use crate::render::render_fog_halo1::ce_place_fog_screen;
use crate::render::render_lights_halo1::CeLightReceivers;
use crate::render::render_lights_halo1::LIGHT_DIFFUSE;
use crate::render::render_lights_halo1::LIGHT_RECEIVER;
use crate::render::render_lights_halo1::ce_place_light_receivers;
use crate::render::render_lightmap_shadows_halo1::CeShadows;
use crate::render::render_lightmap_shadows_halo1::casts_in;
use crate::render::render_lightmap_shadows_halo1::ce_place_shadows;
use crate::render::render_lightmap_shadows_halo1::ce_shadow_stages;
use crate::render::render_lights_halo1::specular::CeSpecularReceivers;
use crate::render::render_lights_halo1::specular::LIGHT_SPECULAR;
use crate::render::render_lights_halo1::specular::ce_place_specular_receivers;
use crate::render::render_sun_glow_halo1::CeSunGlow;
use crate::render::render_sun_glow_halo1::ce_place_sun_glow;
use crate::render::render_sun_glow_halo1::ce_sun_glow_stages;
use crate::render::render_visibility::VisibleSet;
use blam_sim::tag_files::tag_loader::TagReader;
use blam_sim::structures::structure_bsp_constants::ClusterReference;

/// The pick kind of a decal batch's instances.
pub const DECAL_PICK_KIND: u8 = 8;

/// Layer names, by `InstanceOrigin::Layer::layer`.
pub const CE_LAYERS: [&str; 10] =
    ["objects and skies", "decals", "weather", "detail objects", "fog screen", "lens flares", "effect scenery", "object shadows", "dynamic lights", "specular lights"];

/// What the Halo CE frame adds to a level's scene.
pub struct CePart {
    /// The per-view state every fogged material and the frame read.
    pub view: Arc<CeLevelView>,
    /// Built environments (each with lightmap, diffuse and fog passes).
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub environments: usize,
    /// Transparent structure pass materials.
    #[allow(dead_code)]
    pub transparent_passes: usize,
    /// Structure instances (`0..structure_instances` of the scene).
    #[allow(dead_code)]
    pub structure_instances: u32,
    pub objects: CeLevelObjects,
    #[allow(dead_code)]
    pub decals: PlacedDecals,
    pub details: CeDetailObjects,
    /// One weather layer per (BSP slot, weather palette entry) with a
    /// system, each with its own population (FX's `CeWeatherLayer`).
    pub weather: Vec<CeWeatherLayer>,
    /// Effect scenery's particle parts (W11), drawn by their own stage.
    pub effect_scenery: Vec<(u32, f32)>,
    /// Their sets, run on the level clock (`debug_frame::advance_level`).
    pub effect_scenery_feed: Option<Arc<crate::effects::effect_scenery_halo1::CeSceneryFeed>>,
    /// The fog screen's material and quad (pass 22); `None` without a kit.
    pub fog_screen: Option<PlacedFogScreen>,
    /// The sky lights' and structure markers' lens flares (pass 23).
    pub flares: CeFlares,
    /// The `sun` flares' glows, drawn after the flares (`sub_850360`).
    pub sun_glow: CeSunGlow,
    /// The object shadows' casters (pass 7).
    pub shadows: CeShadows,
    /// The dynamic lights' structure receivers (pass 8).
    pub lights: CeLightReceivers,
    /// The dynamic lights' specular receivers (pass 12).
    pub specular: CeSpecularReceivers,
    /// The scene's instance count (a mirror view draws every one).
    pub instance_count: u32,
    /// The opaque environments as built (the mirror gate's probes read
    /// their passes).
    #[allow(dead_code)]
    pub structure_materials: Vec<Arc<CeStructureMaterial>>,
    /// What was left out, and why.
    #[allow(dead_code)]
    pub notes: Vec<String>,
    /// Wall time per step.
    pub timings: Vec<(&'static str, std::time::Duration)>,
}

impl CePart {
    /// The level frame of the last view: cleared to its atmospheric fog
    /// colour, with the sky stage when the camera's cluster sees a sky that
    /// built.
    pub fn frame(&self) -> FrameDesc {
        let mut frame = ce_level_frame(self.view.clear_color());
        let Some(values) = self.view.values() else { return frame };
        if let Some(sky) = self.view.visible_sky()
            && let Some((_, instances)) = self.objects.skies.iter().find(|(index, _)| *index == sky)
        {
            frame.stages.insert(1, ce_sky_stage(values.view, instances));
        }
        // Detail objects (pass 20): after decal layer water, before the
        // other transparents; the cells around the camera.
        let cells = self.details.visible(values.view.position);
        if !cells.is_empty() {
            let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap_or(frame.stages.len());
            frame.stages.insert(at, ce_detail_stage(values.view, cells));
        }
        // Weather: the game queues its sprites (`build_sprite`) into the
        // sorted transparents (pass 21, 3-ce §D.1), where, around the
        // camera, they sort among the nearest; FX's particle stage draws
        // them as a stage of their own, right after the sorted
        // transparents.
        if let Some(layer) = self.weather_for(&values) {
            let mut stage = particle_stage(TargetRef::Ldr, TargetRef::Depth);
            stage.name = "weather";
            stage.view = Some(Arc::new(StageView { view: values.view, visible: Some(VisibleSet { instances: layer.instances(), objects: Vec::new() }), viewport: None }));
            let at = frame.stages.iter().position(|s| s.name == "transparents").map_or(frame.stages.len(), |t| t + 1);
            frame.stages.insert(at, stage);
        }
        // Effect scenery (W11): its sprites sort among the transparents (pass
        // 21), drawn as a stage of their own right after them, as the
        // weather is; its own visible set (the weather's parts carry the
        // particle tag too).
        if !self.effect_scenery.is_empty() {
            let mut stage = particle_stage(TargetRef::Ldr, TargetRef::Depth);
            stage.name = "effect scenery";
            stage.view = Some(Arc::new(StageView { view: values.view, visible: Some(VisibleSet { instances: self.effect_scenery.clone(), objects: Vec::new() }), viewport: None }));
            let at = frame.stages.iter().position(|s| s.name == "transparents").map_or(frame.stages.len(), |t| t + 1);
            frame.stages.insert(at, stage);
        }
        // Object shadows (7) and the dynamic lights' diffuse pass (8), after
        // the structure's lightmaps: per caster seen this frame its map, the
        // blur and its receivers; then every light's receivers, added.
        let mut lit = Vec::new();
        if let Some(blur) = &self.shadows.blur {
            let rendered = self.view.rendered_objects();
            for caster in self.shadows.casters.iter().filter(|caster| casts_in(caster, &values.view, rendered.as_deref())) {
                lit.extend(ce_shadow_stages(caster, &values.view, blur));
            }
            if !lit.is_empty() {
                frame.shaders.push(blur.clone());
            }
        }
        if !self.lights.instances.is_empty() {
            lit.push(ce_light_stage(values.view, &self.lights.instances));
        }
        if !lit.is_empty() {
            let at = frame.stages.iter().position(|s| s.name == "structure lightmaps").map_or(frame.stages.len(), |t| t + 1);
            for (k, stage) in lit.into_iter().enumerate() {
                frame.stages.insert(at + k, stage);
            }
        }
        // The dynamic lights' specular pass (12): after the diffuse texture
        // (10) and decal layers primary and secondary (11), whose alpha it
        // blends by, before the reflections (13) and their mask.
        if !self.specular.instances.is_empty() {
            let at = frame.stages.iter().position(|s| s.name == "reflection mask").unwrap_or(frame.stages.len());
            frame.stages.insert(at, ce_specular_stage(values.view, &self.specular.instances));
        }
        // A mirror in view (`render_player_frame` MCC `0x826C30`, 3-ce
        // §D.5): the whole frame first from the mirrored camera into the
        // mirror target pair (no weather, no frame copy, no mirror pass of
        // its own), then the reflection pass in the main view after decal
        // layers primary and secondary.
        if let Some(plane) = visible_mirror(&self.view.assembly, &values.view) {
            let mirrored = mirror_view(&values.view, plane);
            let all = VisibleSet { instances: (0..self.instance_count).map(|i| (i, 1.0)).collect(), objects: Vec::new() };
            let mirror_stages: Vec<StageDesc> = frame
                .stages
                .iter()
                .filter(|stage| !matches!(stage.kind, StageKind::Copy { .. }) && stage.name != "weather")
                .map(|stage| {
                    let mut copy = stage.clone();
                    copy.name = "mirror view";
                    // A stage drawing only into targets of its own (the
                    // shadow map and its blur) keeps its view and targets:
                    // the mirrored camera's receivers read that map.
                    let main_view = copy.targets.color.contains(&TargetRef::Ldr) || copy.targets.depth == Some(TargetRef::Depth);
                    if !main_view {
                        return copy;
                    }
                    copy.targets.color = copy.targets.color.iter().map(|&t| if t == TargetRef::Ldr { MIRROR_COLOR } else { t }).collect();
                    if copy.targets.depth == Some(TargetRef::Depth) {
                        copy.targets.depth = Some(MIRROR_DEPTH);
                    }
                    let visible = stage.view.as_ref().and_then(|v| v.visible.clone()).unwrap_or_else(|| all.clone());
                    copy.view = Some(Arc::new(StageView { view: mirrored, visible: Some(visible), viewport: None }));
                    copy
                })
                .collect();
            frame.targets.extend(mirror_targets());
            // Pass 13: the mirror reflection before the cube-map one.
            let at = frame.stages.iter().position(|s| s.name == "reflections").unwrap_or(frame.stages.len());
            frame.stages.insert(at, ce_mirror_reflection_stage());
            let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap_or(frame.stages.len());
            frame.stages.insert(at, ce_mirror_glass_stage());
            let main = std::mem::take(&mut frame.stages);
            frame.stages = mirror_stages.into_iter().chain(main).collect();
        }
        // The fog screen (22) and the lens flares (23), last, in the main
        // view only (`render_target == 1`).
        if let Some(fog_screen) = &self.fog_screen
            && fog_screen.material.active(&values.view)
        {
            frame.stages.push(ce_fog_screen_stage(values.view, fog_screen.instance));
        }
        let flares = self.flares.visible(&values.view, self.view.visible_sky());
        if !flares.is_empty() {
            // The sun glows, last (`rasterizer_lens_flares_draw` draws them
            // after every flare), one chain a sun drawn.
            let suns = self.sun_glow.visible(&values.view, &flares);
            frame.stages.push(ce_flare_stage(values.view, flares));
            for sun in &suns {
                frame.stages.extend(ce_sun_glow_stages(sun, &values.view));
            }
        }
        frame
    }

    /// The weather layer of the camera's cluster and place: the palette
    /// entry its fog region or cluster names (`weather_palette_for_view`).
    fn weather_for(&self, values: &CeViewValues) -> Option<&CeWeatherLayer> {
        let cluster = values.cluster?;
        let (palette, _under_water) = self.view.assembly.weather_palette_for_view(cluster, values.view.position);
        let slot = self.view.assembly.bsps.iter().position(|bsp| bsp.index == cluster.bsp)?;
        let wanted = (slot, palette?);
        self.weather.iter().find(|layer| layer.palette == Some(wanted))
    }

    /// The camera of this frame (the level view calls it each frame).
    pub fn update(&self, level: &Level, view: &View) {
        self.view.update(level, view);
    }
}

/// The dynamic lights' diffuse stage (pass 8): every light's receivers from
/// `view`, each through its (light, environment) material, added.
pub fn ce_light_stage(view: View, instances: &[u32]) -> StageDesc {
    use crate::render::render_stages::DrawOrder;
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::TargetSet;
    StageDesc {
        name: "dynamic lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: LIGHT_RECEIVER, pass: PassFilter::All },
        entry: LIGHT_DIFFUSE,
        order: DrawOrder::StateSorted,
        view: Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances: instances.iter().map(|&i| (i, 1.0)).collect(), objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// The dynamic lights' specular stage (pass 12): every light's specular
/// receivers from `view`, each through its (light, environment) material.
pub fn ce_specular_stage(view: View, instances: &[u32]) -> StageDesc {
    use crate::render::render_stages::DrawOrder;
    use crate::render::render_stages::PassFilter;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::TargetSet;
    StageDesc {
        name: "specular lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: LIGHT_RECEIVER, pass: PassFilter::All },
        entry: LIGHT_SPECULAR,
        order: DrawOrder::StateSorted,
        view: Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances: instances.iter().map(|&i| (i, 1.0)).collect(), objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// The game entries a CE level's materials answer, in the order a
/// material's vertex layout is looked up by.
const GAME_ENTRIES: [EntryName; 8] = [LIGHTMAP, DIFFUSE, OPAQUE, DECAL, TRANSPARENT, IMMEDIATE, TRANSPARENT_WATER, MIRROR_GLASS];

/// The layout of the meshes `material` draws, from its first game entry,
/// when that layout feeds the plain stage (position, normal and uv at
/// locations 0, 1 and 2).
fn game_layout(material: &dyn MaterialPasses) -> Option<VertexLayoutId> {
    let layout = GAME_ENTRIES.iter().find_map(|&entry| material.pass(entry, VertexKind::World))?.layout;
    [structure_layout().id(), skinned_layout().id()].contains(&layout).then_some(layout)
}

/// A CE material that also answers the debug colourings' plain entries
/// (as Reach's `StructureMaterial` and Halo 3's level materials do), drawn
/// on its own meshes' vertices.
struct CeDebugEntries {
    inner: Arc<dyn MaterialPasses>,
    plain: PlainMaterial,
    layout: VertexLayoutId,
}

fn is_plain(entry: EntryName) -> bool {
    entry.0.starts_with("plain_")
}

impl MaterialPasses for CeDebugEntries {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        if is_plain(entry) {
            return self.plain.pass(entry, vertex).map(|pass| PassRef { layout: self.layout, ..pass });
        }
        self.inner.pass(entry, vertex)
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if is_plain(entry) { self.plain.textures(entry) } else { self.inner.textures(entry) }
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        if is_plain(entry) { self.plain.uniforms(entry) } else { self.inner.uniforms(entry) }
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        is_plain(entry) || self.inner.merges_instances(entry)
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        if is_plain(entry) { None } else { self.inner.draw_block(entry, draw) }
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.inner.stage(id).or_else(|| self.plain.stage(id))
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if is_plain(entry) { self.plain.textures(entry) } else { self.inner.draw_textures(entry, draw) }
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if is_plain(entry) { self.plain.uniforms(entry) } else { self.inner.draw_uniforms(entry, draw) }
    }

    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        if is_plain(entry) { Vec::new() } else { self.inner.draw_storage(entry, draw) }
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        if is_plain(entry) { None } else { self.inner.blend_constant(entry) }
    }

    fn pose(&self, scene: &crate::render::render_scene::Scene, instance: u32) -> Option<Arc<Vec<[f32; 4]>>> {
        self.inner.pose(scene, instance)
    }

    fn sort_layer(&self) -> SortLayer {
        self.inner.sort_layer()
    }

    fn sort_offset(&self) -> f32 {
        self.inner.sort_offset()
    }
}

/// The mirrored camera of `view` in `plane` (`render_camera_mirror` MCC
/// `0x829370`, CE-E's `halo1_render_camera_mirror`: up negated, so the
/// image is stored upside down and the reflection pass's screen lookup
/// undoes it), clipped at the mirror's plane by an oblique near plane, as
/// `render_camera_build_frustum` (MCC `0x827C90`) does with `z_near` 0.
pub fn mirror_view(view: &View, plane: [f32; 4]) -> View {
    let m = view.view;
    let up = [m[0][1], m[1][1], m[2][1]];
    let mirror = halo1_render_camera_mirror(view.position, view.forward, up, plane);
    // Keep the side the real camera is on.
    let n = [plane[0], plane[1], plane[2]];
    let side = if n[0] * view.position[0] + n[1] * view.position[1] + n[2] * view.position[2] - plane[3] >= 0.0 { 1.0 } else { -1.0 };
    let keep = plane.map(|c| c * side);
    let looked = look_along(mirror.position, mirror.forward, mirror.up);
    View { position: mirror.position, view: looked, projection: oblique(&view.projection, &looked, keep), size: view.size, forward: normalize(mirror.forward), depth: view.depth }
}

/// `projection` with its depth row replaced so that, under reversed depth
/// (clip `0 ≤ z ≤ w`), a point behind `plane` (`n·p − d < 0`, world space)
/// is nearer than near (`z > w`) and clipped: `z' = w − (n·p − d)`, the
/// plane carried into `view`'s space. In front of it depth falls from 1 at
/// the plane toward `1 − n·forward` far away (|n| = 1), monotonic along
/// every ray.
pub fn oblique(projection: &Mat4, view: &Mat4, plane: [f32; 4]) -> Mat4 {
    let n = [plane[0], plane[1], plane[2]];
    let turned: [f32; 3] = std::array::from_fn(|r| view[0][r] * n[0] + view[1][r] * n[1] + view[2][r] * n[2]);
    let t = [view[3][0], view[3][1], view[3][2]];
    let c = [turned[0], turned[1], turned[2], -(turned[0] * t[0] + turned[1] * t[1] + turned[2] * t[2]) - plane[3]];
    let mut out = *projection;
    for (column, value) in c.iter().enumerate() {
        out[column][2] = projection[column][3] - value;
    }
    out
}

/// One weather layer per (BSP slot, palette entry) that some cluster's
/// centre names and that has a system, built at that centre (the
/// population fills a box around the camera and is drawn around each
/// view's eye; its height fade takes the building centre's height).
fn build_weather(assembly: &Halo1LevelAssembly, reader: &TagReader, part: &mut CeLevelPart, structure_instances: u32, notes: &mut Vec<String>, fog: &Arc<CeLevelView>) -> Vec<CeWeatherLayer> {
    let mut tried: std::collections::HashSet<(usize, u16)> = std::collections::HashSet::new();
    let mut places: Vec<(ClusterReference, [f32; 3])> = Vec::new();
    for index in 0..structure_instances as usize {
        let (bsp, cluster) = part.clusters[index];
        let instance = &part.scene.instances[index];
        let center = part.scene.meshes[instance.mesh.0 as usize].desc.bounds.center();
        let reference = ClusterReference { bsp, cluster };
        let Some(slot) = assembly.bsps.iter().position(|b| b.index == bsp) else { continue };
        let (Some(palette), _) = assembly.weather_palette_for_view(reference, center) else { continue };
        let has_system = assembly.bsps[slot].weather_systems.get(usize::from(palette)).copied().flatten().is_some();
        if has_system && tried.insert((slot, palette)) {
            places.push((reference, center));
        }
    }
    let mut layers = Vec::new();
    for (reference, center) in places {
        let layer = CeWeatherLayer::build(reader, assembly, reference, center, WEATHER_SEED, &mut part.scene, Some(Arc::clone(fog)));
        if layer.palette.is_some() && layer.feed.is_some() {
            layers.push(layer);
        } else {
            notes.extend(layer.notes.iter().cloned());
        }
    }
    layers
}

/// The seed of the weather's still population (one deterministic moment).
pub const WEATHER_SEED: u32 = 1;

/// `level`'s scene with Halo CE's game frame, from CE-E's `assembly` and
/// the kit at `source` (module doc). Without a kit root (a packed map) the
/// structure cannot translate its shaders: the scene is then empty and
/// says why.
pub fn build_halo1_level_scene(level: &Level, source: &LevelSource, assembly: Halo1LevelAssembly) -> LevelScene {
    build_halo1_level_scene_with(level, source, assembly, CeComposeOptions::default())
}

/// The level's one warning for its materials drawn plainly (each has its
/// note): how many, and why the first was.
pub fn plain_warning(notes: &[String]) -> Option<String> {
    let mut plain = notes.iter().filter_map(|note| note.strip_suffix(crate::render_methods::render_method_submit_halo1::plain_fallback::DRAWN_PLAINLY));
    let first = plain.next()?;
    Some(format!(
        "{} Halo CE materials are drawn plainly, without Game Shaders: their passes could not be made (the first, {first}). \
         Game Shaders read the kit's shaders\\fx from the editing kit's root folder.",
        plain.count() + 1
    ))
}

/// The game state a CE level is composed in beyond what the scenario places.
#[derive(Debug, Clone, Copy, Default)]
pub struct CeComposeOptions {
    /// Units' integrated lights switched on (`CeObjectBuilder::integrated_lights_on`);
    /// off, as a level starts, by default.
    pub integrated_lights_on: bool,
}

/// [`build_halo1_level_scene`] in the state `options` names.
pub fn build_halo1_level_scene_with(level: &Level, source: &LevelSource, assembly: Halo1LevelAssembly, options: CeComposeOptions) -> LevelScene {
    let mut timings = Timings::start();
    let assembly = Arc::new(assembly);
    let view = Arc::new(CeLevelView::new(Arc::clone(&assembly)));
    let tag_source = source.tag_source();
    let mut notes: Vec<String> = assembly.warnings.clone();
    let mut part = CeLevelPart::new();
    let mut objects = CeLevelObjects::default();
    let mut decals = PlacedDecals::default();
    let mut details = CeDetailObjects::default();
    let mut weather: Vec<CeWeatherLayer> = Vec::new();
    let mut weather_instances = 0u32..0;
    let mut fog_screen = None;
    let mut effect_scenery: Vec<(u32, f32)> = Vec::new();
    let mut effect_scenery_feed = None;
    let mut effect_instances = 0u32..0;
    let mut fog_screen_instances = 0u32..0;
    let mut flares = CeFlares::default();
    let mut sun_glow = CeSunGlow::default();
    let mut shadows = CeShadows::default();
    let mut lights = CeLightReceivers::default();
    let mut specular = CeSpecularReceivers::default();
    let mut specular_instances = 0u32..0;
    let mut shadow_instances = 0u32..0;
    let mut light_instances = 0u32..0;
    let mut structure_instances = 0;
    match CeStructureBuilder::with_reader(source.reader()) {
        None => notes.push("the structure's passes read the kit's shader source, and this source has no kit".to_owned()),
        Some(builder) => {
            let mut builder = builder.with_fog(Arc::clone(&view));
            for bsp in &level.bsps {
                let materials = assembly.bsp(bsp.index).map(|b| b.materials.as_slice());
                ce_bsp_structure(&mut builder, bsp.index, &bsp.structure, &bsp.geometry, bsp.lightmap.as_ref(), materials, &mut part);
            }
            structure_instances = part.scene.instances.len() as u32;
            timings.step("ce structure (lightmap, diffuse, fog, transparents)");
            let mut provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
            let mut object_builder = CeObjectBuilder::in_kit(&tag_source, source.kit_root.clone());
            object_builder.fog = Some(Arc::clone(&view));
            object_builder.integrated_lights_on = options.integrated_lights_on;
            objects = ce_place_level_objects(level, &assembly, &mut object_builder, &mut provider, &mut part.scene);
            timings.step("ce objects and skies");
            // Effect scenery's sets run to the still first (CE-FX-AUDIT): the
            // lights their effects hold join the dynamic lights, and the
            // decals they made (`decal` parts) join the structure's.
            let mut loader = crate::effects::effect_scenery::EffectSceneryLoader::new(&tag_source, source.game).with_kit_root(source.kit_root.clone());
            let sets = loader.ce_sets(level, blam_sim::game::game_time::STILL_TIME, Some(&assembly));
            let effect_light_slots;
            // The clusters the effects' decals land in (copies run on).
            let mut decal_cells = crate::effects::effect_scenery_halo1::ce_probe_decal_cells(&sets);
            {
                let reader = source.reader();
                let mut looks = blam_sim::objects::lights_halo1::dynamic_light::CeLightLooks::default();
                let effect_lights = crate::effects::effect_scenery_halo1::ce_effect_lights(&sets, &reader, &mut looks);
                notes.push(format!("effect lights: {} places on the level clock", effect_lights.lights.len()));
                objects.lights.extend(effect_lights.lights.into_iter().map(Arc::new));
                effect_light_slots = effect_lights.slots;
            }
            timings.step("ce effect scenery sets");
            // Object shadows' mirrors and receivers, then the dynamic lights'
            // receivers (W10b).
            let first_shadow = part.scene.instances.len() as u32;
            shadows = ce_place_shadows(&mut builder, &mut part.scene, structure_instances, std::mem::take(&mut objects.casters));
            shadow_instances = first_shadow..part.scene.instances.len() as u32;
            let first_light = part.scene.instances.len() as u32;
            lights = ce_place_light_receivers(&mut builder, &mut part.scene, &part.structure_ids, &part.structure, structure_instances, &objects.lights);
            light_instances = first_light..part.scene.instances.len() as u32;
            let first_specular = part.scene.instances.len() as u32;
            specular = ce_place_specular_receivers(&mut builder, &mut part.scene, &part.structure_ids, &part.structure, structure_instances, &objects.lights);
            specular_instances = first_specular..part.scene.instances.len() as u32;
            timings.step("ce object shadows and dynamic lights");
            // The effects' own decals stand on the level clock (the effect
            // scenery's live decals, placed with it below).
            decals = ce_place_decals(&mut builder, &assembly.decals.meshes, &mut part.scene, |i| PickId::new(DECAL_PICK_KIND, i));
            timings.step("ce decals");
            details = ce_place_detail_objects(&mut builder, &assembly, &mut part.scene);
            timings.step("ce detail objects");
            let first_weather = part.scene.instances.len() as u32;
            let reader = source.reader();
            weather = build_weather(&assembly, &reader, &mut part, structure_instances, &mut notes, &view);
            weather_instances = first_weather..part.scene.instances.len() as u32;
            timings.step("ce weather");
            // Effect scenery (W11): every created object's attached effects
            // and particle systems that start at rest, run to the still by
            // the GL preview's CE simulations, then on the level clock
            // (`effect_scenery_feed`, `debug_frame::advance_level`).
            let first_effects = part.scene.instances.len() as u32;
            notes.extend(loader.notes.iter().map(|n| format!("effect scenery: {n}")));
            let start = crate::render::render_structure::starting_camera(&part.scene).view([1280, 720]);
            let layer = crate::effects::effect_scenery_halo1::CeSceneryLayer::attach(sets, &mut part.scene, &start, Some(Arc::clone(&view)));
            notes.extend(layer.notes.iter().map(|n| format!("effect scenery: {n}")));
            notes.push(format!("effect scenery: {:?}", layer.counts));
            effect_scenery = layer.instances();
            if let Some(feed) = &layer.feed {
                feed.set_light_slots(effect_light_slots);
                // Their decals, made as they run: a storage-fed batch per key.
                if let (Some(inputs), Some(cache)) = (&loader.decal_inputs, &loader.decal_cache) {
                    use crate::effects::decals_halo1::live::CeLiveDecals;
                    use crate::effects::decals_halo1::live::ce_place_live_decals;
                    use crate::effects::decals_halo1::live::live_decal_keys;
                    let live = Arc::new(CeLiveDecals::new(live_decal_keys(inputs), std::mem::take(&mut decal_cells), Arc::clone(cache)));
                    let bounds = part.scene.bounds;
                    let placed = ce_place_live_decals(&mut builder, &live, &mut part.scene, bounds, |_| PickId::NONE);
                    feed.set_decals(Arc::clone(&live));
                    let (standing, gone, unkeyed) = live.counts();
                    notes.push(format!("effect decals: {} batches on the level clock; at the still {standing} standing, {gone} gone, {unkeyed} with no batch", placed.len()));
                    notes.extend(inputs.warnings.iter().map(|w| format!("effect decals: {w}")));
                }
            }
            effect_scenery_feed.clone_from(&layer.feed);
            effect_instances = first_effects..part.scene.instances.len() as u32;
            timings.step("ce effect scenery");
            let placed = ce_place_fog_screen(&reader, Arc::clone(&view), &mut part.scene, &mut notes);
            fog_screen_instances = placed.instance..placed.instance + 1;
            fog_screen = Some(placed);
            flares = ce_place_flares(&reader, &assembly, std::mem::take(&mut objects.light_flares), &mut part.scene);
            if let Some(table) = &flares.table {
                sun_glow = ce_place_sun_glow(&reader, table, &mut part.scene);
            }
            timings.step("ce fog screen, lens flares and sun glow");
            notes.append(&mut builder.notes);
        }
    }
    notes.extend(objects.notes.iter().cloned());
    notes.extend(decals.notes.iter().cloned());
    notes.extend(details.notes.iter().cloned());
    notes.extend(weather.iter().flat_map(|layer| layer.notes.iter().cloned()));
    notes.extend(flares.notes.iter().cloned());
    notes.extend(sun_glow.notes.iter().cloned());
    notes.push(format!("sun glow: {} sun flares", sun_glow.table.as_ref().map_or(0, |t| t.entries.len())));
    notes.extend(objects.sky_animations.iter().map(|(sky, animation)| format!("sky {sky}: {} animation overlays run on the scene clock", animation.tracks())));
    notes.extend(shadows.notes.iter().cloned());
    notes.extend(lights.notes.iter().cloned());
    notes.extend(specular.notes.iter().cloned());
    notes.push(format!(
        "specular lights: {} of {} lights reach a specular environment ({} spot), {} triangles",
        specular.per_light.iter().filter(|instances| !instances.is_empty()).count(),
        specular.per_light.len(),
        specular.spots,
        specular.triangles.iter().sum::<usize>()
    ));
    notes.push(format!(
        "objects: {} with functions, {} under a modifier shader, {} dynamic lights ({} reach structure, {} triangles), {} shadow casters (object, triangles: {:?})",
        objects.values.iter().filter(|v| v.object_functions.is_some()).count(),
        objects.modified,
        objects.lights.len(),
        lights.per_light.iter().filter(|instances| !instances.is_empty()).count(),
        lights.triangles.iter().sum::<usize>(),
        shadows.casters.len(),
        shadows.casters.iter().take(8).map(|c| (c.object, c.triangles)).collect::<Vec<_>>()
    ));
    if assembly.color_correction {
        notes.push("scenario flag `color correction (ntsc->srgb)` is set: the colour-correction blit is not composed".to_owned());
    }

    // Where each mesh and instance came from: structure first (cluster
    // meshes), then the layers ([`CE_LAYERS`]) by their instance ranges;
    // a layer mesh is named by the layer of the instances that place it.
    let layer_of = |index: u32| -> u16 {
        if decals.instances.contains(&index) {
            1
        } else if weather_instances.contains(&index) {
            2
        } else if details.instances.contains(&index) {
            3
        } else if fog_screen_instances.contains(&index) {
            4
        } else if flares.instances.contains(&index) || sun_glow.instances.contains(&index) {
            5
        } else if effect_instances.contains(&index) {
            6
        } else if shadow_instances.contains(&index) {
            7
        } else if light_instances.contains(&index) {
            8
        } else if specular_instances.contains(&index) {
            9
        } else {
            0
        }
    };
    let structure_meshes = part.meshes.len();
    let mut mesh_layer: HashMap<u32, u16> = HashMap::new();
    for (index, instance) in part.scene.instances.iter().enumerate().skip(structure_instances as usize) {
        mesh_layer.entry(instance.mesh.0).or_insert_with(|| layer_of(index as u32));
    }
    let mut layer_counts = [0u16; CE_LAYERS.len()];
    let mut meshes: Vec<MeshOrigin> = part.meshes.iter().map(|&(bsp, mesh)| MeshOrigin { bsp, mesh, layer: None }).collect();
    for index in structure_meshes..part.scene.meshes.len() {
        let layer = mesh_layer.get(&(index as u32)).copied().unwrap_or(0);
        meshes.push(MeshOrigin { bsp: 0, mesh: layer_counts[usize::from(layer)], layer: Some(layer) });
        layer_counts[usize::from(layer)] += 1;
    }
    let mut origins = Vec::with_capacity(part.scene.instances.len());
    for (index, instance) in part.scene.instances.iter().enumerate() {
        let index = index as u32;
        origins.push(if index < structure_instances {
            let (bsp, cluster) = part.clusters[index as usize];
            InstanceOrigin::Cluster { bsp, cluster }
        } else {
            InstanceOrigin::Layer { layer: layer_of(index), pick: instance.pick }
        });
    }
    let environments = part.structure.len();
    let transparent_passes = part.transparent.len();
    // The debug colourings on the game's own vertices: every material whose
    // mesh feeds the plain stage's locations (structure and object records:
    // position 0, normal 1, base uv 2) answers the plain entries too, with
    // its index's flat colour. Decal batches (no normal) answer none.
    // The sky's materials stay out: placed per view, its mesh at the
    // identity would fill the debug picture.
    let sky_materials: std::collections::HashSet<u32> = objects
        .skies
        .iter()
        .flat_map(|(_, instances)| instances.iter())
        .filter_map(|&i| part.scene.instances.get(i as usize))
        .flat_map(|instance| part.scene.meshes[instance.mesh.0 as usize].desc.parts.iter().map(|p| p.material.0))
        .collect();
    for (index, entry) in part.scene.materials.iter_mut().enumerate() {
        if sky_materials.contains(&(index as u32)) {
            continue;
        }
        if let Some(layout) = game_layout(entry.passes.as_ref()) {
            let plain = PlainMaterial::new(material_colour(index as u32));
            entry.passes = Arc::new(CeDebugEntries { inner: Arc::clone(&entry.passes), plain, layout });
        }
    }
    timings.step("ce scene origins");
    let ce = CePart {
        view,
        environments,
        transparent_passes,
        structure_instances,
        objects,
        decals,
        details,
        weather,
        effect_scenery,
        effect_scenery_feed,
        fog_screen,
        flares,
        sun_glow,
        shadows,
        lights,
        specular,
        instance_count: part.scene.instances.len() as u32,
        structure_materials: part.structure.clone(),
        notes,
        timings: timings.done(),
    };
    let buckets = shared_surface_buckets(&part.scene, structure_instances, &part.also_listed);
    // `build_level_scene`'s cluster counts stay; its plain scene is
    // replaced (Halo CE has no instanced geometry: its buckets list the
    // structure's shared surfaces).
    let mut out = build_level_scene(level);
    out.scene = part.scene;
    out.meshes = meshes;
    out.origins = origins;
    out.material_base = level.bsps.iter().map(|bsp| (bsp.index, 0)).collect();
    out.bucket_instances = buckets;
    out.ce = Some(ce);
    out
}

/// The walk's per-cluster lists for the structure's shared surfaces: each
/// instance of `also_listed` (a structure instance holding surfaces several
/// clusters name) under each of its other clusters, and with it every later
/// instance drawn from its vertex bytes (its light and shadow receivers,
/// `receivers::place`), so a visible cluster that names the surfaces draws
/// them, and the cull's mark draws them once.
fn shared_surface_buckets(scene: &Scene, structure_instances: u32, also_listed: &[(u32, Vec<(u8, u16)>)]) -> HashMap<(u8, u16), Vec<u32>> {
    let bytes = |instance: u32| scene.instances.get(instance as usize).map(|i| Arc::as_ptr(&scene.meshes[i.mesh.0 as usize].desc.vertices) as *const u8);
    let by_bytes: HashMap<*const u8, &[(u8, u16)]> = also_listed.iter().filter_map(|(i, others)| Some((bytes(*i)?, others.as_slice()))).collect();
    let mut out: HashMap<(u8, u16), Vec<u32>> = HashMap::new();
    let mut list = |instance: u32, others: &[(u8, u16)]| {
        for &cluster in others {
            out.entry(cluster).or_default().push(instance);
        }
    };
    for (instance, others) in also_listed {
        list(*instance, others);
    }
    for instance in structure_instances..scene.instances.len() as u32 {
        if let Some(others) = bytes(instance).and_then(|b| by_bytes.get(&b)) {
            list(instance, others);
        }
    }
    out
}

