//! Halo 2's frame, of a level and of an object shown alone: which stages draw,
//! in the order of the game's `render_scene` (`0x801E60`), and what a view adds
//! to them. [`Halo2Slot`] holds the order. This file fills the slots of the
//! structure, the objects, the sky and the transparents; lights, shadows, fog,
//! water, decals, decorators, weather, flares and the end of the picture are
//! features of their own.
//!
//! | Slot | Stage here | The game's render layer |
//! |---|---|---|
//! | `Clear` | the fog's clear color, alpha 0; the depth as digits, white | |
//! | `TexAccum` | texaccum, light albedo | 1 |
//! | `Lightmap`, `ObjectLightmap` | lightmap, object lightmap, PRT, each with the depth as digits | 3, 5 |
//! | `Environment` | environment, decal layer | 8, 20 |
//! | `SelfIllumination`, `Overlay` | self-illumination, overlay | 7, 2 |
//! | `Sky` | the one sky of the view | |
//! | `AtmosphericFog` | planar fog on surfaces | 16 |
//! | `Transparents` | camouflage, sorted surfaces and hologram groups, shields | 13, 15; group layers 1, 3, 8, 7, 2, 16, 15, 21 |
//!
//! An object page draws the same stages. Its switches
//! ([`StudioInput`]) choose among them: light without lightmaps, radiance
//! transfer, camouflage, shields, a shadow that the object casts on itself.
//!
//! **What the picture's alpha means.** The clear leaves it 0, solid layers write
//! coverage, and the water blends by it. Layer 17 needs it as a mask of its own:
//! it is cleared, then written by the surfaces that glow, and the bloom reads
//! it.
//!
//! **Copies of the picture.** Distorting particles, camouflage and refraction
//! read the picture behind them. A stage only names the copies its passes may
//! want; one is made when such a pass draws, and none otherwise.
//!
//! **What stands with the sky.** The objects of the cluster that owns the visible
//! sky draw in the layers of the world, each at the place the sky gives it.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::geometry::geometry_definitions_halo2::{H2Prt, H2PrtLighting, h2_prt_lighting, h2_prt_object_lights};
use blam_sim::objects::object_definitions::{ObjectDefinition, ObjectModel};
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_globals_dx9::DEFAULT_DIRECT_VECTOR;
use blam_sim::render::render_lights_dx9::{DEFAULT_LIGHTS, light_direction};
use blam_sim::render::render_view::{View, ViewFrame, view_frame_of};
use blam_sim::scenario::level_edit::ScenarioChange;
use blam_sim::scenario::scenario_constants::{BspIndex, PlacementSlot};
use blam_sim::scenario::scenario_fog_halo2::{FogMode, Halo2FogLevel, Halo2RenderFog, OwnedSkies, PlanarFlags, SkyPlace};
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures_halo2::H2Probes;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::color_math::rgb_color_to_pixel32_halo2;
use blam_tags::math::real_math::{Aabb, BoundingSphere, clamped_unit, cross, dot, minus, unit_or_unchanged};

use crate::decorators::decorators_halo2::Halo2DecoratorCells;
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, LDR_FORMAT};
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{ExposureRule, FrameContext, FrameFeature, GameFrame, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice};
use crate::render::render_layer_filter::{AvailableLayers, FeatureList, Layer, available, hide_layers};
use crate::render::render_mesh::MeshEntry;
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_objects_halo2::H2ModelRules;
use crate::render::render_scene::Scene;
use crate::render::render_shields::{Halo2ShieldRules, ShieldLayer};
use crate::render::render_scene_patch::{EditRefused, EditReport, EditView, PlacementPose, WorldEdit, WorldEditor};
use crate::render::render_stages::{
    ClearValues, CopyBefore, CopyWhen, DrawOrder, DrawOverrides, DrawStage, FrameDesc, SortedGroup, HdrFormat,
    OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageParts, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_studio::{Backdrop, StudioInput, studio_light_direction};
use crate::render::render_view_features::PlanarFogSplit;
use crate::render::render_visibility::{cull_from, VisibleLevel, VisibleSet, WalkLimit, walk_level};
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::screen_postprocess_halo2::{depth_digits_clear, depth_digits_target, with_depth_digits};
use crate::render::render_water_halo2::{WATER_PICTURE_SIZE, refraction_copies};
use crate::render::views::game_views::{H2PrtRow, Halo2Game, Halo2View};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState, ViewInput};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};
use crate::render_methods::render_method_submit_halo2::{FRAME_COPY_TARGET, WATER_REFRACTION_TARGET};

/// What the level's own solid stages and those of its objects select.
const WORLD: DrawableTags = STRUCTURE.union(DrawableTags::OBJECT);
const STRUCTURE: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);

/// The side of the map a lone object casts its own shadow into.
const SELF_SHADOW_SIDE: u32 = 2048;
const SELF_SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The entries of Halo 2's stages. A material answers one for each of its
/// shader's layers that it draws in.
pub mod entries {
    use blam_sim::render::render_layers_dx9::Dx9Layer;

    use super::EntryName;

    pub const TEXACCUM: EntryName = EntryName("h2 texaccum");
    /// The fill of the texaccum target for a shader whose color changes with
    /// the clock. A light's own albedo pass has another entry.
    pub const LIGHT_ALBEDO: EntryName = EntryName("h2 light albedo");
    /// The light of a level surface, and of an object under the default lights.
    /// A shader has one pass for each way a surface's light is stored; a part
    /// answers with the one that fits it.
    pub const LIGHTMAP: EntryName = EntryName("h2 lightmap");
    /// An object lit by the light of its place.
    pub const OBJECT_LIGHTMAP: EntryName = EntryName("h2 object lightmap");
    pub const PRT: EntryName = EntryName("h2 prt");
    pub const ENVIRONMENT: EntryName = EntryName("h2 environment");
    /// Render layer 20 (template layer `decal`): MCC Sapien's opaque flush
    /// (0x82E860) draws it for the level and its objects between the
    /// environment map (8) and self-illumination (7).
    pub const DECAL_LAYER: EntryName = EntryName("h2 decal layer");
    pub const SELF_ILLUMINATION: EntryName = EntryName("h2 self-illumination");
    pub const OVERLAY: EntryName = EntryName("h2 overlay");
    pub const HOLOGRAM: EntryName = EntryName("h2 hologram");
    /// The sorted list of transparents. A few shaders have two or three passes
    /// here: each is a part of its own, and they follow each other.
    pub const TRANSPARENT: EntryName = EntryName("h2 transparent");
    /// Runtime decals, by the three moments they draw at.
    pub const DECALS_PRELIGHT: EntryName = EntryName("h2 decals 0");
    pub const DECALS_ALPHA_BLEND: EntryName = EntryName("h2 decals 1");
    pub const DECALS_LATE: EntryName = EntryName("h2 decals 2-6");
    pub const SKY: EntryName = EntryName("h2 sky");
    pub const WATER: EntryName = EntryName("h2 water");
    /// Render layer 17: what the bloom takes as glowing.
    pub const SELFIBLOOMINATION: EntryName = EntryName("h2 selfibloomination");
    /// A pass of a `screen_effect`, over the whole picture.
    pub const SCREEN_EFFECT: EntryName = EntryName("h2 screen effect");

    /// Render layer 16 with the planar fog and the atmospheric fog.
    pub const FOG_LAYER_PLANAR: EntryName = EntryName("h2 fog layer");
    /// With the atmospheric fog alone: a section that the planar fog does not
    /// reach.
    pub const FOG_LAYER_ATMOSPHERIC_ONLY: EntryName = EntryName("h2 fog layer 1");
    /// With the planar fog alone.
    pub const FOG_LAYER_PLANAR_ONLY: EntryName = EntryName("h2 fog layer 2");
    /// By implementation, as `PlanarFlags::implementation` numbers them.
    pub const FOG_LAYER_ENTRIES: [EntryName; 3] = [FOG_LAYER_PLANAR, FOG_LAYER_ATMOSPHERIC_ONLY, FOG_LAYER_PLANAR_ONLY];
    pub const HOLOGRAM_FOG_ENTRIES: [EntryName; 3] = [
        EntryName("h2 hologram group fog layer"),
        EntryName("h2 hologram group fog layer 1"),
        EntryName("h2 hologram group fog layer 2"),
    ];

    pub const ACTIVE_CAMO: EntryName = EntryName("h2 active camo");

    /// The shadow that an object shown alone casts on itself: its map, the
    /// stencil mark where it falls, and the two lit layers again there with
    /// indirect light alone.
    pub const SHADOW_CASTER: EntryName = EntryName("h2 shadow caster");
    pub const SHADOW_MASK: EntryName = EntryName("h2 shadow mask");
    pub const LIGHTMAP_SHADOWED: EntryName = EntryName("h2 lightmap shadowed");
    pub const PRT_SHADOWED: EntryName = EntryName("h2 prt shadowed");

    /// Diffuse and specular of each default light, for a scene without
    /// lightmaps.
    pub const DEFAULT_LIGHT_ENTRIES: [[EntryName; 2]; 2] = [
        [EntryName("h2 light 0 diffuse"), EntryName("h2 light 0 specular")],
        [EntryName("h2 light 1 diffuse"), EntryName("h2 light 1 specular")],
    ];
    /// The key light's receiver passes while self shadow marks the stencil.
    pub const DEFAULT_KEY_OUTSIDE_SHADOW: [EntryName; 2] = [
        EntryName("h2 light 0 diffuse outside shadow"), EntryName("h2 light 0 specular outside shadow"),
    ];

    /// The layers a hologram group draws, in the order it draws them: the
    /// layer's own entry, and the entry of its twin in a group. The twin is
    /// what an object in a group answers, so that no other stage draws it.
    /// `render_hologram_group` (tool `0x8E0040`) lists render layers 1, 3, 8,
    /// 7, 2, then the view's layer 16 implementation, then 15 and 21
    /// (`0x8D9B20`).
    pub const HOLOGRAM_GROUP_MASK: EntryName = EntryName("h2 hologram group hologram");
    pub const HOLOGRAM_GROUP_SOLID: [(EntryName, EntryName); 5] = [
        (TEXACCUM, EntryName("h2 hologram group texaccum")),
        (OBJECT_LIGHTMAP, EntryName("h2 hologram group lightmap")),
        (ENVIRONMENT, EntryName("h2 hologram group environment")),
        (SELF_ILLUMINATION, EntryName("h2 hologram group self-illumination")),
        (OVERLAY, EntryName("h2 hologram group overlay")),
    ];
    pub const HOLOGRAM_GROUP_TRANSPARENT: [(EntryName, EntryName); 2] = [
        (TRANSPARENT, EntryName("h2 hologram group transparent")),
        (HOLOGRAM, HOLOGRAM_GROUP_MASK),
    ];

    /// The layers a camouflage node draws of its members, in the order it
    /// draws them, as [`HOLOGRAM_GROUP_SOLID`] pairs them: MCC
    /// Sapien's node callback (0x81F1B0) flushes render layers 1, 3, 8, 20
    /// (`decal`), 7, 2, then 16 ([`CAMOUFLAGE_FOG_ENTRIES`]), 18 (the
    /// camouflage, [`CAMOUFLAGE_GROUP_CAMO`]) and 15
    /// ([`CAMOUFLAGE_GROUP_TRANSPARENT`]) through 0x802B00. Layer 19 (`active
    /// camo stencil modulate`) is in its extra mask but never flushed.
    pub const CAMOUFLAGE_GROUP_SOLID: [(EntryName, EntryName); 6] = [
        (TEXACCUM, EntryName("h2 camo group texaccum")),
        (OBJECT_LIGHTMAP, EntryName("h2 camo group lightmap")),
        (ENVIRONMENT, EntryName("h2 camo group environment")),
        (DECAL_LAYER, EntryName("h2 camo group decal layer")),
        (SELF_ILLUMINATION, EntryName("h2 camo group self-illumination")),
        (OVERLAY, EntryName("h2 camo group overlay")),
    ];
    pub const CAMOUFLAGE_FOG_ENTRIES: [EntryName; 3] = [
        EntryName("h2 camo group fog layer"),
        EntryName("h2 camo group fog layer 1"),
        EntryName("h2 camo group fog layer 2"),
    ];
    pub const CAMOUFLAGE_GROUP_CAMO: (EntryName, EntryName) = (ACTIVE_CAMO, EntryName("h2 camo group active camo"));
    pub const CAMOUFLAGE_GROUP_TRANSPARENT: (EntryName, EntryName) = (TRANSPARENT, EntryName("h2 camo group transparent"));

    /// The entry that a pass of `entry` has on an object of a camouflage
    /// node; `None`: the node does not draw the layer.
    pub fn camouflage_group_entry(entry: EntryName) -> Option<EntryName> {
        let group = CAMOUFLAGE_GROUP_SOLID.iter().chain([&CAMOUFLAGE_GROUP_CAMO, &CAMOUFLAGE_GROUP_TRANSPARENT]).find(|(world, _)| *world == entry).map(|(_, group)| *group);
        group.or_else(|| {
            let implementation = FOG_LAYER_ENTRIES.iter().position(|world| *world == entry)?;
            Some(CAMOUFLAGE_FOG_ENTRIES[implementation])
        })
    }

    /// The entry that a pass of `entry` has on an object of a hologram group.
    /// Layer 17 keeps its own: it draws for every group after the transparents.
    /// `None`: the group does not draw the layer (light albedo, radiance
    /// transfer).
    pub fn hologram_group_entry(entry: EntryName) -> Option<EntryName> {
        if entry == SELFIBLOOMINATION {
            return Some(entry);
        }
        let group = HOLOGRAM_GROUP_SOLID.iter().chain(&HOLOGRAM_GROUP_TRANSPARENT).find(|(world, _)| *world == entry).map(|(_, group)| *group);
        group.or_else(|| {
            let implementation = FOG_LAYER_ENTRIES.iter().position(|world| *world == entry)?;
            Some(HOLOGRAM_FOG_ENTRIES[implementation])
        })
    }

    /// The entry of a pass in `layer`. `light`: which of the default lights,
    /// for the two layers that draw once for each. `None`: a feature draws the
    /// layer under an entry of its own (the lights of a level or of an object,
    /// shadows, the shore), or no stage does.
    pub fn layer(layer: Dx9Layer, light: Option<usize>) -> Option<EntryName> {
        let default_light = |specular: usize| Some(DEFAULT_LIGHT_ENTRIES.get(light?)?[specular]);
        match layer {
            Dx9Layer::Texaccum => Some(TEXACCUM),
            Dx9Layer::LightAlbedo => Some(LIGHT_ALBEDO),
            Dx9Layer::Lightmap | Dx9Layer::LightmapPerPixel | Dx9Layer::LightmapPerVertex => Some(LIGHTMAP),
            Dx9Layer::ObjectLightmap => Some(OBJECT_LIGHTMAP),
            Dx9Layer::Prt => Some(PRT),
            Dx9Layer::Environment => Some(ENVIRONMENT),
            Dx9Layer::Decal => Some(DECAL_LAYER),
            Dx9Layer::SelfIllumination => Some(SELF_ILLUMINATION),
            Dx9Layer::Overlay => Some(OVERLAY),
            Dx9Layer::LightDiffuse => default_light(0),
            Dx9Layer::LightSpecular => default_light(1),
            Dx9Layer::Hologram => Some(HOLOGRAM),
            Dx9Layer::ActiveCamo => Some(ACTIVE_CAMO),
            Dx9Layer::FogPlanar => Some(FOG_LAYER_PLANAR),
            Dx9Layer::FogAtmosphericOnly => Some(FOG_LAYER_ATMOSPHERIC_ONLY),
            Dx9Layer::FogPlanarOnly => Some(FOG_LAYER_PLANAR_ONLY),
            Dx9Layer::Transparent => Some(TRANSPARENT),
            Dx9Layer::Bloom => Some(SELFIBLOOMINATION),
            Dx9Layer::ShadowCaster => Some(SHADOW_CASTER),
            Dx9Layer::ShadowMask => Some(SHADOW_MASK),
            Dx9Layer::LightDiffuseHigh
            | Dx9Layer::LightDiffuseLow
            | Dx9Layer::LightDiffuseVeryLow
            | Dx9Layer::LightGel
            | Dx9Layer::LightFrustum
            | Dx9Layer::GelMask
            | Dx9Layer::WaterEdgeBlend
            | Dx9Layer::ShadowApply => None,
        }
    }
}

// ------------------------------------------------------------------ the frame

/// The one frame of Halo 2: a level's, and that of an object alone.
pub(super) struct Halo2Frame {
    /// The fog and skies of the level; `None` for an object page.
    assembly: Option<Arc<LevelAssembly>>,
    /// The two layers whose level of detail and sky [`GameFrame::visible`]
    /// chooses. The features only see what is left.
    objects: Option<ObjectLayer<H2ModelRules>>,
    skies: Option<ObjectLayer<H2ModelRules>>,
    features: Halo2Features,
    available: AvailableLayers,
    surfaces: Surfaces,
    prt: PrtObjects,
    /// The overlay shaders of the objects, which draw with the layers.
    shields: Option<ShieldLayer<Halo2ShieldRules>>,
    /// The leaves a level's decorators are gathered by.
    decorator_cells: Option<Halo2DecoratorCells>,
    editor: Option<Arc<dyn WorldEditor>>,
    /// By object definition, what its model's flags say of joining camouflage
    /// nodes.
    camouflage_merges: Vec<CamouflageMerge>,
    /// By object definition, whether its render model has a `PRT info`.
    transfers: Vec<bool>,
}

/// What a load hands over to the frame.
pub(super) struct FrameParts {
    pub assembly: Option<Arc<LevelAssembly>>,
    /// The light probes of each active BSP's lightmap.
    pub probes: BTreeMap<BspIndex, Arc<H2Probes>>,
    pub objects: Option<ObjectLayer<H2ModelRules>>,
    pub skies: Option<ObjectLayer<H2ModelRules>>,
    pub shields: Option<ShieldLayer<Halo2ShieldRules>>,
    pub decorator_cells: Option<Halo2DecoratorCells>,
    pub features: Halo2Features,
    pub editor: Option<Box<dyn WorldEditor>>,
}

impl Halo2Frame {
    /// `scene`: with everything a load put into it.
    pub(super) fn new(parts: FrameParts, scene: &Scene, states: &ObjectStates, tags: &Tags) -> Self {
        let FrameParts { assembly, probes, objects, skies, shields, decorator_cells, features, editor } = parts;
        let surfaces = Surfaces::of((0u32..).zip(&scene.instances), &scene.meshes, &scene.materials);
        let mut prt = PrtObjects { in_level: assembly.is_some(), probes, ..PrtObjects::default() };
        for model in surfaces.transfer.keys().filter_map(|object| states.objects().model_of(*object)) {
            prt.models.keep(model, || tags.noted(tags.runtime::<H2Prt>(&model.render_model, &())));
        }
        prt.gather(&surfaces, states);
        let editor = editor.map(|editor| Arc::new(Halo2Editor { editor, models: prt.models.clone() }) as Arc<dyn WorldEditor>);
        let camouflage_merges = states.objects().definitions.iter().map(|definition| CamouflageMerge::of_definition(tags, definition)).collect();
        let transfers = states.objects().definitions.iter().map(|definition| has_transfer(tags, definition)).collect();
        Self {
            assembly,
            objects,
            skies,
            available: features.available(scene.instances.iter()),
            features,
            surfaces,
            prt,
            shields,
            decorator_cells,
            editor,
            camouflage_merges,
            transfers,
        }
    }

    /// Whether `object`'s render model has a `PRT info`.
    fn transfers(&self, objects: &LevelObjects, object: ObjectIndex) -> bool {
        let definition = objects.get(object).and_then(|object| object.definition);
        definition.and_then(|at| self.transfers.get(at as usize)).copied().unwrap_or_default()
    }

    /// What `object`'s model says of joining camouflage nodes.
    fn camouflage_merge(&self, objects: &LevelObjects, object: ObjectIndex) -> CamouflageMerge {
        let definition = objects.get(object).and_then(|object| object.definition);
        definition.and_then(|at| self.camouflage_merges.get(at as usize)).copied().unwrap_or_default()
    }

    fn fog_level(&self) -> Option<&Halo2FogLevel> {
        Some(&self.assembly.as_deref()?.halo2()?.fog)
    }

    /// The fog, sky and clear color of a camera whose last cluster is
    /// `cluster`. Without one there is no fog and no sky.
    fn fog(&self, view: &View, cluster: Option<ClusterReference>) -> Halo2RenderFog {
        let (Some(level), Some(at)) = (self.fog_level(), cluster) else { return Halo2RenderFog::default() };
        let [x, y, z] = view.position;
        level.render_fog(at.bsp, Some(at.cluster), RealPoint3d { x, y, z }, view.forward)
    }

    /// The scenario sky drawn. From outside the level there is none: whatever
    /// draws the sky or its flares asks first (`0x826D70`, asked at `0x81D670`
    /// to `0x81E1B0`).
    fn sky(fog: &Halo2RenderFog, outside: bool) -> Option<u16> {
        fog.sky.filter(|_| fog.draw_sky && !outside)
    }

    fn compose(&self, cx: &FrameContext<'_>, warm: bool) -> FrameDesc {
        let mut targets = self.features.list.targets(cx);
        let refraction = warm || cx.visible.start.is_some_and(|cluster| {
            self.assembly.as_deref().and_then(|assembly| assembly.halo2())
                .and_then(|halo2| halo2.bsp(cluster.bsp)).is_some_and(|bsp| bsp.water.is_some())
        });
        let mut own = vec![
            TargetDesc::full(TargetId::TexAccum, LDR_FORMAT),
            TargetDesc::full(TargetId::Behind, LDR_FORMAT),
            TargetDesc::full(TargetId::HologramBackground, LDR_FORMAT),
            depth_digits_target(),
        ];
        if refraction {
            own.push(TargetDesc::sized(TargetId::SecondCopy, LDR_FORMAT, WATER_PICTURE_SIZE));
        }
        if cx.input.studio.is_some() {
            own.push(TargetDesc::sized(TargetId::SelfShadowMap, SELF_SHADOW_FORMAT, [SELF_SHADOW_SIDE; 2]));
        }
        // A feature that draws into one of them may have named it too.
        for target in own {
            if !targets.contains(&target) {
                targets.push(target);
            }
        }

        let shown = self.shown(cx, warm);
        let fog = self.planar_fog_passes(cx, warm);
        let mut stages = StageList::new();
        stages.push(Halo2Slot::Clear, self.clear(cx));
        stages.push(Halo2Slot::Clear, depth_digits_clear());
        let carried = self.carried_by_sky(cx);
        self.solid_stages(cx, &shown, warm, &mut stages);
        self.carried_stages(&carried, &mut stages);
        self.sky_stage(cx, &shown, &mut stages);
        self.planar_fog_stages(cx, &shown, &fog, &mut stages);
        self.transparent_stages(cx, &shown, &carried, &fog, warm, &mut stages);
        self.features.list.stages(cx, warm, &mut stages);
        let mut stages = stages.finish();
        join_transparent_effects(&mut stages);
        refraction_copies(&mut stages, refraction);
        FrameDesc {
            targets,
            stages,
            hdr: HdrFormat::Unused,
            ..FrameDesc::default()
        }
    }

    /// The one clear of the picture, its depth and its stencil.
    fn clear(&self, cx: &FrameContext<'_>) -> StageDesc {
        let color = match cx.input.studio.as_deref().map(|studio| studio.backdrop) {
            // Alpha 1: what only the backdrop covers is the picture too.
            Some(Backdrop::Theme([r, g, b])) => [r, g, b, 1.0].map(f64::from),
            Some(Backdrop::Clear) => [0.0; 4],
            // The color is the level's, also while the fog itself is hidden.
            None => clear_color(match cx.game.halo2().and_then(|view| view.fog.render.as_deref()) {
                Some(fog) => fog.clear_color,
                None => self.fog(&cx.input.view, cx.visible.start).clear_color,
            }),
        };
        StageDesc {
            targets: on_picture(),
            clear: Some(ClearValues { color: Some(color), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
            ..StageDesc::clear(StageId::Clear)
        }
    }

    /// The solid layers of structure and objects.
    fn solid_stages(&self, cx: &FrameContext<'_>, shown: &Shown, warm: bool, out: &mut StageList<Halo2Game>) {
        let solid = |id: StageId, entry: EntryName, tags: DrawableTags| {
            let order = self.surfaces.order(entry);
            layer_stage(id, DrawStage { order, parts: shown.solid.clone(), ..draw(entry, tags, PassFilter::Opaque) })
        };
        let texaccum = into_texaccum(solid(StageId::TexAccum, entries::TEXACCUM, WORLD));
        out.push(Halo2Slot::TexAccum, StageDesc { clear: Some(TEXACCUM_CLEAR), ..texaccum });
        out.push(Halo2Slot::TexAccum, into_texaccum(solid(StageId::LightAlbedo, entries::LIGHT_ALBEDO, WORLD)));

        let studio = cx.input.studio.as_deref();
        let default_lights = studio.is_some_and(|studio| studio.switches.default_lights);
        // Render layers 3 and 5, the first to draw onto the picture.
        let lit = |id: StageId, entry: EntryName, tags: DrawableTags| with_depth_digits(solid(id, entry, tags));
        out.push(Halo2Slot::Lightmap, lit(StageId::Lightmap, entries::LIGHTMAP, STRUCTURE));
        if default_lights || (warm && studio.is_some()) {
            out.push(Halo2Slot::ObjectLightmap, lit(StageId::ObjectLightmap, entries::LIGHTMAP, DrawableTags::OBJECT));
        }
        if !default_lights || warm {
            out.push(Halo2Slot::ObjectLightmap, lit(StageId::ObjectLightmap, entries::OBJECT_LIGHTMAP, DrawableTags::OBJECT));
            if warm || studio.is_none_or(|studio| studio.switches.prt) {
                out.push(Halo2Slot::ObjectLightmap, lit(StageId::ObjectLightmap, entries::PRT, DrawableTags::OBJECT));
            }
        }
        if let Some(studio) = studio {
            self.studio_light_stages(cx, studio, warm, &solid, out);
        }

        out.push(Halo2Slot::Environment, solid(StageId::Environment, entries::ENVIRONMENT, WORLD));
        out.push(Halo2Slot::Environment, solid(StageId::DecalLayer, entries::DECAL_LAYER, WORLD));
        out.push(Halo2Slot::SelfIllumination, solid(StageId::SelfIllumination, entries::SELF_ILLUMINATION, WORLD));
        out.push(Halo2Slot::Overlay, solid(StageId::Overlay, entries::OVERLAY, WORLD));
    }

    /// The objects in the place the visible sky gives them, each with its own
    /// children apart: an object goes by its own position, a child's being that in
    /// its parent's node (0x672760 submits the children with their parent's mark,
    /// 0x81C020 has the matrices of each moved by 0x81A350).
    fn carried_by_sky(&self, cx: &FrameContext<'_>) -> Vec<CarriedObject> {
        let states = cx.world.objects;
        let sky = self.fog_level().and_then(|level| level.visible_sky_owner(cx.visible.camera_cluster()));
        let Some((_, sky)) = sky.filter(|_| !cx.visible.set.with_sky.is_empty()) else { return Vec::new() };
        let place = SkyPlace::of(sky, cx.input.view.position);
        let mut objects: BTreeMap<ObjectIndex, Vec<(u32, f32)>> = BTreeMap::new();
        for &(slot, fade) in &cx.visible.set.with_sky {
            let instance = cx.world.instance(slot);
            let object = instance.object.filter(|object| object.at() < states.len() && instance.tags.intersects(DrawableTags::OBJECT));
            if let Some(object) = object.filter(|object| states.row(*object).shown) {
                objects.entry(object).or_default().push((slot, fade));
            }
        }
        let carried = objects.into_iter().map(|(object, slots)| {
            let place = place.carrying(states.own_position(object));
            CarriedObject {
                center: place.point(states.row(object).sphere.center),
                view: Arc::new(StageView { view: place.seen_by(&cx.input.view), visible: Some(subset(cx.visible, &slots)), viewport: None }),
                overrides: sky_fog(cx, &place),
            }
        });
        carried.collect()
    }

    /// What the sky carries draws in the world's own solid layers, before the sky
    /// does and with depth as everything there (the layers of 0x801E60). Layers 1
    /// and 3 draw it without stencil (0xAA7C20), which no later layer of the
    /// world tests, and layer 16 leaves it out (0xAA7D11).
    fn carried_stages(&self, carried: &[CarriedObject], out: &mut StageList<Halo2Game>) {
        for object in carried {
            for (slot, id, entry) in CARRIED_LAYERS {
                let layer = DrawStage {
                    order: self.surfaces.order(entry),
                    overrides: object.overrides.clone(),
                    ..draw(entry, DrawableTags::OBJECT, PassFilter::Opaque)
                };
                let stage = layer_stage(id, layer);
                let stage = match slot {
                    Halo2Slot::TexAccum => into_texaccum(stage),
                    Halo2Slot::ObjectLightmap => with_depth_digits(stage),
                    _ => stage,
                };
                out.push(slot, StageDesc { view: Some(Arc::clone(&object.view)), ..stage });
            }
        }
    }

    /// What only an object alone has: the default lights in place of a
    /// lightmap, and its shadow on itself. The shadow takes the direct light
    /// away: under the default lights that of the first one, else that of the
    /// lit layers, which draw again where it falls.
    fn studio_light_stages(
        &self,
        cx: &FrameContext<'_>,
        studio: &StudioInput,
        warm: bool,
        solid: &dyn Fn(StageId, EntryName, DrawableTags) -> StageDesc,
        out: &mut StageList<Halo2Game>,
    ) {
        let object = DrawableTags::OBJECT;
        let default_lights = studio.switches.default_lights;
        if studio.switches.self_shadow || warm {
            let preset = light_direction(&DEFAULT_LIGHTS[0]);
            let key = lone_light(studio, &cx.input.view);
            let toward = if default_lights || (warm && key == [0.0; 3]) { preset } else { key };
            let slot = if default_lights { Halo2Slot::LightReceivers } else { Halo2Slot::ObjectLightmap };
            if let Some(shadow) = SelfShadow::of(&cx.world.assets.bounds, toward) {
                let [caster, mask] = shadow.stages(solid);
                out.push(slot, caster);
                out.push(slot, mask);
                if !default_lights || warm {
                    let marked = |entry| StageDesc { stencil_reference: 1, ..solid(StageId::SelfShadowApply, entry, object) };
                    out.push(slot, marked(entries::LIGHTMAP_SHADOWED));
                    if studio.switches.prt || warm {
                        out.push(slot, marked(entries::PRT_SHADOWED));
                    }
                }
            }
        }
        if default_lights || warm {
            for (index, (pair, light)) in entries::DEFAULT_LIGHT_ENTRIES.into_iter().zip(DEFAULT_LIGHTS).enumerate() {
                let row = |[x, y, z]: [f32; 3]| OverrideValue::Vec4([x, y, z, 0.0]);
                let overrides = Arc::new(DrawOverrides {
                    values: vec![
                        (None, "u_light_position", row(light.position)),
                        (None, "u_light_falloff", row([light.falloff_scale(), 0.0, 0.0])),
                        (None, "light_diffuse_color", row(light.color)),
                        (None, "light_specular_color", row(light.specular)),
                    ],
                    ..DrawOverrides::default()
                });
                let mut push = |[diffuse, specular]: [EntryName; 2]| {
                    for (id, entry) in [(StageId::LightDiffuse, diffuse), (StageId::LightSpecular, specular)] {
                        let mut stage = solid(id, entry, object);
                        if let StageKind::Draw(draw) = &mut stage.kind {
                            draw.overrides = Some(Arc::clone(&overrides));
                        }
                        out.push(Halo2Slot::LightReceivers, stage);
                    }
                };
                let shadowed_key = index == 0 && studio.switches.self_shadow;
                if !shadowed_key || warm {
                    push(pair);
                }
                if index == 0 && (shadowed_key || warm) {
                    push(entries::DEFAULT_KEY_OUTSIDE_SHADOW);
                }
            }
        }
    }

    /// The view's one sky. It stands at the origin at its own size; the game
    /// scales it, turns it about the world's up and carries it along with the
    /// eye (`0x6CBEB0`, `0x81DA20`). Here the camera is moved the other way
    /// instead, so two views of one world can each have the sky where they need
    /// it.
    fn sky_stage(&self, cx: &FrameContext<'_>, shown: &Shown, out: &mut StageList<Halo2Game>) {
        if shown.sky.is_empty() {
            return;
        }
        let game = cx.game.halo2();
        let sky = game.and_then(|game| self.fog_level()?.skies.get(usize::from(game.sky?))?.as_ref());
        let placed = sky.map_or(SkyPlace::ORIGIN, |sky| SkyPlace::of(sky, cx.input.view.position));
        let overrides = sky_fog(cx, &placed);
        // The sky's parts are see-through and never sorted: region by region in
        // the model's own order (Sapien `0xAA7210`).
        let stage = layer_stage(StageId::Sky, DrawStage { overrides, order: DrawOrder::AsListed, ..draw(entries::SKY, DrawableTags::SKY, PassFilter::All) });
        let seen = StageView { view: placed.seen_by(&cx.input.view), visible: Some(subset(cx.visible, &shown.sky)), viewport: None };
        out.push(Halo2Slot::Sky, StageDesc { view: Some(Arc::new(seen)), ..stage });
    }

    /// Render layer 16: the planar fog on each surface, by one of three
    /// implementations (`visibility_collection_get_section_flags`, M
    /// `0x57C0A0`, which gives objects their flags too):
    ///
    /// - While the fog draws apart, only what lies in it draws, with the planar
    ///   fog alone; the atmospheric fog is then a pass over the whole picture.
    /// - Else everything draws. What lies outside the fog takes the atmospheric
    ///   fog alone if the eye is above the plane and the fog does not `extend
    ///   infinitely while visible`.
    fn planar_fog_stages(&self, cx: &FrameContext<'_>, shown: &Shown, fog: &PlanarFogPasses, out: &mut StageList<Halo2Game>) {
        fog.draws(&cx.visible.set.instances, |implementation, slots| {
            let entry = entries::FOG_LAYER_ENTRIES[implementation];
            let surfaces = draw(entry, WORLD, PassFilter::All);
            let stage = layer_stage(StageId::PlanarFog, DrawStage { order: DrawOrder::BackToFront, parts: shown.solid.clone(), ..surfaces });
            let view = slots.map(|slots| view_of(cx, slots));
            out.push(Halo2Slot::AtmosphericFog, StageDesc { view, ..stage });
        });
    }

    fn planar_fog_passes(&self, cx: &FrameContext<'_>, warm: bool) -> PlanarFogPasses {
        if warm {
            return PlanarFogPasses::Warm;
        }
        let fog = cx.game.halo2().and_then(|game| game.fog.render.as_deref());
        let (Some(fog), Some(level)) = (fog.filter(|fog| fog.mode == FogMode::Planar), self.fog_level()) else {
            return PlanarFogPasses::Disabled;
        };
        let split = PlanarSplit::of(level, fog);
        match split.everywhere() {
            Some(implementation) => PlanarFogPasses::Everywhere(implementation),
            None => PlanarFogPasses::Split(split.implementations(cx.world, cx.visible)),
        }
    }

    /// Hologram groups, camouflage, the one sorted list of transparents, and
    /// the shields over it.
    fn transparent_stages(
        &self, cx: &FrameContext<'_>, shown: &Shown, carried: &[CarriedObject], fog: &PlanarFogPasses, warm: bool,
        out: &mut StageList<Halo2Game>,
    ) {
        // Particles are nodes of the same list (`0x815E80`), so they sort with
        // the glass around them. They have a layer of their own in the menu.
        let transparents = warm || cx.input.layers.shown(Layer::Transparents);
        // A camouflaged object is a model group of type 1, "active camo group"
        // (made at 0x672B27). Camouflage groups are nodes of the sorted list,
        // like hologram groups: 0x81FB20, called at 0x820146 after the
        // world's layers, takes a node of the transparent sort (0x81FC1C,
        // 0xA70520) for each camouflage group not yet taken, and puts in it
        // every group whose screen extents meet no member's
        // ([`camouflage_nodes`]); its callback 0x81F1B0 draws the members.
        let frame = view_frame_of(&cx.input.view);
        let places: Vec<(GroupPlace, ObjectIndex)> = shown
            .group_order
            .iter()
            .filter_map(|object| {
                let kind = if shown.camouflaged.contains_key(object) {
                    GroupKind::Camouflage
                } else if transparents && shown.holograms.iter().any(|(known, _)| known == object) {
                    GroupKind::Hologram
                } else {
                    return None;
                };
                let place = GroupPlace::of(kind, &frame, root_sphere(cx.world.objects, *object));
                let place = match kind {
                    GroupKind::Camouflage => place.merging(shown.merges.get(object).copied().unwrap_or_default()),
                    GroupKind::Hologram => place,
                };
                Some((place, *object))
            })
            .collect();
        let camouflage_groups = camouflage_nodes(&places.iter().map(|(place, _)| *place).collect::<Vec<_>>()).into_iter().map(|node| {
            let drawn = |solid_only: bool| -> Vec<(u32, f32)> {
                let groups = node.members.iter().filter_map(|&member| shown.in_node.get(&places[member].1));
                groups.flat_map(|slots| node_draws(slots, solid_only)).collect()
            };
            let in_solid = drawn(true);
            let (members, solid) = (view_of(cx, &drawn(false)), view_of(cx, &in_solid));
            let mut fog_views = Vec::new();
            fog.draws(&in_solid, |implementation, inside| {
                let view = inside.map_or_else(|| Arc::clone(&solid), |inside| view_of(cx, inside));
                fog_views.push((entries::CAMOUFLAGE_FOG_ENTRIES[implementation], view));
            });
            // The node's key is the nearest member's (0x81FF5A), its center
            // the middle of theirs (0x81FE15 to 0x81FE5E).
            let offset = node.key - dot(frame.forward, minus(node.center, frame.eye));
            SortedGroup { center: node.center, offset, stages: camouflage_node_stages(&solid, &members, fog_views) }
        });
        let decorators = warm || cx.input.layers.shown(Layer::Decorators);
        let tags = transparent_tags(transparents, decorators);
        let list = DrawStage { parts: shown.grouped.clone(), ..draw(entries::TRANSPARENT, tags, PassFilter::Transparent) };
        let holograms = shown.holograms.iter().filter(|_| transparents).map(|(object, slots)| {
            let reader = self.surfaces.group_reads(cx, slots);
            let group = view_of(cx, slots);
            let mut fog_views = Vec::new();
            fog.draws(slots, |implementation, inside| {
                let view = inside.map_or_else(|| Arc::clone(&group), |inside| view_of(cx, inside));
                fog_views.push((entries::HOLOGRAM_FOG_ENTRIES[implementation], view));
            });
            SortedGroup {
                center: root_sphere(cx.world.objects, *object).center,
                offset: 0.0,
                stages: hologram_group_stages(&group, fog_views, reader),
            }
        });
        // What the sky carries has a camera of its own, so each such object is a
        // node of the list by itself.
        let carried = carried.iter().filter(|_| transparents).map(|object| {
            let list = DrawStage {
                order: DrawOrder::Halo2Transparents,
                overrides: object.overrides.clone(),
                copy_before: copies().into_iter().filter(|copy| copy.when != CopyWhen::Once).collect(),
                ..draw(entries::TRANSPARENT, DrawableTags::OBJECT, PassFilter::Transparent)
            };
            let stage = StageDesc { view: Some(Arc::clone(&object.view)), ..layer_stage(StageId::Transparents, list) };
            SortedGroup { center: object.center, offset: 0.0, stages: vec![stage] }
        });
        let groups = camouflage_groups.collect::<Vec<_>>().into_iter().chain(holograms).chain(carried).collect::<Vec<_>>();
        let sorted = DrawStage { order: DrawOrder::Halo2Transparents, copy_before: copies(), sorted_groups: groups.into(), ..list };
        out.push(Halo2Slot::Transparents, layer_stage(StageId::Transparents, sorted));
    }

    /// The overlay shaders in `set`, by the object that wears them. An object
    /// is drawn as a hologram group only while its own runs (MCC Sapien
    /// `0x81D5DB`; a group of any other type is left out, `0x8201E4`). A child
    /// wears that of what it hangs on as well (0x672982), so what runs is asked
    /// of the object whose shader it is.
    fn overlays(&self, world: WorldRef<'_>, set: &VisibleSet) -> Overlays {
        let mut out = Overlays::default();
        let Some(layer) = &self.shields else { return out };
        for &(slot, fade) in &set.instances {
            let instance = world.instance(slot);
            let Some(object) = instance.object.filter(|_| instance.tags.intersects(DrawableTags::SHIELD)) else { continue };
            let covers = if let Some((_, driver)) = layer.holograms(object).find(|(cover, _)| *cover == slot) {
                out.running.insert(driver);
                &mut out.holograms
            } else {
                &mut out.shields
            };
            covers.entry(object).or_default().push((slot, fade));
        }
        out
    }

    /// Whether `object` is submitted with a camouflage of its own. The page's
    /// switch camouflages the object at the root, and what that holds with it.
    fn own_camouflage(&self, input: &ViewInput, states: &ObjectStates, object: ObjectIndex) -> bool {
        let row = states.row(object);
        let switched = || {
            input.camouflage(row) > 0.0 && self.surfaces.answers(object).camouflage && states.objects().get(object).is_some_and(|object| object.parent.is_none())
        };
        row.camo_from.is_none() && (row.camo > 0.0 || switched())
    }

    /// `object` after all it hangs on, with what decides their groups.
    /// `running`: whose hologram shaders run.
    fn family<'a>(
        &'a self, input: &'a ViewInput, states: &'a ObjectStates, running: &'a HashSet<ObjectIndex>, object: ObjectIndex,
    ) -> impl Iterator<Item = FamilyMember> + 'a {
        let objects = states.objects();
        family_path(objects, object).into_iter().map(move |object| {
            let leaves_camouflage = objects.definition_of(object).is_some_and(|definition| definition.is_multiplayer_objective());
            FamilyMember {
                object,
                hologram: running.contains(&object),
                // An objective's own sections lose the group and the shader as
                // well (0x670F96 to 0x671021).
                camouflaged: !leaves_camouflage && self.surfaces.answers(object).camouflage && input.camouflage(states.row(object)) > 0.0,
                own_camouflage: self.own_camouflage(input, states, object),
                leaves_camouflage,
            }
        })
    }

    /// The instances of `set` that the world's layers draw again, once for
    /// each more time: those of a multiplayer objective, and of what hangs on
    /// it, that a camouflaged unit holds ([`submissions`]).
    fn submitted_again(&self, cx: &ViewContext<'_>, set: &VisibleSet) -> Vec<(u32, f32)> {
        let states = cx.world.objects;
        let objects = states.objects();
        let object_of = |slot: u32| {
            let instance = cx.world.instance(slot);
            instance.object.filter(|object| object.at() < states.len() && instance.tags.intersects(DrawableTags::OBJECT))
        };
        let held = |object: ObjectIndex| {
            objects.get(object).is_some_and(|object| object.parent.is_some())
                && objects.definition_of(object).is_some_and(|definition| definition.is_multiplayer_objective())
        };
        if !set.instances.iter().filter_map(|&(slot, _)| object_of(slot)).any(held) {
            return Vec::new();
        }
        let running = self.overlays(cx.world, set).running;
        let mut times: BTreeMap<ObjectIndex, usize> = BTreeMap::new();
        let mut again = Vec::new();
        for &(slot, fade) in &set.instances {
            let Some(object) = object_of(slot) else { continue };
            let times = *times.entry(object).or_insert_with(|| {
                let (group, world) = submissions(self.family(cx.input, states, &running, object));
                // One in a group of its own is drawn by that alone.
                if group.is_none() { world.saturating_sub(1) } else { 0 }
            });
            again.extend(std::iter::repeat_n((slot, fade), times));
        }
        again
    }

    /// What is special about the instances in view, found in one pass.
    fn shown(&self, cx: &FrameContext<'_>, warm: bool) -> Shown {
        let states = cx.world.objects;
        let objects = states.objects();
        let mut shown = Shown::default();
        // The group each object is in, by the object the group was made for.
        let mut groups: BTreeMap<ObjectIndex, Option<Membership>> = BTreeMap::new();
        // The roots in the order the walk reached them, which is that of the
        // view's collection (0x671700 fills it cluster by cluster).
        let mut collection: Vec<ObjectIndex> = Vec::new();
        let mut collected: HashSet<ObjectIndex> = HashSet::new();
        for &root in cx.visible.walk.iter().flat_map(|walk| &walk.roots) {
            if collected.insert(root) {
                collection.push(root);
            }
        }
        let Overlays { mut holograms, mut shields, running } = self.overlays(cx.world, &cx.visible.set);
        // What a hologram group leaves out and no other stage draws.
        let mut left_out: Vec<u32> = Vec::new();
        for &(slot, fade) in &cx.visible.set.instances {
            let instance = cx.world.instance(slot);
            if instance.tags.intersects(DrawableTags::SKY) {
                shown.sky.push((slot, fade));
                continue;
            }
            let Some(object) = instance.object.filter(|object| object.at() < states.len() && instance.tags.intersects(DrawableTags::OBJECT)) else {
                continue;
            };
            if let Some(root) = objects.get(object).map(|object| object.root)
                && collected.insert(root)
            {
                collection.push(root);
            }
            if !warm && !states.row(object).shown {
                continue;
            }
            // The first frame, which only loads, draws everything both ways,
            // each object by itself.
            let group = *groups.entry(object).or_insert_with(|| {
                if warm {
                    let hologram = holograms.contains_key(&object);
                    let camouflaged = self.surfaces.answers(object).camouflage;
                    return group_of(std::iter::once(FamilyMember { object, hologram, camouflaged, own_camouflage: false, leaves_camouflage: false }));
                }
                group_of(self.family(cx.input, states, &running, object))
            });
            let Some(Membership { kind, owner, draws }) = group else { continue };
            match kind {
                GroupKind::Hologram => {
                    let slots = shown.hologram(owner);
                    if !warm && self.own_camouflage(cx.input, states, object) {
                        // Its camouflage takes the place of its plain
                        // submission here too (0x672CB9), and the group's node
                        // draws every section with the shader it came with
                        // (0x81F528): the hologram's, and the camouflage's,
                        // whose layer 18 the node never flushes.
                        left_out.push(slot);
                    } else {
                        slots.push((slot, fade));
                    }
                }
                GroupKind::Camouflage => shown.camouflaged.entry(owner).or_default().push((slot, fade)),
            }
            let solid = warm || !in_full(cx.input.camouflage(states.row(object)));
            shown.in_node.entry(owner).or_default().push(NodeSlot { slot, fade, first: 0, draws, solid });
        }
        for (&object, &group) in &groups {
            let Some(Membership { kind, owner, .. }) = group else { continue };
            // The shield's two are submitted with the object's group (0x672BB6,
            // 0x672C71), so they are in its node and not in the world.
            let shields = shields.remove(&object).unwrap_or_default();
            let solid = warm || !in_full(cx.input.camouflage(states.row(object)));
            shown.in_node.entry(owner).or_default().extend(shields.iter().map(|&(slot, fade)| NodeSlot { slot, fade, first: 1, draws: 2, solid }));
            // A camouflage node draws none of the hologram's ([`NodeSlot`]),
            // nor does the world.
            let covers = holograms.remove(&object).into_iter().flatten().chain(shields);
            match kind {
                GroupKind::Hologram => shown.hologram(owner).extend(covers),
                GroupKind::Camouflage => shown.camouflaged.entry(owner).or_default().extend(covers),
            }
        }
        // Groups are numbered as their objects are submitted: 0x6735D0 submits
        // the view's object collection in its order, and an object takes the
        // next number of the view's counter (`+1C8h`) when its first group is
        // made (0x672923, 0x672AF3).
        let order = submission_order(collection, |root| self.transfers(objects, root));
        let mut owners: Vec<ObjectIndex> = groups.values().flatten().map(|group| group.owner).collect();
        owners.sort_by_cached_key(|owner| {
            let path = family_path(objects, *owner);
            (path.first().and_then(|root| order.iter().position(|known| known == root)), submission_place(path))
        });
        owners.dedup();
        shown.group_order = owners;
        for &owner in shown.camouflaged.keys() {
            let joined = groups.iter().filter(|(object, group)| **object != owner && group.is_some_and(|group| (group.kind, group.owner) == (GroupKind::Camouflage, owner)));
            let own = |object: ObjectIndex| self.own_camouflage(cx.input, states, object);
            // The last section written says how the group merges (0x81E7A0 to
            // 0x81E813). The children are submitted after their parent; first
            // all of them with its camouflage (0x672B87), then again each by
            // itself (0x672DFD), which writes only for one with its own.
            let writer = joined.map(|(object, _)| (own(*object), submission_place(family_path(objects, *object)), *object)).max();
            let merge = match writer {
                None => self.camouflage_merge(objects, owner),
                Some((true, _, child)) => self.camouflage_merge(objects, child),
                Some((false, _, _)) => CamouflageMerge::BySphere,
            };
            shown.merges.insert(owner, merge);
        }
        // An object in a group is drawn by its group alone: its own sections
        // carry the group's index (0x672923 to 0x672950, packed at 0x81E6C0),
        // and a layer of the world draws only sections of no group (its
        // request 0x820101 to 0x82010C, the test 0x82B8AC to 0x82B8B8).
        let grouped = !warm && cx.input.layers.shown(Layer::Transparents);
        let in_groups: Vec<u32> = shown.holograms.iter().filter(|_| grouped).flat_map(|(_, slots)| slots.iter().map(|(slot, _)| *slot))
            .chain(left_out.into_iter().filter(|_| grouped)).collect();
        // A camouflage node draws its members' transparent layer as well
        // (0x81F1B0, masks 0x11818E and 0x8000 have layer 15).
        let camouflaged: Vec<u32> = shown.camouflaged.values().flatten().map(|(slot, _)| *slot).collect();
        if !warm {
            shown.solid = nothing_of(camouflaged.iter().copied().chain(in_groups.iter().copied()));
        }
        shown.grouped = nothing_of(in_groups.into_iter().chain(camouflaged.into_iter().filter(|_| !warm)));
        shown
    }
}

/// An object of the cluster that owns the visible sky, as one view draws it.
struct CarriedObject {
    /// The middle of its sphere in the place the sky gives it.
    center: [f32; 3],
    /// Its instances alone, from the camera as it stands in their space.
    view: Arc<StageView>,
    /// The vertex fog of that place.
    overrides: Option<Arc<DrawOverrides>>,
}

/// The layers of [`Halo2Frame::solid_stages`] that draw objects of a level.
const CARRIED_LAYERS: [(Halo2Slot, StageId, EntryName); 8] = [
    (Halo2Slot::TexAccum, StageId::TexAccum, entries::TEXACCUM),
    (Halo2Slot::TexAccum, StageId::LightAlbedo, entries::LIGHT_ALBEDO),
    (Halo2Slot::ObjectLightmap, StageId::ObjectLightmap, entries::OBJECT_LIGHTMAP),
    (Halo2Slot::ObjectLightmap, StageId::ObjectLightmap, entries::PRT),
    (Halo2Slot::Environment, StageId::Environment, entries::ENVIRONMENT),
    (Halo2Slot::Environment, StageId::DecalLayer, entries::DECAL_LAYER),
    (Halo2Slot::SelfIllumination, StageId::SelfIllumination, entries::SELF_ILLUMINATION),
    (Halo2Slot::Overlay, StageId::Overlay, entries::OVERLAY),
];

/// The view's vertex fog for what `place` puts into the world.
fn sky_fog(cx: &FrameContext<'_>, place: &SkyPlace) -> Option<Arc<DrawOverrides>> {
    let rows = place.fog_rows(&cx.game.halo2()?.fog.atmosphere);
    let values = vec![(None, "u_h2_fog", OverrideValue::Rows(rows.into()))];
    Some(Arc::new(DrawOverrides { values, ..DrawOverrides::default() }))
}

fn into_texaccum(stage: StageDesc) -> StageDesc {
    StageDesc {
        targets: TargetSet { color: vec![TargetRef::Frame(TargetId::TexAccum)], ..on_picture() },
        reads: Vec::new(),
        ..stage
    }
}

/// Empty part lists for `slots`: a stage with them leaves those out. `None`:
/// there are none.
fn nothing_of(slots: impl Iterator<Item = u32>) -> Option<Arc<StageParts>> {
    let nothing: Arc<[u16]> = Arc::default();
    let mut parts: Vec<(u32, Arc<[u16]>)> = slots.map(|slot| (slot, Arc::clone(&nothing))).collect();
    if parts.is_empty() {
        return None;
    }
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    parts.dedup_by_key(|(slot, _)| *slot);
    Some(Arc::new(StageParts(parts)))
}

/// The world's separate effect providers feed Halo 2's one transparent
/// queue. Weather's per-palette plate/particle stages retain their own slot.
fn join_transparent_effects(stages: &mut Vec<StageDesc>) {
    let mut effects = Vec::new();
    let mut reads = Vec::new();
    stages.retain_mut(|stage| {
        if stage.id != StageId::Transparents {
            return true;
        }
        let StageKind::Draw(draw) = &mut stage.kind else { return true };
        if draw.select.tags != DrawableTags::default() || draw.effects.is_empty() {
            return true;
        }
        effects.append(&mut draw.effects);
        reads.append(&mut stage.reads);
        false
    });
    if let Some(stage) = stages.iter_mut().find(|stage| stage.id == StageId::Transparents)
        && let StageKind::Draw(draw) = &mut stage.kind
    {
        draw.effects.extend(effects);
        for read in reads {
            if !stage.reads.contains(&read) {
                stage.reads.push(read);
            }
        }
    }
}

impl GameFrame for Halo2Frame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for layer in [&mut self.skies, &mut self.objects].into_iter().flatten() {
            FrameFeature::<Halo2Game>::step(layer, cx, sim);
        }
        self.features.list.step(cx, sim);
        self.prt.light(cx.world.objects);
    }

    fn owned_skies(&self, eyes: &[([f32; 3], Option<ClusterReference>)]) -> OwnedSkies {
        self.fog_level().map(|level| OwnedSkies::seen_by(level, eyes.iter().copied())).unwrap_or_default()
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel {
        let view = &cx.input.view;
        let mut fog = None;
        // Without a level, or with every cluster shown, the frustum decides
        // alone. Before the camera has been in a cluster nothing draws.
        let mut visible = walk_level(cx, cluster, |start| {
            let here = fog.insert(self.fog(view, Some(start)));
            // Opaque fog brings the far plane of the walk nearer, never the
            // picture's (`0x801C70` to `0x801C91`, used by `0x80C8A0`).
            fog_walk_limit(here)
        });
        // A level's decorators come by their octree leaf, not by a cluster. The
        // set is what both their opaque and their transparent draws read.
        if let Some(cells) = &self.decorator_cells {
            visible.set.instances.retain(|&(slot, _)| !cx.world.instance(slot).tags.intersects(DrawableTags::DECORATOR));
            if !visible.clusters.is_empty() {
                visible.set.instances.extend(cull_from(cx.world, cx.input, view, cells.gather(view).into_iter()).instances);
            }
            visible.set.members = OnceLock::new();
        }
        if let Some(skies) = &self.skies {
            let fog = fog.unwrap_or_else(|| self.fog(view, visible.start));
            let sky = Self::sky(&fog, visible.outside);
            skies.show_sky(&mut visible, sky);
        }
        let with_sky = match (cx.world.assets.visibility.as_deref(), self.fog_level()) {
            (Some(level), Some(fog)) => fog.visible_sky_owner(visible.camera_cluster())
                .map(|(owner, _)| level.collect_with_sky(cx.world, cx.input, owner, &mut visible)).unwrap_or_default(),
            _ => Vec::new(),
        };
        // Their fades and levels of detail are those of where they really stand
        // (0x6732C0, 0x81B3F0).
        if let Some(state) = state.halo2_mut()
            && let Some(objects) = &self.objects
        {
            state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
        }
        if let Some(shields) = &self.shields {
            let shown = cx.input.studio.as_deref().is_none_or(|studio| studio.switches.shield);
            shields.submit(cx.world, shown, &mut visible.set);
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        let again = self.submitted_again(cx, &visible.set);
        if !again.is_empty() {
            visible.set.instances.extend(again);
            // What the set has worked out was of the shorter list.
            visible.set.members = OnceLock::new();
        }
        if let Some(state) = state.halo2_mut() {
            state.prt = self.prt.rows(cx, &visible.set);
        }
        if !with_sky.is_empty() {
            let objects = cx.world.objects.objects();
            let root = |slot: u32| Some(objects.get(cx.world.instance(slot).object?)?.root);
            visible.set.part_with_sky(|slot| root(slot).is_some_and(|root| with_sky.contains(&root)));
        }
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
        let mut out = Halo2View::default();
        if let Some(state) = state.halo2_mut() {
            for layer in [&self.skies, &self.objects].into_iter().flatten() {
                FrameFeature::<Halo2Game>::view(layer, cx, state, &mut out);
            }
            // Warm-up supplies an all-parts set without invoking `visible`.
            out.prt = if state.prt.is_empty() {
                self.prt.rows(cx, &visible.set)
            } else {
                Arc::clone(&state.prt)
            };
            if self.assembly.is_some() {
                let fog = self.fog(&cx.input.view, visible.start);
                out.sky = Self::sky(&fog, visible.outside);
            }
            self.features.list.view(cx, state, &mut out);
            out.planar = planar_side(out.fog.render.as_deref());
        }
        GameView::Halo2(Box::new(out))
    }

    fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc {
        match cx.input.color {
            Some(color) if color != DebugColor::Game => plain_level_frame(cx, color),
            Some(_) | None => self.compose(cx, false),
        }
    }

    fn warm(&self, cx: &FrameContext<'_>, images: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc {
        self.features.list.images(cx, images);
        self.compose(cx, true)
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> {
        None
    }

    fn new_view_state(&self) -> GameViewState {
        GameViewState::Halo2(Box::default())
    }

    fn editor(&self) -> Option<Arc<dyn WorldEditor>> {
        self.editor.clone()
    }

    fn layers(&self) -> AvailableLayers {
        self.available
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        for layer in [&mut self.skies, &mut self.objects].into_iter().flatten() {
            FrameFeature::<Halo2Game>::edited(layer, cx, edit);
        }
        self.features.list.edited(cx, edit);
        if let Some(shields) = &mut self.shields {
            shields.follow(edit);
        }
        if !edit.moved_only {
            let assets = cx.world.assets;
            self.surfaces = Surfaces::of(cx.world.instances.iter(), &assets.meshes, &assets.materials);
            self.available = self.features.available(cx.world.instances.iter().map(|(_, instance)| instance));
            self.prt.gather(&self.surfaces, cx.world.objects);
        }
        self.prt.light(cx.world.objects);
    }

    /// What a load has to say goes to `LoadCx::note`.
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
}

// ---------------------------------------------------------- stages in general

fn transparent_tags(world: bool, decorators: bool) -> DrawableTags {
    let mut tags = DrawableTags::PARTICLES;
    if world {
        tags = tags.union(WORLD).union(DrawableTags::SHIELD);
    }
    if decorators {
        tags = tags.union(DrawableTags::DECORATOR);
    }
    tags
}

fn on_picture() -> TargetSet {
    TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

/// What a pass of layer 1 finds in the target where nothing draws.
const TEXACCUM_CLEAR: ClearValues = ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None };

fn draw(entry: EntryName, tags: DrawableTags, pass: PassFilter) -> DrawStage {
    DrawStage { select: Select { tags, pass }, entry, ..DrawStage::default() }
}

/// A stage on the picture. Its materials may sample the layers before it; the
/// frame graph counts a read only where one does.
pub(crate) fn layer_stage(id: StageId, mut draw: DrawStage) -> StageDesc {
    if id == StageId::Overlay {
        // An overlay can also use a picture extern. Like the transparent
        // queue, copy only when the ordered draws ask for it.
        draw.copy_before.extend([CopyWhen::EachDraw, CopyWhen::EachGroup].map(|when| {
            CopyBefore { from: TargetRef::Ldr, to: FRAME_COPY_TARGET, when }
        }));
    }
    let mut reads = [TargetId::TexAccum, TargetId::Behind, TargetId::DepthAsColor].map(|id| (TargetRef::Frame(id), Read::Material)).to_vec();
    if draw.copy_before.iter().any(|copy| copy.to == WATER_REFRACTION_TARGET) {
        reads.push((WATER_REFRACTION_TARGET, Read::Material));
    }
    StageDesc { targets: on_picture(), reads, ..StageDesc::draw(id, draw) }
}

/// The copies of the picture that a pass may ask for: `GLOBAL particle
/// distortion` before every draw (`0xA7E160`, `0xA7D3D0`), `GLOBAL active camo`
/// once for each object (`0x81F1B0`), `GLOBAL water refraction` once a frame, at
/// its first user (`0x811790`).
fn copies() -> Vec<CopyBefore> {
    let copy = |when, target| CopyBefore { from: TargetRef::Ldr, to: TargetRef::Frame(target), when };
    vec![copy(CopyWhen::EachDraw, TargetId::Behind), copy(CopyWhen::EachGroup, TargetId::Behind), copy(CopyWhen::Once, TargetId::SecondCopy)]
}

/// The visible level less everything but `slots`.
fn subset(visible: &VisibleLevel, slots: &[(u32, f32)]) -> VisibleSet {
    let mut parts: Vec<(u32, Arc<[u16]>)> =
        slots.iter().filter_map(|(slot, _)| Some((*slot, Arc::clone(visible.set.parts_of(*slot)?)))).collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    VisibleSet::new(slots.to_vec(), parts)
}

/// The frame's own view of `slots` alone.
fn view_of(cx: &FrameContext<'_>, slots: &[(u32, f32)]) -> Arc<StageView> {
    Arc::new(StageView { view: cx.input.view, visible: Some(subset(cx.visible, slots)), viewport: None })
}

/// The stages of one hologram group, which `group` shows. `render_hologram_group`
/// (tool `0x8E0040`) first copies the picture (`0xB0A820`), then draws the
/// group's layers (`0x8D9B20`): the copy holds what is behind the group, and
/// the hologram shader, drawn last, blends that copy over the group's own
/// layers.
fn hologram_group_stages(group: &Arc<StageView>, fog: Vec<(EntryName, Arc<StageView>)>, reader: bool) -> Vec<StageDesc> {
    let mut stages = Vec::new();
    let background = TargetRef::Frame(TargetId::HologramBackground);
    if reader {
        stages.push(StageDesc::copy(StageId::HologramCopy, TargetRef::Ldr, background));
    }
    let opaque = entries::HOLOGRAM_GROUP_SOLID.iter().map(|&(world, entry)| (world, entry, Arc::clone(group)));
    let fog = fog.into_iter().map(|(entry, view)| (entries::FOG_LAYER_PLANAR, entry, view));
    let transparent = entries::HOLOGRAM_GROUP_TRANSPARENT.iter().map(|&(world, entry)| (world, entry, Arc::clone(group)));
    for (world, entry, view) in opaque.chain(fog).chain(transparent) {
        let (order, pass) = if world == entries::TRANSPARENT {
            (DrawOrder::Halo2Transparents, PassFilter::Transparent)
        } else {
            (DrawOrder::BackToFront, PassFilter::All)
        };
        let drawn = DrawStage { order, ..draw(entry, DrawableTags::OBJECT.union(DrawableTags::SHIELD), pass) };
        let mut stage = StageDesc { view: Some(view), ..layer_stage(StageId::Hologram, drawn) };
        if world == entries::TEXACCUM {
            stage.targets.color = vec![TargetRef::Frame(TargetId::TexAccum)];
            stage.reads.clear();
        } else if reader && entry == entries::HOLOGRAM_GROUP_MASK {
            stage.reads.push((background, Read::Sample));
        }
        stages.push(stage);
    }
    stages
}

/// The stages of one camouflage node: `members` shows all of its members,
/// `solid` those that are not camouflaged in full. MCC Sapien's node callback
/// (0x81F1B0) first copies the picture (0xA69F10), so the camouflage reads what
/// is behind the node, then takes the sections of each member (0x82B460). One
/// whose camouflage byte (`+76h`) is FFh gives layer 15 alone (0x8000), any
/// other the layers of mask 0x11818E (1, 2, 3, 7, 8, 15, 16, 20), one of a
/// hologram group that joined the node too; and all of them the camouflage's
/// layer 18 (0x40000; the choice is 0x82B5E8 to 0x82B603). They are flushed in
/// [`entries::CAMOUFLAGE_GROUP_SOLID`]'s order, then the fog, the camouflage
/// and the transparents.
fn camouflage_node_stages(solid: &Arc<StageView>, members: &Arc<StageView>, fog: Vec<(EntryName, Arc<StageView>)>) -> Vec<StageDesc> {
    let mut stages = vec![StageDesc::copy(StageId::BehindCopy, TargetRef::Ldr, TargetRef::Frame(TargetId::Behind))];
    let solid = entries::CAMOUFLAGE_GROUP_SOLID.iter().map(|&(world, entry)| (world, entry, Arc::clone(solid)));
    let fog = fog.into_iter().map(|(entry, view)| (entries::FOG_LAYER_PLANAR, entry, view));
    let (camo, transparent) = (entries::CAMOUFLAGE_GROUP_CAMO, entries::CAMOUFLAGE_GROUP_TRANSPARENT);
    let last = [(camo.0, camo.1, Arc::clone(members)), (transparent.0, transparent.1, Arc::clone(members))];
    for (world, entry, view) in solid.chain(fog).chain(last) {
        let (order, pass) = if world == entries::TRANSPARENT {
            (DrawOrder::Halo2Transparents, PassFilter::Transparent)
        } else if world == entries::ACTIVE_CAMO {
            (DrawOrder::BackToFront, PassFilter::Opaque)
        } else {
            (DrawOrder::BackToFront, PassFilter::All)
        };
        let drawn = DrawStage { order, ..draw(entry, DrawableTags::OBJECT.union(DrawableTags::SHIELD), pass) };
        let mut stage = StageDesc { view: Some(view), ..layer_stage(StageId::Camo, drawn) };
        if world == entries::TEXACCUM {
            stage.targets.color = vec![TargetRef::Frame(TargetId::TexAccum)];
            stage.reads.clear();
        } else if world == entries::ACTIVE_CAMO {
            // The camouflage samples the node's copy. Its material names the
            // copy as the frame-copy target, which a plan counts only where the
            // stage itself copies before its draws (`frame_inputs` leaves it
            // out); the node copied once, at its start, so the stage says so.
            for (target, how) in &mut stage.reads {
                if *target == TargetRef::Frame(TargetId::Behind) {
                    *how = Read::Sample;
                }
            }
        }
        stages.push(stage);
    }
    stages
}

/// Whether the render model of `definition` has a `PRT info`.
fn has_transfer(tags: &Tags, definition: &ObjectDefinition) -> bool {
    let Some(model) = &definition.model else { return false };
    tags.tag(&model.render_model).is_ok_and(|tag| !tag.root().elements("PRT info").is_empty())
}

/// The sphere that a model group is placed by: that of the object at the root
/// of `object`'s family, which its submission reads (0x67331D to 0x673338) and
/// hands down to its children (0x672D03).
fn root_sphere(states: &ObjectStates, object: ObjectIndex) -> BoundingSphere {
    let root = states.objects().get(object).map_or(object, |object| object.root);
    states.row(root).sphere
}

/// The order 0x6735D0 submits the view's object `collection` in: it first
/// brings the objects whose render model has a `PRT info` to the front, each
/// changing places with what stands there (0x6735F0 to 0x67367D, 0x791700).
fn submission_order(mut collection: Vec<ObjectIndex>, transfers: impl Fn(ObjectIndex) -> bool) -> Vec<ObjectIndex> {
    let mut front = 0;
    for at in 0..collection.len() {
        if transfers(collection[at]) {
            collection.swap(front, at);
            front += 1;
        }
    }
    collection
}

/// `object` after all it hangs on, the root first.
pub(crate) fn family_path(objects: &LevelObjects, object: ObjectIndex) -> Vec<ObjectIndex> {
    let mut path = vec![object];
    let mut at = object;
    while let Some(parent) = objects.get(at).and_then(|object| object.parent).filter(|parent| !path.contains(parent)) {
        path.push(parent);
        at = parent;
    }
    path.reverse();
    path
}

/// Whether only the camera's collection holds `object`: it, or what it hangs
/// on, is camouflaged. The collection of a light (type 1) or of an object's
/// shadow (type 2) submits no such object, and nothing that hangs on it
/// (`0x6732C0` tests flag 2 of `0x81D150`), so it takes no light, casts into no
/// map and has no shadow of its own.
pub(crate) fn camera_alone_sees(input: &ViewInput, states: &ObjectStates, object: ObjectIndex) -> bool {
    family_path(states.objects(), object).into_iter().any(|object| object.at() < states.len() && input.camouflage(states.row(object)) > 0.0)
}

/// Sorts the objects of one family as they are submitted: an object before its
/// children (0x672CCE to 0x672E1E), and of these the one attached last first
/// (it becomes the first child, 0x9C7384 to 0x9C738D).
fn submission_place(path: Vec<ObjectIndex>) -> Vec<Reverse<ObjectIndex>> {
    path.into_iter().map(Reverse).collect()
}

/// What decides an object's group.
#[derive(Debug, Clone, Copy)]
struct FamilyMember {
    object: ObjectIndex,
    /// Its own hologram shader runs.
    hologram: bool,
    /// It draws camouflaged, by itself or with what it hangs on.
    camouflaged: bool,
    /// The camouflage is its own.
    own_camouflage: bool,
    /// A weapon with a `multiplayer weapon type` (0x674660).
    leaves_camouflage: bool,
}

/// The group an object is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Membership {
    kind: GroupKind,
    /// The object the group was made for.
    owner: ObjectIndex,
    /// How many times a camouflage node draws the object ([`group_of`]).
    draws: usize,
}

/// The group of the last of `family` (the root first, each hanging on the one
/// before). A child is submitted with its parent's data, its group too
/// (0x672D03 to 0x672D10), and makes one only where it has none (0x672923,
/// 0x672AF3); a multiplayer objective leaves a camouflage group (0x672D12 to
/// 0x672D49). An object that is both is in a hologram group: that is made
/// first (type 3, 0x672950), and its node (0x81F4E0) never draws the
/// camouflage layer 18.
///
/// An object is submitted once by itself (0x672CC9, or with its camouflage in
/// place of that, 0x672CBB), once more with its hologram shader (0x67299C), and
/// once with each hologram shader and camouflage of what it hangs on, since
/// those submissions take the children along (0x672B5C, 0x672B74, 0x672982).
/// All are sections of the same group and of the same render state (0x81A900
/// finds it by the object, and one without a shader leaves its camouflage byte
/// as it is, 0x81E977), and a camouflage node draws every section with the
/// object's own shaders (no flag 0x8000, 0x82B633 to 0x82B640). So what a
/// camouflaged object carries draws twice there.
fn group_of(family: impl Iterator<Item = FamilyMember>) -> Option<Membership> {
    submissions(family).0
}

/// [`group_of`], and how many times the world's layers draw the object: once
/// where it has no group, and once more for each submission with a camouflage
/// group that a multiplayer objective, itself or one it hangs on, leaves. The
/// objective is still submitted with those, without group and shader (0x672D2B
/// to 0x672D49), and by itself after them (0x672CCE).
fn submissions(family: impl Iterator<Item = FamilyMember>) -> (Option<Membership>, usize) {
    let mut group: Option<Membership> = None;
    // The submissions so far that take the children along, and those of them
    // that lost their group.
    let mut rounds = 0;
    let mut world = 0;
    for member in family {
        if member.leaves_camouflage && group.is_some_and(|group| group.kind == GroupKind::Camouflage) {
            world += rounds;
            (group, rounds) = (None, 0);
        }
        let own = if member.hologram {
            Some(GroupKind::Hologram)
        } else {
            member.camouflaged.then_some(GroupKind::Camouflage)
        };
        let draws = 1 + rounds + usize::from(member.hologram);
        let (kind, owner) = match group {
            Some(group) => (Some(group.kind), group.owner),
            None => (own, member.object),
        };
        group = kind.map(|kind| Membership { kind, owner, draws });
        rounds += usize::from(member.hologram) + usize::from(member.own_camouflage);
    }
    (group, world + usize::from(group.is_none()))
}

/// An instance of an object in a group, as a camouflage node draws it: with
/// the object's own shaders, so the covers of its hologram are not among them,
/// but those of its shield are, whose submissions have flag 0x8000 (0x672C11,
/// 0x672C83; 0x82B639).
#[derive(Debug, Clone, Copy, PartialEq)]
struct NodeSlot {
    slot: u32,
    fade: f32,
    /// The first round that draws it: 0, and 1 for a shield's cover, which is
    /// submitted after the camouflage (0x672B87) and before the children by
    /// themselves (0x672CCE).
    first: usize,
    /// The round after the last. [`Membership::draws`] for the object itself.
    draws: usize,
    /// It is not camouflaged in full: its solid layers draw too.
    solid: bool,
}

/// The instances a camouflage node draws of one group, once for each
/// submission. `solid_only`: those whose solid layers draw.
fn node_draws(slots: &[NodeSlot], solid_only: bool) -> impl Iterator<Item = (u32, f32)> {
    let rounds = slots.iter().map(|slot| slot.draws).max().unwrap_or(0);
    // An object's shield is submitted before the object by itself.
    let of_round = move |round| {
        [true, false].into_iter().flat_map(move |cover| {
            slots.iter().filter(move |slot| (slot.first > 0) == cover && (slot.first..slot.draws).contains(&round) && (slot.solid || !solid_only))
        })
    };
    (0..rounds).flat_map(of_round).map(|slot| (slot.slot, slot.fade))
}

/// Whether a camouflage `amount` is FFh as the byte of a render state: it is
/// 256 times the amount, cut, and at most 255 (0x81E983 to 0x81E9AC).
fn in_full(amount: f32) -> bool {
    amount * 256.0 >= 255.0
}

/// What a model group is made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    /// Type 1, "active camo group" (0x672B27).
    Camouflage,
    /// Type 3 (0x672950).
    Hologram,
}

/// What the node pass reads of one model group (0x81E390): its sort key, the
/// center of its object and the screen extents of the object's sphere. The
/// submission writes them for each section it adds (0x81E4A0 at 0x81E78C to
/// 0x81E7D6), all from the object: the key is the center's distance along the
/// view (0x672A03 to 0x672A46), the extents
/// `render_camera_world_sphere_to_screen_extents` (0x7F9E30) of the center
/// and radius (`+194h`, `+1A0h`), but for a camouflaged submission whose
/// model asks for the whole screen or none ([`CamouflageMerge`]).
#[derive(Debug, Clone, Copy, PartialEq)]
struct GroupPlace {
    kind: GroupKind,
    key: f32,
    center: [f32; 3],
    /// Left, right, bottom, top, in tangents of the view.
    extents: [f32; 4],
}

impl GroupPlace {
    fn of(kind: GroupKind, frame: &ViewFrame, sphere: BoundingSphere) -> Self {
        let key = dot(frame.forward, minus(sphere.center, frame.eye));
        Self { kind, key, center: sphere.center, extents: sphere_screen_extents(frame, sphere) }
    }

    /// With the extents `merge` gives a camouflaged submission (0x81E77B to
    /// 0x81E813).
    fn merging(self, merge: CamouflageMerge) -> Self {
        let extents = match merge {
            CamouflageMerge::BySphere => self.extents,
            CamouflageMerge::Never => [-f32::MAX, f32::MAX, -f32::MAX, f32::MAX],
            CamouflageMerge::Always => [f32::MAX, -f32::MAX, f32::MAX, -f32::MAX],
        };
        Self { extents, ..self }
    }
}

/// What a model's `flags` say of a camouflaged object joining others in a
/// camouflage node. MCC Sapien's object submission (0x81D150, 0x81D4A5 to
/// 0x81D4EC) sets `+16Ch` bit 3 for `active camo never merge` (or a first
/// person object) and bit 4 for `active camo always merge` (never in first
/// person); 0x670E70 hands them to the group writer 0x81E4A0 (0x671267,
/// 0x67148E), which gives bit 3 extents of the whole screen, which meet every
/// group's, and else bit 4 empty extents, which meet none (0x81E77B to
/// 0x81E813).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CamouflageMerge {
    #[default]
    BySphere,
    /// `active camo never merge`: it wins over `always merge`.
    Never,
    /// `active camo always merge`.
    Always,
}

impl CamouflageMerge {
    /// From the model `model` (its root).
    fn of_model(model: &TagStruct<'_>) -> Self {
        if model.has_flag("flags", "active camo never merge") {
            Self::Never
        } else if model.has_flag("flags", "active camo always merge") {
            Self::Always
        } else {
            Self::BySphere
        }
    }

    /// From the model that the object's tag names, or the tag itself where it
    /// is a model opened alone.
    fn of_definition(tags: &Tags, definition: &ObjectDefinition) -> Self {
        let Ok(tag) = tags.tag(&definition.tag) else { return Self::default() };
        if tag.key().group == u32::from_be_bytes(*b"hlmt") {
            return Self::of_model(&tag.root());
        }
        let model = tag.root().holder_of("model").and_then(|holder| holder.reference("model"));
        model.and_then(|model| tags.tag(model).ok()).map_or_else(Self::default, |model| Self::of_model(&model.root()))
    }
}

/// `render_camera_world_sphere_to_screen_extents` (H2 Sapien 0x7F9E30, Ares
/// `render_cameras.cpp`) in tangents of the view: the game maps them on to
/// pixels by a scale and an offset that every group shares, which keeps
/// which extents meet. A side whose tangent point is at or behind 0.01 is
/// open; the eye inside the sphere along an axis opens both; a sphere behind
/// the eye has extents that meet nothing.
fn sphere_screen_extents(frame: &ViewFrame, sphere: BoundingSphere) -> [f32; 4] {
    const EPSILON: f32 = 0.01;
    let offset = minus(sphere.center, frame.eye);
    let [i, j, k] = [dot(offset, frame.right), dot(offset, frame.up), dot(offset, frame.forward)];
    let r = sphere.radius;
    if k + r <= EPSILON {
        return [f32::MAX, -f32::MAX, f32::MAX, -f32::MAX];
    }
    let axis = |a: f32| -> [f32; 2] {
        let root = a * a + k * k - r * r;
        if root <= EPSILON * EPSILON {
            return [-f32::MAX, f32::MAX];
        }
        let sroot = root.sqrt();
        let denom = r / (a * a + k * k);
        let (a0, z0) = (a - (a * r + k * sroot) * denom, k - (k * r + a * sroot) * denom);
        let (a1, z1) = (a - (a * r - k * sroot) * denom, k - (k * r - a * sroot) * denom);
        [if z0 > EPSILON { a0 / z0 } else { -f32::MAX }, if z1 > EPSILON { a1 / z1 } else { f32::MAX }]
    };
    let [x0, x1] = axis(i);
    let [y0, y1] = axis(j);
    [x0, x1, y0, y1]
}

/// Whether two screen extents meet, as 0x81FB20 tests them (0x81FD4B to
/// 0x81FD70): strictly, on both axes.
fn extents_meet(a: [f32; 4], b: [f32; 4]) -> bool {
    a[1] > b[0] && a[3] > b[2] && b[1] > a[0] && b[3] > a[2]
}

/// One node of camouflage groups.
#[derive(Debug, Clone, PartialEq)]
struct CamouflageNode {
    /// Places in the frame's groups, the first the node was made for.
    members: Vec<usize>,
    /// The nearest member's key.
    key: f32,
    /// The middle of the members' centers' bounds.
    center: [f32; 3],
}

/// The nodes 0x81FB20 makes of the frame's model groups, in group order: one
/// for each camouflage group no node has taken yet, which takes every group
/// not yet taken, of any type, whose extents meet no member's (a frame has at
/// most 32 groups, 0x81E6F9, so a node never passes the 32 of 0x81FD7A). A
/// hologram group so taken is still a node of its own as well (0x8201E4: the
/// taken set is 0x81FB20's own).
///
/// A seed is taken where 0x82BFD0 equals the pass's argument: 0x82BFD0 is true
/// for a group whose visible sections are all of a first person object (section
/// record `+0Ch` bit 10, 0x82C0FA, set at 0x671083 from `info.first_person`).
/// The world's transparent pass (0x820146) asks with 0 and draws its nodes at
/// 0x802867. The first person pass 0x8008A0, which ends the frame (0x802A6F)
/// with the list empty again (0x802A51), flushes twice (0x82E860): the first
/// time it asks with 1 and draws those nodes (0x82EB77); the second time it
/// asks with 0, which makes the world's nodes once more, but it returns after
/// layer 16 (0x82EAA6) and nothing draws them. So the world's groups are drawn
/// once, and as a preview has no first person object, every camouflage group
/// is a seed here.
fn camouflage_nodes(groups: &[GroupPlace]) -> Vec<CamouflageNode> {
    let mut taken = vec![false; groups.len()];
    let mut nodes = Vec::new();
    for seed in 0..groups.len() {
        if groups[seed].kind != GroupKind::Camouflage || taken[seed] {
            continue;
        }
        taken[seed] = true;
        let mut members = vec![seed];
        let (mut key, mut low, mut high) = (groups[seed].key, groups[seed].center, groups[seed].center);
        for candidate in 0..groups.len() {
            if taken[candidate] {
                continue;
            }
            let place = &groups[candidate];
            if members.iter().any(|&member| extents_meet(place.extents, groups[member].extents)) {
                continue;
            }
            taken[candidate] = true;
            members.push(candidate);
            key = key.min(place.key);
            for axis in 0..3 {
                low[axis] = low[axis].min(place.center[axis]);
                high[axis] = high[axis].max(place.center[axis]);
            }
        }
        let center = std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5);
        nodes.push(CamouflageNode { members, key, center });
    }
    nodes
}

/// The color the picture is cleared to, from the clear color of the fog or the
/// sky. The one clear is the window's (`0x910670`); its color is packed to
/// bytes on the way (M `0x4B7E50`) with an alpha of 0.
fn clear_color(rgb: [f32; 3]) -> [f64; 4] {
    let [r, g, b] = rgb_color_to_pixel32_halo2(rgb.map(|channel| channel.clamp(0.0, 1.0))).map(|byte| f64::from(byte) / 255.0);
    [r, g, b, 0.0]
}

fn fog_walk_limit(fog: &Halo2RenderFog) -> WalkLimit {
    let planes = CameraRules::HALO2;
    let far = fog.view_max_distance.filter(|far| far.is_finite() && *far > planes.near && planes.far.is_none_or(|limit| *far < limit));
    WalkLimit { far, portals: true }
}

// ------------------------------------------------------- what the world holds

/// The features of the frame and what hides each.
#[derive(Default)]
pub(super) struct Halo2Features {
    list: FeatureList<Halo2Game>,
    layers: Vec<Layer>,
}

impl Halo2Features {
    /// Nothing for a feature the world does not have. The order of the calls is
    /// the drawing order inside a slot. `layer` `None`: nothing hides it.
    pub(super) fn push(&mut self, layer: Option<Layer>, feature: Option<impl FrameFeature<Halo2Game> + 'static>) {
        if let Some(feature) = feature {
            self.layers.extend(layer);
            self.list.push(layer, feature);
        }
    }

    /// What the menu may list. The transparents have no instances of their own:
    /// they are parts of everything.
    fn available<'a>(&self, instances: impl Iterator<Item = &'a Instance>) -> AvailableLayers {
        let own = self.layers.iter().copied().chain([Layer::Transparents]);
        available(Some(GameId::Halo2), instances.map(|instance| instance.layer).chain(own))
    }
}

/// What the materials of an object can draw besides the usual layers.
#[derive(Clone, Copy, Default)]
struct Answers {
    group_reader: bool,
    camouflage: bool,
    transfer: bool,
}

impl Answers {
    fn add(&mut self, entry: EntryName) {
        match entry {
            entries::ACTIVE_CAMO => self.camouflage = true,
            entries::PRT => self.transfer = true,
            entries::HOLOGRAM_GROUP_MASK => self.group_reader = true,
            _ => {}
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            group_reader: self.group_reader || other.group_reader,
            camouflage: self.camouflage || other.camouflage,
            transfer: self.transfer || other.transfer,
        }
    }
}

/// What the frame has to know of the world's materials: found by the load and
/// again after an edit, never while drawing.
struct Surfaces {
    /// By object.
    answers: Vec<Answers>,
    group_readers: BTreeMap<u32, Vec<u16>>,
    /// The instances of each object that are lit by stored radiance transfer.
    transfer: BTreeMap<ObjectIndex, Vec<u32>>,
    /// Entries with a pass that blends or leaves the depth alone.
    blended: HashSet<EntryName>,
}

impl Surfaces {
    fn of<'a>(instances: impl Iterator<Item = (u32, &'a Instance)>, meshes: &[MeshEntry], materials: &[MaterialEntry]) -> Self {
        let mut blended = HashSet::new();
        let of_material: Vec<Answers> = materials
            .iter()
            .map(|material| {
                let mut answers = Answers::default();
                material.passes.passes(&mut |entry, _, pass| {
                    answers.add(entry);
                    if pass.state.blend[0] != BlendKey::NONE || !pass.state.depth_write {
                        blended.insert(entry);
                    }
                });
                answers
            })
            .collect();
        let mut answers: Vec<Answers> = Vec::new();
        let mut group_readers = BTreeMap::new();
        let mut transfer: BTreeMap<ObjectIndex, Vec<u32>> = BTreeMap::new();
        for (slot, instance) in instances {
            let covers = instance.tags.intersects(DrawableTags::SHIELD);
            let Some(object) = instance.object.filter(|_| covers || instance.tags.intersects(DrawableTags::OBJECT)) else { continue };
            let Some(mesh) = meshes.get(instance.mesh.0 as usize) else { continue };
            let parts = mesh.desc.parts.iter().filter_map(|part| of_material.get(part.material.0 as usize));
            let found = parts.fold(Answers::default(), |all, part| all.union(*part));
            if found.group_reader {
                let readers = (0u16..)
                    .zip(&mesh.desc.parts)
                    .filter_map(|(part, mesh_part)| of_material.get(mesh_part.material.0 as usize)?.group_reader.then_some(part))
                    .collect();
                group_readers.insert(slot, readers);
            }
            if covers {
                // The object's own shaders say what the object does.
                continue;
            }
            if found.transfer {
                transfer.entry(object).or_default().push(slot);
            }
            if answers.len() <= object.at() {
                answers.resize(object.at() + 1, Answers::default());
            }
            answers[object.at()] = answers[object.at()].union(found);
        }
        Self { answers, group_readers, transfer, blended }
    }

    fn answers(&self, object: ObjectIndex) -> Answers {
        self.answers.get(object.at()).copied().unwrap_or_default()
    }

    fn group_reads(&self, cx: &FrameContext<'_>, slots: &[(u32, f32)]) -> bool {
        slots.iter().any(|&(slot, _)| {
            let Some(readers) = self.group_readers.get(&slot) else { return false };
            let chosen = match cx.visible.set.parts_of(slot) {
                Some(parts) => parts,
                None => match &cx.world.instance(slot).parts {
                    PartChoice::All => return true,
                    PartChoice::Some(parts) => parts,
                    PartChoice::None => return false,
                },
            };
            readers.iter().any(|part| chosen.contains(part))
        })
    }

    /// Front to back spares the pixels behind, but only draws that cover each
    /// other can change places: a pass that blends, or that leaves the depth to
    /// another, keeps the order of the shader's layers.
    fn order(&self, entry: EntryName) -> DrawOrder {
        if self.blended.contains(&entry) { DrawOrder::BackToFront } else { DrawOrder::FrontToBack }
    }
}

/// The overlay shaders in view, by the object that wears them.
#[derive(Default)]
struct Overlays {
    holograms: BTreeMap<ObjectIndex, Vec<(u32, f32)>>,
    /// The shield's two.
    shields: BTreeMap<ObjectIndex, Vec<(u32, f32)>>,
    /// The objects whose own hologram shader runs.
    running: HashSet<ObjectIndex>,
}

impl Shown {
    /// The hologram group made for `owner`.
    fn hologram(&mut self, owner: ObjectIndex) -> &mut Vec<(u32, f32)> {
        let at = self.holograms.iter().position(|(known, _)| *known == owner).unwrap_or_else(|| {
            self.holograms.push((owner, Vec::new()));
            self.holograms.len() - 1
        });
        &mut self.holograms[at].1
    }
}

/// What of the instances in view draws apart from the others, each with its
/// fade.
#[derive(Default)]
struct Shown {
    sky: Vec<(u32, f32)>,
    /// By the object a group was made for, which its children join
    /// ([`group_of`]).
    holograms: Vec<(ObjectIndex, Vec<(u32, f32)>)>,
    camouflaged: BTreeMap<ObjectIndex, Vec<(u32, f32)>>,
    /// What a camouflage node draws of each group, by the same objects.
    in_node: BTreeMap<ObjectIndex, Vec<NodeSlot>>,
    /// The objects of [`Self::holograms`] and [`Self::camouflaged`] in the
    /// order their groups are made.
    group_order: Vec<ObjectIndex>,
    /// How each of [`Self::camouflaged`] joins others in a node.
    merges: BTreeMap<ObjectIndex, CamouflageMerge>,
    /// Empty part lists for what is camouflaged: its shader takes the place of
    /// all solid layers; and for what is in a hologram group, which the group
    /// alone draws. `None`: nothing is.
    solid: Option<Arc<StageParts>>,
    /// Empty part lists for what is in a hologram group or a camouflage node,
    /// for the one sorted list of transparents. `None`: nothing is.
    grouped: Option<Arc<StageParts>>,
}

// -------------------------------------------------- planar fog on the surfaces

/// `fog`: `None` while the fog is hidden.
fn planar_side(fog: Option<&Halo2RenderFog>) -> PlanarFogSplit {
    match fog.filter(|fog| fog.mode == FogMode::Planar && fog.planar_separate) {
        Some(fog) if fog.planar.eye_density <= 0.0 => PlanarFogSplit::CameraAbove,
        Some(_) => PlanarFogSplit::CameraBelow,
        None => PlanarFogSplit::Together,
    }
}

/// Which implementation of render layer 16 each part of the level takes.
struct PlanarSplit<'a> {
    level: &'a Halo2FogLevel,
    palette: Option<u16>,
    flags: PlanarFlags,
}

impl<'a> PlanarSplit<'a> {
    fn of(level: &'a Halo2FogLevel, fog: &Halo2RenderFog) -> Self {
        let palette = fog.planar.planar;
        let extends = palette
            .and_then(|index| level.planar_palette.get(usize::from(index))?.as_ref())
            .is_some_and(|entry| entry.extend_infinitely_while_visible);
        let flags = PlanarFlags { separate: fog.planar_separate, above: fog.planar.eye_density <= 0.0, extends };
        Self { level, palette, flags }
    }

    /// The one implementation of the whole level, where it makes no difference
    /// what lies in the fog.
    fn everywhere(&self) -> Option<usize> {
        let inside = self.flags.implementation(true);
        if inside == self.flags.implementation(false) { inside } else { None }
    }

    fn holds(&self, cluster: ClusterReference) -> bool {
        self.palette.is_some_and(|planar| self.level.in_planar_fog(cluster.bsp, cluster.cluster, planar))
    }

    /// The visible instances by implementation.
    ///
    /// A section is in the fog when any cluster that the walk reached it through
    /// is; one that no walk reached goes by its own cluster.
    fn implementations(&self, world: WorldRef<'_>, visible: &VisibleLevel) -> Vec<Option<usize>> {
        let table = world.instances;
        let clusters = visible.clusters.iter().map(|cluster| {
            // What moved after the load is listed by the table, not the level.
            let still = world.assets.clusters.of(*cluster).iter().filter(move |slot| table.clusters_of(**slot).is_none());
            (self.holds(*cluster), still.chain(table.placed_in(*cluster)))
        });
        let inside = reached_in_fog(world.instances.len(), clusters);
        let mut out = vec![None; inside.len()];
        for &(slot, _) in &visible.set.instances {
            let own = || world.instance(slot).cluster.is_some_and(|(bsp, cluster)| self.holds(ClusterReference { bsp, cluster }));
            let inside = inside.get(slot as usize).copied().flatten().unwrap_or_else(own);
            if let Some(implementation) = out.get_mut(slot as usize) {
                *implementation = self.flags.implementation(inside);
            }
        }
        out
    }
}

/// Layer 16 uses the same section flags in the world and in hologram groups.
enum PlanarFogPasses {
    Disabled,
    Warm,
    Everywhere(usize),
    Split(Vec<Option<usize>>),
}

impl PlanarFogPasses {
    fn draws(&self, slots: &[(u32, f32)], mut push: impl FnMut(usize, Option<&[(u32, f32)]>)) {
        match self {
            Self::Disabled => {}
            Self::Warm => {
                for implementation in 0..entries::FOG_LAYER_ENTRIES.len() {
                    push(implementation, None);
                }
            }
            Self::Everywhere(implementation) => push(*implementation, None),
            Self::Split(by_slot) => {
                let mut groups: [Vec<(u32, f32)>; 3] = std::array::from_fn(|_| Vec::new());
                for &(slot, fade) in slots {
                    if let Some(Some(implementation)) = by_slot.get(slot as usize) {
                        groups[*implementation].push((slot, fade));
                    }
                }
                for (implementation, group) in groups.iter().enumerate() {
                    if !group.is_empty() {
                        push(implementation, Some(group));
                    }
                }
            }
        }
    }
}

/// By instance: whether one of the clusters that list it is in the fog. `None`:
/// none of them lists it. `clusters`: in the fog or not, with their instances.
fn reached_in_fog<'s, S: Iterator<Item = &'s u32>>(instances: usize, clusters: impl Iterator<Item = (bool, S)>) -> Vec<Option<bool>> {
    let mut inside: Vec<Option<bool>> = vec![None; instances];
    for (in_fog, slots) in clusters {
        for slot in slots {
            if let Some(known) = inside.get_mut(*slot as usize) {
                *known = Some(known.unwrap_or(false) || in_fog);
            }
        }
    }
    inside
}

// -------------------------------------------------- stored radiance transfer

/// The transfer data of the models that have some, by the path of the render
/// model. An edit's worker adds to it, so that no frame has to read a tag.
#[derive(Clone, Default)]
struct PrtModels(Arc<Mutex<HashMap<String, Arc<H2Prt>>>>);

impl PrtModels {
    fn kept(&self) -> MutexGuard<'_, HashMap<String, Arc<H2Prt>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn of(&self, model: &ObjectModel) -> Option<Arc<H2Prt>> {
        self.kept().get(&model.render_model.path.to_ascii_lowercase()).cloned()
    }

    fn keep(&self, model: &ObjectModel, read: impl FnOnce() -> Option<Arc<H2Prt>>) {
        if self.of(model).is_none()
            && let Some(prt) = read()
        {
            self.kept().insert(model.render_model.path.to_ascii_lowercase(), prt);
        }
    }
}

struct PrtObject {
    object: ObjectIndex,
    slots: Vec<u32>,
    prt: Arc<H2Prt>,
    /// Where the object stood when it was lit, and in which BSP.
    lit_at: Option<([f32; 12], Option<BspIndex>)>,
    lit_time: Option<f64>,
    light: Arc<H2PrtLighting>,
}

/// The objects lit by stored radiance transfer and the light on each.
#[derive(Default)]
struct PrtObjects {
    in_level: bool,
    probes: BTreeMap<BspIndex, Arc<H2Probes>>,
    models: PrtModels,
    objects: Vec<PrtObject>,
    /// A level's, by slot. Its light stands in the world, so all views share
    /// them.
    rows: Arc<[H2PrtRow]>,
}

impl PrtObjects {
    /// Takes the objects of the world anew.
    fn gather(&mut self, surfaces: &Surfaces, states: &ObjectStates) {
        let mut previous: BTreeMap<_, _> = std::mem::take(&mut self.objects).into_iter().map(|row| (row.object, row)).collect();
        self.objects = surfaces
            .transfer
            .iter()
            .filter_map(|(object, slots)| {
                let prt = self.models.of(states.objects().model_of(*object)?)?;
                if let Some(mut row) = previous.remove(object).filter(|row| Arc::ptr_eq(&row.prt, &prt)) {
                    row.slots.clone_from(slots);
                    return Some(row);
                }
                Some(PrtObject { object: *object, slots: slots.clone(), prt, lit_at: None, lit_time: None, light: Arc::default() })
            })
            .collect();
        self.light(states);
        if self.in_level {
            self.refresh_rows();
        }
    }

    /// Lights what moved, and everything while the probes run in a cycle.
    fn light(&mut self, states: &ObjectStates) {
        if !self.in_level {
            return;
        }
        let mut changed = false;
        let time = states.time();
        for lit in &mut self.objects {
            let row = states.row(lit.object);
            let (transform, bsp) = (row.transform, row.cluster.map(|cluster| cluster.bsp));
            let probes = bsp.and_then(|bsp| self.probes.get(&bsp)).or_else(|| self.probes.values().next());
            let cycles = probes.is_some_and(|probes| probes.cycle > 0.0);
            let sampled_at = Some((transform, bsp));
            let sampled_time = cycles.then_some(time);
            if lit.lit_at == sampled_at && lit.lit_time == sampled_time {
                continue;
            }
            lit.lit_at = sampled_at;
            lit.lit_time = sampled_time;
            let light = sample_prt(&lit.prt, probes.map(Arc::as_ref), &transform, time);
            if *lit.light != light {
                lit.light = Arc::new(light);
                changed = true;
            }
        }
        if changed {
            self.refresh_rows();
        }
    }

    fn refresh_rows(&mut self) {
        self.rows = rows_of(self.objects.iter().map(|lit| (lit, Arc::clone(&lit.light), Arc::clone(&lit.light))), |_| true);
    }

    /// The rows of one view. A lone object has no probes: two lights stand in for
    /// them, and where the object shadows itself only the indirect one is left.
    fn rows(&self, cx: &ViewContext<'_>, visible: &VisibleSet) -> Arc<[H2PrtRow]> {
        let Some(studio) = cx.input.studio.as_deref().filter(|_| !self.in_level) else {
            if self.rows.iter().all(|row| visible.contains(row.slot)) {
                return Arc::clone(&self.rows);
            }
            return self.rows.iter().filter(|row| visible.contains(row.slot)).cloned().collect();
        };
        if self.objects.is_empty() {
            return Arc::default();
        }
        let toward = lone_light(studio, &cx.input.view);
        let (lights, ambient) = h2_prt_object_lights(toward);
        let under = |lit: &PrtObject, count: usize| {
            Arc::new(H2PrtLighting { clusters: lit.prt.clusters_lit_by(&lights[..count], ambient), light: toward })
        };
        let lit = self.objects.iter().filter(|lit| lit.slots.iter().any(|&slot| visible.contains(slot)));
        rows_of(lit.map(|lit| (lit, under(lit, 2), under(lit, 1))), |slot| visible.contains(slot))
    }
}

fn sample_prt(prt: &H2Prt, probes: Option<&H2Probes>, transform: &[f32; 12], time: f64) -> H2PrtLighting {
    let sampled = probes.and_then(|probes| h2_prt_lighting(prt, probes, transform, time));
    let mut light = sampled.unwrap_or_else(|| H2PrtLighting { clusters: prt.clusters.clone(), light: prt.light });
    if probes.is_some_and(|probes| probes.cycle > 0.0) {
        // `0x827960` returns before it writes a bump direction while the
        // probe cycle is active.
        light.light = [0.0; 3];
    }
    light
}

fn rows_of<'a>(
    objects: impl Iterator<Item = (&'a PrtObject, Arc<H2PrtLighting>, Arc<H2PrtLighting>)>,
    visible: impl Fn(u32) -> bool,
) -> Arc<[H2PrtRow]> {
    let visible = &visible;
    let mut rows: Vec<H2PrtRow> = objects
        .flat_map(|(object, lit, shadowed)| {
            object.slots.iter().copied().filter(move |&slot| visible(slot)).map(move |slot| H2PrtRow {
                slot, lit: Arc::clone(&lit), shadowed: Arc::clone(&shadowed),
            })
        })
        .collect();
    rows.sort_unstable_by_key(|row| row.slot);
    rows.into()
}

/// The world's editor, which also brings the transfer data of the models that a
/// change places.
struct Halo2Editor {
    editor: Box<dyn WorldEditor>,
    models: PrtModels,
}

impl Halo2Editor {
    fn keep(&self, edit: &WorldEdit, objects: &LevelObjects, tags: &Tags) {
        for (object, _) in &edit.placed {
            if let Some(model) = objects.model_of(*object) {
                // Most models have none, which is no fault of theirs.
                self.models.keep(model, || tags.runtime::<H2Prt>(&model.render_model, &()).ok());
            }
        }
    }
}

impl WorldEditor for Halo2Editor {
    fn prepare(&self, world: &EditView, change: &ScenarioChange, tags: &Tags) -> Result<WorldEdit, EditRefused> {
        let edit = self.editor.prepare(world, change, tags)?;
        self.keep(&edit, &change.level.objects, tags);
        Ok(edit)
    }

    fn complete(&self, world: &EditView, tags: &Tags) -> Result<Option<WorldEdit>, EditRefused> {
        let edit = self.editor.complete(world, tags)?;
        if let Some(edit) = &edit {
            self.keep(edit, world.objects.objects(), tags);
        }
        Ok(edit)
    }

    fn moved(&self, world: &EditView, places: &[(PlacementSlot, PlacementPose)]) -> WorldEdit {
        self.editor.moved(world, places)
    }
}

// ------------------------------------------------------ an object shown alone

/// Toward the light of an object shown alone, (0, 0, 0) with the light off.
fn lone_light(studio: &StudioInput, view: &View) -> [f32; 3] {
    studio_light_direction(studio, view).unwrap_or_else(|| {
        let [x, y, z, _] = DEFAULT_DIRECT_VECTOR;
        unit_or_unchanged([-x, -y, -z])
    })
}

/// The shadow of an object on itself: the matrix that both its stages read, and
/// the map.
struct SelfShadow {
    overrides: Arc<DrawOverrides>,
}

impl SelfShadow {
    /// `None`: no light, no shadow.
    fn of(bounds: &Aabb, toward: [f32; 3]) -> Option<Self> {
        if dot(toward, toward) == 0.0 {
            return None;
        }
        // Both stages use the light matrix. The mask material alone owns
        // the texture binding; the caster has that map attached for writing.
        let overrides = DrawOverrides {
            values: vec![(None, "u_shadow_matrix", OverrideValue::Matrix(shadow_matrix(bounds, toward)))],
            ..DrawOverrides::default()
        };
        Some(Self { overrides: Arc::new(overrides) })
    }

    /// The map, then the stencil: 1 where the light does not reach.
    fn stages(&self, solid: &dyn Fn(StageId, EntryName, DrawableTags) -> StageDesc) -> [StageDesc; 2] {
        let stage = |id, entry| {
            let mut stage = solid(id, entry, DrawableTags::OBJECT);
            if let StageKind::Draw(draw) = &mut stage.kind {
                draw.overrides = Some(Arc::clone(&self.overrides));
            }
            stage
        };
        let map = TargetRef::Frame(TargetId::SelfShadowMap);
        let caster = StageDesc {
            targets: TargetSet { color: Vec::new(), depth: Some(map), inputs: Vec::new() },
            reads: Vec::new(),
            clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None }),
            ..stage(StageId::SelfShadowMap, entries::SHADOW_CASTER)
        };
        let mask = StageDesc {
            reads: vec![(map, Read::Sample)],
            stencil_reference: 1,
            ..stage(StageId::SelfShadowMask, entries::SHADOW_MASK)
        };
        [caster, mask]
    }
}

/// The view from the light: a box around the whole object, a little larger than
/// its sphere. Column major, depths from -1 at the light to 1, as the passes
/// expect them.
fn shadow_matrix(bounds: &Aabb, toward: [f32; 3]) -> [f32; 16] {
    let center = bounds.center();
    let radius = (2.0 * bounds.radius()).max(1e-4) * 0.55;
    let forward = toward.map(|axis| -axis);
    let right = clamped_unit(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let [x, y, z] = [right, up, forward].map(|axis| {
        let [i, j, k] = axis.map(|part| part / radius);
        [i, j, k, -dot(axis, center) / radius]
    });
    [x[0], y[0], z[0], 0.0, x[1], y[1], z[1], 0.0, x[2], y[2], z[2], 0.0, x[3], y[3], z[3], 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_view::{Mat4, invert, look_along, mat_vec};

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)
    }

    #[test]
    fn transparent_queue_respects_the_independent_decorator_switch() {
        let particles = DrawableTags::PARTICLES;
        assert_eq!(transparent_tags(false, false), particles);
        assert_eq!(transparent_tags(false, true), particles.union(DrawableTags::DECORATOR));
        let world = particles.union(WORLD).union(DrawableTags::SHIELD);
        assert_eq!(transparent_tags(true, false), world);
        assert_eq!(transparent_tags(true, true), world.union(DrawableTags::DECORATOR));
    }

    /// The clear color goes through bytes, each the nearest, and its alpha is
    /// 0: water and bloom read that alpha.
    #[test]
    fn the_clear_color_is_rounded_to_bytes() {
        let bytes = |r: f64, g: f64, b: f64| [r / 255.0, g / 255.0, b / 255.0, 0.0];
        assert_eq!(clear_color([0.1, 0.2, 0.3]), bytes(26.0, 51.0, 77.0));
        assert_eq!(clear_color([0.6, 0.0, 1.0]), bytes(153.0, 0.0, 255.0));
        assert_eq!(clear_color([0.999, 2.0, -1.0]), bytes(255.0, 255.0, 0.0));
    }

    /// How many hologram groups a frame of a lone object has, and how many of its
    /// covers are in view.
    fn overlays_of(shot: &mut crate::harness::world_shot::WorldShot) -> [usize; 2] {
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
        let frame = shot.frame(&input);
        // The groups wait inside the stage that sorts them.
        let groups = frame.stages.stages.iter().map(|stage| match &stage.kind {
            StageKind::Draw(draw) => draw.sorted_groups.len(),
            StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => 0,
        }).sum();
        let instances = &shot.preview.world.instances;
        let covers = frame.visible.set.instances.iter().filter(|(slot, _)| instances.get(*slot).tags.intersects(DrawableTags::SHIELD)).count();
        [groups, covers]
    }

    /// MCC Sapien puts an object in a hologram group only for a hologram shader
    /// whose control runs (`0x81D5DB`), and submits the model once more with each
    /// overlay shader that is on (`0x672760`). A group for any other object would
    /// lay its layers over its lights and shadows a second time.
    #[test]
    fn kit_overlay_shaders_draw_only_while_they_are_on() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        const TARTARUS: &str = r"objects\characters\brute\tartarus\brute_tartarus";
        for (group, path, raised, groups) in [
            (b"vehi", r"objects\vehicles\warthog\warthog", None, 0),
            (b"bipd", CHIEF, Some("current_shield_damage"), 0),
            (b"bipd", CHIEF, Some("object_overshield_amount"), 0),
            (b"bipd", TARTARUS, Some("invincibility"), 1),
        ] {
            let Some(mut shot) = WorldShot::object(GameId::Halo2, (group, path)) else { return };
            assert_eq!(overlays_of(&mut shot), [0, 0], "{path} at rest");
            let Some(raised) = raised else { continue };
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let rest = shot.draw(&input).ldr;
            Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of(raised), Some(1.0));
            let [found, covers] = overlays_of(&mut shot);
            assert_eq!(found, groups, "{path} with {raised}");
            assert!(covers > 0, "{path} with {raised}: nothing covers it");
            let shown = shot.draw(&input).ldr;
            let changed = rest.as_chunks::<4>().0.iter().zip(shown.as_chunks::<4>().0).filter(|(a, b)| (0..3).any(|at| a[at].abs_diff(b[at]) > 8)).count();
            assert!(changed > 200, "{path} with {raised}: {changed} pixels changed");
        }
    }

    /// An object in a hologram group is drawn by its group alone: MCC Sapien
    /// gives its own sections the group's index (0x672950) and a layer of the
    /// world draws only sections of no group (0x82010C, 0x82B8B8). Every solid
    /// layer and the sorted list leave Tartarus out while his hologram runs.
    #[test]
    fn kit_an_object_in_a_hologram_group_is_left_out_of_the_world() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const TARTARUS: &str = r"objects\characters\brute\tartarus\brute_tartarus";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", TARTARUS)) else { return };
        Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of("invincibility"), Some(1.0));
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
        let frame = shot.frame(&input);
        let instances = &shot.preview.world.instances;
        let own: Vec<u32> = frame.visible.set.instances.iter().map(|(slot, _)| *slot)
            .filter(|slot| instances.get(*slot).object == Some(ObjectIndex(0)) && instances.get(*slot).tags.intersects(DrawableTags::OBJECT))
            .collect();
        assert!(!own.is_empty(), "Tartarus is not in view");
        let mut checked = 0;
        for stage in &frame.stages.stages {
            let StageKind::Draw(draw) = &stage.kind else { continue };
            let world = matches!(stage.id, StageId::TexAccum | StageId::ObjectLightmap | StageId::Environment | StageId::SelfIllumination | StageId::Overlay)
                || (stage.id == StageId::Transparents && !draw.sorted_groups.is_empty());
            if !world || !draw.select.tags.intersects(DrawableTags::OBJECT) {
                continue;
            }
            let parts = draw.parts.as_ref().unwrap_or_else(|| panic!("{:?} draws Tartarus", stage.id));
            for slot in &own {
                assert!(parts.0.iter().any(|(at, parts)| at == slot && parts.is_empty()), "{:?} draws slot {slot}", stage.id);
            }
            checked += 1;
        }
        assert!(checked >= 5, "{checked} stages of the world looked at");
    }

    /// A camouflaged object is a model group of type 1, "active camo group"
    /// (0x672B27, named at 0x81FE78), and its group is a node of the sorted
    /// list (0x81FB20, called at 0x820146), like a hologram group: no stage
    /// of its own before the list.
    #[test]
    fn kit_a_camouflaged_object_is_a_node_of_the_sorted_list() {
        use crate::harness::world_shot::WorldShot;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", CHIEF)) else { return };
        let mut input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
        Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches.camo = true;
        let frame = shot.frame(&input);
        let stages = &frame.stages.stages;
        assert!(!stages.iter().any(|stage| stage.id == StageId::Camo), "the camouflage is a stage of its own");
        let in_list = stages.iter().any(|stage| match &stage.kind {
            StageKind::Draw(draw) if stage.id == StageId::Transparents => {
                draw.sorted_groups.iter().any(|group| group.stages.iter().any(|stage| stage.id == StageId::Camo))
            }
            _ => false,
        });
        assert!(in_list, "no node of the sorted list draws the camouflage");
    }

    /// An object both a hologram and camouflaged is in its hologram group
    /// alone: the submission gives it the hologram's group first (type 3,
    /// 0x672950) and camouflage a group only where it has none (0x672AF3);
    /// the hologram node (0x81F4E0) draws no camouflage layer. The control:
    /// Tartarus camouflaged without his hologram is a camouflage node.
    #[test]
    fn kit_a_camouflaged_hologram_stays_in_its_hologram_group() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const TARTARUS: &str = r"objects\characters\brute\tartarus\brute_tartarus";
        let nodes = |shot: &mut WorldShot, hologram: bool| {
            let value = if hologram { 1.0 } else { 0.0 };
            Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of("invincibility"), Some(value));
            let mut input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches.camo = true;
            let frame = shot.frame(&input);
            frame.stages.stages.iter().flat_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents => {
                    draw.sorted_groups.iter().map(|group| group.stages.iter().any(|stage| stage.id == StageId::Camo)).collect()
                }
                _ => Vec::new(),
            }).collect::<Vec<bool>>()
        };
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", TARTARUS)) else { return };
        let count = |groups: Vec<bool>| [groups.iter().filter(|camo| **camo).count(), groups.iter().filter(|camo| !**camo).count()];
        let [camouflaged, holograms] = count(nodes(&mut shot, false));
        assert!(camouflaged >= 1 && holograms == 0, "camouflaged alone: {camouflaged} camouflage nodes, {holograms} hologram groups");
        assert_eq!(count(nodes(&mut shot, true)), [0, 1], "camouflaged hologram: its hologram group alone");
    }

    /// A child is in its parent's group (0x672D03 to 0x672D10), but for a
    /// multiplayer objective, which leaves a camouflage group (0x672D12) and
    /// takes what hangs on it along; it stays in a hologram group.
    #[test]
    fn children_join_the_group_of_their_parent() {
        let member = |object, own: Option<GroupKind>, leaves_camouflage| FamilyMember {
            object: ObjectIndex(object),
            hologram: own == Some(GroupKind::Hologram),
            camouflaged: own == Some(GroupKind::Camouflage),
            own_camouflage: own == Some(GroupKind::Camouflage),
            leaves_camouflage,
        };
        let group = |family: &[FamilyMember]| group_of(family.iter().copied()).map(|group| (group.kind, group.owner));
        let camouflaged = member(0, Some(GroupKind::Camouflage), false);
        let hologram = member(0, Some(GroupKind::Hologram), false);
        let (plain, flag) = (member(1, None, false), member(1, None, true));
        assert_eq!(group(&[camouflaged, plain]), Some((GroupKind::Camouflage, ObjectIndex(0))));
        assert_eq!(group(&[hologram, member(1, Some(GroupKind::Camouflage), false)]), Some((GroupKind::Hologram, ObjectIndex(0))));
        assert_eq!(group(&[member(0, None, false), member(1, Some(GroupKind::Camouflage), false)]), Some((GroupKind::Camouflage, ObjectIndex(1))));
        assert_eq!(group(&[camouflaged, flag]), None);
        assert_eq!(group(&[camouflaged, flag, member(2, None, false)]), None);
        assert_eq!(group(&[hologram, flag]), Some((GroupKind::Hologram, ObjectIndex(0))));

        // How many times a camouflage node draws the last one.
        let draws = |family: &[FamilyMember]| group_of(family.iter().copied()).map(|group| group.draws);
        assert_eq!(draws(&[camouflaged]), Some(1), "its camouflage takes the place of its plain submission");
        assert_eq!(draws(&[camouflaged, plain]), Some(2), "with its parent's camouflage, then by itself");
        assert_eq!(draws(&[camouflaged, plain, member(2, None, false)]), Some(2));
        assert_eq!(draws(&[camouflaged, member(1, Some(GroupKind::Camouflage), false), member(2, None, false)]), Some(3));
        assert_eq!(draws(&[hologram]), Some(2), "with its hologram shader, then by itself");
        assert_eq!(draws(&[hologram, plain]), Some(2));

        // How many times the world's layers draw the last one.
        let world = |family: &[FamilyMember]| submissions(family.iter().copied()).1;
        assert_eq!(world(&[plain]), 1);
        assert_eq!(world(&[camouflaged, plain]), 0, "its group draws it");
        assert_eq!(world(&[camouflaged, flag]), 2, "with the camouflage's submission, but without its group, then by itself");
        assert_eq!(world(&[camouflaged, flag, member(2, None, false)]), 2, "so does what hangs on it");
        assert_eq!(world(&[plain, flag]), 1, "nothing is camouflaged");
        assert_eq!(world(&[hologram, flag]), 0, "it stays in the hologram group");
    }

    /// A camouflage node takes each submission of a group for itself (0x82B460
    /// walks the sections in the order they were added), and the solid layers
    /// only of what is not camouflaged in full (0x82B5F0).
    #[test]
    fn a_camouflage_node_draws_every_submission() {
        let slots = [NodeSlot { slot: 4, fade: 1.0, first: 0, draws: 1, solid: false }, NodeSlot { slot: 7, fade: 0.5, first: 0, draws: 2, solid: true }];
        let shield = NodeSlot { slot: 9, fade: 1.0, first: 1, draws: 2, solid: false };
        assert_eq!(node_draws(&[slots[0], slots[1], shield], false).map(|(slot, _)| slot).collect::<Vec<_>>(), [4, 7, 9, 7], "a shield comes between");
        assert_eq!(node_draws(&slots, false).collect::<Vec<_>>(), [(4, 1.0), (7, 0.5), (7, 0.5)]);
        assert_eq!(node_draws(&slots, true).collect::<Vec<_>>(), [(7, 0.5), (7, 0.5)]);
        assert!(in_full(1.0) && in_full(0.997) && !in_full(0.99) && !in_full(0.0));
    }

    /// 0x6735D0 swaps the objects with a `PRT info` to the front, so what they
    /// change places with goes back, and submits a child after its parent, the
    /// one attached last first.
    #[test]
    fn objects_with_a_radiance_transfer_are_submitted_first() {
        let order = submission_order([4, 5, 6, 7].map(ObjectIndex).to_vec(), |object| [6, 7].contains(&object.0));
        assert_eq!(order, [6, 7, 4, 5].map(ObjectIndex));
        let order = submission_order([4, 5, 6].map(ObjectIndex).to_vec(), |object| object.0 == 6);
        assert_eq!(order, [6, 5, 4].map(ObjectIndex));

        let mut family = [vec![0, 1], vec![0], vec![0, 2], vec![0, 1, 3]].map(|path| path.into_iter().map(ObjectIndex).collect::<Vec<_>>());
        family.sort_by_key(|path| submission_place(path.clone()));
        assert_eq!(family.map(|path| path.last().map(|object| object.0)), [Some(0), Some(2), Some(1), Some(3)]);
    }

    /// What a camouflaged unit holds wears its camouflage and is in its group
    /// (0x672B87, 0x672DFD): one node, which draws the held object twice and
    /// the unit once, and the solid layers of neither while the camouflage is
    /// in full (0x82B5F0).
    #[test]
    fn kit_what_a_camouflaged_unit_holds_joins_its_group() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        const RIFLE: &str = r"objects\weapons\rifle\battle_rifle\battle_rifle";
        let Some(mut shot) = WorldShot::armed_unit(GameId::Halo2, (b"bipd", CHIEF), (b"weap", RIFLE)) else { return };
        let unit = ObjectIndex(0);
        for amount in [1.0, 0.5] {
            Arc::make_mut(&mut shot.preview.world.objects).set_input(unit, FunctionName::of("active_camouflage"), Some(amount));
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let frame = shot.frame(&input);
            let states = &shot.preview.world.objects;
            let held: Vec<ObjectIndex> = states.objects().iter().filter(|(_, row)| row.parent == Some(unit)).map(|(index, _)| index).collect();
            assert!(!held.is_empty(), "the unit holds nothing");
            for &index in &held {
                assert_eq!((states.row(index).camo, states.row(index).camo_from), (amount, Some(unit)));
            }
            let nodes: Vec<SortedGroup> = frame.stages.stages.iter().flat_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents => draw.sorted_groups.to_vec(),
                _ => Vec::new(),
            }).collect();
            assert_eq!(nodes.len(), 1, "the unit and the {} objects it holds are one group", held.len());
            // How often the stage of `entry` lists each instance of `object`.
            let instances = &shot.preview.world.instances;
            let listed = |entry: EntryName, object: ObjectIndex| -> Vec<usize> {
                let stage = nodes[0].stages.iter().find(|stage| matches!(&stage.kind, StageKind::Draw(draw) if draw.entry == entry)).expect("a layer of the node");
                let set = stage.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the node's own view");
                let mut times: BTreeMap<u32, usize> = BTreeMap::new();
                for (slot, _) in set.instances.iter().filter(|(slot, _)| instances.get(*slot).object == Some(object)) {
                    *times.entry(*slot).or_default() += 1;
                }
                times.into_values().collect()
            };
            let all = |times: Vec<usize>, want: usize| !times.is_empty() && times.iter().all(|times| *times == want);
            for entry in [entries::CAMOUFLAGE_GROUP_CAMO.1, entries::CAMOUFLAGE_GROUP_TRANSPARENT.1] {
                assert!(all(listed(entry, unit), 1), "{entry:?} at {amount}: the unit");
                assert!(held.iter().all(|&index| all(listed(entry, index), 2)), "{entry:?} at {amount}: what it holds");
            }
            for &(_, entry) in &entries::CAMOUFLAGE_GROUP_SOLID {
                if amount == 1.0 {
                    assert!(listed(entry, unit).is_empty() && held.iter().all(|&index| listed(entry, index).is_empty()), "{entry:?} in full");
                } else {
                    assert!(all(listed(entry, unit), 1) && held.iter().all(|&index| all(listed(entry, index), 2)), "{entry:?} at {amount}");
                }
            }
        }
    }

    /// While Tartarus is camouflaged his plain submission is skipped
    /// (0x672CB9), so his hologram group has his hologram shader alone, and no
    /// stage draws his own layers. The control: not camouflaged, both are there.
    #[test]
    fn kit_a_camouflaged_hologram_draws_its_hologram_shader_alone() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const TARTARUS: &str = r"objects\characters\brute\tartarus\brute_tartarus";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", TARTARUS)) else { return };
        Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of("invincibility"), Some(1.0));
        for camouflaged in [false, true] {
            let mut input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches.camo = camouflaged;
            let frame = shot.frame(&input);
            let instances = &shot.preview.world.instances;
            let list = frame.stages.stages.iter().find_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents && !draw.sorted_groups.is_empty() => Some(draw),
                _ => None,
            }).expect("his group");
            let set = list.sorted_groups[0].stages.iter().find_map(|stage| stage.view.as_ref()?.visible.as_ref()).expect("the group's own view");
            let has = |tags: DrawableTags| set.instances.iter().any(|(slot, _)| instances.get(*slot).tags.intersects(tags));
            assert!(has(DrawableTags::SHIELD), "his hologram shader, camouflaged {camouflaged}");
            assert_eq!(has(DrawableTags::OBJECT), !camouflaged, "his own layers, camouflaged {camouflaged}");
            let left_out = list.parts.as_ref().expect("he is left out of the world");
            let own = frame.visible.set.instances.iter().filter(|(slot, _)| instances.get(*slot).object == Some(ObjectIndex(0)) && instances.get(*slot).tags.intersects(DrawableTags::OBJECT));
            for (slot, _) in own {
                assert!(left_out.0.iter().any(|(out, parts)| out == slot && parts.is_empty()), "slot {slot}, camouflaged {camouflaged}");
            }
        }
    }

    /// The overshield of a camouflaged object is submitted with the object's
    /// group (0x672C71), so its node draws it, once, and the world's list does
    /// not. The control: not camouflaged, it has no group.
    #[test]
    fn kit_the_shield_of_a_camouflaged_object_is_in_its_node() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        let Some(mut shot) = WorldShot::object(GameId::Halo2, (b"bipd", CHIEF)) else { return };
        for camouflage in [0.0, 1.0] {
            let states = Arc::make_mut(&mut shot.preview.world.objects);
            states.set_input(ObjectIndex(0), FunctionName::of("object_overshield_amount"), Some(1.0));
            states.set_input(ObjectIndex(0), FunctionName::of("active_camouflage"), Some(camouflage));
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let frame = shot.frame(&input);
            let instances = &shot.preview.world.instances;
            let is_cover = |slot: u32| instances.get(slot).tags.intersects(DrawableTags::SHIELD);
            let covers: Vec<u32> = frame.visible.set.instances.iter().map(|(slot, _)| *slot).filter(|slot| is_cover(*slot)).collect();
            assert!(!covers.is_empty(), "nothing covers him");
            let list = frame.stages.stages.iter().find_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents && draw.entry == entries::TRANSPARENT => Some(draw),
                _ => None,
            }).expect("the sorted list");
            let left_out = |slot: u32| list.parts.as_ref().is_some_and(|parts| parts.0.iter().any(|(out, parts)| *out == slot && parts.is_empty()));
            if camouflage == 0.0 {
                assert!(list.sorted_groups.is_empty() && !covers.iter().any(|slot| left_out(*slot)));
                continue;
            }
            let node = list.sorted_groups[0].stages.iter().find(|stage| {
                matches!(&stage.kind, StageKind::Draw(draw) if draw.entry == entries::CAMOUFLAGE_GROUP_TRANSPARENT.1)
            }).expect("the node's transparents");
            let set = node.view.as_ref().and_then(|view| view.visible.as_ref()).expect("the node's own view");
            for slot in covers {
                assert_eq!(set.instances.iter().filter(|(drawn, _)| *drawn == slot).count(), 1, "cover {slot} in the node");
                assert!(left_out(slot), "cover {slot} in the world");
            }
        }
    }

    /// A flag leaves the camouflage group of who holds it, but is submitted
    /// with it all the same, and then by itself (0x672D12 to 0x672DFD): the
    /// world's layers draw it twice. The control: no camouflage.
    #[test]
    fn kit_a_flag_held_by_a_camouflaged_unit_draws_twice() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        const FLAG: &str = r"objects\weapons\multiplayer\flag\flag";
        let Some(mut shot) = WorldShot::armed_unit(GameId::Halo2, (b"bipd", CHIEF), (b"weap", FLAG)) else { return };
        for (camouflage, times) in [(0.0, 1), (1.0, 2)] {
            Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of("active_camouflage"), Some(camouflage));
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let frame = shot.frame(&input);
            let objects = shot.preview.world.objects.objects();
            let instances = &shot.preview.world.instances;
            let mut listed: BTreeMap<u32, usize> = BTreeMap::new();
            for (slot, _) in &frame.visible.set.instances {
                let instance = instances.get(*slot);
                if instance.tags.intersects(DrawableTags::OBJECT) && instance.object.is_some_and(|object| objects.get(object).is_some_and(|row| row.parent == Some(ObjectIndex(0)))) {
                    *listed.entry(*slot).or_default() += 1;
                }
            }
            assert!(!listed.is_empty(), "the flag is not in view");
            assert!(listed.values().all(|found| *found == times), "camouflage {camouflage}: {listed:?}");
        }
    }

    /// A camouflaged unit is in the camera's collection alone (0x6732C0), and
    /// so is the flag it holds, which doesn't wear the camouflage. The control:
    /// no camouflage.
    #[test]
    fn kit_a_camouflaged_unit_is_in_no_lights_collection() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const CHIEF: &str = r"objects\characters\masterchief\masterchief";
        const FLAG: &str = r"objects\weapons\multiplayer\flag\flag";
        let Some(mut shot) = WorldShot::armed_unit(GameId::Halo2, (b"bipd", CHIEF), (b"weap", FLAG)) else { return };
        for (camouflage, alone) in [(0.0, false), (0.5, true), (1.0, true)] {
            Arc::make_mut(&mut shot.preview.world.objects).set_input(ObjectIndex(0), FunctionName::of("active_camouflage"), Some(camouflage));
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let states = &shot.preview.world.objects;
            let flag = states.objects().iter().find(|(_, row)| row.parent == Some(ObjectIndex(0))).map(|(index, _)| index).expect("a held flag");
            assert_eq!(states.row(flag).camo, 0.0, "a flag wears no camouflage");
            for object in [ObjectIndex(0), flag] {
                assert_eq!(camera_alone_sees(&input, states, object), alone, "{object:?} at {camouflage}");
            }
        }
    }

    /// What a hologram carries wears its hologram shader too: that submission
    /// takes the children along (0x672982, 0x672DFD). The hammer has no
    /// hologram shader of its own, and none shows while Tartarus's is off.
    #[test]
    fn kit_what_a_hologram_carries_wears_its_shader() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::objects::object_functions::names::FunctionName;
        const TARTARUS: &str = r"objects\characters\brute\tartarus\brute_tartarus";
        const HAMMER: &str = r"objects\weapons\melee\gravity_hammer\gravity_hammer";
        let Some(mut shot) = WorldShot::armed_unit(GameId::Halo2, (b"bipd", TARTARUS), (b"weap", HAMMER)) else { return };
        let unit = ObjectIndex(0);
        for on in [false, true] {
            Arc::make_mut(&mut shot.preview.world.objects).set_input(unit, FunctionName::of("invincibility"), Some(if on { 1.0 } else { 0.0 }));
            let input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 480]));
            let frame = shot.frame(&input);
            let objects = shot.preview.world.objects.objects();
            let held: Vec<ObjectIndex> = objects.iter().filter(|(_, row)| row.parent == Some(unit)).map(|(index, _)| index).collect();
            assert!(!held.is_empty(), "Tartarus holds nothing");
            assert!(held.iter().all(|&index| objects.definition_of(index).is_some_and(|definition| definition.overlays.is_empty())), "control: a hologram of its own");
            let groups: Vec<SortedGroup> = frame.stages.stages.iter().flat_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents => draw.sorted_groups.to_vec(),
                _ => Vec::new(),
            }).collect();
            assert_eq!(groups.len(), usize::from(on), "one group for him and what he holds");
            let instances = &shot.preview.world.instances;
            let covered = |object: ObjectIndex| groups.iter().flat_map(|group| &group.stages).filter_map(|stage| stage.view.as_ref()?.visible.as_ref())
                .any(|set| set.instances.iter().any(|(slot, _)| instances.get(*slot).object == Some(object) && instances.get(*slot).tags.intersects(DrawableTags::SHIELD)));
            for index in held.into_iter().chain([unit]) {
                assert_eq!(covered(index), on, "object {} with the hologram {on}", index.0);
            }
        }
    }

    /// A group copies the picture before its first layer, so that its hologram
    /// shader, the last, blends what is behind the whole object.
    #[test]
    fn a_hologram_group_copies_the_picture_then_draws_its_layers() {
        let group = Arc::new(StageView { view: View::default(), visible: None, viewport: None });
        let fog = entries::HOLOGRAM_FOG_ENTRIES[2];
        let stages = hologram_group_stages(&group, vec![(fog, Arc::clone(&group))], true);
        assert!(matches!(stages[0].kind, StageKind::Copy { from: TargetRef::Ldr, to: TargetRef::Frame(TargetId::HologramBackground) }));
        let drawn: Vec<EntryName> = stages[1..]
            .iter()
            .filter_map(|stage| match &stage.kind {
                StageKind::Draw(draw) => Some(draw.entry),
                StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
            })
            .collect();
        assert_eq!(
            drawn,
            entries::HOLOGRAM_GROUP_SOLID.into_iter().map(|(_, group)| group)
                .chain([fog])
                .chain(entries::HOLOGRAM_GROUP_TRANSPARENT.into_iter().map(|(_, group)| group))
                .collect::<Vec<_>>(),
        );
        assert_eq!(entries::hologram_group_entry(entries::PRT), None);
        assert_eq!(entries::hologram_group_entry(entries::SELFIBLOOMINATION), Some(entries::SELFIBLOOMINATION));
        assert_eq!(entries::FOG_LAYER_ENTRIES.map(entries::hologram_group_entry), entries::HOLOGRAM_FOG_ENTRIES.map(Some));

        let no_reader = hologram_group_stages(&group, Vec::new(), false);
        assert!(no_reader.iter().all(|stage| matches!(stage.kind, StageKind::Draw(_))));
    }

    /// A camouflage node copies the picture first (0xA69F10), then draws its
    /// members' own layers 1, 3, 8, 20, 7, 2, the fog, the camouflage (18) and
    /// the transparents (15), in 0x81F1B0's order; the last two of every
    /// member, the rest of those not camouflaged in full.
    #[test]
    fn a_camouflage_node_copies_the_picture_then_draws_its_own_layers() {
        let solid = Arc::new(StageView { view: View::default(), visible: None, viewport: None });
        let members = Arc::new(StageView { view: View::default(), visible: None, viewport: None });
        let fog = entries::CAMOUFLAGE_FOG_ENTRIES[0];
        let stages = camouflage_node_stages(&solid, &members, vec![(fog, Arc::clone(&solid))]);
        assert!(matches!(stages[0].kind, StageKind::Copy { from: TargetRef::Ldr, to: TargetRef::Frame(TargetId::Behind) }));
        let drawn: Vec<(EntryName, bool)> = stages[1..]
            .iter()
            .filter_map(|stage| match &stage.kind {
                StageKind::Draw(draw) => Some((draw.entry, stage.view.as_ref().is_some_and(|view| Arc::ptr_eq(view, &members)))),
                StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
            })
            .collect();
        let want: Vec<(EntryName, bool)> = entries::CAMOUFLAGE_GROUP_SOLID.into_iter().map(|(_, group)| (group, false))
            .chain([(fog, false), (entries::CAMOUFLAGE_GROUP_CAMO.1, true), (entries::CAMOUFLAGE_GROUP_TRANSPARENT.1, true)])
            .collect();
        assert_eq!(drawn, want);
        assert_eq!(entries::camouflage_group_entry(entries::ACTIVE_CAMO), Some(entries::CAMOUFLAGE_GROUP_CAMO.1));
        assert_eq!(entries::camouflage_group_entry(entries::DECAL_LAYER), Some(entries::CAMOUFLAGE_GROUP_SOLID[3].1));
        assert_eq!(entries::camouflage_group_entry(entries::LIGHTMAP), None, "objects draw their light in layer 3 by the object entry");
        assert_eq!(entries::camouflage_group_entry(entries::SELFIBLOOMINATION), None);
        assert_eq!(entries::FOG_LAYER_ENTRIES.map(entries::camouflage_group_entry), entries::CAMOUFLAGE_FOG_ENTRIES.map(Some));
        assert_eq!(stages[1].targets.color, vec![TargetRef::Frame(TargetId::TexAccum)], "layer 1 fills the texaccum target");
        // The camouflage samples the node's copy, which the plan does not see
        // from its material, so the frame graph keeps the copy for it.
        let behind = TargetRef::Frame(TargetId::Behind);
        let samples = |stage: &StageDesc| stage.reads.iter().any(|(target, how)| *target == behind && matches!(how, Read::Sample));
        let camo = stages.iter().find(|stage| matches!(&stage.kind, StageKind::Draw(draw) if draw.entry == entries::CAMOUFLAGE_GROUP_CAMO.1)).expect("the camouflage");
        assert!(samples(camo), "the camouflage samples the node's copy");
        assert!(!stages.iter().filter(|stage| !std::ptr::eq(*stage, camo)).any(samples), "control: no other layer of the node does");
    }

    /// `render_camera_world_sphere_to_screen_extents` (0x7F9E30): a sphere
    /// ahead spans the tangents of its rim; one the eye is inside opens both
    /// sides; one behind the eye has extents that meet nothing.
    #[test]
    fn a_spheres_screen_extents_are_its_tangents() {
        let frame = ViewFrame { eye: [0.0; 3], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] };
        let ahead = sphere_screen_extents(&frame, BoundingSphere { center: [10.0, 0.0, 0.0], radius: 1.0 });
        let tangent = 1.0 / 99.0f32.sqrt();
        for (got, want) in ahead.iter().zip([-tangent, tangent, -tangent, tangent]) {
            assert!((got - want).abs() < 1e-5, "{ahead:?}");
        }
        let around = sphere_screen_extents(&frame, BoundingSphere { center: [0.5, 0.0, 0.0], radius: 1.0 });
        assert_eq!(around, [-f32::MAX, f32::MAX, -f32::MAX, f32::MAX]);
        let behind = sphere_screen_extents(&frame, BoundingSphere { center: [-10.0, 0.0, 0.0], radius: 1.0 });
        assert!(!extents_meet(behind, around) && !extents_meet(behind, ahead));
        assert!(extents_meet(ahead, around));
    }

    /// 0x81FB20: a node for each camouflage group not yet taken, joined by
    /// every group not yet taken, hologram groups too, whose extents meet no
    /// member's. Its key is the nearest member's, its center the middle of
    /// theirs.
    #[test]
    fn camouflage_groups_that_do_not_meet_share_a_node() {
        let group = |kind, key: f32, center: [f32; 3], extents| GroupPlace { kind, key, center, extents };
        let groups = [
            group(GroupKind::Camouflage, 10.0, [10.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]),
            // Meets the first.
            group(GroupKind::Camouflage, 12.0, [12.0, 0.0, 0.0], [0.5, 1.5, 0.5, 1.5]),
            // Meets none: a hologram group joins too.
            group(GroupKind::Hologram, 4.0, [4.0, 2.0, 0.0], [2.0, 3.0, 0.0, 1.0]),
            // Only touches the first: extents meet strictly.
            group(GroupKind::Camouflage, 20.0, [20.0, -2.0, 6.0], [1.0, 2.0, 1.0, 2.0]),
        ];
        let nodes = camouflage_nodes(&groups);
        assert_eq!(nodes, [
            CamouflageNode { members: vec![0, 2, 3], key: 4.0, center: [12.0, 0.0, 3.0] },
            CamouflageNode { members: vec![1], key: 12.0, center: [12.0, 0.0, 0.0] },
        ]);
        let holograms_alone = [group(GroupKind::Hologram, 1.0, [0.0; 3], [0.0, 1.0, 0.0, 1.0])];
        assert!(camouflage_nodes(&holograms_alone).is_empty(), "a hologram group makes no camouflage node");
    }

    /// A model flagged `active camo never merge` gets the whole screen
    /// (0x81E7FE), so it meets every group and keeps a node of its own; one
    /// flagged `active camo always merge` gets nothing (0x81E7E0), so it
    /// meets none and joins the first node.
    #[test]
    fn camouflage_merge_flags_give_whole_or_empty_extents() {
        let group = |key: f32, extents| GroupPlace { kind: GroupKind::Camouflage, key, center: [key, 0.0, 0.0], extents };
        let apart = [0.0, 1.0, 0.0, 1.0];
        let elsewhere = [2.0, 3.0, 2.0, 3.0];
        assert_eq!(group(1.0, apart).merging(CamouflageMerge::BySphere).extents, apart);
        let never = [group(1.0, apart), group(2.0, elsewhere).merging(CamouflageMerge::Never)];
        assert_eq!(camouflage_nodes(&never).len(), 2, "never merge meets every group");
        let always = [group(1.0, apart), group(2.0, apart).merging(CamouflageMerge::Always)];
        let nodes = camouflage_nodes(&always);
        assert_eq!(nodes.len(), 1, "always merge meets none");
        assert_eq!(nodes[0].members, vec![0, 1]);
    }

    /// Every layer the frame draws itself has an entry of its own, but for the
    /// three ways to store one light.
    #[test]
    fn no_two_layers_share_an_entry() {
        use blam_sim::render::render_layers_dx9::Dx9Layer;
        let mut seen = HashSet::new();
        let stored = [Dx9Layer::LightmapPerPixel, Dx9Layer::LightmapPerVertex];
        for layer in Dx9Layer::ALL.into_iter().filter(|layer| !stored.contains(layer)) {
            if let Some(entry) = entries::layer(layer, Some(0)) {
                assert!(seen.insert(entry), "{entry:?} of {layer:?}");
            }
        }
        assert_eq!(entries::layer(Dx9Layer::LightDiffuse, None), None);
    }

    /// Render layer 20 (`decal`): a pass of it answers the level's decal
    /// stage, which MCC Sapien's opaque flush (0x82E860) draws for the level
    /// and its objects, and its twin in a camouflage node (0x81F1B0); a
    /// hologram group (0x81F4E0) does not draw it.
    #[test]
    fn decal_layer_passes_answer_the_world_and_the_camouflage_node() {
        use crate::render_methods::dx9_material::layer_entry;
        use blam_sim::render::render_layers_dx9::Dx9Layer;
        assert_eq!(Dx9Layer::Decal.tag_name(), "decal");
        assert_eq!(layer_entry(Dx9Layer::Decal), entries::DECAL_LAYER);
        assert_eq!(entries::layer(Dx9Layer::Decal, None), Some(entries::DECAL_LAYER));
        assert!(entries::camouflage_group_entry(entries::DECAL_LAYER).is_some());
        assert_eq!(entries::hologram_group_entry(entries::DECAL_LAYER), None);
        let order = Dx9Layer::ALL.iter().position(|layer| *layer == Dx9Layer::Decal);
        let environment = Dx9Layer::ALL.iter().position(|layer| *layer == Dx9Layer::Environment);
        let self_illumination = Dx9Layer::ALL.iter().position(|layer| *layer == Dx9Layer::SelfIllumination);
        assert!(environment < order && order < self_illumination, "a material's passes follow the game's layer order");
    }

    /// A section reached through a clear and a fogged cluster is in the fog,
    /// whichever the walk met first.
    #[test]
    fn one_fogged_cluster_is_enough() {
        let (clear, fogged) = ([0u32, 1], [1u32, 2]);
        for order in [[(false, &clear), (true, &fogged)], [(true, &fogged), (false, &clear)]] {
            let inside = reached_in_fog(4, order.into_iter().map(|(in_fog, slots)| (in_fog, slots.iter())));
            assert_eq!(inside, [Some(false), Some(true), Some(true), None]);
        }
    }

    #[test]
    fn hologram_fog_uses_the_layer_for_each_visible_section() {
        let plan = PlanarFogPasses::Split(vec![Some(2), Some(1), None, Some(2)]);
        let group = [(3, 0.5), (2, 0.75), (1, 1.0)];
        let mut draws = Vec::new();
        plan.draws(&group, |implementation, slots| draws.push((implementation, slots.unwrap().to_vec())));
        assert_eq!(draws, [(1, vec![(1, 1.0)]), (2, vec![(3, 0.5)])]);
    }

    #[test]
    fn sky_and_sky_flares_have_no_scenario_sky_outside() {
        let fog = Halo2RenderFog { sky: Some(2), draw_sky: true, ..Halo2RenderFog::default() };
        assert_eq!(Halo2Frame::sky(&fog, false), Some(2));
        assert_eq!(Halo2Frame::sky(&fog, true), None);
    }

    #[test]
    fn opaque_fog_shortens_the_walk_within_the_camera_planes() {
        let fog = |far| Halo2RenderFog { view_max_distance: Some(far), ..Halo2RenderFog::default() };
        assert_eq!(fog_walk_limit(&fog(40.0)).far, Some(40.0));
        assert_eq!(fog_walk_limit(&fog(2048.0)).far, None);
        assert_eq!(CameraRules::HALO2.near, 0.06);
        assert_eq!(CameraRules::HALO2.far, Some(1024.0));
    }

    #[test]
    fn cycling_probe_never_uses_the_fallback_bump_direction() {
        use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

        let mut prt = H2Prt::default();
        prt.light = [1.0, 0.0, 0.0];
        let cycling = H2Probes { cycle: 1.0, ..H2Probes::default() };
        assert_eq!(sample_prt(&prt, None, &IDENTITY_TRANSFORM, 1.5).light, prt.light);
        assert_eq!(sample_prt(&prt, Some(&cycling), &IDENTITY_TRANSFORM, 1.5).light, [0.0; 3]);
    }

    /// Moving the camera into the sky's space shows each point of the sky where
    /// the placed sky would, and takes the fog of that place.
    #[test]
    fn the_sky_is_seen_where_it_stands() {
        let forward = unit_or_unchanged([0.6, 0.7, 0.2]);
        let position = [40.0, -12.0, 7.0];
        let view = View { position, forward, view: look_along(position, forward, [0.0, 0.0, 1.0]), ..View::default() };
        let place = SkyPlace { scale: 0.03, turn: [0.8, 0.6], at: position.map(|axis| axis * 0.5) };
        let point = [100.0, 20.0, 5.0, 1.0];
        let world = mat_vec(&place.matrix(), point);
        let seen = place.seen_by(&view);
        let eye = |view: &Mat4, at: [f32; 4]| {
            let [x, y, z, _] = mat_vec(view, at);
            [x, y, z]
        };
        assert!(close(eye(&seen.view, point), eye(&view.view, world)));
        let back = invert(&place.matrix()).unwrap();
        let [x, y, z, _] = mat_vec(&back, [position[0], position[1], position[2], 1.0]);
        let from_there: [f32; 3] = [x, y, z].map(|axis| axis * place.scale);
        assert!(close(seen.position.map(|axis| axis * place.scale), from_there));
        let row = [0.1, -0.2, 0.3, 0.4];
        let along = |row: [f32; 4], at: [f32; 4]| (0..4).map(|i| row[i] * at[i]).sum::<f32>();
        let moved = place.fog_rows(&[row; 4]);
        assert!((along(moved[0], point) - along(row, world)).abs() < 1e-3);
        assert_eq!(moved[3], row, "densities have no place");
    }

    /// The box of the object's shadow holds all of it.
    #[test]
    fn the_light_sees_the_whole_object() {
        let bounds = Aabb { min: [-1.0, 2.0, 0.0], max: [3.0, 4.0, 1.0] };
        let m = shadow_matrix(&bounds, unit_or_unchanged([0.5, 0.4, 0.7]));
        for corner in 0..8 {
            let at: [f32; 3] = std::array::from_fn(|axis| if corner >> axis & 1 == 0 { bounds.min[axis] } else { bounds.max[axis] });
            for row in 0..3 {
                let clip = m[row] * at[0] + m[4 + row] * at[1] + m[8 + row] * at[2] + m[12 + row];
                assert!(clip.abs() <= 1.0, "corner {corner}, axis {row}: {clip}");
            }
        }
    }

    /// The masterchief of the Halo 2 kit alone on its page, one frame for each
    /// change of the page's switches. `None` without the kit or a GPU.
    fn chief_frames(changes: &[&dyn Fn(&mut crate::render::render_studio::StudioSwitches)]) -> Option<Vec<Arc<crate::render::views::render_view_frame::ViewFrame>>> {
        use crate::harness::world_shot::WorldShot;
        let mut shot = WorldShot::object(GameId::Halo2, (b"bipd", r"objects\characters\masterchief\masterchief"))?;
        let view = shot.opening_camera().view(&CameraRules::HALO2, [640, 480]);
        Some(changes.iter().map(|change| {
            let mut input = shot.input(view);
            change(&mut Arc::make_mut(input.studio.as_mut().expect("an object's page")).switches);
            shot.frame(&input)
        }).collect())
    }

    fn entry_of(stage: &StageDesc) -> Option<EntryName> {
        match &stage.kind {
            StageKind::Draw(draw) => Some(draw.entry),
            StageKind::FullScreen(_) | StageKind::Copy { .. } | StageKind::Clear | StageKind::Hook(_) => None,
        }
    }

    fn entries_of(frame: &crate::render::views::render_view_frame::ViewFrame) -> Vec<Option<EntryName>> {
        frame.stages.stages.iter().map(entry_of).collect()
    }

    /// The solid layers in their slots' order: texaccum and light albedo,
    /// the object's light (its lightmap pass under the default lights, else
    /// the object lightmap and the radiance transfer), the default lights,
    /// environment, self-illumination, overlay, then the sorted
    /// transparents. The radiance transfer only while its switch is on.
    #[test]
    fn layers_follow_the_games_order() {
        let plain = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (false, true, false);
        };
        let lit = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (true, false, false);
        };
        let no_prt = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (false, false, false);
        };
        let Some(frames) = chief_frames(&[&plain, &lit, &no_prt]) else { return };
        let position = |entries: &[Option<EntryName>], entry: EntryName| {
            entries.iter().position(|known| *known == Some(entry)).unwrap_or_else(|| panic!("no {entry:?} in {entries:?}"))
        };
        let plain = entries_of(&frames[0]);
        let order = [
            entries::TEXACCUM, entries::LIGHT_ALBEDO, entries::OBJECT_LIGHTMAP, entries::PRT, entries::ENVIRONMENT,
            entries::SELF_ILLUMINATION, entries::OVERLAY, entries::TRANSPARENT,
        ];
        let at: Vec<usize> = order.iter().map(|entry| position(&plain, *entry)).collect();
        assert!(at.windows(2).all(|pair| pair[0] < pair[1]), "{order:?} at {at:?}");
        assert!(!plain.iter().flatten().any(|entry| entries::DEFAULT_LIGHT_ENTRIES.as_flattened().contains(entry)), "no default lights");

        let lit = entries_of(&frames[1]);
        assert!(!lit.contains(&Some(entries::OBJECT_LIGHTMAP)) && !lit.contains(&Some(entries::PRT)));
        let lights: Vec<usize> = entries::DEFAULT_LIGHT_ENTRIES.as_flattened().iter().map(|entry| position(&lit, *entry)).collect();
        assert!(lights.windows(2).all(|pair| pair[0] < pair[1]), "light 0 diffuse, specular, then light 1's: {lights:?}");
        assert!(position(&lit, entries::LIGHTMAP) < lights[0] && lights[3] < position(&lit, entries::OVERLAY));

        assert!(!entries_of(&frames[2]).contains(&Some(entries::PRT)), "the control: no radiance transfer while it is off");
    }

    /// The frame clears, fills the texaccum target (cleared opaque black, its
    /// color only: the scene's depth is kept) and the light albedo into it,
    /// then draws the lit layers onto the picture, the transparents last.
    #[test]
    fn the_frame_fills_texaccum_before_the_lit_layers() {
        let Some(frames) = chief_frames(&[&|_: &mut crate::render::render_studio::StudioSwitches| {}]) else { return };
        let stages = &frames[0].stages.stages;
        assert_eq!(stages[0].id, StageId::Clear);
        let texaccum = stages.iter().position(|stage| entry_of(stage) == Some(entries::TEXACCUM)).expect("a texaccum stage");
        let albedo = &stages[texaccum + 1];
        assert_eq!(entry_of(albedo), Some(entries::LIGHT_ALBEDO));
        let into_texaccum = [TargetRef::Frame(TargetId::TexAccum)];
        assert_eq!(stages[texaccum].targets.color, into_texaccum);
        assert_eq!(albedo.targets.color, into_texaccum);
        assert_eq!(stages[texaccum].clear, Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None }));
        assert!(albedo.clear.is_none());
        let lit = [entries::OBJECT_LIGHTMAP, entries::ENVIRONMENT, entries::SELF_ILLUMINATION, entries::OVERLAY];
        for (at, stage) in stages.iter().enumerate().filter(|(_, stage)| entry_of(stage).is_some_and(|entry| lit.contains(&entry))) {
            assert!(at > texaccum + 1, "{:?} before the texaccum is filled", entry_of(stage));
            // Layer 3 writes the depth as digits beside the picture.
            let digits = (entry_of(stage) == Some(entries::OBJECT_LIGHTMAP)).then_some(TargetRef::Frame(TargetId::DepthAsColor));
            assert_eq!(stage.targets.color, [TargetRef::Ldr].into_iter().chain(digits).collect::<Vec<_>>());
        }
        let last = stages.iter().rposition(|stage| matches!(entry_of(stage), Some(entry) if lit.contains(&entry))).expect("lit layers");
        let transparents = stages.iter().position(|stage| entry_of(stage) == Some(entries::TRANSPARENT)).expect("the sorted transparents");
        assert!(last < transparents);
    }

    /// The object's shadow on itself: without the default lights, after the
    /// object lightmap and the radiance transfer, the caster into the map
    /// (depth only, cleared far), the mask (stencil 1), then both lit layers
    /// again where the stencil is 1. With the default lights, the caster and
    /// the mask, then light 0 outside the shadow (stencil 0) in place of its
    /// own passes, nothing drawn again. The control: off, no shadow stage.
    #[test]
    fn the_self_shadow_marks_then_relights() {
        let marked = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (false, true, true);
        };
        let lit = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (true, false, true);
        };
        let off = |switches: &mut crate::render::render_studio::StudioSwitches| {
            (switches.default_lights, switches.prt, switches.self_shadow) = (false, true, false);
        };
        let Some(frames) = chief_frames(&[&marked, &lit, &off]) else { return };
        let stages = &frames[0].stages.stages;
        let names = entries_of(&frames[0]);
        let caster = names.iter().position(|entry| *entry == Some(entries::SHADOW_CASTER)).expect("a shadow caster");
        assert!(names.iter().position(|entry| *entry == Some(entries::PRT)).is_some_and(|prt| prt < caster));
        assert_eq!(
            names[caster..caster + 4],
            [Some(entries::SHADOW_CASTER), Some(entries::SHADOW_MASK), Some(entries::LIGHTMAP_SHADOWED), Some(entries::PRT_SHADOWED)],
        );
        let map = &stages[caster];
        assert!(map.targets.color.is_empty());
        assert_eq!(map.targets.depth, Some(TargetRef::Frame(TargetId::SelfShadowMap)));
        assert_eq!(map.clear.and_then(|clear| clear.depth), Some(DEPTH_CLEAR));
        assert!(stages[caster + 1..caster + 4].iter().all(|stage| stage.stencil_reference == 1));
        let environment = names.iter().position(|entry| *entry == Some(entries::ENVIRONMENT)).expect("the environment");
        assert!(caster + 3 < environment);

        let names = entries_of(&frames[1]);
        let mask = names.iter().position(|entry| *entry == Some(entries::SHADOW_MASK)).expect("a shadow mask");
        assert_eq!(names[mask + 1], Some(entries::DEFAULT_KEY_OUTSIDE_SHADOW[0]));
        assert_eq!(frames[1].stages.stages[mask + 1].stencil_reference, 0, "light 0 where the stencil is 0");
        assert!(!names.contains(&Some(entries::LIGHTMAP_SHADOWED)));
        assert!(!names.contains(&Some(entries::DEFAULT_LIGHT_ENTRIES[0][0])), "light 0 only outside the shadow");

        let names = entries_of(&frames[2]);
        assert!(!names.contains(&Some(entries::SHADOW_CASTER)) && !names.contains(&Some(entries::SHADOW_MASK)));
    }

    /// Effects are nodes of the one sorted transparent list, which comes
    /// before the bloom: what they add is bloomed with the rest.
    #[test]
    fn the_effects_draw_before_the_bloom() {
        use crate::render::render_view_features::FeatureGame;
        assert_eq!(<Halo2Game as FeatureGame>::TRANSPARENTS, Halo2Slot::Transparents);
        assert!(Halo2Slot::Transparents < Halo2Slot::Bloom);
        assert!(Halo2Slot::Transparents < Halo2Slot::LensFlares);
    }

    /// 05b's lightmaps hold lighting environments with sample points and
    /// coefficients, and the PRT objects of the level (the gondola among them)
    /// are lit from them, cluster by cluster. Control: no probes light
    /// nothing.
    #[test]
    fn kit_deltatowers_probes_light_the_gondola() {
        use crate::harness::world_shot::WorldShot;
        use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
        let Some(mut shot) = WorldShot::level(GameId::Halo2, r"scenarios\solo\05b_deltatowers\05b_deltatowers", None) else { return };
        let level = shot.preview.level.clone().expect("a level");
        let probes: Vec<Arc<H2Probes>> = level.bsps.iter().filter_map(|bsp| Some(Arc::clone(&bsp.lightmap.as_ref()?.halo2_probes))).collect();
        assert!(probes.iter().any(|probes| !probes.probes.is_empty()), "no lighting environments");
        assert!(probes.iter().flat_map(|probes| &probes.probes).any(|probe| probe.point != [0.0; 3]), "sample points read");
        assert!(probes.iter().flat_map(|probes| &probes.probes).any(|probe| probe.sh[0][0] > 0.0), "coefficients read");

        let mut input = shot.input(shot.opening_camera().view(&CameraRules::HALO2, [640, 360]));
        input.all_clusters = true;
        let frame = shot.frame(&input);
        let GameView::Halo2(view) = &frame.game else { panic!("a Halo 2 view") };
        assert!(!view.prt.is_empty(), "the level's PRT objects are lit");
        assert!(
            view.prt.iter().any(|row| row.lit.clusters.iter().any(|c| c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0)),
            "some cluster takes light from the probes"
        );
        assert!(h2_prt_lighting(&H2Prt::default(), &H2Probes::default(), &IDENTITY_TRANSFORM, 0.0).is_none(), "no probes, no light");
    }
}
