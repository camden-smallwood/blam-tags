//! Halo 2's frame, of a level and of an object shown alone: which stages draw,
//! in the order of the game's `render_scene` (`0x801E60`), and what a view adds
//! to them. [`Halo2Slot`] holds the order. This file fills the slots of the
//! structure, the objects, the sky and the transparents; lights, shadows, fog,
//! water, decals, decorators, weather, flares and the end of the picture are
//! features of their own.
//!
//! | Slot | Stage here | The game's render layer |
//! |---|---|---|
//! | `Clear` | the fog's clear color, alpha 0 | |
//! | `TexAccum` | texaccum, light albedo | 1 |
//! | `Lightmap`, `ObjectLightmap` | lightmap, object lightmap, PRT | 3 |
//! | `Environment` | environment, decal layer | 8, 20 |
//! | `SelfIllumination`, `Overlay` | self-illumination, overlay | 7, 2 |
//! | `Sky` | the one sky of the view | |
//! | `ObjectLightmap` (end) | view depth as three digits, for fog and weather plates | |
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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::geometry::geometry_definitions_halo2::{H2Prt, H2PrtLighting, h2_prt_lighting, h2_prt_object_lights};
use blam_sim::objects::damage_reach::{OVERSHIELD, SHIELD_DAMAGE};
use blam_sim::objects::object_definitions::ObjectModel;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex};
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::render_globals_dx9::DEFAULT_DIRECT_VECTOR;
use blam_sim::render::render_lights_dx9::{DEFAULT_LIGHTS, light_direction};
use blam_sim::render::render_view::{Mat4, View, mat_mul};
use blam_sim::scenario::level_edit::ScenarioChange;
use blam_sim::scenario::scenario_constants::{BspIndex, PlacementSlot};
use blam_sim::scenario::scenario_fog_halo2::{FogMode, Halo2FogLevel, Halo2RenderFog, Halo2Sky, PlanarFlags};
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structures_halo2::H2Probes;
use blam_sim::tag_files::Tags;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{Aabb, clamped_unit, cross, dot, unit_or_unchanged};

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
use crate::render::render_scene_patch::{EditRefused, EditReport, EditView, PlacementPose, WorldEdit, WorldEditor};
use crate::render::render_stages::{
    ClearValues, CopyBefore, CopyWhen, DrawOrder, DrawOverrides, DrawStage, FrameDesc, Halo2TransparentGroup, HdrFormat,
    OverrideValue, PassFilter, Read, Select, StageDesc, StageKind, StageParts, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_studio::{Backdrop, StudioInput, studio_light_direction};
use crate::render::render_view_features::{H2Outside, PlanarFogSplit};
use crate::render::render_visibility::{VisibleLevel, VisibleSet, WalkLimit, walk_level};
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::screen_postprocess_halo2::{BlobQuad, depth_digits_stage, depth_digits_target};
use crate::render::render_water_halo2::refraction_copies;
use crate::render::views::game_views::{H2PrtRow, Halo2Game, Halo2View};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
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
    /// The same for the hologram shader's own bloom.
    pub const HOLOGRAM_BLOOM: EntryName = EntryName("h2 hologram bloom");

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
    pub const SHIELD_DAMAGED: EntryName = EntryName("h2 shield damaged");
    pub const OVERSHIELD: EntryName = EntryName("h2 overshield");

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
            Dx9Layer::SelfIllumination => Some(SELF_ILLUMINATION),
            Dx9Layer::Overlay => Some(OVERLAY),
            Dx9Layer::LightDiffuse => default_light(0),
            Dx9Layer::LightSpecular => default_light(1),
            Dx9Layer::Hologram => Some(HOLOGRAM),
            Dx9Layer::ActiveCamo => Some(ACTIVE_CAMO),
            Dx9Layer::Transparent => Some(TRANSPARENT),
            Dx9Layer::ShieldDamaged => Some(SHIELD_DAMAGED),
            Dx9Layer::Overshield => Some(OVERSHIELD),
            Dx9Layer::HologramBloom => Some(HOLOGRAM_BLOOM),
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
    /// The functions that raise an object's shield.
    shield_damage: FunctionName,
    overshield: FunctionName,
    depth_digits: BlobQuad,
    editor: Option<Arc<dyn WorldEditor>>,
}

/// What a load hands over to the frame.
pub(super) struct FrameParts {
    pub assembly: Option<Arc<LevelAssembly>>,
    /// The light probes of each active BSP's lightmap.
    pub probes: BTreeMap<BspIndex, Arc<H2Probes>>,
    pub objects: Option<ObjectLayer<H2ModelRules>>,
    pub skies: Option<ObjectLayer<H2ModelRules>>,
    pub features: Halo2Features,
    pub editor: Option<Box<dyn WorldEditor>>,
    pub depth_digits: BlobQuad,
}

impl Halo2Frame {
    /// `scene`: with everything a load put into it.
    pub(super) fn new(parts: FrameParts, scene: &Scene, states: &ObjectStates, tags: &Tags) -> Self {
        let FrameParts { assembly, probes, objects, skies, features, editor, depth_digits } = parts;
        let surfaces = Surfaces::of((0u32..).zip(&scene.instances), &scene.meshes, &scene.materials);
        let mut prt = PrtObjects { in_level: assembly.is_some(), probes, ..PrtObjects::default() };
        for model in surfaces.transfer.keys().filter_map(|object| states.objects().model_of(*object)) {
            prt.models.keep(model, || tags.noted(tags.runtime::<H2Prt>(&model.render_model, &())));
        }
        prt.gather(&surfaces, states);
        let editor = editor.map(|editor| Arc::new(Halo2Editor { editor, models: prt.models.clone() }) as Arc<dyn WorldEditor>);
        Self {
            assembly,
            objects,
            skies,
            available: features.available(scene.instances.iter()),
            features,
            surfaces,
            prt,
            shield_damage: FunctionName::of(SHIELD_DAMAGE),
            overshield: FunctionName::of(OVERSHIELD),
            depth_digits,
            editor,
        }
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
        let refraction = warm || !cx.visible.outside && cx.visible.start.is_some_and(|cluster| {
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
            own.push(TargetDesc::full(TargetId::SecondCopy, LDR_FORMAT));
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
        self.solid_stages(cx, &shown, warm, &mut stages);
        stages.push(Halo2Slot::ObjectLightmap, depth_digits_stage(&self.depth_digits, &cx.input.view));
        self.sky_stage(cx, &shown, &mut stages);
        self.planar_fog_stages(cx, &shown, &fog, &mut stages);
        self.transparent_stages(cx, &shown, &fog, warm, &mut stages);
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
        let into_texaccum = |stage: StageDesc| StageDesc {
            targets: TargetSet { color: vec![TargetRef::Frame(TargetId::TexAccum)], ..on_picture() },
            reads: Vec::new(),
            ..stage
        };

        let texaccum = into_texaccum(solid(StageId::TexAccum, entries::TEXACCUM, WORLD));
        out.push(Halo2Slot::TexAccum, StageDesc { clear: Some(TEXACCUM_CLEAR), ..texaccum });
        out.push(Halo2Slot::TexAccum, into_texaccum(solid(StageId::LightAlbedo, entries::LIGHT_ALBEDO, WORLD)));

        let studio = cx.input.studio.as_deref();
        let default_lights = studio.is_some_and(|studio| studio.switches.default_lights);
        out.push(Halo2Slot::Lightmap, solid(StageId::Lightmap, entries::LIGHTMAP, STRUCTURE));
        if default_lights || (warm && studio.is_some()) {
            out.push(Halo2Slot::ObjectLightmap, solid(StageId::ObjectLightmap, entries::LIGHTMAP, DrawableTags::OBJECT));
        }
        if !default_lights || warm {
            out.push(Halo2Slot::ObjectLightmap, solid(StageId::ObjectLightmap, entries::OBJECT_LIGHTMAP, DrawableTags::OBJECT));
            if warm || studio.is_none_or(|studio| studio.switches.prt) {
                out.push(Halo2Slot::ObjectLightmap, solid(StageId::ObjectLightmap, entries::PRT, DrawableTags::OBJECT));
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
        let rows = game.map(|game| placed.fog_rows(&game.fog.atmosphere));
        let overrides = rows.map(|rows| {
            let values = vec![(None, "u_h2_fog", OverrideValue::Rows(rows.into()))];
            Arc::new(DrawOverrides { values, ..DrawOverrides::default() })
        });
        let stage = layer_stage(StageId::Sky, DrawStage { overrides, ..draw(entries::SKY, DrawableTags::SKY, PassFilter::All) });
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
        &self, cx: &FrameContext<'_>, shown: &Shown, fog: &PlanarFogPasses, warm: bool, out: &mut StageList<Halo2Game>,
    ) {
        let mut camouflage_groups: Vec<_> = shown.camouflaged.iter().collect();
        camouflage_groups.sort_by(|(a, _), (b, _)| {
            let depth = |object| cx.input.view.depth_of(cx.world.objects.row(object).sphere.center);
            depth(**b).total_cmp(&depth(**a))
        });
        for (_, slots) in camouflage_groups {
            let camouflage = draw(entries::ACTIVE_CAMO, DrawableTags::OBJECT, PassFilter::Opaque);
            let stage = DrawStage { order: DrawOrder::BackToFront, copy_before: copies(), ..camouflage };
            let view = Some(view_of(cx, slots));
            out.push(Halo2Slot::Transparents, StageDesc { view, ..layer_stage(StageId::Camo, stage) });
        }
        // Particles are nodes of the same list (`0x815E80`), so they sort with
        // the glass around them. They have a layer of their own in the menu.
        let transparents = warm || cx.input.layers.shown(Layer::Transparents);
        let decorators = warm || cx.input.layers.shown(Layer::Decorators);
        let tags = transparent_tags(transparents, decorators);
        let list = draw(entries::TRANSPARENT, tags, PassFilter::Transparent);
        let groups = shown.holograms.iter().filter(|_| transparents).map(|(object, slots)| {
            let reader = self.surfaces.group_reads(cx, slots);
            let group = view_of(cx, slots);
            let mut fog_views = Vec::new();
            fog.draws(slots, |implementation, inside| {
                let view = inside.map_or_else(|| Arc::clone(&group), |inside| view_of(cx, inside));
                fog_views.push((entries::HOLOGRAM_FOG_ENTRIES[implementation], view));
            });
            Halo2TransparentGroup {
                center: cx.world.objects.row(*object).sphere.center,
                stages: hologram_group_stages(&group, fog_views, reader),
            }
        }).collect::<Vec<_>>();
        let sorted = DrawStage { order: DrawOrder::Halo2Transparents, copy_before: copies(), halo2_groups: groups.into(), ..list };
        out.push(Halo2Slot::Transparents, layer_stage(StageId::Transparents, sorted));
        if !transparents {
            return;
        }
        for (entry, slots) in [(entries::SHIELD_DAMAGED, &shown.damaged), (entries::OVERSHIELD, &shown.overshielded)] {
            if !slots.is_empty() {
                let stage = DrawStage { order: DrawOrder::BackToFront, ..draw(entry, DrawableTags::OBJECT, PassFilter::Transparent) };
                out.push(Halo2Slot::Transparents, StageDesc { view: Some(view_of(cx, slots)), ..layer_stage(StageId::Shield, stage) });
            }
        }
    }

    /// What is special about the instances in view, found in one pass.
    fn shown(&self, cx: &FrameContext<'_>, warm: bool) -> Shown {
        let studio = cx.input.studio.as_deref();
        let states = cx.world.objects;
        let mut shown = Shown::default();
        for &(slot, fade) in &cx.visible.set.instances {
            let instance = cx.world.instance(slot);
            if instance.tags.intersects(DrawableTags::SKY) {
                shown.sky.push((slot, fade));
                continue;
            }
            let Some(object) = instance.object.filter(|object| object.at() < states.len() && instance.tags.intersects(DrawableTags::OBJECT)) else {
                continue;
            };
            let answers = self.surfaces.answers(object);
            let state = states.row(object);
            if !warm && !state.shown {
                continue;
            }
            if answers.hologram {
                match shown.holograms.iter_mut().find(|(known, _)| *known == object) {
                    Some((_, slots)) => slots.push((slot, fade)),
                    None => shown.holograms.push((object, vec![(slot, fade)])),
                }
            }
            // The first frame, which only loads, draws everything both ways.
            if answers.camouflage && (warm || studio.map_or(state.camo > 0.0, |studio| studio.switches.camo)) {
                shown.camouflaged.entry(object).or_default().push((slot, fade));
            }
            let shields = warm || studio.is_none_or(|studio| studio.switches.shield);
            let raised = |name: FunctionName| shields && (warm || states.function(object, name).value > 0.0);
            if answers.shield_damaged && raised(self.shield_damage) {
                shown.damaged.push((slot, fade));
            }
            if answers.overshield && raised(self.overshield) {
                shown.overshielded.push((slot, fade));
            }
        }
        if !warm && !shown.camouflaged.is_empty() {
            let nothing: Arc<[u16]> = Arc::default();
            let mut parts: Vec<(u32, Arc<[u16]>)> =
                shown.camouflaged.values().flatten().map(|(slot, _)| (*slot, Arc::clone(&nothing))).collect();
            parts.sort_unstable_by_key(|(slot, _)| *slot);
            shown.solid = Some(Arc::new(StageParts(parts)));
        }
        shown
    }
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
        // The decorator cells belong to their authored cluster. Keep this
        // admission in the visible set shared by opaque and transparent draws.
        let clusters = &visible.clusters;
        visible.set.instances.retain(|&(slot, _)| {
            let row = cx.world.instance(slot);
            !row.tags.intersects(DrawableTags::DECORATOR) || row.cluster.is_none_or(|(bsp, cluster)| {
                clusters.contains(&ClusterReference { bsp, cluster })
            })
        });
        if let Some(skies) = &self.skies {
            let fog = fog.unwrap_or_else(|| self.fog(view, visible.start));
            let sky = Self::sky(&fog, visible.outside);
            skies.show_sky(&mut visible, sky);
        }
        if let Some(state) = state.halo2_mut()
            && let Some(objects) = &self.objects
        {
            state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        if let Some(state) = state.halo2_mut() {
            state.prt = self.prt.rows(cx, &visible.set);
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
                out.outside = visible.outside.then_some(H2Outside { color: fog.clear_color });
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
        if edit.moved_only {
            self.prt.held.extend(edit.objects.iter().copied());
        } else {
            let assets = cx.world.assets;
            self.surfaces = Surfaces::of(cx.world.instances.iter(), &assets.meshes, &assets.materials);
            self.available = self.features.available(cx.world.instances.iter().map(|(_, instance)| instance));
            for object in &edit.objects {
                self.prt.held.remove(object);
            }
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
        tags = tags.union(WORLD);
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
        let drawn = DrawStage { order, ..draw(entry, DrawableTags::OBJECT, pass) };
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

/// The color the picture is cleared to, from the clear color of the fog or the
/// sky. The one clear is the window's (`0x910670`); its color is packed to
/// bytes on the way (M `0x4B7E50`: `(int)(c * 255.0)` a channel, truncated) with
/// an alpha of 0.
fn clear_color(rgb: [f32; 3]) -> [f64; 4] {
    let [r, g, b] = rgb.map(|channel| f64::from((f64::from(channel.clamp(0.0, 1.0)) * 255.0) as u8) / 255.0);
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
    hologram: bool,
    group_reader: bool,
    camouflage: bool,
    shield_damaged: bool,
    overshield: bool,
    transfer: bool,
}

impl Answers {
    fn add(&mut self, entry: EntryName) {
        match entry {
            entries::ACTIVE_CAMO => self.camouflage = true,
            entries::SHIELD_DAMAGED => self.shield_damaged = true,
            entries::OVERSHIELD => self.overshield = true,
            entries::PRT => self.transfer = true,
            entry => {
                self.hologram |= entries::HOLOGRAM_GROUP_SOLID.iter().chain(&entries::HOLOGRAM_GROUP_TRANSPARENT).any(|(_, group)| *group == entry);
                self.group_reader |= entry == entries::HOLOGRAM_GROUP_MASK;
            }
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            hologram: self.hologram || other.hologram,
            group_reader: self.group_reader || other.group_reader,
            camouflage: self.camouflage || other.camouflage,
            shield_damaged: self.shield_damaged || other.shield_damaged,
            overshield: self.overshield || other.overshield,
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
            let Some(object) = instance.object.filter(|_| instance.tags.intersects(DrawableTags::OBJECT)) else { continue };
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

/// What of the instances in view draws apart from the others, each with its
/// fade.
#[derive(Default)]
struct Shown {
    sky: Vec<(u32, f32)>,
    /// By object, the farthest first.
    holograms: Vec<(ObjectIndex, Vec<(u32, f32)>)>,
    camouflaged: BTreeMap<ObjectIndex, Vec<(u32, f32)>>,
    damaged: Vec<(u32, f32)>,
    overshielded: Vec<(u32, f32)>,
    /// Empty part lists for what is camouflaged: its shader takes the place of
    /// all solid layers. `None`: nothing is.
    solid: Option<Arc<StageParts>>,
}

// ------------------------------------------------------------ the sky's place

/// Where the sky's model stands for one eye: scaled, turned about the world's
/// up, moved (`0x6CBEB0`, `0x81DA20`).
pub(crate) struct SkyPlace {
    scale: f32,
    /// Cosine and sine.
    turn: [f32; 2],
    at: [f32; 3],
}

impl SkyPlace {
    pub(crate) const ORIGIN: Self = Self { scale: 1.0, turn: [1.0, 0.0], at: [0.0; 3] };

    pub(crate) fn of(sky: &Halo2Sky, eye: [f32; 3]) -> Self {
        let (sin, cos) = sky.global_sky_rotation.sin_cos();
        Self { scale: sky.render_model_scale, turn: [cos, sin], at: eye.map(|axis| axis * sky.movement_scale) }
    }

    /// The model's space to the world's.
    fn matrix(&self) -> Mat4 {
        let ([cos, sin], s, [x, y, z]) = (self.turn, self.scale, self.at);
        [[cos * s, sin * s, 0.0, 0.0], [-sin * s, cos * s, 0.0, 0.0], [0.0, 0.0, s, 0.0], [x, y, z, 1.0]]
    }

    /// A direction of the world along the model's axes.
    fn turned_back(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let [cos, sin] = self.turn;
        [cos * x + sin * y, cos * y - sin * x, z]
    }

    /// The camera as it stands in the model's space.
    pub(crate) fn seen_by(&self, view: &View) -> View {
        let from: [f32; 3] = std::array::from_fn(|axis| view.position[axis] - self.at[axis]);
        View {
            position: self.turned_back(from).map(|axis| axis / self.scale),
            view: mat_mul(&view.view, &self.matrix()),
            forward: self.turned_back(view.forward),
            ..*view
        }
    }

    /// The vertex fog's rows for vertices in the model's space. The first three
    /// are products with a place in the world, the fourth holds densities. A sky
    /// takes the rows of everything else (M `0x910670`): `render_sky` sets none.
    pub(crate) fn fog_rows(&self, rows: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let moved = |[x, y, z, w]: [f32; 4]| {
            let [i, j, k] = self.turned_back([x, y, z]).map(|axis| axis * self.scale);
            [i, j, k, w + dot([x, y, z], self.at)]
        };
        [moved(rows[0]), moved(rows[1]), moved(rows[2]), rows[3]]
    }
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
    held: HashSet<ObjectIndex>,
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
            // A drag changes the transform before the final edit updates the
            // placement's lighting. A cycling probe still follows game time.
            let here = (row.transform, row.cluster.map(|cluster| cluster.bsp));
            let (transform, bsp) = if self.held.contains(&lit.object) { lit.lit_at.unwrap_or(here) } else { here };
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
    use blam_sim::render::render_view::{invert, look_along, mat_vec};

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)
    }

    #[test]
    fn transparent_queue_respects_the_independent_decorator_switch() {
        let particles = DrawableTags::PARTICLES;
        assert_eq!(transparent_tags(false, false), particles);
        assert_eq!(transparent_tags(false, true), particles.union(DrawableTags::DECORATOR));
        assert_eq!(transparent_tags(true, false), particles.union(WORLD));
        assert_eq!(transparent_tags(true, true), particles.union(WORLD).union(DrawableTags::DECORATOR));
    }

    /// The clear color goes through bytes, cut and not rounded, and its alpha is
    /// 0: water and bloom read that alpha.
    #[test]
    fn the_clear_color_is_cut_to_bytes() {
        let bytes = |r: f64, g: f64, b: f64| [r / 255.0, g / 255.0, b / 255.0, 0.0];
        assert_eq!(clear_color([0.1, 0.2, 0.3]), bytes(25.0, 51.0, 76.0));
        assert_eq!(clear_color([0.6, 0.0, 1.0]), bytes(153.0, 0.0, 255.0));
        assert_eq!(clear_color([0.999, 2.0, -1.0]), bytes(254.0, 255.0, 0.0));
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
}
