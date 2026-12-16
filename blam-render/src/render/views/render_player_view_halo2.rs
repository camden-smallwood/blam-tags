//! Halo 2's level frame on the wgpu renderer (H2-B): `render_scene`'s passes
//! for scene type 1 (`M 0x69EEB0`, 1-h2-level §1.3) as a stage table, the
//! depth-as-colour target the fog reads, and the full-screen passes that
//! ship no source (atmospheric and sky fog, the bloom chain, gamma) through
//! H2-X's translator ([`screen`](crate::render::screen_postprocess_halo2)), each with the engine's
//! constants (3-h2-carryover §1.7, §3).
//!
//! The stages, in `render_scene`'s order (step numbers are 1-h2-level's):
//!
//! | Step | Stage | What draws |
//! |---|---|---|
//! | 0 | clear | `render_fog`'s clear colour in bytes, alpha 0; depth, stencil ([`h2_clear_color`]) |
//! | 1 | `h2 texaccum`, `h2 light albedo` | into `target_t` ([`TEXACCUM_TARGET`]) |
//! | 2 | `h2 lightmap`, `h2 object lightmap` | structure by its lightmap implementation; objects by the object path's |
//! | 3–4 | `h2 prt`, `h2 environment` | |
//! | 5, 6 | `h2 decal layer`, `h2 decals 0` | the shader-system decal layer; decal layer 0 (lit alpha blend, pre-light) |
//! | 8 | `h2 self-illumination` | |
//! | 10–12 | `h2 decals 1`, `h2 overlay`, `h2 decals 2-6` | |
//! | 13 | `h2 sky` | the sky, at the far plane |
//! | 14 | `h2 fog layer` | planar fog's sections |
//! | 14b | `z as target` | depth as three colour digits ([`z_target_stage`]) |
//! | 15 | `h2 atmospheric fog`, `h2 sky fog` | full-screen, premultiplied over |
//! | 16 | frame copy, `h2 water` | the refraction copy, then water |
//! | 20–22 | `h2 transparent`, `fx frame copy`, `particles` | far to near; effect scenery's particles when [`H2LevelOptions::particles`] |
//! | 17 / 24 | `h2 patchy fog layers`, `h2 patchy fog` | added by `halo2_compose` ([`crate::render::render_patchy_fog_halo2`]) |
//! | 19 | `h2 weather plates`, `h2 weather` | added by `halo2_compose` ([`crate::render::render_weather_halo2`], [`crate::render::render_weather_halo2`]), before the transparents |
//! | 7 | `h2 shadow generate`, `h2 shadow blur` ×2, `h2 shadow apply` | per caster, added by `halo2_compose` ([`crate::render::render_lightmap_shadows_halo2`]), before self-illumination |
//! | 9 | `h2 light albedo (lights)`, `h2 light diffuse` | added by `halo2_compose` ([`crate::render::render_lights_halo2`]), after self-illumination |
//! | 25 | `h2 selfibloomination clear`, `h2 selfibloomination` | added by `halo2_compose`: alpha cleared to 0, render layer 17 |
//! | 26 | `h2 lens flares` | added by `halo2_compose` ([`crate::render::render_lens_flares_halo2`]), before the postprocess |
//! | 29 | bloom, gamma | `rasterizer_postprocess_scene` (`M 0x90CCA0`) |
//!
//! Weather (step 19, `h2 weather`) is added by `halo2_compose`
//! ([`crate::render::render_weather_halo2`]). First-person models are not in the table. The step-1 `h2 light albedo` stage
//! is the GL preview's single fill (`[deviation]`: the game draws layer 14
//! per light only; one kit template, `tex_bump_one_change_color`, has the
//! layer, and it has no texaccum layer whose output the fill could replace;
//! that its lightmap pass reads no texaccum is `[inferred]`). Halo 2 draws nothing of the world while
//! the camera is outside every cluster ([`h2_world_visible`]); the level
//! view's all-clusters toggle draws it anyway.
//!
//! ## The level composed (from next/level/halo2_compose)
//!
//! A Halo 2 level composed into its scene, on the load's worker, and its
//! game frame each view (package LV-2). H2-E's `halo2_level_assembly` is the
//! engine side; Halo 3's composition (`halo3_compose`) is the model.
//!
//! The debug scene (`scene_build::build_level_scene`: flat materials, the
//! plain layout) stays as it is, so the debug colourings keep working; the
//! game's drawables are added after it, each answering only the Halo 2
//! frame's entries (a debug frame finds no pass in them and draws nothing of
//! them, and the game frame finds none in the debug materials):
//!
//! 1. **Structure.** For every cluster and placed instance the debug scene
//!    placed, a copy drawn with Halo 2's materials: the section's parts
//!    (H2-E's `SectionPartDraw`s: the shader, the lightmap mode and page,
//!    the bucket), each part once per resolved pass of its shader
//!    (`h2::shader::level_resolve`, layer 3 at the section's lightmap mode),
//!    in layer then pass order (a stage draws a mesh's parts in order, so a
//!    layer's second pass follows its first on the same surface). Sections
//!    lit alike share one mesh (a per-vertex instance has its own: its bucket
//!    is in its vertices); a draw's placement and lightmap page are its
//!    instance's ([`H2Instances`]). The copy keeps the original's cluster
//!    and tags, and is listed in the same cluster buckets, so the portal
//!    walk and the cull treat it as the original.
//! 2. **Skies.** Each scenario sky with a render model, loaded as the object
//!    preview loads a model (default variant), every part's layer-15 passes
//!    (`render_sky`, 1-h2-level §4.3); placed per draw around the camera.
//! 3. **The screen quad**: H2-X's full-screen passes from the kit's
//!    executables (`H2LevelScreens`), one part each.
//!
//! Each view ([`Halo2Part::frame`]): the fog of the camera's cluster
//! (`Halo2FogLevel::render_fog`: the gather, the sky drawn, the clear
//! colour, the bloom override), the screen passes' constants from it, and
//! `render_scene`'s stage table (`level_frame::h2_level_frame`). Halo 2 draws
//! no world while the camera is in no cluster; the all-clusters toggle draws
//! it anyway.
//!
//! Objects follow the structure: each created object's model (its
//! placement's variant, rest pose) at its placement, in the cluster the
//! collision puts its origin in, drawing layer 3's implementation 2 with its
//! own lighting record (H2-E's `object_lights`, `chocolate_mountain`).
//!
//! Decorators (H2-D, `games::halo2::decorators`): the scenario's placements,
//! a model once per placement with its own rows, the quads and decals of a
//! cell per set and cluster in one mesh, each in its group's cluster, drawn
//! by the game's gather (camera ± 40 wu, frustum, ≤ 256 leaves, no portals)
//! in a copy of each world layer stage that holds only them. Water
//! (H2-D, `games::halo2::water`): the drawn definition's grid, one instance
//! the `h2 water` stage draws on its own each view (the grid follows the
//! camera; `render_water` is not cluster-gated).
//!
//! Patchy fog (W9, `games::halo2::patchy_fog`): the view's `render_fog`
//! patchy values (with the planar fog's block folded in), the tag read at
//! load, the layer and composite passes placed before or after the sorted
//! transparents by the tag's `sort behind transparents`. The
//! self-illumination bloom layer (render layer 17) is staged after them
//! when any part draws it (`F` then 1).
//!
//! Objects' change colours and functions (W9b): each object chooses its
//! four colours as `object_new` does (`object_choose_change_colors`, the
//! engine's `object_change_colors_halo2`: the placement's overrides, else a
//! pick hashed from its origin among the permutations of its variant), and
//! each draw works them by the object's function values
//! (`object_compute_change_colors`), which the passes' animations also
//! read by name (the object preview's evaluator, idle inputs).
//!
//! Weather (W9b, `games::halo2::weather`): every weather palette entry a
//! cluster names, its systems' still fields drawn by an `h2 weather` stage
//! before the transparents for the entries the view's clusters name. Their
//! background plates (G-H2, `games::halo2::weather_plates`): one screen quad
//! and `weather.rain_snow` material per plate element, given the first
//! frame's values per view and drawn by an `h2 weather plates` stage right
//! before the particles.
//!
//! Lens flares (W9c, `games::halo2::lens_flares`): every scenario sky's
//! lights with a `lens flare`, one material and placeholder instance per
//! reflection, drawn by an `h2 lens flares` stage before the postprocess
//! for the sky the view's fog draws (`render_scene` step 26); and the
//! scenario lights' flares (G-FL, `light_submit_lens_flares`), drawn
//! whatever the sky; and objects' flares at rest (G-H2d,
//! `games::halo2::objects`), drawn as the scenario lights' are.
//!
//! Dynamic lights (W9d, `games::halo2::dynamic_lights`): the scenario's
//! light volumes and the objects' light attachments that shine (sphere
//! lights), each redrawing the structure copies and objects its sphere
//! meets with their shaders' diffuse light layer (render layer 12) through
//! receiver instances listed with their sources, in an `h2 light diffuse`
//! stage right after self-illumination (`render_scene` step 9), each
//! light's albedo layer (render layer 14) in an `h2 light albedo (lights)`
//! stage before it (G-H2).
//!
//! Lightmap shadows (G-H2b, `games::halo2::shadows`): each object that
//! casts (`lightmap shadow mode`, the engine's
//! `render_lightmap_shadows_halo2`) gets a copy of its parts whose shaders
//! have a `shadow generate` layer (its silhouette's only draw) and, per
//! structure copy and other object in its shadow's box, a receiver copy of
//! the parts whose shaders have a `shadow apply` layer; each view stages,
//! per caster it draws, the silhouette into target 10, the two blur passes
//! and the apply, right before self-illumination (`render_scene` step 7).
//!
//! Rest poses (G-H2c, `games::halo2::rest_pose`): each object's model is
//! built in the pose it rests in (`object_rest_pose_halo2`: a unit's
//! `combat:<class>:<type>:idle`, or `landing_dead` 4 frames from its end
//! when placed dead; scenery's `idle`; a device's `device:position` at its
//! position), its vertices skinned on the CPU; the meshes are keyed by the
//! pose too. A vehicle lays its overlays at rest (G-H2f,
//! `rest_pose::vehicle_rest_skinning`), its suspensions' ground rays cast
//! against the level from its placement, so each vehicle's mesh is its own.
//!
//! Not composed yet: frustum lights. The water's reflection
//! target is cleared to the horizon colour and the view's sky drawn into it
//! from the mirrored camera before the water stage.

use std::sync::Arc;
use crate::render_methods::render_method_submit_halo2::FRAME_COPY_TARGET;
use crate::render_methods::render_method_submit_halo2::H2_TARGET_FORMAT;
use crate::render_methods::render_method_submit_halo2::TEXACCUM_TARGET;
use crate::render::screen_postprocess_halo2::H2_SCREEN;
use crate::render::screen_postprocess_halo2::H2ScreenMaterial;
use crate::render::screen_postprocess_halo2::LINEAR_CLAMP;
use crate::render::screen_postprocess_halo2::ScreenCoord;
use crate::render::screen_postprocess_halo2::ScreenVertex;
use crate::render::screen_postprocess_halo2::gradient_texture;
use crate::render::screen_postprocess_halo2::screen_state;
use crate::render::screen_postprocess_halo2::screen_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_shade::dxbc::{Library, Role};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use blam_sim::objects::object_change_colors_halo2::{Halo2ChangeColors, choose_change_colors, halo2_change_colors_load};
use blam_sim::objects::object_placement::{CreatedObject, ObjectType};
use blam_sim::scenario::scenario::Placement;
use blam_sim::objects::object_rest_pose_halo2::{Halo2RestPose, Halo2UnitWeapon, halo2_initial_weapon, halo2_placement_rest_pose};
use blam_sim::physics::collisions::LeafLocator as _;
use blam_sim::render::render_patchy_fog_halo2::{PatchyFogDefinition, halo2_patchy_fog_load, patchy_fog_draws, render_patchy_fog};
use blam_sim::render::render_primitive_halo2::{SectionKind, SectionPartDraw};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_fog_halo2::{FogMode, Halo2FogLevel, Halo2RenderFog, gamma as fog_gamma};
use blam_sim::scenario::scenario_level_assembly_halo2::Halo2LevelAssembly;
use blam_sim::scenario::scenario_lightmap::LightmapKind;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use crate::render::render_structure::InstanceOrigin;
use crate::render::render_structure::LevelScene;
use crate::render::render_structure::MeshOrigin;
use crate::render::render_structure::Timings;
use crate::render::render_structure::build_level_scene;
use crate::render::render_structure::point3d;
use crate::render::render_structure::starting_camera;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render::render_structure_halo2::H2LevelResolver;
use blam_sim::render::render_primitive_halo2::H2LevelUse;
use blam_sim::render::render_primitive_halo2::H2LightmapMode;
use blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR;
use crate::render::render_structure_halo2::DEFAULT_LIGHTMAP;
use crate::render::render_structure_halo2::H2FogShared;
use crate::render::render_structure_halo2::H2FogView;
use crate::render::render_structure_halo2::H2InstanceData;
use crate::render::render_structure_halo2::H2Instances;
use crate::render::render_structure_halo2::H2LevelPassMaterial;
use crate::render::render_structure_halo2::H2Placement;
use crate::render::render_structure_halo2::bitmap_texture;
use blam_sim::scenario::scenario_fog_halo2::fog_rows;
use crate::render::render_structure_halo2::h2_level_layout;
use crate::render::render_structure_halo2::lightmap_texture;
use crate::render::render_structure_halo2::model_vertex_bytes;
use crate::render::render_structure_halo2::structure_vertex_bytes;
use crate::render::render_lights_halo2::H2LightReceiver;
use crate::render::render_lights_halo2::LIGHT_ALBEDO;
use crate::render::render_lights_halo2::LIGHT_DIFFUSE;
use crate::render::render_lights_halo2::LIGHT_RECEIVER;
use crate::render::render_lights_halo2::light_stage_at;
use crate::render::render_lights_halo2::receivers_in_view;
use blam_sim::objects::lights_halo2::{H2DynamicLight, light_reaches};
use crate::render::views::object_view_halo2::layer_entry;
use crate::render::render_patchy_fog_halo2::H2PatchyShared;
use crate::render::render_patchy_fog_halo2::H2PatchyView;
use crate::render::render_patchy_fog_halo2::PATCHY_LAYERS_INDEX;
use crate::render::render_patchy_fog_halo2::PATCHY_LAYERS_TARGET;
use crate::render::render_patchy_fog_halo2::layers_size;
use crate::render::render_patchy_fog_halo2::patchy_entries;
use crate::render::render_patchy_fog_halo2::patchy_materials;
use crate::render::screen_postprocess_halo2::screen_instance;
use crate::render::screen_postprocess_halo2::screen_quad;
use crate::render::render_lightmap_shadows_halo2::H2ShadowShared;
use blam_sim::objects::object_rest_pose_halo2::rest_skinning;
use blam_sim::objects::object_rest_pose_halo2::skin_vertices;
use blam_sim::objects::object_rest_pose_halo2::vehicle_rest_skinning;
use blam_sim::objects::object_rest_pose_halo2::GroundRay;
use blam_sim::render::render_lens_flares_halo2::{H2ObjectFlare, object_flares};
use blam_sim::objects::object_rest_pose_halo2::posed_markers;
use blam_sim::objects::objects_halo2::H2ObjectState;
use blam_sim::scenario::scenario_fog_halo2::{PlanarFlags, RASTERIZER_FOG_PLANAR_SEPARATE_ENABLED, cluster_in_planar_fog, planar_split_instances};
use blam_sim::decorators::decorators_halo2::gather_decorators;
use blam_sim::objects::object_change_colors_halo2::placement_change_colors;
use blam_sim::objects::object_placement_halo2::{object_group_tag, placement_transform};
use blam_sim::structures::structures_halo2::{H2Probe, h2_probe_sample, h2_probes_of};
use blam_sim::geometry::geometry_definitions_halo2::h2_prt_lighting;
use crate::render::views::render_player_view::LevelSource;
use blam_sim::math::bounds::Aabb;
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
use crate::render::render_instance::PickId;
use crate::render::render_mesh::SortPoint;
use blam_tags::tag_source::TagSource;

/// The full-screen roles the level frame draws.
#[cfg(any(test, feature = "test-support"))]
pub const SCREEN_ROLES: [Role; 7] =
    [Role::FogAtmospheric, Role::FogSky, Role::BloomThreshold, Role::ScreenCopy, Role::BloomBlur4, Role::BloomComposite, Role::ScreenGamma];

/// `target_z` (rasterizer target 3): depth as colour digits.
pub const Z_TARGET: TargetRef = TargetRef::Frame(2);
/// Target 39, `resolved`: the scene copied for the bloom and gamma to read.
pub const RESOLVED_TARGET: TargetRef = TargetRef::Frame(3);
/// Targets 5, 6, 7 and 8: `bloom_downsampled`, `bloom_downsampled2`,
/// `bloom_primary`, `bloom_secondary`.
pub const BLOOM_DOWNSAMPLED: TargetRef = TargetRef::Frame(4);
pub const BLOOM_DOWNSAMPLED2: TargetRef = TargetRef::Frame(5);
pub const BLOOM_PRIMARY: TargetRef = TargetRef::Frame(6);
pub const BLOOM_SECONDARY: TargetRef = TargetRef::Frame(7);

/// What the world stages select.
pub const WORLD: DrawableTags =
    DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT).union(DrawableTags::DECORATOR);

/// Whether the frame draws the world: Halo 2 draws nothing while the camera
/// is in no cluster (`CameraClusterState` is `None` before any leaf); the
/// level view's all-clusters toggle draws it anyway.
pub fn h2_world_visible(camera_cluster: Option<u16>, all_clusters: bool) -> bool {
    camera_cluster.is_some() || all_clusters
}

/// A bloom target's size for a `scene`-sized frame: `side·A × side`, A the
/// back buffer's width over its height (`rasterizer_targets_allocate`
/// `M 0x9464F0`), the width truncated.
pub fn bloom_size(scene: [u32; 2], side: u32) -> [u32; 2] {
    let width = u64::from(side) * u64::from(scene[0]) / u64::from(scene[1].max(1));
    [(width as u32).max(1), side]
}

/// The frame's own targets for a `scene`-sized frame, in [`TargetRef::Frame`]
/// order: texaccum, frame copy, `target_z`, resolved, the four bloom targets.
pub fn h2_level_targets(scene: [u32; 2]) -> Vec<TargetDesc> {
    let target = |name, size| TargetDesc { name, format: H2_TARGET_FORMAT, size };
    vec![
        target("texaccum", None),
        target("frame copy", None),
        target("z as target", None),
        target("resolved", None),
        target("bloom downsampled", Some(bloom_size(scene, 480))),
        target("bloom downsampled2", Some(bloom_size(scene, 240))),
        target("bloom primary", Some(bloom_size(scene, 120))),
        target("bloom secondary", Some(bloom_size(scene, 120))),
    ]
}

/// The bloom's two numbers, `rasterizer_postprocess_scene`'s defaults
/// (3-h2-carryover §3.1) and a fog or sky override.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2Bloom {
    pub threshold: f32,
    /// `b`, the composite's brightness.
    pub brightness: f32,
    /// Whether the self-illumination bloom layer (17) began this scene: the
    /// frame's alpha then blooms grey (`F`).
    pub selfibloomination: bool,
}

/// `rasterizer_bloom_default_threshold`.
pub const BLOOM_THRESHOLD: f32 = 0.9;
/// `clamp01((0.5 + 1) × 0.5 × 0.5)`: the two-point table's constant 0.5s.
pub const BLOOM_BRIGHTNESS: f32 = 0.375;

impl Default for H2Bloom {
    fn default() -> Self {
        Self { threshold: BLOOM_THRESHOLD, brightness: BLOOM_BRIGHTNESS, selfibloomination: false }
    }
}

impl H2Bloom {
    /// With an override of `amount` (above 0 applies), its threshold and
    /// brightness: `lerp(default, override, amount)`.
    pub fn overridden(amount: f32, threshold: f32, brightness: f32) -> Self {
        let mut bloom = Self::default();
        if amount > 0.0 {
            bloom.threshold = BLOOM_THRESHOLD + (threshold - BLOOM_THRESHOLD) * amount;
            bloom.brightness = BLOOM_BRIGHTNESS + (brightness - BLOOM_BRIGHTNESS) * amount;
        }
        bloom
    }

    fn f(self) -> f32 {
        if self.selfibloomination { 1.0 } else { 0.0 }
    }

    /// Step 1's `constants` = `(F, 0, 0.125, threshold)` and `tex_size` =
    /// the tap offset `(⌊W/w₇⌋·0.25/W, ⌊H/h₇⌋·0.25/H)`.
    pub fn threshold_constants(self, scene: [u32; 2]) -> ([f32; 4], [f32; 2]) {
        let primary = bloom_size(scene, 120);
        let offset = |side: u32, small: u32| (side / small.max(1)) as f32 * 0.25 / side.max(1) as f32;
        ([self.f(), 0.0, 0.125, self.threshold], [offset(scene[0], primary[0]), offset(scene[1], primary[1])])
    }

    /// Step 5's `brightness` = `(b, b, b, 1)` and `bloom_alpha_flag.x` = F.
    pub fn composite_constants(self) -> ([f32; 4], f32) {
        let b = self.brightness;
        ([b, b, b, 1.0], self.f())
    }
}

/// The vertex side of the bloom pass `role` for a `scene`-sized frame
/// (S4-H2, read in `halo2_tag_test`): the threshold and the composite are
/// drawn by `rasterizer_fullscreen_pass_to_target` (`M 0x944F70`) with its
/// last argument set, so its bounds are the scene's `(0, W, 0, H)`
/// (`sub_90C700(0)`) and its texture coordinate is `sub_944A00`'s stage 1,
/// the half-texel UV of the scene (`sub_9457A0`), in both passes, whatever
/// the target's size; the copies (`rasterizer_copy_to_target` `M 0x90C150`,
/// `sub_945B20` over the full window) and the blurs (`sub_945140` →
/// `sub_9386D0`) take the corner itself. As this renderer's rows hold it:
/// [`ScreenCoord::half_texel_turned`].
pub fn bloom_vertex(role: Role, scene: [u32; 2]) -> ScreenVertex {
    let mut vertex = ScreenVertex::default();
    if matches!(role, Role::BloomThreshold | Role::BloomComposite) {
        vertex.coords[0] = ScreenCoord::half_texel_turned(scene[0], scene[1]);
    }
    vertex
}

/// The four blur passes' kernels (`rasterizer_blur_target` `M 0x938F30`,
/// mode 1, 4 taps) over a `size`d bloom target: taps at `(±0.5·s/w,
/// ±0.5·s/h)` with `s` 1 and × 1.25 a pass (`1 + box`, box 0.25), colour
/// weight 0.25 (the mean) and alpha weight 0.7 (`0.5 × 0.7` a tap: 1.4 ×
/// the mean alpha).
pub fn blur_kernels(size: [u32; 2]) -> [[[f32; 4]; 4]; 4] {
    let mut kernels = [[[0.0; 4]; 4]; 4];
    let mut scale = 1.0f32;
    for kernel in &mut kernels {
        let (dx, dy) = (0.5 * scale / size[0].max(1) as f32, 0.5 * scale / size[1].max(1) as f32);
        for (tap, (sx, sy)) in kernel.iter_mut().zip([(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]) {
            *tap = [sx * dx, sy * dy, 0.25, 0.7];
        }
        scale *= 1.25;
    }
    kernels
}

/// The gamma pass's `gamma_bright`: `(display_gamma + (gamma − 1),
/// display_brightness)` (`rasterizer_gamma_brightness_pass` `M 0x944AC0`);
/// a gamma below 0.1 is 1. A preview's display settings are (1, 0).
pub fn gamma_constants(gamma: f32, display_gamma: f32, display_brightness: f32) -> [f32; 2] {
    let gamma = if gamma < 0.1 { 1.0 } else { gamma };
    [display_gamma + (gamma - 1.0), display_brightness]
}

/// What the atmospheric pass reads of `render_fog` (3-h2-carryover §1.7):
/// each layer's colour, density and distance bounds, the sky fog's
/// premultiplied colour and alpha, and the far and near clip.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2AtmosphericFog {
    pub color: [f32; 3],
    pub density: f32,
    pub distance: [f32; 2],
    pub secondary_color: [f32; 3],
    pub secondary_density: f32,
    pub secondary_distance: [f32; 2],
    pub sky_color: [f32; 3],
    pub sky_alpha: f32,
    pub z_near: f32,
    pub z_far: f32,
}

pub fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

impl H2AtmosphericFog {
    /// `c0` = (clamp01(colour·density), clamp01(density)), `c1` the same for
    /// the secondary layer, `c2` = clamp01(sky colour, alpha).
    pub fn constants(&self) -> [[f32; 4]; 3] {
        let layer = |color: [f32; 3], density: f32| {
            let c = color.map(|channel| clamp01(channel * density));
            [c[0], c[1], c[2], clamp01(density)]
        };
        let sky = self.sky_color.map(clamp01);
        [layer(self.color, self.density), layer(self.secondary_color, self.secondary_density), [sky[0], sky[1], sky[2], clamp01(self.sky_alpha)]]
    }

    /// The pass's coordinates for a `size`d viewport: TEXCOORD0 the screen
    /// UV, TEXCOORD1 and 2 `(z_far/(max−min), 0, −min/(max−min))` for each
    /// layer (denominators floored at 1e-4), TEXCOORD3 the half-texel UV.
    pub fn vertex(&self, size: [u32; 2]) -> ScreenVertex {
        let depth = |[min, max]: [f32; 2]| {
            let range = (max - min).max(1e-4);
            ScreenCoord::constant([self.z_far / range, 0.0, -min / range])
        };
        let mut vertex = ScreenVertex::default();
        vertex.coords[1] = depth(self.distance);
        vertex.coords[2] = depth(self.secondary_distance);
        vertex.coords[3] = ScreenCoord::half_texel(size[0], size[1]);
        vertex
    }
}

/// The depth-as-colour pass: each pixel's view depth over `z_far − z_near`
/// as three base-256 digits (`r = ⌊d·256⌋/256`, `g = frac(⌊d·65536⌋/256)`,
/// `b = frac(⌊d·16777216⌋/256)`), what every shader-system `.psh` writes as
/// its second output under `MRT` (3-h2-carryover §1.5); where nothing was
/// drawn, the clear value, white. Depth is the renderer's reversed infinite
/// projection with near plane `near`: view depth = `near / depth`.
pub fn z_target_stage(near: f32, z_far: f32, z_near: f32) -> ShaderStage {
    let literal = |value: f32| if value.is_finite() { format!("{value:?}") } else { "0.0".to_owned() };
    let source = format!(
        r#"
@group(0) @binding(0) var scene_depth: texture_2d<f32>;

@fragment
pub fn fs_h2_z_target(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let depth = textureLoad(scene_depth, vec2<i32>(frag.xy), 0).r;
    if (depth <= 0.0) {{
        return vec4<f32>(1.0);
    }}
    let d = ({near} / depth) / {range};
    let r = floor(d * 256.0) / 256.0;
    let g = fract(floor(d * 65536.0) / 256.0);
    let b = fract(floor(d * 16777216.0) / 256.0);
    return vec4<f32>(r, g, b, 1.0);
}}
"#,
        near = literal(near),
        range = literal((z_far - z_near).max(1e-4)),
    );
    ShaderStage { label: "halo 2 z as target", source: StageSource::Wgsl(Arc::from(source)), entry: "fs_h2_z_target".to_owned() }
}

/// Every stage's entry, beside the object frame's shared ones.
pub mod entries {
    use super::EntryName;

    pub const DECAL_LAYER: EntryName = EntryName("h2 decal layer");
    pub const DECALS_PRELIGHT: EntryName = EntryName("h2 decals 0");
    pub const DECALS_ALPHA_BLEND: EntryName = EntryName("h2 decals 1");
    pub const DECALS_LATE: EntryName = EntryName("h2 decals 2-6");
    pub const SKY: EntryName = EntryName("h2 sky");
    pub const FOG_LAYER: EntryName = EntryName("h2 fog layer");
    pub const WATER: EntryName = EntryName("h2 water");
    pub const ATMOSPHERIC_FOG: EntryName = EntryName("h2 atmospheric fog");
    pub const SKY_FOG: EntryName = EntryName("h2 sky fog");
    pub const BLOOM_THRESHOLD: EntryName = EntryName("h2 bloom threshold");
    pub const BLOOM_COPY: [EntryName; 2] = [EntryName("h2 bloom copy 1"), EntryName("h2 bloom copy 2")];
    pub const BLOOM_BLUR: [EntryName; 4] = [EntryName("h2 bloom blur 0"), EntryName("h2 bloom blur 1"), EntryName("h2 bloom blur 2"), EntryName("h2 bloom blur 3")];
    pub const BLOOM_COMPOSITE: EntryName = EntryName("h2 bloom composite");
    pub const GAMMA: EntryName = EntryName("h2 gamma");
    /// Render layer 17, `selfibloomination` (template layer `bloom`): the
    /// passes that write the frame's alpha the bloom blooms (`F`).
    pub const SELFIBLOOMINATION: EntryName = EntryName("h2 selfibloomination");

    /// A hologram group's layers (H2-HOLO): `render_hologram_group` (MCC
    /// tool `0x8E0040`, the `hologram group #%d` node's draw) draws render
    /// layers 1, 3, 8, 7, 2, 16, 15 and 21 of its objects alone, each
    /// world entry's pass under its group twin, in that order.
    pub const HOLOGRAM_GROUP: [(EntryName, EntryName); 7] = [
        (EntryName("h2 texaccum"), EntryName("h2 hologram group texaccum")),
        (EntryName("h2 object lightmap"), EntryName("h2 hologram group lightmap")),
        (EntryName("h2 environment"), EntryName("h2 hologram group environment")),
        (EntryName("h2 self-illumination"), EntryName("h2 hologram group self-illumination")),
        (EntryName("h2 overlay"), EntryName("h2 hologram group overlay")),
        (EntryName("h2 transparent"), EntryName("h2 hologram group transparent")),
        (EntryName("h2 hologram"), EntryName("h2 hologram group hologram")),
    ];

    /// The entry an object in a hologram group draws `entry`'s pass under:
    /// its group twin; render layer 17 (`selfibloomination`) as the world's,
    /// which `render_scene` draws for every group after the transparents;
    /// `None` for a layer the group does not draw (light albedo, `sh prt`).
    pub fn hologram_group_entry(entry: EntryName) -> Option<EntryName> {
        if entry == SELFIBLOOMINATION {
            return Some(entry);
        }
        HOLOGRAM_GROUP.iter().find(|(world, _)| *world == entry).map(|(_, group)| *group)
    }
}

/// What the level frame draws beyond its fixed passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2LevelOptions {
    /// The world stages draw ([`h2_world_visible`]).
    pub world: bool,
    pub sky: bool,
    /// `render_fog`'s atmospheric pass runs (fog mode 1, 4, 5 or planar
    /// separate).
    pub atmospheric_fog: bool,
    /// The sky fog pass runs (mode 2 or 3, sky fog alpha above 0).
    pub sky_fog: bool,
    pub bloom: bool,
    /// The sky's instance (`structure_get_sky`'s choice, LV-2): the sky
    /// stage draws it alone, whatever the frame's cull kept (the sky model
    /// is placed per draw around the camera, so its own bounds mean
    /// nothing to the cull). `None` draws the frame's `SKY` instances.
    pub sky_instance: Option<u32>,
    /// Effect scenery's particles draw (W11): a frame copy for frame
    /// distortion (W3) and the particle stage right after `h2 transparent`
    /// (`[inferred]`: with the transparents, steps 20–22; their order inside
    /// them is not traced).
    pub particles: bool,
    /// Some object is in a hologram group (H2-HOLO): the frame copy and
    /// [`entries::HOLOGRAM_GROUP`]'s stages draw before `h2 transparent`.
    pub holograms: bool,
}

impl Default for H2LevelOptions {
    fn default() -> Self {
        Self { world: true, sky: true, atmospheric_fog: false, sky_fog: false, bloom: true, sky_instance: None, particles: false, holograms: false }
    }
}

/// The colour Halo 2 clears a view's picture to, from `render_fog`'s clear
/// colour `rgb` (`render_player_window` M `0x69EAD0`: the fog's result at +4,
/// or the sky's clear colour when `structure_get_sky` reports one). The one
/// clear of the picture is the window begin's (`sub_910670` M `0x910670`,
/// `sub_90B630(0x61, ..)` at `0x9107E0`: colour, depth 1, stencil 0), with
/// the colour packed by `sub_4B7E50` (M `0x4B7E50`: `(int)(c * 255.0)` per
/// channel, truncated, alpha byte 0) and cleared by `ClearRenderTargetView`
/// as `(r, g, b, 0) / 255`. `rasterizer_scene_begin` (M `0x90E280`) clears
/// only in scene mode 2, which the level frame never is
/// (`rasterizer_render_scene` M `0x90E110` passes 0); the render layers'
/// clears (`render_layer_begin` table M `0xCC8F34`) go to other targets.
pub fn h2_clear_color(rgb: [f32; 3]) -> [f64; 4] {
    let [r, g, b] = rgb.map(|channel| f64::from((f64::from(channel.clamp(0.0, 1.0)) * 255.0) as u8) / 255.0);
    [r, g, b, 0.0]
}

/// The level frame's stage table (see the module doc) for a `scene`-sized
/// frame from `view`, `screen` being the screen quad's instance, cleared to
/// `clear` (`render_fog`'s clear colour, through [`h2_clear_color`]).
/// `z_target` is the depth-as-colour stage's registered shader.
pub fn h2_level_frame(view: &View, screen: u32, clear: [f32; 3], options: H2LevelOptions, z_target: ShaderStage) -> FrameDesc {
    let depth = Some(TargetRef::Depth);
    let on_picture = TargetSet { color: vec![TargetRef::Ldr], depth, inputs: Vec::new() };
    let world = |name: &'static str, entry: EntryName, color: TargetRef, pass: PassFilter, order: DrawOrder| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![color], depth, inputs: Vec::new() },
        select: Select { tags: WORLD, pass },
        entry,
        order,
        ..StageDesc::default()
    };
    let screen_view = Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: vec![(screen, 1.0)], objects: Vec::new() }), viewport: None });
    let screen_pass = |entry: EntryName, color: TargetRef, with_depth: bool| StageDesc {
        name: entry.0,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![color], depth: if with_depth { depth } else { None }, inputs: Vec::new() },
        select: Select { tags: H2_SCREEN, pass: PassFilter::All },
        entry,
        order: DrawOrder::StateSorted,
        view: Some(screen_view.clone()),
        ..StageDesc::default()
    };
    let mut stages = vec![StageDesc {
        name: "clear",
        kind: StageKind::Clear,
        targets: on_picture,
        // The window begin's clear (`sub_910670` at `0x9107E0`), alpha 0:
        // the water's blend (inverse dst alpha / dst alpha) keeps the frame
        // only where earlier passes wrote alpha.
        clear: Some(ClearValues { color: Some(h2_clear_color(clear)), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
        ..StageDesc::default()
    }];
    let shared = |name: &'static str| crate::render::views::object_view_halo2::layer_entry(layer_named(name), None).expect("an object frame layer");
    if options.world {
        let opaque = |name: &'static str, entry: EntryName| world(name, entry, TargetRef::Ldr, PassFilter::Opaque, DrawOrder::BackToFront);
        stages.push(StageDesc {
            clear: Some(ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), depth: None, stencil: None }),
            ..world("h2 texaccum", shared("texaccum"), TEXACCUM_TARGET, PassFilter::Opaque, DrawOrder::BackToFront)
        });
        stages.push(world("h2 light albedo", shared("light albedo"), TEXACCUM_TARGET, PassFilter::Opaque, DrawOrder::BackToFront));
        stages.push(opaque("h2 lightmap", shared("lightmap")));
        stages.push(opaque("h2 object lightmap", shared("object lightmap")));
        stages.push(opaque("h2 prt", shared("prt")));
        stages.push(opaque("h2 environment", shared("environment")));
        stages.push(opaque("h2 decal layer", entries::DECAL_LAYER));
        stages.push(StageDesc { select: Select { tags: DrawableTags::DECAL, pass: PassFilter::All }, ..opaque("h2 decals 0", entries::DECALS_PRELIGHT) });
        stages.push(opaque("h2 self-illumination", shared("self-illumination")));
        stages.push(StageDesc { select: Select { tags: DrawableTags::DECAL, pass: PassFilter::All }, ..opaque("h2 decals 1", entries::DECALS_ALPHA_BLEND) });
        stages.push(opaque("h2 overlay", shared("overlay")));
        stages.push(StageDesc { select: Select { tags: DrawableTags::DECAL, pass: PassFilter::All }, ..opaque("h2 decals 2-6", entries::DECALS_LATE) });
    }
    if options.sky {
        let own = options.sky_instance.map(|sky| {
            Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: vec![(sky, 1.0)], objects: Vec::new() }), viewport: None })
        });
        stages.push(StageDesc {
            select: Select { tags: DrawableTags::SKY, pass: PassFilter::All },
            view: own,
            ..world("h2 sky", entries::SKY, TargetRef::Ldr, PassFilter::All, DrawOrder::StateSorted)
        });
    }
    if options.world {
        stages.push(world("h2 fog layer", entries::FOG_LAYER, TargetRef::Ldr, PassFilter::All, DrawOrder::BackToFront));
    }
    stages.push(StageDesc {
        name: "z as target",
        kind: StageKind::FullScreen(z_target.id()),
        targets: TargetSet { color: vec![Z_TARGET], depth: None, inputs: vec![TargetRef::Depth] },
        ..StageDesc::default()
    });
    if options.atmospheric_fog {
        stages.push(screen_pass(entries::ATMOSPHERIC_FOG, TargetRef::Ldr, true));
    }
    if options.sky_fog {
        stages.push(screen_pass(entries::SKY_FOG, TargetRef::Ldr, true));
    }
    stages.push(StageDesc { name: "frame copy", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: FRAME_COPY_TARGET.index() }, ..StageDesc::default() });
    if options.world {
        stages.push(StageDesc {
            select: Select { tags: DrawableTags::WATER, pass: PassFilter::All },
            ..world("h2 water", entries::WATER, TargetRef::Ldr, PassFilter::All, DrawOrder::BackToFront)
        });
        if options.holograms {
            stages.extend(hologram_group_stages(&world));
        }
        if options.particles {
            // H2-FX-AUDIT: the particles are nodes of the one transparent
            // list (`sub_815E80` → `sub_B2DBA0`, type 3, sorted with the rest
            // by `sub_8E0190`), so they draw in the transparent stage (their
            // materials answer its entry, `halo2_compose`). They read the
            // frame copy for frame distortion (W3; the game copies before
            // each such system, `sub_915630`: one copy before the list is the
            // deviation).
            stages.push(crate::render::render_distortions::frame_copy_stage(TargetRef::Ldr, FRAME_COPY_TARGET));
            stages.push(StageDesc {
                select: Select { tags: WORLD.union(DrawableTags::PARTICLES), pass: PassFilter::Transparent },
                ..world("h2 transparent", shared("transparent"), TargetRef::Ldr, PassFilter::Transparent, DrawOrder::BackToFront)
            });
        } else {
            stages.push(world("h2 transparent", shared("transparent"), TargetRef::Ldr, PassFilter::Transparent, DrawOrder::BackToFront));
        }
    }
    let resolve = || StageDesc { name: "resolve", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: RESOLVED_TARGET.index() }, ..StageDesc::default() };
    if options.bloom {
        stages.push(resolve());
        stages.push(screen_pass(entries::BLOOM_THRESHOLD, BLOOM_DOWNSAMPLED, false));
        stages.push(screen_pass(entries::BLOOM_COPY[0], BLOOM_DOWNSAMPLED2, false));
        stages.push(screen_pass(entries::BLOOM_COPY[1], BLOOM_PRIMARY, false));
        for (pass, entry) in entries::BLOOM_BLUR.into_iter().enumerate() {
            stages.push(screen_pass(entry, if pass % 2 == 0 { BLOOM_SECONDARY } else { BLOOM_PRIMARY }, false));
        }
        stages.push(screen_pass(entries::BLOOM_COMPOSITE, TargetRef::Ldr, false));
    }
    stages.push(resolve());
    stages.push(screen_pass(entries::GAMMA, TargetRef::Ldr, false));
    FrameDesc { targets: h2_level_targets(view.size), stages, shaders: vec![z_target] }
}

/// The hologram groups' stages (H2-HOLO), given the frame's world stage
/// maker. `render_hologram_group` (MCC tool `0x8E0040`) first copies the
/// frame (`sub_B0A820`: the `GLOBAL active camo` texture its layer-21 pass
/// reads, the background behind the object), then draws its objects' render
/// layers 1, 3, 8, 7, 2, 16, 15 and 21 (`sub_8D9B20`). An object in a group
/// draws in no other layer, so its own shaders draw here, over the copy that
/// holds what is behind it, and its hologram shader's pass blends that
/// copy back over them. `[deviation]`: the game sorts each group among the
/// transparents by its distance (a node of type 3 in the transparent list,
/// `sub_8E0AE0`); every group draws here before them, together; and the
/// planar fog layer (16) is not drawn in the group.
pub fn hologram_group_stages(world: &dyn Fn(&'static str, EntryName, TargetRef, PassFilter, DrawOrder) -> StageDesc) -> Vec<StageDesc> {
    let mut stages = vec![StageDesc { name: "hologram frame copy", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: FRAME_COPY_TARGET.index() }, ..StageDesc::default() }];
    for (world_entry, entry) in entries::HOLOGRAM_GROUP {
        let (target, filter) = match world_entry.0 {
            "h2 texaccum" => (TEXACCUM_TARGET, PassFilter::Opaque),
            "h2 transparent" => (TargetRef::Ldr, PassFilter::Transparent),
            _ => (TargetRef::Ldr, PassFilter::Opaque),
        };
        stages.push(world(entry.0, entry, target, filter, DrawOrder::BackToFront));
    }
    stages
}

/// The object frame's layer called `name` (its entry minus `h2 `).
pub fn layer_named(name: &str) -> blam_sim::render::render_layers_dx9::Dx9Layer {
    use blam_sim::render::render_layers_dx9::Dx9Layer;
    match name {
        "texaccum" => Dx9Layer::Texaccum,
        "light albedo" => Dx9Layer::LightAlbedo,
        "lightmap" => Dx9Layer::Lightmap,
        "object lightmap" => Dx9Layer::ObjectLightmap,
        "prt" => Dx9Layer::Prt,
        "environment" => Dx9Layer::Environment,
        "self-illumination" => Dx9Layer::SelfIllumination,
        "overlay" => Dx9Layer::Overlay,
        "hologram" => Dx9Layer::Hologram,
        _ => Dx9Layer::Transparent,
    }
}

/// The full-screen passes' materials, in [`H2LevelScreens::entries`] order:
/// what the screen quad's parts draw.
pub struct H2LevelScreens {
    pub materials: Vec<Arc<H2ScreenMaterial>>,
    /// Roles the kit did not supply, with why: their stages draw nothing.
    pub missing: Vec<String>,
}

/// Premultiplied over with the blend factor (`SRCBLEND = BLENDFACTOR`,
/// `DESTBLEND = INVSRCALPHA`, factor `0x00FFFFFF`): the fog passes' blend.
pub fn fog_blend() -> (BlendKey, [f64; 4]) {
    let component = |src| wgpu::BlendComponent { src_factor: src, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let blend = wgpu::BlendState { color: component(wgpu::BlendFactor::Constant), alpha: component(wgpu::BlendFactor::Constant) };
    (BlendKey::new(Some(blend)), [1.0, 1.0, 1.0, 0.0])
}

/// The composite's `dst + src·(1 − dst)` (`SRCBLEND = INVDESTCOLOR`,
/// `DESTBLEND = ONE`).
pub fn screen_blend() -> BlendKey {
    let component = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusDst, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component }))
}

impl H2LevelScreens {
    /// Each pass's entry and role, in stage order.
    pub fn entries() -> Vec<(EntryName, Role)> {
        let mut list = vec![
            (entries::ATMOSPHERIC_FOG, Role::FogAtmospheric),
            (entries::SKY_FOG, Role::FogSky),
            (entries::BLOOM_THRESHOLD, Role::BloomThreshold),
            (entries::BLOOM_COPY[0], Role::ScreenCopy),
            (entries::BLOOM_COPY[1], Role::ScreenCopy),
        ];
        list.extend(entries::BLOOM_BLUR.map(|entry| (entry, Role::BloomBlur4)));
        list.extend([(entries::BLOOM_COMPOSITE, Role::BloomComposite), (entries::GAMMA, Role::ScreenGamma)]);
        list
    }

    /// Every pass from `library` (a role the kit lacks is noted and its
    /// stage draws nothing).
    pub fn new(library: &Library) -> Self {
        let (mut materials, mut missing) = (Vec::new(), Vec::new());
        let point = SamplerState::point_clamp();
        let frame = |target: TargetRef, sampler: SamplerState| MaterialTexture::frame(target, sampler);
        for (entry, role) in Self::entries() {
            let built = screen_stage(library, role).and_then(|stage| {
                let (state, constant, textures) = match role {
                    Role::FogAtmospheric => {
                        let (blend, constant) = fog_blend();
                        // Stage 0 = target 3, point; stage 2 = the gradient.
                        let textures = stage.texture_slots.iter().map(|slot| if *slot == 0 { frame(Z_TARGET, point) } else { gradient_texture() }).collect();
                        (screen_state(blend, wgpu::CompareFunction::Always), Some(constant), textures)
                    }
                    Role::FogSky => {
                        let (blend, constant) = fog_blend();
                        // `LESSEQUAL` at the far plane: where nothing drew.
                        (screen_state(blend, wgpu::CompareFunction::GreaterEqual), Some(constant), Vec::new())
                    }
                    _ => {
                        let source = match entry {
                            entries::BLOOM_THRESHOLD | entries::GAMMA => RESOLVED_TARGET,
                            e if e == entries::BLOOM_COPY[0] => BLOOM_DOWNSAMPLED,
                            e if e == entries::BLOOM_COPY[1] => BLOOM_DOWNSAMPLED2,
                            e if e == entries::BLOOM_BLUR[1] || e == entries::BLOOM_BLUR[3] => BLOOM_SECONDARY,
                            _ => BLOOM_PRIMARY,
                        };
                        let sampler = if role == Role::ScreenGamma { point } else { LINEAR_CLAMP };
                        let blend = if role == Role::BloomComposite { screen_blend() } else { BlendKey::NONE };
                        (screen_state(blend, wgpu::CompareFunction::Always), None, stage.texture_slots.iter().map(|_| frame(source, sampler)).collect())
                    }
                };
                H2ScreenMaterial::new(stage, entry, state, textures, constant)
            });
            match built {
                Ok(material) => materials.push(Arc::new(material)),
                Err(why) => missing.push(why),
            }
        }
        Self { materials, missing }
    }

    /// Every pass's values for a `scene`-sized frame (see the module doc's
    /// sources): the fog's, the bloom's, the gamma's.
    pub fn update(&self, scene: [u32; 2], fog: &H2AtmosphericFog, bloom: H2Bloom, gamma: [f32; 2]) -> Result<(), String> {
        let primary = bloom_size(scene, 120);
        let kernels = blur_kernels(primary);
        let screen = ScreenVertex::default();
        for material in &self.materials {
            match material.role() {
                Role::FogAtmospheric => {
                    let [c0, c1, c2] = fog.constants();
                    material.set(
                        &[("fog_atmospheric_color", &c0), ("fog_atmospheric_secondary_color", &c1), ("fog_sky_color", &c2)],
                        &fog.vertex(scene),
                    )?;
                }
                Role::FogSky => {
                    let c0 = [fog.sky_color[0], fog.sky_color[1], fog.sky_color[2], fog.sky_alpha];
                    material.set(&[("fog_sky_color", &c0)], &screen)?;
                }
                Role::BloomThreshold => {
                    let (constants, offset) = bloom.threshold_constants(scene);
                    material.set(&[("constants", &constants), ("tex_size", &offset)], &bloom_vertex(Role::BloomThreshold, scene))?;
                }
                Role::BloomBlur4 => {
                    let pass = material.blur_pass().unwrap_or(0);
                    let kernel = kernels[pass].as_flattened().to_vec();
                    material.set(&[("filter_kernel", &kernel)], &screen)?;
                }
                Role::BloomComposite => {
                    let (brightness, flag) = bloom.composite_constants();
                    material.set(&[("brightness", &brightness), ("bloom_alpha_flag", &[flag])], &bloom_vertex(Role::BloomComposite, scene))?;
                }
                Role::ScreenGamma => material.set(&[("gamma_bright", &gamma)], &screen)?,
                _ => material.set(&[], &screen)?,
            }
        }
        Ok(())
    }
}

impl H2ScreenMaterial {
    /// Which blur pass this material is, by its entry.
    fn blur_pass(&self) -> Option<usize> {
        use crate::render_methods::render_method_submit::MaterialPasses;
        use crate::render_methods::render_method_submit::VertexKind;
        entries::BLOOM_BLUR.iter().position(|entry| self.pass(*entry, VertexKind::World).is_some())
    }
}


/// The transparent stage's entry (the object frame's `transparent` layer),
/// which the level's particles answer (H2-FX-AUDIT).
pub fn transparent_entry() -> EntryName {
    crate::render::views::object_view_halo2::layer_entry(layer_named("transparent"), None).expect("an object frame layer")
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::camera::flying_camera::FlyingCamera;

    fn frame(options: H2LevelOptions) -> FrameDesc {
        let view = FlyingCamera::default().view([1280, 720]);
        h2_level_frame(&view, 7, [0.1, 0.2, 0.3], options, z_target_stage(0.01, 1024.0, 0.01))
    }

    /// `render_scene`'s order: texaccum before the lightmap, decal layer 0
    /// before self-illumination, the sky after the overlay, the depth digits
    /// before the fog that reads them, transparents after water, then the
    /// bloom and gamma last; every screen pass draws only the quad.
    #[test]
    fn the_stages_follow_render_scene() {
        let desc = frame(H2LevelOptions { atmospheric_fog: true, sky_fog: true, ..H2LevelOptions::default() });
        let at = |name: &str| desc.stages.iter().position(|stage| stage.name == name).unwrap_or_else(|| panic!("no stage {name}"));
        assert!(at("h2 texaccum") < at("h2 lightmap") && at("h2 lightmap") < at("h2 object lightmap"));
        assert!(at("h2 decals 0") < at("h2 self-illumination") && at("h2 self-illumination") < at("h2 decals 1"));
        assert!(at("h2 overlay") < at("h2 sky") && at("h2 sky") < at("z as target"));
        assert!(at("z as target") < at("h2 atmospheric fog") && at("h2 atmospheric fog") < at("h2 sky fog"));
        assert!(at("h2 water") < at("h2 transparent") && at("h2 transparent") < at("h2 bloom threshold"));
        assert_eq!(desc.stages.last().unwrap().name, "h2 gamma");
        for stage in desc.stages.iter().filter(|stage| stage.select.tags == H2_SCREEN) {
            let visible = stage.view.as_ref().and_then(|own| own.visible.as_ref()).expect("a screen pass names its quad");
            assert_eq!(visible.instances, [(7, 1.0)]);
        }
        let z = &desc.stages[at("z as target")];
        assert_eq!((z.targets.color.as_slice(), z.targets.inputs.as_slice()), (&[Z_TARGET][..], &[TargetRef::Depth][..]));
        assert_eq!(desc.shaders.len(), 1);
        // The blur ping-pongs and ends in the primary target, which the
        // composite reads.
        let blur: Vec<TargetRef> = entries::BLOOM_BLUR.iter().map(|entry| desc.stages[at(entry.0)].targets.color[0]).collect();
        assert_eq!(blur, [BLOOM_SECONDARY, BLOOM_PRIMARY, BLOOM_SECONDARY, BLOOM_PRIMARY]);
    }

    /// The picture is cleared once, by the first stage, to `render_fog`'s
    /// colour in truncated bytes with alpha 0 (`sub_910670` at `0x9107E0`);
    /// no later stage clears its colour. The colour is the frame's input
    /// (another input clears to another colour), and truncation is the
    /// game's: 0.1, 0.2, 0.3 clear to 25, 51, 76 where rounding gives 26, 51,
    /// 77, and 0.999 to 254 where rounding gives 255.
    #[test]
    fn the_picture_clears_once_to_the_fog_colour_in_bytes_with_alpha_0() {
        let desc = frame(H2LevelOptions { atmospheric_fog: true, sky_fog: true, sky_instance: Some(3), ..H2LevelOptions::default() });
        let clears: Vec<(usize, ClearValues)> = desc
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| stage.targets.color.contains(&TargetRef::Ldr))
            .filter_map(|(at, stage)| stage.clear.filter(|clear| clear.color.is_some()).map(|clear| (at, clear)))
            .collect();
        assert_eq!(clears.len(), 1, "{clears:?}");
        let (at, clear) = clears[0];
        assert!(at == 0 && matches!(desc.stages[at].kind, StageKind::Clear), "{at}");
        assert_eq!(clear, ClearValues { color: Some([25.0 / 255.0, 51.0 / 255.0, 76.0 / 255.0, 0.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) });
        let view = FlyingCamera::default().view([1280, 720]);
        let other = h2_level_frame(&view, 7, [0.6, 0.0, 1.0], H2LevelOptions::default(), z_target_stage(0.01, 1024.0, 0.01));
        assert_eq!(other.stages[0].clear.and_then(|clear| clear.color), Some([153.0 / 255.0, 0.0, 1.0, 0.0]));
        assert_eq!(h2_clear_color([0.999; 3]), [254.0 / 255.0, 254.0 / 255.0, 254.0 / 255.0, 0.0]);
    }

    /// With the sky's instance named, the sky stage draws it alone from the
    /// frame's view; without, it draws the frame's culled set (the control).
    /// H2-FX-AUDIT: effect scenery's particles draw in the one transparent
    /// stage, sorted with the level's transparents, reading a copy of the
    /// frame made just before it; no stage of their own. The control: off by
    /// default, the stage selects no particles and there is no copy.
    #[test]
    fn the_particles_sort_with_the_transparents() {
        let desc = frame(H2LevelOptions { particles: true, ..H2LevelOptions::default() });
        let at = |name: &str| desc.stages.iter().position(|stage| stage.name == name);
        let transparent = at("h2 transparent").expect("transparent stage");
        assert_eq!(at("fx frame copy"), Some(transparent - 1));
        assert!(at("particles").is_none(), "no stage of their own");
        assert!(desc.stages[transparent].select.tags.intersects(DrawableTags::PARTICLES));
        let plain = frame(H2LevelOptions::default());
        assert!(!plain.stages.iter().any(|stage| stage.name == "particles" || stage.name == "fx frame copy"));
        let plain_transparent = plain.stages.iter().find(|stage| stage.name == "h2 transparent").expect("transparent stage");
        assert!(!plain_transparent.select.tags.intersects(DrawableTags::PARTICLES), "control: no particles selected");
    }

    /// H2-HOLO: a hologram group copies the frame, then draws its layers in
    /// `render_hologram_group`'s order (texaccum into its target, the
    /// hologram layer last), all before the transparents; the control: with
    /// no hologram object, no group stage and no extra copy.
    #[test]
    fn hologram_groups_copy_the_frame_then_draw_their_layers() {
        let desc = frame(H2LevelOptions { holograms: true, ..H2LevelOptions::default() });
        let at = |name: &str| desc.stages.iter().position(|stage| stage.name == name);
        let copy = at("hologram frame copy").expect("the group's frame copy");
        let order: Vec<usize> = entries::HOLOGRAM_GROUP.iter().map(|(_, entry)| at(entry.0).unwrap_or_else(|| panic!("no stage {}", entry.0))).collect();
        assert_eq!(order, (copy + 1..copy + 1 + entries::HOLOGRAM_GROUP.len()).collect::<Vec<_>>(), "in the group's order, right after its copy");
        assert!(at("h2 water").unwrap() < copy && *order.last().unwrap() < at("h2 transparent").unwrap());
        let texaccum = &desc.stages[order[0]];
        assert_eq!(texaccum.targets.color, vec![TEXACCUM_TARGET]);
        assert!(matches!(desc.stages[copy].kind, StageKind::Copy { to, .. } if to == FRAME_COPY_TARGET.index()));
        // Each world layer's pass draws under its twin; light albedo and
        // PRT are not group layers; layer 17 stays the world's.
        assert_eq!(entries::hologram_group_entry(EntryName("h2 object lightmap")), Some(EntryName("h2 hologram group lightmap")));
        assert_eq!(entries::hologram_group_entry(EntryName("h2 prt")), None);
        assert_eq!(entries::hologram_group_entry(EntryName("h2 light albedo")), None);
        assert_eq!(entries::hologram_group_entry(entries::SELFIBLOOMINATION), Some(entries::SELFIBLOOMINATION));
        let plain = frame(H2LevelOptions::default());
        assert!(!plain.stages.iter().any(|stage| stage.name == "hologram frame copy" || stage.name.starts_with("h2 hologram group")));
    }

    #[test]
    fn the_sky_stage_draws_the_chosen_sky() {
        let desc = frame(H2LevelOptions { sky_instance: Some(42), ..H2LevelOptions::default() });
        let sky = desc.stages.iter().find(|stage| stage.name == "h2 sky").expect("a sky stage");
        let own = sky.view.as_ref().and_then(|own| own.visible.as_ref()).expect("the sky's own set");
        assert_eq!(own.instances, [(42, 1.0)]);
        let plain = frame(H2LevelOptions::default());
        assert!(plain.stages.iter().find(|stage| stage.name == "h2 sky").is_some_and(|stage| stage.view.is_none()));
    }

    /// Outside every cluster the world stages go (the control: inside, or
    /// with the toggle, they draw); the clear, sky and post passes stay.
    #[test]
    fn outside_every_cluster_the_world_draws_nothing() {
        assert!(!h2_world_visible(None, false));
        assert!(h2_world_visible(Some(3), false) && h2_world_visible(None, true));
        let outside = frame(H2LevelOptions { world: h2_world_visible(None, false), ..H2LevelOptions::default() });
        assert!(outside.stages.iter().all(|stage| stage.select.tags != WORLD), "no world stage outside");
        assert!(outside.stages.iter().any(|stage| stage.name == "h2 sky"));
        let inside = frame(H2LevelOptions::default());
        assert!(inside.stages.iter().any(|stage| stage.select.tags == WORLD));
    }

    /// The bloom targets keep the back buffer's aspect at 480, 240 and 120
    /// lines; the threshold's tap offset is a quarter of the downsample in
    /// scene texels; the blur's taps widen by 1.25 a pass.
    #[test]
    fn bloom_constants_follow_rasterizer_bloom_postprocess() {
        assert_eq!(bloom_size([1280, 720], 480), [853, 480]);
        assert_eq!(bloom_size([1280, 720], 120), [213, 120]);
        let bloom = H2Bloom::default();
        let (constants, offset) = bloom.threshold_constants([1280, 720]);
        assert_eq!(constants, [0.0, 0.0, 0.125, 0.9]);
        assert_eq!(offset, [6.0 * 0.25 / 1280.0, 6.0 * 0.25 / 720.0], "⌊1280/213⌋ = 6, ⌊720/120⌋ = 6");
        let kernels = blur_kernels([213, 120]);
        assert_eq!(kernels[0][3], [0.5 / 213.0, 0.5 / 120.0, 0.25, 0.7]);
        assert!((kernels[1][3][0] / kernels[0][3][0] - 1.25).abs() < 1e-6);
        assert_eq!(bloom.composite_constants(), ([0.375, 0.375, 0.375, 1.0], 0.0));
        let lit = H2Bloom { selfibloomination: true, ..bloom };
        assert_eq!(lit.composite_constants().1, 1.0);
        // An override halfway between.
        let half = H2Bloom::overridden(0.5, 0.3, 0.2);
        assert!((half.threshold - 0.6).abs() < 1e-6 && (half.brightness - 0.2875).abs() < 1e-6);
        assert_eq!(H2Bloom::overridden(0.0, 0.3, 0.2), H2Bloom::default(), "no amount, no override");
    }

    /// S4-H2: the threshold and the composite read the scene's half-texel
    /// UV (half a scene pixel right and toward the picture's bottom, which
    /// is −v in these rows), even into the 480-line target; the copies and
    /// the blurs read the corner. The control: a blur's coordinate is the
    /// screen UV.
    #[test]
    fn bloom_passes_take_the_games_texture_coordinates() {
        let scene = [1000, 760];
        for role in [Role::BloomThreshold, Role::BloomComposite] {
            let at = bloom_vertex(role, scene).coords[0].at([0.0, 0.0]);
            assert!((at[0] - 0.5 / 1000.0).abs() < 1e-9 && (at[1] + 0.5 / 760.0).abs() < 1e-9, "{role:?}: {at:?}");
        }
        for role in [Role::ScreenCopy, Role::BloomBlur4] {
            assert_eq!(bloom_vertex(role, scene).coords[0], ScreenCoord::screen(), "{role:?}");
        }
    }

    /// Gamma at the preview's settings is the identity exponent; a gamma
    /// under 0.1 reads 1.
    #[test]
    fn gamma_constants_follow_the_brightness_pass() {
        assert_eq!(gamma_constants(1.0, 1.0, 0.0), [1.0, 0.0]);
        assert_eq!(gamma_constants(0.05, 0.833, 0.1), [0.833, 0.1]);
        assert_eq!(gamma_constants(1.5, 1.0, 0.0), [1.5, 0.0]);
    }

    /// The atmospheric pass's constants clamp the premultiplied colours, and
    /// its depth coordinate maps the layer's bounds to 0..1 of `z_far`.
    #[test]
    fn atmospheric_fog_reads_render_fog() {
        let fog = H2AtmosphericFog {
            color: [0.5, 2.0, 1.0],
            density: 0.8,
            distance: [10.0, 110.0],
            secondary_distance: [5.0, 5.0],
            sky_color: [0.2, 0.3, 1.5],
            sky_alpha: 0.4,
            z_far: 1000.0,
            ..H2AtmosphericFog::default()
        };
        let [c0, _, c2] = fog.constants();
        assert_eq!(c0, [0.4, 1.0, 0.8, 0.8]);
        assert_eq!(c2, [0.2, 0.3, 1.0, 0.4]);
        let vertex = fog.vertex([1280, 720]);
        let depth = vertex.coords[1].at([0.3, 0.7]);
        assert_eq!(depth, [10.0, 0.0, -0.1]);
        // At 60 units (d·z_far = 60) the factor is halfway.
        assert!(((60.0 / 1000.0) * depth[0] + depth[2] - 0.5).abs() < 1e-6);
        assert_eq!(vertex.coords[2].k[0], 1000.0 / 1e-4, "an empty range floors at 1e-4");
    }

    /// The depth digits decode back to the depth, and nothing drawn is
    /// white.
    #[test]
    fn the_depth_digits_decode() {
        let digits = |d: f64| {
            let r = (d * 256.0).floor() / 256.0;
            let g = ((d * 65536.0).floor() / 256.0).fract();
            let b = ((d * 16_777_216.0).floor() / 256.0).fract();
            r + g / 256.0 + b / 65536.0
        };
        for d in [0.0123, 0.5, 0.987_654] {
            assert!((digits(d) - d).abs() < 1.0 / 16_777_216.0, "{d}");
        }
        let StageSource::Wgsl(text) = z_target_stage(0.01, 1024.0, 0.01).source else { panic!("WGSL") };
        assert!(text.contains("return vec4<f32>(1.0);") && text.contains("16777216.0"));
        let module = naga::front::wgsl::parse_str(&text).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}

/// The far distance the depth digits and the fog's depth coordinates are
/// scaled by. `render_fog.view_max_distance` pulls the game's far clip in
/// under opaque fog; that is not applied, and the default far clip was not
/// read `[inferred]`. Both sides use this one value, so the fog's distances
/// stay in world units.
pub const H2_Z_FAR: f32 = 1024.0;

/// The composed layers' names, as [`InstanceOrigin::Layer`] numbers them.
pub const LAYERS: [&str; 12] = [
    "halo2 structure",
    "halo2 skies",
    "halo2 screen",
    "halo2 objects",
    "halo2 decals",
    "halo2 decorators",
    "halo2 water",
    "halo2 effect scenery",
    "halo2 weather",
    "halo2 lens flares",
    "halo2 dynamic lights",
    "halo2 lightmap shadows",
];
pub const STRUCTURE_LAYER: u16 = 0;
pub const SKY_LAYER: u16 = 1;
pub const SCREEN_LAYER: u16 = 2;
pub const OBJECT_LAYER: u16 = 3;
pub const DECAL_LAYER: u16 = 4;
pub const DECORATOR_LAYER: u16 = 5;
pub const WATER_LAYER: u16 = 6;
pub const EFFECT_LAYER: u16 = 7;
pub const WEATHER_LAYER: u16 = 8;
pub const LENS_FLARE_LAYER: u16 = 9;
/// [`Halo2Part::lens_flares`]' sky for a scenario light's flare: it rides
/// no sky, and draws whichever the view's fog draws (G-FL).
pub const LIGHT_FLARE: u16 = u16::MAX;
pub const LIGHT_LAYER: u16 = 10;
pub const SHADOW_LAYER: u16 = 11;

/// The planar fog layer's two entries: implementation 0 (atmospheric and
/// planar) is the level frame's `h2 fog layer` stage; implementation 1
/// (atmospheric only) a copy of it (`Halo2Part::frame`).
pub const FOG_LAYER_PLANAR: EntryName = entries::FOG_LAYER;
pub const FOG_LAYER_ATMOSPHERIC_ONLY: EntryName = EntryName("h2 fog layer 1");
pub const FOG_LAYER_PLANAR_ONLY: EntryName = EntryName("h2 fog layer 2");
/// Implementation `i`'s entry.
pub const FOG_LAYER_ENTRIES: [EntryName; 3] = [FOG_LAYER_PLANAR, FOG_LAYER_ATMOSPHERIC_ONLY, FOG_LAYER_PLANAR_ONLY];
/// The fog layer stages' names, by implementation.
pub const FOG_LAYER_NAMES: [&str; 3] = ["h2 fog layer", "h2 fog layer 1", "h2 fog layer 2"];
/// `globals.rasterizer data.gradients`: the fog's ramps.
pub const GRADIENTS: &str = "rasterizer\\gradients";

/// `shadow_apply_combined`'s `near_fade_mask` default bitmap (G-H2b).
pub const NEAR_FADE_MASK: &str = "rasterizer\\linear_corner_fade";

/// What one view draws from: its camera, the cluster it is in, and the
/// all-clusters toggle.
#[derive(Debug, Clone, Copy)]
pub struct H2FrameInputs {
    pub view: View,
    pub camera: Option<ClusterReference>,
    pub all_clusters: bool,
}

/// Which optional layers a frame draws (all by default): a gate's
/// controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2FrameToggles {
    /// The atmospheric, sky and patchy fog passes.
    pub fog: bool,
    pub water: bool,
    pub decorators: bool,
    pub patchy: bool,
    pub bloom: bool,
    /// The weather particles (W9b).
    pub weather: bool,
    /// The weather's background plates (G-H2).
    pub weather_plates: bool,
    /// The sky's lens flares (W9c).
    pub lens_flares: bool,
    /// The dynamic lights' diffuse layer (W9d).
    pub lights: bool,
    /// The objects' lightmap shadows (G-H2b).
    pub shadows: bool,
    /// The bloom's values in place of the view's.
    pub bloom_override: Option<H2Bloom>,
    /// The patchy fog's density bounds in place of the view's.
    pub patchy_density: Option<(f32, f32)>,
}

impl Default for H2FrameToggles {
    fn default() -> Self {
        Self {
            fog: true,
            water: true,
            decorators: true,
            patchy: true,
            bloom: true,
            weather: true,
            weather_plates: true,
            lens_flares: true,
            lights: true,
            shadows: true,
            bloom_override: None,
            patchy_density: None,
        }
    }
}

/// One view's frame values, from its fog (see [`h2_view_settings`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2ViewSettings {
    pub fog: H2AtmosphericFog,
    pub options: H2LevelOptions,
    pub bloom: H2Bloom,
    pub gamma: [f32; 2],
    /// `render_fog`'s clear colour, as `render_player_window` (M `0x69EAD0`)
    /// hands it to the window begin's one clear of the picture;
    /// `h2_level_frame` packs it to bytes with alpha 0 (`h2_clear_color`).
    pub clear: [f32; 3],
}

/// The frame's values for a view whose fog is `fog` (`render_fog`, H2-E):
/// the atmospheric pass for fog mode atmospheric (planar fog's own passes
/// are not composed), the sky fog pass when the sky fog draws, each layer's
/// colour, density and distances, the clear colour, the bloom and gamma
/// override (`rasterizer_postprocess_scene` M `0x90CCA0`,
/// `rasterizer_gamma_brightness_pass` M `0x944AC0`; a preview's display
/// gamma 1 and brightness 0).
pub fn h2_view_settings(fog: &Halo2RenderFog, world: bool, sky_instance: Option<u32>) -> H2ViewSettings {
    let atmospheric = H2AtmosphericFog {
        color: fog.atmospheric.color,
        density: fog.atmospheric.max_density,
        distance: [fog.atmospheric.start, fog.atmospheric.opaque],
        secondary_color: fog.secondary.color,
        secondary_density: fog.secondary.max_density,
        secondary_distance: [fog.secondary.start, fog.secondary.opaque],
        sky_color: fog.sky_fog_color,
        sky_alpha: fog.sky_fog_alpha,
        z_near: FLYING_CAMERA_NEAR,
        z_far: H2_Z_FAR,
    };
    let options = H2LevelOptions {
        world,
        sky: sky_instance.is_some(),
        atmospheric_fog: world && fog.mode == FogMode::Atmospheric,
        sky_fog: fog.draw_sky_fog && fog.sky_fog_alpha > 0.0,
        bloom: true,
        sky_instance,
        particles: false,
        holograms: false,
    };
    let bloom = H2Bloom::overridden(fog.bloom.amount, fog.bloom.threshold, fog.bloom.brightness);
    H2ViewSettings { fog: atmospheric, options, bloom, gamma: gamma_constants(fog_gamma(&fog.bloom), 1.0, 0.0), clear: fog.clear_color }
}

/// What the composed scene counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo2Counts {
    pub structure_instances: usize,
    pub structure_meshes: usize,
    /// Structure parts drawn per lightmap mode (0, 1, 2, 3), one per pass.
    pub parts_by_mode: [usize; 4],
    /// Structure parts whose pass binds the `LIGHTMAP` extern.
    pub lightmap_parts: usize,
    pub materials: usize,
    pub skies: usize,
    pub sky_parts: usize,
    pub screen_passes: usize,
    pub objects: usize,
    /// Distinct object models (definition, variant) that built.
    pub object_models: usize,
    pub object_parts: usize,
    pub decals: usize,
    /// Decals the started effects' `decal` parts made and drawn (H2-FX-AUDIT).
    pub effect_decals: usize,
    /// Decorator placements read, drawn, their instances and materials.
    pub decorator_placements: usize,
    pub decorators_drawn: usize,
    pub decorator_instances: usize,
    pub decorator_materials: usize,
    /// Water grids composed (0 or 1).
    pub water: usize,
    /// Structure parts given the planar fog pass (both implementations).
    pub fog_parts: usize,
    /// Object model parts given the planar fog pass (each implementation
    /// counted).
    pub object_fog_parts: usize,
    /// Patchy fog passes built from the kit (of 4) and patchy fog tags read.
    pub patchy_passes: usize,
    pub patchy_definitions: usize,
    /// Parts drawing render layer 17 (template layer `bloom`).
    pub bloom_parts: usize,
    /// Objects whose definition has change colours, and objects with
    /// functions (W9b).
    pub object_change_colors: usize,
    pub object_functions: usize,
    /// Parts drawn in a hologram group (H2-HOLO): an object whose model's
    /// `hologram control function` is up, its own passes and its hologram
    /// shader's.
    pub hologram_parts: usize,
    /// Weather palette entries the clusters name, their particle systems
    /// built (one material and instance each) and the systems left out.
    pub weather_entries: usize,
    pub weather_systems: usize,
    /// Background plate elements built (one screen material and instance
    /// each, G-H2).
    pub weather_plates: usize,
    /// Sky lights with a lens flare (every sky) plus scenario lights with
    /// one, and the reflections built (one material and instance each, W9c).
    pub lens_flare_lights: usize,
    pub lens_flare_reflections: usize,
    /// Of those, the scenario lights (`light volumes`) with a flare and
    /// their reflections built (G-FL2).
    pub lens_flare_scenario_lights: usize,
    pub lens_flare_light_reflections: usize,
    /// Objects' flares submitted at rest and their reflections built (G-H2d).
    pub lens_flare_objects: usize,
    pub lens_flare_object_reflections: usize,
    /// Dynamic sphere lights placed (W9d), those reaching a receiver, and
    /// the receivers (one per light and structure copy or object); frustum
    /// lights left out, lights in no cluster, and object lights out at rest.
    pub dynamic_lights: usize,
    pub lights_reaching: usize,
    pub light_receivers: usize,
    pub frustum_lights: usize,
    pub lights_outside: usize,
    pub lights_out: usize,
    /// Lightmap shadow casters placed (G-H2b), and their receivers (one per
    /// caster and structure copy or other object in its box).
    pub shadow_casters: usize,
    pub shadow_receivers: usize,
    /// Objects drawn in their rest pose (G-H2c), and the distinct posed
    /// models built.
    pub objects_posed: usize,
    /// Objects whose `sh prt` passes draw, lit at their probe (F16 H2-MAT).
    pub prt_objects: usize,
    pub posed_models: usize,
}

/// What the Halo 2 frame adds to a level's scene.
pub struct Halo2Part {
    pub fog: Halo2FogLevel,
    pub screens: Option<H2LevelScreens>,
    /// The screen quad's instance.
    pub screen_instance: u32,
    /// Each drawn scenario sky's instance.
    pub skies: Vec<(u16, u32)>,
    /// The structure copies' instances.
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub structure: Range<u32>,
    /// The objects' instances.
    #[allow(dead_code)]
    pub objects: Range<u32>,
    /// The objects drawn in their rest pose (G-H2c): instance and index in
    /// the level's objects.
    #[allow(dead_code)]
    pub posed_objects: Vec<(u32, usize)>,
    /// The runtime decals' instances, and each one's index in the
    /// assembly's `decals`.
    #[allow(dead_code)]
    pub decals: Range<u32>,
    #[allow(dead_code)]
    pub decal_sources: Vec<usize>,
    /// The decorators' instances.
    #[allow(dead_code)]
    pub decorators: Range<u32>,
    /// The water grid's instance and its definition.
    pub water: Option<u32>,
    pub water_definition: Option<blam_sim::render::render_water_halo2::Halo2Water>,
    /// Whether the alpha-only clear is on the screen quad (the water's and
    /// render layer 17's).
    pub water_alpha_clear: bool,
    /// Whether render layer 6 (`water edge blend`) has parts: the game then
    /// draws them before the water instead of the alpha clear.
    pub water_edge: bool,
    /// Whether the drawn water's pass reads `GLOBAL water refraction`
    /// (extern 20): `render_water` then copies the frame before its alpha
    /// clear; otherwise the copy is the first extern-20 draw's
    /// (`rasterizer_dx11_visible_section.cpp`, halo2_mcc_tool `sub_B3A9D0`
    /// → `sub_8E2C00`), after the clear and the water ([`Self::frame_toggled`]).
    pub water_reads_frame_copy: bool,
    /// The patchy fog the passes draw this frame, and every patchy fog tag
    /// the level's fog can name, by lowercase path.
    pub patchy: Arc<H2PatchyShared>,
    pub patchy_definitions: HashMap<String, Arc<PatchyFogDefinition>>,
    /// Whether any part draws render layer 17 (the self-illumination bloom
    /// layer).
    pub selfibloomination: bool,
    /// Effect scenery's particle parts (W11) and what the layer counted
    /// (`distortions`: frame distortions, W3).
    pub effects: Range<u32>,
    pub effect_counts: crate::effects::effects::LayerCounts,
    /// Effect scenery's sets, which the live view runs on its clock
    /// (`debug_frame::advance_level`); a still holds them at `STILL_TIME`.
    pub effect_feeds: Vec<Arc<crate::effects::effects::SetFeed>>,
    /// Each effect feed's cluster (its object's), for the particle fog's
    /// per-system c15.w ([`particle_fog_in_cluster`](crate::render::render_structure_halo2::particle_fog_in_cluster)).
    pub effect_clusters: Vec<Option<(BspIndex, u16)>>,
    /// The effect instances of `expensive visibility` systems, in no cluster:
    /// every view draws them (H2-FX-AUDIT).
    pub expensive_effects: Vec<u32>,
    /// Each weather particle system's palette entry and instance, each
    /// cluster's weather palette entry (those with a weather system), the
    /// weights the systems read this view, and the portal graph the weights
    /// are measured on (W9b).
    pub weather: Vec<(usize, u32)>,
    pub cluster_weather: HashMap<(BspIndex, u16), usize>,
    pub weather_shared: Arc<crate::render::render_weather_halo2::H2WeatherShared>,
    /// Each background plate element and its screen quad's instance (G-H2).
    pub weather_plates: Vec<(crate::render::render_weather_halo2::H2WeatherPlate, u32)>,
    /// Objects' light volumes and liquids (H2-FX-AUDIT), drawn with the
    /// particles.
    pub sprites: Option<crate::effects::light_volumes_halo2::Halo2LevelSprites>,
    pub portals: Arc<blam_sim::visibility::visibility_collection::PortalGraph>,
    /// Each lens flare reflection's sky (scenario sky index) and instance
    /// (W9c); a scenario light's reflections carry [`LIGHT_FLARE`].
    pub lens_flares: Vec<(u16, u32)>,
    /// Each scenario light reflection's `light volumes` index and instance
    /// (G-FL2; also in [`Self::lens_flares`]).
    pub light_flares: Vec<(usize, u32)>,
    /// Objects' flares at rest (G-H2d) and each reflection's source (index in
    /// `object_flare_sources`) and instance (also in [`Self::lens_flares`], as [`LIGHT_FLARE`]).
    #[allow(dead_code)]
    pub object_flare_sources: Vec<H2ObjectFlare>,
    pub object_flares: Vec<(usize, u32)>,
    /// The skies' suns (H2-SUN, `games::halo2::sun_glow`): each sky light
    /// whose flare is a sun, its square and halo instances.
    pub sun_glow: crate::render::render_sun_glow_halo2::H2SunGlow,
    /// The dynamic lights placed and their receivers' instances (W9d).
    pub lights: Vec<H2DynamicLight>,
    #[allow(dead_code)]
    pub light_receivers: Range<u32>,
    /// Each receiver's light, sphere and fade: the light stage picks those
    /// a view draws ([`receivers_in_view`]).
    pub receivers: Vec<H2LightReceiver>,
    /// The lightmap shadows' casters and this view's alphas (G-H2b), and
    /// the blur passes' screen quad instance (none without the kit's blur
    /// blob: the map is then drawn unblurred).
    pub shadows: Arc<H2ShadowShared>,
    pub shadow_blur: Option<u32>,
    /// The decorators' octree, and each leaf's instances (the gather).
    pub decorator_octree: Option<blam_sim::decorators::decorators_halo2::Halo2Decorators>,
    pub decorator_cells: HashMap<u16, Vec<u32>>,
    /// Each structure copy in a cluster: instance, BSP, cluster (the planar
    /// fog layer's per-view split).
    pub structure_clusters: Vec<(u32, BspIndex, u16)>,
    /// Each object instance and every cluster its sphere reaches (the
    /// object partition): the planar fog layer takes it as inside the fog
    /// when any of them is (see [`Self::planar_split`]).
    pub object_clusters: Vec<(u32, Vec<(BspIndex, u16)>)>,
    /// The view's fog as the planar fog materials read it.
    pub fog_view: H2FogShared,
    /// The planar fog pass's materials (implementations 0, 1 and 2), which
    /// an object built later (`H2ObjectBuilder::for_patch`) gives its list-0
    /// parts as the level build did.
    pub fog_materials: [Option<MaterialId>; 3],
    pub instances: H2Instances,
    pub z_target: ShaderStage,
    /// The view the next frame draws (set by the level view each frame).
    pub inputs: Mutex<Option<H2FrameInputs>>,
    /// Before any view: the starting camera, every cluster.
    pub default_inputs: H2FrameInputs,
    /// The last frame's settings and any screen pass that would not take
    /// its values.
    pub last: Mutex<Option<(H2ViewSettings, Option<String>)>>,
    pub counts: Halo2Counts,
    #[allow(dead_code)]
    pub notes: Vec<String>,
    #[allow(dead_code)]
    pub layers: Vec<&'static str>,
    pub timings: Vec<(&'static str, Duration)>,
}

impl Halo2Part {
    /// The level view's camera this frame (`debug_frame::visible_level`).
    pub fn set_frame_view(&self, view: View, camera: Option<ClusterReference>, all_clusters: bool) {
        if let Ok(mut inputs) = self.inputs.lock() {
            *inputs = Some(H2FrameInputs { view, camera, all_clusters });
        }
    }

    pub fn frame_inputs(&self) -> H2FrameInputs {
        self.inputs.lock().ok().and_then(|inputs| *inputs).unwrap_or(self.default_inputs)
    }

    /// This view's settings (module doc).
    #[cfg(any(test, feature = "test-support"))]
    pub fn settings(&self, inputs: &H2FrameInputs) -> H2ViewSettings {
        self.settings_for(inputs, &self.view_fog(inputs))
    }

    /// `render_fog` for this view's camera cluster (none outside every
    /// cluster).
    pub fn view_fog(&self, inputs: &H2FrameInputs) -> Halo2RenderFog {
        let view = &inputs.view;
        match inputs.camera {
            Some(c) => self.fog.render_fog(c.bsp, Some(c.cluster), point3d(view.position), view.forward),
            None => Halo2RenderFog::default(),
        }
    }

    fn settings_for(&self, inputs: &H2FrameInputs, fog: &Halo2RenderFog) -> H2ViewSettings {
        let sky = fog.sky.filter(|_| fog.draw_sky).and_then(|sky| self.skies.iter().find(|(index, _)| *index == sky).map(|&(_, instance)| instance));
        let mut settings = h2_view_settings(fog, h2_world_visible(inputs.camera.map(|c| c.cluster), inputs.all_clusters), sky);
        settings.options.particles = self.particles_drawn();
        settings.options.holograms = self.counts.hologram_parts > 0;
        settings
    }

    /// Whether effect scenery's particles have anything to draw (W11): the
    /// level frame's `options.particles`.
    pub fn particles_drawn(&self) -> bool {
        (!self.effects.is_empty() && self.effect_counts.drawn > 0) || self.sprites.is_some()
    }

    /// The Halo 2 frame for the last view set (module doc).
    pub fn frame(&self) -> FrameDesc {
        self.frame_with(true)
    }

    /// [`Self::frame`], with the atmospheric and sky fog passes left out
    /// when `fog` is false (a gate's look at the structure itself: High
    /// Charity's indoor sky fogs 80% past 24 wu).
    pub fn frame_with(&self, fog: bool) -> FrameDesc {
        self.frame_options(fog, true, true)
    }

    /// [`Self::frame_with`], the water drawn only when `water` and the
    /// decorators only when `decorators` (a gate's controls). The `h2 water`
    /// stage draws the grid alone: it follows the camera and no cluster
    /// holds it.
    pub fn frame_options(&self, fog: bool, water: bool, decorators: bool) -> FrameDesc {
        self.frame_toggled(H2FrameToggles { fog, water, decorators, ..H2FrameToggles::default() })
    }

    /// The frame with each optional layer on or off ([`H2FrameToggles`]): a
    /// gate's controls.
    pub fn frame_toggled(&self, toggles: H2FrameToggles) -> FrameDesc {
        let H2FrameToggles { fog, water, decorators, .. } = toggles;
        let inputs = self.frame_inputs();
        let view_fog = self.view_fog(&inputs);
        let mut settings = self.settings_for(&inputs, &view_fog);
        if !fog {
            settings.options.atmospheric_fog = false;
            settings.options.sky_fog = false;
        }
        if !toggles.bloom {
            settings.options.bloom = false;
        }
        // `F`: render layer 17 began (`render_layer_begin` M `0x6C5790` case
        // 17: the layer has primitives and the quality's toggle is on). The
        // layer's stage clears the alpha first, so an `F` with nothing of the
        // layer in view blooms nothing, as the game's `F` = 0 would.
        match toggles.bloom_override {
            Some(bloom) => settings.bloom = bloom,
            None => settings.bloom.selfibloomination = self.selfibloomination && settings.options.bloom && settings.options.world,
        }
        let failed = self.screens.as_ref().and_then(|screens| screens.update(inputs.view.size, &settings.fog, settings.bloom, settings.gamma).err());
        if let Ok(mut last) = self.last.lock() {
            *last = Some((settings, failed));
        }
        let mut frame = h2_level_frame(&inputs.view, self.screen_instance, settings.clear, settings.options, self.z_target.clone());
        // Render layer 16 (planar fog mode only): the planar fog pass over
        // each section, implementation 1 where the section is flagged
        // `0x100`, else 0.
        let planar = (fog && settings.options.world && view_fog.mode == FogMode::Planar).then(|| self.planar_split(&view_fog));
        // The particles' fog (`particle.vertex_shader`'s c12..c15, set once
        // per window by `rasterizer_fog_set_vertex_constants` M `0x934BA0`):
        // every effect's alpha takes what the view's fogs let through.
        let particle_fog = (fog && settings.options.world)
            .then(|| crate::render::render_structure_halo2::particle_fog(&view_fog, inputs.view.position, inputs.view.forward));
        let planar_tag = view_fog.planar.tag.as_ref().map(|tag| tag.path.clone());
        for (at, feed) in self.effect_feeds.iter().enumerate() {
            let in_fog = self.effect_clusters.get(at).copied().flatten().zip(planar_tag.as_deref()).is_some_and(|((bsp, cluster), tag)| cluster_in_planar_fog(&self.fog, bsp, cluster, tag));
            feed.set_h2_fog(particle_fog.map(|fog| crate::render::render_structure_halo2::particle_fog_in_cluster(fog, in_fog)));
        }
        // The same constants for every pass's vertex fog (the
        // `transparent_generic*` stages' `oD1`); with the fog off, none
        // (c15 zero lets everything through).
        if let Ok(mut shared) = self.fog_view.lock() {
            *shared = H2FogView {
                rows: fog_rows(&view_fog, inputs.view.position, inputs.view.forward),
                vertex: particle_fog.map_or([[0.0; 4]; 4], |fog| fog.rows),
                fog: view_fog.clone(),
            };
        }
        if let Some(at) = frame.stages.iter().position(|stage| stage.entry == FOG_LAYER_PLANAR) {
            let stage = frame.stages.remove(at);
            if let Some(split) = planar {
                for (implementation, instances) in split.into_iter().enumerate().rev() {
                    let view = Some(Arc::new(StageView {
                        view: inputs.view,
                        visible: Some(VisibleSet { instances: instances.into_iter().map(|i| (i, 1.0)).collect(), objects: Vec::new() }),
                        viewport: None,
                    }));
                    let entry = FOG_LAYER_ENTRIES[implementation];
                    frame.stages.insert(at, StageDesc { name: FOG_LAYER_NAMES[implementation], entry, view, ..stage.clone() });
                }
            }
        }
        // Decorators: the game's gather, not the portal walk
        // (`decorator_visibility_gather`): each world layer stage leaves them
        // out and a copy right after it draws the gathered leaves' alone.
        if let Some(octree) = &self.decorator_octree {
            let gathered: Vec<(u32, f32)> =
                gather_decorators(octree, &self.decorator_cells, &inputs.view).into_iter().filter(|_| decorators).map(|i| (i, 1.0)).collect();
            let own = Arc::new(StageView { view: inputs.view, visible: Some(VisibleSet { instances: gathered, objects: Vec::new() }), viewport: None });
            let mut at = 0;
            while at < frame.stages.len() {
                let stage = &mut frame.stages[at];
                if matches!(stage.kind, StageKind::Draw) && stage.view.is_none() && stage.select.tags.intersects(DrawableTags::DECORATOR) {
                    stage.select.tags = DrawableTags(stage.select.tags.0 & !DrawableTags::DECORATOR.0);
                    let mut select = stage.select;
                    select.tags = DrawableTags::DECORATOR;
                    let copy = StageDesc { name: "h2 decorators", select, view: Some(own.clone()), clear: None, ..stage.clone() };
                    frame.stages.insert(at + 1, copy);
                    at += 2;
                } else {
                    at += 1;
                }
            }
        }
        // The water's reflection (`render_water`): target 21 cleared to the
        // horizon colour, then the view's sky from the mirrored camera.
        if let (true, Some(definition), Some(at)) = (water && self.water.is_some(), &self.water_definition, frame.stages.iter().position(|stage| stage.entry == entries::WATER)) {
            use crate::render::render_water_halo2::WATER_REFLECTION_INDEX;
            use crate::render::render_water_halo2::WATER_REFLECTION_TARGET;
            use crate::render::render_water_halo2::mirrored_view;
            if frame.targets.len() == WATER_REFLECTION_INDEX {
                frame.targets.push(crate::render::render_water_halo2::reflection_target());
                let targets = TargetSet { color: vec![WATER_REFLECTION_TARGET], depth: None, inputs: Vec::new() };
                let [r, g, b] = definition.horizon_color.map(f64::from);
                let mut stages = vec![StageDesc {
                    name: "water reflection clear",
                    kind: StageKind::Clear,
                    targets: targets.clone(),
                    clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: None, stencil: None }),
                    ..StageDesc::default()
                }];
                if let Some(sky) = settings.options.sky_instance {
                    stages.push(StageDesc {
                        name: "water reflection sky",
                        kind: StageKind::Draw,
                        targets,
                        select: Select { tags: DrawableTags::SKY, pass: PassFilter::All },
                        entry: entries::SKY,
                        order: DrawOrder::StateSorted,
                        view: Some(Arc::new(StageView { view: mirrored_view(&inputs.view, definition.height), visible: Some(VisibleSet { instances: vec![(sky, 1.0)], objects: Vec::new() }), viewport: None })),
                        ..StageDesc::default()
                    });
                }
                for (k, stage) in stages.into_iter().enumerate() {
                    frame.stages.insert(at + k, stage);
                }
            }
        }
        // `render_water`'s alpha clear, right before the draw (render layer 6
        // is never filled here: `water::H2WaterAlphaClear`).
        if let (true, Some(at)) = (water && self.water.is_some() && self.water_alpha_clear && !self.water_edge, frame.stages.iter().position(|stage| stage.entry == entries::WATER)) {
            use crate::render::screen_postprocess_halo2::H2_SCREEN;
            use crate::render::render_water_halo2::ALPHA_CLEAR;
            frame.stages.insert(at, StageDesc {
                name: "h2 water alpha clear",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![crate::render::render_stages::TargetRef::Ldr], depth: None, inputs: Vec::new() },
                select: Select { tags: H2_SCREEN, pass: PassFilter::All },
                entry: ALPHA_CLEAR,
                order: DrawOrder::StateSorted,
                view: Some(Arc::new(StageView { view: inputs.view, visible: Some(VisibleSet { instances: vec![(self.screen_instance, 1.0)], objects: Vec::new() }), viewport: None })),
                ..StageDesc::default()
            });
        }
        // Render layer 6 before everything `render_water` does.
        if let (true, Some(at)) = (water && self.water.is_some() && self.water_edge, frame.stages.iter().position(|stage| stage.name == "water reflection clear" || stage.entry == entries::WATER)) {
            use crate::render::render_water_halo2::WATER_EDGE_BLEND;
            frame.stages.insert(at, StageDesc {
                name: "h2 water edge blend",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![crate::render::render_stages::TargetRef::Ldr], depth: Some(crate::render::render_stages::TargetRef::Depth), inputs: Vec::new() },
                select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::All },
                entry: WATER_EDGE_BLEND,
                order: DrawOrder::BackToFront,
                ..StageDesc::default()
            });
        }
        // H2-TUNNEL: the refraction copy (`GLOBAL water refraction`, target
        // 22) when the water's own pass does not read it: MCC copies the
        // frame lazily, at the first draw whose pass needs extern 20
        // (`sub_B3A9D0` → `sub_8E2C00`, once a frame), so after
        // `render_water`'s alpha clear and the water. The copy's alpha is
        // then the clear's 0 wherever the water did not draw, and a water
        // pool reading it (`water_pool`'s output alpha is the refraction's)
        // leaves the frame as it is there. One copy before the transparents
        // (the first extern-20 draw among them) `[deviation: the game's is at
        // that draw]`.
        if water && self.water.is_some() && !self.water_reads_frame_copy {
            move_frame_copy_after_water(&mut frame);
        }
        if let Some(stage) = frame.stages.iter_mut().find(|stage| stage.entry == entries::WATER) {
            let instances = self.water.filter(|_| water).map(|i| vec![(i, 1.0)]).unwrap_or_default();
            stage.view = Some(Arc::new(StageView { view: inputs.view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: None }));
        }
        self.add_late_layers(&mut frame, &inputs, &view_fog, &settings, toggles);
        if toggles.weather && settings.options.world {
            self.add_weather(&mut frame, &inputs, toggles.weather_plates);
        }
        if toggles.lens_flares && settings.options.world {
            self.add_lens_flares(&mut frame, &inputs, &view_fog);
        }
        // `render_lights` (step 9, W9d): the receivers' diffuse light layer
        // right after self-illumination.
        if toggles.lights && settings.options.world {
            light_stage_at(&mut frame, inputs.view, self.receivers_in_view(&inputs.view));
        }
        // `render_lightmap_shadows` (step 7, G-H2b): last, so its targets
        // follow the water's and the patchy fog's.
        if toggles.shadows && settings.options.world {
            self.add_shadows(&mut frame, &inputs.view);
        } else {
            self.shadows.set_alphas(&[]);
        }
        // `suns_draw` (H2-SUN): after the shadows, whose targets come first.
        if toggles.lens_flares && settings.options.world {
            self.add_sun_glow(&mut frame, &inputs, &view_fog, &settings);
        }
        frame
    }

    /// `suns_draw` in `rasterizer_postprocess_scene` (H2-SUN): the sun of
    /// the sky the view's fog draws (`games::halo2::sun_glow`), its share of
    /// the sky fog set, its stages before the gamma pass. False when no sun
    /// draws.
    pub fn add_sun_glow(&self, frame: &mut FrameDesc, inputs: &H2FrameInputs, view_fog: &Halo2RenderFog, settings: &H2ViewSettings) -> bool {
        use crate::render::render_sun_glow_halo2::sun_glow_stages_at;
        let sky = view_fog.sky.filter(|_| view_fog.draw_sky);
        let Some(source) = self.sun_glow.visible(&inputs.view, sky) else { return false };
        self.sun_glow.set_sky_fog_alpha(settings.fog.sky_alpha);
        sun_glow_stages_at(frame, &inputs.view, source)
    }

    /// `render_lightmap_shadows` (step 7, G-H2b): this view's casters
    /// (`H2ShadowShared::frame_alphas`), their alphas shared with the apply
    /// material, and each drawn caster's stages right before
    /// self-illumination. False when nothing casts.
    pub fn add_shadows(&self, frame: &mut FrameDesc, view: &View) -> bool {
        use crate::render::render_lightmap_shadows_halo2::shadow_stages_at;
        let casters = self.shadows.casters();
        if casters.is_empty() {
            return false;
        }
        // The view's tracker on the view's clock (`H2ShadowShared::frame_alphas`).
        let alphas = self.shadows.frame_alphas(view);
        self.shadows.set_alphas(&alphas);
        shadow_stages_at(frame, view, casters, &alphas, self.shadow_blur)
    }

    /// The receivers `view` draws (`dynamic_lights::receivers_in_view`);
    /// `None` when the level has none.
    pub fn receivers_in_view(&self, view: &View) -> Option<Vec<(u32, f32)>> {
        if self.receivers.is_empty() {
            return None;
        }
        let spheres: Vec<_> = self.lights.iter().map(H2DynamicLight::sphere).collect();
        Some(receivers_in_view(&spheres, &self.receivers, view))
    }

    /// `render_sky_submit_lens_flares` then `lens_flares_draw` (step 26,
    /// W9c): the reflections of the sky the view's fog draws, staged before
    /// the postprocess. `[inferred]` the game's sky (`Code_26`) is the view's
    /// `render_fog` sky when it draws.
    pub fn add_lens_flares(&self, frame: &mut FrameDesc, inputs: &H2FrameInputs, view_fog: &Halo2RenderFog) -> bool {
        use crate::render::render_lens_flares_halo2::lens_flare_stage_at;
        let sky = view_fog.sky.filter(|_| view_fog.draw_sky);
        let instances: Vec<u32> = self.lens_flares.iter().filter(|(s, _)| *s == LIGHT_FLARE || Some(*s) == sky).map(|&(_, i)| i).collect();
        lens_flare_stage_at(frame, inputs.view, instances)
    }

    /// `render_weather` (step 19, W9b): the palette entries the view's
    /// clusters name, weighted (`weather_cluster_weights`), their systems'
    /// instances drawn by an `h2 weather` stage before the transparents. The
    /// visible clusters are the camera cluster's stored PVS row
    /// (`[deviation]`: the game walks collection 0's clusters, the portal
    /// walk's; the level view's walk does not reach the frame). With
    /// `plates`, the drawn entries' background plates (G-H2) get this view's
    /// values and an `h2 weather plates` stage right before the particles.
    pub fn add_weather(&self, frame: &mut FrameDesc, inputs: &H2FrameInputs, plates: bool) -> bool {
        use blam_sim::render::render_weather_halo2::weather_cluster_weights;
        use crate::render::render_weather_halo2::weather_stage_at;
        use crate::render::render_weather_halo2::plates_stage_at;
        let Some(camera) = inputs.camera.filter(|_| !self.weather.is_empty() || !self.weather_plates.is_empty()) else {
            self.weather_shared.set(&[]);
            return false;
        };
        let mut visible = self.portals.pvs_row(camera).unwrap_or_default();
        if !visible.contains(&camera) {
            visible.insert(0, camera);
        }
        let weather_of = |c: ClusterReference| self.cluster_weather.get(&(c.bsp, c.cluster)).copied();
        let weights = weather_cluster_weights(&self.portals, camera, inputs.view.position, &visible, &weather_of);
        self.weather_shared.set(&weights);
        let instances: Vec<u32> = self.weather.iter().filter(|(palette, _)| weights.iter().any(|(p, _)| p == palette)).map(|&(_, i)| i).collect();
        let particles = weather_stage_at(frame, inputs.view, instances);
        if plates {
            let mut drawn = Vec::new();
            for (plate, instance) in self.weather_plates.iter().filter(|(plate, _)| weights.iter().any(|(p, _)| *p == plate.palette)) {
                match plate.update(&inputs.view, H2_Z_FAR) {
                    Ok(()) => drawn.push(*instance),
                    Err(why) => {
                        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Some((_, failed @ None)) = last.as_mut() {
                            *failed = Some(why);
                        }
                    }
                }
            }
            plates_stage_at(frame, inputs.view, drawn);
        }
        particles
    }

    /// The view's patchy fog: `render_fog`'s values with the planar fog's
    /// block folded in, and its tag's definition, when it draws.
    pub fn view_patchy(&self, view_fog: &Halo2RenderFog) -> Option<H2PatchyView> {
        let patchy = render_patchy_fog(view_fog, &self.fog);
        if !patchy_fog_draws(&patchy) {
            return None;
        }
        let definition = patchy.tag.as_ref().and_then(|tag| self.patchy_definitions.get(&tag.path.to_ascii_lowercase()))?;
        (definition.noise_images > 0).then(|| H2PatchyView { definition: Arc::clone(definition), fog: patchy, z_far: H2_Z_FAR })
    }

    /// `render_scene` steps 17, 24 and 25 around the sorted transparents:
    /// patchy fog (before them when its tag sorts behind transparents, else
    /// after) and the self-illumination bloom layer (render layer 17, when
    /// bloom is on: an alpha-only clear to 0, then the layer's passes).
    fn add_late_layers(&self, frame: &mut FrameDesc, inputs: &H2FrameInputs, view_fog: &Halo2RenderFog, settings: &H2ViewSettings, toggles: H2FrameToggles) {
        use crate::render::screen_postprocess_halo2::H2_SCREEN;
        use crate::render::render_stages::TargetRef;
        let patchy = self.view_patchy(view_fog).filter(|_| toggles.fog && toggles.patchy && settings.options.world && self.counts.patchy_passes > 0).map(|mut view| {
            if let Some(density) = toggles.patchy_density {
                view.fog.density = density;
            }
            view
        });
        self.patchy.set_view(patchy.clone());
        let Some(transparent) = frame.stages.iter().position(|stage| stage.name == "h2 transparent") else { return };
        // Effect scenery's particles follow the transparents (the level
        // frame stages a frame copy and them when `options.particles`):
        // what comes after the transparents goes after them.
        let after = frame.stages.iter().position(|stage| stage.name == "particles").map_or(transparent + 1, |at| at + 1);
        let screen = |view: View, viewport: Option<[u32; 4]>| Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances: vec![(self.screen_instance, 1.0)], objects: Vec::new() }), viewport }));
        let screen_stage = |name: &'static str, entry: EntryName, color: TargetRef, view| StageDesc {
            name,
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![color], depth: None, inputs: Vec::new() },
            select: Select { tags: H2_SCREEN, pass: PassFilter::All },
            entry,
            order: DrawOrder::StateSorted,
            view,
            ..StageDesc::default()
        };
        if settings.options.bloom && self.selfibloomination && self.water_alpha_clear {
            use crate::render::render_water_halo2::ALPHA_CLEAR;
            let layer = StageDesc {
                name: "h2 selfibloomination",
                kind: StageKind::Draw,
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                select: Select { tags: crate::render::views::render_player_view_halo2::WORLD, pass: PassFilter::All },
                entry: entries::SELFIBLOOMINATION,
                order: DrawOrder::BackToFront,
                ..StageDesc::default()
            };
            frame.stages.insert(after, layer);
            frame.stages.insert(after, screen_stage("h2 selfibloomination clear", ALPHA_CLEAR, TargetRef::Ldr, screen(inputs.view, None)));
        }
        let Some(patchy) = patchy else { return };
        while frame.targets.len() < PATCHY_LAYERS_INDEX {
            frame.targets.push(TargetDesc { name: "unused", format: crate::render_methods::render_method_submit_halo2::H2_TARGET_FORMAT, size: Some([1, 1]) });
        }
        let (size, viewport) = layers_size(inputs.view.size);
        if frame.targets.len() == PATCHY_LAYERS_INDEX {
            frame.targets.push(TargetDesc { name: "patchy fog layers", format: crate::render_methods::render_method_submit_halo2::H2_TARGET_FORMAT, size: Some(size) });
        }
        let (layers_entry, composite_entry) = patchy_entries(patchy.definition.separate_layer_depths);
        let at = if patchy.definition.sort_behind_transparents { transparent } else { after };
        let layers_view = View { size: [viewport[2], viewport[3]], ..inputs.view };
        frame.stages.insert(at, screen_stage("h2 patchy fog", composite_entry, TargetRef::Ldr, screen(inputs.view, None)));
        frame.stages.insert(at, screen_stage("h2 patchy fog layers", layers_entry, PATCHY_LAYERS_TARGET, screen(layers_view, Some(viewport))));
    }

    /// The structure copies and the objects by planar fog implementation,
    /// from `visibility_collection_get_section_flags` (M `0x57C0A0`), which
    /// gives objects their render flags too (an object is inside this fog
    /// when a cluster listing it is; `[deviation]`: the game ORs only the
    /// clusters its walk visits, here every cluster the object's sphere
    /// reaches):
    ///
    /// - planar separate mode (`scenario_fog_compute_render_fog` M `0x586F70`:
    ///   mode 3, eye density and atmospheric-planar blend both 0, the fog's
    ///   `render only submerged geometry`, and the console global
    ///   `rasterizer_fog_planar_separate_enabled` = `byte_EB9FFA`, 1 in the
    ///   image's data and written by nothing but the console table entry
    ///   at `0xE897C4`): only sections whose cluster is in this fog
    ///   (visibility bit `0x400`, `structure_cluster_in_planar_fog` M
    ///   `0x4C30C0`) get `0x80`, drawn with implementation 2;
    /// - otherwise every section gets `0x80`; `0x100` (implementation 1) when
    ///   the eye is above the plane (eye density 0), the cluster is not in
    ///   this fog and the fog lacks `extend infinitely while visible`; else
    ///   implementation 0.
    pub fn planar_split(&self, fog: &Halo2RenderFog) -> [Vec<u32>; 3] {
        let tag = fog.planar.tag.as_ref();
        let planar = tag.and_then(|tag| self.fog.planar_palette.iter().flatten().find(|p| p.tag.path.eq_ignore_ascii_case(&tag.path)));
        let flags = PlanarFlags {
            separate: RASTERIZER_FOG_PLANAR_SEPARATE_ENABLED
                && fog.planar.eye_density <= 0.0
                && fog.planar.atmospheric_planar_blend <= 0.0
                && planar.is_some_and(|p| p.render_only_submerged_geometry),
            above: fog.planar.eye_density <= 0.0,
            extends: planar.is_some_and(|p| p.extend_infinitely_while_visible),
        };
        planar_split_instances(&self.fog, tag.map(|tag| tag.path.as_str()), flags, &self.structure_clusters, &self.object_clusters)
    }
}

/// [`Halo2Part::planar_split`] over `structure` (copy, BSP, cluster) and
/// The level frame's `frame copy` moved from before the water to right
/// after the `h2 water` stage (`H2Frame::frame_toggled`, H2-TUNNEL). No
/// change when either is missing or the copy already follows the water.
pub fn move_frame_copy_after_water(frame: &mut FrameDesc) {
    let Some(copy) = frame.stages.iter().position(|stage| stage.name == "frame copy") else { return };
    let Some(water) = frame.stages.iter().position(|stage| stage.entry == entries::WATER) else { return };
    if copy > water {
        return;
    }
    let stage = frame.stages.remove(copy);
    frame.stages.insert(water, stage);
}

/// Each object instance in `objects` and the clusters listing it: the
/// object partition (`cluster_partition_reconnect` →
/// `structure_clusters_in_sphere`, H2 MCC `0x529710`), every cluster the
/// object's sphere reaches from the one holding its centre. An object in no
/// cluster is left out (the game draws it nowhere).
pub fn object_cluster_lists(level: &Level, scene: &crate::render::render_scene::Scene, objects: Range<u32>) -> Vec<(u32, Vec<(BspIndex, u16)>)> {
    let partition = blam_sim::structures::cluster_partitions::level_object_partition(level, scene);
    let mut lists: std::collections::BTreeMap<u32, Vec<(BspIndex, u16)>> = std::collections::BTreeMap::new();
    for (&cluster, instances) in &partition.clusters {
        for &instance in instances.iter().filter(|i| objects.contains(i)) {
            lists.entry(instance).or_default().push(cluster);
        }
    }
    lists
        .into_iter()
        .map(|(instance, mut clusters)| {
            clusters.sort_unstable();
            (instance, clusters)
        })
        .collect()
}

/// A level's scene with Halo 2's game frame when it is a Halo 2 level
/// (module doc).
pub fn build_halo2_level_scene(level: &Level, source: &LevelSource, assembly: &Halo2LevelAssembly) -> LevelScene {
    build_halo2_level_scene_posed(level, source, assembly, true)
}

/// [`build_halo2_level_scene`], with the objects in their rest poses
/// (G-H2c) or, `rest_poses` off, in their default pose (the gate's
/// control).
pub fn build_halo2_level_scene_posed(level: &Level, source: &LevelSource, assembly: &Halo2LevelAssembly, rest_poses: bool) -> LevelScene {
    let mut scene = build_level_scene(level);
    if level.scenario.game == blam_tags::game::GameId::Halo2 {
        let part = compose_halo2(level, &mut scene, source, assembly, rest_poses);
        scene.halo2 = Some(part);
    }
    scene
}

/// A structure copy's section (W9d): the copy, its BSP and section, its
/// mesh.
pub struct StructureSource {
    copy: u32,
    bsp: BspIndex,
    kind: SectionKind,
    mesh: MeshId,
}

/// An object drawn (W9d): its index, instance, mesh, placement, its own
/// state and its model's light data.
pub struct H2ObjectRecord {
    pub object: usize,
    pub instance: u32,
    pub mesh: MeshId,
    pub transform: [f32; 12],
    pub state: Option<Arc<H2ObjectState>>,
    pub light: Arc<ModelLightData>,
}

/// An object's model as the dynamic lights read it (W9d): each drawn
/// batch's shader and index range, and the model's markers (rest pose, G-H2d).
pub struct ModelLightData {
    batches: Vec<(String, u32, u32)>,
    markers: Vec<blam_sim::models::render_model_markers::RenderModelPreviewMarker>,
    /// The object preview's flares of the model (G-H2d) and the rest pose's skinning rows.
    flares: Vec<blam_sim::objects::lights_halo2::H2FlareAt>,
    rows: Option<Arc<[[f32; 4]]>>,
    /// The model's PRT data when its `sh prt` passes draw (F16 H2-MAT):
    /// each placement lights its clusters at its own probe.
    prt: Option<Arc<blam_sim::geometry::geometry_definitions_halo2::H2Prt>>,
    /// The object preview's light volumes and liquids (H2-FX-AUDIT,
    /// `games::halo2::level_volumes`).
    volumes: Vec<blam_sim::effects::light_volumes_halo2::H2LightVolume>,
    liquids: Vec<blam_sim::effects::liquid_halo2::H2LiquidAt>,
    antennas: Vec<blam_sim::objects::antennas::Antenna>,
    /// The lights its effects' `light` parts make (H2-FX-AUDIT,
    /// `dynamic_lights::H2LevelEffectLight`) and its effects' `decal` and
    /// `colony` parts (`games::halo2::effect_decals`).
    effect_lights: Vec<blam_sim::objects::lights_halo2::H2PointLight>,
    effect_decals: blam_sim::effects::decals_halo2::H2EffectDecalsFound,
    /// Drawn in a hologram group (H2-HOLO), which no dynamic light lights:
    /// `visibility_collection_submit_object_sections` (MCC halo2_tag_test
    /// 0x5790A0, through `render_visible_section_add`) keeps an object's model
    /// group in a light's collection (type 1), and
    /// `render_visible_sections_submit_parts` (0x6CE1F0) submits only the
    /// sections of no group (31); the groups are submitted only for the
    /// view's own collection (`render_submit_special_model_groups` 0x6BDF20,
    /// `if (!collection_type)`).
    in_hologram_group: bool,
}

/// Builds materials, each (shader, use, mode, pass) once.
pub struct Materials {
    /// The planar fog pass's materials, implementations 0, 1 and 2.
    fog: [Option<MaterialId>; 3],
    resolver: H2LevelResolver,
    built: HashMap<(String, H2LevelUse, H2LightmapMode, usize, bool), Option<MaterialId>>,
    failures: HashMap<String, usize>,
    instances: H2Instances,
    default_lightmap: MaterialTexture,
    /// Parts given a render layer 17 pass.
    bloom_parts: usize,
    /// The `LIGHT falloff` volume a light layer's pass binds (W9d), once
    /// read.
    light_falloff: Option<MaterialTexture>,
    /// The view's fog, which every pass reads for its vertex fog (the
    /// `transparent_generic*` stages' c12..c15, `u_h2_fog`).
    fog_view: Option<H2FogShared>,
    /// The level's drawn water definition, whose `render_water` bump turns
    /// the passes that leave c0–c2 to the constant cache read
    /// (`H2LevelPassMaterial::with_carried_water`, H2-TUNNEL).
    carried_water: Option<Arc<blam_sim::render::render_water_halo2::Halo2Water>>,
    /// Each object definition's tag and object preview, read once per load
    /// (POP-IN): a vehicle at rest and a per-vertex lit scenery build their
    /// own mesh per placement, and each read the whole preview again.
    previews: HashMap<String, Arc<(blam_tags::TagFile, blam_sim::models::models::ModelPreviewData)>>,
}

/// One mesh part per pass of `path`'s shader resolved for `level_use` in
/// `mode`, over `index_start..+index_count`: `(part, binds the lightmap)`.
pub struct PartRequest<'a> {
    path: &'a str,
    level_use: H2LevelUse,
    mode: H2LightmapMode,
    placement: H2Placement,
    index_start: u32,
    index_count: u32,
    sort: Option<SortPoint>,
    /// The model carries PRT data (F16 H2-MAT): only then do its `sh prt`
    /// passes draw (`rasterizer_visible_section_render` M `0x949950` sets up
    /// PRT only for a model with `PRT info`; without it the section's
    /// streams fail and it is not drawn).
    prt: bool,
    /// The part's object is in a hologram group (H2-HOLO): each pass draws
    /// under its group twin ([`entries::hologram_group_entry`]), none where
    /// the group draws no such layer.
    hologram: bool,
}

impl Materials {
    fn parts(&mut self, materials: &mut Vec<MaterialEntry>, request: &PartRequest<'_>, notes: &mut Vec<String>) -> Vec<(MeshPart, bool)> {
        let shader = self.resolver.shader(request.path, request.level_use, request.mode);
        for note in &shader.notes {
            if !notes.contains(note) {
                notes.push(note.clone());
            }
        }
        let mut out = Vec::with_capacity(shader.passes.len());
        for (k, level_pass) in shader.passes.iter().enumerate() {
            let entry: Option<EntryName> = match (request.level_use, level_pass.layer) {
                (H2LevelUse::Sky, _) => Some(entries::SKY),
                // Render layer 14 (G-H2), then 12 (W9d).
                (H2LevelUse::Light { .. }, Dx9Layer::LightAlbedo) => Some(LIGHT_ALBEDO),
                (H2LevelUse::Light { .. }, _) => Some(LIGHT_DIFFUSE),
                // Template layer `bloom`: render layer 17.
                (_, Dx9Layer::Bloom) => Some(entries::SELFIBLOOMINATION),
                (_, layer) => layer_entry(layer, None),
            };
            let entry = if request.hologram { entry.and_then(entries::hologram_group_entry) } else { entry };
            let Some(entry) = entry else { continue };
            if level_pass.layer == Dx9Layer::Prt && !request.prt {
                continue;
            }
            let key = (request.path.to_ascii_lowercase(), request.level_use, request.mode, k, request.hologram);
            let id = match self.built.get(&key) {
                Some(id) => *id,
                None => {
                    // A light layer binds `LIGHT falloff` to the attenuation
                    // volume (W9d); every other pass its own units.
                    let falloff: Vec<(&str, MaterialTexture)> = match (&self.light_falloff, request.level_use) {
                        (Some(texture), H2LevelUse::Light { .. }) => vec![("LIGHT falloff", texture.clone())],
                        _ => Vec::new(),
                    };
                    let built = H2LevelPassMaterial::with_externs(
                        level_pass,
                        entry,
                        shader.specular_brightness,
                        shader.sort_layer,
                        request.placement,
                        Arc::clone(&self.instances),
                        self.default_lightmap.clone(),
                        &falloff,
                        self.fog_view.clone(),
                    )
                    .map(|material| material.with_carried_water(self.carried_water.clone()));
                    let id = match built {
                        Ok(material) => {
                            materials.push(MaterialEntry { passes: Arc::new(material) });
                            Some(MaterialId(materials.len() as u32 - 1))
                        }
                        Err(why) => {
                            *self.failures.entry(why).or_default() += 1;
                            None
                        }
                    };
                    self.built.insert(key, id);
                    id
                }
            };
            let Some(material) = id else { continue };
            self.bloom_parts += usize::from(entry == entries::SELFIBLOOMINATION);
            let transparent = level_pass.layer == Dx9Layer::Transparent;
            out.push((
                MeshPart {
                    index_start: request.index_start,
                    index_count: request.index_count,
                    material,
                    kind: if transparent { PartKind::Transparent } else { PartKind::Opaque },
                    sort: if transparent { request.sort } else { None },
                },
                level_pass.lightmap_slot.is_some(),
            ));
        }
        out
    }
}

pub fn mode_index(mode: H2LightmapMode) -> usize {
    match mode {
        H2LightmapMode::PerPixel => 0,
        H2LightmapMode::PerVertex => 1,
        H2LightmapMode::Dynamic => 2,
        H2LightmapMode::Default => 3,
    }
}

/// Push `desc` as a layer mesh of `layer`, named in `out.meshes`.
pub fn push_mesh(out: &mut LevelScene, layer: u16, local: &mut u16, desc: MeshDesc) -> MeshId {
    out.scene.meshes.push(MeshEntry { desc });
    out.meshes.push(MeshOrigin { bsp: 0, mesh: *local, layer: Some(layer) });
    *local = local.saturating_add(1);
    MeshId(out.scene.meshes.len() as u32 - 1)
}

/// Push `instance` as a layer instance of `layer`, named in `out.origins`.
/// Turn each powered gear machine of `machines` (`(instance, object,
/// posed)`) on the level's clock, as Halo 2's machine update does (MCC
/// Sapien: device postprocess `0xA522F0`, `1/max(t, 1/30)`; gear branch at
/// `0xA3F5CF`, `position += tick · ((1 − power) · depowered + power ·
/// powered)`, wrapped at 1; `halo3::device_animation`): its instance moves
/// (`Scene::moving`) by its single node's `device:position` from the rest
/// pose its vertices hold. A gear of more than one node stays at rest,
/// noted.
pub fn h2_turn_gears(b: &mut H2ObjectBuilder<'_>, level: &Level, machines: &[(u32, usize, bool)], out: &mut LevelScene) {
    use crate::render::render_objects::BakedGearMotion;
    use blam_sim::devices::devices::position_clip;
    use blam_sim::devices::devices::{DeviceAnimation, GEAR_VELOCITY_EPSILON, device_rest_ratio, gear_rates, gear_velocity, gear_wrap};
    for &(at, i, posed) in machines {
        let Some(object) = level.objects.get(i) else { continue };
        let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
        let Some(definition) = placement.definition.as_ref() else { continue };
        let Some(rest) = blam_sim::devices::devices::device_rest(&level.scenario, placement, object.device_position) else { continue };
        let Some((powered, depowered, drops)) = gear_rates(&b.change_provider, definition) else { continue };
        let velocity = gear_velocity(rest.power, powered, depowered);
        if velocity.abs() <= GEAR_VELOCITY_EPSILON {
            continue;
        }
        let clip = match position_clip(b.tag_source, definition) {
            Ok(Some(clip)) => clip,
            Ok(None) => continue,
            Err(why) => {
                b.notes.push(format!("gear {}: {why}", definition.path));
                continue;
            }
        };
        let prefix = format!("{}.{}|", definition.path, definition.group).to_ascii_lowercase();
        let Some(nodes) = b.materials.previews.iter().find(|(key, _)| key.starts_with(&prefix)).map(|(_, memo)| memo.1.model.nodes.clone()) else { continue };
        if nodes.len() != 1 {
            b.notes.push(format!("gear {}: {} nodes; only a single-node gear turns its instance", definition.path, nodes.len()));
            continue;
        }
        let rest_rows = if posed { DeviceAnimation::new(&nodes, &clip.0, &clip.1, device_rest_ratio(&rest), 0.0).rows_at(0.0).to_vec() } else { Vec::new() };
        let turning = DeviceAnimation::new(&nodes, &clip.0, &clip.1, rest.position, velocity).with_wrap(gear_wrap(drops, clip.1.len()));
        let placed = out.scene.instances[at as usize].transform;
        out.scene.moving.insert(at, Arc::new(BakedGearMotion::new(placed, &rest_rows, turning)));
    }
}

pub fn push_instance(out: &mut LevelScene, layer: u16, instance: Instance) -> u32 {
    let pick = instance.pick;
    out.scene.instances.push(instance);
    out.origins.push(InstanceOrigin::Layer { layer, pick });
    out.scene.instances.len() as u32 - 1
}

/// An object model built once per (definition, variant, rest pose): its
/// mesh, functions, geometry id, light data, and whether it is posed (G-H2c).
pub type ObjectModel = Option<(MeshId, Option<blam_sim::objects::object_functions::ObjectFunctions>, u64, Arc<ModelLightData>, bool)>;

/// The object step's material builder and caches (P3-F1): one for a level
/// build's whole object loop, or a fresh one per patch
/// ([`Self::for_patch`]). Each object goes through
/// [`h2_build_level_object`], the call the level build's loop makes.
pub struct H2ObjectBuilder<'a> {
    tag_source: &'a TagSource,
    definitions_root: std::path::PathBuf,
    rest_poses: bool,
    materials: Materials,
    /// The layer meshes' running index (`MeshOrigin::mesh`).
    local_mesh: u16,
    counts: Halo2Counts,
    notes: Vec<String>,
    /// Keyed by definition, variant and rest pose (G-H2c: the pose's key).
    object_meshes: HashMap<(String, Option<String>, Option<String>), ObjectModel>,
    /// Each unit definition's initial weapon (`unit_add_initial_weapons`),
    /// read once.
    initial_weapons: HashMap<String, Option<Halo2UnitWeapon>>,
    object_failures: HashMap<String, usize>,
    /// Why rest poses stayed default, per model (G-H2c).
    pose_failures: HashMap<String, usize>,
    /// Each definition's change colours (`objects.cpp`, W9b), read once.
    change_definitions: HashMap<String, Option<Arc<Halo2ChangeColors>>>,
    change_provider: blam_sim::tag_files::BackendTags,
    change_warnings: Vec<String>,
    /// Each BSP's lighting environments, read once (F16 H2-MAT).
    probes: HashMap<BspIndex, Arc<Vec<H2Probe>>>,
    /// Each object shader's template layers, read once: a part on list 0
    /// (any layer but transparent) gets the planar fog pass.
    shader_layers: blam_sim::render::render_primitive_halo2::Halo2ShaderCache,
    /// Each built mesh with cloth (`effects::cloth`): its preview, and
    /// whether a placement has it yet (the next gets a copy of its own).
    cloth_meshes: HashMap<MeshId, (Arc<blam_sim::models::models::LoadedRenderModel>, bool)>,
}

impl<'a> H2ObjectBuilder<'a> {
    fn new(tag_source: &'a TagSource, source: &LevelSource, materials: Materials, rest_poses: bool) -> Self {
        Self {
            tag_source,
            definitions_root: source.definitions_root.clone(),
            rest_poses,
            materials,
            local_mesh: 0,
            counts: Halo2Counts::default(),
            notes: Vec::new(),
            object_meshes: HashMap::new(),
            initial_weapons: HashMap::new(),
            object_failures: HashMap::new(),
            pose_failures: HashMap::new(),
            change_definitions: HashMap::new(),
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            change_provider: crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root),
            change_warnings: Vec::new(),
            probes: HashMap::new(),
            shader_layers: Default::default(),
            cloth_meshes: HashMap::new(),
        }
    }

    /// A builder for one object of `out`'s Halo 2 level after an edit: its
    /// materials are built as the level build's are and read `instances`,
    /// the level's instance table (`Halo2Part::instances`, keyed by scene
    /// instance; an `Arc` clone, so `out` stays free to borrow mutably);
    /// its layer meshes are numbered after `out`'s. `rest_poses` as the
    /// level was composed (`build_halo2_level_scene`: on).
    pub fn for_patch(tag_source: &'a TagSource, source: &LevelSource, instances: H2Instances, out: &LevelScene, rest_poses: bool) -> Self {
        let materials = Materials {
            // The level build's planar fog materials: an object built alone
            // gets the fog parts the level build gave it.
            fog: out.halo2.as_ref().map_or([None; 3], |part| part.fog_materials),
            resolver: H2LevelResolver::new(tag_source),
            built: HashMap::new(),
            failures: HashMap::new(),
            instances,
            default_lightmap: lightmap_texture(tag_source, DEFAULT_LIGHTMAP, 0),
            bloom_parts: 0,
            light_falloff: None,
            fog_view: out.halo2.as_ref().map(|part| Arc::clone(&part.fog_view)),
            carried_water: out.halo2.as_ref().and_then(|part| part.water_definition.clone()).map(Arc::new),
            previews: HashMap::new(),
        };
        let mut builder = Self::new(tag_source, source, materials, rest_poses);
        builder.local_mesh = u16::try_from(out.meshes.iter().filter(|m| m.layer.is_some()).count()).unwrap_or(u16::MAX);
        builder
    }

    /// What the objects built so far could not do, as the level build
    /// notes it (models left out, default poses, change colours, passes
    /// that would not build).
    pub fn notes(&self) -> Vec<String> {
        let mut notes = self.notes.clone();
        notes.extend(self.change_warnings.iter().map(|w| format!("change colours: {w}")));
        notes.extend(self.object_failures.iter().map(|(why, count)| format!("{count} object models left out: {why}")));
        notes.extend(self.pose_failures.iter().map(|(why, count)| format!("{count} object models keep their default pose: {why}")));
        notes.extend(self.materials.failures.iter().map(|(why, count)| format!("{count} passes left out: {why}")));
        notes
    }
}

/// What the level build makes for one level object
/// ([`h2_build_level_object`]).
pub struct H2ObjectBuild {
    /// Its `Level::objects` index (`PickId::object(index)`).
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    pub index: usize,
    /// Its instance of an `OBJECT_LAYER` mesh, not yet in the scene;
    /// `None` when nothing draws (no definition, an unknown group, or a
    /// model that would not build).
    pub instance: Option<Instance>,
    /// Its instance data (its lighting record, its change colours and
    /// functions), for the level's `H2Instances` under the instance's
    /// final scene index.
    pub data: H2InstanceData,
    /// Drawn in its rest pose (G-H2c; `Halo2Part::posed_objects`).
    pub posed: bool,
    /// What the dynamic lights, the shadows and the object flares read of
    /// it; its `instance` is the caller's to set (0 here).
    pub record: Option<H2ObjectRecord>,
    /// Its cloth (`effects::cloth`): its mesh (its own, not shared with
    /// another placement), the object preview whose sheets it holds, and
    /// the rest pose its pins follow.
    pub cloth: Option<H2PlacedCloth>,
}

/// A Halo 2 placement's cloth: its mesh, the preview holding its sheets,
/// its rest pose's skinning rows.
pub type H2PlacedCloth = (MeshId, Arc<blam_sim::models::models::LoadedRenderModel>, Option<Arc<[[f32; 4]]>>);

/// `out`'s Halo 2 cloth: each of `placed` stepped on the level's clock in
/// its mesh's level records (no PRT or bucket colours: a sheet has none).
pub fn h2_level_cloth(placed: Vec<H2PlacedCloth>, scene: &crate::render::render_scene::Scene) -> crate::objects::cloth::LevelCloth {
    let mut cloth = crate::objects::cloth::LevelCloth::default();
    for (mesh, preview, rows) in placed {
        let Some(entry) = scene.meshes.get(mesh.0 as usize) else { continue };
        cloth.add(mesh, Arc::clone(&entry.desc.vertices), preview, rows, u64::from(crate::render::render_structure_halo2::H2_LEVEL_STRIDE), h2_cloth_encoder());
    }
    cloth
}

/// Halo 2's level records for a sheet's vertices (`model_vertex_bytes`,
/// no PRT or bucket colours: a sheet has none).
pub fn h2_cloth_encoder() -> crate::objects::cloth::ClothEncoder {
    Box::new(|vertices: &[blam_sim::models::models::RenderModelVertex], _: &[u32]| Ok(crate::render::render_structure_halo2::model_vertex_bytes(vertices, None, None)))
}

/// One level object, `level.objects[index]`, built alone exactly as the
/// level build builds it (its loop calls the same code): its model in its
/// rest pose (G-H2c; a vehicle's overlays on its own ground, G-H2f) meshed
/// once per definition, variant and pose by `builder`, its mesh appended to
/// `out` as an `OBJECT_LAYER` mesh and its passes' materials to
/// `out.scene.materials`; its instance returned, not pushed, picked as
/// `PickId::object(index)` in the cluster its origin lies in. `placement`
/// and `object` are what it is built from: the level's own
/// (`level.scenario.placements[object.placement]`, `level.objects[index]`)
/// in a level build, the document's placement and its creation after an
/// edit (nothing else of them is read from `level`). `light` is its
/// object-lighting record: the assembly's (`object_lights[index]`) in a
/// level build, a fresh `render_objects_static_lighting_halo2::H2ObjectLighting::sample`
/// after an edit.
#[allow(clippy::too_many_arguments)]
pub fn h2_build_level_object(
    builder: &mut H2ObjectBuilder<'_>,
    level: &Level,
    index: usize,
    placement: &Placement,
    object: &CreatedObject,
    light: Option<&blam_sim::render::render_objects_static_lighting_halo2::Halo2ObjectLight>,
    out: &mut LevelScene,
) -> H2ObjectBuild {
    let mut scene_materials = std::mem::take(&mut out.scene.materials);
    let built = build_object(builder, level, index, placement, object, light, out, &mut scene_materials);
    out.scene.materials = scene_materials;
    built
}

/// [`h2_build_level_object`] with the scene's materials held apart (the
/// level build holds them apart while it composes).
#[allow(clippy::too_many_arguments)]
pub fn build_object(
    b: &mut H2ObjectBuilder<'_>,
    level: &Level,
    i: usize,
    placement: &Placement,
    object: &CreatedObject,
    light: Option<&blam_sim::render::render_objects_static_lighting_halo2::Halo2ObjectLight>,
    out: &mut LevelScene,
    scene_materials: &mut Vec<MaterialEntry>,
) -> H2ObjectBuild {
    let mut built = H2ObjectBuild { index: i, instance: None, data: H2InstanceData::default(), posed: false, record: None, cloth: None };
    let Some(definition) = placement.definition.as_ref().filter(|d| !d.path.is_empty()) else { return built };
    let Some(group) = object_group_tag(&definition.group) else { return built };
    // The pose the object rests in (G-H2c, `object_rest_pose_halo2`).
    let weapon = match placement.kind {
        ObjectType::Biped | ObjectType::Vehicle => b
            .initial_weapons
            .entry(definition.path.to_ascii_lowercase())
            .or_insert_with(|| halo2_initial_weapon(&b.change_provider, definition, &mut b.change_warnings))
            .clone(),
        _ => None,
    };
    let rest = halo2_placement_rest_pose(placement, object.device_position, weapon.as_ref()).filter(|_| b.rest_poses);
    // A vehicle at rest lays its overlays (G-H2f, `rest_pose::vehicle_rest_skinning`):
    // its suspensions read its own ground, so its model is its own.
    let vehicle = (matches!(placement.kind, ObjectType::Vehicle) && rest.is_some()).then(|| {
        let p = placement.position;
        VehicleRest { transform: placement_transform([p.x, p.y, p.z], placement.rotation, placement.scale_or_one()), level }
    });
    // F16 H2-MAT: a scenery the lightmap lit per vertex (`scenery object
    // info`, mode `PerVertex`) draws lightmap implementation 1 with its own
    // bucket's colours and incident directions, so its mesh is its own.
    let per_vertex = light.and_then(|light| scenery_bucket(level, placement, object, light.mode));
    if traced_object(&definition.path) {
        eprintln!(
            "h2 object trace: object {i} {} (placement {}, unique id {}): light mode {:?}, per-vertex bucket {}",
            definition.path,
            object.placement,
            placement.unique_id as i32,
            light.map(|light| light.mode),
            per_vertex.map_or_else(|| "none".to_owned(), |bucket| format!("offsets {:?}, {} halves, stride {}, colour {}, incident {}", bucket.offsets, bucket.block.halves.len(), bucket.block.stride, bucket.block.has_color, bucket.block.has_incident_direction)),
        );
    }
    let key = (
        definition.path.to_ascii_lowercase(),
        placement.variant.clone(),
        match (rest.as_ref().map(|rest| if vehicle.is_some() { format!("{}#{i}", rest.key()) } else { rest.key() }), per_vertex.is_some()) {
            (rest, true) => Some(format!("{}#per-vertex{i}", rest.unwrap_or_default())),
            (rest, false) => rest,
        },
    );
    let model = match b.object_meshes.get(&key) {
        Some(model) => model.clone(),
        None => {
            let request = ModelRequest {
                path: &definition.path,
                extension: &definition.group,
                group,
                variant: placement.variant.as_deref(),
                level_use: H2LevelUse::Object,
                mode: if per_vertex.is_some() { H2LightmapMode::PerVertex } else { H2LightmapMode::Dynamic },
                placement: H2Placement::Instance,
                rest: rest.as_ref(),
                vehicle,
                per_vertex,
            };
            // Render layer 16 (planar fog): an object's parts on list 0 draw
            // the fog pass as the structure's do (the object's render flags
            // come from the same `visibility_collection_get_section_flags`).
            let (provider, layers) = (&mut b.change_provider, &mut b.shader_layers);
            let mut on_list_0 = |path: &str| {
                let shader = blam_sim::tag_files::TagRef { group: "shader".into(), path: path.into() };
                layers.get(provider, &shader).and_then(|i| layers.shaders.get(i as usize)).is_some_and(|info| info.opaque_layers())
            };
            let model = match model_mesh(b.tag_source, &b.definitions_root, &request, &mut b.materials, scene_materials, &mut b.notes, Some(&mut on_list_0)) {
                Ok(model) => {
                    b.counts.object_parts += model.parts;
                    b.counts.object_fog_parts += model.fog_parts;
                    b.counts.hologram_parts += model.hologram_parts;
                    b.counts.object_models += 1;
                    let posed = match &model.pose {
                        Some(Ok(_)) => true,
                        Some(Err(why)) => {
                            *b.pose_failures.entry(why.split(':').next().unwrap_or_default().to_owned()).or_default() += 1;
                            false
                        }
                        None => false,
                    };
                    b.counts.posed_models += usize::from(posed);
                    let cloth = model.cloth.clone();
                    let mesh = push_mesh(out, OBJECT_LAYER, &mut b.local_mesh, model.desc);
                    if let Some(preview) = cloth {
                        b.cloth_meshes.insert(mesh, (preview, false));
                    }
                    Some((mesh, model.functions, model.geometry_id, Arc::new(model.light), posed))
                }
                Err(why) => {
                    *b.object_failures.entry(why).or_default() += 1;
                    None
                }
            };
            b.object_meshes.insert(key, model.clone());
            model
        }
    };
    let Some((mut mesh, functions, geometry_id, light_data, posed)) = model else { return built };
    b.counts.objects_posed += usize::from(posed);
    // A model with cloth: each placement steps its own sheet, so a second
    // placement takes a copy of the mesh, its vertices its own
    // (`effects::cloth`).
    if let Some((preview, taken)) = b.cloth_meshes.get(&mesh).cloned() {
        if taken {
            let mut desc = out.scene.meshes[mesh.0 as usize].desc.clone();
            desc.vertices = Arc::from(desc.vertices.to_vec());
            mesh = push_mesh(out, OBJECT_LAYER, &mut b.local_mesh, desc);
        } else if let Some(entry) = b.cloth_meshes.get_mut(&mesh) {
            entry.1 = true;
        }
        built.cloth = Some((mesh, preview, light_data.rows.clone()));
    }
    let p = placement.position;
    let cluster = level.collision.cluster_at(object.bsps, p).map(|c| (c.bsp, c.cluster));
    let transform = placement_transform([p.x, p.y, p.z], placement.rotation, placement.scale_or_one());
    built.instance = Some(Instance {
        mesh,
        transform,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster,
        tags: DrawableTags::OBJECT,
        pick: PickId::object(i as u32),
    });
    built.posed = posed;
    let lighting = light.map(|light| light.lighting);
    let change = b
        .change_definitions
        .entry(definition.path.to_ascii_lowercase())
        .or_insert_with(|| halo2_change_colors_load(&b.change_provider, definition, &mut b.change_warnings).map(Arc::new))
        .clone()
        .map(|change| {
            let (mask, overrides) = placement_change_colors(placement.change_colors.as_ref());
            let variant = change.variant(placement.variant.as_deref());
            let chosen = choose_change_colors(&change, [p.x, p.y, p.z], variant, mask, &overrides);
            b.counts.object_change_colors += usize::from(!change.colors.is_empty());
            (change, chosen)
        });
    let state = (change.is_some() || functions.is_some()).then(|| Arc::new(H2ObjectState::new(change, functions, geometry_id)));
    b.counts.object_functions += usize::from(state.as_ref().is_some_and(|s| s.functions.is_some()));
    built.record = Some(H2ObjectRecord { object: i, instance: 0, mesh, transform, state: state.clone(), light: Arc::clone(&light_data) });
    // F16 H2-MAT: a PRT model's clusters lit at the probe its origin samples.
    let prt = light_data.prt.as_ref().and_then(|prt| {
        let bsp = cluster.map(|(bsp, _)| bsp).or_else(|| level.bsps.first().map(|b| b.index))?;
        let probes = b.probes.entry(bsp).or_insert_with(|| Arc::new(h2_lighting_environments(b.tag_source, level, bsp))).clone();
        h2_prt_lighting(prt, &probes, &transform).map(Arc::new)
    });
    b.counts.prt_objects += usize::from(prt.is_some());
    built.data = H2InstanceData { lightmap: None, lighting, object: state, light: None, effect_light: None, prt };
    b.counts.objects += 1;
    built
}

pub fn compose_halo2(level: &Level, out: &mut LevelScene, source: &LevelSource, assembly: &Halo2LevelAssembly, rest_poses: bool) -> Halo2Part {
    let mut timings = Timings::start();
    let mut notes: Vec<String> = assembly.warnings.clone();
    let mut counts = Halo2Counts::default();
    let tag_source = source.tag_source();
    let instances: H2Instances = Arc::new(std::sync::RwLock::new(Arc::new(HashMap::new())));
    let mut data: HashMap<u32, H2InstanceData> = HashMap::new();
    let mut materials = Materials {
        fog: [None; 3],
        resolver: H2LevelResolver::new(&tag_source),
        built: HashMap::new(),
        failures: HashMap::new(),
        instances: Arc::clone(&instances),
        default_lightmap: lightmap_texture(&tag_source, DEFAULT_LIGHTMAP, 0),
        bloom_parts: 0,
        light_falloff: None,
        fog_view: None,
        carried_water: level.bsps.iter().find_map(|b| assembly.bsp(b.index).and_then(|a| a.water.clone())).map(Arc::new),
        previews: HashMap::new(),
    };
    let mut scene_materials = std::mem::take(&mut out.scene.materials);

    // The planar fog pass (render layer 16, `fog_planar` implementations 0,
    // 1 and 2), its gradients images 0 and 1 (externs 14 and 15) and the
    // view's fog shared with it.
    let fog_view: H2FogShared = Arc::new(Mutex::new(H2FogView::default()));
    materials.fog_view = Some(Arc::clone(&fog_view));
    let gradients = [0, 1].map(|image| bitmap_texture(&tag_source, GRADIENTS, image, LINEAR_CLAMP));
    for (implementation, entry) in FOG_LAYER_ENTRIES.into_iter().enumerate() {
        let built = materials.resolver.fog_planar(implementation).and_then(|level_pass| {
            H2LevelPassMaterial::with_externs(
                &level_pass,
                entry,
                1.0,
                3,
                H2Placement::Instance,
                Arc::clone(&instances),
                materials.default_lightmap.clone(),
                &[("GLOBAL gradient separate", gradients[0].clone()), ("GLOBAL gradient product", gradients[1].clone())],
                Some(Arc::clone(&fog_view)),
            )
        });
        match built {
            Ok(material) => {
                scene_materials.push(MaterialEntry { passes: Arc::new(material) });
                materials.fog[implementation] = Some(MaterialId(scene_materials.len() as u32 - 1));
            }
            Err(why) => notes.push(format!("planar fog implementation {implementation}: {why}")),
        }
    }
    let fog_materials = materials.fog;
    let mut structure_clusters: Vec<(u32, BspIndex, u16)> = Vec::new();

    // 1. Structure: a copy of every cluster and placed instance.
    let originals = out.scene.instances.len();
    let mut listed: HashMap<u32, Vec<(BspIndex, u16)>> = HashMap::new();
    for (key, list) in &out.bucket_instances {
        for &i in list {
            listed.entry(i).or_default().push(*key);
        }
    }
    type StructureMeshes = HashMap<(BspIndex, u16, H2LightmapMode, Option<(u16, u16)>), Option<MeshId>>;
    let mut meshes: StructureMeshes = HashMap::new();
    let mut local_mesh = 0u16;
    let first_structure = out.scene.instances.len() as u32;
    // Each copy's section, for the dynamic lights' receivers (W9d).
    let mut structure_sources: Vec<StructureSource> = Vec::new();
    for i in 0..originals {
        let (bsp, kind) = match out.origins.get(i) {
            Some(InstanceOrigin::Cluster { bsp, cluster }) => (*bsp, SectionKind::Cluster(*cluster)),
            Some(InstanceOrigin::Instance { bsp, index }) => (*bsp, SectionKind::Instance(*index)),
            _ => continue,
        };
        let Some(loaded) = level.bsps.iter().find(|b| b.index == bsp) else { continue };
        let Some(bsp_assembly) = assembly.bsp(bsp) else { continue };
        let draws: Vec<&SectionPartDraw> = bsp_assembly.draws.iter().filter(|d| d.kind == kind).collect();
        let Some(first) = draws.first() else { continue };
        let mode = H2LightmapMode::from_mode(first.lightmap_mode);
        let key = (bsp, first.mesh, mode, first.bucket);
        let mesh_id = match meshes.get(&key) {
            Some(id) => *id,
            None => {
                let id = structure_mesh(loaded, assembly, &draws, mode, &mut materials, &mut scene_materials, &mut counts, &mut notes)
                    .map(|desc| push_mesh(out, STRUCTURE_LAYER, &mut local_mesh, desc));
                counts.structure_meshes += usize::from(id.is_some());
                meshes.insert(key, id);
                id
            }
        };
        let Some(mesh) = mesh_id else { continue };
        let original = out.scene.instances[i].clone();
        let cluster = original.cluster;
        let copy = push_instance(out, STRUCTURE_LAYER, Instance { mesh, ..original });
        if let Some((bsp, cluster)) = cluster {
            structure_clusters.push((copy, bsp, cluster));
        }
        counts.structure_instances += 1;
        for key in listed.get(&(i as u32)).into_iter().flatten() {
            out.bucket_instances.entry(*key).or_default().push(copy);
        }
        structure_sources.push(StructureSource { copy, bsp, kind, mesh });
        // The section's page (`cluster/instance render info[i].bitmap index`).
        let page = lightmap_bitmap(loaded).zip(first.lightmap_image).filter(|_| mode == H2LightmapMode::PerPixel);
        let lightmap = page.map(|(path, image)| lightmap_texture(&tag_source, &path, usize::from(image)));
        data.insert(copy, H2InstanceData { lightmap, lighting: None, object: None, light: None, effect_light: None, prt: None });
    }
    let structure = first_structure..out.scene.instances.len() as u32;
    timings.step("halo2 structure (shaders resolved, passes translated)");

    // 2. Objects: each created object's model in its rest pose (G-H2c), lit by
    // its own record (H2-E's `object_lights`: the lightmap sample under it
    // through the level's `chocolate_mountain`), drawing layer 3's
    // implementation 2 (`lightmap_dynamic_*`, 1-h2-level §2.4).
    let first_object = out.scene.instances.len() as u32;
    let mut posed_objects: Vec<(u32, usize)> = Vec::new();
    // Each object drawn, for the dynamic lights (W9d).
    let mut object_records: Vec<H2ObjectRecord> = Vec::new();
    let mut placed_cloth: Vec<H2PlacedCloth> = Vec::new();
    // Each object through the one-object builder (P3-F1), which takes the
    // material builder, the counts, the notes (a pass's note is noted once)
    // and the mesh counter for the loop.
    let mut object_builder = H2ObjectBuilder::new(&tag_source, source, materials, rest_poses);
    object_builder.local_mesh = local_mesh;
    object_builder.counts = counts;
    object_builder.notes = std::mem::take(&mut notes);
    // The machines placed: `(instance, object, posed)`, for the gears
    // turned below.
    let mut machines: Vec<(u32, usize, bool)> = Vec::new();
    for (i, object) in level.objects.iter().enumerate() {
        let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
        let built = build_object(&mut object_builder, level, i, placement, object, assembly.object_lights.get(i), out, &mut scene_materials);
        let Some(instance) = built.instance else { continue };
        let at = push_instance(out, OBJECT_LAYER, instance);
        if built.posed {
            posed_objects.push((at, i));
        }
        if placement.kind == ObjectType::Machine {
            machines.push((at, i, built.posed));
        }
        if let Some(mut record) = built.record {
            record.instance = at;
            object_records.push(record);
        }
        if let Some(cloth) = built.cloth {
            placed_cloth.push(cloth);
        }
        data.insert(at, built.data);
    }
    // The gear machines turning on the level's clock (zanzibar's wheels).
    h2_turn_gears(&mut object_builder, level, &machines, out);
    // The placed cloth, stepped on the level's clock (`effects::cloth`).
    out.cloth = h2_level_cloth(placed_cloth, &out.scene);
    if !out.cloth.is_empty() {
        object_builder.notes.push(format!("cloth: {} placed sheets step on the level's clock", out.cloth.len()));
    }
    let mut materials = object_builder.materials;
    local_mesh = object_builder.local_mesh;
    counts = object_builder.counts;
    notes = object_builder.notes;
    for note in notes.iter().filter(|note| traced_object(note)) {
        eprintln!("h2 object trace: note: {note}");
    }
    notes.extend(object_builder.change_warnings.into_iter().map(|w| format!("change colours: {w}")));
    for (why, count) in &object_builder.object_failures {
        notes.push(format!("{count} object models left out: {why}"));
    }
    for (why, count) in &object_builder.pose_failures {
        notes.push(format!("{count} object models keep their default pose: {why}"));
    }
    let objects = first_object..out.scene.instances.len() as u32;
    let object_clusters = object_cluster_lists(level, &out.scene, objects.clone());
    timings.step("halo2 objects (models loaded, passes translated)");

    // Dynamic lights (W9d, `games::halo2::dynamic_lights`): the scenario's
    // light volumes and the objects' light attachments that shine, each
    // drawing its diffuse layer on the structure copies and objects its
    // sphere meets, through receiver instances the light stage names per
    // view (rig-tagged: the frame's cull never keeps one, so they are not
    // listed in the cluster buckets).
    let lights = place_dynamic_lights(level, source, &object_records, &mut counts, &mut notes);
    let mut receivers: Vec<H2LightReceiver> = Vec::new();
    let first_receiver = out.scene.instances.len() as u32;
    if !lights.is_empty() {
        use crate::render::render_lights_halo2::falloff_sampler;
        use crate::render_methods::render_method_submit_halo2::image_texture;
        use blam_sim::objects::object_attachments_halo2::HALO2_DISTANCE_ATTENUATION;
        match blam_sim::bitmaps::bitmap_images::decode_game_image(materials.resolver.reader(), HALO2_DISTANCE_ATTENUATION, blam_tags::bitmap::SamplerKind::Volume, 0) {
            Some(image) => materials.light_falloff = Some(image_texture(&image, blam_shade::interface::TextureKind::D3, falloff_sampler())),
            None => notes.push(format!("dynamic lights: {HALO2_DISTANCE_ATTENUATION} did not decode: the falloff reads its placeholder")),
        }
    }
    // Each (source mesh, contrast)'s light mesh, built once.
    let mut light_meshes: HashMap<(MeshId, u8), Option<MeshId>> = HashMap::new();
    for (light_index, light) in lights.iter().enumerate() {
        let draw_light = Some(light.draw_light());
        let contrast = light.definition.diffuse_contrast;
        let (center, radius) = (light.position, light.shine.radius);
        let mut reached = 0usize;
        for source_section in &structure_sources {
            let instance = out.scene.instances[source_section.copy as usize].clone();
            let bounds = out.scene.meshes[source_section.mesh.0 as usize].desc.bounds;
            if !light_reaches(center, radius, &bounds, &instance.transform) {
                continue;
            }
            let key = (source_section.mesh, contrast);
            let light_mesh = match light_meshes.get(&key) {
                Some(known) => *known,
                None => {
                    let built = structure_light_mesh(level, assembly, source_section, &out.scene.meshes[source_section.mesh.0 as usize].desc, contrast, &mut materials, &mut scene_materials, &mut notes)
                        .map(|desc| push_mesh(out, LIGHT_LAYER, &mut local_mesh, desc));
                    light_meshes.insert(key, built);
                    built
                }
            };
            let Some(light_mesh) = light_mesh else { continue };
            let sphere = out.scene.meshes[light_mesh.0 as usize].local_sphere().transformed(&instance.transform);
            let fade = instance.fade;
            let receiver = push_instance(out, LIGHT_LAYER, Instance { mesh: light_mesh, tags: LIGHT_RECEIVER, ..instance });
            receivers.push(H2LightReceiver { instance: receiver, light: light_index, sphere, fade });
            data.insert(receiver, H2InstanceData { light: draw_light, effect_light: light.effect.clone(), ..H2InstanceData::default() });
            reached += 1;
        }
        for record in &object_records {
            if light.ignores_object(record.object) || record.light.in_hologram_group {
                continue;
            }
            let bounds = out.scene.meshes[record.mesh.0 as usize].desc.bounds;
            if !light_reaches(center, radius, &bounds, &record.transform) {
                continue;
            }
            let key = (record.mesh, contrast);
            let light_mesh = match light_meshes.get(&key) {
                Some(known) => *known,
                None => {
                    let built = object_light_mesh(&record.light, &out.scene.meshes[record.mesh.0 as usize].desc, contrast, &mut materials, &mut scene_materials, &mut notes)
                        .map(|desc| push_mesh(out, LIGHT_LAYER, &mut local_mesh, desc));
                    light_meshes.insert(key, built);
                    built
                }
            };
            let Some(light_mesh) = light_mesh else { continue };
            let instance = out.scene.instances[record.instance as usize].clone();
            let sphere = out.scene.meshes[light_mesh.0 as usize].local_sphere().transformed(&instance.transform);
            let fade = instance.fade;
            let receiver = push_instance(out, LIGHT_LAYER, Instance { mesh: light_mesh, tags: LIGHT_RECEIVER, ..instance });
            receivers.push(H2LightReceiver { instance: receiver, light: light_index, sphere, fade });
            data.insert(receiver, H2InstanceData { light: draw_light, effect_light: light.effect.clone(), ..H2InstanceData::default() });
            reached += 1;
        }
        counts.light_receivers += reached;
        counts.lights_reaching += usize::from(reached > 0);
    }
    counts.dynamic_lights = lights.len();
    let light_receivers = first_receiver..out.scene.instances.len() as u32;
    timings.step("halo2 dynamic lights");

    // Decals: H2-E's meshes, each its own material (layer, bitmap, colour)
    // from the kit's decal blobs, in its cluster (a cluster in the PVS
    // creates its runtime decals, `structure_runtime_decals_update_for_pvs`).
    let kit_root = source.kit_root();
    let library = kit_root.as_ref().map(|root| blam_shade::dxbc::scan::cached(root));
    let first_decal = out.scene.instances.len() as u32;
    let mut decal_sources = Vec::new();
    if !assembly.decals.is_empty() {
        use crate::effects::decals_halo2::DECAL_SAMPLER;
        use crate::effects::decals_halo2::H2DecalMaterial;
        use crate::effects::decals_halo2::decal_mesh;
        // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
        let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
        let mut warnings = Vec::new();
        let definitions = blam_sim::structures::structure_runtime_decals_halo2::halo2_decal_definitions_load(&provider, level, &mut warnings);
        notes.extend(warnings);
        let mut failures: HashMap<String, usize> = HashMap::new();
        for (index, decal) in assembly.decals.iter().enumerate() {
            let Some(library) = &library else { break };
            let Some(bitmap) = definitions.get(&decal.definition.path.to_ascii_lowercase()).and_then(|d| d.bitmap.as_ref()) else {
                *failures.entry("no bitmap".to_owned()).or_default() += 1;
                continue;
            };
            let texture = bitmap_texture(&tag_source, &bitmap.path, 0, DECAL_SAMPLER);
            let [r, g, b] = decal.color;
            match H2DecalMaterial::new(library, decal.layer, &texture, [r, g, b, 1.0]) {
                Ok(material) => {
                    scene_materials.push(MaterialEntry { passes: Arc::new(material) });
                    let id = MaterialId(scene_materials.len() as u32 - 1);
                    let mesh = push_mesh(out, DECAL_LAYER, &mut local_mesh, decal_mesh(decal, id));
                    let instance = Instance {
                        mesh,
                        transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                        lighting: InstanceLighting::None,
                        cubemap: None,
                        fade: FadeRange::default(),
                        cluster: Some((decal.bsp, decal.cluster)),
                        tags: DrawableTags::DECAL,
                        pick: PickId::NONE,
                    };
                    push_instance(out, DECAL_LAYER, instance);
                    decal_sources.push(index);
                    counts.decals += 1;
                }
                Err(why) => *failures.entry(why).or_default() += 1,
            }
        }
        for (why, count) in failures {
            notes.push(format!("{count} decals left out: {why}"));
        }
    }
    // The started effects' decals (H2-FX-AUDIT, `games::halo2::effect_decals`),
    // each standing from when its part makes it; colony parts make nothing
    // (`h2::effect_decals`: the `colonies` global is off).
    {
        use blam_sim::effects::effect_scenery::runs_at_rest;
        use crate::effects::decals_halo2::DECAL_SAMPLER;
        use crate::effects::decals_halo2::H2DecalMaterial;
        use crate::effects::decals_halo2::decal_mesh;
        use blam_sim::objects::lights_halo2::place::attachment_value;
        use blam_sim::structures::structure_runtime_decals_halo2::{H2DecalPartAt, place_effect_decals};
        use blam_sim::render::render_lens_flares_halo2::OBJECT_FLARE_TIME;
        let mut parts = Vec::new();
        let mut colonies = 0usize;
        for record in &object_records {
            let found = &record.light.effect_decals;
            colonies += found.colonies;
            if found.decals.is_empty() {
                continue;
            }
            let Some(placement) = level.objects.get(record.object).and_then(|o| level.scenario.placements.get(o.placement as usize)) else { continue };
            if !runs_at_rest(source.game, placement) {
                continue;
            }
            for part in &found.decals {
                let names = [part.scale_by.as_str(), part.secondary_by.as_str()];
                let values = record.state.as_ref().and_then(|state| state.values(OBJECT_FLARE_TIME, &names));
                let primary = attachment_value(&part.scale_by, values.as_deref());
                // Its effect runs while its A scale is on (`sub_7D2530`).
                if primary <= 0.0 {
                    continue;
                }
                let secondary = attachment_value(&part.secondary_by, values.as_deref());
                parts.push(H2DecalPartAt { part, transform: record.transform, rows: record.light.rows.as_deref(), scale: [primary, secondary] });
            }
        }
        if colonies > 0 {
            notes.push(format!("effect colonies: {colonies} colony parts make nothing (the `colonies` global is off at load)"));
        }
        if !parts.is_empty() {
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
            let mut warnings = Vec::new();
            let mut definitions = HashMap::new();
            let heads: Vec<blam_sim::tag_files::TagRef> = parts.iter().map(|p| blam_sim::tag_files::TagRef { group: "decal".to_owned(), path: p.part.decal.clone() }).collect();
            blam_sim::structures::structure_runtime_decals_halo2::halo2_decal_definitions_add(&provider, &mut definitions, heads, &mut warnings);
            notes.extend(warnings.into_iter().map(|w| format!("effect decals: {w}")));
            let made = place_effect_decals(level, &definitions, &parts);
            let mut drawn = 0usize;
            for decal in &made {
                let Some(library) = &library else { break };
                let Some(bitmap) = definitions.get(&decal.mesh.definition.path.to_ascii_lowercase()).and_then(|d| d.bitmap.as_ref()) else { continue };
                let texture = bitmap_texture(&tag_source, &bitmap.path, 0, DECAL_SAMPLER);
                let [r, g, b] = decal.mesh.color;
                let Ok(material) = H2DecalMaterial::new(library, decal.mesh.layer, &texture, [r, g, b, 1.0]) else { continue };
                scene_materials.push(MaterialEntry { passes: Arc::new(material.with_window(decal.born, decal.dies)) });
                let id = MaterialId(scene_materials.len() as u32 - 1);
                let mesh = push_mesh(out, DECAL_LAYER, &mut local_mesh, decal_mesh(&decal.mesh, id));
                let instance = Instance {
                    mesh,
                    transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: (decal.mesh.cluster != u16::MAX).then_some((decal.mesh.bsp, decal.mesh.cluster)),
                    tags: DrawableTags::DECAL,
                    pick: PickId::NONE,
                };
                push_instance(out, DECAL_LAYER, instance);
                drawn += 1;
            }
            counts.effect_decals = drawn;
            notes.push(format!("effect decals: {} parts made {} decals, {drawn} drawn", parts.len(), made.len()));
        }
    }
    let decals = first_decal..out.scene.instances.len() as u32;
    timings.step("halo2 decals");

    // Lightmap shadows (G-H2b, `games::halo2::shadows`): the casters, their
    // silhouettes' copies and their receivers, drawn per view by the shadow
    // stages alone (rig-tagged, listed in no cluster bucket).
    let near_fade = bitmap_texture(&tag_source, NEAR_FADE_MASK, 0, LINEAR_CLAMP);
    let shadow_inputs = ShadowInputs { structure: &structure_sources, objects: &object_records, library: library.as_deref(), near_fade };
    let (shadows, shadow_blur) = place_lightmap_shadows(level, source, assembly, out, &mut local_mesh, &mut materials, &mut scene_materials, &shadow_inputs, &mut counts, &mut notes);
    timings.step("halo2 lightmap shadows");

    // Decorators: each placement through its set's passes, in its group's
    // cluster (BSP: the level's first `[inferred: which BSP a group's
    // cluster indexes was not read; the game draws the current BSP's]`).
    let first_decorator = out.scene.instances.len() as u32;
    let mut decorator_cells: HashMap<u16, Vec<u32>> = HashMap::new();
    if let Some(decorators) = &assembly.decorators {
        use crate::decorators::decorators_halo2::H2DecoratorRows;
        use crate::decorators::decorators_halo2::decorator_drawables;
        let rows: H2DecoratorRows = Arc::new(OnceLock::new());
        let built = decorator_drawables(decorators, materials.resolver.reader(), &mut scene_materials, &rows, &mut notes);
        let meshes: Vec<MeshId> = built.meshes.into_iter().map(|desc| push_mesh(out, DECORATOR_LAYER, &mut local_mesh, desc)).collect();
        let mut own = HashMap::new();
        if let Some(bsp) = level.bsps.first().map(|b| b.index) {
            for placed in built.instances {
                let instance = Instance {
                    mesh: meshes[placed.mesh],
                    transform: placed.transform,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: Some((bsp, placed.cluster)),
                    tags: DrawableTags::DECORATOR,
                    pick: PickId::NONE,
                };
                let at = push_instance(out, DECORATOR_LAYER, instance);
                decorator_cells.entry(placed.cell).or_default().push(at);
                if let Some(placement_rows) = placed.rows {
                    own.insert(at, placement_rows);
                }
            }
        }
        let _ = rows.set(own);
        counts.decorator_placements = built.placements;
        counts.decorators_drawn = built.drawn;
        counts.decorator_materials = built.materials;
    }
    let decorators = first_decorator..out.scene.instances.len() as u32;
    counts.decorator_instances = decorators.len();
    timings.step("halo2 decorators");

    // Water: the first active BSP's drawn definition (`render_water` draws
    // the global structure BSP's), its grid one instance.
    let mut water_instance = None;
    // An alpha-only clear to 0 on the screen quad: `render_water`'s (render
    // layer 6 empty) and render layer 17's (`render_layer_begin` table
    // M `0xCC8F34`, row 17: flags 0x10, colour 0).
    let mut alpha_clear: Option<MaterialId> = None;
    match crate::render::render_water_halo2::H2WaterAlphaClear::new() {
        Ok(clear) => {
            scene_materials.push(MaterialEntry { passes: Arc::new(clear) });
            alpha_clear = Some(MaterialId(scene_materials.len() as u32 - 1));
        }
        Err(why) => notes.push(format!("alpha clear: {why}")),
    }
    let mut water_reads_frame_copy = false;
    if let Some(water) = level.bsps.iter().find_map(|b| assembly.bsp(b.index).and_then(|a| a.water.clone())) {
        use crate::decorators::decorators_halo2::H2TranslatedMaterial;
        use crate::decorators::decorators_halo2::TranslatedUse;
        use crate::render::render_water_halo2::water_mesh;
        use crate::render::render_water_halo2::water_pass;
        let path = water.shader.as_ref().map(|s| s.path.clone()).unwrap_or_default();
        let built = water_pass(materials.resolver.reader(), &path).and_then(|built| {
            water_reads_frame_copy = built.pass.textures.iter().any(|unit| matches!(unit.source, crate::render_methods::render_method_submit_dx9::Dx9TextureSource::FrameCopy));
            // The reflection target, and the signed bump as MCC creates it.
            let replace: Vec<(u32, MaterialTexture)> = built.replaced_textures();
            let usage = TranslatedUse::Water { water: Box::new(water.clone()), z_far: H2_Z_FAR, cull: built.cull, named: built.named.clone(), flipbook: built.flipbook.clone() };
            H2TranslatedMaterial::new(&built.pass, entries::WATER, 1, usage, &replace)
        });
        match built {
            Ok(material) => {
                scene_materials.push(MaterialEntry { passes: Arc::new(material) });
                let id = MaterialId(scene_materials.len() as u32 - 1);
                let part = MeshPart { index_start: 0, index_count: 0, material: id, kind: PartKind::Opaque, sort: None };
                let mesh = push_mesh(out, WATER_LAYER, &mut local_mesh, water_mesh(&water, vec![part]));
                let instance = Instance {
                    mesh,
                    transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: None,
                    tags: DrawableTags::WATER,
                    pick: PickId::NONE,
                };
                water_instance = Some(push_instance(out, WATER_LAYER, instance));
                counts.water = 1;
                let edge_blend = assembly.shaders.iter().filter_map(|shader| shader.template.as_ref().map(|t| t.path.clone())).find(|template| crate::render::render_water_halo2::template_has_water_edge_blend(materials.resolver.reader(), template));
                if let Some(template) = edge_blend {
                    notes.push(format!("water: {template} fills render layer 6 (water edge blend), drawn before the water in place of the alpha clear"));
                }
            }
            Err(why) => notes.push(format!("water {path}: {why}")),
        }
    }
    // Render layer 6 (`water edge blend`, drawn before `render_water`): a
    // copy of each cluster whose parts' shaders have that layer, drawing its
    // passes alone (they write the alpha the water's blend reads). Clusters
    // only: the layer's vertex shader has only the world classification.
    let mut water_edge = false;
    if water_instance.is_some() {
        use crate::decorators::decorators_halo2::DecoratorVertex;
        use crate::decorators::decorators_halo2::H2TranslatedMaterial;
        use crate::decorators::decorators_halo2::TranslatedUse;
        use crate::decorators::decorators_halo2::decorator_layout;
        use crate::decorators::decorators_halo2::fade_row;
        use crate::render::render_water_halo2::WATER_EDGE_BLEND;
        use crate::render::render_water_halo2::template_has_water_edge_blend;
        use crate::render::render_water_halo2::water_edge_blend_passes;
        let reader = materials.resolver.reader();
        let mut edge: HashMap<usize, Vec<MaterialId>> = HashMap::new();
        for (index, shader) in assembly.shaders.iter().enumerate() {
            let Some(template) = shader.template.as_ref() else { continue };
            if !template_has_water_edge_blend(reader, &template.path) {
                continue;
            }
            match water_edge_blend_passes(reader, &shader.tag.path) {
                Ok(passes) => {
                    let mut ids = Vec::new();
                    for pass in &passes {
                        // World positions through c0–c3: the decorator bank,
                        // unshifted (a cluster's transform is the identity).
                        let usage = TranslatedUse::Decorator { rigid: false, fade: fade_row(None), rows: Arc::new(OnceLock::new()) };
                        match H2TranslatedMaterial::new(pass, WATER_EDGE_BLEND, 3, usage, &[]) {
                            Ok(material) => {
                                scene_materials.push(MaterialEntry { passes: Arc::new(material) });
                                ids.push(MaterialId(scene_materials.len() as u32 - 1));
                            }
                            Err(why) => notes.push(format!("water edge blend {}: {why}", shader.tag.path)),
                        }
                    }
                    if !ids.is_empty() {
                        edge.insert(index, ids);
                    }
                }
                Err(why) => notes.push(format!("water edge blend {}: {why}", shader.tag.path)),
            }
        }
        let mut edge_meshes: HashMap<(BspIndex, u16), Option<MeshId>> = HashMap::new();
        for i in 0..originals {
            let (bsp, cluster) = match out.origins.get(i) {
                Some(InstanceOrigin::Cluster { bsp, cluster }) => (*bsp, *cluster),
                _ => continue,
            };
            let Some(loaded) = level.bsps.iter().find(|b| b.index == bsp) else { continue };
            let Some(bsp_assembly) = assembly.bsp(bsp) else { continue };
            let draws: Vec<&SectionPartDraw> = bsp_assembly
                .draws
                .iter()
                .filter(|d| d.kind == SectionKind::Cluster(cluster) && d.shader.is_some_and(|s| edge.contains_key(&(s as usize))))
                .collect();
            let Some(first) = draws.first() else { continue };
            let key = (bsp, first.mesh);
            let mesh_id = match edge_meshes.get(&key) {
                Some(id) => *id,
                None => {
                    let built = loaded.geometry.meshes.get(usize::from(first.mesh)).and_then(|mesh| {
                        let mut parts = Vec::new();
                        for draw in &draws {
                            let (Some(part), Some(ids)) = (mesh.parts.get(usize::from(draw.part)), draw.shader.and_then(|s| edge.get(&(s as usize)))) else { continue };
                            for &material in ids {
                                parts.push(MeshPart { index_start: part.index_start, index_count: part.index_count, material, kind: PartKind::Opaque, sort: None });
                            }
                        }
                        if parts.is_empty() {
                            return None;
                        }
                        let p3 = |v: &blam_tags::math::RealVector3d| [v.i, v.j, v.k];
                        let mut bytes = Vec::with_capacity(mesh.vertices.len() * crate::decorators::decorators_halo2::DECORATOR_STRIDE as usize);
                        for v in &mesh.vertices {
                            DecoratorVertex {
                                position: [v.position.x, v.position.y, v.position.z],
                                normal: p3(&v.normal),
                                texcoord: [v.texcoord.x, v.texcoord.y],
                                tangent: p3(&v.tangent),
                                binormal: p3(&v.binormal),
                                ..DecoratorVertex::default()
                            }
                            .write(&mut bytes);
                        }
                        let bounds = Aabb::from_points(mesh.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
                        Some(MeshDesc { layout: decorator_layout(), vertices: Arc::from(bytes), indices: Arc::from(mesh.indices.as_slice()), parts, streams: Vec::new(), bounds })
                    });
                    let id = built.map(|desc| push_mesh(out, WATER_LAYER, &mut local_mesh, desc));
                    edge_meshes.insert(key, id);
                    id
                }
            };
            let Some(mesh) = mesh_id else { continue };
            let original = out.scene.instances[i].clone();
            push_instance(out, WATER_LAYER, Instance { mesh, ..original });
            water_edge = true;
        }
    }
    timings.step("halo2 water");

    // 3. Skies.
    let mut skies = Vec::new();
    for (index, sky) in assembly.fog.skies.iter().enumerate() {
        let Some(sky) = sky else { continue };
        let Some(model) = sky.render_model.as_ref().filter(|m| !m.path.is_empty()) else { continue };
        // `sky_block_postprocess` (M `0x547340`).
        let (scale, movement) = if sky.fixed_in_worldspace {
            (1.0, 0.0)
        } else {
            (if sky.render_model_scale == 0.0 { 0.03 } else { sky.render_model_scale }, if sky.movement_scale == 0.0 { 1.0 } else { sky.movement_scale })
        };
        let placement = H2Placement::Sky { scale, rotation: sky.global_sky_rotation, movement };
        let request = ModelRequest {
            path: &model.path,
            extension: "render_model",
            group: *b"mode",
            variant: None,
            level_use: H2LevelUse::Sky,
            mode: H2LightmapMode::Default,
            placement,
            rest: None,
            vehicle: None,
            per_vertex: None,
        };
        match model_mesh(&tag_source, &source.definitions_root, &request, &mut materials, &mut scene_materials, &mut notes, None) {
            Ok(BuiltModel { desc, parts, .. }) => {
                let mesh = push_mesh(out, SKY_LAYER, &mut local_mesh, desc);
                let instance = Instance {
                    mesh,
                    transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: None,
                    tags: DrawableTags::SKY,
                    pick: PickId::NONE,
                };
                let at = push_instance(out, SKY_LAYER, instance);
                skies.push((index as u16, at));
                counts.skies += 1;
                counts.sky_parts += parts;
            }
            Err(why) => notes.push(format!("sky {}: {why}", model.path)),
        }
    }
    timings.step("halo2 skies (models loaded, passes translated)");

    // 4. The screen quad and H2-X's passes.
    let screens = kit_root
        .filter(|root| root.join("halo2_tag_test.exe").is_file())
        .and(library.as_ref())
        .map(|library| H2LevelScreens::new(library));
    let mut screen_materials = Vec::new();
    match &screens {
        Some(screens) => {
            notes.extend(screens.missing.iter().map(|why| format!("screen pass: {why}")));
            for material in &screens.materials {
                let passes: Arc<dyn MaterialPasses> = material.clone();
                scene_materials.push(MaterialEntry { passes });
                screen_materials.push(MaterialId(scene_materials.len() as u32 - 1));
            }
        }
        None => notes.push("no halo2_tag_test.exe beside the tags folder: no fog, bloom or gamma passes".to_owned()),
    }
    counts.screen_passes = screen_materials.len();
    // Patchy fog: every tag the fog can name (palette entries, skies, the
    // planar fogs' blocks), and the four passes sharing the view's state.
    let patchy = Arc::new(H2PatchyShared::default());
    let mut patchy_definitions: HashMap<String, Arc<PatchyFogDefinition>> = HashMap::new();
    {
        let fog = &assembly.fog;
        let mut tags: Vec<blam_sim::tag_files::TagRef> = fog.palette.iter().filter_map(|entry| entry.patchy.tag.clone()).collect();
        tags.extend(fog.skies.iter().flatten().filter_map(|sky| sky.patchy.as_ref().and_then(|p| p.tag.clone())));
        tags.extend(fog.planar_palette.iter().flatten().filter_map(|planar| planar.patchy.as_ref().and_then(|(p, _)| p.tag.clone())));
        if !tags.is_empty() {
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
            for tag in tags {
                let key = tag.path.to_ascii_lowercase();
                if patchy_definitions.contains_key(&key) {
                    continue;
                }
                match halo2_patchy_fog_load(&provider, &tag) {
                    Ok(definition) => {
                        patchy_definitions.insert(key, Arc::new(definition));
                    }
                    Err(why) => notes.push(why),
                }
            }
            if let Some(library) = &library {
                let (built, missing) = patchy_materials(library, &patchy, &tag_source);
                notes.extend(missing.iter().map(|why| format!("patchy fog pass: {why}")));
                counts.patchy_passes = built.len();
                for material in built {
                    let passes: Arc<dyn MaterialPasses> = material;
                    scene_materials.push(MaterialEntry { passes });
                    screen_materials.push(MaterialId(scene_materials.len() as u32 - 1));
                }
            }
        }
    }
    counts.patchy_definitions = patchy_definitions.len();
    screen_materials.extend(alpha_clear);
    let quad = push_mesh(out, SCREEN_LAYER, &mut local_mesh, screen_quad(&screen_materials));
    let screen = push_instance(out, SCREEN_LAYER, screen_instance(quad));
    timings.step("halo2 screen passes");

    for (why, count) in &materials.failures {
        notes.push(format!("{count} level passes left out: {why}"));
    }
    counts.materials = scene_materials.len();
    counts.bloom_parts = materials.bloom_parts;
    out.scene.materials = scene_materials;

    // Effect scenery (W11): every created object's attached effects that
    // start at rest (Halo 2 has no effect scenery group: scenery carries
    // them), run to the still, each part in its object's cluster. No depth
    // copy in Halo 2's frame: no soft fade. Frame distortion
    // (`effect_shader_alphablend_distortion`, W3) reads the frame copy the
    // level frame makes before the particles ([`FRAME_COPY_TARGET`],
    // `H2LevelOptions::particles`).
    let (effects, effect_counts, effect_feeds, effect_clusters, expensive_effects) = {
        use crate::effects::effects::EffectsLayer;
        use blam_sim::effects::effect_scenery::EffectSceneryLoader;
        use crate::effects::effect_scenery_halo1::name_layer_origins;
        use blam_sim::effects::effect_scenery::object_cluster;
        use crate::effects::effect_scenery_halo1::place_in_cluster;
        use blam_sim::game::game_time::STILL_TIME;
        use crate::effects::particle_system::default_probe_lighting;
        use crate::render_methods::render_method_submit_halo2::FRAME_COPY_TARGET;
        // H2-FX-AUDIT: colliders that `collide with media` meet the planar
        // fog planes whose fog names a global material (`H2Media`).
        let media = {
            use blam_sim::effects::effect_scenery_halo2::h2_media_planes;
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
            let materials: Vec<String> = provider
                .read_tag("globals", "globals\\globals")
                .ok()
                .map(|tag| blam_sim::tag_files::tag_fields::elements(tag.root(), "materials").iter().filter_map(|m| m.read_string_id("name")).collect())
                .unwrap_or_default();
            h2_media_planes(&assembly.fog, |path| {
                provider
                    .read_tag("planar_fog", path)
                    .ok()
                    .and_then(|tag| tag.root().read_string_id("global material name"))
                    .is_some_and(|name| !name.is_empty() && materials.contains(&name))
            })
        };
        notes.push(format!("effect scenery: {} media planes", media.planes.len()));
        let wind = h2_level_wind(level, source, &mut notes);
        // Placed objects for colliders that `collide with scenery`,
        // `vehicles` or `bipeds` (`next::effects::object_collision`).
        let objects = blam_sim::physics::collision_models::ObjectCollision::build(level, &tag_source, source.game);
        notes.push(format!("effect scenery: {} object collision BSPs placed", objects.len()));
        notes.extend(objects.notes.iter().take(8).map(|n| format!("object collision: {n}")));
        let mut loader = EffectSceneryLoader::new(&tag_source, source.game).with_h2_media(Arc::new(media)).with_object_collision(Arc::new(objects));
        if let Some(wind) = wind {
            loader = loader.with_h2_wind(Arc::new(wind));
        }
        let mut sets = loader.sets(level, STILL_TIME, None);
        notes.extend(loader.notes.iter().map(|n| format!("effect scenery: {n}")));
        let clusters: Vec<Option<(u8, u16)>> = sets.iter().map(|set| object_cluster(level, set.object)).collect();
        for set in &mut sets {
            set.lighting = default_probe_lighting();
            // H2-FX-AUDIT: the object's radiosity sample lights its lit
            // particles (`sub_7D2390`).
            if let Some(light) = set.object.and_then(|o| assembly.object_lights.get(o as usize)) {
                set.h2_radiosity = [light.radiosity.lightmap, light.radiosity.diffuse];
            }
        }
        let (first_instance, first_mesh) = (out.scene.instances.len() as u32, out.scene.meshes.len() as u32);
        let view = starting_camera(&out.scene).view([1280, 720]);
        // H2-FX-AUDIT: a system with `expensive visibility` is drawn
        // wherever the view sees it (`sub_815E80` → `sub_8B06F0`, the view's
        // frustum), not by its cluster: no cluster, added to each view's set.
        let expensive: Vec<Vec<bool>> = sets.iter().map(|set| set.systems().iter().map(|system| system.expensive_visibility()).collect()).collect();
        let layer = EffectsLayer::attach_reading(sets, &mut out.scene, &view, None, Some(FRAME_COPY_TARGET));
        let mut expensive_effects = Vec::new();
        for (set, cluster) in clusters.iter().enumerate() {
            for (&instance, &system) in layer.instances_of(set).iter().zip(layer.systems_of(set)) {
                if expensive.get(set).and_then(|flags| flags.get(system)).copied().unwrap_or(false) {
                    expensive_effects.push(instance);
                } else {
                    place_in_cluster(&mut out.scene, &[instance], *cluster);
                }
            }
        }
        let effects = first_instance..out.scene.instances.len() as u32;
        name_layer_origins(out, EFFECT_LAYER, effects.clone(), first_mesh);
        notes.extend(layer.notes.iter().map(|n| format!("effect scenery: {n}")));
        notes.push(format!("effect scenery: {:?}", layer.counts));
        (effects, layer.counts, layer.feeds, clusters, expensive_effects)
    };
    timings.step("halo2 effect scenery");

    // Objects' light volumes and liquids (H2-FX-AUDIT,
    // `games::halo2::level_volumes`): drawn with the particles, from each
    // object the game creates at load.
    let sprites = {
        use crate::effects::effect_scenery_halo1::name_layer_origins;
        use blam_sim::effects::effect_scenery::object_cluster;
        use blam_sim::effects::effect_scenery::runs_at_rest;
        use crate::effects::light_volumes_halo2::Halo2LevelSprites;
        use crate::effects::light_volumes_halo2::LevelSpriteSource;
        use blam_sim::render::render_lens_flares_halo2::OBJECT_FLARE_TIME;
        let mut sources = Vec::new();
        for record in &object_records {
            let (volumes, liquids, antennas) = (&record.light.volumes, &record.light.liquids, &record.light.antennas);
            let Some(placement) = level.objects.get(record.object).and_then(|o| level.scenario.placements.get(o.placement as usize)) else { continue };
            if (volumes.is_empty() && liquids.is_empty() && antennas.is_empty()) || !runs_at_rest(source.game, placement) {
                continue;
            }
            let names: Vec<&str> = volumes.iter().flat_map(|v| v.input_names()).chain(liquids.iter().map(|l| l.scale_name())).filter(|n| !n.is_empty()).collect();
            let values = record.state.as_ref().and_then(|state| state.values(OBJECT_FLARE_TIME, &names));
            let change_colors = record.state.as_ref().map_or([[1.0; 3]; 4], |state| state.change_colors(values.as_deref()));
            let at = Arc::new(LevelSpriteSource {
                to_world: record.transform,
                values,
                change_colors,
                rows: record.light.rows.clone(),
                time: OBJECT_FLARE_TIME,
                cluster: object_cluster(level, Some(record.object as u32)),
            });
            sources.push((at, volumes.clone(), liquids.clone(), antennas.clone()));
        }
        let (first_instance, first_mesh) = (out.scene.instances.len() as u32, out.scene.meshes.len() as u32);
        let sprites = Halo2LevelSprites::attach(sources, &mut out.scene);
        name_layer_origins(out, EFFECT_LAYER, first_instance..out.scene.instances.len() as u32, first_mesh);
        if let Some(sprites) = &sprites {
            notes.push(format!("object sprites: {} light volumes, {} liquid arcs, {} antennas", sprites.volumes, sprites.liquids, sprites.antennas));
        }
        sprites
    };
    // H2-FX-AUDIT: the particles and the objects' sprites are nodes of the
    // one transparent list (`sub_815E80` → `sub_B2DBA0`, `sub_8E0190`): their
    // materials answer the transparent stage's entry, writing its one target.
    {
        use crate::render::render_transparents::SortedEntry;
        use crate::render::render_transparents::sort_effects;
        let entry = SortedEntry { sorted: crate::render::views::render_player_view_halo2::transparent_entry(), own: crate::effects::particle_emitter::PARTICLE_ENTRY };
        sort_effects(&mut out.scene, effects.start, entry, 1, |_, tags| tags.intersects(DrawableTags::PARTICLES));
    }

    // Weather (W9b): every palette entry a cluster names, its tag's particle
    // systems each a material over the kit's weather blobs and a
    // placeholder instance the `h2 weather` stage draws alone.
    let weather_shared = Arc::new(crate::render::render_weather_halo2::H2WeatherShared::default());
    let mut weather = Vec::new();
    let mut weather_plates = Vec::new();
    let mut cluster_weather: HashMap<(BspIndex, u16), usize> = HashMap::new();
    {
        use blam_sim::render::render_weather_halo2::{halo2_cluster_weather, halo2_weather_system_load, weather_field};
        use crate::render::screen_postprocess_halo2::H2_SCREEN;
        use crate::render::render_weather_halo2::H2WeatherMaterial;
        let mut palette: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for b in &level.bsps {
            for c in 0..b.structure.clusters.len() as u16 {
                let entry = halo2_cluster_weather(level, b.index, c).filter(|&i| level.scenario.weather_palette.get(i).is_some_and(|r| !r.path.is_empty()));
                if let Some(entry) = entry {
                    cluster_weather.insert((b.index, c), entry);
                    palette.insert(entry);
                }
            }
        }
        counts.weather_entries = palette.len();
        if !palette.is_empty() {
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
            for entry in palette {
                let reference = &level.scenario.weather_palette[entry];
                let system = match halo2_weather_system_load(&provider, reference) {
                    Ok(system) => system,
                    Err(why) => {
                        notes.push(why);
                        continue;
                    }
                };
                let Some(library) = &library else {
                    notes.push("weather: no kit executables, no weather blobs".to_owned());
                    break;
                };
                // The background plates (G-H2): one screen quad each, drawn
                // by the plates' stage alone.
                for (k, plate) in system.background_plates.iter().enumerate() {
                    use crate::render::render_weather_halo2::H2WeatherPlate;
                    match H2WeatherPlate::new(library, &tag_source, entry, plate.clone(), Arc::clone(&weather_shared)) {
                        Ok(built) => {
                            let passes: Arc<dyn MaterialPasses> = built.material.clone();
                            out.scene.materials.push(MaterialEntry { passes });
                            let id = MaterialId(out.scene.materials.len() as u32 - 1);
                            let mesh = push_mesh(out, WEATHER_LAYER, &mut local_mesh, screen_quad(&[id]));
                            let instance = push_instance(out, WEATHER_LAYER, screen_instance(mesh));
                            weather_plates.push((built, instance));
                            counts.weather_plates += 1;
                        }
                        Err(why) => notes.push(format!("weather {} plate {k}: {why}", reference.path)),
                    }
                }
                for (k, particles) in system.systems.iter().enumerate() {
                    let field: Arc<[_]> = Arc::from(weather_field(&system, particles, 0x5EED_0000 ^ ((entry as u32) << 8) ^ (k as u32)));
                    match H2WeatherMaterial::new(library, &tag_source, entry, particles.clone(), field, system.fade_radius, Arc::clone(&weather_shared)) {
                        Ok(material) => {
                            let capacity = material.capacity();
                            out.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
                            let id = MaterialId(out.scene.materials.len() as u32 - 1);
                            let mut mesh = crate::effects::effects::placeholder_mesh(capacity, id, [0.0; 3], Aabb { min: [-1.0e6; 3], max: [1.0e6; 3] });
                            for part in &mut mesh.parts {
                                part.kind = PartKind::Opaque;
                                part.sort = None;
                            }
                            let mesh = push_mesh(out, WEATHER_LAYER, &mut local_mesh, mesh);
                            let instance = Instance {
                                mesh,
                                transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                                lighting: InstanceLighting::None,
                                cubemap: None,
                                fade: FadeRange::default(),
                                cluster: None,
                                tags: H2_SCREEN,
                                pick: PickId::NONE,
                            };
                            weather.push((entry, push_instance(out, WEATHER_LAYER, instance)));
                            counts.weather_systems += 1;
                        }
                        Err(why) => notes.push(format!("weather {} system {k}: {why}", reference.path)),
                    }
                }
            }
        }
    }
    timings.step("halo2 weather");

    // Lens flares (W9c): each scenario sky's lights with a flare, one
    // material and placeholder instance per reflection (each sprite sets its
    // own pixel constants), drawn by the `h2 lens flares` stage for the
    // view's sky.
    let mut lens_flares: Vec<(u16, u32)> = Vec::new();
    let mut light_flares: Vec<(usize, u32)> = Vec::new();
    let mut object_flare_sources: Vec<H2ObjectFlare> = Vec::new();
    let mut object_flare_instances: Vec<(usize, u32)> = Vec::new();
    // Each sky light whose flare is a sun (H2-SUN): sky, light, rotation.
    let mut suns: Vec<(u16, blam_sim::render::render_lens_flares_halo2::SkyLensFlare, f32)> = Vec::new();
    {
        use blam_sim::render::render_lens_flares_halo2::{LensFlareDefinition, halo2_lens_flare_load, read_sky_lens_flares};
        use crate::render::render_lens_flares_halo2::H2LensFlareMaterial;
        use crate::render::render_lens_flares_halo2::SPRITE_CORNERS;
        use crate::render::screen_postprocess_halo2::H2_SCREEN;
        // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
        let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
        let mut definitions: HashMap<String, Option<Arc<LensFlareDefinition>>> = HashMap::new();
        // One reflection's material, its placeholder sprite mesh (the
        // stage sets the corners) and its instance, for a sky's flare and a
        // light's alike.
        fn flare_instance(out: &mut LevelScene, local_mesh: &mut u16, material: H2LensFlareMaterial) -> u32 {
            out.scene.materials.push(MaterialEntry { passes: Arc::new(material) });
            let id = MaterialId(out.scene.materials.len() as u32 - 1);
            let mut mesh = crate::effects::effects::placeholder_mesh(SPRITE_CORNERS as u32, id, [0.0; 3], Aabb { min: [-1.0e6; 3], max: [1.0e6; 3] });
            for part in &mut mesh.parts {
                part.kind = PartKind::Opaque;
                part.sort = None;
            }
            let mesh = push_mesh(out, LENS_FLARE_LAYER, local_mesh, mesh);
            let instance = Instance {
                mesh,
                transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags: H2_SCREEN,
                pick: PickId::NONE,
            };
            push_instance(out, LENS_FLARE_LAYER, instance)
        }
        for (index, sky) in assembly.fog.skies.iter().enumerate() {
            let Some(sky) = sky else { continue };
            let flares = match provider.read_tag("sky", &sky.tag.path) {
                Ok(tag) => read_sky_lens_flares(&tag.root()),
                Err(why) => {
                    notes.push(format!("lens flares: sky {}: {why}", sky.tag.path));
                    continue;
                }
            };
            counts.lens_flare_lights += flares.len();
            for flare in flares {
                let key = flare.flare.path.to_ascii_lowercase();
                let definition = definitions
                    .entry(key)
                    .or_insert_with(|| match halo2_lens_flare_load(&provider, &flare.flare) {
                        Ok(d) => Some(Arc::new(d)),
                        Err(why) => {
                            notes.push(why);
                            None
                        }
                    })
                    .clone();
                let Some(definition) = definition else { continue };
                if definition.flags & blam_sim::render::render_lens_flares_halo2::flare_flags::SUN != 0 {
                    suns.push((index as u16, flare.clone(), sky.global_sky_rotation));
                }
                let Some(library) = &library else {
                    notes.push("lens flares: no kit executables, no lens flare blob".to_owned());
                    break;
                };
                for reflection in 0..definition.reflections.len() {
                    match H2LensFlareMaterial::new(library, &tag_source, flare.clone(), sky.global_sky_rotation, Arc::clone(&definition), reflection) {
                        Ok(material) => {
                            lens_flares.push((index as u16, flare_instance(out, &mut local_mesh, material)));
                            counts.lens_flare_reflections += 1;
                        }
                        Err(why) => notes.push(format!("lens flare: {why}")),
                    }
                }
            }
        }
        // The scenario's lights with a flare (`light_submit_lens_flares`,
        // M 0x8EC8C0), fixed in the world, drawn whatever sky the view's
        // fog draws (G-FL).
        let mut warnings = Vec::new();
        let scenario_lights = blam_sim::render::render_lens_flares_halo2::scenario_light_lens_flares(level, &provider, &mut warnings);
        notes.extend(warnings.into_iter().take(8).map(|w| format!("lens flares: {w}")));
        counts.lens_flare_lights += scenario_lights.len();
        counts.lens_flare_scenario_lights = scenario_lights.len();
        for light in scenario_lights {
            let key = light.submit.flare.path.to_ascii_lowercase();
            let definition = definitions
                .entry(key)
                .or_insert_with(|| match halo2_lens_flare_load(&provider, &light.submit.flare) {
                    Ok(d) => Some(Arc::new(d)),
                    Err(why) => {
                        notes.push(why);
                        None
                    }
                })
                .clone();
            let Some(definition) = definition else { continue };
            let Some(library) = &library else {
                notes.push("lens flares: no kit executables, no lens flare blob".to_owned());
                break;
            };
            for reflection in 0..definition.reflections.len() {
                match H2LensFlareMaterial::new_light(library, &tag_source, light.submit.clone(), Arc::clone(&definition), reflection) {
                    Ok(material) => {
                        let at = flare_instance(out, &mut local_mesh, material);
                        lens_flares.push((LIGHT_FLARE, at));
                        light_flares.push((light.light, at));
                        counts.lens_flare_reflections += 1;
                        counts.lens_flare_light_reflections += 1;
                    }
                    Err(why) => notes.push(format!("lens flare: {why}")),
                }
            }
        }
        // Objects' flares at rest (G-H2d, `render_lens_flares_halo2::object_flares`): their
        // `lens_flare` attachments (`render_submit.cpp` S 0x8208A0), their
        // lights' (`light_submit_lens_flares` S 0x9F7E00) and their effects'
        // `lens_flare` parts, at the rest pose's markers; fixed in the world.
        if let Some(library) = &library {
            for record in &object_records {
                for flare in object_flares(record.object, &record.light.flares, record.light.rows.as_deref(), &record.transform, record.state.as_deref()) {
                    let definition = definitions
                        .entry(flare.submit.flare.path.to_ascii_lowercase())
                        .or_insert_with(|| match halo2_lens_flare_load(&provider, &flare.submit.flare) {
                            Ok(d) => Some(Arc::new(d)),
                            Err(why) => {
                                notes.push(format!("object flares: {why}"));
                                None
                            }
                        })
                        .clone();
                    let Some(definition) = definition else { continue };
                    let source = object_flare_sources.len();
                    for reflection in 0..definition.reflections.len() {
                        match H2LensFlareMaterial::new_light(library, &tag_source, flare.submit.clone(), Arc::clone(&definition), reflection) {
                            Ok(material) => {
                                let at = flare_instance(out, &mut local_mesh, material);
                                lens_flares.push((LIGHT_FLARE, at));
                                object_flare_instances.push((source, at));
                                counts.lens_flare_reflections += 1;
                                counts.lens_flare_object_reflections += 1;
                            }
                            Err(why) => notes.push(format!("object flare: {why}")),
                        }
                    }
                    counts.lens_flare_objects += 1;
                    object_flare_sources.push(flare);
                }
            }
        }
    }
    // The suns' glow (H2-SUN, `suns_draw`): one material, a square and a
    // sixteen-quad halo instance per sun light.
    let sun_glow = {
        use crate::render::render_sun_glow_halo2::GLOW_BITMAP;
        use crate::render::render_sun_glow_halo2::H2SunGlow;
        use crate::render::render_sun_glow_halo2::H2SunSource;
        use crate::render::render_sun_glow_halo2::sun_glow_parts;
        use crate::render::screen_postprocess_halo2::H2_SCREEN;
        if suns.is_empty() {
            H2SunGlow::default()
        } else {
            let material = MaterialId(out.scene.materials.len() as u32);
            let first = out.scene.instances.len() as u32;
            let sources: Vec<H2SunSource> = suns
                .into_iter()
                .enumerate()
                .map(|(k, (sky, light, rotation))| H2SunSource { sky, light, rotation, square: first + 2 * k as u32, halo: first + 2 * k as u32 + 1 })
                .collect();
            let count = sources.len();
            let glow = bitmap_texture(&tag_source, GLOW_BITMAP, 0, LINEAR_CLAMP);
            let parts = sun_glow_parts(sources, H2_Z_FAR, glow, material);
            out.scene.materials.push(MaterialEntry { passes: Arc::new(parts.material) });
            let square_mesh = push_mesh(out, LENS_FLARE_LAYER, &mut local_mesh, parts.square_mesh);
            let halo_mesh = push_mesh(out, LENS_FLARE_LAYER, &mut local_mesh, parts.halo_mesh);
            for _ in 0..count {
                for mesh in [square_mesh, halo_mesh] {
                    let instance = Instance {
                        mesh,
                        transform: blam_sim::math::bounds::IDENTITY_TRANSFORM,
                        lighting: InstanceLighting::None,
                        cubemap: None,
                        fade: FadeRange::default(),
                        cluster: None,
                        tags: H2_SCREEN,
                        pick: PickId::NONE,
                    };
                    push_instance(out, LENS_FLARE_LAYER, instance);
                }
            }
            H2SunGlow { table: Some(parts.table) }
        }
    };
    counts.materials = out.scene.materials.len();
    timings.step("halo2 lens flares");
    *instances.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::new(data);
    let default_inputs = H2FrameInputs { view: starting_camera(&out.scene).view([1280, 720]), camera: None, all_clusters: true };
    Halo2Part {
        fog: assembly.fog.clone(),
        screens,
        screen_instance: screen,
        skies,
        structure,
        objects,
        posed_objects,
        decals,
        decal_sources,
        decorators,
        water: water_instance,
        water_alpha_clear: alpha_clear.is_some(),
        water_edge,
        water_reads_frame_copy,
        patchy,
        patchy_definitions,
        selfibloomination: counts.bloom_parts > 0,
        effects,
        effect_counts,
        effect_feeds,
        effect_clusters,
        expensive_effects,
        weather,
        cluster_weather,
        weather_shared,
        weather_plates,
        sprites,
        portals: Arc::new(level.portals.clone()),
        lens_flares,
        light_flares,
        object_flare_sources,
        object_flares: object_flare_instances,
        sun_glow,
        lights,
        light_receivers,
        receivers,
        shadows,
        shadow_blur,
        water_definition: level.bsps.iter().find_map(|b| assembly.bsp(b.index).and_then(|a| a.water.clone())).filter(|_| water_instance.is_some()),
        decorator_octree: assembly.decorators.clone().filter(|_| !decorator_cells.is_empty()),
        decorator_cells,
        structure_clusters,
        object_clusters,
        fog_view,
        fog_materials,
        instances,
        z_target: z_target_stage(FLYING_CAMERA_NEAR, H2_Z_FAR, FLYING_CAMERA_NEAR),
        inputs: Mutex::new(None),
        default_inputs,
        last: Mutex::new(None),
        counts,
        notes,
        layers: LAYERS.to_vec(),
        timings: timings.done(),
    }
}

/// The lightmap tag's `bitmap group` of `bsp`, when it is Halo 2's.
pub fn lightmap_bitmap(bsp: &blam_sim::scenario::scenario_zone_state::LoadedBsp) -> Option<String> {
    match &bsp.lightmap.as_ref()?.kind {
        LightmapKind::Halo2 { bitmaps, .. } if !bitmaps.path.is_empty() => Some(bitmaps.path.clone()),
        _ => None,
    }
}

/// One section's mesh: its vertices (with its bucket's when it is a
/// per-vertex instance) and a part per pass of each drawn part's shader.
#[allow(clippy::too_many_arguments)]
pub fn structure_mesh(
    loaded: &blam_sim::scenario::scenario_zone_state::LoadedBsp,
    assembly: &Halo2LevelAssembly,
    draws: &[&SectionPartDraw],
    mode: H2LightmapMode,
    materials: &mut Materials,
    scene_materials: &mut Vec<MaterialEntry>,
    counts: &mut Halo2Counts,
    notes: &mut Vec<String>,
) -> Option<MeshDesc> {
    let first = draws.first()?;
    let mesh = loaded.geometry.meshes.get(usize::from(first.mesh))?;
    let bucket = first.bucket.filter(|_| mode == H2LightmapMode::PerVertex).and_then(|(index, offset)| {
        let block = loaded.lightmap.as_ref()?.per_vertex.get(usize::from(index))?;
        Some((block, usize::from(offset)))
    });
    let mut parts = Vec::new();
    for draw in draws {
        let Some(shader) = draw.shader.and_then(|s| assembly.shaders.get(s as usize)) else { continue };
        let Some(part) = mesh.parts.get(usize::from(draw.part)) else { continue };
        let request = PartRequest {
            path: &shader.tag.path,
            level_use: H2LevelUse::Structure,
            mode,
            placement: H2Placement::Instance,
            index_start: part.index_start,
            index_count: part.index_count,
            sort: part.sort.map(|s| SortPoint { position: [s.position.x, s.position.y, s.position.z], farther: 0.0, plane: None }),
            prt: false,
            hologram: false,
        };
        for (mesh_part, lightmap) in materials.parts(scene_materials, &request, notes) {
            counts.parts_by_mode[mode_index(mode)] += 1;
            counts.lightmap_parts += usize::from(lightmap);
            parts.push(mesh_part);
        }
        // Layer 16: a section drawn on list 0 (a shader with an opaque
        // layer) gets the planar fog pass over its parts; which
        // implementation draws is the view's (`Halo2Part::frame`).
        if shader.opaque_layers() {
            for material in materials.fog.into_iter().flatten() {
                parts.push(MeshPart { index_start: part.index_start, index_count: part.index_count, material, kind: PartKind::Opaque, sort: None });
                counts.fog_parts += 1;
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    let bounds = Aabb::from_points(mesh.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
    Some(MeshDesc {
        layout: h2_level_layout(),
        vertices: Arc::from(structure_vertex_bytes(mesh, bucket)),
        indices: Arc::from(mesh.indices.as_slice()),
        parts,
        streams: Vec::new(),
        bounds,
    })
}

/// The level's winds (H2-FX-AUDIT, `h2::wind`): each weather palette entry's
/// `wind` tag, `wind direction` and `wind magnitude`, in the order
/// `ScenarioModel::weather_palette` merges them (the scenario's block unless a
/// cluster data resource owns it, then each such resource's), and each
/// cluster's entry. None when nothing has a wind, or when the entries read do
/// not line up with the merged palette (noted).
pub fn h2_level_wind(level: &Level, source: &LevelSource, notes: &mut Vec<String>) -> Option<blam_sim::effects::effect_scenery_halo2::H2LevelWind> {
    use blam_sim::render::render_weather_halo2::halo2_cluster_weather;
    use blam_sim::scenario::wind_halo2::H2Wind;
    use blam_sim::scenario::wind_halo2::WindDefinition;
    use blam_sim::scenario::wind_halo2::WindEntry;
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
    let scenario = provider.read_tag("scenario", &level.scenario.path).ok()?;
    let mut merges = blam_sim::scenario::scenario::MergeLog::default();
    let resources = blam_sim::scenario::scenario_resources::load_resources(&provider, scenario.root(), &mut merges);
    let cluster_data: Vec<_> = resources.iter().filter(|r| r.kind.group == "scenario_cluster_data_resource").collect();
    let mut blocks = Vec::new();
    if cluster_data.iter().all(|r| r.per_bsp) {
        blocks.extend(blam_sim::tag_files::tag_fields::elements(scenario.root(), "weather palette"));
    }
    for r in &cluster_data {
        blocks.extend(blam_sim::tag_files::tag_fields::elements(r.tag.root(), "weather palette"));
    }
    if blocks.len() != level.scenario.weather_palette.len() {
        notes.push(format!("wind: {} weather palette entries read, the level merged {}; no wind", blocks.len(), level.scenario.weather_palette.len()));
        return None;
    }
    let mut definitions: HashMap<String, Option<WindDefinition>> = HashMap::new();
    let entries: Vec<Option<WindEntry>> = blocks
        .iter()
        .map(|entry| {
            let path = entry.read_tag_ref_path("wind").filter(|p| !p.is_empty())?;
            let definition = (*definitions
                .entry(path.to_ascii_lowercase())
                .or_insert_with(|| {
                    let tag = provider.read_tag("wind", &path).ok()?;
                    let root = tag.root();
                    let bounds = root.read_real_bounds("velocity");
                    let area = root.read_euler2d("variation area");
                    Some(WindDefinition {
                        velocity: [bounds.lower, bounds.upper],
                        variation: [area.yaw, area.pitch],
                        local_weight: root.read_real("local variation weight").unwrap_or(0.0),
                        local_rate: root.read_real("local variation rate").unwrap_or(0.0),
                        damping: root.read_real("damping").unwrap_or(0.0),
                    })
                }))?;
            let direction = entry.read_vec3("wind direction");
            Some(WindEntry { definition, direction: [direction.i, direction.j, direction.k], magnitude: entry.read_real("wind magnitude").unwrap_or(0.0) })
        })
        .collect();
    let mut clusters = HashMap::new();
    for b in &level.bsps {
        for c in 0..b.structure.clusters.len() as u16 {
            if let Some(entry) = halo2_cluster_weather(level, b.index, c).filter(|&i| entries.get(i).is_some_and(Option::is_some)) {
                clusters.insert((b.index, c), entry);
            }
        }
    }
    let wind = H2Wind::new(entries, 0x57_1D_00_00 ^ level.scenario.path.len() as u32);
    if !wind.any() || clusters.is_empty() {
        return None;
    }
    notes.push(format!("wind: {} clusters blown", clusters.len()));
    Some(blam_sim::effects::effect_scenery_halo2::H2LevelWind { wind, clusters })
}

/// The level's dynamic lights (W9d, `games::halo2::dynamic_lights`): the
/// scenario's light volumes (`light_new_from_scenario`, value 1; none for
/// a placement whose `lightmap type` is `lightmaps only`) and each
/// drawn object's `light` attachments (`sub_8EB720`, valued by the
/// attachment's function at rest, at its marker in the model's rest
/// pose), kept when they draw (`sub_6BBFE0`: on, not first-person only, in a
/// cluster) and are spheres (frustum lights are counted and left out).
/// `no illumination` lights draw nothing `[inferred: the flag's own text;
/// a flare still creates the datum]`.
pub fn place_dynamic_lights(level: &Level, source: &LevelSource, records: &[H2ObjectRecord], counts: &mut Halo2Counts, notes: &mut Vec<String>) -> Vec<H2DynamicLight> {
    use blam_sim::objects::object_attachments_halo2::{
        Halo2LightDefinition, Halo2LightSource, Halo2LightType, halo2_light_load, halo2_object_attachments, halo2_scenario_lights, light_flags,
    };
    use blam_sim::tag_files::{BackendTags, TagRef};
    use blam_sim::objects::lights_halo2::attachment_marker;
    use blam_sim::objects::lights_halo2::place::attachment_value;
    use blam_sim::math::bounds::normalize;
    use blam_sim::math::bounds::transform_point;
    use blam_sim::math::bounds::transform_vector;
    if level.scenario.light_volumes.is_empty() && records.is_empty() {
        return Vec::new();
    }
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
    let mut warnings = Vec::new();
    let mut known: HashMap<String, Option<Arc<Halo2LightDefinition>>> = HashMap::new();
    /// `tag`'s definition, read once.
    fn definition_of(
        known: &mut HashMap<String, Option<Arc<Halo2LightDefinition>>>,
        tag: &TagRef,
        provider: &BackendTags,
        warnings: &mut Vec<String>,
    ) -> Option<Arc<Halo2LightDefinition>> {
        known.entry(tag.path.to_ascii_lowercase()).or_insert_with(|| halo2_light_load(provider, tag, warnings).map(Arc::new)).clone()
    }
    let draws = |d: &Halo2LightDefinition| !d.has(light_flags::NO_ILLUMINATION) && !d.has(light_flags::ONLY_FIRST_PERSON);
    let mut out = Vec::new();
    for placed in halo2_scenario_lights(level) {
        let Some(definition) = definition_of(&mut known, &placed.tag, &provider, &mut warnings) else { continue };
        if !definition.scenario_light_created(placed.lightmaps_only) || !draws(&definition) {
            continue;
        }
        if definition.kind != Halo2LightType::Sphere {
            counts.frustum_lights += 1;
            continue;
        }
        let Some(shine) = definition.shine(1.0) else { continue };
        let Some(cluster) = level.collision.cluster_at(level.active, point3d(placed.position)) else {
            counts.lights_outside += 1;
            continue;
        };
        out.push(H2DynamicLight {
            source: Halo2LightSource::Scenario(placed.index),
            definition,
            position: placed.position,
            forward: placed.forward,
            value: 1.0,
            shine,
            cluster: (cluster.bsp, cluster.cluster),
            effect: None,
        });
    }
    let attachments = if records.is_empty() { Vec::new() } else { halo2_object_attachments(level, &provider, &mut warnings) };
    for record in records {
        let Some(list) = attachments.get(record.object) else { continue };
        for (index, attachment) in list.iter().enumerate() {
            if attachment.tag.group != "light" {
                continue;
            }
            let Some(definition) = definition_of(&mut known, &attachment.tag, &provider, &mut warnings) else { continue };
            if definition.object_light_created() != Some(true) || !draws(&definition) {
                continue;
            }
            if definition.kind != Halo2LightType::Sphere {
                counts.frustum_lights += 1;
                continue;
            }
            let Some((at, axis)) = attachment_marker(&record.light.markers, &attachment.marker) else { continue };
            let name = attachment.primary_scale.as_deref();
            let values = match (&record.state, name) {
                (Some(state), Some(name)) => state.values(0.0, &[name]),
                _ => None,
            };
            let value = attachment_value(name.unwrap_or(""), values.as_deref());
            let Some(shine) = definition.shine(value) else {
                counts.lights_out += 1;
                continue;
            };
            let position = transform_point(&record.transform, at);
            let Some(cluster) = level.collision.cluster_at(level.active, point3d(position)) else {
                counts.lights_outside += 1;
                continue;
            };
            out.push(H2DynamicLight {
                source: Halo2LightSource::Object { object: record.object, attachment: index },
                definition,
                position,
                forward: normalize(transform_vector(&record.transform, axis)),
                value,
                shine,
                cluster: (cluster.bsp, cluster.cluster),
                effect: None,
            });
        }
    }
    // The lights the started effects' `light` parts make (H2-FX-AUDIT,
    // `dynamic_lights::H2LevelEffectLight`): on objects whose effects run at
    // rest, lit per draw at the level's clock; each kept at the largest
    // sphere it reaches, which picks its receivers.
    let mut effect_lights = 0usize;
    for record in records {
        use blam_sim::effects::effect_scenery::runs_at_rest;
        use blam_sim::objects::lights_halo2::H2LevelEffectLight;
        use blam_sim::render::render_lens_flares_halo2::OBJECT_FLARE_TIME;
        if record.light.effect_lights.is_empty() {
            continue;
        }
        let Some(placement) = level.objects.get(record.object).and_then(|o| level.scenario.placements.get(o.placement as usize)) else { continue };
        if !runs_at_rest(source.game, placement) {
            continue;
        }
        for (index, point) in record.light.effect_lights.iter().enumerate() {
            let tag = TagRef { group: "light".to_owned(), path: point.path().to_owned() };
            let Some(definition) = definition_of(&mut known, &tag, &provider, &mut warnings) else { continue };
            if !draws(&definition) {
                continue;
            }
            if definition.kind != Halo2LightType::Sphere {
                counts.frustum_lights += 1;
                continue;
            }
            let radius = point.largest_radius();
            if radius <= 0.0001 {
                continue;
            }
            let names = [point.scale_name()];
            let values = record.state.as_ref().and_then(|state| state.values(OBJECT_FLARE_TIME, &names));
            let effect = Arc::new(H2LevelEffectLight { point: point.clone(), values, rows: record.light.rows.clone(), transform: record.transform });
            let position = transform_point(&record.transform, point.posed_position(record.light.rows.as_deref()));
            let Some(cluster) = level.collision.cluster_at(level.active, point3d(position)) else {
                counts.lights_outside += 1;
                continue;
            };
            let shine = blam_sim::objects::object_attachments_halo2::Halo2LightShine { diffuse: [0.0; 3], specular: [0.0; 3], brightness: 0.0, size: 1.0, radius };
            out.push(H2DynamicLight {
                source: Halo2LightSource::Effect { object: record.object, light: index, attached: point.attached() },
                definition,
                position,
                forward: [1.0, 0.0, 0.0],
                value: 0.0,
                shine,
                cluster: (cluster.bsp, cluster.cluster),
                effect: Some(effect),
            });
            effect_lights += 1;
        }
    }
    if effect_lights > 0 {
        notes.push(format!("dynamic lights: {effect_lights} made by effects' light parts, lit on the level's clock"));
    }
    notes.extend(warnings.into_iter().map(|w| format!("dynamic lights: {w}")));
    out
}

/// A structure copy's light mesh for `contrast` (W9d): its section's parts
/// (those on list 0) through their shaders' diffuse light layer, over the
/// copy's own vertices and indices.
#[allow(clippy::too_many_arguments)]
pub fn structure_light_mesh(
    level: &Level,
    assembly: &Halo2LevelAssembly,
    section: &StructureSource,
    source: &MeshDesc,
    contrast: u8,
    materials: &mut Materials,
    scene_materials: &mut Vec<MaterialEntry>,
    notes: &mut Vec<String>,
) -> Option<MeshDesc> {
    let loaded = level.bsps.iter().find(|b| b.index == section.bsp)?;
    let bsp_assembly = assembly.bsp(section.bsp)?;
    let draws: Vec<&SectionPartDraw> = bsp_assembly.draws.iter().filter(|d| d.kind == section.kind).collect();
    let mesh = loaded.geometry.meshes.get(usize::from(draws.first()?.mesh))?;
    let mut parts = Vec::new();
    for draw in &draws {
        let Some(shader) = draw.shader.and_then(|s| assembly.shaders.get(s as usize)).filter(|s| s.opaque_layers()) else { continue };
        let Some(part) = mesh.parts.get(usize::from(draw.part)) else { continue };
        let request = PartRequest {
            path: &shader.tag.path,
            level_use: H2LevelUse::Light { contrast },
            mode: H2LightmapMode::Default,
            placement: H2Placement::Instance,
            index_start: part.index_start,
            index_count: part.index_count,
            sort: None,
            prt: false,
            hologram: false,
        };
        parts.extend(materials.parts(scene_materials, &request, notes).into_iter().map(|(part, _)| part));
    }
    light_mesh_over(source, parts)
}

/// An object model's light mesh for `contrast` (W9d): each drawn batch
/// through its shader's diffuse light layer, over the model's vertices.
pub fn object_light_mesh(model: &ModelLightData, source: &MeshDesc, contrast: u8, materials: &mut Materials, scene_materials: &mut Vec<MaterialEntry>, notes: &mut Vec<String>) -> Option<MeshDesc> {
    let mut parts = Vec::new();
    for (path, index_start, index_count) in &model.batches {
        let request = PartRequest {
            path: path.as_str(),
            level_use: H2LevelUse::Light { contrast },
            mode: H2LightmapMode::Dynamic,
            placement: H2Placement::Instance,
            index_start: *index_start,
            index_count: *index_count,
            sort: None,
            prt: false,
            hologram: false,
        };
        parts.extend(materials.parts(scene_materials, &request, notes).into_iter().map(|(part, _)| part));
    }
    light_mesh_over(source, parts)
}

/// `parts` over `source`'s vertices and indices (shared), its bounds; `None`
/// for no part (no shader has a light layer that builds).
pub fn light_mesh_over(source: &MeshDesc, parts: Vec<MeshPart>) -> Option<MeshDesc> {
    let parts: Vec<MeshPart> = parts.into_iter().filter(|part| part.kind == PartKind::Opaque).collect();
    (!parts.is_empty()).then(|| MeshDesc {
        layout: source.layout.clone(),
        vertices: Arc::clone(&source.vertices),
        indices: Arc::clone(&source.indices),
        parts,
        streams: Vec::new(),
        bounds: source.bounds,
    })
}

/// What the lightmap shadows read of the composed scene (G-H2b): the
/// structure copies, the objects, the kit's blobs and the
/// `near_fade_mask` texture.
pub struct ShadowInputs<'a> {
    structure: &'a [StructureSource],
    objects: &'a [H2ObjectRecord],
    library: Option<&'a blam_shade::dxbc::Library>,
    near_fade: MaterialTexture,
}

/// Lightmap shadows (G-H2b, module doc): each object that casts
/// (`render_lightmap_shadows` M `0x6BB480`: its definition's `lightmap
/// shadow mode`, no parent, a creature's blob not ported), lit by its
/// record's shadow direction and opacity, its bounding sphere at its
/// placement; per caster a copy of its parts whose shaders draw `shadow
/// generate`, and a receiver copy of each structure copy's and other
/// object's parts whose shaders draw `shadow apply`, where its box meets
/// the shadow's. None when no structure is lightmapped
/// (`render_lightmaps_available`). Returns the shared casters and the
/// blur quad's instance.
#[allow(clippy::too_many_arguments)]
pub fn place_lightmap_shadows(
    level: &Level,
    source: &LevelSource,
    assembly: &Halo2LevelAssembly,
    out: &mut LevelScene,
    local_mesh: &mut u16,
    materials: &mut Materials,
    scene_materials: &mut Vec<MaterialEntry>,
    inputs: &ShadowInputs<'_>,
    counts: &mut Halo2Counts,
    notes: &mut Vec<String>,
) -> (Arc<H2ShadowShared>, Option<u32>) {
    use blam_sim::render::render_lightmap_shadows_halo2::{Halo2LightmapShadow, Halo2ShadowCasting, bounding_sphere, halo2_casts_at_rest, halo2_shadow_castings_load};
    use crate::render::render_lightmap_shadows_halo2::H2ShadowApplyMaterial;
    use crate::render::render_lightmap_shadows_halo2::H2ShadowCaster;
    use crate::render::render_lightmap_shadows_halo2::H2ShadowGenerateMaterial;
    use crate::render::render_lightmap_shadows_halo2::SHADOW_MIRROR;
    use crate::render::render_lightmap_shadows_halo2::SHADOW_RECEIVER;
    use crate::render::render_lightmap_shadows_halo2::blur_materials;
    use crate::render::render_lightmap_shadows_halo2::box_meets;
    use crate::render::render_lightmap_shadows_halo2::shadow_mesh_over;
    let shared = Arc::new(H2ShadowShared::default());
    if inputs.objects.is_empty() {
        return (shared, None);
    }
    if counts.parts_by_mode[0] + counts.parts_by_mode[1] == 0 {
        notes.push("lightmap shadows: no structure part is lightmapped, so no object casts (`render_lightmap_shadows`)".to_owned());
        return (shared, None);
    }
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    let provider = crate::core::source::store::loose_tags(&source.tags_root, source.game, &source.definitions_root);
    let mut warnings = Vec::new();
    let castings = halo2_shadow_castings_load(&provider, level, &mut warnings);
    notes.extend(warnings.into_iter().map(|w| format!("lightmap shadows: {w}")));
    // The casters, before any material is built.
    let mut candidates: Vec<(&H2ObjectRecord, Halo2LightmapShadow, Halo2ShadowCasting, f32)> = Vec::new();
    for record in inputs.objects {
        let Some(placement) = level.objects.get(record.object).and_then(|o| level.scenario.placements.get(o.placement as usize)) else { continue };
        let Some(definition) = placement.definition.as_ref() else { continue };
        let Some(Some(casting)) = castings.get(record.object) else { continue };
        // A biped placed `dead` has lain still past its shadow's three
        // seconds (`halo2_casts_at_rest`).
        if definition.group.eq_ignore_ascii_case("creature") || !halo2_casts_at_rest(casting.mode, &definition.group, placement.parent.is_some(), placement.flags.dead) {
            continue;
        }
        let Some(lighting) = assembly.object_lights.get(record.object).map(|light| light.lighting) else { continue };
        if lighting.shadow_opacity <= 0.0 {
            continue;
        }
        let p = placement.position;
        let (center, radius) = bounding_sphere(casting, [p.x, p.y, p.z], placement.rotation, placement.scale_or_one());
        let Some(light) = Halo2LightmapShadow::new(center, radius, radius, lighting.shadow_direction) else { continue };
        candidates.push((record, light, casting.clone(), lighting.shadow_opacity));
    }
    if candidates.is_empty() {
        return (shared, None);
    }
    scene_materials.push(MaterialEntry { passes: Arc::new(H2ShadowGenerateMaterial::new(Arc::clone(&shared))) });
    let generate = MaterialId(scene_materials.len() as u32 - 1);
    let apply = match H2ShadowApplyMaterial::new(&inputs.near_fade, Arc::clone(&shared)) {
        Ok(material) => {
            scene_materials.push(MaterialEntry { passes: Arc::new(material) });
            MaterialId(scene_materials.len() as u32 - 1)
        }
        Err(why) => {
            notes.push(format!("lightmap shadows: {why}"));
            return (shared, None);
        }
    };
    let blur = match inputs.library.map(blur_materials) {
        Some(Ok(passes)) => {
            let ids: Vec<MaterialId> = passes
                .into_iter()
                .map(|material| {
                    scene_materials.push(MaterialEntry { passes: Arc::new(material) });
                    MaterialId(scene_materials.len() as u32 - 1)
                })
                .collect();
            let mesh = push_mesh(out, SHADOW_LAYER, local_mesh, screen_quad(&ids));
            Some(push_instance(out, SHADOW_LAYER, screen_instance(mesh)))
        }
        Some(Err(why)) => {
            notes.push(format!("lightmap shadows: the blur: {why}"));
            None
        }
        None => {
            notes.push("lightmap shadows: no kit executables, no blur blob: the map is drawn unblurred".to_owned());
            None
        }
    };
    // Each mesh's caster or receiver copy, built once.
    let mut casting_meshes: HashMap<MeshId, Option<MeshId>> = HashMap::new();
    let mut receiving_meshes: HashMap<MeshId, Option<MeshId>> = HashMap::new();
    let mut casters = Vec::new();
    for (record, light, casting, opacity) in candidates {
        let mirror_mesh = match casting_meshes.get(&record.mesh) {
            Some(known) => *known,
            None => {
                let ranges: Vec<(u32, u32)> = record.light.batches.iter().filter(|(path, _, _)| materials.resolver.shadow_layers(path).generate).map(|&(_, start, count)| (start, count)).collect();
                let built = shadow_mesh_over(&out.scene.meshes[record.mesh.0 as usize].desc, &ranges, generate).map(|desc| push_mesh(out, SHADOW_LAYER, local_mesh, desc));
                casting_meshes.insert(record.mesh, built);
                built
            }
        };
        let Some(mirror_mesh) = mirror_mesh else { continue };
        let mut receivers = Vec::new();
        for section in inputs.structure {
            let instance = out.scene.instances[section.copy as usize].clone();
            let bounds = out.scene.meshes[section.mesh.0 as usize].desc.bounds.transformed(&instance.transform);
            if !box_meets(&light, &bounds) {
                continue;
            }
            let mesh = match receiving_meshes.get(&section.mesh) {
                Some(known) => *known,
                None => {
                    let built = structure_shadow_ranges(level, assembly, section, materials)
                        .and_then(|ranges| shadow_mesh_over(&out.scene.meshes[section.mesh.0 as usize].desc, &ranges, apply))
                        .map(|desc| push_mesh(out, SHADOW_LAYER, local_mesh, desc));
                    receiving_meshes.insert(section.mesh, built);
                    built
                }
            };
            let Some(mesh) = mesh else { continue };
            receivers.push(push_instance(out, SHADOW_LAYER, Instance { mesh, tags: SHADOW_RECEIVER, ..instance }));
        }
        // `lightmap_non_self_shadowing`: the caster does not receive its own.
        for other in inputs.objects.iter().filter(|other| other.object != record.object) {
            let bounds = out.scene.meshes[other.mesh.0 as usize].desc.bounds.transformed(&other.transform);
            if !box_meets(&light, &bounds) {
                continue;
            }
            let mesh = match receiving_meshes.get(&other.mesh) {
                Some(known) => *known,
                None => {
                    let ranges: Vec<(u32, u32)> = other.light.batches.iter().filter(|(path, _, _)| materials.resolver.shadow_layers(path).apply).map(|&(_, start, count)| (start, count)).collect();
                    let built = shadow_mesh_over(&out.scene.meshes[other.mesh.0 as usize].desc, &ranges, apply).map(|desc| push_mesh(out, SHADOW_LAYER, local_mesh, desc));
                    receiving_meshes.insert(other.mesh, built);
                    built
                }
            };
            let Some(mesh) = mesh else { continue };
            let instance = out.scene.instances[other.instance as usize].clone();
            receivers.push(push_instance(out, SHADOW_LAYER, Instance { mesh, tags: SHADOW_RECEIVER, ..instance }));
        }
        if receivers.is_empty() {
            continue;
        }
        let own = out.scene.instances[record.instance as usize].clone();
        let mirror = push_instance(out, SHADOW_LAYER, Instance { mesh: mirror_mesh, tags: SHADOW_MIRROR, ..own });
        counts.shadow_receivers += receivers.len();
        casters.push(H2ShadowCaster { caster: blam_sim::render::render_lightmap_shadows_halo2::Halo2ShadowCaster { object: record.object, instance: record.instance, radius: light.radius, light, casting, opacity }, mirror, receivers });
    }
    counts.shadow_casters = casters.len();
    shared.set(casters);
    (shared, blur)
}

/// A structure copy's parts (those on list 0) whose shaders draw `shadow
/// apply`, as index ranges of its mesh (G-H2b).
pub fn structure_shadow_ranges(level: &Level, assembly: &Halo2LevelAssembly, section: &StructureSource, materials: &mut Materials) -> Option<Vec<(u32, u32)>> {
    let loaded = level.bsps.iter().find(|b| b.index == section.bsp)?;
    let bsp_assembly = assembly.bsp(section.bsp)?;
    let draws: Vec<&SectionPartDraw> = bsp_assembly.draws.iter().filter(|d| d.kind == section.kind).collect();
    let mesh = loaded.geometry.meshes.get(usize::from(draws.first()?.mesh))?;
    let mut ranges = Vec::new();
    for draw in &draws {
        let Some(shader) = draw.shader.and_then(|s| assembly.shaders.get(s as usize)).filter(|s| s.opaque_layers()) else { continue };
        let Some(part) = mesh.parts.get(usize::from(draw.part)) else { continue };
        if materials.resolver.shadow_layers(&shader.tag.path).apply {
            ranges.push((part.index_start, part.index_count));
        }
    }
    Some(ranges)
}

/// A model a level draws: its tag (a sky's `render_model`, an object's
/// definition), the variant asked for, and what its parts draw.
pub struct ModelRequest<'a> {
    path: &'a str,
    extension: &'a str,
    group: [u8; 4],
    variant: Option<&'a str>,
    level_use: H2LevelUse,
    mode: H2LightmapMode,
    placement: H2Placement,
    /// The pose an object rests in (G-H2c); `None` draws the default pose.
    rest: Option<&'a Halo2RestPose>,
    /// A vehicle's placement and level, for its overlays at rest (G-H2f).
    vehicle: Option<VehicleRest<'a>>,
    /// A per-vertex scenery's bucket (F16 H2-MAT, [`scenery_bucket`]).
    per_vertex: Option<SceneryBucket<'a>>,
}

/// Each preview vertex's (colour, incident direction) from a per-vertex
/// scenery's bucket (F16 H2-MAT): the render model's sections walked in the
/// preview's order (`blam_sim::models::render_models::mesh_order`, as `read_h2_prt`), section `s`'s
/// vertex `v` at bucket vertex `offsets[s] + v`; a component the bucket
/// does not store reads zero. The model's own vertices lead the preview's:
/// any after them are its variants' children (`attach_variant_objects`,
/// every variant's, so `holo_gen_static`'s 674 are followed by the 21 of
/// its `texture_camera` variant's `holo_cam`), other objects in the game,
/// which the bucket does not light: they read zero (H2-HOLO). `None` when
/// the model has more vertices than the preview or the bucket runs short.
pub fn scenery_vertex_lighting(tag_source: &TagSource, render_model_path: &str, count: usize, bucket: SceneryBucket<'_>) -> Option<Vec<([f32; 3], [f32; 3])>> {
    use crate::render::render_structure_halo2::bucket_vertex;
    let path = render_model_path.strip_suffix(".render_model").unwrap_or(render_model_path);
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    let tag = crate::app::export::load_referenced_tag_from_source(tag_source, path, "render_model", *b"mode").ok()?;
    let model = blam_tags::RenderModel::from_tag(&tag).ok()?;
    let meshes = blam_tags::RenderModel::derive_render_meshes(&tag).ok()?;
    let mut out = Vec::with_capacity(count);
    for (_, _, section) in blam_sim::models::render_models::mesh_order(&model, meshes.len()) {
        let first = usize::from(*bucket.offsets.get(section)?);
        for v in 0..meshes.get(section)?.vertices.len() {
            let (color, incident) = bucket_vertex(bucket.block, first + v)?;
            out.push((if bucket.block.has_color { color } else { [0.0; 3] }, if bucket.block.has_incident_direction { incident } else { [0.0; 3] }));
        }
    }
    if out.len() > count {
        return None;
    }
    out.resize(count, ([0.0; 3], [0.0; 3]));
    Some(out)
}

/// Whether the lasting diagnostic `BABOON_H2_TRACE_OBJECT=<text>` names
/// `path` (a definition, render model or shader path containing the text,
/// letter case ignored): the level build then prints that object's lighting
/// feed (lightmap mode, per-vertex bucket and colours, each part's passes)
/// and the build notes that mention it (H2-HOLO).
pub fn traced_object(path: &str) -> bool {
    static TRACE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    TRACE
        .get_or_init(|| std::env::var("BABOON_H2_TRACE_OBJECT").ok().map(|text| text.to_ascii_lowercase()).filter(|text| !text.is_empty()))
        .as_deref()
        .is_some_and(|text| path.to_ascii_lowercase().contains(text))
}

/// A per-vertex scenery's lightmap bucket (F16 H2-MAT): its geometry
/// bucket and, per render-model section, that section's first vertex in it
/// (`scenery object bucket refs[i]`).
#[derive(Clone, Copy)]
pub struct SceneryBucket<'a> {
    block: &'a blam_sim::scenario::scenario_lightmap::PerVertexBlock,
    offsets: &'a [u16],
}

/// The bucket of a scenery whose lightmap mode is `PerVertex(i)`
/// (`object_lightmap_mode_at`: `scenery object info[i]` of a BSP it is in,
/// by unique id and origin BSP); `None` for any other mode or when the
/// entry names no bucket.
pub fn scenery_bucket<'a>(
    level: &'a Level,
    placement: &Placement,
    object: &CreatedObject,
    mode: blam_sim::render::render_objects_static_lighting_halo2::Halo2ObjectLightmapMode,
) -> Option<SceneryBucket<'a>> {
    let blam_sim::render::render_objects_static_lighting_halo2::Halo2ObjectLightmapMode::PerVertex(index) = mode else { return None };
    level.bsps.iter().filter(|b| object.bsps.contains(b.index)).find_map(|b| {
        let lightmap = b.lightmap.as_ref()?;
        let probe = lightmap.scenery_probes.get(usize::from(index))?;
        if probe.unique_id as u32 != placement.unique_id {
            return None;
        }
        let (bucket, offsets) = probe.bucket.as_ref()?;
        Some(SceneryBucket { block: lightmap.per_vertex.get(usize::from(*bucket))?, offsets: offsets.as_slice() })
    })
}

/// A vehicle placed in a level (G-H2f): its model-to-world transform and
/// the level its suspensions' ground rays are cast in.
pub struct VehicleRest<'a> {
    transform: [f32; 12],
    level: &'a Level,
}

/// A vehicle suspension's ground ray in `level` (`vehicles.cpp` S
/// `0xA369A0`, G-H2f): the first hit along `vector` from `start` against
/// the active BSPs' structure and instances, and with none whether `start`
/// lies in no leaf (inside the structure). `[divergence: the game casts
/// through Havok, which also meets objects; objects are not tested]`.
pub fn vehicle_ground(level: &Level, start: [f32; 3], vector: [f32; 3]) -> GroundRay {
    use blam_sim::physics::collision_bsp::CollisionTestFlags;
    let p = point3d(start);
    let v = blam_tags::math::RealVector3d { i: vector[0], j: vector[1], k: vector[2] };
    GroundRay {
        hit: level.collision.test_vector(level.active, p, v, CollisionTestFlags::front_facing()).map(|hit| hit.t),
        start_in_solid: level.collision.leaf_at(level.active, p).is_none(),
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// POP-IN's counters and control: object previews asked for and read
    /// on this thread; with the memo off, every ask reads.
    pub static PREVIEW_ASKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub static PREVIEW_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub static PREVIEW_MEMO: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// `request`'s model loaded as the object preview loads it (the variant
/// named, else its default; the visible batches), each batch's shader's
/// passes for the request's use a part: the mesh and its part count. With
/// `on_list_0` (objects), a batch whose shader it answers true for also
/// gets the planar fog pass's parts (render layer 16, each implementation;
/// the view's split picks the one that draws).
#[allow(clippy::too_many_arguments)]
pub fn model_mesh(
    tag_source: &TagSource,
    definitions_root: &std::path::Path,
    request: &ModelRequest<'_>,
    materials: &mut Materials,
    scene_materials: &mut Vec<MaterialEntry>,
    notes: &mut Vec<String>,
    mut on_list_0: Option<&mut dyn FnMut(&str) -> bool>,
) -> Result<BuiltModel, String> {
    use blam_sim::models::models::visible_batch_indices;
    use blam_sim::geometry::derived_geometry::PreviewLoadSettings;
    use blam_sim::tag_files::object_load::load_model_preview;
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    use crate::app::model_preview::selection::reset_model_preview_selection; // TODO(h2): unresolved home
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    use crate::app::model_preview::state::ModelPreviewState; // TODO(h2): unresolved home
    use blam_tags::text::TagNameIndex;
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    use crate::core::format::TagNameIndexExt as _; // TODO(h2): unresolved home
    use blam_tags::tag_source::TagEntry;
    use blam_tags::tag_source::TagEntryLocation;
    use blam_tags::tag_source::intern_group_name;
    let path = request.path;
    let root = tag_source.loose_root().ok_or("not a loose kit")?;
    let key = format!("{path}.{}", request.extension);
    let entry = TagEntry {
        display_path: key.clone(),
        group_tag: u32::from_be_bytes(request.group),
        group_name: Some(intern_group_name(request.extension)),
        location: TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
        key,
    };
    // The definition's tag and preview, read once per load (POP-IN): the
    // same inputs make the same preview. A preview used again gets its own
    // identity, as a fresh read had (`geometry_id`: the functions'
    // evaluation handle).
    // H2-HOLO: an object attaches only its own variant's children, so the
    // memo keeps each variant apart.
    let variant_children = (request.level_use == H2LevelUse::Object).then(|| request.variant.unwrap_or_default().to_owned());
    let memo_key = format!("{}|{}", entry.key.to_ascii_lowercase(), variant_children.as_deref().unwrap_or("*").to_ascii_lowercase());
    #[cfg(any(test, feature = "test-support"))]
    PREVIEW_ASKS.set(PREVIEW_ASKS.get() + 1);
    #[cfg(any(test, feature = "test-support"))]
    if !PREVIEW_MEMO.get() {
        materials.previews.clear();
    }
    let (memo, geometry_id) = match materials.previews.get(&memo_key) {
        Some(memo) => (Arc::clone(memo), blam_sim::models::models::NEXT_MODEL_GEOMETRY_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)),
        None => {
            // Counted as it starts: an ask that fails read too.
            #[cfg(any(test, feature = "test-support"))]
            PREVIEW_READS.set(PREVIEW_READS.get() + 1);
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let tag = crate::app::export::load_referenced_tag_from_source(tag_source, path, request.extension, request.group).map_err(|e| format!("{e:#}"))?;
            let names = TagNameIndex::load_game(definitions_root, blam_tags::game::GameId::Halo2).map_err(|e| format!("tag names: {e:#}"))?;
            let settings = PreviewLoadSettings { variant_children, ..PreviewLoadSettings::default() };
            let data = load_model_preview(&tag, &entry, &names, Some(tag_source), &settings)?;
            let geometry_id = data.geometry_id;
            let memo = Arc::new((tag, data));
            materials.previews.insert(memo_key, Arc::clone(&memo));
            (memo, geometry_id)
        }
    };
    let (tag, data) = (&memo.0, &memo.1);
    let mut state = ModelPreviewState::default();
    reset_model_preview_selection(&mut state, data, level_variant_index(data, request.variant, request.level_use == H2LevelUse::Object));
    // The pose an object rests in (G-H2c, `games::halo2::rest_pose`): the
    // clip sampled through the object preview's player, then the vertices
    // skinned there.
    // A vehicle lays its overlays at rest (G-H2f).
    let pose = request.rest.map(|rest| match &request.vehicle {
        Some(vehicle) => {
            let mut ground = |start: [f32; 3], vector: [f32; 3]| vehicle_ground(vehicle.level, start, vector);
            vehicle_rest_skinning(tag_source, &entry, tag, data, &mut state, rest, &vehicle.transform, &mut ground)
        }
        None => rest_skinning(tag_source, &entry, tag, data, &mut state, rest),
    });
    let preview = &data.model;
    let (posed_vertices, posed_bounds) = match &pose {
        Some(Ok(skinning)) => {
            let (vertices, min, max) = skin_vertices(&preview.vertices, &skinning.rows);
            (Some(vertices), Aabb { min, max })
        }
        _ => (None, Aabb { min: preview.bounds_min, max: preview.bounds_max }),
    };
    let rows: Option<Arc<[[f32; 4]]>> = match &pose {
        Some(Ok(skinning)) => Some(Arc::from(skinning.rows.as_slice())),
        _ => None,
    };
    // F16 H2-MAT: an object model with `PRT info` draws its `sh prt`
    // passes, its cluster and weights in its vertices.
    let prt = preview.h2.prt.as_ref().filter(|_| request.level_use == H2LevelUse::Object && request.per_vertex.is_none()).map(|prt| Arc::new(prt.clone()));
    // F16 H2-MAT: a per-vertex scenery's colour and incident direction per
    // preview vertex, from its bucket by section.
    let lit = request.per_vertex.and_then(|bucket| scenery_vertex_lighting(tag_source, &data.render_model_path, preview.vertices.len(), bucket));
    if request.per_vertex.is_some() && lit.is_none() {
        notes.push(format!("{path}: its per-vertex bucket does not fit the model; drawn dynamic"));
    }
    // As the note says: with no bucket colours in its vertices, the
    // per-vertex pass would draw black (H2-HOLO's base, before its children
    // were allowed for), so such a model draws by its own record.
    let mode = if request.per_vertex.is_some() && lit.is_none() { H2LightmapMode::Dynamic } else { request.mode };
    let traced = traced_object(path) || traced_object(&data.render_model_path);
    if traced {
        let section_vertices: Option<Vec<usize>> = (|| {
            let model_path = data.render_model_path.strip_suffix(".render_model").unwrap_or(&data.render_model_path);
            // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
            let tag = crate::app::export::load_referenced_tag_from_source(tag_source, model_path, "render_model", *b"mode").ok()?;
            Some(blam_tags::RenderModel::derive_render_meshes(&tag).ok()?.iter().map(|mesh| mesh.vertices.len()).collect())
        })();
        eprintln!(
            "h2 object trace: {path} (render model {}): mode {:?}, {} preview vertices, section vertices {section_vertices:?}, per-vertex feed {}",
            data.render_model_path,
            mode,
            preview.vertices.len(),
            match (&request.per_vertex, &lit) {
                (None, _) => "none (not per-vertex)".to_owned(),
                (Some(_), None) => "MISSING (does not fit; colours stay zero)".to_owned(),
                (Some(_), Some(lit)) => {
                    let mean = |k: usize| lit.iter().map(|(colour, _)| colour[k]).sum::<f32>() / lit.len().max(1) as f32;
                    let zero = lit.iter().filter(|(colour, _)| colour.iter().all(|c| *c == 0.0)).count();
                    format!("{} vertices, mean colour [{:.3}, {:.3}, {:.3}], {zero} all-zero, first {:?}", lit.len(), mean(0), mean(1), mean(2), lit.first())
                }
            },
        );
    }
    // H2-HOLO: an object whose model's hologram is up draws in a hologram
    // group, its own passes under the group's entries and its hologram
    // shader's over every batch.
    let hologram = if request.level_use == H2LevelUse::Object { hologram_shader_on(preview, data.object_functions.as_ref()) } else { None };
    let mut parts = Vec::new();
    let mut fog = Vec::new();
    let mut batches = Vec::new();
    for batch_index in visible_batch_indices(preview, &state) {
        let Some(batch) = preview.batches.get(batch_index) else { continue };
        let Some(material) = preview.materials.get(usize::from(batch.material_index)) else { continue };
        if material.shader_path.is_empty() || batch.index_count == 0 || u64::from(batch.index_start) + u64::from(batch.index_count) > preview.indices.len() as u64 {
            continue;
        }
        let part = PartRequest {
            path: &material.shader_path,
            level_use: request.level_use,
            mode,
            placement: request.placement,
            index_start: batch.index_start,
            index_count: batch.index_count,
            sort: None,
            prt: prt.is_some(),
            hologram: hologram.is_some(),
        };
        batches.push((material.shader_path.clone(), batch.index_start, batch.index_count));
        let built = materials.parts(scene_materials, &part, notes);
        if traced {
            let shader = materials.resolver.shader(&material.shader_path, request.level_use, mode);
            let passes: Vec<String> = shader.passes.iter().map(|p| format!("{:?} {:?}", p.layer, p.pass.stage)).collect();
            eprintln!("h2 object trace:   batch {batch_index} {} ({} indices from {}): {} parts, passes {passes:?}, notes {:?}", material.shader_path, batch.index_count, batch.index_start, built.len(), shader.notes);
        }
        // A group's planar fog layer is not drawn (`hologram_group_stages`).
        if hologram.is_none() && !built.is_empty() && on_list_0.as_mut().is_some_and(|on_list_0| on_list_0(&material.shader_path)) {
            fog.extend(
                materials.fog.into_iter().flatten().map(|material| MeshPart { index_start: batch.index_start, index_count: batch.index_count, material, kind: PartKind::Opaque, sort: None }),
            );
        }
        parts.extend(built.into_iter().map(|(part, _)| part));
    }
    let mut hologram_parts = if hologram.is_some() { parts.len() } else { 0 };
    if let Some(shader) = &hologram {
        // `render_lod_new` (MCC tool `0x8EA830`, `0x77DB20`): the copy of the
        // object in the group takes the hologram shader on every section.
        for (_, index_start, index_count) in batches.clone() {
            let part = PartRequest {
                path: shader,
                level_use: H2LevelUse::Hologram,
                mode,
                placement: request.placement,
                index_start,
                index_count,
                sort: None,
                prt: false,
                hologram: true,
            };
            let built = materials.parts(scene_materials, &part, notes);
            hologram_parts += built.len();
            parts.extend(built.into_iter().map(|(part, _)| part));
        }
        if traced {
            eprintln!("h2 object trace: {path}: in a hologram group, shader {shader}, {hologram_parts} group parts");
        }
    }
    if parts.is_empty() {
        return Err(format!("no part has a {:?} pass that builds", request.level_use));
    }
    let count = parts.len();
    let fog_parts = fog.len();
    parts.extend(fog);
    Ok(BuiltModel {
        desc: MeshDesc {
            layout: h2_level_layout(),
            vertices: Arc::from(model_vertex_bytes(posed_vertices.as_deref().unwrap_or(preview.vertices.as_slice()), prt.as_ref().map(|p| p.vertices.as_slice()), lit.as_deref())),
            indices: Arc::from(preview.indices.as_slice()),
            parts,
            streams: Vec::new(),
            bounds: posed_bounds,
        },
        parts: count,
        fog_parts,
        hologram_parts,
        light: ModelLightData { batches, markers: posed_markers(&preview.markers, rows.as_deref()), flares: preview.h2.flares.clone(), rows, prt, volumes: preview.h2.light_volumes.clone(), liquids: preview.h2.liquids.clone(), antennas: preview.antennas.clone(), effect_lights: preview.h2.point_lights.iter().filter(|p| p.effect_made()).cloned().collect(), effect_decals: preview.h2.effect_decals.clone(), in_hologram_group: hologram.is_some() },
        functions: data.object_functions.clone(),
        geometry_id,
        pose: pose.map(|pose| pose.map(|skinning| format!("{}@{}", skinning.clip, skinning.frame))),
        cloth: (!preview.cloth.is_empty()).then(|| Arc::clone(&data.model)),
    })
}

/// The variant a level model draws (H2-HOLO): a placed object's as the
/// game makes it (`placed_variant_index`: H2 MCC Sapien `0x9C76D0` /
/// `0x61E300`, the placement's name, else the object's default; a name the
/// model lacks is none; no name, the first variant), the same variant whose
/// children it attaches; anything else (a sky) by `name`, else the preview's
/// default.
pub fn level_variant_index(data: &blam_sim::models::models::ModelPreviewData, name: Option<&str>, placed: bool) -> Option<usize> {
    if placed {
        return blam_sim::models::models::placed_variant_index(&data.variants, name.unwrap_or_default(), data.default_variant.as_deref());
    }
    let named = name.and_then(|name| data.variants.iter().position(|v| v.name.eq_ignore_ascii_case(name)));
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    named.or(crate::app::model_preview::selection::default_variant_index(data))
}

/// The shader of `preview`'s model hologram when it is up at rest
/// (H2-HOLO): `render_lod_new` (MCC tool `0x8EA830`) puts an object in a
/// hologram group when its model names a `hologram shader` and
/// `object_get_function_value` (`0xA75D90`) of its `hologram control
/// function` is above 0. That lookup answers `one` (and no name) with 1 and
/// `zero` with 0 before the object's own functions; any other name is the
/// object's function at rest (`at_rest`, which answers the same), 0 for an
/// object with none (the lookup's miss). The preview's loader keeps the
/// shader as the material whose layer is `HologramBloom`.
pub fn hologram_shader_on(preview: &blam_sim::models::models::LoadedRenderModel, functions: Option<&blam_sim::objects::object_functions::ObjectFunctions>) -> Option<String> {
    let control = preview.h2.hologram_control.as_deref()?;
    let shader = preview.materials.iter().find(|material| material.shield_layer() == Some(Dx9Layer::HologramBloom))?;
    let value = match control {
        "" | "one" => 1.0,
        "zero" => 0.0,
        name => functions.map_or(0.0, |functions| functions.at_rest(name, &blam_sim::objects::object_functions::FunctionValues::new(), 0.0, 0).0),
    };
    (value > 0.0).then(|| shader.shader_path.clone())
}

/// A model built for the level: its mesh, its part count, and an object's
/// functions (the object preview's reading of the definition) with the
/// identity they are evaluated under.
pub struct BuiltModel {
    desc: MeshDesc,
    /// What the dynamic lights read of it (W9d).
    light: ModelLightData,
    parts: usize,
    /// Planar fog parts appended after the `parts` (objects only).
    fog_parts: usize,
    /// Of the `parts`, those drawn in a hologram group (H2-HOLO).
    hologram_parts: usize,
    functions: Option<blam_sim::objects::object_functions::ObjectFunctions>,
    geometry_id: u64,
    /// The rest pose asked for (G-H2c): the clip and frame drawn, or why the
    /// default pose stays.
    pose: Option<Result<String, String>>,
    /// The preview, where cloth hangs on it (`effects::cloth`).
    cloth: Option<Arc<blam_sim::models::models::LoadedRenderModel>>,
}

/// `bsp`'s lightmap's `lightmap groups[0]/lighting environments`
/// (`global_structure_lightmap_get` + 128, element 0, + 84): empty when the
/// BSP names no lightmap or the tag does not read.
pub fn h2_lighting_environments(tag_source: &TagSource, level: &Level, bsp: BspIndex) -> Vec<H2Probe> {
    let Some(path) = level.scenario.bsps.get(usize::from(bsp)).and_then(|b| b.lightmap.as_ref()).map(|r| r.path.clone()).filter(|p| !p.is_empty()) else {
        return Vec::new();
    };
    // STAGE7-SEAM: Baboon code (provider, export loader, selection, preview state): the host should hand it in.
    let Ok(tag) = crate::app::export::load_referenced_tag_from_source(tag_source, &path, "scenario_structure_lightmap", *b"ltmp") else { return Vec::new() };
    h2_probes_of(&tag.root())
}

/// The scene's instances outside `structure` (a gate's control: the frame
/// without Halo 2's structure).
#[cfg(any(test, feature = "test-support"))]
pub fn without(visible: &crate::render::render_visibility::VisibleSet, structure: &Range<u32>) -> crate::render::render_visibility::VisibleSet {
    crate::render::render_visibility::VisibleSet {
        instances: visible.instances.iter().copied().filter(|(i, _)| !structure.contains(i)).collect(),
        objects: visible.objects.clone(),
    }
}

#[cfg(test)]
mod compose_tests {
    use super::*;

    use blam_sim::scenario::scenario_fog_halo2::{BloomOverride, FogLayer};

    /// H2-TUNNEL: with a water whose pass reads no frame copy (`ec_ocean*`,
    /// `ocean_static_opaque`), the refraction copy follows the water and its
    /// alpha clear (MCC's lazy copy at the first extern-20 draw), so a
    /// `water_pool` reading it takes the clear's alpha. The control: the
    /// copy already after the water, or no water stage, is left as it is.
    #[test]
    fn the_refraction_copy_follows_the_water() {
        let stage = |name: &'static str, entry: EntryName| StageDesc { name, entry, ..StageDesc::default() };
        let names = |frame: &FrameDesc| frame.stages.iter().map(|s| s.name).collect::<Vec<_>>();
        let mut frame = FrameDesc {
            stages: vec![
                stage("h2 atmospheric fog", EntryName("fog")),
                stage("frame copy", EntryName("")),
                stage("h2 water alpha clear", EntryName("clear")),
                stage("h2 water", entries::WATER),
                stage("h2 transparent", EntryName("transparent")),
            ],
            ..FrameDesc::default()
        };
        move_frame_copy_after_water(&mut frame);
        assert_eq!(names(&frame), ["h2 atmospheric fog", "h2 water alpha clear", "h2 water", "frame copy", "h2 transparent"]);
        let before = names(&frame);
        move_frame_copy_after_water(&mut frame);
        assert_eq!(names(&frame), before, "already after the water: unchanged");
        let mut dry = FrameDesc { stages: vec![stage("frame copy", EntryName("")), stage("h2 transparent", EntryName("transparent"))], ..FrameDesc::default() };
        move_frame_copy_after_water(&mut dry);
        assert_eq!(names(&dry), ["frame copy", "h2 transparent"], "no water stage: unchanged");
    }

    /// H2-HOLO: `object_get_function_value`'s answers decide the group: a
    /// control `one` (and no name) is up, `zero` is down, a name the object
    /// has no function for reads 0; the control: a model with no hologram
    /// shader is never in a group, whatever its control says.
    #[test]
    fn a_hologram_is_up_by_its_control_function() {
        use blam_sim::models::models::LoadedRenderModel;
        use blam_sim::models::models::RenderModelMaterial;
        let preview = |control: Option<&str>, shader: bool| {
            let mut preview = LoadedRenderModel::default();
            preview.h2.hologram_control = control.map(str::to_owned);
            preview.materials.push(RenderModelMaterial { shader_path: "a\\plain".into(), ..Default::default() });
            if shader {
                let mut material = RenderModelMaterial { shader_path: "a\\hologram".into(), ..Default::default() };
                material.h2.shield = Some(Dx9Layer::HologramBloom);
                preview.materials.push(material);
            }
            preview
        };
        assert_eq!(hologram_shader_on(&preview(Some("one"), true), None).as_deref(), Some("a\\hologram"));
        assert_eq!(hologram_shader_on(&preview(Some(""), true), None).as_deref(), Some("a\\hologram"));
        assert_eq!(hologram_shader_on(&preview(Some("zero"), true), None), None);
        assert_eq!(hologram_shader_on(&preview(Some("invincibility"), true), None), None);
        assert_eq!(hologram_shader_on(&preview(Some("one"), false), None), None);
        assert_eq!(hologram_shader_on(&preview(None, true), None), None);
    }

    /// Atmospheric fog draws its pass only in atmospheric mode with the
    /// world shown; the sky fog only with alpha; the bloom and gamma follow
    /// the override's amount (the control: none leaves the defaults).
    #[test]
    fn view_settings_follow_render_fog() {
        let mut fog = Halo2RenderFog {
            mode: FogMode::Atmospheric,
            clear_color: [0.1, 0.2, 0.3],
            atmospheric: FogLayer { color: [0.5, 0.5, 0.5], max_density: 0.8, start: 10.0, opaque: 100.0 },
            draw_sky_fog: true,
            sky_fog_alpha: 0.25,
            ..Halo2RenderFog::default()
        };
        let lit = h2_view_settings(&fog, true, Some(9));
        assert!(lit.options.atmospheric_fog && lit.options.sky_fog && lit.options.sky);
        assert_eq!(lit.options.sky_instance, Some(9));
        assert_eq!((lit.fog.distance, lit.fog.density, lit.clear), ([10.0, 100.0], 0.8, [0.1, 0.2, 0.3]));
        assert_eq!((lit.bloom, lit.gamma), (H2Bloom::default(), [1.0, 0.0]));
        assert!(!h2_view_settings(&fog, false, None).options.atmospheric_fog, "no world, no atmospheric pass");
        fog.mode = FogMode::SkyFogOnly;
        fog.sky_fog_alpha = 0.0;
        let bare = h2_view_settings(&fog, true, None);
        assert!(!bare.options.atmospheric_fog && !bare.options.sky_fog && !bare.options.sky);
        fog.bloom = BloomOverride { amount: 1.0, threshold: 0.5, brightness: 0.8, gamma_power: 2.0 };
        let bloomed = h2_view_settings(&fog, true, None);
        assert_eq!((bloomed.bloom.threshold, bloomed.bloom.brightness, bloomed.gamma), (0.5, 0.8, [2.0, 0.0]));
    }

    /// The weather stage (`render_scene` step 19) goes right before the
    /// sorted transparents and draws only the view's weather instances; the
    /// control: no instance, no stage.
    #[test]
    fn weather_stage_sits_before_the_transparents() {
        use crate::render::render_weather_halo2::WEATHER_ENTRY;
        use crate::render::render_weather_halo2::weather_stage_at;
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view([64, 64]);
        let mut frame = h2_level_frame(&view, 0, [0.0; 3], H2LevelOptions::default(), z_target_stage(0.01, 1024.0, 0.01));
        let transparent = frame.stages.iter().position(|s| s.name == "h2 transparent").expect("transparent");
        assert!(weather_stage_at(&mut frame, view, vec![7, 9]));
        let at = frame.stages.iter().position(|s| s.entry == WEATHER_ENTRY).expect("weather stage");
        assert_eq!(at, transparent, "step 19, right before the transparents (20–22)");
        let visible = frame.stages[at].view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.clone());
        assert_eq!(visible, Some(vec![(7, 1.0), (9, 1.0)]));
        // The control: nothing to draw stages nothing.
        let mut empty = h2_level_frame(&view, 0, [0.0; 3], H2LevelOptions::default(), z_target_stage(0.01, 1024.0, 0.01));
        assert!(!weather_stage_at(&mut empty, view, Vec::new()));
        assert!(!empty.stages.iter().any(|s| s.entry == WEATHER_ENTRY));
    }
}
