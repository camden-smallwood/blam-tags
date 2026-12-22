//! Halo 4's forward spot lights on the wgpu renderer: the Dynamic `stli`
//! spots stage 13 does not draw screen-space, re-drawn over what they reach
//! with each material's own `midnight_spotlight` technique, added into the
//! light (W1c).
//!
//! # Which lights draw forward (`MidnightLightParfait::RenderIndex` X `0x83ADE708`)
//!
//! Types 0 (point) and 3 (area) take `RenderPointLight` (screen space);
//! type 1 (spot) takes `RenderSpotlight` (X `0x83ADEC20`), which draws the
//! screen-space pass (`RenderSSLightInternal`) when the light is
//! `Screenspace Light` (+93) or its lighting mode (+72, the definition's
//! `Lighting Mode`) is not 1 (`Artistic`, `midnight_lighting_mode_definition`'s
//! second option), and otherwise the forward pass `RenderSpotlightInternal`
//! (X `0x83AE0488`): [`draws_forward`](blam_sim::structures::structure_lighting_info_halo4::draws_forward). Of the kit's `stli` Dynamic
//! instances (every `levels/**` lighting info, each instance through its
//! `Light Definition Index`), one is such a spot: `ca_rattler` instance 783
//! (notes-f-h4.md; the 287 of notes-w1c.md were not the Dynamic
//! instances' own definitions: `ca_redoubt`'s Dynamic spots are all
//! `Screenspace Light`). H4-A's `screen_space` (`Point` or `Screenspace
//! Light`) agrees on every one, since no kit spot is physically correct.
//!
//! # The pass (`RenderSpotlightInternal`)
//!
//! `setup_targets_dynamic_light`, z mode 5 (tested, not written), stencil
//! off, colour writes RGB, the blend `SetBlendReturnColor` picks (added for a
//! light of positive colour); `c_structure_renderer::render_lights(5, ..)`
//! and, unless the definition says `Ignore Dynamic Objects` (+94),
//! `c_object_renderer::render_lights(5, ..)`: pass 5, the materials'
//! `midnight_spotlight` technique (`entrypoints\dynamic_lighting.fxh`), whose
//! pixel stage reads the G-buffer at its own pixel (`SampleDeferredBuffers`)
//! and adds one spot (`add_spotlight_to_light_data`), then the exposure. The
//! spot's clip planes (`SetupClipPlanes`) bound the draw to its frustum; the
//! shader's falloff is zero outside it (distance past the end, angle past the
//! cone), so drawing every reached part unclipped gives the same picture.
//!
//! `ps_dynamic_lights[5]` (`SetLightPixelShaderConstants` X `0x83AE0C80` →
//! `…Internal` X `0x83AE0E00`, read on the 360 build; the registers by the
//! shader's `LIGHT_DATA` macros): `[0]` the position; `[1]` −forward and the
//! specular contribution; `[2]` the colour and the diffuse contribution / π;
//! `[3]` cos(outer / 2), 1 / (cos(inner / 2) − cos(outer / 2)) (`FLT_MAX`
//! when that is ≤ 1e-4) and the angle falloff power (+112, 2.0 from
//! `MidnightLightFromDefinition` X `0x83AE3488`); `[4]` end², the
//! attenuation end and, for an artistic light, 1 / max(end − start, ε)
//! (ε `[inferred]` 1e-4, the GL preview's). The inner angle is clamped to the
//! outer and the start to the end (`MidnightLightFromDefinition`). No shadow
//! map: `ps_dynamic_light_shadowing` is 0 `[deviation, named]`.
//! `ApplyThrottles` fades the colour by the camera distance (the
//! definition's camera fade, at a throttle of 1), per view.
//!
//! A spot naming a gobo (`RenderSpotlight`'s forward branch, X
//! `0x83ADEC20`) binds image 0 (the frame is 0 on this branch) at sampler 11
//! (`ps_dynamic_light_texture`, `setup_gobo_sampler` X `0x83AE3158`: the
//! screen-space lights' tile rule), sets `ps_dynamic_light_gobo`, and passes
//! `BuildGoboRotationMatrix`'s three rows (the screen-space rows,
//! `blam_sim::objects::object_lights_halo4::gobo_rows`) as `ps_dynamic_light_gobo_rotation`
//! (`SetLightPixelShaderConstantsInternal` c23–c25, a `float4x3` packed by
//! column: register `j` is column `j`), which `add_spotlight_to_light_data`
//! reads as `mul(float4(light→pixel, 1), rotation)`, sampled at `.yx / .z`.
//! A gobo whose bitmap does not load is none.
//!
//! # How a draw knows its light
//!
//! Each reached scene instance is placed again once per spot
//! ([`h4_forward_layer`]): the same mesh, transform, cluster and lighting,
//! its tags kept (the executor takes the vertex kind from them) plus
//! [`FORWARD_SELECT`] and [`DrawableTags::SHADOW_VOLUME`] (a rig bit: never
//! culled into the frame's set, never picked), its pick the spot
//! ([`FORWARD_PICK_KIND`]). [`H4ForwardGlobals`] answers the spot's
//! constants for such a draw and hands every other name, and every other
//! draw, to the level's globals.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::structures::structure_lighting_info_halo4::{H4ForwardSpot, Halo4GoboTile};
#[cfg(test)]
use blam_sim::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightType};

use crate::render_methods::render_method_submit_halo4::H4LevelGlobals;
use crate::render::render::frame_caches_off;

use crate::render::render_lights_halo4::H4LightListing;
use crate::render_methods::render_method_submit_halo4::SPOTLIGHT;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render::render_view::View;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_picking::Picked;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render::render_instance::Instance;
use crate::render::render_instance::PickId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_visibility_publish::ObjectStandIns;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetSet;

/// The duplicates' own bit: only the forward stage selects it.
pub const FORWARD_SELECT: DrawableTags = DrawableTags::H4_FORWARD_LIGHT;

/// The duplicates' tags beyond their original's.
pub const FORWARD_TAGS: DrawableTags = FORWARD_SELECT.union(DrawableTags::SHADOW_VOLUME);

/// The pick kind a duplicate carries, its index the spot's. A kind is four
/// bits (`PickId::new` takes 1..=15): the old 19 kept only its low bits and
/// decoded as kind 3, so no duplicate found its spot. Free in a Halo 4
/// scene (1 instance, 2 object, 4 decal, 9 water, 11 shadow boxes, 13 cones,
/// 14 sky, 15 decorators).
pub const FORWARD_PICK_KIND: u8 = 12;
const _: () = assert!(FORWARD_PICK_KIND != 0 && FORWARD_PICK_KIND < 16);








/// The level's forward spots and the instances each re-draws.
#[derive(Debug, Clone, Default)]
pub struct H4ForwardLights {
    pub spots: Arc<[H4ForwardSpot]>,
    /// Per spot, its duplicates' scene indices.
    pub reached: Vec<Vec<u32>>,
    /// Each duplicate of an object's instance by that object: a duplicate's
    /// own pick is its spot.
    pub stand_ins: ObjectStandIns,
    /// The fade and the sphere of each duplicate of an object's instance.
    /// The forward pass stipples an object by its own byte (Halo 4 Sapien
    /// 0x140C7E960, H2AMP Sapien 0x140C7CFD0) and a structure instance
    /// whole (Halo 4 Sapien 0x140C31BA0).
    fades: HashMap<u32, (FadeRange, BoundingSphere)>,
    /// Per spot, its place in the clusters' lists; empty where no level
    /// listed them.
    pub listings: Vec<H4LightListing>,
}

impl H4ForwardLights {
    /// Duplicates placed, over every spot.
    pub fn duplicates(&self) -> usize {
        self.reached.iter().map(Vec::len).sum()
    }

    /// Place a duplicate of each of `candidates` for each spot that reaches
    /// it.
    fn place(&mut self, scene: &mut Scene, candidates: &[(u32, BoundingSphere)]) {
        for (k, (spot, reached)) in self.spots.iter().zip(&mut self.reached).enumerate() {
            for (index, sphere) in candidates {
                let original = &scene.instances[*index as usize];
                if spot.ignore_objects && original.tags.intersects(DrawableTags::OBJECT) {
                    continue;
                }
                if !spot.reaches(sphere) {
                    continue;
                }
                let duplicate = Instance { tags: original.tags.union(FORWARD_TAGS), pick: PickId::new(FORWARD_PICK_KIND, k as u32), ..original.clone() };
                let placed = scene.instances.len() as u32;
                reached.push(placed);
                self.stand_ins.stand_in(placed, original.pick);
                if original.tags.intersects(DrawableTags::OBJECT) {
                    self.fades.insert(placed, (original.fade, *sphere));
                }
                scene.instances.push(duplicate);
            }
        }
    }

    /// These spots after an edit of the level's objects, already in `scene`:
    /// an edited object is lit by the spots that reach it now. The spots are
    /// the level's own and stay.
    pub fn edited(&self, scene: &mut Scene, edits: &ObjectEdits) -> Self {
        let mut out = self.clone();
        for reached in &mut out.reached {
            self.stand_ins.drop_edited(edits, reached);
        }
        let edited = candidates(scene, true, |instance| matches!(instance.pick.decode(), Picked::Object(object) if edits.of(Some(object)).is_some()));
        out.place(scene, &edited);
        out
    }

    /// `view`'s forward stage: the shown objects' and structure's duplicates
    /// of every spot the view collects whose reach is in view and whose
    /// camera fade lets light through; `None` when no spot shows.
    pub fn stage(&self, view: View) -> Option<StageDesc> {
        let frustum = view.frustum();
        let mut instances = Vec::new();
        for (k, (spot, reached)) in self.spots.iter().zip(&self.reached).enumerate() {
            let collected = self.listings.get(k).is_none_or(H4LightListing::draws);
            if !collected || reached.is_empty() || spot.camera_fade(view.position) <= 0.0 || sphere_test(&frustum, &spot.sphere()) == SphereTest::Outside {
                continue;
            }
            instances.extend(self.stand_ins.shown(reached).into_iter().map(|(index, whole)| {
                let alpha = self.fades.get(&index).map_or(whole, |(fade, sphere)| fade.drawn(&view, sphere));
                (index, alpha)
            }));
        }
        (!instances.is_empty()).then(|| forward_stage(view, instances))
    }

    /// Request every built receiver, including spots outside the first
    /// camera's frustum or fade range. Keep each spot's own receiver indices
    /// so the material resolves that spot's gobo.
    pub(crate) fn preload_stage(&self, view: View) -> Option<StageDesc> {
        let instances: Vec<_> = self.reached.iter().flatten().map(|&i| (i, 1.0)).collect();
        (!instances.is_empty()).then(|| forward_stage(view, instances))
    }
}

/// The forward stage from `view` over `instances`: the duplicates' opaque
/// parts on [`SPOTLIGHT`], into the light, depth tested read-only.
pub fn forward_stage(view: View, instances: Vec<(u32, f32)>) -> StageDesc {
    StageDesc {
        name: "forward lights",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: FORWARD_SELECT, pass: PassFilter::Opaque },
        entry: SPOTLIGHT,
        depth_read_only: true,
        view: Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}


/// Whether the mesh contributes an opaque part to the forward pass.
fn candidate_mesh(scene: &Scene, mesh: &MeshDesc) -> bool {
    mesh.parts.iter().any(|part| {
        part.kind == crate::render::render_mesh::PartKind::Opaque
            && scene.materials.get(part.material.0 as usize).is_some_and(|m| m.passes.pass(SPOTLIGHT, VertexKind::World).is_some())
    })
}

/// Every instance of `scene` each spot reaches, placed again for it (module
/// doc). The duplicates are appended; the caller names them.
pub fn h4_forward_layer(scene: &mut Scene, spots: &[H4ForwardSpot]) -> H4ForwardLights {
    let cached = !frame_caches_off("campaign_h4_lights");
    if cached && spots.is_empty() {
        return H4ForwardLights::default();
    }
    let mut lights = H4ForwardLights { spots: Arc::from(spots), reached: vec![Vec::new(); spots.len()], ..H4ForwardLights::default() };
    let every = candidates(scene, cached, |_| true);
    lights.place(scene, &every);
    lights
}

/// The instances of `scene` that `takes` and a spot can light, with their
/// spheres.
fn candidates(scene: &Scene, cached: bool, takes: impl Fn(&Instance) -> bool) -> Vec<(u32, BoundingSphere)> {
    let mut eligible = if cached { vec![None; scene.meshes.len()] } else { Vec::new() };
    scene
        .instances
        .iter()
        .enumerate()
        .filter_map(|(i, instance)| {
            if instance.tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY).union(FORWARD_SELECT))
                || !instance.tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT))
                || !takes(instance)
            {
                return None;
            }
            let mesh_index = instance.mesh.0 as usize;
            let mesh = scene.meshes.get(mesh_index)?;
            let qualifies = if cached {
                *eligible[mesh_index].get_or_insert_with(|| candidate_mesh(scene, &mesh.desc))
            } else {
                candidate_mesh(scene, &mesh.desc)
            };
            if !qualifies {
                return None;
            }
            Some((i as u32, mesh.desc.bounds.transformed(&instance.transform).sphere()))
        })
        .collect()
}

/// The spot a draw's instance stands for, if it is a duplicate.
pub fn spot_of(instance: Option<&Instance>) -> Option<usize> {
    let instance = instance?;
    if !instance.tags.intersects(FORWARD_SELECT) {
        return None;
    }
    match instance.pick.decode() {
        Picked::Other(kind, index) if kind == FORWARD_PICK_KIND => Some(index as usize),
        _ => None,
    }
}

/// A level's globals with the forward spots' constants for their duplicates
/// (module doc).
pub struct H4ForwardGlobals {
    pub inner: Arc<dyn H4LevelGlobals>,
    pub spots: Arc<[H4ForwardSpot]>,
    /// Per spot, its gobo's texture (`ps_dynamic_light_texture`).
    pub gobos: Arc<[Option<MaterialTexture>]>,
}

impl H4ForwardGlobals {
    /// `inner` wrapped when the level has spots, else `inner` itself.
    #[cfg(test)]
    pub fn wrap(inner: Arc<dyn H4LevelGlobals>, spots: &Arc<[H4ForwardSpot]>) -> Arc<dyn H4LevelGlobals> {
        Self::wrap_with_gobos(inner, spots, &Arc::from(Vec::new()))
    }

    /// `Self::wrap` with each spot's gobo texture ([`forward_gobo_textures`]).
    pub fn wrap_with_gobos(inner: Arc<dyn H4LevelGlobals>, spots: &Arc<[H4ForwardSpot]>, gobos: &Arc<[Option<MaterialTexture>]>) -> Arc<dyn H4LevelGlobals> {
        if spots.is_empty() { inner } else { Arc::new(Self { inner, spots: Arc::clone(spots), gobos: Arc::clone(gobos) }) }
    }
}

/// The sampler `setup_gobo_sampler` (X `0x83AE3158`) gives a gobo:
/// `Tile Behavior` Clamp → clamp, Repeat → wrap, Mirror → mirror; filter
/// trilinear.
pub fn gobo_sampler(tile: Halo4GoboTile) -> crate::rasterizer::rasterizer_sampler_state_cache::SamplerState {
    let address = match tile {
        Halo4GoboTile::Clamp => wgpu::AddressMode::ClampToEdge,
        Halo4GoboTile::Repeat => wgpu::AddressMode::Repeat,
        Halo4GoboTile::Mirror => wgpu::AddressMode::MirrorRepeat,
    };
    crate::rasterizer::rasterizer_sampler_state_cache::SamplerState { address: [address; 3], filter: crate::rasterizer::rasterizer_sampler_state_cache::Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] }
}

/// The spots with each gobo whose bitmap does not load (`exists` false)
/// cleared, and each remaining gobo's texture (image 0), by spot.
pub fn forward_gobo_textures(
    spots: &[H4ForwardSpot],
    source: &blam_tags::tag_file_backends::TagSource,
    exists: impl Fn(&str) -> bool,
) -> (Vec<H4ForwardSpot>, Vec<Option<MaterialTexture>>) {
    use crate::render::views::render_player_view_halo4::H4Bitmap;
    use crate::render::views::render_player_view::BitmapSource;
    let mut kept = spots.to_vec();
    let mut textures = Vec::with_capacity(spots.len());
    for spot in &mut kept {
        if spot.gobo.as_ref().is_some_and(|gobo| !exists(gobo.path.as_str())) {
            spot.gobo = None;
        }
        textures.push(spot.gobo.as_ref().map(|gobo| {
            let bitmap = BitmapSource { source: source.clone(), path: gobo.path.clone(), image: 0, kind: blam_shade::interface::TextureKind::D2 };
            H4Bitmap(bitmap).texture(gobo_sampler(gobo.tile))
        }));
    }
    (kept, textures)
}

/// A spot's own names (module doc); `None` for any other.
pub fn spot_value(spot: &H4ForwardSpot, name: &str, eye: [f32; 3]) -> Option<Gen3Value> {
    match name {
        "ps_dynamic_lights" => Some(Gen3Value::FloatArray(spot.registers(spot.camera_fade(eye)).to_vec())),
        "ps_dynamic_light_shadowing" => Some(Gen3Value::Integer(0)),
        "ps_dynamic_light_gobo" => Some(Gen3Value::Integer(i32::from(spot.gobo.is_some()))),
        "ps_dynamic_light_gobo_rotation" => spot.gobo.as_ref().map(|gobo| Gen3Value::FloatArray(gobo.rotation())),
        _ => None,
    }
}

impl H4LevelGlobals for H4ForwardGlobals {
    fn global(&self, name: &str, view: &View, instance: Option<&Instance>) -> Option<Gen3Value> {
        if let Some(spot) = spot_of(instance).and_then(|k| self.spots.get(k))
            && let Some(value) = spot_value(spot, name, view.position)
        {
            return Some(value);
        }
        self.inner.global(name, view, instance)
    }

    fn texture(&self, name: &str, instance: Option<&Instance>) -> Option<MaterialTexture> {
        if name == "ps_dynamic_light_texture"
            && let Some(texture) = spot_of(instance).and_then(|k| self.gobos.get(k)).and_then(Option::as_ref)
        {
            return Some(texture.clone());
        }
        self.inner.texture(name, instance)
    }

    fn object_change_colors(&self, instance: Option<&Instance>) -> Option<([[f32; 3]; 4], u8)> {
        self.inner.object_change_colors(instance)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_states::{PassState, ShaderId, VertexLayoutId};
    use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
    use crate::render::render_mesh::{MeshEntry, MeshPart, PartKind};
    use crate::render::render_visibility_publish::HidingProbe;
    use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialPasses, PassRef};
    use blam_tags::math::real_math::Aabb;
    use blam_sim::structures::structure_lighting_info_halo4::Halo4LightDefinition;
    use blam_sim::visibility::hidden_objects::HiddenObjects;

    fn light(light_type: Halo4LightType, screenspace: bool, artistic: bool) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 3,
            position: [1.0, 2.0, 3.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            light_type,
            definition: Halo4LightDefinition {
                light_type,
                screenspace,
                artistic,
                attenuation_start: 2.0,
                attenuation_end: 10.0,
                inner_cone: 30.0,
                outer_cone: 60.0,
                specular: true,
                diffuse: true,
                ..Halo4LightDefinition::default()
            },
            colour: [2.0, 1.0, 0.5],
            screen_space: light_type == Halo4LightType::Point || screenspace,
        }
    }






    /// A spot naming a gobo sets `ps_dynamic_light_gobo` and hands its rows
    /// to the `float4x3` by column (HLSL row `i` holds element `i` of each
    /// row); one whose bitmap does not load is cleared (the control), and
    /// so reads no gobo.
    #[test]
    fn a_forward_gobo_sets_its_bit_and_rotation() {
        let mut lit = light(Halo4LightType::Spot, false, true);
        lit.definition.gobo = Some(blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "levels\\g".into() });
        let spot = H4ForwardSpot::of(&lit).expect("a spot");
        let gobo = spot.gobo.clone().expect("the gobo is read");
        assert_eq!(gobo.rows, blam_sim::objects::object_lights_halo4::gobo_rows(&lit));
        let rotation = gobo.rotation();
        assert_eq!(rotation.len(), 4);
        assert_eq!(rotation[3], [gobo.rows[0][3], gobo.rows[1][3], gobo.rows[2][3], 0.0]);
        assert_eq!(rotation[0][2], gobo.rows[2][0]);
        assert_eq!(spot_value(&spot, "ps_dynamic_light_gobo", [0.0; 3]), Some(Gen3Value::Integer(1)));
        assert!(matches!(spot_value(&spot, "ps_dynamic_light_gobo_rotation", [0.0; 3]), Some(Gen3Value::FloatArray(rows)) if rows.len() == 4));
        let source = blam_tags::tag_file_backends::TagSource::SingleFile { path: std::path::PathBuf::from("/nowhere") };
        let (kept, textures) = forward_gobo_textures(std::slice::from_ref(&spot), &source, |_| false);
        assert!(kept[0].gobo.is_none() && textures[0].is_none());
        assert_eq!(spot_value(&kept[0], "ps_dynamic_light_gobo", [0.0; 3]), Some(Gen3Value::Integer(0)));
        assert_eq!(spot_value(&kept[0], "ps_dynamic_light_gobo_rotation", [0.0; 3]), None);
        let (kept, textures) = forward_gobo_textures(std::slice::from_ref(&spot), &source, |_| true);
        assert!(kept[0].gobo.is_some() && textures[0].is_some());
    }

    /// A duplicate answers its spot's constants; the original instance (the
    /// control) is handed to the level's globals.
    #[test]
    fn a_duplicate_reads_its_spot() {
        struct Level;
        impl H4LevelGlobals for Level {
            fn global(&self, name: &str, _: &View, _: Option<&Instance>) -> Option<Gen3Value> {
                (name == "ps_dynamic_lights").then_some(Gen3Value::Integer(7))
            }
        }
        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a spot");
        let spots: Arc<[H4ForwardSpot]> = Arc::from(vec![spot.clone(), spot]);
        let globals = H4ForwardGlobals::wrap(Arc::new(Level), &spots);
        let original = Instance {
            mesh: crate::render::render_mesh::MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: crate::render::render_instance::InstanceLighting::None,
            cubemap: None,
            fade: Default::default(),
            cluster: None,
            tags: DrawableTags::INSTANCE,
            pick: PickId(4),
        };
        let duplicate = Instance { tags: original.tags.union(FORWARD_TAGS), pick: PickId::new(FORWARD_PICK_KIND, 1), ..original };
        let view = View::default();
        assert!(matches!(globals.global("ps_dynamic_lights", &view, Some(&duplicate)), Some(Gen3Value::FloatArray(rows)) if rows.len() == 5));
        assert_eq!(globals.global("ps_dynamic_light_shadowing", &view, Some(&duplicate)), Some(Gen3Value::Integer(0)));
        assert_eq!(globals.global("ps_dynamic_light_gobo", &view, Some(&duplicate)), Some(Gen3Value::Integer(0)), "no gobo named");
        assert_eq!(globals.global("ps_dynamic_lights", &view, Some(&original)), Some(Gen3Value::Integer(7)), "the original reads the level's");
        assert_eq!(spot_of(Some(&duplicate)), Some(1));
        assert_eq!(spot_of(Some(&original)), None);
        assert!(FORWARD_TAGS.intersects(DrawableTags::RIG), "duplicates are never culled into the frame's set");
        assert_eq!(DrawableTags::NAMED.iter().filter(|t| t.intersects(FORWARD_SELECT)).count(), 1, "the forward bit is its own");
    }

    /// Objects 0 and 1, both lit by one spot in view.
    pub(crate) fn hiding_probe(hidden: &HiddenObjects) -> HidingProbe {
        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let [x, y, z] = spot.position;
        let view = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: x - 5.0, y, z }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let mut lights = H4ForwardLights { spots: Arc::from([spot]), reached: vec![vec![0, 1]], ..H4ForwardLights::default() };
        lights.stand_ins.follow(hidden);
        for object in 0..2 {
            lights.stand_ins.stand_in(object, PickId::object(object));
        }
        HidingProbe::new("forward lights", move |_| {
            let drawn = lights.stage(view).and_then(|stage| stage.view?.visible.clone());
            drawn.iter().flat_map(|visible| &visible.instances).map(|&(instance, _)| instance).collect()
        })
    }

    /// A spot the walk does not collect re-draws nothing. Control: it does
    /// with every cluster shown.
    #[test]
    fn a_forward_spot_the_view_does_not_collect_draws_nothing() {
        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let [x, y, z] = spot.position;
        let view = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: x - 5.0, y, z }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let lists = crate::render::render_lights_halo4::lists_for_tests(2);
        let listings = (0..2).map(|index| H4LightListing::new(&lists, index)).collect();
        let lights = H4ForwardLights { spots: Arc::from([spot.clone(), spot]), reached: vec![vec![31], vec![32]], listings, ..H4ForwardLights::default() };
        let drawn = || lights.stage(view).map(|stage| stage.view.unwrap().visible.as_ref().unwrap().instances.clone());
        assert_eq!(drawn(), Some(vec![(31, 1.0), (32, 1.0)]));
        lists.collect(Some(&[(0, 1)]), &|_, _| true);
        assert_eq!(drawn(), Some(vec![(32, 1.0)]));
        lists.collect(Some(&[]), &|_, _| true);
        assert_eq!(drawn(), None);
    }

    /// A spot lights what is left of a fading object: its duplicate draws at
    /// the object's own fade. A structure instance is lit whole.
    #[test]
    fn a_forward_spot_lights_an_object_under_its_fade() {
        use blam_sim::visibility::visibility_collection::DistanceFade;

        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let [x, y, z] = spot.position;
        let view = blam_sim::camera::flying_camera::FlyingCamera { position: blam_tags::math::RealPoint3d { x: x - 5.0, y, z }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 }.view([640, 360]);
        let sphere = BoundingSphere { center: spot.position, radius: 1.0 };
        let fade = FadeRange { distance: Some(DistanceFade::Linear { begin: 4.0, disappear: 6.0 }), root: Some(sphere), ..FadeRange::default() };
        let original = |tags, pick| Instance {
            mesh: crate::render::render_mesh::MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: crate::render::render_instance::InstanceLighting::None,
            cubemap: None,
            fade,
            cluster: None,
            tags,
            pick,
        };
        let mut scene = Scene { instances: vec![original(DrawableTags::OBJECT, PickId::object(0)), original(DrawableTags::INSTANCE, PickId::instance(0))], ..Scene::default() };
        let mut lights = H4ForwardLights { spots: Arc::from([spot]), reached: vec![Vec::new()], ..H4ForwardLights::default() };
        lights.place(&mut scene, &[(0, sphere), (1, sphere)]);
        let lit = lights.stage(view).and_then(|stage| stage.view?.visible.clone()).expect("the spot is in view").instances;
        assert_eq!(lit.iter().map(|&(index, _)| index).collect::<Vec<_>>(), [2, 3]);
        assert!((lit[0].1 - 0.5).abs() < 1e-3, "{lit:?}");
        assert_eq!(lit[1].1, 1.0);
    }

    /// Draws in the forward pass alone.
    struct Lit;

    impl MaterialPasses for Lit {
        fn pass(&self, entry: EntryName, _: VertexKind) -> Option<PassRef> {
            (entry == SPOTLIGHT).then(|| PassRef { vertex: ShaderId(0), fragment: None, layout: VertexLayoutId(0), interface: None, state: PassState::default() })
        }
    }

    /// A spot lights an object brought under it, and no longer one that left
    /// or is gone; what no edit touched keeps its duplicate.
    #[test]
    fn a_forward_spot_lights_what_an_edit_brings_under_it() {
        use blam_sim::objects::object_edits::{ObjectEdit, ObjectMove};
        use blam_tags::math::matrix_math::translation;

        let spot = H4ForwardSpot::of(&light(Halo4LightType::Spot, false, true)).expect("a forward spot");
        let [x, y, z] = spot.position;
        let (under, away) = (translation([x, y, z - 4.0]), translation([x + 100.0, y, z]));
        let at = |transform, tags, pick| Instance {
            mesh: crate::render::render_mesh::MeshId(0),
            transform,
            lighting: crate::render::render_instance::InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick,
        };
        let part = MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind: PartKind::Opaque, sort: None };
        let desc = MeshDesc {
            layout: placeholder_layout(),
            vertices: Arc::from(Vec::<u8>::new()),
            indices: Arc::from(vec![0, 1, 2]),
            parts: vec![part],
            streams: Vec::new(),
            bounds: Aabb { min: [-0.5; 3], max: [0.5; 3] },
        };
        let mut scene = Scene {
            meshes: vec![MeshEntry { desc }],
            materials: vec![MaterialEntry { passes: Arc::new(Lit) }],
            instances: vec![
                at(under, DrawableTags::OBJECT, PickId::object(0)),
                at(under, DrawableTags::OBJECT, PickId::object(1)),
                at(away, DrawableTags::OBJECT, PickId::object(2)),
                at(under, DrawableTags::INSTANCE, PickId::instance(0)),
            ],
            ..Scene::default()
        };
        let loaded = h4_forward_layer(&mut scene, &[spot]);
        assert_eq!(loaded.reached, [vec![4, 5, 6]]);

        // Object 0 leaves, 1 is gone and 2 comes.
        let mut edits = ObjectEdits::default();
        edits.insert(0, ObjectEdit::Moved(ObjectMove(translation([100.0, 0.0, 4.0]))));
        edits.insert(1, ObjectEdit::Gone);
        edits.insert(2, ObjectEdit::Moved(ObjectMove(translation([-100.0, 0.0, -4.0]))));
        scene.instances[0].transform = away;
        scene.instances[1].tags = DrawableTags(0);
        scene.instances[2].transform = under;
        let edited = loaded.edited(&mut scene, &edits);
        assert_eq!(edited.reached, [vec![6, 7]]);
        assert_eq!((scene.instances.len(), scene.instances[7].transform), (8, under));
        assert_eq!(loaded.reached, [vec![4, 5, 6]], "the loaded table is what an undo shows");
    }

    #[test]
    fn preload_keeps_forward_receivers_beyond_camera_fade() {
        let mut lit = light(Halo4LightType::Spot, false, true);
        lit.position = [0.0, 0.0, 1000.0];
        lit.definition.camera_fade = (1.0, 2.0);
        let spot = H4ForwardSpot::of(&lit).expect("a forward spot");
        let lights = H4ForwardLights { spots: Arc::from([spot]), reached: vec![vec![31, 32]], ..H4ForwardLights::default() };
        let view = View::default();
        assert!(lights.stage(view).is_none());
        let stage = lights.preload_stage(view).expect("the hidden forward pass");
        assert_eq!(stage.entry, SPOTLIGHT);
        assert_eq!(stage.view.unwrap().visible.as_ref().unwrap().instances, [(31, 1.0), (32, 1.0)]);
    }
}
