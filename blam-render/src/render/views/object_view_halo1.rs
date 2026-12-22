//! Halo CE's object frame on the wgpu renderer: the GL preview's dx9
//! drawing of a CE model (`dx9/render.rs` `Dx9Pipeline::shade`,
//! `draw_dx9_passes` with `ce/render.rs`'s hooks) as a [`FrameDesc`], and
//! the object preview's model built into a [`Scene`] of
//! [`CePassMaterial`]s, so the GL preview is its pixel oracle (as B-5's
//! Halo 3 and R-B's Reach object frames).
//!
//! The GL frame for a CE model with Game Shaders and the default lights:
//! the scene target cleared to the background (RGBA8, alpha 1); the frame
//! copied (`copy_dx9_frame`); the shaders' opaque layer
//! (`Dx9Layer::Lightmap`, every pass of each visible batch in batch
//! order), or with Active Camo on and a material whose camo passes build
//! (`dx9_camo_on`), the camo layer (`Dx9Layer::ActiveCamo`) in its place;
//! then the transparents sorted far to near from each part's centroid on
//! its node, with the object's sprite groups sorted in among them
//! (`draw_ce_transparents`; [`crate::render::render_transparents_halo1`]), or drawn after
//! them in their own order when the batches carry no sort point
//! (`draw_own_sprites`). Halo CE has no bloom, no tone map and no
//! composite: the passes draw the picture itself, so the stages here draw
//! straight into the LDR target.
//!
//! `ce_object_scene_with_features` adds what moves (SW-CE): the flags'
//! cloth stepped to the frame (`move_ce_flags`, into the mesh's vertices,
//! so a scene with flags is built again each frame), and the sprite slots
//! [`CeObjectScene::bake_at`] deals each frame's effects, particle systems,
//! glows, contrails, lightning, antennas and light volumes to; the lights
//! the effects make light the passes that frame (`ce_point_lights_with`);
//! then, last (SW-SP), the lens flares of the object's lights and of the
//! lights its effects made (`draw_flares`, [`crate::render::render_lens_flares_halo1::object`]) in
//! their own stage, the depth read for their occlusion.
//! `ce_object_scene` is the model alone.
//!
//! Not ported here (the gates drop each from both pictures or do not turn
//! it on): the slots' own draw of a material with no linked passes (left
//! out and noted; with camo on, a material without camo passes too). The
//! self shadow changes nothing of a CE model in the
//! GL preview: `draw_dx9_shadow` draws the `ShadowCaster` and `ShadowMask`
//! layers and redraws `ObjectLightmap`, `LightDiffuse` and `LightSpecular`
//! under its stencil, and CE's shaders fill none of them (only
//! `Lightmap`, `ActiveCamo` and `Transparent`). The object path without
//! the default lights (`Dx9Layer::ObjectLightmap`, empty for CE: its
//! materials then draw through the slots) is left out.

use std::collections::HashMap;
use std::sync::Arc;

use crate::render_methods::render_method_submit_halo1::materials::CeObjectValues;
use crate::render_methods::render_method_submit_halo1::materials::CePassMaterial;
use crate::render_methods::render_method_submit_halo1::materials::DECAL;
use crate::render_methods::render_method_submit_halo1::materials::FRAME_COPY;
use crate::render_methods::render_method_submit_halo1::materials::OPAQUE;
use crate::render_methods::render_method_submit_halo1::materials::TRANSPARENT;
use crate::render::render_lens_flares_halo1::object::CE_OBJECT_FLARES;
use crate::render::render_lens_flares_halo1::object::CE_OBJECT_FLARES_STAGE;
use crate::render::render_lens_flares_halo1::object::ce_flare_quads;
use crate::render::render_transparents_halo1::CeSpriteFeed;
use crate::render::render_transparents_halo1::CeSpriteSlots;
use crate::render::render_transparents_halo1::SPRITES;
use crate::render::render_transparents_halo1::add_sprite_slots;
use crate::render::render_sprite_dx9::QuadSlots;
use crate::render::render_sprite_dx9::add_quad_slots;
use crate::render::render_sprite_dx9::quad_stage;
use blam_sim::objects::lights_halo1::CeLight;
use crate::rasterizer::rasterizer_shader_definitions_halo1::OBJECT_BONES;
use blam_sim::models::models::RenderModelVertex;
use blam_sim::render::render_transparents_dx9::sort_points;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use crate::rasterizer::DEPTH_CLEAR;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render::render_instance::DrawableTags;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::{ObjectSortPose, Scene};
use crate::render::render_mesh::SortPoint;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;

/// Halo CE's object frame: cleared to `background`, the frame copied, the
/// opaque passes, the blended passes of the opaque layer, the transparents
/// back to front (the sprite groups sorted in), then the sprite groups that
/// are not sorted in, in their own order, then the lens flares (the depth
/// attached read-only), all into the LDR target.
pub fn ce_object_frame(background: [f32; 3]) -> FrameDesc {
    let [r, g, b] = background.map(f64::from);
    let scene = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let objects = |pass| Select { tags: DrawableTags::OBJECT, pass };
    let draw = |name, entry, pass, order| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: scene.clone(),
        select: objects(pass),
        entry,
        order,
        ..StageDesc::default()
    };
    FrameDesc {
        targets: vec![TargetDesc { name: "frame copy", format: wgpu::TextureFormat::Rgba8Unorm, size: None }],
        stages: vec![
            StageDesc {
                name: "clear",
                kind: StageKind::Clear,
                targets: scene.clone(),
                clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
                ..StageDesc::default()
            },
            StageDesc { name: "frame copy", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: FRAME_COPY.index() }, ..StageDesc::default() },
            draw("opaque", OPAQUE, PassFilter::Opaque, DrawOrder::StateSorted),
            draw("decals", DECAL, PassFilter::Opaque, DrawOrder::StateSorted),
            draw("transparents", TRANSPARENT, PassFilter::Transparent, DrawOrder::BackToFront),
            draw("sprites", SPRITES, PassFilter::Transparent, DrawOrder::BackToFront),
            quad_stage(CE_OBJECT_FLARES_STAGE, CE_OBJECT_FLARES),
        ],
        shaders: Vec::new(),
    }
}

/// The preview's vertices as the 88-byte records the object stages read
/// (`skinned_layout`: `RenderModelVertex`'s own fields in order). A
/// vertex weighted to a node past [`OBJECT_BONES`] is refused.
pub fn object_vertices(vertices: &[RenderModelVertex]) -> Result<Vec<u8>, String> {
    for vertex in vertices {
        for (index, weight) in vertex.node_indices.iter().zip(vertex.node_weights) {
            if weight > 0.0 && index.max(0.0) as usize >= OBJECT_BONES {
                return Err(format!("a vertex weighted to node {index}, past the {OBJECT_BONES} the stages hold"));
            }
        }
    }
    Ok(crate::rasterizer::rasterizer_vertex_definitions::skinned_vertex_bytes(vertices))
}

/// An object preview's model as a scene of CE pass materials.
pub struct CeObjectScene {
    pub scene: Scene,
    sort_pose: Option<Arc<ObjectSortPose>>,
    /// Each scene material, with the preview material it draws.
    pub materials: Vec<(usize, Arc<CePassMaterial>)>,
    pub notes: Vec<String>,
    /// The sprite slots, in a scene built with the object's features.
    pub sprites: Option<CeSpriteSlots>,
    /// The lens flares' slots, likewise (SW-SP).
    pub flares: Option<QuadSlots>,
}

/// The model `frame` shows as one mesh placed once, tagged `OBJECT`: each
/// visible batch a part per pass of its material's opaque layer (the camo
/// layer when camouflaged) and of its transparent layer, in pass order. A
/// material whose passes do not all build is left out (the GL preview draws
/// it through its slots then) and noted.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
pub fn ce_object_scene(frame: &ModelGpuFrame) -> Result<CeObjectScene, String> {
    build_object_scene(frame, None)
}

/// [`ce_object_scene`] with what the object brings that moves (module
/// doc): its flags stepped to the frame into the mesh, and the sprite slots
/// (`SPRITES` drawn in their own stage, or `TRANSPARENT` sorted in when the
/// batches carry sort points: `ce_sorts_transparents`). The flags' and the
/// sprites' simulations run on in the slots' feed from frame to frame.
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
pub fn ce_object_scene_with_features(frame: &ModelGpuFrame) -> Result<CeObjectScene, String> {
    ce_object_scene_after(frame, None)
}

/// `ce_object_scene_with_features` built again over `previous` (a scene
/// with flags is built each frame, their cloth in its mesh): its feed, and
/// so its flags', effects' and widgets' simulations, carry on into the new
/// scene, as the GL preview's slot keeps them, unless the frame's sorting
/// of the groups changed.
pub fn ce_object_scene_after(frame: &ModelGpuFrame, previous: Option<&CeObjectScene>) -> Result<CeObjectScene, String> {
    let sorted_in = crate::render::render_transparents_halo1::sort::ce_sorts_transparents(frame);
    let feed = previous
        .and_then(|scene| scene.sprites.as_ref())
        .map(|slots| Arc::clone(&slots.feed))
        .filter(|feed| feed.sorted_in() == sorted_in)
        .unwrap_or_else(|| Arc::new(CeSpriteFeed::new(sorted_in)));
    let mut scratch = Scene::default();
    let slots = add_sprite_slots(&mut scratch, if sorted_in { TRANSPARENT } else { SPRITES }, feed);
    let flares = add_quad_slots(&mut scratch, CE_OBJECT_FLARES, "ce object flares");
    let mut built = build_object_scene(frame, Some(&slots))?;
    // The slots after the model: its instance first, as the GL preview's
    // sort takes the parts before the groups.
    let material_base = built.scene.materials.len() as u32;
    let mesh_base = built.scene.meshes.len() as u32;
    let instance_base = built.scene.instances.len() as u32;
    let Scene { meshes, instances, materials, .. } = scratch;
    built.scene.materials.extend(materials);
    for mut mesh in meshes {
        for part in &mut mesh.desc.parts {
            part.material = MaterialId(part.material.0 + material_base);
        }
        built.scene.meshes.push(mesh);
    }
    for mut instance in instances {
        instance.mesh = MeshId(instance.mesh.0 + mesh_base);
        built.scene.instances.push(instance);
    }
    built.sprites = Some(CeSpriteSlots { instance: instance_base + slots.instance, ..slots });
    built.flares = Some(QuadSlots { instance: instance_base + flares.instance, ..flares });
    Ok(built)
}

/// The camo layer's passes of each material whose camo passes all build,
/// `None` for the rest: `dx9_material_ready(.., ActiveCamo)`.
fn camo_passes(frame: &ModelGpuFrame, layout_id: crate::rasterizer::VertexLayoutId) -> Vec<Option<Vec<Dx9DrawPass>>> {
    let Some(textures) = frame.textures.as_ref() else { return Vec::new() };
    textures
        .iter()
        .map(|resolved| {
            let passes = &resolved.dx9_layers[Dx9Layer::ActiveCamo as usize];
            let builds = !passes.is_empty() && passes.iter().all(|pass| CePassMaterial::new(pass.clone(), OPAQUE, layout_id, frame.show_backfaces).is_ok());
            builds.then(|| passes.clone())
        })
        .collect()
}

fn build_object_scene(frame: &ModelGpuFrame, features: Option<&CeSpriteSlots>) -> Result<CeObjectScene, String> {
    let textures = frame.textures.as_ref().ok_or("the preview's materials are not resolved")?;
    let layout = skinned_layout();
    let layout_id = layout.id();
    let mut notes = Vec::new();
    let mut materials: Vec<(usize, Arc<CePassMaterial>)> = Vec::new();
    // Per preview material: its opaque passes' scene materials, then its
    // transparent passes'.
    let mut by_preview: HashMap<usize, (Vec<MaterialId>, Vec<MaterialId>)> = HashMap::new();
    // `dx9_camo_on`: camo on, and some material's camo passes build.
    let camo = if frame.active_camo { camo_passes(frame, layout_id) } else { Vec::new() };
    let camouflaged = camo.iter().any(Option::is_some);
    if frame.active_camo && !camouflaged {
        notes.push("active camo is on but no material's camo passes build: the materials draw uncamouflaged".to_owned());
    }
    let opaque_layer = frame.dx9_lightmap_layer();
    for (index, resolved) in textures.iter().enumerate() {
        let outputs = frame.outputs_of(index);
        // `draw_dx9_layer`: a pass the camo hides (`hidden_by_camo`: a
        // transparent without `don't fade active-camouflage`, glass) is
        // left out while camouflaged (SW-H2CE: the cyborg's `light shield`
        // and `light shield generator` chicago shaders have `extra flags`
        // 0, so no `don't fade active-camouflage`: the GL hides them, and
        // the last run's 534 pixels drawn only here, bluer by 22 steps,
        // are where they drew over the camo).
        let shows = |pass: &&Dx9DrawPass| !(camouflaged && pass.hidden_by_camo) && pass.numeric.as_ref().is_none_or(|numeric| numeric.shows(&outputs));
        let mut built = (Vec::new(), Vec::new());
        let mut failed = None;
        let opaque_passes: &[Dx9DrawPass] = if camouflaged {
            // A material with no camo passes draws only its transparents
            // while camouflaged (they replace its slot), or else keeps to
            // the slots (left out here).
            camo.get(index).and_then(Option::as_ref).map_or(&[][..], Vec::as_slice)
        } else {
            resolved.dx9_layers[opaque_layer as usize].as_slice()
        };
        let opaque = opaque_passes.iter().filter(shows).map(|pass| (pass, if pass.blend.is_some() { DECAL } else { OPAQUE }, false));
        let transparent = resolved.dx9_layers[Dx9Layer::Transparent as usize].iter().filter(shows).map(|pass| (pass, TRANSPARENT, true));
        let mut made = Vec::new();
        for (pass, entry, is_transparent) in opaque.chain(transparent) {
            match CePassMaterial::new(pass.clone(), entry, layout_id, frame.show_backfaces) {
                Ok(material) => made.push((Arc::new(material), is_transparent)),
                Err(why) => {
                    failed = Some(why);
                    break;
                }
            }
        }
        if let Some(why) = failed {
            let path = frame.preview.materials.get(index).map_or("?", |m| m.shader_path.as_str());
            notes.push(format!("{path}: {why}"));
            continue;
        }
        for (material, is_transparent) in made {
            let id = MaterialId(materials.len() as u32);
            materials.push((index, material));
            if is_transparent { built.1.push(id) } else { built.0.push(id) }
        }
        // Passes that are all switched off (a shield the camo hides) still
        // take the material's place: it draws nothing.
        let has_passes = !(opaque_passes.is_empty() && resolved.dx9_layers[Dx9Layer::Transparent as usize].is_empty());
        if has_passes {
            by_preview.insert(index, built);
        }
    }
    let points = sort_points(&frame.preview);
    let mut parts = Vec::new();
    let mut sort_nodes = Vec::new();
    let mut left_out = 0;
    for &batch_index in &frame.visible_batches {
        let Some(batch) = frame.preview.batches.get(batch_index) else { continue };
        let Some((opaque, transparent)) = by_preview.get(&usize::from(batch.material_index)) else {
            left_out += 1;
            continue;
        };
        let part = |material: MaterialId, kind: PartKind, sort: Option<SortPoint>| MeshPart {
            index_start: batch.index_start,
            index_count: batch.index_count,
            material,
            kind,
            sort,
        };
        parts.extend(opaque.iter().map(|&material| part(material, PartKind::Opaque, None)));
        sort_nodes.resize(parts.len(), None);
        if !transparent.is_empty() {
            let (point, node) = match batch.sort_position {
                Some(sort) => (sort.point, Some(sort.node)),
                None => (points.get(batch_index).map_or(frame.camera.center, |(point, _)| *point), None),
            };
            let sort = Some(SortPoint { position: point, farther: 0.0, plane: None });
            parts.extend(transparent.iter().map(|&material| part(material, PartKind::Transparent, sort)));
            sort_nodes.resize(parts.len(), node);
        }
    }
    if parts.is_empty() && left_out > 0 {
        // Nothing of the model would draw: the GL preview draws it all
        // through its slots, which the host's plain object draw stands for.
        return Err(format!("none of the {left_out} visible batches has CE passes"));
    }
    if left_out > 0 {
        notes.push(format!("{left_out} visible batches have no CE passes here and are left out"));
    }
    // `move_ce_flags`: each flag's vertices as its cloth stands now, over
    // the loaded ones (`rewrite_vertices`: a run past the mesh is not
    // written).
    let moved = features.map(|slots| slots.feed.with_simulations(|simulations| simulations.move_flags(frame))).unwrap_or_default();
    let vertices = if moved.is_empty() {
        object_vertices(&frame.preview.vertices)?
    } else {
        let mut vertices = frame.preview.vertices.clone();
        for (first, cloth) in moved {
            if first + cloth.len() > vertices.len() {
                continue;
            }
            for (vertex, (position, normal)) in vertices[first..].iter_mut().zip(cloth) {
                vertex.position = position;
                vertex.normal = normal;
            }
        }
        object_vertices(&vertices)?
    };
    let bounds = Aabb { min: frame.preview.bounds_min, max: frame.preview.bounds_max };
    let mesh = MeshDesc { layout, vertices: Arc::from(vertices), indices: Arc::from(frame.preview.indices.as_slice()), parts, streams: Vec::new(), bounds };
    let mut scene = Scene {
        meshes: vec![MeshEntry { desc: mesh }],
        instances: vec![Instance {
            mesh: MeshId(0),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::object(0),
        }],
        objects: Vec::new(),
        materials: materials.iter().map(|(_, material)| MaterialEntry { passes: material.clone() }).collect(),
        constants: Default::default(),
        bounds,
        moving: Default::default(),
    };
    let sort_pose = scene.pose_sort_points(0, sort_nodes, frame.bones.clone());
    Ok(CeObjectScene { scene, sort_pose, materials, notes, sprites: None, flares: None })
}

impl CeObjectScene {
    pub fn register(&self, cache: &mut ShaderCache) {
        for (_, material) in &self.materials {
            material.register(cache);
        }
        for material in self.sprites.iter().flat_map(|slots| &slots.materials) {
            material.register(cache);
        }
        if let Some(flares) = &self.flares {
            flares.register(cache);
        }
    }

    /// The model, and the sprite slots when the scene has them (they follow
    /// the effects: no bounds to cull by).
    pub fn visible(&self) -> VisibleSet {
        VisibleSet { instances: (0..self.scene.instances.len() as u32).map(|instance| (instance, 1.0)).collect(), objects: Vec::new() }
    }

    /// `Self::bake` for a view `size` pixels across, with the object's
    /// features: the sprite slots' feed stepped to `frame` and dealt its
    /// runs, the passes lit by the lights the effects made this frame, and
    /// the lens flares of the object's lights and of those (`draw_flares`).
    pub fn bake_at(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        let points = self.sprites.as_ref().and_then(|slots| {
            slots.feed.bake(frame, size[0]);
            slots.feed.points()
        });
        if let Some(flares) = &self.flares {
            let made: Vec<CeLight> = self
                .sprites
                .as_ref()
                .map(|slots| slots.feed.with_simulations(|simulations| simulations.frame_lights.iter().map(|(_, _, light)| light.clone()).collect()))
                .unwrap_or_default();
            flares.feed.set(&ce_flare_quads(frame, &made));
        }
        self.bake_lit(frame, points.as_deref());
    }

    /// Every material's object values for `frame`, as `bind_dx9_uniforms`
    /// and `CePointBinds` take them from the frame for the material's owner:
    /// the pose, outputs, change colours, functions and time, the camera's
    /// light where the light follows the camera, the owner's point lights.
    #[cfg(any(test, feature = "test-support"))]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "used only by the macOS-only tests"))]
    pub fn bake(&self, frame: &ModelGpuFrame) {
        self.bake_lit(frame, None);
    }

    /// [`Self::bake`] with `points` in place of the frame's point lights
    /// (`CePointBinds::now`: the effects' lights with the object's).
    fn bake_lit(&self, frame: &ModelGpuFrame, points: Option<&[[[f32; 4]; CE_POINT_LIGHT_ROWS]]>) {
        if let Some(pose) = &self.sort_pose {
            pose.bake(frame.bones.clone());
        }
        let points = points.unwrap_or(frame.ce.points.as_slice());
        let light_direct = || frame.light_follows_camera.then(|| frame.dx9_object_light().map(|value| -value));
        let shared_light = (self.materials.len() > 1 && !crate::render::render::frame_caches_off("campaign_object_view")).then(light_direct);
        for (index, material) in &self.materials {
            let object = frame.preview.materials.get(*index).map_or(0, |known| known.object);
            material.set_object(CeObjectValues {
                bones: frame.bones.clone(),
                outputs: frame.outputs_of(*index),
                change_colors: frame.change_colors_of(*index),
                functions: frame.function_values_of(*index).cloned(),
                time: Some(frame.time),
                active_camo: frame.active_camo,
                light_direct: shared_light.unwrap_or_else(light_direct),
                points: points.get(usize::from(object)).copied().unwrap_or_default(),
                level_points: None,
                lighting: None,
                sky: false,
                object_functions: None,
                animation: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::render::views::object_view_halo1::*;

    /// Cleared, copied, opaque, decals, transparents back to front, then the
    /// sprites not sorted in, then the flares reading the depth, all into
    /// the LDR target; the copy goes into the frame's own target.
    #[test]
    fn the_ce_object_frame_draws_into_the_ldr_target() {
        let frame = ce_object_frame([0.1, 0.2, 0.3]);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["clear", "frame copy", "opaque", "decals", "transparents", "sprites", "flares"]);
        assert!(frame.stages[6].depth_read_only && frame.stages[6].entry == CE_OBJECT_FLARES, "the flares read the depth they are hidden by");
        assert!(!frame.stages[5].depth_read_only);
        assert!(matches!(frame.stages[1].kind, StageKind::Copy { from: 1, to: 3 }));
        assert_eq!(frame.stages[4].order, DrawOrder::BackToFront);
        assert_eq!(frame.stages[5].order, DrawOrder::BackToFront, "ties keep the groups' own order");
        assert_eq!((frame.stages[2].entry, frame.stages[3].entry, frame.stages[4].entry, frame.stages[5].entry), (OPAQUE, DECAL, TRANSPARENT, SPRITES));
        assert!(frame.stages.iter().skip(2).all(|stage| stage.targets.color == [TargetRef::Ldr]));
        assert_eq!(frame.targets[0].format, wgpu::TextureFormat::Rgba8Unorm, "the copy is the LDR target's format");
    }

    fn vertex(index: f32, weight: f32) -> RenderModelVertex {
        RenderModelVertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: [0.5, 0.25],
            tangent: [1.0, 0.0, 0.0],
            binormal: [0.0, 1.0, 0.0],
            node_indices: [index, 0.0, 0.0, 0.0],
            node_weights: [weight, 0.0, 0.0, 0.0],
        }
    }

    /// 88-byte records in the preview's field order; a weighted node past
    /// the stages' 64 is refused, an unweighted one is not.
    #[test]
    fn object_vertices_keep_the_preview_layout() {
        let bytes = object_vertices(&[vertex(3.0, 1.0)]).unwrap();
        assert_eq!(bytes.len(), 88);
        assert_eq!(skinned_layout().stride, 88);
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((float(24), float(56), float(72)), (0.5, 3.0, 1.0), "texcoord, first index, first weight");
        assert!(object_vertices(&[vertex(64.0, 1.0)]).is_err());
        assert!(object_vertices(&[vertex(64.0, 0.0)]).is_ok());
    }
}

