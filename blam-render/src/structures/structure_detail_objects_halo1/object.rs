//! A Halo CE `.detail_object_collection` opened on its own, on the wgpu
//! object view: the GL preview's patch drawn as a level draws its detail
//! objects (`detail_objects::ce_place_detail_instances`: the kit's
//! `detail_object_type0/1.vsh` and `eff_normal_tint_alpha_blend.psh`,
//! translated, blended over the frame).
//!
//! - **The collection**: read from its tag as the level's assembly reads a
//!   palette entry (`detail_collection_read`): its `collection type`, sprite
//!   plate, and each type's sequence, fades, size and its sequence's first
//!   frame and frame count in the plate.
//! - **Instances**: the preview's patch, each as a baked instance of layer
//!   0: `data` the type (high nibble) and frame (low), its colour to bytes,
//!   its cell `floor(position / 8)`.
//! - **What draws**: every instance of the shown types. [differs from the
//!   level: the game draws only the 27 cells about the camera; the GL
//!   preview drew the whole patch, as here.]
//! - **The frame**: clear to the background, then the detail objects'
//!   stage onto it.

use std::sync::Arc;

use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1DetailCollection, Halo1DetailType};
use blam_sim::structures::structure_detail_objects_halo1::DetailObjectInstance;
use blam_tags_definitions::runtime::TagReference;

use crate::structures::structure_detail_objects_halo1::level::CeDetailObjects;
use crate::structures::structure_detail_objects_halo1::level::DETAIL_OBJECTS;
use crate::structures::structure_detail_objects_halo1::level::DETAIL_TAG;
use crate::structures::structure_detail_objects_halo1::level::ce_place_detail_instances;
use crate::render::render_structure_halo1::CeStructureBuilder;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSet;
use crate::render::render::ModelGpuFrame;
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use crate::decorators::decorators::draw_from_direct_view;
use crate::decorators::decorators::shown_types;
use crate::rasterizer::DEPTH_CLEAR;
use crate::render::views::render_object_view::ObjectDraw;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use blam_tags::tag_file_backends::TagSource;

/// `frame`'s detail object collection, when it is one.
pub fn ce_collection(frame: &ModelGpuFrame) -> Option<&Arc<DecoratorSet>> {
    frame.preview.decorators.as_ref().filter(|set| set.halo_ce.is_some())
}

/// The collection as the level's assembly holds a palette entry, from its
/// tag at `path` and the GL preview's read of it (`plate`'s sequences).
pub fn assembly_collection(tag: &blam_tags::TagFile, path: &str, collection: &blam_sim::structures::detail_object_definitions_halo1::HaloCeCollection, fade: bool) -> Halo1DetailCollection {
    let root = tag.root();
    let sprite_plate = root.read_tag_ref_path("sprite plate").map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).map(|path| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path });
    let counts: Vec<usize> = collection.plate.sequences.iter().map(Vec::len).collect();
    let types = collection
        .types
        .iter()
        .map(|kind| Halo1DetailType {
            name: kind.name.clone(),
            sequence_index: i16::try_from(kind.sequence).unwrap_or(0),
            near_fade_distance: fades(kind, fade).0,
            far_fade_distance: fades(kind, fade).1,
            size: kind.size,
            minimum_color: kind.colors[0],
            maximum_color: kind.colors[1],
            first_frame: counts.iter().take(kind.sequence).sum(),
            frame_count: counts.get(kind.sequence).copied().unwrap_or(0),
        })
        .collect();
    let screen_facing = root.read_enum_option("collection type").is_none_or(|name| name.eq_ignore_ascii_case("screen-facing"));
    Halo1DetailCollection { tag: TagReference { group: Some(u32::from_be_bytes(*b"dobc")), path: path.to_owned() }, screen_facing, sprite_plate, types }
}

/// A type's near and far fade as the material reads them: the type's own
/// with the Distance card's fade on; off, none (equal distances, which
/// `detail_material` writes as whole: `c19 + type` = (1, 0)), as the GL
/// preview's `type_data` holds it whole.
pub fn fades(kind: &blam_sim::structures::detail_object_definitions_halo1::DetailType, fade: bool) -> (f32, f32) {
    if fade { (kind.near_fade, kind.far_fade) } else { (0.0, 0.0) }
}

/// The preview's instances of the `shown` types as baked instances of
/// layer 0 (module doc).
pub fn baked_instances(collection: &blam_sim::structures::detail_object_definitions_halo1::HaloCeCollection, shown: &[bool]) -> Vec<DetailObjectInstance> {
    collection
        .instances
        .iter()
        .filter(|instance| shown.get(instance.type_index).copied().unwrap_or(false) && instance.type_index < 16)
        .map(|instance| DetailObjectInstance {
            position: instance.position,
            layer: 0,
            data: ((instance.type_index as u8) << 4) | (instance.frame % 16) as u8,
            color: instance.color.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8),
            cell: instance.position.map(|c| (c / 8.0).floor() as i16),
        })
        .collect()
}

/// A Halo CE detail object collection's object draw (module doc).
pub struct CeDetailSetDraw {
    pub scene: Scene,
    pub placed: CeDetailObjects,
}

/// `frame`'s collection drawn as a level draws its detail objects, or why
/// not; `None` where `frame` is no detail object collection.
pub fn ce_detail_set_draw(host: &crate::host::Host, source: Option<&TagSource>, frame: &ModelGpuFrame) -> Option<Result<CeDetailSetDraw, String>> {
    let set = ce_collection(frame)?;
    let collection = set.halo_ce.as_ref()?;
    Some(build(host, source, frame, set, collection))
}

fn build(host: &crate::host::Host, source: Option<&TagSource>, frame: &ModelGpuFrame, set: &DecoratorSet, collection: &blam_sim::structures::detail_object_definitions_halo1::HaloCeCollection) -> Result<CeDetailSetDraw, String> {
    let source = source.ok_or("no editing kit to read the detail object shaders from")?;
    let mut builder = CeStructureBuilder::new(host, source).ok_or("the detail object shaders need a loose kit")?;
    let path = frame.preview.materials.first().map(|material| material.shader_path.clone()).unwrap_or_default();
    let reader = crate::host::loader(host, source);
    let tag = reader.load(&path, "detail_object_collection", *b"dobc").map_err(|error| format!("{path}: {error}"))?;
    let palette = assembly_collection(&tag, &path, collection, set.layout.fade);
    let instances = baked_instances(collection, &shown_types(set, frame));
    let mut scene = Scene::default();
    let collection_of = |layer: u8| (layer == 0).then_some(&palette);
    let placed = ce_place_detail_instances(&mut builder, &collection_of, instances.iter(), &mut scene);
    Ok(CeDetailSetDraw { scene, placed })
}

/// The collection's frame: clear to `background`, then the detail objects
/// blended over it.
pub fn ce_detail_set_frame(background: [f32; 3]) -> FrameDesc {
    let [r, g, b] = background.map(f64::from);
    let scene = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    FrameDesc {
        targets: Vec::new(),
        stages: vec![
            StageDesc {
                name: "clear",
                kind: StageKind::Clear,
                targets: scene.clone(),
                clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
                ..StageDesc::default()
            },
            StageDesc {
                name: "detail objects",
                kind: StageKind::Draw,
                targets: scene,
                select: Select { tags: DETAIL_TAG, pass: PassFilter::All },
                entry: DETAIL_OBJECTS,
                order: DrawOrder::StateSorted,
                ..StageDesc::default()
            },
        ],
        shaders: Vec::new(),
    }
}

impl ObjectDraw for CeDetailSetDraw {
    fn name(&self) -> &'static str {
        "Halo CE detail objects"
    }
    fn scene(&self) -> &Scene {
        &self.scene
    }
    /// Every cell of the patch (module doc).
    fn visible(&self) -> VisibleSet {
        VisibleSet { instances: self.placed.instances.clone().map(|i| (i, 1.0)).collect(), objects: Vec::new() }
    }
    fn register(&self, cache: &mut ShaderCache) {
        for material in &self.placed.materials {
            material.register(cache);
        }
    }
    fn bake(&self, _frame: &ModelGpuFrame, _size: [u32; 2]) {}
    /// The detail objects drawn from the level's depth form of the frame's
    /// camera (`direct_view`: their block takes the view's matrix as is).
    fn frame_desc(&self, frame: &ModelGpuFrame, size: [u32; 2]) -> FrameDesc {
        let mut desc = ce_detail_set_frame(frame.background);
        for stage in desc.stages.iter_mut().filter(|stage| stage.name == "detail objects") {
            draw_from_direct_view(stage, frame, size);
        }
        desc
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn notes(&self) -> &[String] {
        &self.placed.notes
    }
}

