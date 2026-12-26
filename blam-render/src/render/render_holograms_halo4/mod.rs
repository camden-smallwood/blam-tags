//! Holograms draw into a depth-isolated surface and composite over the light.
//!
//! The surface is made after the albedo, before the scene is lit (Halo 4 Sapien
//! `0x140C70460` calls `0x140C891A0`, Halo 2 Anniversary `0x140C6EB20` calls
//! `0x140C87B00`). A frame with holograms has no volume fog: the same test
//! leaves out its map (`0x140C6F3B0`; `0x140C6F380`) and so its element. The
//! composite is one element of the sorted transparents (`0x140C7117E`;
//! `0x140C6F83E`): the normal layer, no plane, no offset, at the middle of the
//! holograms' sphere.

mod bounds;
#[cfg(test)]
mod tests;

use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::PassScope;
use blam_shade::interface::TextureKind;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::camera_fx_settings_halo4::{H4_FILMIC_CURVE, h4_filmic_params};
use blam_sim::render_methods::material_submit_halo4::{H4HologramPost, H4ScreenMaterial};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::math::real_math::BoundingSphere;

use self::bounds::{HologramBounds, HologramScreen, IDENTITY_CURVE, scaled_sphere, scissor_of, screen_of, turned_scissor_of};
use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_render_targets::DEPTH_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, SortedGroup, StageDesc, StageParts,
    StageKind, StageView, TargetDesc, TargetRef, TargetSet, TextureSlot,
};
use crate::render::render_structure::LightKind;
use crate::render::render_view_features::H4VolumeFogView;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::WorldRef;
use crate::render::screen_bloom::{BloomChain, BloomRules, BloomSettings, BloomSource, BloomView};
use crate::render::screen_postprocess::{ScreenQuad, corner_layout, corner_mesh, screen_state};
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render::views::render_player_view_halo4::queue_transparent;
use crate::render_methods::gen3_entries::{EntrySpec, HOLOGRAM_BLEND, HOLOGRAM_OPAQUE, HOLOGRAM_POST_BLOOM, ShaderEntry, StateRule};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::SurfaceInputs;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture, VertexKind};

const SURFACE: TargetRef = TargetRef::Frame(TargetId::HologramSurface);
const COMBINED: TargetRef = TargetRef::Frame(TargetId::HologramCombined);
const DEPTH: TargetRef = TargetRef::Frame(TargetId::HologramDepth);
const BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
const COMBINE: EntryName = EntryName("halo4_hologram_combine");
const APPLY: EntryName = EntryName("halo4_hologram_apply");
/// The surface takes the place of the volume fog's map.
const MADE: Halo4Slot = Halo4Slot::VolumeFogMap;
const PART_PASSES: [EntryName; 3] = [HOLOGRAM_OPAQUE, HOLOGRAM_BLEND, HOLOGRAM_POST_BLOOM];

/// `rasterizer_globals`' `Hologram Camera FX`,
/// `globals\defaults\hologram.camera_fx_settings`, as the tag stores it. Its
/// highlight, inherent and self-illum bloom and its three colors are marked
/// `use default (ignore these values)`, but the hologram bloom reads every
/// value straight from the tag without looking at a flag (Halo 4 Sapien
/// 0x140C8982C to 0x140C898B3, Halo 2 Anniversary Sapien 0x140C88127 to
/// 0x140C881AE).
const HOLOGRAM_BLOOM: BloomSettings = BloomSettings {
    point: 0.1,
    inherent: 0.0,
    self_illum: 0.0,
    intensity: 0.7,
    colors: [[0.0; 3], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
};

pub struct H4Holograms {
    /// `None`: the kit lacks a shader of it.
    bloom: Option<BloomChain>,
    combine: ScreenQuad,
    composite: ScreenQuad,
    /// A sorted list of mesh parts with a hologram entry.
    meshes: Vec<(u32, Arc<[u16]>)>,
}

/// What a frame shows of the holograms.
struct VisibleHolograms {
    screen: HologramScreen,
    /// Where the composite sorts.
    center: [f32; 3],
    view: Arc<StageView>,
    parts: Arc<StageParts>,
    /// The object whose functions the combine and the composite read.
    owner: Option<ObjectIndex>,
}

impl H4Holograms {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let materials: Vec<_> = sink.scene.materials.iter().map(|material| {
            PART_PASSES.iter().any(|&entry| {
                [VertexKind::World, VertexKind::Rigid, VertexKind::Skinned].into_iter().any(|kind| material.passes.pass(entry, kind).is_some())
            })
        }).collect();
        let meshes: Vec<_> = sink.scene.meshes.iter().enumerate().filter_map(|(id, mesh)| {
            let parts: Vec<_> = mesh.desc.parts.iter().enumerate().filter_map(|(part, draw)| {
                materials.get(draw.material.0 as usize).copied().unwrap_or(false).then_some(part as u16)
            }).collect();
            (!parts.is_empty()).then(|| (id as u32, Arc::<[u16]>::from(parts)))
        }).collect();
        if meshes.is_empty() {
            return Ok(None);
        }

        let game = cx.known_game()?;
        let rules = BloomRules::of(game).ok_or_else(|| LoadError::Failed("holograms need a Halo 4 bloom chain".into()))?;
        let post = match H4HologramPost::load(cx.tags) {
            Ok(post) => post,
            Err(why) => {
                cx.note(format!("hologram screen materials could not be loaded: {why}"));
                return Ok(None);
            }
        };
        static COMBINE_ENTRY: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| screen_entry(COMBINE));
        static APPLY_ENTRY: LazyLock<[EntrySpec; 1]> = LazyLock::new(|| screen_entry(APPLY));
        let materials = cx.materials()?;
        let pass = |screen: H4ScreenMaterial, specs: &'static [EntrySpec]| {
            Gen3Material::new(materials, &SurfaceShader::Material(screen.material), specs, LightKind::None, PrtKind::None, SurfaceInputs::default())
        };
        let combine = pass(post.combine, COMBINE_ENTRY.as_slice());
        let composite = pass(post.composite, APPLY_ENTRY.as_slice());
        let (combine, composite) = match (combine, composite) {
            (Ok(combine), Ok(composite)) => (combine, composite),
            (combine, composite) => {
                cx.note(format!("hologram shaders could not be loaded: {:?}, {:?}", combine.err(), composite.err()));
                return Ok(None);
            }
        };
        let combine = ScreenQuad::on(sink, COMBINE, combine, corner_mesh);
        let composite = ScreenQuad::on(sink, APPLY, composite, corner_mesh);
        // `GenerateBloomSource` (0x140C48FF0, H2A 0x140C47620) and the chain
        // after it.
        let bloom = BloomChain::load(cx, sink, rules, BloomSource::Holograms(SURFACE))?;
        Ok(Some(Self { bloom, combine, composite, meshes }))
    }

    /// Also the object whose functions the combine and the composite read:
    /// the first gathered, as Sapien keeps it (`0x140C88740`) where no player
    /// unit is a hologram.
    fn visible(&self, world: WorldRef<'_>, view: View, set: &VisibleSet) -> Option<VisibleHolograms> {
        // One sphere an object, as Sapien gathers its hologram objects.
        let mut spheres: Vec<(Option<ObjectIndex>, BoundingSphere)> = Vec::new();
        let mut visible = Vec::new();
        let mut parts = Vec::new();
        for &(slot, fade) in &set.instances {
            let mesh = world.instance(slot).mesh.0;
            let Ok(index) = self.meshes.binary_search_by_key(&mesh, |(id, _)| *id) else { continue };
            let holograms = &self.meshes[index].1;
            let selected = match set.parts_of(slot) {
                Some(selected) => selected.iter().copied().filter(|part| holograms.binary_search(part).is_ok()).collect(),
                None => Arc::clone(holograms),
            };
            if selected.is_empty() {
                continue;
            }
            let object = world.instance(slot).object;
            if object.is_none() || !spheres.iter().any(|(seen, _)| *seen == object) {
                spheres.push((object, hologram_sphere(world, slot).unwrap_or_else(|| world.sphere(slot))));
            }
            parts.push((slot, selected));
            visible.push((slot, fade));
        }
        let owner = spheres.iter().find_map(|(object, _)| *object);
        let bounds = HologramBounds::of(spheres.into_iter().map(|(_, sphere)| sphere))?;
        let screen = screen_of(&view, bounds)?;
        parts.sort_by_key(|(slot, _)| *slot);
        let view = StageView { view, visible: Some(VisibleSet::new(visible, Vec::new())), viewport: None };
        Some(VisibleHolograms { screen, center: bounds.sphere.center, view: Arc::new(view), parts: Arc::new(StageParts(parts)), owner })
    }

    /// The highlight and the inherent bloom grow with the distance, by `scale`
    /// (0x140C89973, 0x140C8997F).
    fn bloom_stages(&self, camera: &View, size: [u32; 2], scale: f32, out: &mut StageList<Halo4Game>) {
        let Some(bloom) = &self.bloom else { return };
        let settings = BloomSettings { point: HOLOGRAM_BLOOM.point * scale, inherent: HOLOGRAM_BLOOM.inherent * scale, ..HOLOGRAM_BLOOM };
        let mut shared = StageList::<Halo4Game>::new();
        bloom.stages(BloomView { camera, size, shafts: false, blend: None }, &settings, None, MADE, &mut shared);
        let mut stages = shared.finish();
        // The combine reads the horizontal small pass's result, before the
        // vertical pass used by the picture's bloom.
        stages.pop();
        for stage in stages {
            out.push(MADE, stage);
        }
    }
}

impl FrameFeature<Halo4Game> for H4Holograms {
    /// Runs after the volume fog's, which is listed first.
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        if cx.visible.is_some_and(|visible| self.visible(cx.world, cx.input.view, &visible.set).is_some()) {
            out.volume_fog = H4VolumeFogView::default();
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.extend([
            TargetDesc::full(TargetId::HologramSurface, wgpu::TextureFormat::Rgba8Unorm),
            TargetDesc::full(TargetId::HologramDepth, DEPTH_FORMAT),
            TargetDesc::full(TargetId::HologramCombined, wgpu::TextureFormat::Rgba8Unorm),
        ]);
        if let Some(bloom) = &self.bloom {
            bloom.targets(cx.caps.size, out);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(shown) = self.visible(cx.world, cx.input.view, &cx.visible.set) else { return };
        let VisibleHolograms { screen, center, view, parts, owner } = shown;
        let size = cx.caps.size;
        let scissor = Some(scissor_of(screen.crop));
        let clear = Some(ClearValues { color: Some([0.0; 4]), ..ClearValues::default() });
        // A hologram's material passes `Load` the shadow mask as the other lit
        // passes of the kit do (`ps_view_shadow_mask`), an engine texture the
        // material's image list does not name: the stage declares it.
        let draw = |entry, clear| StageDesc {
            targets: TargetSet { color: vec![SURFACE], depth: Some(DEPTH), inputs: Vec::new() },
            reads: vec![(TargetRef::Frame(TargetId::ShadowMask), Read::Sample)],
            view: Some(Arc::clone(&view)),
            scissor,
            clear,
            ..StageDesc::draw(StageId::Hologram, DrawStage {
                select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
                entry,
                order: DrawOrder::AsListed,
                parts: Some(Arc::clone(&parts)),
                ..DrawStage::default()
            })
        };
        out.push(MADE, StageDesc::copy(StageId::HologramCopy, TargetRef::Depth, DEPTH));
        out.push(MADE, draw(HOLOGRAM_OPAQUE, clear));
        out.push(MADE, draw(HOLOGRAM_BLEND, None));
        self.bloom_stages(&cx.input.view, size, screen.bloom_scale, out);
        out.push(MADE, draw(HOLOGRAM_POST_BLOOM, None));

        let bloomed = self.bloom.is_some();
        let reads: &[TargetRef] = if bloomed { &[SURFACE, BLOOM] } else { &[SURFACE] };
        let mut combine = self.combine.draw(
            StageId::Hologram, &cx.input.view, TargetSet { color: vec![COMBINED], ..TargetSet::default() },
            reads, combine_values(screen, size, bloomed, owner),
        );
        if let StageKind::Draw(draw) = &mut combine.kind {
            draw.state_override = Some(screen_state());
        }
        // The combine writes its rows turned over (`turned_scissor_of`).
        let turned = Some(turned_scissor_of(screen.crop, cx.input.view.size[1] as i32));
        out.push(MADE, StageDesc { clear, scissor: turned, ..combine });
        let filmic = if cx.input.studio.is_some() {
            H4_FILMIC_CURVE
        } else {
            cx.game.halo4().and_then(|view| view.camera_effects.h4.filmic).unwrap_or_default()
        };
        let mut apply = self.composite.draw(
            StageId::Hologram, &cx.input.view, TargetSet { color: vec![TargetRef::Hdr], ..TargetSet::default() },
            &[COMBINED], composite_values(filmic, owner),
        );
        if let StageKind::Draw(draw) = &mut apply.kind {
            draw.state_override = Some(composite_state());
        }
        queue_transparent(SortedGroup { center, offset: 0.0, stages: vec![apply] }, out);
    }
}

/// The holograms' stages of a picture of `whole` pixels as a still's tile
/// draws them: `drawn` (`[x, y, width, height]` in pixels of the whole
/// picture from its bottom left). A still's recipe works its stages out on
/// the whole picture's camera at the tile's pixel size (`recipes` sets the
/// view's size to the drawn size), so their scissor and coverage
/// ([`screen_of`]) are in pixels of a picture `width` by `height` that spans
/// the whole view: they are first scaled to the whole picture's pixels (the
/// scissor outward, to keep covering what it covered). The tile's camera sees
/// each pixel of the whole picture shifted by the tile's corner, so they are
/// then shifted with it and cut to the tile. Texture bounds are shares of the
/// whole picture and need no scaling. The bloom scale stays the recipe's.
pub(crate) fn place_in_tile(stages: &mut [StageDesc], whole: [u32; 2], drawn: [i32; 4]) {
    let [left, bottom, width, height] = drawn;
    if [left, bottom] == [0, 0] && [width, height] == whole.map(|side| side as i32) {
        return;
    }
    let [tile_width, tile_height] = [width, height].map(|side| side.max(1) as f32);
    let [whole_width, whole_height] = whole.map(|side| side.max(1) as f32);
    let [scale_x, scale_y] = [whole_width / tile_width, whole_height / tile_height];
    for stage in stages.iter_mut().filter(|stage| stage.id == StageId::Hologram) {
        if let Some([x, y, w, h]) = stage.scissor {
            // In GL's pixels (y up, as the target's rows) of the recipe's
            // picture, whose height is the tile's: scaled to the whole
            // picture's, then the tile's. The combine's rows are turned over
            // in the recipe's picture and again in the tile.
            let turned = stage.targets.color.contains(&COMBINED);
            let [y0, y1] = if turned { [height - (y + h) as i32, height - y as i32] } else { [y as i32, (y + h) as i32] };
            let gl = [x as f32, y0 as f32, (x + w) as f32, y1 as f32];
            let scaled = [(gl[0] * scale_x).floor(), (gl[1] * scale_y).floor(), (gl[2] * scale_x).ceil(), (gl[3] * scale_y).ceil()].map(|side| side as i32);
            let crop = [scaled[0] - left, scaled[1] - bottom, scaled[2] - left, scaled[3] - bottom];
            let cut = [crop[0].clamp(0, width), crop[1].clamp(0, height), crop[2].clamp(0, width), crop[3].clamp(0, height)];
            stage.scissor = Some(if turned { turned_scissor_of(cut, height) } else { scissor_of(cut) });
        }
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        let Some(given) = draw.overrides.as_deref() else { continue };
        if !given.values.iter().any(|(_, name, _)| *name == WINDOW_CONSTANTS) {
            continue;
        }
        let mut overrides = given.clone();
        for (_, name, value) in &mut overrides.values {
            match (*name, value) {
                (WINDOW_CONSTANTS, OverrideValue::Vec4(window)) => {
                    *window = [tile_width, tile_height, tile_width.recip(), tile_height.recip()];
                }
                (SCREEN_PARAMETERS, OverrideValue::Rows(rows)) => {
                    let mut shifted = rows.to_vec();
                    if let [coverage, texcoords, ..] = &mut shifted[..] {
                        *coverage = [coverage[0] * scale_x, coverage[1] * scale_y, coverage[2] * scale_x, coverage[3] * scale_y];
                        coverage[0] -= left as f32;
                        coverage[1] -= bottom as f32;
                        let along = |t: f32, whole: f32, start: i32, side: f32| ((t * whole - start as f32) / side).clamp(0.0, 1.0);
                        *texcoords = [
                            along(texcoords[0], whole_width, left, tile_width),
                            along(texcoords[1], whole_width, left, tile_width),
                            along(texcoords[2], whole_height, bottom, tile_height),
                            along(texcoords[3], whole_height, bottom, tile_height),
                        ];
                    }
                    *rows = Arc::from(shifted);
                }
                _ => {}
            }
        }
        draw.overrides = Some(Arc::new(overrides));
    }
}

/// The combine's picture size and its hologram's coverage and texture bounds.
const WINDOW_CONSTANTS: &str = "ps_player_window_constants";
const SCREEN_PARAMETERS: &str = "ps_material_generic_parameters";
const BLOOM_TEXTURE: &str = "ps_bloom_sampler_texture";

fn screen_entry(entry: EntryName) -> [EntrySpec; 1] {
    [EntrySpec {
        entry,
        shader: ShaderEntry::Technique { name: "0", vertex_from: None },
        vertex: VertexKind::World,
        layout: corner_layout().id(),
        when: |_| true,
        state: StateRule::Blend,
        scope: PassScope::Screen,
    }]
}

fn filmic_values(curve: [f32; 5]) -> OverrideValue {
    OverrideValue::Rows(Arc::from(curve.map(|value| [value; 4])))
}

fn frame_texture(name: &'static str, target: TargetRef) -> (Option<u32>, TextureSlot, MaterialTexture) {
    (None, TextureSlot::Name(name), MaterialTexture::frame(target, SamplerState::LINEAR_CLAMP))
}

/// `owner`: the hologram object whose functions the material's functions read
/// by name (`DrawOverrides::functions_of`), as for the composite.
fn combine_values(screen: HologramScreen, size: [u32; 2], bloomed: bool, owner: Option<ObjectIndex>) -> DrawOverrides {
    let bloom = if bloomed {
        frame_texture(BLOOM_TEXTURE, BLOOM)
    } else {
        (None, TextureSlot::Name(BLOOM_TEXTURE), TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::LINEAR_CLAMP))
    };
    let [width, height] = size.map(|side| side.max(1) as f32);
    DrawOverrides {
        values: vec![
            (None, WINDOW_CONSTANTS, OverrideValue::Vec4([width, height, width.recip(), height.recip()])),
            (None, SCREEN_PARAMETERS, OverrideValue::Rows(Arc::from([screen.coverage, screen.texcoords, [0.0; 4], [0.0; 4]]))),
            (None, "ps_filmic_tone_curve_params", filmic_values(IDENTITY_CURVE)),
        ],
        textures: vec![frame_texture("ps_surface_sampler_texture", SURFACE), bloom],
        functions_of: owner,
        ..DrawOverrides::default()
    }
}

/// `owner`: the hologram object whose functions `hologram_composite`'s
/// `hologram_intensity`, `hologram_alpha` and `alpha_premultiply_intensity`
/// read by name (Cortana's are 1, 1 and 0). On the clock, which is what a name
/// reads without an object, they wrapped to 0 every second.
fn composite_values(curve: [f32; 7], owner: Option<ObjectIndex>) -> DrawOverrides {
    DrawOverrides {
        values: vec![
            (None, "ps_filmic_tone_curve_params", filmic_values(h4_filmic_params(curve, true))),
            (None, "ps_material_blend_constant", OverrideValue::Vec4([0.0; 4])),
        ],
        textures: vec![frame_texture("source_samplerTexture", COMBINED)],
        functions_of: owner,
        ..DrawOverrides::default()
    }
}

fn composite_state() -> PassState {
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    PassState { blend: [BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })); 4], ..screen_state() }
}

fn hologram_sphere(world: WorldRef<'_>, slot: u32) -> Option<BoundingSphere> {
    let object = world.instance(slot).object?;
    let objects = world.objects.objects();
    let model = objects.model_of(object)?;
    let bounds = objects.definition_of(object)?.cull_bounds;
    let root = world.objects.node_world(object, 0);
    let scaled_node = world.objects.node_world(object, u16::from(model.nodes.len() > 1));
    Some(scaled_sphere(bounds.center, bounds.radius, &root, &scaled_node))
}
