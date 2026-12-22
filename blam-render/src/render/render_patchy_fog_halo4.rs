//! Halo 4's patchy fog: explicit shader 56, a quarter-size density pass
//! followed by the fog sheet apply (Sapien `0x14090D980`).

use std::{ops::Range, sync::Arc};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{HALO4_PATCHY_FOG, HALO4_PATCHY_FOG_ALBEDO};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::{View, invert};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::sky_atm::patchy_fog::{PatchyCamera, PatchyConstants, PatchyFogGlobals, PatchyFogWeighted, patchy_constants};
use blam_tags::math::real_math::dot;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey};
use crate::rasterizer::{PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{PartKind, SortPlane};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{Content, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialSort, MaterialTexture, PassRef, SortLayer, VertexKind};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::{engine_texture, fog_layout, screen_material, screen_row, screen_stage};

const SHEETS: EntryName = EntryName("halo4_patchy_prepass");
const OPTICAL: TargetRef = TargetRef::Frame(TargetId::PatchyOpticalDepth);
const COLOR: TargetRef = TargetRef::Frame(TargetId::PatchyColor);

pub struct H4PatchyDraw {
    row: u32,
    globals: PatchyFogGlobals,
}

impl H4PatchyDraw {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(globals) = cx.level.and_then(|level| level.assembly.halo4()).and_then(|own| own.patchy.globals.as_ref()) else {
            return Ok(None);
        };
        let Some(bitmap) = globals.fog_bitmap.as_ref() else { return Ok(None) };
        let build = cx.materials()?;
        let sampler = SamplerState { address: [wgpu::AddressMode::Repeat; 3], ..SamplerState::bilinear_clamp() };
        let noise = build.textures.bitmap(cx.tags, Some(bitmap), DefaultImage::White, TextureKind::D2, sampler);
        let state = PassState {
            depth_write: false, cull: CullKey::NONE,
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
            ..PassState::default()
        };
        // PIXEL_TEXTURE_AND_SAMPLER in the MCC kits declares the actual
        // texture with `_texture` after the combined sampler's HLSL name.
        let noise_name = engine_texture(build, HALO4_PATCHY_FOG_ALBEDO, 0, &[
            "k_ps_sampler_tex_noise_texture", "k_ps_sampler_tex_noise", "k_ps_sampler_tex_noiseTexture",
        ])?;
        let prepass = ShaderPass::engine(build, HALO4_PATCHY_FOG_ALBEDO, 0).map_err(LoadError::Failed)?
            .entry(SHEETS).layout(fog_layout().id()).state(state.clone())
            .texture(noise_name, noise);
        let component = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusSrcAlpha, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add };
        let binding = |names| engine_texture(build, HALO4_PATCHY_FOG, 0, names);
        let depth = binding(&[
            "k_ps_sampler_tex_scene_depth_texture", "k_ps_sampler_tex_scene_depth", "k_ps_sampler_tex_scene_depthTexture",
        ][..])?;
        let optical = binding(&[
            "k_ps_sampler_patchy_buffer0_texture", "k_ps_sampler_patchy_buffer0", "k_ps_sampler_patchy_buffer0Texture",
        ][..])?;
        let color = binding(&[
            "k_ps_sampler_patchy_buffer1_texture", "k_ps_sampler_patchy_buffer1", "k_ps_sampler_patchy_buffer1Texture",
        ][..])?;
        let apply = ShaderPass::engine(build, HALO4_PATCHY_FOG, 0).map_err(LoadError::Failed)?
            .entry(TRANSPARENT_ENTRY).layout(fog_layout().id()).state(PassState {
                blend: [BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component })); 4],
                write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
                ..state
            })
            .texture(depth, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
            .texture(optical, MaterialTexture::frame(OPTICAL, SamplerState::bilinear_clamp()))
            .texture(color, MaterialTexture::frame(COLOR, SamplerState::bilinear_clamp()))
            .draw_values(&[
                "k_vs_z_epsilon", "k_ps_inverse_z_transform", "k_ps_depth_fade_scales", "k_ps_depth_fade_offset",
                "k_ps_optical_depth_scale", "k_ps_tint_color", "k_ps_tint_color2",
            ], Arc::new(|draw, slots| {
                let Some(c) = draw.frame.game.halo4().and_then(|view| view.patchy.constants.as_ref()) else { return };
                let (depth, inverse) = view_depth(draw.view);
                slots.set(0, UniformValue::Vec4([depth; 4]));
                slots.set(1, UniformValue::Vec4(inverse));
                slots.set(2, UniformValue::Rows(&c.depth_fade_scales));
                slots.set(3, UniformValue::Rows(&c.depth_fade_offset));
                slots.set(4, UniformValue::Vec4(c.optical_depth_scale));
                slots.set(5, UniformValue::Vec4(c.tint_color));
                slots.set(6, UniformValue::Vec4(c.tint_color2));
            })).build().map_err(LoadError::Failed)?;
        let sorted = Arc::new(SortedPatchy { apply, distance: globals.transparent_sort_distance });
        request_ahead(cx.sink, &*sorted);
        let sorted = sink.material(MaterialEntry { passes: sorted, origin: None, wants_scope_camera: false });
        let sorted_row = screen_row(sink, &[sorted], true, Layer::Fog);
        let row = &mut sink.scene.instances[(sorted_row - sink.base.instance) as usize];
        row.tags = DrawableTags::PATCHY_FOG.union(DrawableTags::SKY);
        sink.scene.meshes[(row.mesh.0 - sink.base.mesh) as usize].desc.parts[0].kind = PartKind::Transparent;
        let prepass = screen_material(sink, prepass)?;
        Ok(Some(Self { row: screen_row(sink, &[prepass], true, Layer::Fog), globals: globals.clone() }))
    }

    fn stages_for(&self, view: &View, constants: Option<&PatchyConstants>, out: &mut StageList<Halo4Game>) {
        let mut values = constants.map_or_else(Vec::new, patchy_values);
        let (depth, inverse_z) = view_depth(view);
        values.push((None, "k_vs_z_epsilon", OverrideValue::Vec4([depth; 4])));
        values.push((None, "k_ps_window_pixel_bounds", OverrideValue::Vec4([0.0, 0.0, view.size[0] as f32, view.size[1] as f32])));
        values.push((None, "k_ps_inverse_z_transform", OverrideValue::Vec4(inverse_z)));
        if let Some(matrix) = proj_to_world_relative(view) {
            values.push((None, "k_vs_proj_to_world_relative", OverrideValue::Matrix(matrix)));
        }
        out.push(Halo4Slot::PatchyFog, StageDesc {
            targets: TargetSet { color: vec![OPTICAL, COLOR], ..Default::default() },
            content: Content::Overwrite,
            ..screen_stage(StageId::PatchyFogLayers, view, self.row, SHEETS, values)
        });
    }
}

impl LayerOutput for H4PatchyDraw {
    fn rebase(&mut self, at: SceneBase) {
        self.row += at.instance;
    }
}

impl FrameFeature<Halo4Game> for H4PatchyDraw {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        if !cx.input.layers.shown(Layer::Fog) {
            return;
        }
        let rules = &blam_sim::sky_atm::sky_rules::SkyRules::HALO4;
        let patchy = PatchyFogWeighted::from(&out.fog.extras.patchy);
        let camera = PatchyCamera::of(&cx.input.view);
        let tracker = &mut state.light.patchy;
        tracker.advance(&self.globals, &patchy, &camera, cx.dt, true);
        out.patchy.constants = patchy_constants(rules, &self.globals, &patchy, tracker, &camera);
        out.patchy.sort = out.patchy.constants.as_ref().map(|_| SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: -self.globals.transparent_sort_distance });
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.extend([TargetId::PatchyOpticalDepth, TargetId::PatchyColor].map(|id| TargetDesc::divided(id, wgpu::TextureFormat::Rgba8Unorm, 4)));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(constants) = cx.game.halo4().and_then(|view| view.patchy.constants.as_ref()) {
            self.stages_for(&cx.input.view, Some(constants), out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.stages_for(&cx.input.view, None, out);
    }
}

struct SortedPatchy {
    apply: Arc<ShaderPass>,
    distance: f32,
}

impl MaterialPasses for SortedPatchy {
    fn revision(&self) -> u64 { self.apply.revision() }
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> { self.apply.pass(entry, vertex) }
    fn facts(&self, entry: EntryName) -> EntryFacts { self.apply.facts(entry) }
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.apply.bind(entry, draw, out); }
    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.apply.bind_draw(entry, draw, out); }
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) { self.apply.images(visit); }
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) { self.apply.passes(visit); }
    fn sort(&self) -> MaterialSort { MaterialSort::default() }

    fn live_indices(&self, _entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        let queued = draw.frame.game.halo4().is_some_and(|view| view.patchy.sort.is_some());
        (draw.stage != StageId::Transparents || !queued).then_some(0..0)
    }

    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> {
        // Queue the sheets at the authored distance, in a plane facing the eye
        // (Sapien 0x140C70460 calls 0x140C728B0).
        let point = std::array::from_fn(|axis| view.position[axis] + view.forward[axis] * self.distance);
        let normal = view.forward.map(|value| -value);
        Some((point, SortPlane { plane: [normal[0], normal[1], normal[2], dot(normal, point)], radius: self.distance }))
    }
}

fn view_depth(view: &View) -> (f32, [f32; 4]) {
    let p = view.projection;
    (p[3][2] - p[2][2], [0.0, -p[2][3] / p[3][2], -1.0, p[2][2] / p[3][2]])
}

/// The stored screen position already follows the renderer's clip convention.
fn proj_to_world_relative(view: &View) -> Option<[f32; 16]> {
    let mut matrix = invert(&view.view_projection())?;
    for column in &mut matrix {
        for (axis, eye) in view.position.into_iter().enumerate() {
            column[axis] -= eye * column[3];
        }
    }
    // patchy_prepass_vs multiplies the clip row by the transpose of this
    // uniform. Upload rows, as for the atmospheric fog inverse. Otherwise
    // reconstructed w varies across the quad and splits the fog diagonally.
    Some(std::array::from_fn(|i| matrix[i % 4][i / 4]))
}

fn patchy_values(c: &PatchyConstants) -> Vec<(Option<u32>, &'static str, OverrideValue)> {
    let rows = [
        ("k_ps_texcoord_basis", c.texcoord_basis), ("k_ps_attenuation_data", c.attenuation_data),
        ("k_ps_eye_position", c.eye_position), ("k_ps_tint_color", c.tint_color),
        ("k_ps_tint_color2", c.tint_color2), ("k_ps_optical_depth_scale", c.optical_depth_scale),
    ];
    let arrays: [(&str, &[[f32; 4]]); 9] = [
        ("k_ps_sheet_fade_factors", &c.sheet_fade_factors), ("k_ps_sheet_depths", &c.sheet_depths),
        ("k_ps_texcoord_offsets", &c.texcoord_offsets), ("k_ps_texcoord_x_scale", &c.texcoord_x_scale),
        ("k_ps_height_fade_scales", &c.height_fade_scales), ("k_ps_height_fade_offset", &c.height_fade_offset),
        ("k_ps_depth_fade_scales", &c.depth_fade_scales), ("k_ps_depth_fade_offset", &c.depth_fade_offset),
        ("k_ps_sheet_fade", &c.sheet_fade),
    ];
    let transforms = [
        "k_ps_tex_coord_transform0", "k_ps_tex_coord_transform1", "k_ps_tex_coord_transform2", "k_ps_tex_coord_transform3",
        "k_ps_tex_coord_transform4", "k_ps_tex_coord_transform5", "k_ps_tex_coord_transform6", "k_ps_tex_coord_transform7",
    ];
    let mut values: Vec<_> = rows.into_iter().chain(transforms.into_iter().zip(c.tex_coord_transform))
        .map(|(name, row)| (None, name, OverrideValue::Vec4(row))).collect();
    values.extend(arrays.into_iter().map(|(name, rows)| (None, name, OverrideValue::Rows(Arc::from(rows)))));
    // The noise warp is odd in Y, and the renderer stores the picture's
    // vertical axis in the opposite direction to the game's texcoords.
    values.push((None, "k_ps_texcoord_y_scale", OverrideValue::Rows(Arc::from(c.texcoord_y_scale.map(|row| row.map(|v| -v))))));
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projective_sheet_coordinates_are_relative_to_each_eye() {
        let rules = blam_sim::camera::camera_rules::CameraRules::HALO4;
        let view = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: -28.06, y: 11.70, z: 18.84 },
            yaw: -1.21, pitch: 0.30, ..Default::default()
        }.view(&rules, [640, 360]);
        let inverse = proj_to_world_relative(&view).expect("perspective camera");
        let z = view.projection[3][2] - view.projection[2][2];
        let project = |x, y| -> [f32; 4] {
            std::array::from_fn(|axis| {
                let row = &inverse[axis * 4..];
                row[0] * x + row[1] * y + row[2] * z + row[3]
            })
        };
        let center = project(0.0, 0.0);
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                assert!((project(x, y)[3] - 1.0).abs() < 0.0001);
            }
        }
        for (value, forward) in center[..3].iter().zip(view.forward) {
            assert!((value / center[3] - forward).abs() < 0.0001);
        }
    }

    #[test]
    fn ascension_sheets_belong_to_the_view_that_queued_them() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::camera_rules::CameraRules;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_tags::{game::GameId, math::RealPoint3d};

        let Some(mut shot) = WorldShot::level(GameId::Halo2Amp, r"levels\sway\ca_ascension\ca_ascension", None) else { return };
        let camera = FlyingCamera {
            position: RealPoint3d { x: -32.08, y: 8.86, z: 8.47 },
            yaw: -0.28889,
            pitch: -0.23575,
            ..Default::default()
        };
        let first = shot.input(camera.view(&CameraRules::H2A, [96, 64]));
        let second_camera = FlyingCamera { position: RealPoint3d { z: 9.47, ..camera.position }, ..camera };
        let second = shot.input(second_camera.view(&CameraRules::H2A, [73, 91]));
        let first_frame = shot.frame(&first);
        let second_frame = shot.frame(&second);
        let eye = |frame: &crate::render::views::render_view_frame::ViewFrame| {
            frame.game.halo4().and_then(|view| view.patchy.constants.as_ref()).expect("Ascension's sheets").eye_position
        };
        assert_eq!(eye(&first_frame), [-32.08, 8.86, 8.47, 1.0]);
        assert_eq!(eye(&second_frame), [-32.08, 8.86, 9.47, 1.0]);
        assert!(first_frame.stages.stages.iter().any(|stage| stage.id == StageId::PatchyFogLayers));
    }
}
