use super::*;

use blam_sim::math::periodic_functions_halo1::periodic_evaluate;
use blam_sim::render::pass_animation_halo1::{CeMapAnimation, CeModelAnimation, TextureWave};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_state_dx9::Dx9Depth;
use blam_sim::tag_files::tag_options_halo1::PeriodicFunction;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::render::render::FRAME_PART_OFF;
use crate::render::render_instance::{DrawableTags, Instance, PickId};
use crate::render::render_mesh::MeshId;
use crate::render::render_scene::Scene;

fn material() -> CePassMaterial {
    let fragment = "#version 450 core
uniform vec4 c1;
uniform vec4 ce_registers[8];
uniform sampler2D s0;
out vec4 out_color;
void main() { out_color = c1 + ce_registers[2] + texture(s0, vec2(0.0)); }
";
    let mut pass = Dx9DrawPass::new(
        Dx9VertexStage::CeModel,
        fragment.to_owned(),
        Dx9Depth { compare: Some(Dx9Compare::LessOrEqual), write: true },
    );
    pass.constants = vec![(1, [0.0; 4]), (2, [0.0; 4])];
    pass.own_animation = Some(Arc::new(CeModelAnimation {
        maps: vec![CeMapAnimation {
            row: 0,
            sources: [Some(0), None, None],
            waves: std::array::from_fn(|axis| TextureWave {
                function: PeriodicFunction::Slide,
                period: 1.0,
                phase: 0.0,
                scale: if axis == 0 { 1.0 } else { 0.0 },
            }),
            center: [0.0; 2],
            scale: [1.0; 2],
            offset: [0.0; 2],
            rotation: 0.0,
        }],
        eye_register: Some(1),
        fade_source: Some(0),
        ..Default::default()
    }));
    pass.change_colors = vec![(2, 0, 0)];
    pass.camo_amounts = vec![(2, 1)];
    CePassMaterial::new(pass, OPAQUE, VertexLayoutId(0), false).unwrap()
}

fn object(index: u32, x: f32) -> Instance {
    let mut transform = IDENTITY_TRANSFORM;
    transform[9] = x;
    Instance {
        mesh: MeshId(0),
        transform,
        lighting: Default::default(),
        cubemap: None,
        fade: Default::default(),
        cluster: None,
        tags: DrawableTags::OBJECT,
        pick: PickId::object(index),
    }
}

fn float_at(material: &CePassMaterial, bytes: &[u8], name: &str, row: u32, component: u32) -> f32 {
    let member = material.block.members.iter().find(|member| member.name == name).unwrap();
    let at = (member.offset + row * member.stride + component * 4) as usize;
    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn ce_object_prepared_blocks_match_legacy_for_moving_views_and_patched_objects() {
    let material = material();
    let scene = Scene { instances: vec![object(1, 3.0), object(0, 7.0)], ..Default::default() };
    let lighting = CeLighting {
        ambient: [0.5; 3], first_direction: [0.25, 0.5, 0.75], first_color: [0.75; 3],
        second_direction: [0.0, 1.0, 0.0], second_color: [0.25; 3],
    };
    let lit = Arc::new(CeObjectValues {
        time: Some(0.5),
        outputs: [0.25, 0.0, 0.0, 0.0],
        bones: Some(Arc::new(vec![[2.0, 0.0, 0.0, 0.0]; 3])),
        lighting: Some(lighting),
        points: [[0.75; 4]; CE_POINT_LIGHT_ROWS],
        ..Default::default()
    });
    let color = Arc::new(CeObjectValues {
        time: Some(0.75),
        outputs: [0.5, 0.0, 0.0, 0.0],
        change_colors: [[0.125; 3]; 4],
        active_camo: true,
        ..Default::default()
    });
    material.set_objects(Arc::new(vec![Arc::clone(&lit), color]));

    let draw_bytes = |instance, view: &View| {
        let draw = DrawContext {
            stage: "ce test",
            view,
            scene: &scene,
            instance,
            instances: &[instance],
            mesh: MeshId(0),
            part: 0,
            pass: &material.pass,
        };
        let previous = FRAME_PART_OFF.replace(Some("campaign_ce_objects"));
        let legacy = material.block_for(&draw);
        FRAME_PART_OFF.set(previous);
        let prepared = material.block_for(&draw);
        assert_eq!(prepared, legacy);
        prepared
    };
    let near = View { position: [10.0, 20.0, 30.0], forward: [1.0, 0.0, 0.0], ..Default::default() };
    let far = View { position: [40.0, 50.0, 60.0], forward: [0.0, 1.0, 0.0], depth: DepthConvention::GlFixup, ..near };
    let color_bytes = draw_bytes(0, &near);
    let lit_bytes = draw_bytes(1, &far);
    let read = |bytes: &[u8], name, row, component| float_at(&material, bytes, name, row, component);
    assert_eq!(read(&color_bytes, "u_eye", 0, 0), 10.0);
    assert_eq!(read(&lit_bytes, "u_eye", 0, 0), 40.0);
    assert_eq!(read(&color_bytes, "u_object", 0, 3), 3.0);
    assert_eq!(read(&lit_bytes, "u_object", 0, 3), 7.0);
    assert_eq!(read(&color_bytes, "u_texture_rows", 0, 3), periodic_evaluate(PeriodicFunction::Slide, 0.75) * 0.5);
    assert_eq!(read(&lit_bytes, "u_texture_rows", 0, 3), periodic_evaluate(PeriodicFunction::Slide, 0.5) * 0.25);
    assert_eq!(read(&color_bytes, "u_texture_rows", 8, 0), 0.5);
    assert_eq!(read(&lit_bytes, "u_texture_rows", 8, 0), 0.25);
    assert_eq!(read(&lit_bytes, "u_texture_rows", 4, 0), 0.5);
    assert_eq!(read(&lit_bytes, "u_light_direct", 0, 2), 0.75);
    assert_eq!(read(&lit_bytes, "u_ce_point", 0, 0), 0.75);
    assert_eq!(read(&lit_bytes, "u_bones", 2, 0), 2.0);
    assert_eq!(read(&color_bytes, "u_bones", 2, 0), 0.0);
    assert_eq!(read(&color_bytes, "c1", 0, 0), -1.0);
    assert_eq!(read(&lit_bytes, "c1", 0, 1), -1.0);
    assert_eq!(read(&color_bytes, "ce_registers", 2, 0), 0.125);
    assert_eq!(read(&color_bytes, "ce_registers", 2, 1), 1.0);

    material.set_objects(Arc::new(vec![lit, Arc::new(CeObjectValues { sky: true, ..Default::default() })]));
    let sky = draw_bytes(0, &far);
    assert_eq!(read(&sky, "u_object", 0, 3), sky_transform(far.position)[9]);
    assert_eq!(read(&sky, "ce_registers", 2, 1), 0.0);
}

#[test]
fn ce_stage_bindings_reuse_only_fixed_textures() {
    let mut material = material();
    assert!(material.shares_stage_bindings(OPAQUE));
    assert!(!material.shares_stage_bindings(TRANSPARENT));
    let previous = FRAME_PART_OFF.replace(Some("campaign_ce_objects"));
    let disabled = material.shares_stage_bindings(OPAQUE);
    FRAME_PART_OFF.set(previous);
    assert!(!disabled);

    let fixed = material.textures[0].clone();
    material.textures[0] = MaterialTexture::frame(FRAME_COPY, clamp_bilinear());
    assert!(!material.shares_stage_bindings(OPAQUE));
    material.textures[0] = fixed.clone();
    material.ripples = Some((Arc::new(CeRippleSource {
        animation: Arc::new(CeModelAnimation::default()), texture: fixed,
    }), 0));
    let water_frame = Arc::new(CeWaterFrame::default());
    let material = material.with_ripple_frame(&water_frame);
    assert!(!material.shares_stage_bindings(OPAQUE));
}
