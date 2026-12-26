//! Halo 2's sprite and model particle looks and their emitters.

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::render_method::AlphaBlendMode;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::particles::look::{Halo2Look, read_particle_mesh, unallocated_properties};
use crate::effects::particles::{
    Billboard, EmissionShape, Emitter, MOST_FRAMES, ParticleAxis,
    ParticleController, ParticleLook, ParticleMovements, ParticleProperty, ParticleTrigger, ParticleUpdate,
    SeedRule, SpriteShader, allocate_seeds, plate_aspect, sprite_corner, sprite_frame,
};
use crate::render_methods::material_resolve::slots::TextureSlot;
use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
use crate::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use crate::render_methods::render_method_definitions_halo2::H2ShaderTemplate;
use crate::render_methods::render_method_definitions_halo2::passes::H2ShaderPass;
use crate::render_methods::render_method_definitions_halo2::{
    ComponentMask, Dx9ParameterValue, Dx9Pass, Halo2Shader, particle_model_shader_halo2, particle_shader_halo2,
};
use crate::render::parameter_animation::Dx9RowForm;
use crate::render::render_layers_dx9::Dx9Layer;
use blam_tags::TagKey;
use crate::tag_files::{Tags, runtime_tag::BuildContext};

/// A Halo 2 `particle_physics`' movements as tool's postprocess leaves them
/// (`sub_6A0E80`, MCC halo2_mcc_tool): one for each type the tag's own flags
/// ask for (`physics`; any `collide with`; `swarm`; `wind`), the others
/// removed, sorted by type, which is the order `sub_53DE50` (halo2_tag_test)
/// runs them in.
pub fn h2_controllers(movement: TagStruct<'_>) -> Vec<ParticleController> {
    let flagged = |name: &str| movement.has_flag("flags", name);
    let collides = ["collide with structure", "collide with media", "collide with scenery", "collide with vehicles", "collide with bipeds"]
        .into_iter()
        .any(flagged);
    [
        (flagged("physics"), ParticleController::Physics),
        (collides, ParticleController::Collider),
        (flagged("swarm"), ParticleController::Flock),
        (flagged("wind"), ParticleController::Wind),
    ]
    .into_iter()
    .filter_map(|(on, controller)| on.then_some(controller))
    .collect()
}

/// Halo 2's `sequences`: the sprites of `first`, on a plate of its own shape.
pub fn read_h2_frames(
    plate: &BitmapHeader,
    first: usize,
) -> (Vec<[f32; 4]>, [f32; 4]) {
    let sprites = plate
        .sequences
        .get(first % plate.sequences.len().max(1))
        .map_or(&[][..], |sequence| &sequence.sprites);
    let frames: Vec<[f32; 4]> = sprites.iter().take(MOST_FRAMES).map(sprite_frame).collect();
    let (rect, center) = sprites
        .first()
        .map_or(([0.0, 1.0, 0.0, 1.0], [0.5, 0.5]), |sprite| {
            (sprite.rect(), sprite.registration_point)
        });
    let frames = if frames.is_empty() {
        vec![[0.0, 0.0, 1.0, 1.0]]
    } else {
        frames
    };
    (frames, sprite_corner(rect, center, [0.0; 2], plate_aspect(plate)))
}

/// What a sprite's template asks for besides its pass, which draws it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum H2SpriteKind {
    Plain,
    AlphaTested,
    /// The frame read where its bump map pushes.
    Distortion,
    /// `particle_plasma`: two noise maps read at the quad's corner, no sprite.
    Plasma,
}

/// The kind of the template `template`, by name alone: the distortion one lives
/// under `particle\` too. None for a template that is no sprite's.
fn h2_sprite_kind(template: &str) -> Option<H2SpriteKind> {
    Some(match template.rsplit(['\\', '/']).next().unwrap_or_default() {
        "particle_additive" | "particle_alpha_blend" | "particle_additive_tint" | "particle_alpha_blend_tint" | "particle_alpha_multiply_add" => {
            H2SpriteKind::Plain
        }
        "particle_alpha_blend_distortion" => H2SpriteKind::Distortion,
        "particle_alpha_test_no_lighting_fixed_for_glass" | "particle_alpha_test" => H2SpriteKind::AlphaTested,
        "particle_plasma" => H2SpriteKind::Plasma,
        _ => return None,
    })
}

/// The blend of a template's first pass, as its `shader_pass` stores it in
/// `alpha-blend` of its first implementation (the sprite's).
fn h2_template_blend(tags: &Tags, template: &H2ShaderTemplate) -> Option<AlphaBlendMode> {
    let pass = template.levels.first()?.passes.iter().map(|(_, pass)| pass).find(|pass| !pass.path.is_empty())?;
    let pass = tags.noted(tags.runtime::<H2ShaderPass>(pass, &()))?;
    h2_pass_blend(pass.implementations.first()?.blend)
}

/// A Halo 2 pass's blend as the sprite shader's mode; `None` for one it has
/// no mode for.
fn h2_pass_blend(blend: Option<Dx9Blend>) -> Option<AlphaBlendMode> {
    use Dx9BlendFactor::{DstAlpha, DstColor, One, OneMinusSrcAlpha, SrcAlpha, Zero};
    let Some(blend) = blend else { return Some(AlphaBlendMode::Opaque) };
    if blend.equation != Dx9BlendEquation::Add {
        return None;
    }
    Some(match (blend.source, blend.destination) {
        (One, One) => AlphaBlendMode::Additive,
        (DstColor, Zero) => AlphaBlendMode::Multiply,
        (DstAlpha, One) => AlphaBlendMode::AddSrcTimesDstAlpha,
        (SrcAlpha, One) => AlphaBlendMode::AddSrcTimesSrcAlpha,
        (One, OneMinusSrcAlpha) => AlphaBlendMode::PreMultipliedAlpha,
        (SrcAlpha, OneMinusSrcAlpha) => AlphaBlendMode::AlphaBlend,
        _ => return None,
    })
}

/// The pass of Halo 2's `transparent\particle_plasma` template, which sprite
/// particles and particle models draw with.
const H2_PLASMA_PASS: &str = r"shaders\shader_passes\transparent\particle_plasma";

/// A `Cn` row filled from a bitmap parameter's tiling in the form its
/// `component mask` names, as the pass submit fills it; `None` for a mask that
/// fills no row.
pub fn h2_scale_row(row: &mut [f32; 4], components: ComponentMask, [x, y]: [f32; 2]) -> Option<Dx9RowForm> {
    Some(match components {
        ComponentMask::Row1 => {
            *row = [x, 0.0, 0.0, 0.0];
            Dx9RowForm::Row1
        }
        ComponentMask::Row2 => {
            *row = [0.0, y, 0.0, 0.0];
            Dx9RowForm::Row2
        }
        ComponentMask::Row3 => {
            *row = [0.0, 0.0, x, 0.0];
            Dx9RowForm::Row3
        }
        ComponentMask::SimpleXform => {
            *row = [x, y, 0.0, 0.0];
            Dx9RowForm::SimpleXform
        }
        ComponentMask::ScaleXy => {
            row[0] = x;
            row[1] = y;
            Dx9RowForm::ScaleXy
        }
        ComponentMask::ScaleZw => {
            row[2] = x;
            row[3] = y;
            Dx9RowForm::ScaleZw
        }
        ComponentMask::X | ComponentMask::Y | ComponentMask::Z | ComponentMask::W | ComponentMask::Rgb | ComponentMask::Other => return None,
    })
}

/// Whether a sprite's `random u mirror` or `random v mirror` (`flagged`)
/// shows. MCC Sapien's sprite writer (0x6C6E55-0x6C6FEA) mirrors the
/// sprite's texture coordinates alone, by bit 0 of the particle's random
/// bytes; `particle_plasma`'s vertex shader reads no texture coordinate (its
/// noise maps are read at the quad's corner through c18 and c19), so its
/// noise is never mirrored.
fn h2_random_mirror(flagged: bool, kind: H2SpriteKind) -> bool {
    flagged && kind != H2SpriteKind::Plasma
}

/// The `particle_plasma` pass a shader draws in its transparent layer, at the
/// first level.
fn h2_plasma_pass(shader: &Halo2Shader) -> Option<&Dx9Pass> {
    let level = shader.levels.first()?;
    level.layers[Dx9Layer::Transparent as usize].iter().find(|pass| pass.path.eq_ignore_ascii_case(H2_PLASMA_PASS))
}

/// The bitmap of the first texture stage of `pass`, where the kit has it.
fn h2_first_bitmap(tags: &Tags, pass: &Dx9Pass) -> Option<TagKey> {
    let path = match &pass.textures.first()?.value {
        Dx9ParameterValue::Bitmap(path) if !path.is_empty() => path.as_str(),
        Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Extern(_)
        | Dx9ParameterValue::Missing => return None,
    };
    tags.key((b"bitm", path)).ok().filter(|key| tags.exists(key))
}

/// A Halo 2 system's look and emitters, for the particle reader's table.
pub(crate) fn read_h2_system_parts(
    tags: &Tags,
    system: TagStruct<'_>,
) -> Option<(Arc<ParticleLook>, Vec<Arc<Emitter>>)> {
    let flagged = |wanted: &str| system.has_flag("flags", wanted);
    let look = tags.noted(tags.runtime::<ParticleLook>(system.reference("particle")?, &()))?;
    let h2 = look.halo2.as_ref()?;
    let read = |emitter: &TagStruct<'_>| {
        let scale = if look.model.is_some() { ParticleProperty::fixed(1.0)? } else { h2.scale[0].clone() };
        read_h2_emitter(tags, *emitter, scale, h2.rotation.clone(), &flagged)
    };
    let emitters = system.elements("emitters").iter().filter_map(read).map(Arc::new).collect();
    Some((look, emitters))
}

fn attachment(root: TagStruct<'_>, field: &str) -> Option<TagReference> {
    let reference = root.reference(field)?;
    (reference.group == u32::from_be_bytes(*b"effe"))
        .then(|| TagReference { group: Some(reference.group), path: reference.name.to_owned() })
}

pub(crate) fn read_h2_look(cx: &BuildContext<'_>, tag: &TagFile) -> Option<ParticleLook> {
    let root = tag.root();
    let carried_systems = (!root.elements("attached particle systems").is_empty()).then(|| TagReference {
        group: Some(cx.key().group),
        path: cx.file_name().name.to_string(),
    });
    if tag.header.group_tag == u32::from_be_bytes(*b"PRTM") {
        return read_h2_model(cx, tag, carried_systems);
    }
    let template = root.read_tag_ref_path("shader template")?;
    let kind = h2_sprite_kind(template.trim_end_matches(".shader_template"))?;
    let template = cx.noted(cx.runtime::<H2ShaderTemplate>(root.reference("shader template")?, &()))?;
    let blend = h2_template_blend(cx, &template)?;
    let parameters = root.elements("shader parameters");
    let parameter = |name: &str| {
        parameters
            .iter()
            .find(|entry| entry.read_string_id("name").as_deref() == Some(name))
    };
    let own = cx.noted(particle_shader_halo2(cx, root)).map(Arc::new);
    // `particle_plasma` reads no sprite map: its pass is made from the
    // `.particle`'s parameters as a shader's is (Sapien 0x6C607B, 0x818960).
    // The sprite writer takes the plate from the postprocess's first bitmap
    // property (0x6C70E0: `bitmap properties[0]` at +88h, its bitmap at +4h,
    // the image's width over height): the template's first bitmap,
    // `noise_map_a`, which is also its pass's first stage.
    let named = |name: &str| cx.noted(Tags::key(cx, parameter(name)?.reference("bitmap")?));
    let map = match kind {
        H2SpriteKind::Plasma => h2_first_bitmap(cx, h2_plasma_pass(own.as_ref()?)?),
        H2SpriteKind::Distortion => named("bump_map"),
        H2SpriteKind::Plain | H2SpriteKind::AlphaTested => named("alpha_map_texture"),
    }?;
    let plate = cx.noted(cx.runtime::<BitmapHeader>(&map, &()))?;
    let flagged = |wanted: &str| root.has_flag("flags", wanted);
    let first = root
        .read_int_any("first sequence index")
        .unwrap_or(0)
        .max(0) as usize;
    let (frames, corner) = read_h2_frames(&plate, first);
    // `sub_53CEA0`: `first + random % count`, held inside the bitmap's.
    let sequences = if flagged("select random sequence") {
        let count = root.read_int_any("sequence count").unwrap_or(1).max(1) as usize;
        let last = plate.sequences.len().saturating_sub(1);
        (0..count)
            .map(|at| read_h2_frames(&plate, (first + at).min(last)))
            .collect()
    } else {
        Vec::new()
    };
    // The template's default is 1.
    let distortion = (kind == H2SpriteKind::Distortion)
        .then(|| parameter("distortion_scale").and_then(|entry| entry.read_real("const value")).unwrap_or(1.0));
    let shader = SpriteShader {
        alpha_test: kind == H2SpriteKind::AlphaTested,
        // The plasma's vertex stage reads no sprite: nothing to blend.
        frame_blend: !flagged("disable frame blending") && kind != H2SpriteKind::Plasma,
        distortion,
        h2_plasma: kind == H2SpriteKind::Plasma,
        material: own.map_or_else(|| SurfaceShader::Failed { shader: None, why: "the particle's shader did not load".into() }, SurfaceShader::Halo2),
        ..SpriteShader::plain(blend)
    };
    let billboard = Billboard::named(
        &root
            .read_enum_option("particle billboard style")
            .unwrap_or_default(),
    );
    let property = |name: &str| root.descend(name).and_then(ParticleProperty::unallocated);
    let (mut color, mut alpha, mut scale, mut rotation, mut frame) = (
        property("color")?,
        property("alpha")?,
        property("scale")?,
        property("rotation")?,
        property("frame index")?,
    );
    alpha = alpha.one_where_nothing();
    allocate_seeds(&mut [&mut color, &mut alpha, &mut scale, &mut rotation, &mut frame], SeedRule::InTurnHalo2, 0);
    Some(ParticleLook {
        billboard,
        still_moves: false,
        flip_u: h2_random_mirror(flagged("random u mirror"), kind),
        flip_v: h2_random_mirror(flagged("random v mirror"), kind),
        random_rotation: false,
        intensity_fades: false,
        model: None,
        model_radius: None,
        vertical: flagged("bitmap authored vertically"),
        dies_on_ground: flagged("dies on structure collision"),
        dies_in_media: false,
        dies_at_rest: flagged("dies at rest"),
        // The doubled tint of what is lit comes from a level.
        tint_from_lightmap: false,
        tint_from_diffuse: false,
        h2_lighting: [flagged("receive lightmap lighting"), flagged("tint from diffuse texture")],
        double_sided: true,
        // `sub_61AE40`: a death's `effect` is made where the particle died, and
        // a collision's where it first struck (`sub_53DF20`). A material effect
        // needs the surface's material, which the preview's ground has none
        // of, and a sound draws nothing.
        attachments: [
            ("death effect", ParticleTrigger::Death),
            ("collision effect", ParticleTrigger::Collision),
        ]
        .into_iter()
        .filter_map(|(field, trigger)| Some((trigger, attachment(root, field)?)))
        .collect(),
        // Read only for Halo 3 and ODST: Halo 2's emitters are all on the processor.
        any_attachments: false,
        carried_systems,
        death_scaled_by_speed: true,
        edge_fade: None,
        blur_aspect: None,
        curvature: 0.0,
        one_shot: flagged("frame animation one shot"),
        backwards: flagged("can animate backwards"),
        corner,
        frames,
        sequences,
        aspect: ParticleProperty::fixed(1.0)?,
        color,
        intensity: ParticleProperty::fixed(1.0)?,
        alpha,
        frame,
        rate: ParticleProperty::fixed(0.0)?,
        palette: ParticleProperty::fixed(0.0)?,
        shader: Arc::new(shader),
        halo2: Some(Halo2Look { scale: [scale.clone(), scale.clone(), scale], rotation }),
        halo4: None,
        later_look: false,
        cheap: false,
        used_states: 0,
    })
}

fn read_h2_model(cx: &BuildContext<'_>, tag: &TagFile, carried_systems: Option<TagReference>) -> Option<ParticleLook> {
    let root = tag.root();
    let model = read_particle_mesh(tag).map_err(|error| cx.note(format!("{}: {error}", cx.key().name))).ok()?;
    let material = surface_shader(cx, root.reference("shader"));
    let SurfaceShader::Halo2(shader) = &material else { return None };
    let transparent = shader.transparent();
    // A model draws the second implementation of `particle_plasma`'s pass (MCC
    // Sapien 0x646090 takes implementation 1 at 0x6461E6), and blends as it does.
    let plasma = h2_plasma_pass(shader);
    let pass_blend = plasma.and_then(|pass| {
        let pass = cx.noted(cx.runtime::<H2ShaderPass>((b"spas", pass.path.as_str()), &()))?;
        h2_pass_blend(pass.implementations.get(1)?.blend)
    });
    let blend = if transparent { AlphaBlendMode::AlphaBlend } else { AlphaBlendMode::Opaque };
    let drawn = cx.noted(particle_model_shader_halo2(cx, root.reference("shader")?))?;
    let shader = SpriteShader {
        material: SurfaceShader::Halo2(Arc::new(drawn)),
        alpha_test: plasma.is_none() && material.slots().get(TextureSlot::AlphaTest).is_some(),
        h2_plasma: plasma.is_some(),
        ..SpriteShader::plain(pass_blend.unwrap_or(blend))
    };
    let [mut x, mut y, mut z, mut rotation] =
        unallocated_properties(root, ["scale x", "scale y", "scale z", "rotation"])?;
    allocate_seeds(&mut [&mut x, &mut y, &mut z, &mut rotation], SeedRule::InTurnHalo2, 0);
    Some(ParticleLook {
        billboard: Billboard::named(&root.option("orientation")),
        still_moves: false,
        flip_u: false,
        flip_v: false,
        random_rotation: false,
        intensity_fades: false,
        one_shot: false,
        backwards: false,
        attachments: [("death effect", ParticleTrigger::Death), ("collision effect", ParticleTrigger::Collision)]
            .into_iter()
            .filter_map(|(field, trigger)| Some((trigger, attachment(root, field)?)))
            .collect(),
        any_attachments: false,
        carried_systems,
        death_scaled_by_speed: false,
        model: Some(model),
        model_radius: None,
        vertical: false,
        dies_on_ground: root.has_flag("flags", "dies on structure collision"),
        dies_in_media: false,
        dies_at_rest: root.has_flag("flags", "dies at rest"),
        tint_from_lightmap: false,
        tint_from_diffuse: false,
        h2_lighting: [false; 2],
        double_sided: false,
        edge_fade: None,
        blur_aspect: None,
        curvature: 0.0,
        corner: [-1.0, -1.0, 2.0, 2.0],
        frames: vec![[0.0, 0.0, 1.0, 1.0]],
        sequences: Vec::new(),
        aspect: ParticleProperty::fixed(1.0)?,
        color: ParticleProperty::white(),
        intensity: ParticleProperty::fixed(1.0)?,
        alpha: ParticleProperty::fixed(1.0)?,
        frame: ParticleProperty::fixed(0.0)?,
        rate: ParticleProperty::fixed(0.0)?,
        palette: ParticleProperty::fixed(0.0)?,
        shader: Arc::new(shader),
        halo2: Some(Halo2Look { scale: [x, y, z], rotation }),
        halo4: None,
        later_look: false,
        cheap: false,
        used_states: 0,
    })
}

/// A Halo 2 emitter: Halo 3's without what it added, its rates in ticks and
/// degrees, and `size` and `rotation` scaled by the `.particle`'s.
fn read_h2_emitter(
    tags: &Tags,
    emitter: TagStruct<'_>,
    scale: ParticleProperty,
    rotation: ParticleProperty,
    flagged: &impl Fn(&str) -> bool,
) -> Option<Emitter> {
    let shape = EmissionShape::named(
        &emitter
            .read_enum_option("emission shape")
            .unwrap_or_default(),
    )?;
    let property = |name: &str| emitter.descend(name).and_then(ParticleProperty::unallocated);
    let (mut radius, mut angle, mut rate, mut lifespan) = (
        property("emission radius")?,
        property("emission angle")?,
        property("particle emission rate")?.scaled(30.0),
        property("particle lifespan")?,
    );
    let (mut speed, mut rotation_rate, mut size, mut tint, mut alpha) = (
        property("particle velocity")?,
        property("particle angular velocity")?.scaled(1.0 / 360.0),
        property("particle size")?,
        property("particle tint")?,
        property("particle alpha")?,
    );
    let offset = emitter.read_point3d("translational offset");
    let turn = emitter.read_euler2d("relative direction");
    let (sin_yaw, cos_yaw) = turn.yaw.sin_cos();
    let (sin_pitch, cos_pitch) = turn.pitch.sin_cos();
    let movement = emitter.reference("particle physics").and_then(|tag| tags.noted(tags.tag(tag)));
    let mut movements = movement.as_ref().map_or_else(ParticleMovements::default, |tag| {
        ParticleMovements::read(tags, tag.root(), tags.rules().particles)
    });
    let mut seeded = vec![&mut radius, &mut angle, &mut rate, &mut lifespan, &mut speed, &mut rotation_rate, &mut size, &mut tint, &mut alpha];
    seeded.extend(movements.in_halo2_order());
    allocate_seeds(&mut seeded, SeedRule::InTurnHalo2, 0);
    let ParticleMovements { physics, collider, flock, wind, turbulence } = movements;
    // As tool's postprocess leaves them (`h2_controllers`).
    let controllers = movement
        .as_ref()
        .map_or_else(Vec::new, |tag| h2_controllers(tag.root()));
    let controllers = controllers
        .into_iter()
        .filter(|controller| match controller {
            ParticleController::Physics => physics.is_some(),
            ParticleController::Collider => collider.is_some(),
            ParticleController::Flock => flock.is_some(),
            ParticleController::Wind => wind.is_some(),
        })
        .collect();
    Some(Emitter {
        // Halo 2's own systems are not culled by the gen3 test.
        bounding_radius: 0.0,
        update_terms: None,
        update: ParticleUpdate::Cpu,
        card_lerps: false,
        card_at_rest: false,
        spawn_slack: 0.0001,
        controllers,
        shape,
        points: Vec::new(),
        scroll: [0.0; 2],
        axis: ParticleAxis::named(""),
        reference_axis: 0,
        axis_angle: ParticleProperty::fixed(0.0)?,
        offset: ParticleProperty::fixed_vector([offset.x, offset.y, offset.z])?,
        direction: ParticleProperty::fixed_vector([
            cos_yaw * cos_pitch,
            sin_yaw * cos_pitch,
            sin_pitch,
        ])?,
        radius,
        angle,
        starting: ParticleProperty::fixed(0.0)?,
        most: ParticleProperty::fixed(0.0)?,
        rate,
        lifespan,
        acceleration: ParticleProperty::fixed_vector([0.0; 3])?,
        speed,
        rotation,
        rotation_rate,
        size,
        scale,
        tint,
        alpha,
        black_point: ParticleProperty::fixed(0.0)?,
        physics,
        flock,
        wind,
        collider,
        one_at_a_time: flagged("looping particle"),
        persistent: flagged("persistent particle"),
        bunched: !flagged("spread between ticks"),
        rotation_given: true,
        volume_random: false,
        axis_scale: [1.0; 3],
        turbulence,
        global_force: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;
    use crate::effects::particles::ParticleState;
    use crate::tag_files::test_kits::kit;

    #[test]
    fn sprite_postprocess_keeps_flash_point_visible() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let look = tags.runtime::<ParticleLook>((b"prt3", r"effects\generic\sparks\flash_point"), &())
            .expect("the flash point particle reads");
        assert_eq!(look.alpha.scalar(&ParticleState::default()), 1.0);
    }

    #[test]
    fn alder_leaves_are_a_cached_model_look() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let address = (b"PRTM", r"effects\particle_models\leaves\alder_leaves");
        let look = tags.runtime::<ParticleLook>(address, &()).expect("the alder leaf model reads");
        assert!(look.model.as_deref().is_some_and(|meshes| meshes.iter().any(|mesh| mesh.len() >= 3)));
        assert!(matches!(look.shader.material, SurfaceShader::Halo2(_)));
        let again = tags.runtime::<ParticleLook>(address, &()).expect("the cached model reads");
        assert!(Arc::ptr_eq(&look, &again));
    }

    /// With `BLAM_TEST_H2EK`: `particle_physics\default` (flags physics,
    /// collide with structure, swarm, wind) has the physics, the collider,
    /// the swarm and the wind, in type order (tool's postprocess sorts them),
    /// its swarm read with its parameters. Control: `leaf_falling` (physics,
    /// collide with structure and media, wind; no swarm), whose template is
    /// `default`, swarms not: the postprocess reads the tag's own flags.
    #[test]
    fn halo2_movements_follow_their_own_flags_in_type_order() {
        use ParticleController::{Collider, Flock, Physics, Wind};
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let read = |path: &str| {
            let tag = tags.tag((b"pmov", path)).expect("the kit has it");
            let root = tag.root();
            (h2_controllers(root), ParticleMovements::read(&tags, root, tags.rules().particles).flock.is_some())
        };
        assert_eq!(read(r"effects\particle_physics\default"), (vec![Physics, Collider, Flock, Wind], true));
        assert_eq!(read(r"effects\particle_physics\leaf_falling"), (vec![Physics, Collider, Wind], false), "control: no swarm of its own");
    }

    /// The kind of a Halo 2 sprite by its template's name alone, whichever folder
    /// it is in.
    #[test]
    fn a_halo_2_sprites_kind_comes_from_its_template() {
        let kind = |folder: &str, name: &str| h2_sprite_kind(&format!("shaders\\shader_templates\\{folder}\\{name}"));
        assert_eq!(kind("transparent", "particle_additive"), Some(H2SpriteKind::Plain));
        assert_eq!(kind("transparent", "particle_alpha_multiply_add"), Some(H2SpriteKind::Plain));
        assert_eq!(kind("particle", "particle_alpha_blend_distortion"), Some(H2SpriteKind::Distortion));
        assert_eq!(kind("transparent", "particle_alpha_test_no_lighting_fixed_for_glass"), Some(H2SpriteKind::AlphaTested));
        assert_eq!(kind("particle", "particle_alpha_test"), Some(H2SpriteKind::AlphaTested));
        assert_eq!(kind("transparent", "particle_plasma"), Some(H2SpriteKind::Plasma));
        assert_eq!(kind("transparent", "one_add"), None, "control: no sprite's");
    }

    /// A random mirror flips a sprite's texture coordinates (0x6C6E55):
    /// the plasma reads none, so its noise stays as it is; other sprites
    /// mirror.
    #[test]
    fn a_halo_2_plasma_sprite_does_not_mirror_its_noise() {
        assert!(!h2_random_mirror(true, H2SpriteKind::Plasma));
        assert!(h2_random_mirror(true, H2SpriteKind::Plain));
        assert!(!h2_random_mirror(false, H2SpriteKind::Plain));
    }

    /// With `BLAM_TEST_H2EK`: a particle model drawn with a
    /// `transparent\particle_plasma` shader (`plasma_ring`) reads as one.
    /// Control: `alder_leaves`, whose shader is no plasma, does not.
    #[test]
    fn kit_a_halo_2_plasma_model_reads_as_one() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let plasma = |path: &str| tags.runtime::<ParticleLook>((b"PRTM", path), &()).unwrap_or_else(|error| panic!("{path}: {error}")).shader.h2_plasma;
        assert!(plasma(r"effects\particle_models\mesh_fx\plasma_ring"));
        assert!(!plasma(r"effects\particle_models\leaves\alder_leaves"));
    }

    /// The blend modes of the sprite shader stand for the pass blends of the
    /// same factors.
    #[test]
    fn a_halo_2_pass_blend_is_its_factors() {
        use crate::render_methods::render_method_definitions_halo2::passes::named_blend;
        let named = |mode: &str| {
            let (source, destination) = named_blend(mode).expect(mode);
            h2_pass_blend(Some(Dx9Blend { equation: Dx9BlendEquation::Add, source, destination, constant: [0; 4] }))
        };
        assert_eq!(named("add src times srcalpha"), Some(AlphaBlendMode::AddSrcTimesSrcAlpha));
        assert_eq!(named("alpha blend"), Some(AlphaBlendMode::AlphaBlend));
        assert_eq!(named("add dst times srcalpha inverse"), Some(AlphaBlendMode::PreMultipliedAlpha));
        assert_eq!(named("add"), Some(AlphaBlendMode::Additive));
        assert_eq!(h2_pass_blend(None), Some(AlphaBlendMode::Opaque));
        let subtract = Dx9Blend { equation: Dx9BlendEquation::Subtract, source: Dx9BlendFactor::One, destination: Dx9BlendFactor::One, constant: [0; 4] };
        assert_eq!(h2_pass_blend(Some(subtract)), None);
    }

    /// With `BLAM_TEST_H2EK`: each particle template's blend is read from its
    /// pass's `alpha-blend` (the sprite implementation), through the tag
    /// reader. The table these templates had by name gave additive for the
    /// two additive ones, alpha blend for the two alpha-blend ones, the
    /// distortion and the glass one, premultiplied for multiply-add; the glass
    /// one's pass (`particle_alphatest_fixed_for_glass`) stores `add dst times
    /// srcalpha inverse`, which the table had wrong.
    #[test]
    fn kit_halo_2_particle_templates_blend_as_their_passes() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let blend = |path: &str| {
            let template = tags.runtime::<H2ShaderTemplate>((b"stem", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            h2_template_blend(&tags, &template)
        };
        let templates = [
            (r"shaders\shader_templates\transparent\particle_additive", AlphaBlendMode::AddSrcTimesSrcAlpha),
            (r"shaders\shader_templates\transparent\particle_additive_tint", AlphaBlendMode::AddSrcTimesSrcAlpha),
            (r"shaders\shader_templates\transparent\particle_alpha_blend", AlphaBlendMode::AlphaBlend),
            (r"shaders\shader_templates\transparent\particle_alpha_blend_tint", AlphaBlendMode::AlphaBlend),
            (r"shaders\shader_templates\transparent\particle_alpha_multiply_add", AlphaBlendMode::PreMultipliedAlpha),
            (r"shaders\shader_templates\particle\particle_alpha_blend_distortion", AlphaBlendMode::AlphaBlend),
            (r"shaders\shader_templates\transparent\particle_alpha_test_no_lighting_fixed_for_glass", AlphaBlendMode::PreMultipliedAlpha),
        ];
        for (path, stored) in templates {
            assert_eq!(blend(path), Some(stored), "{path}");
        }
        assert!(blend(r"shaders\shader_templates\particle\particle_alpha_test").is_some(), "particle_alpha_test has a blend of the sprite's");
    }

    /// With `BLAM_TEST_H2EK`: a Halo 2 particle's frames come from sequence
    /// `first`, wrapping past the last, and its quad from that sequence's
    /// first sprite.
    #[test]
    fn h2_particle_frames_come_from_the_first_sequence_wrapped() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let muzzle = tags.runtime::<BitmapHeader>((b"bitm", r"effects\bitmaps\sparks\flash_h_generic_muzzle"), &()).expect("the muzzle flash plate");
        let frame = |[left, right, top, bottom]: [f32; 4]| [left, top, right - left, bottom - top];
        let first_rect = [0.0, 0.390_625, 0.406_25, 0.804_687_5];
        let (frames, corner) = read_h2_frames(&muzzle, 0);
        assert_eq!(frames, [frame(first_rect)]);
        assert_eq!(corner, sprite_corner(first_rect, [0.195_312_5, 0.148_437_5], [0.0; 2], plate_aspect(&muzzle)));
        let fifth_rect = [0.0, 0.410_156_25, 0.0, 0.222_656_25];
        let (frames, corner) = read_h2_frames(&muzzle, 5);
        assert_eq!(frames, [frame(fifth_rect)]);
        assert_eq!(corner, sprite_corner(fifth_rect, [0.093_75, 0.156_25], [0.0; 2], plate_aspect(&muzzle)));
        assert_eq!(read_h2_frames(&muzzle, 17), (frames, corner), "wrapped past the last");
    }
}

