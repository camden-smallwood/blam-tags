//! Halo 2's sprite and model particle looks and their emitters.

use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::render_method::AlphaBlendMode;
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::particles::look::{Halo2Look, read_particle_mesh, unallocated_properties};
use crate::effects::particles::shader::clamped_plate;
use crate::effects::particles::{
    AlbedoConstants, Billboard, EmissionShape, Emitter, MOST_FRAMES, ParticleAlbedo, ParticleAxis,
    ParticleController, ParticleLook, ParticleMovements, ParticleProperty, ParticleTrigger, ParticleUpdate,
    SeedRule, SpriteShader, allocate_seeds, plate_aspect, sprite_corner, sprite_frame,
};
use crate::render_methods::material_resolve::slots::TextureSlot;
use crate::render_methods::render_method_forms::BitmapUse;
use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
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
        assert!(matches!(look.material(), SurfaceShader::Halo2(_)));
        let again = tags.runtime::<ParticleLook>(address, &()).expect("the cached model reads");
        assert!(Arc::ptr_eq(&look, &again));
    }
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

/// `effect_shader_*`'s pixel stage and blend, by the template that names the
/// pass, by name alone: the distortion one lives under `particle\` too.
pub fn h2_particle_pass(template: &str) -> Option<(ParticleAlbedo, AlphaBlendMode, bool)> {
    use ParticleAlbedo::{BrightTint, Diffuse, FrameDistortion, MultiplyAdd};
    Some(
        match template.rsplit(['\\', '/']).next().unwrap_or_default() {
            "particle_additive" => (Diffuse, AlphaBlendMode::AddSrcTimesSrcAlpha, false),
            "particle_additive_tint" => (BrightTint, AlphaBlendMode::AddSrcTimesSrcAlpha, false),
            "particle_alpha_blend" => (Diffuse, AlphaBlendMode::AlphaBlend, false),
            "particle_alpha_blend_tint" => (BrightTint, AlphaBlendMode::AlphaBlend, false),
            "particle_alpha_multiply_add" => (MultiplyAdd, AlphaBlendMode::PreMultipliedAlpha, false),
            // Its alpha test passes anything above nothing, which the albedo does.
            "particle_alpha_blend_distortion" => (FrameDistortion, AlphaBlendMode::AlphaBlend, false),
            "particle_alpha_test_no_lighting_fixed_for_glass" => {
                (Diffuse, AlphaBlendMode::AlphaBlend, true)
            }
            _ => return None,
        },
    )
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
    let (albedo, blend, alpha_test) =
        h2_particle_pass(template.trim_end_matches(".shader_template"))?;
    let parameters = root.elements("shader parameters");
    let parameter = |name: &str| {
        parameters
            .iter()
            .find(|entry| entry.read_string_id("name").as_deref() == Some(name))
    };
    let distorts = albedo == ParticleAlbedo::FrameDistortion;
    let map_name = if distorts {
        "bump_map"
    } else {
        "alpha_map_texture"
    };
    let map = parameter(map_name)?.reference("bitmap")?;
    let plate = cx.noted(cx.runtime::<BitmapHeader>(map, &()))?;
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
    // The distortion's pixel shader reads `distortion_scale` where the others
    // read `modulation_factor`; its template's default is 1.
    let modulation = if distorts {
        parameter("distortion_scale")
            .and_then(|entry| entry.read_real("const value"))
            .unwrap_or(1.0)
    } else {
        parameter("modulation_factor")
            .and_then(|entry| entry.read_real("const value"))
            .unwrap_or(0.0)
    };
    let shader = SpriteShader {
        albedo,
        alpha_test,
        frame_blend: !flagged("disable frame blending"),
        distortion: distorts.then_some(modulation),
        maps: [Some(clamped_plate(BitmapUse::Tag(cx.noted(Tags::key(cx, map))?))), None, None, None],
        constants: AlbedoConstants {
            modulation,
            ..Default::default()
        },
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
        flip_u: flagged("random u mirror"),
        flip_v: flagged("random v mirror"),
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
        exposed: false,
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
    let textures = material.slots();
    let alpha_test = textures.get(TextureSlot::AlphaTest);
    let base = textures.get(TextureSlot::Base).or(alpha_test).map(|slot| slot.map.clone());
    let blend = if transparent { AlphaBlendMode::AlphaBlend } else { AlphaBlendMode::Opaque };
    let shader = SpriteShader {
        material,
        alpha_test: alpha_test.is_some(),
        maps: [base, None, None, None],
        ..SpriteShader::plain(blend)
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
        exposed: false,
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

