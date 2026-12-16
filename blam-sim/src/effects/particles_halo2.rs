//! Halo 2's particle systems: its `.particle` looks and emitters, read into
//! the shared particle field's terms, and the LOD its tool bakes.

use blam_tags::bitmap::BitmapDefinition;
use blam_tags::TagStruct;

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use blam_tags::render_method::AlphaBlendMode;
use crate::effects::particles::AlbedoConstants;
use crate::effects::particles::Billboard;
use crate::effects::particles::EmissionShape;
use crate::effects::particles::Emitter;
use crate::effects::particles::MOST_FRAMES;
use crate::effects::particles::ParticleAlbedo;
use crate::effects::particles::ParticleAxis;
use crate::effects::particles::ParticleController;
use crate::effects::particles::ParticleLook;
use crate::effects::particles::ParticleProperty;
use crate::effects::particles::ParticleTrigger;
use crate::effects::particles::ParticleUpdate;
use crate::effects::particles::SeedAllocator;
use crate::effects::particles::SpriteShader;
use crate::effects::particles::plate_aspect;
use crate::effects::particles::read_collider_of;
use crate::effects::particles::read_h2_flock;
use crate::effects::particles::read_movement;
use crate::effects::particles::sprite_corner;
use crate::effects::particles::sprite_frame;
use crate::effects::particles::H2_LOD;
use crate::effects::particles::baked_lod_with;
use blam_tags::bitmap::SamplerKind;
use std::sync::Arc;

/// Halo 2 tool's particle system postprocess (`sub_80D2A0`), [`H2_LOD`]: out
/// and its feather default to 30 and 10, and only a system shown in any
/// camera mode gets the near pair, from how fast it emits. A feather left at
/// nothing stays so: `calc_lod_amount` (tag_test `sub_5D7990`) tests `near +
/// feather` with it, so there is no fade, and only multiplies by the inverse
/// it bakes.
pub fn h2_baked_lod(
    raw: [f32; 4],
    any_camera: bool,
    rates: impl Iterator<Item = f32>,
) -> [f32; 4] {
    baked_lod_with(raw, any_camera, rates, H2_LOD)
}

/// A Halo 2 `particle_physics`' movements as tool's postprocess leaves them
/// (`sub_6A0E80`, MCC halo2_mcc_tool): one for each type the tag's own flags
/// ask for (`physics`; any `collide with`; `swarm`; `wind`), the others
/// removed, sorted by type, which is the order `sub_53DE50` (halo2_tag_test)
/// runs them in.
pub fn h2_controllers(movement: TagStruct<'_>) -> Vec<ParticleController> {
    let flagged = |name: &str| has_flag(movement, "flags", name);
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
    plate: &BitmapDefinition,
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
pub fn read_h2_system_parts(
    reader: &crate::tag_files::tag_loader::TagLoader,
    system: TagStruct<'_>,
    path: &str,
) -> Option<(Arc<ParticleLook>, Vec<Arc<Emitter>>)> {
    let flagged = |wanted: &str| has_flag(system, "flags", wanted);
    let (look, scale, rotation) = read_h2_look(reader, path)?;
    let read = |emitter: &TagStruct<'_>| {
        read_h2_emitter(reader, *emitter, scale.clone(), rotation.clone(), &flagged)
    };
    Some((
        Arc::new(look),
        elements(system, "emitters")
            .iter()
            .filter_map(read)
            .map(Arc::new)
            .collect(),
    ))
}

/// [`h2_baked_lod`], as the particle reader's table holds it.
pub fn h2_baked_lod_of(
    raw: [f32; 4],
    any_camera: bool,
    rates: &mut dyn Iterator<Item = f32>,
) -> [f32; 4] {
    h2_baked_lod(raw, any_camera, rates)
}

/// A Halo 2 `.particle`, and the two properties of a quad that Halo 3 moved to
/// its emitters.
pub fn read_h2_look(
    reader: &crate::tag_files::tag_loader::TagLoader,
    path: &str,
) -> Option<(ParticleLook, ParticleProperty, ParticleProperty)> {
    let tag = reader.load(path, "particle", *b"prt3").ok()?;
    let root = tag.root();
    let template = root.read_tag_ref_path("shader template")?;
    let (albedo, blend, alpha_test) =
        h2_particle_pass(template.trim_end_matches(".shader_template"))?;
    let parameters = elements(root, "shader parameters");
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
    let map = parameter(map_name)?
        .read_tag_ref_path("bitmap")
        .filter(|path| !path.is_empty())?;
    let plate = reader.load(&map, "bitmap", *b"bitm").ok()?;
    let flagged = |wanted: &str| has_flag(root, "flags", wanted);
    let first = root
        .read_int_any("first sequence index")
        .unwrap_or(0)
        .max(0) as usize;
    let plate = BitmapDefinition::from_tag(&plate);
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
        base_map: Some(reader.read_gen3_bitmap(&map, 0, SamplerKind::Texture2D)?),
        constants: AlbedoConstants {
            modulation,
            ..Default::default()
        },
        ..SpriteShader::plain(blend)
    };
    let mut seeds = SeedAllocator::default();
    let billboard = Billboard::named(
        &root
            .read_enum_option("particle billboard style")
            .unwrap_or_default(),
    );
    let mut property = |name: &str| ParticleProperty::named(root, name, &mut seeds);
    let (color, alpha, scale, rotation, frame) = (
        property("color")?,
        property("alpha")?,
        property("scale")?,
        property("rotation")?,
        property("frame index")?,
    );
    let look = ParticleLook {
        billboard,
        still_moves: false,
        flip_u: flagged("random u mirror"),
        flip_v: flagged("random v mirror"),
        random_rotation: false,
        intensity_fades: false,
        model: None,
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
        .filter_map(|(field, trigger)| {
            let (group, path) = root.read_tag_ref_with_group(field)?;
            (group == u32::from_be_bytes(*b"effe") && !path.is_empty()).then_some((trigger, path))
        })
        .collect(),
        // Read only for Halo 3 and ODST: Halo 2's emitters are all on the processor.
        any_attachments: false,
        carried_systems: (!elements(root, "attached particle systems").is_empty())
            .then(|| path.to_owned()),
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
        material: None,
        exposed: false,
        later_look: false,
        cheap: false,
        used_states: 0,
    };
    Some((look, scale, rotation))
}

/// A Halo 2 emitter: Halo 3's without what it added, its rates in ticks and
/// degrees, and `size` and `rotation` scaled by the `.particle`'s.
pub fn read_h2_emitter(
    reader: &crate::tag_files::tag_loader::TagLoader,
    emitter: TagStruct<'_>,
    scale: ParticleProperty,
    rotation: ParticleProperty,
    flagged: &impl Fn(&str) -> bool,
) -> Option<Emitter> {
    let mut seeds = SeedAllocator::default();
    let shape = EmissionShape::named(
        &emitter
            .read_enum_option("emission shape")
            .unwrap_or_default(),
    )?;
    let mut property = |name: &str| ParticleProperty::named(emitter, name, &mut seeds);
    let (radius, angle, rate, lifespan) = (
        property("emission radius")?,
        property("emission angle")?,
        property("particle emission rate")?.scaled(30.0),
        property("particle lifespan")?,
    );
    let (speed, rotation_rate, size, tint, alpha) = (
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
    let movement = emitter
        .read_tag_ref_path("particle physics")
        .filter(|path| !path.is_empty())
        .and_then(|path| reader.load(&path, "particle_physics", *b"pmov").ok());
    let physics = movement
        .as_ref()
        .and_then(|tag| read_movement(reader, tag.root(), &mut seeds));
    let collider = movement
        .as_ref()
        .and_then(|tag| read_collider_of(reader, tag.root(), &mut seeds));
    let flock = movement
        .as_ref()
        .and_then(|tag| read_h2_flock(reader, tag.root(), &mut seeds));
    let wind = movement
        .as_ref()
        .and_then(|tag| crate::effects::particles::read_h2_wind(reader, tag.root(), &mut seeds));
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
        turbulence: None,
        global_force: None,
    })
}

