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
use crate::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use crate::render_methods::render_method_definitions_halo2::H2ShaderTemplate;
use crate::render_methods::render_method_definitions_halo2::passes::H2ShaderPass;
use crate::render_methods::render_method_definitions_halo2::{
    ComponentMask, Dx9ParameterValue, Dx9Pass, Halo2Shader, RegisterBank, particle_shader_halo2,
};
use crate::render::parameter_animation::{AnimationOwner, Dx9AnimatedRow, Dx9Animation, Dx9RowForm, animated_vector};
use crate::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::material_rules::ConstantPrecision;
use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::render_methods::render_method_forms::MethodBitmap;
use crate::render_methods::render_state_dx9::Dx9Address;
use blam_shade::interface::TextureKind;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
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

/// `effect_shader_*`'s pixel stage, and whether it is alpha-tested, by the
/// template that names the pass, by name alone: the distortion one lives
/// under `particle\` too. The blend is the pass's own ([`h2_template_blend`]).
/// `particle_alpha_test`'s pass (`particle_alphatest`) combines as the glass
/// one does. `particle_plasma`'s pass combines two noise maps and three
/// colors ([`H2PlasmaLook`]).
pub fn h2_particle_pass(template: &str) -> Option<(ParticleAlbedo, bool)> {
    use ParticleAlbedo::{BrightTint, Diffuse, FrameDistortion, H2Plasma, MultiplyAdd};
    Some(
        match template.rsplit(['\\', '/']).next().unwrap_or_default() {
            "particle_additive" | "particle_alpha_blend" => (Diffuse, false),
            "particle_additive_tint" | "particle_alpha_blend_tint" => (BrightTint, false),
            "particle_alpha_multiply_add" => (MultiplyAdd, false),
            // Its alpha test passes anything above nothing, which the albedo does.
            "particle_alpha_blend_distortion" => (FrameDistortion, false),
            "particle_alpha_test_no_lighting_fixed_for_glass" | "particle_alpha_test" => (Diffuse, true),
            "particle_plasma" => (H2Plasma, false),
            _ => return None,
        },
    )
}

/// The blend of a template's first pass, as its `shader_pass` stores it in
/// `alpha-blend` of its first implementation (the sprite's).
pub fn h2_template_blend(tags: &Tags, template: &H2ShaderTemplate) -> Option<AlphaBlendMode> {
    let pass = template.levels.first()?.passes.iter().map(|(_, pass)| pass).find(|pass| !pass.path.is_empty())?;
    let pass = tags.noted(tags.runtime::<H2ShaderPass>(pass, &()))?;
    h2_pass_blend(pass.implementations.first()?.blend)
}

/// A Halo 2 pass's blend as the sprite shader's mode; `None` for one it has
/// no mode for.
pub fn h2_pass_blend(blend: Option<Dx9Blend>) -> Option<AlphaBlendMode> {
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
pub const H2_PLASMA_PASS: &str = r"shaders\shader_passes\transparent\particle_plasma";

/// The colors `particle_plasma`'s pixel shader reads, in its order: pixel
/// constants c2, c3 and c4 (`#const C2.rgb= $color_medium` and on, in the
/// kit's `shaders_shader_passes_transparent_particle_plasma_0.psh` and
/// `_1.psh`).
pub const H2_PLASMA_COLORS: [&str; 3] = ["color_medium", "color_wide", "color_sharp"];

/// What `particle_plasma`'s pass reads past the particle's own color, as one
/// shader or `.particle` gives it. Its two texture stages are `noise_map_a`
/// and `noise_map_b` (in [`SpriteShader::maps`]' first and fourth places),
/// each read where its row of the vertex stage puts the quad's corner (the
/// sprite's `particle_plasma` vertex shader) or the model's texture
/// coordinate (`particle_model`): `T = uv · row.xy + row.zw`, rows `Cn 0` and
/// `Cn 1` (c18, c19).
#[derive(Debug, Clone, PartialEq)]
pub struct H2PlasmaLook {
    /// [`H2_PLASMA_COLORS`] at rest, as the pixel stage reads them.
    pub colors: [[f32; 3]; 3],
    /// What the shader animates of each color.
    pub color_animations: [Vec<Dx9Animation>; 3],
    /// The pass's vertex rows at rest; the first two are the noise maps'.
    pub rows: [[f32; 4]; DX9_TEXTURE_ROWS],
    pub animated_rows: Vec<Dx9AnimatedRow>,
    /// A particle model's: the pass's second implementation
    /// (`particle_plasma_1.psh`), whose mask takes the particle's alpha
    /// (`T1a= T1b*D0a`) and which writes no alpha (`SRCALPHA= 0`). A sprite
    /// draws the first, which writes the particle's alpha (`SRCALPHA= D1a`).
    /// MCC Sapien's particle model draw (0x646090) takes the postprocess's
    /// implementation 1 (0x6461E6) and its vertex shader; the sprite draw's
    /// 0xA974A0 takes implementation 0 (0xA975F1).
    pub model: bool,
}

impl H2PlasmaLook {
    /// From the pass the shader resolved, as the pass submit fills its
    /// constants: the pixel colors cut to bytes unless animated
    /// ([`ConstantPrecision::Unorm8`]); the `Cn` rows by their maps' tiling and
    /// their transform animations, from `[1, 1, 0, 0]`.
    pub fn of(pass: &Dx9Pass, model: bool) -> Self {
        let value = |name: &str| pass.parameters.iter().find(|(parameter, _)| parameter == name).map(|(_, value)| value);
        let animations = |name: &str| pass.animations.get(name).cloned().unwrap_or_default();
        let color_animations = H2_PLASMA_COLORS.map(|name| animations(name).into_iter().filter(|one| !one.is_transform()).collect::<Vec<_>>());
        let colors = std::array::from_fn(|at| {
            let [red, green, blue] = match value(H2_PLASMA_COLORS[at]) {
                Some(Dx9ParameterValue::Color(color)) => *color,
                Some(Dx9ParameterValue::Value(number)) => [*number; 3],
                Some(Dx9ParameterValue::Bitmap(_) | Dx9ParameterValue::Extern(_) | Dx9ParameterValue::Missing) | None => [0.0; 3],
            };
            let [red, green, blue, _] = ConstantPrecision::Unorm8.pixel_constant([red, green, blue, 1.0], !color_animations[at].is_empty());
            [red, green, blue]
        });
        let mut rows = [[1.0, 1.0, 0.0, 0.0]; DX9_TEXTURE_ROWS];
        let mut animated_rows = Vec::new();
        for constant in pass.vertex_constants.iter().filter(|constant| constant.bank == RegisterBank::Cn) {
            let Some(row) = usize::try_from(constant.register).ok().and_then(|at| rows.get_mut(at)) else { continue };
            let [x, y] = pass.scale(&constant.parameter);
            let Some(form) = h2_scale_row(row, constant.components, [x, y]) else { continue };
            let moves: Vec<_> = animations(&constant.parameter).into_iter().filter(Dx9Animation::is_transform).collect();
            if !moves.is_empty() {
                animated_rows.push(Dx9AnimatedRow { register: usize::try_from(constant.register).unwrap_or(0), form, scale: [x, y, x], animations: moves });
            }
        }
        Self { colors, color_animations, rows, animated_rows, model }
    }

    /// The three colors and the noise maps' two rows at `time`, for a draw no
    /// object stands behind (as an effect's: Halo 2's beams are drawn so).
    pub fn at(&self, time: f64, owner: AnimationOwner<'_>) -> ([[f32; 3]; 3], [[f32; 4]; 2]) {
        let colors = std::array::from_fn(|at| match animated_vector(&self.color_animations[at], time, owner) {
            Some(animated) => {
                let [red, green, blue, _] = ConstantPrecision::Unorm8.pixel_constant(animated, true);
                [red, green, blue]
            }
            None => self.colors[at],
        });
        let mut rows = self.rows;
        for row in &self.animated_rows {
            row.apply(&mut rows, time, owner);
        }
        (colors, [rows[0], rows[1]])
    }
}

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
pub fn h2_random_mirror(flagged: bool, albedo: ParticleAlbedo) -> bool {
    flagged && albedo != ParticleAlbedo::H2Plasma
}

/// The `particle_plasma` pass a shader draws in its transparent layer, at the
/// first level.
pub fn h2_plasma_pass(shader: &Halo2Shader) -> Option<&Dx9Pass> {
    let level = shader.levels.first()?;
    level.layers[Dx9Layer::Transparent as usize].iter().find(|pass| pass.path.eq_ignore_ascii_case(H2_PLASMA_PASS))
}

/// The bitmap of texture stage `stage` of `pass`, sampled as the stage says,
/// with the game's empty map for a stage that names none.
fn h2_stage_map(tags: &Tags, pass: &Dx9Pass, stage: usize) -> Option<(MethodBitmap, Option<TagKey>)> {
    let texture = pass.textures.get(stage)?;
    let path = match &texture.value {
        Dx9ParameterValue::Bitmap(path) => path.as_str(),
        Dx9ParameterValue::Value(_) | Dx9ParameterValue::Color(_) | Dx9ParameterValue::Extern(_) | Dx9ParameterValue::Missing => "",
    };
    let key = (!path.is_empty()).then(|| tags.key((b"bitm", path)).ok()).flatten();
    let bitmap = match &key {
        Some(key) if tags.exists(key) => BitmapUse::Tag(key.clone()),
        Some(key) => BitmapUse::Missing(key.clone()),
        None => tags.rules().materials.empty.of(TextureKind::D2, tags),
    };
    let address = texture.sampler.as_ref().map(|sampler| sampler.address).or(texture.address).unwrap_or([Dx9Address::Wrap; 3]);
    let mode = |address: Dx9Address| match address {
        Dx9Address::Wrap => BitmapAddressMode::Wrap,
        Dx9Address::Mirror => BitmapAddressMode::Mirror,
        Dx9Address::Clamp => BitmapAddressMode::Clamp,
    };
    let sampler = Sampler { address: [mode(address[0]), mode(address[1])], address_w: mode(address[2]), filter: BitmapFilterMode::Bilinear, mips: [None; 2] };
    Some((MethodBitmap { bitmap, image: 0, sampler, lod_bias: LodBias::NONE }, key.filter(|key| tags.exists(key))))
}

/// `maps` and the plasma of a sprite shader drawn with `particle_plasma`'s
/// `pass`: the noise maps first and fourth, as the plasma albedo reads them.
fn h2_plasma_maps(tags: &Tags, pass: &Dx9Pass, model: bool) -> ([Option<MethodBitmap>; 4], Arc<H2PlasmaLook>) {
    let noise_a = h2_stage_map(tags, pass, 0).map(|(map, _)| map);
    let noise_b = h2_stage_map(tags, pass, 1).map(|(map, _)| map);
    ([noise_a, None, None, noise_b], Arc::new(H2PlasmaLook::of(pass, model)))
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
    let (albedo, alpha_test) = h2_particle_pass(template.trim_end_matches(".shader_template"))?;
    let template = cx.noted(cx.runtime::<H2ShaderTemplate>(root.reference("shader template")?, &()))?;
    let blend = h2_template_blend(cx, &template)?;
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
    // `particle_plasma` reads no sprite map: its pass is made from the
    // `.particle`'s parameters as a shader's is (Sapien 0x6C607B, 0x818960).
    // The sprite writer takes the plate from the postprocess's first bitmap
    // property (0x6C70E0: `bitmap properties[0]` at +88h, its bitmap at +4h,
    // the image's width over height): the template's first bitmap,
    // `noise_map_a`, which is also its pass's first stage.
    let (map, maps, plasma) = if albedo == ParticleAlbedo::H2Plasma {
        let shader = cx.noted(particle_shader_halo2(cx, root))?;
        let pass = h2_plasma_pass(&shader)?;
        let (_, key) = h2_stage_map(cx, pass, 0)?;
        let (maps, plasma) = h2_plasma_maps(cx, pass, false);
        (key?, maps, Some(plasma))
    } else {
        let key = cx.noted(Tags::key(cx, parameter(map_name)?.reference("bitmap")?))?;
        let maps = [Some(clamped_plate(BitmapUse::Tag(key.clone()))), None, None, None];
        (key, maps, None)
    };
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
        // The plasma's vertex stage reads no sprite: nothing to blend.
        frame_blend: !flagged("disable frame blending") && albedo != ParticleAlbedo::H2Plasma,
        distortion: distorts.then_some(modulation),
        maps,
        constants: AlbedoConstants {
            modulation,
            ..Default::default()
        },
        h2_plasma: plasma,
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
        flip_u: h2_random_mirror(flagged("random u mirror"), albedo),
        flip_v: h2_random_mirror(flagged("random v mirror"), albedo),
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
    // A model drawn with `particle_plasma` reads its two noise maps and three
    // colors (the pass's second implementation, `particle_model`'s: `T =
    // uv · row.xy + row.zw`, the particle's color in D0), and blends as its
    // pass does.
    let plasma = h2_plasma_pass(shader).map(|pass| {
        let second = cx.noted(cx.runtime::<H2ShaderPass>((b"spas", pass.path.as_str()), &()));
        let blend = second.and_then(|second| h2_pass_blend(second.implementations.get(1)?.blend));
        (h2_plasma_maps(cx, pass, true), blend)
    });
    let textures = material.slots();
    let alpha_test = textures.get(TextureSlot::AlphaTest);
    let base = textures.get(TextureSlot::Base).or(alpha_test).map(|slot| slot.map.clone());
    let blend = if transparent { AlphaBlendMode::AlphaBlend } else { AlphaBlendMode::Opaque };
    let shader = match plasma {
        Some(((maps, plasma), pass_blend)) => SpriteShader {
            albedo: ParticleAlbedo::H2Plasma,
            maps,
            h2_plasma: Some(plasma),
            ..SpriteShader::plain(pass_blend.unwrap_or(blend))
        },
        None => SpriteShader {
            alpha_test: alpha_test.is_some(),
            maps: [base, None, None, None],
            ..SpriteShader::plain(blend)
        },
    };
    let shader = SpriteShader { material, ..shader };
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

    /// The pixel stage of a Halo 2 particle by its template's name alone:
    /// the distortion one, under `particle\`, reads the frame; the two
    /// alpha-tested templates combine alike.
    #[test]
    fn halo_2_passes_come_from_their_templates_and_distortion_reads_the_frame() {
        let pass = |folder: &str, name: &str| h2_particle_pass(&format!("shaders\\shader_templates\\{folder}\\{name}"));
        assert_eq!(pass("transparent", "particle_additive"), Some((ParticleAlbedo::Diffuse, false)));
        assert_eq!(pass("transparent", "particle_alpha_blend_tint"), Some((ParticleAlbedo::BrightTint, false)));
        assert_eq!(pass("transparent", "particle_alpha_multiply_add"), Some((ParticleAlbedo::MultiplyAdd, false)));
        assert_eq!(pass("particle", "particle_alpha_blend_distortion"), Some((ParticleAlbedo::FrameDistortion, false)));
        assert_eq!(pass("transparent", "particle_alpha_test_no_lighting_fixed_for_glass"), Some((ParticleAlbedo::Diffuse, true)));
        assert_eq!(pass("particle", "particle_alpha_test"), Some((ParticleAlbedo::Diffuse, true)));
        assert_eq!(pass("transparent", "particle_plasma"), Some((ParticleAlbedo::H2Plasma, false)));
    }

    /// `particle_plasma`'s colors are the pass's, cut to bytes as the
    /// compiler packs them; its noise maps' rows (`Cn 0`, `Cn 1`) are filled
    /// by their tiling in the form their mask names, from `[1, 1, 0, 0]`.
    #[test]
    fn a_halo_2_plasma_reads_its_colors_and_its_noise_rows() {
        use crate::render_methods::render_method_definitions_halo2::Dx9VertexConstant;
        let constant = |parameter: &str, register| Dx9VertexConstant {
            parameter: parameter.to_owned(),
            bank: RegisterBank::Cn,
            register,
            components: ComponentMask::SimpleXform,
        };
        let pass = Dx9Pass {
            path: H2_PLASMA_PASS.to_owned(),
            parameters: vec![
                ("color_medium".to_owned(), Dx9ParameterValue::Color([0.5, 0.25, 1.0])),
                ("color_sharp".to_owned(), Dx9ParameterValue::Color([2.0, -1.0, 0.1])),
            ],
            vertex_constants: vec![constant("noise_map_a", 0), constant("noise_map_b", 1)],
            scales: [("noise_map_b".to_owned(), [4.0, 2.0])].into_iter().collect(),
            ..Dx9Pass::default()
        };
        let plasma = H2PlasmaLook::of(&pass, true);
        assert!(plasma.model);
        assert_eq!(plasma.colors[0], [127.0 / 255.0, 63.0 / 255.0, 1.0], "cut to bytes, rounded down");
        assert_eq!(plasma.colors[1], [0.0; 3], "what nothing gives is black");
        assert_eq!(plasma.colors[2], [1.0, 0.0, 25.0 / 255.0], "cut to 0..1");
        assert_eq!(plasma.rows[0], [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(plasma.rows[1], [4.0, 2.0, 0.0, 0.0]);
        let owner = AnimationOwner::Level { number: 0.0, interpolators: crate::objects::object_functions::names::FunctionsAt::EMPTY };
        assert_eq!(plasma.at(3.0, owner), (plasma.colors, [plasma.rows[0], plasma.rows[1]]), "nothing animates it");
    }

    /// A random mirror flips a sprite's texture coordinates (0x6C6E55):
    /// the plasma reads none, so its noise stays as it is; other sprites
    /// mirror.
    #[test]
    fn a_halo_2_plasma_sprite_does_not_mirror_its_noise() {
        assert!(!h2_random_mirror(true, ParticleAlbedo::H2Plasma));
        assert!(h2_random_mirror(true, ParticleAlbedo::Diffuse));
        assert!(!h2_random_mirror(false, ParticleAlbedo::Diffuse));
    }

    /// With `BLAM_TEST_H2EK`: a particle model drawn with a
    /// `transparent\particle_plasma` shader (`plasma_ring`) reads its two
    /// noise maps and three colors as the model implementation of that pass.
    /// Control: `alder_leaves`, whose shader is no plasma, keeps its base map.
    #[test]
    fn kit_a_halo_2_plasma_model_reads_its_noise_maps_and_colors() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let look = tags.runtime::<ParticleLook>((b"PRTM", r"effects\particle_models\mesh_fx\plasma_ring"), &()).expect("the plasma ring reads");
        assert_eq!(look.shader.albedo, ParticleAlbedo::H2Plasma);
        assert!(look.shader.maps[0].is_some() && look.shader.maps[3].is_some(), "noise_map_a and noise_map_b");
        let plasma = look.shader.h2_plasma.as_deref().expect("its colors and rows");
        assert!(plasma.model);
        assert!(plasma.colors.iter().any(|color| color.iter().any(|channel| *channel > 0.0)), "{:?}", plasma.colors);
        let leaves = tags.runtime::<ParticleLook>((b"PRTM", r"effects\particle_models\leaves\alder_leaves"), &()).expect("the alder leaf model reads");
        assert_eq!(leaves.shader.albedo, ParticleAlbedo::Diffuse);
        assert!(leaves.shader.h2_plasma.is_none());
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

