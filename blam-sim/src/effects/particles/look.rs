//! A particle's look: billboard, albedo and lighting, its frames and mesh, and how it is read.

use crate::effects::particles::emitter::ParticleTrigger;
use crate::effects::particles::particle_definitions_halo4::{Halo4ParticleLook, sprite_placement};
use crate::effects::particles::property::ParticleProperty;
use crate::effects::particles::rules::{MOST_FRAMES, still_particles_move};
use crate::effects::particles::seeds::{SeedRule, allocate_seeds};
use crate::effects::particles::shader::SpriteShader;
use crate::render_methods::render_method_forms::{BitmapUse, MethodPlace};
use crate::render_methods::surface_shader::SurfaceShader;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};
use crate::tag_files::TagLoadError;
use blam_tags::bitmap::{BitmapHeader, BitmapSprite};
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// `c_particle_definition`'s billboard styles, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Billboard {
    ScreenFacing,
    CameraFacing,
    ScreenParallel,
    ScreenPerpendicular,
    ScreenVertical,
    ScreenHorizontal,
    LocalVertical,
    LocalHorizontal,
    World,
    VelocityHorizontal,
}

impl Billboard {
    pub fn named(name: &str) -> Self {
        match name {
            "camera facing" => Self::CameraFacing,
            "parallel to direction" => Self::ScreenParallel,
            "perpendicular to direction" => Self::ScreenPerpendicular,
            "vertical" => Self::ScreenVertical,
            "horizontal" => Self::ScreenHorizontal,
            "local vertical" => Self::LocalVertical,
            "local horizontal" => Self::LocalHorizontal,
            "world (particle models)" => Self::World,
            "velocity horizontal (particle models)" => Self::VelocityHorizontal,
            _ => Self::ScreenFacing,
        }
    }
}

/// How `sample_diffuse` reads the maps, by the `albedo` option's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleAlbedo {
    Diffuse = 0,
    DiffuseBillboardAlpha = 1,
    DiffuseSpriteAlpha = 2,
    Palette = 3,
    PaletteBillboardAlpha = 4,
    PaletteSpriteAlpha = 5,
    /// ODST's: tinted, less so the brighter the texel.
    DiffuseModulated = 6,
    /// ODST's: a ramp lit by the particle's palette value.
    PaletteGlow = 7,
    /// ODST's: two noises' difference, looked up in the palette.
    PalettePlasma = 8,
    /// Halo 2's `effect_shader_*_tint`: the texel's fourth power toward itself
    /// by the tint, so that bright stays white.
    BrightTint = 9,
    /// Halo 2's `effect_shader_alpha_multiply_add`, whose colour and alpha part.
    MultiplyAdd = 10,
    /// Halo 2's `effect_shader_alphablend_distortion`: the frame as it stands,
    /// read where its `v8u8` bump map pushes, times the particle's colour.
    FrameDistortion = 11,
    /// Reach's `palettized_2d_plasma`: the plasma's noises with no alpha
    /// term, looked up at the depth fade rather than the palette value.
    Palette2dPlasma = 12,
    /// Halo 2's `particle_plasma`: two noise maps' difference, sharpened and
    /// colored by its three colors, masked by the plain plasma and times the
    /// particle's color.
    H2Plasma = 13,
}

/// What ODST's three new albedo options read.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AlbedoConstants {
    pub tint: [f32; 3],
    pub modulation: f32,
    pub alpha_modulation: f32,
    pub base_xform: [f32; 4],
    pub second_xform: [f32; 4],
}

impl ParticleAlbedo {
    pub fn named(name: &str) -> Self {
        match name {
            "diffuse_plus_billboard_alpha" => Self::DiffuseBillboardAlpha,
            "diffuse_plus_sprite_alpha" => Self::DiffuseSpriteAlpha,
            "palettized" => Self::Palette,
            "palettized_plus_billboard_alpha" => Self::PaletteBillboardAlpha,
            "palettized_plus_sprite_alpha" | "palettized_plus_alpha" => Self::PaletteSpriteAlpha,
            "diffuse_modulated" => Self::DiffuseModulated,
            "palettized_glow" => Self::PaletteGlow,
            "palettized_plasma" => Self::PalettePlasma,
            "palettized_2d_plasma" => Self::Palette2dPlasma,
            _ => Self::Diffuse,
        }
    }
}

/// A `.particle`.
#[derive(Debug, Clone)]
pub struct ParticleLook {
    /// `dies at rest`.
    pub dies_at_rest: bool,
    /// Whether a speed of none is nudged to a little.
    pub still_moves: bool,
    pub billboard: Billboard,
    pub flip_u: bool,
    pub flip_v: bool,
    pub random_rotation: bool,
    pub intensity_fades: bool,
    pub one_shot: bool,
    pub backwards: bool,
    /// `attachments`: effects its particles start, by what starts them.
    pub attachments: Vec<(ParticleTrigger, TagReference)>,
    /// Whether the tag lists any attachment at all, which is what keeps its
    /// emitters off the card (`c_particle_definition::postprocess`).
    pub any_attachments: bool,
    /// A Halo 2 particle with `attached particle systems`: its own tag.
    pub carried_systems: Option<TagReference>,
    /// Halo 2: `sub_61AE40` scales a death or collision effect by `speed - 0.5`.
    pub death_scaled_by_speed: bool,
    /// `s_mesh_variant_list`: what `Model` draws in place of a quad.
    pub model: Option<Arc<[Vec<blam_tags::ParticleVertex>]>>,
    pub(crate) model_radius: Option<f32>,
    /// `bitmap authored vertically`: a quarter turn, for what is not a mesh.
    pub vertical: bool,
    /// `dies on structure collision`.
    pub dies_on_ground: bool,
    /// `dies in media`: killed by a collider's hit on water
    /// (`update_particles_collider`, a `_collision_result_media` hit).
    pub dies_in_media: bool,
    /// `tint from lightmap`.
    pub tint_from_lightmap: bool,
    /// `tint from diffuse texture` (Ares `particle_definitions.cpp:230`).
    pub tint_from_diffuse: bool,
    /// Halo 2's `receive lightmap lighting` and `tint from diffuse texture`
    /// (H2-FX-AUDIT, `add_particle` 0x53CEA0 and `sub_8154A0`): the colour
    /// takes twice the system's colour made from the effect's lightmap and
    /// diffuse samples ([`h2_system_color`]).
    pub h2_lighting: [bool; 2],
    pub double_sided: bool,
    /// `fade when viewed edge-on`: `1 / range` and the cutoff, in radians.
    pub edge_fade: Option<[f32; 2]>,
    /// `motion blur`'s stretch.
    pub blur_aspect: Option<f32>,
    /// The postprocess's: at 1, a hemisphere.
    pub curvature: f32,
    /// `m_sprite`: the quad's corner and size in its own units.
    pub corner: [f32; 4],
    /// `m_frames`: left, top, width and height.
    pub frames: Vec<[f32; 4]>,
    /// Halo 2's `select random sequence`: each sequence's frames and corner,
    /// one of which a particle takes at birth. Empty for one sequence.
    pub sequences: Vec<(Vec<[f32; 4]>, [f32; 4])>,
    pub aspect: ParticleProperty,
    pub color: ParticleProperty,
    pub intensity: ParticleProperty,
    pub alpha: ParticleProperty,
    pub frame: ParticleProperty,
    pub rate: ParticleProperty,
    pub palette: ParticleProperty,
    pub shader: Arc<SpriteShader>,
    pub(crate) halo2: Option<Halo2Look>,
    pub halo4: Option<Halo4ParticleLook>,
    /// Halo 3's colours are light, and Halo 2's are what shows.
    pub exposed: bool,
    /// Reach's and Halo 4's own game time, lighting, exposure and shapes:
    /// [`crate::effects::particles::ParticleRules::later_look`].
    pub later_look: bool,
    /// Reach's `uses cheap shader`: `particle_render_fast.hlsl`.
    pub cheap: bool,
    /// Reach's `runtime m_used_particle_states` (prt3+460): the states its
    /// properties read, seeds allocated included, which its emitters' seeds
    /// must go around. None for Halo 3's.
    pub used_states: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Halo2Look {
    pub scale: [ParticleProperty; 3],
    pub rotation: ParticleProperty,
}

impl ParticleLook {
    pub fn material(&self) -> &SurfaceShader {
        &self.shader.material
    }
}

/// The `lighting` option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleLighting {
    None,
    Ambient,
    Directional,
    /// Reach's `per_vertex_ambient`: the probe's ambient, on the vertex.
    PerVertexAmbient,
    /// Reach's `per_pixel_smooth`: between the probe's dark and bright, by
    /// how the bent normal faces its bright direction.
    PerPixelSmooth,
}

/// `ravi_order_0` and `ravi_order_3`, of `calculate_and_set_ravi_constants`'
/// ten: the ambient, or what comes from `normal`.
pub fn ravi(
    lighting: ParticleLighting,
    normal: [f32; 3],
    constants: &[[f32; 4]; 10],
) -> [f32; 3] {
    const C1: f32 = 0.429_043;
    const C2: f32 = 0.511_664;
    const C4: f32 = 0.886_227;
    let product = |a: [f32; 3], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [x, y, z] = normal;
    std::array::from_fn(|channel| {
        let ambient = C4 * constants[0][channel];
        let value = if lighting == ParticleLighting::Ambient {
            ambient
        } else {
            let linear = product(normal, constants[1 + channel]);
            let first = product([x * y, y * z, z * x], constants[4 + channel]);
            let [a, b, c, d] = constants[7 + channel];
            let second = x * x * a + y * y * b + z * z * c + d / 3.0;
            ambient - 2.0 * C2 * linear - 2.0 * C1 * first - C1 * second
        };
        value / std::f32::consts::PI
    })
}

/// `postprocess_frame_animation`'s `m_sprite`, from a sprite's left, right, top
/// and bottom, its registration point, and the particle's `center offset`.
pub fn sprite_corner(
    rect: [f32; 4],
    center: [f32; 2],
    offset: [f32; 2],
    plate_aspect: f32,
) -> [f32; 4] {
    let [left, right, top, bottom] = rect;
    let (width, height) = (right - left, bottom - top);
    if width <= 0.0 || height <= 0.0 {
        return [-plate_aspect, -1.0, 2.0 * plate_aspect, 2.0];
    }
    let (mut scale_x, mut scale_y) = (1.0, 1.0);
    if width <= height {
        scale_x = width / height;
    } else {
        scale_y = height / width;
    }
    scale_x *= plate_aspect;
    let shift_x = 2.0 * (center[0] + offset[0]) / width - 1.0;
    let shift_y = 2.0 * (center[1] - offset[1]) / height - 1.0;
    let (x, y) = ((-1.0 - shift_x) * scale_x, (-1.0 - shift_y) * scale_y);
    [
        x,
        y,
        (1.0 - shift_x) * scale_x - x,
        (1.0 - shift_y) * scale_y - y,
    ]
}

/// `postprocess_frame_animation`: the quad from the first sequence's sprite at
/// the starting frame, and the frames from `first + 1`'s, manual ones first.
/// The sprite a starting frame `start` (a fraction of `count`) lands on: Halo 3
/// MCC Sapien (0x1405C23AF) floors `count · start`, rounds it half away from 0
/// and takes the signed remainder by `len` (0x1405C23E6). None where that is
/// negative: `tag_block_get_element` (0x140396FD0) then raises its halting
/// assert, "#%d is not a valid sprite index" (0x80001EB6 at 0x140E40DB8, through
/// 0x1403844E0), so Sapien never draws the particle. Reach MCC Sapien takes the
/// same path (0x140641882 to 0x1406418BF); its element lookup (0x1403CD700)
/// compares the index unsigned and raises `assert_handle_slim_dynamic`
/// (0x1401D1C60), which reports and then reads before the block's start, so
/// there is no sprite the game means to draw there either.
pub fn starting_sprite(count: usize, start: f32, len: usize) -> Option<usize> {
    let index = (count as f32 * start).floor() as i64 % len.max(1) as i64;
    usize::try_from(index).ok()
}

/// Registration and UV frames from the plate itself. None for a starting
/// frame the game asserts on ([`starting_sprite`]).
pub fn plate_frames(
    plate: &BitmapHeader,
    first: usize,
    offset: [f32; 2],
    start: f32,
    one_shot: bool,
) -> Option<(Vec<[f32; 4]>, [f32; 4])> {
    let sequences = &plate.sequences;
    let (mut rect, mut center) = ([0.0, 1.0, 0.0, 1.0], [0.5, 0.5]);
    if let Some(sequence) = sequences.get(first % sequences.len().max(1)) {
        let sprites = &sequence.sprites;
        let count = if one_shot {
            sprites.len().saturating_sub(1)
        } else {
            sprites.len()
        };
        // Sapien looks for no sprite at all with a count of 0 (0x1405C23AD).
        if count > 0
            && let Some(sprite) = sprites.get(starting_sprite(count, start, sprites.len())?) {
                rect = sprite.rect();
                center = sprite.registration_point;
            }
    }
    let frames: Vec<[f32; 4]> = plate
        .gpu_frame_sequence(first)
        .map_or(&[][..], |sequence| &sequence.sprites)
        .iter()
        .take(MOST_FRAMES)
        .map(sprite_frame)
        .collect();
    let frames = if frames.is_empty() {
        vec![[rect[0], rect[2], rect[1] - rect[0], rect[3] - rect[2]]]
    } else {
        frames
    };
    Some((frames, sprite_corner(rect, center, offset, plate_aspect(plate))))
}

/// A sprite as a frame list keeps it: left, top, width and height.
pub fn sprite_frame(sprite: &BitmapSprite) -> [f32; 4] {
    let [left, right, top, bottom] = sprite.rect();
    [left, top, right - left, bottom - top]
}

/// The shape of a plate's first image, width over height; one for a plate
/// with no images or no height.
pub fn plate_aspect(plate: &BitmapHeader) -> f32 {
    plate.images.first().map_or(1.0, |image| {
        if image.height == 0 {
            1.0
        } else {
            f32::from(image.width) / f32::from(image.height)
        }
    })
}

/// A `particle_model`'s meshes, each a triangle list, or why there are none.
pub(crate) fn read_particle_mesh(tag: &TagFile) -> Result<Arc<[Vec<blam_tags::ParticleVertex>]>, String> {
    let meshes =
        blam_tags::particle_model_meshes(tag, "particle_model").map_err(|error| error.to_string())?;
    let triangles = |mesh: &blam_tags::ParticleObjectMesh| {
        let (triangles, _) = mesh.indices.as_chunks::<3>();
        triangles
            .iter()
            .filter_map(|&[a, b, c]| {
                Some([
                    *mesh.vertices.get(a as usize)?,
                    *mesh.vertices.get(b as usize)?,
                    *mesh.vertices.get(c as usize)?,
                ])
            })
            .flatten()
            .collect::<Vec<_>>()
    };
    let meshes: Vec<_> = meshes
        .iter()
        .map(triangles)
        .collect();
    if meshes.iter().all(Vec::is_empty) {
        return Err("it has no triangles".to_owned());
    }
    Ok(meshes.into())
}

impl RuntimeTag for ParticleLook {
    type Params = ();
    const LAYER: u8 = 34;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let look = if cx.rules().particles.halo2_layout {
            crate::effects::particles_halo2::read_h2_look(cx, &tag)
        } else {
            particle_postprocess(cx, tag.root())
        };
        look.ok_or_else(|| TagLoadError::NotUsable {
            file: format!("{}.{}", cx.key().name, cx.file_name().group_name),
            why: "the particle has no usable look".into(),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.frames.capacity() * size_of::<[f32; 4]>()
            + self.sequences.capacity() * size_of::<(Vec<[f32; 4]>, [f32; 4])>()
            + self.sequences.iter().map(|(frames, _)| frames.capacity() * size_of::<[f32; 4]>()).sum::<usize>()
            + self.model.as_deref().map_or(0, |meshes| {
                std::mem::size_of_val(meshes)
                    + meshes.iter().map(|mesh| mesh.capacity() * size_of::<blam_tags::ParticleVertex>()).sum::<usize>()
            })
            + self.halo4.as_ref().map_or(0, |native| {
                native.sprites.capacity() * size_of::<[f32; 4]>()
                    + native.model.as_ref().map_or(0, |model| {
                        model.vertices.capacity() * size_of::<blam_tags::ParticleVertex>() + model.variants.capacity() * size_of::<(usize, usize)>()
                    })
            })
    }
}

fn particle_postprocess(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Option<ParticleLook> {
    // A model that will not read draws the particle as quads, said in the
    // panel's notes rather than dropping the system unexplained.
    let rules = cx.rules().particles;
    let model = root.reference("Model").and_then(|model| {
        let tag = cx.noted(cx.tag(model))?;
        let radius = model_radius(tag.root());
        let decode = || -> Result<_, String> {
            let meshes = read_particle_mesh(&tag)?;
            let strip = if rules.actual_material {
                let strip = blam_tags::particle_model_strip(&tag).map_err(|error| error.to_string())?;
                Some(Arc::new(strip))
            } else {
                None
            };
            Ok((Some(meshes), radius, strip))
        };
        decode()
            .map_err(|error| {
                cx.note(format!("particle {}: model {} not read, drawn as quads: {error}", cx.key().name, tag.key().name))
            })
            .ok()
    });
    let (model, model_radius, model_strip) = model.unwrap_or_default();
    let field = if rules.actual_material { "actual material?" } else { "actual shader?" };
    let mut sprite_shader = SpriteShader::read(cx, root.descend(field)?, &MethodPlace::Embedded(field.into()))?;
    let flagged = |wanted: &str| root.has_flag("appearance flags", wanted);
    let animated = |wanted: &str| root.has_flag("animation flags", wanted);
    let first = root
        .read_int_any("first sequence index")
        .unwrap_or(0)
        .max(0) as usize;
    let offset = root.read_point2d("center offset");
    let one_shot = animated("frame animation one shot");
    let billboard = Billboard::named(
        &root
            .read_enum_option("particle billboard style")
            .unwrap_or_default(),
    );
    let cheap = rules.cheap_shader && root.has_flag("main flags", "uses cheap shader");
    const PROPERTIES: [&str; 7] = [
        "aspect ratio",
        "color",
        "intensity",
        "alpha",
        "frame index",
        "animation rate",
        "palette animation",
    ];
    let mut properties = unallocated_properties(root, PROPERTIES)?;
    // Reach's `c_particle_definition::postprocess` (tool 0x140DD6FA0) takes
    // the mask of all seven before allocating them in this order. Its
    // attachments' scales come between, which the preview does not read.
    if rules.actual_material {
        properties[3] = properties[3].clone().one_where_empty();
    }
    // Halo 3 MCC Sapien's (0x1405C17E0) marks all seven's states too
    // (0x140741F50), seeds the attachments' scales, then the seven (0x1405C1F80).
    let rule = if rules.postprocess_seeds {
        SeedRule::HighestFree
    } else {
        SeedRule::InTurnMarked
    };
    let used_states = allocate_seeds(&mut properties.iter_mut().collect::<Vec<_>>(), rule, 0);
    let [aspect, color, intensity, alpha, frame, rate, palette] = properties;
    let start = frame.function.evaluate(0.0, 0.0);
    let offset = [offset.x, offset.y];
    let plate_tag = sprite_shader.maps[0].as_ref().and_then(|map| match &map.bitmap {
        BitmapUse::Tag(tag) => Some(tag),
        BitmapUse::Missing(_) | BitmapUse::Empty(_) | BitmapUse::Extern(_) => None,
    });
    let plate = plate_tag.and_then(|tag| cx.noted(cx.runtime::<BitmapHeader>(tag, &())));
    let (frames, corner, halo4) = if rules.actual_material {
        let changes = frame.function.as_constant().is_none() || rate.function.as_constant() != Some(0.0);
        let bitmap = plate_tag.and_then(|tag| cx.noted(cx.skim(tag)));
        let placement = sprite_placement(plate.as_deref(), first, start, one_shot, changes, offset);
        let native = Halo4ParticleLook::read(root, &sprite_shader, placement, bitmap.as_ref().map(|tag| tag.root()), model_strip)?;
        (native.sprites.clone(), native.sprite, Some(native))
    } else {
        let (frames, corner) = match plate.as_deref() {
            None => (vec![[0.0, 0.0, 1.0, 1.0]], sprite_corner([0.0, 1.0, 0.0, 1.0], [0.5, 0.5], offset, 1.0)),
            Some(plate) => {
                let Some(read) = plate_frames(plate, first, offset, start, one_shot) else {
                    cx.note(format!("{}: its starting frame {start} falls before the first sprite, which the game asserts on", cx.key().name));
                    return None;
                };
                read
            }
        };
        (frames, corner, None)
    };
    // `default_vs`: Reach's constant self-illumination is at `V_ILLUM_EXPOSURE`.
    sprite_shader.add_at_illum = rules.adds_at_illum;
    if cheap {
        // `particle_render_fast.hlsl` warps nothing and lights no pixel.
        sprite_shader.sphere_warp = None;
        if sprite_shader.lighting == ParticleLighting::PerPixelSmooth {
            sprite_shader.lighting = ParticleLighting::None;
        }
    }
    Some(ParticleLook {
        billboard,
        still_moves: still_particles_move(rules, billboard),
        flip_u: flagged("random u mirror"),
        flip_v: flagged("random v mirror"),
        random_rotation: flagged("random starting rotation"),
        intensity_fades: flagged("intensity affects alpha"),
        model,
        model_radius,
        vertical: flagged("bitmap authored vertically"),
        dies_on_ground: root.has_flag("main flags", "dies on structure collision"),
        dies_in_media: root.has_flag("main flags", "dies in media"),
        dies_at_rest: root.has_flag("main flags", "dies at rest"),
        tint_from_lightmap: flagged("tint from lightmap"),
        tint_from_diffuse: flagged("tint from diffuse texture"),
        h2_lighting: [false; 2],
        double_sided: flagged("double-sided"),
        attachments: root.elements("attachments")
            .iter()
            .filter_map(|attachment| {
                let trigger = match attachment.read_enum_option("trigger").as_deref() {
                    Some("birth") => ParticleTrigger::Birth,
                    Some("death") => ParticleTrigger::Death,
                    Some("collision") => ParticleTrigger::Collision,
                    _ => return None,
                };
                let reference = attachment.reference("type")?;
                (reference.group == u32::from_be_bytes(*b"effe"))
                    .then(|| (trigger, TagReference { group: Some(reference.group), path: reference.name.to_owned() }))
            })
            .collect(),
        any_attachments: !root.elements("attachments").is_empty(),
        carried_systems: None,
        death_scaled_by_speed: false,
        edge_fade: flagged("fade when viewed edge-on").then(|| {
            let real = |name: &str| root.read_real(name).unwrap_or(0.0);
            let range = real("angle fade range");
            let range = if range < 0.0001 { 30.0 } else { range };
            let radians = std::f32::consts::PI / 180.0;
            [
                (range * radians).recip(),
                real("angle fade cutoff") * radians,
            ]
        }),
        blur_aspect: flagged("motion blur")
            .then(|| root.read_real("motion blur aspect scale").unwrap_or(0.0)),
        curvature: root.read_real("curvature").unwrap_or(0.0).clamp(0.0, 1.0) * 0.9999,
        one_shot,
        backwards: animated("can animate backwards"),
        corner,
        frames,
        sequences: Vec::new(),
        aspect,
        color,
        intensity,
        alpha,
        frame,
        rate,
        palette,
        shader: Arc::new(sprite_shader),
        halo2: None,
        halo4,
        exposed: true,
        later_look: rules.later_look,
        cheap,
        used_states,
    })
}

/// Halo 4 Sapien 0x1406DB2F0 takes the greatest of the six stored bounds.
fn model_radius(root: TagStruct<'_>) -> Option<f32> {
    root.field_path("render geometry/compression info")?.as_block()?.element(0)?;
    let bounds = blam_tags::geometry::read_compression_bounds(&root);
    Some([bounds.px_min, bounds.px_max, bounds.py_min, bounds.py_max, bounds.pz_min, bounds.pz_max].into_iter().map(f32::abs).fold(0.0, f32::max))
}

/// `holder`'s properties of these names, none yet seeded; none if any is missing.
pub fn unallocated_properties<const N: usize>(
    holder: TagStruct<'_>,
    names: [&str; N],
) -> Option<[ParticleProperty; N]> {
    let read = names.map(|name| ParticleProperty::unallocated(holder.descend(name)?));
    read.into_iter()
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()
}

#[cfg(any(test, feature = "test-support"))]
impl ParticleLook {
    /// A `.particle` with nothing configured: enough for a test that steps a system and asks
    /// what the frame's function values did to it, and nothing else -- it draws no quad, has
    /// no bitmap and reads no property beyond a constant. There is no such thing as a default
    /// look in a real tag, which is why this is `for_test` rather than `Default`.
    pub fn for_test() -> Self {
        let property = || ParticleProperty::fixed(1.0).expect("a constant property");
        Self {
            dies_at_rest: false,
            still_moves: false,
            billboard: Billboard::ScreenFacing,
            flip_u: false,
            flip_v: false,
            random_rotation: false,
            intensity_fades: false,
            one_shot: false,
            backwards: false,
            attachments: Vec::new(),
            any_attachments: false,
            carried_systems: None,
            death_scaled_by_speed: false,
            model: None,
            model_radius: None,
            vertical: false,
            dies_on_ground: false,
            dies_in_media: false,
            tint_from_lightmap: false,
            tint_from_diffuse: false,
            h2_lighting: [false; 2],
            double_sided: false,
            edge_fade: None,
            blur_aspect: None,
            curvature: 1.0,
            corner: [0.0; 4],
            frames: Vec::new(),
            sequences: Vec::new(),
            aspect: property(),
            color: property(),
            intensity: property(),
            alpha: property(),
            frame: property(),
            rate: property(),
            palette: property(),
            shader: Arc::new(SpriteShader::blank()),
            halo2: None,
            halo4: None,
            exposed: false,
            later_look: false,
            cheap: false,
            used_states: 0,
        }
    }
}

/// Halo 2's system colour (H2-FX-AUDIT, `sub_8154A0`, MCC halo2_mcc_tool):
/// from the effect's two lighting colours (`sub_7D2390`: its object's
/// radiosity sample, `lightmap` at render record `+44`, `diffuse` at `+40`;
/// grey `0x404040` both for an unattached effect whose cast meets nothing):
/// both flags, their product; `receive lightmap lighting` alone, the
/// lightmap's; `tint from diffuse texture` alone, half the diffuse; none,
/// none (`0x808080`, which the doubling makes white). A particle's colour is
/// then `2 × this` (`add_particle` 0x53CEA0, flags `0x180`), clamped to 1.
pub fn h2_system_color([lightmap_on, diffuse_on]: [bool; 2], lightmap: [f32; 3], diffuse: [f32; 3]) -> [f32; 3] {
    match (lightmap_on, diffuse_on) {
        (true, true) => std::array::from_fn(|k| lightmap[k] * diffuse[k]),
        (true, false) => lightmap,
        (false, true) => diffuse.map(|v| v * 0.5),
        (false, false) => [0.5; 3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;

    #[test]
    fn a_whole_sprite_sits_around_its_place_and_an_offset_pins_its_edge() {
        let whole = [0.0, 1.0, 0.0, 1.0];
        assert_eq!(sprite_corner(whole, [0.5, 0.5], [0.0, 0.0], 1.0), [-1.0, -1.0, 2.0, 2.0]);
        // `blast_wave_half`: the left edge at the origin.
        assert_eq!(sprite_corner(whole, [0.5, 0.5], [-0.5, 0.0], 1.0), [0.0, -1.0, 2.0, 2.0]);
        // The sign of y is the other way.
        assert_eq!(sprite_corner(whole, [0.5, 0.5], [0.0, -0.5], 1.0), [-1.0, -2.0, 2.0, 2.0]);
    }

    #[test]
    fn a_narrow_sprite_narrows_and_a_wide_plate_widens() {
        assert_eq!(sprite_corner([0.0, 0.5, 0.0, 1.0], [0.25, 0.5], [0.0, 0.0], 1.0), [-0.5, -1.0, 1.0, 2.0]);
        assert_eq!(sprite_corner([0.0, 1.0, 0.0, 1.0], [0.5, 0.5], [0.0, 0.0], 2.0), [-2.0, -1.0, 4.0, 2.0]);
    }

    /// Halo 3 MCC Sapien 0x1405C23AF: the sprite is `floor(count · start)`,
    /// `count` the sprites less one for a one-shot, the signed remainder by
    /// the sprites (0x1405C23E6). A negative one goes to `tag_block_get_element`
    /// (0x140396FD0), whose halting assert stops Sapien: no sprite.
    #[test]
    fn a_starting_frame_picks_the_sprite_its_fraction_floors_to() {
        assert_eq!(starting_sprite(3, 0.0, 3), Some(0));
        assert_eq!(starting_sprite(3, 0.5, 3), Some(1));
        assert_eq!(starting_sprite(3, 1.0, 3), Some(0), "the whole way round is the first again");
        assert_eq!(starting_sprite(2, 0.75, 3), Some(1), "a one-shot's count leaves out the last");
        assert_eq!(starting_sprite(15, 0.25, 15), Some(3));
        assert_eq!(starting_sprite(3, -0.25, 3), None, "never counted back from the last");
        assert_eq!(starting_sprite(3, -1.0, 3), Some(0), "a whole turn back leaves no remainder");
    }

    /// Halo 2's system colour from the effect's two lighting samples.
    #[test]
    fn halo2_lit_particles_take_the_effects_samples() {
        let (lightmap, diffuse) = ([0.8, 0.4, 0.2], [0.5, 1.0, 0.25]);
        let near = |got: [f32; 3], want: [f32; 3]| got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-6);
        assert!(near(h2_system_color([true, true], lightmap, diffuse), [0.4, 0.4, 0.05]));
        assert_eq!(h2_system_color([true, false], lightmap, diffuse), lightmap);
        assert_eq!(h2_system_color([false, true], lightmap, diffuse), [0.25, 0.5, 0.125]);
        assert_eq!(h2_system_color([false, false], lightmap, diffuse), [0.5; 3], "control: unlit");
        assert_eq!(h2_system_color([true, true], [0.5; 3], [1.0; 3]).map(|v| v * 2.0), [1.0; 3], "the grey sample leaves a particle white");
    }

    /// With `BLAM_TEST_HREK`: blowing_paper names a model; pointed at one that
    /// is not in the kit, the particle still reads, as quads, and a note
    /// names the missing model.
    #[test]
    fn kit_a_particle_whose_model_is_missing_draws_as_quads_and_notes_why() {
        use crate::tag_files::TagKit;
        use crate::tag_files::runtime_tag::RuntimeTags;
        use crate::tag_files::test_kits::{definitions_root, kit_root, kit_source_at, open_document};
        use blam_tags::{OpenTags, TagFieldData, TagInstances, TagInstancesPolicy, TagReferenceData, TagStore};

        const PATH: &str = r"fx\particles\models\debris\blowing_paper\blowing_paper";
        const MISSING: &str = r"fx\particles\models\missing\missing";
        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let open = OpenTags::default();
        let kept = 256 << 20;
        let store = TagStore::new(Arc::new(kit_source_at(root, GameId::HaloReach)), TagInstances::new(TagInstancesPolicy { kept_bytes: kept }), open.clone());
        let kit = TagKit::new(store, definitions_root().into(), RuntimeTags::new(kept));

        let stored = kit.tags().tag((b"prt3", PATH)).unwrap_or_else(|error| panic!("{PATH}: {error}"));
        assert!(stored.root().reference("Model").is_some_and(|model| !model.name.is_empty()), "the kit particle has a model");
        let mut tag = TagFile::clone(&stored);
        drop(stored);
        tag.root_mut()
            .field_path_mut("Model")
            .expect("a Model field")
            .set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"pmdf"), MISSING.to_owned())) }))
            .expect("a reference");
        open_document(&kit, &open, *b"prt3", PATH, tag);

        let tags = kit.tags();
        let look = tags.runtime::<ParticleLook>((b"prt3", PATH), &()).expect("the particle was dropped");
        assert!(look.model.is_none(), "a missing model drew as a model");
        let notes = tags.report().notes();
        assert!(notes.iter().any(|note| note.contains(MISSING)), "no note names the model: {notes:?}");
    }

    /// The runtime header of `path` in `game`'s kit, or none where the kit is
    /// not set up.
    fn plate(game: GameId, path: &str) -> Option<Arc<BitmapHeader>> {
        let kit = crate::tag_files::test_kits::kit(game)?;
        Some(kit.tags().runtime::<BitmapHeader>((b"bitm", path), &()).unwrap_or_else(|error| panic!("{path}: {error}")))
    }

    /// A sprite as the frame lists keep it: left, top, width and height.
    fn frame([left, right, top, bottom]: [f32; 4]) -> [f32; 4] {
        [left, top, right - left, bottom - top]
    }

    /// With `BLAM_TEST_HREK`: a particle's quad is the sprite `start` of the way
    /// through its first sequence, and its frames the sequence after, here the
    /// same one wrapped. fire_15fps has one sequence of 15 sprites on a 512 by
    /// 256 plate (the kit's rects and registration points below). Halo 3 MCC
    /// Sapien 0x1405C21C0 does the same: the quad from sequence `first`, the
    /// frames from `first + 1`, at most 15.
    #[test]
    fn particle_frames_pick_the_starting_sprite_and_the_next_sequence() {
        let Some(fire) = plate(GameId::HaloReach, r"fx\bitmaps\fire\fire_15fps") else { return };
        let rects = [
            [0.359_375, 0.472_656_25, 0.492_187_5, 0.976_562_5],
            [0.587_890_6, 0.701_171_9, 0.492_187_5, 0.968_75],
            [0.701_171_9, 0.816_406_25, 0.492_187_5, 0.964_843_75],
            [0.230_468_75, 0.345_703_13, 0.0, 0.492_187_5],
        ];
        let (frames, corner) = plate_frames(&fire, 0, [0.0; 2], 0.0, false).expect("a starting sprite");
        assert_eq!(frames.len(), 15);
        assert_eq!(frames[..4], rects.map(frame));
        assert_eq!(corner, sprite_corner(rects[0], [0.058_593_75, 0.238_281_25], [0.0; 2], 2.0));
        let (_, later) = plate_frames(&fire, 0, [0.1, 0.2], 0.25, false).expect("a starting sprite");
        assert_eq!(later, sprite_corner(rects[3], [0.060_546_875, 0.246_093_75], [0.1, 0.2], 2.0));
    }

    /// With `BLAM_TEST_H3EK`: rolling_smoke_plate has no sequences and one
    /// manual sequence of four sprites; its quad keeps the whole image and its
    /// frames are the manual sprites (Halo 3 MCC Sapien 0x1405C254D takes the
    /// manual block first).
    #[test]
    fn particle_frames_list_manual_sequences_first() {
        let Some(smoke) = plate(GameId::Halo3, r"fx\particles\atmospheric\_bitmaps\rolling_smoke_plate") else { return };
        let (frames, corner) = plate_frames(&smoke, 0, [0.0; 2], 0.0, false).expect("a starting sprite");
        assert_eq!(frames.len(), 4);
        assert_eq!(
            frames[..2],
            [
                frame([5.476_497_7, 5.826_497_6, 5.554_074_3, 5.904_074]),
                frame([6.145_025_7, 5.795_026, 6.239_09, 5.889_09]),
            ]
        );
        assert_eq!(corner, sprite_corner([0.0, 1.0, 0.0, 1.0], [0.5, 0.5], [0.0; 2], 1.0));
    }
}
