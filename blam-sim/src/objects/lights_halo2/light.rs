//! Halo 2's `light` tag, and how one shines: hung on an object, made by an
//! effect's part, or placed by the scenario. Addresses are MCC
//! `halo2_tag_test.exe`'s, or MCC Sapien's where that is said.
//!
//! Its **value** (`sub_8ED2A0`) is that of the function its attachment names, 1
//! in the scenario, and falls over the `duration` of one that an effect made.
//! Colors, brightness and size run between their bounds by it; the bounds'
//! alphas are 1, so a change color adds nothing.
//!
//! It **counts** (Sapien `0x9F7580`) while it is on, reaches farther than 0.0001
//! and the squared length of its diffuse or its specular color, before the
//! brightness, is over 0.05. A view collects no other light (`0x673F70`), so its
//! lens flare is gone with it. A placed light is always on, one on an object only
//! without `no illumination` (`0x9F6E20`, `0x9F6C60`).

use crate::effects::effect_world::{CarriedNow, PartKey};
use crate::effects::lens_flares::LensFlareDefinition;
use crate::effects::tag_image::TagImage;
use crate::game::game_rules::MCC_TICK_RATE;
use crate::math::function_definitions::tag_function_at;
use crate::objects::lights::{LightSource, gel_aspect, own_reference, place_of, reference_of};
use crate::objects::lights_halo2::place::{ILLUMINATION_FADE_BEGINS, ILLUMINATION_FADE_LENGTH, SHADOW_FADE_BEGINS, SHADOW_FADE_LENGTH, fade_begins, left_at};
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render::render_lights_dx9::Dx9Light;
use crate::scenario::scenario_level_assembly::LevelLight;
use crate::scenario::scenario_lights::LightShape;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::BuildContext;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo2};
use blam_tags::math::periodic_functions_halo2::transition_function_evaluate;
use blam_tags::math::real_math::{BoundingSphere, UNSET, dot};
use blam_tags::{TagFunction, TagStruct};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// The bounds the load step holds `field of view` to, in degrees.
const FIELD_OF_VIEW: [f32; 2] = [1.0, 120.0];

/// What a color and its brightness come to, at most.
const BRIGHTEST: f32 = 4.0;

/// The squared length one of a light's colors must pass for it to count.
const LEAST_VISIBLE_COLOR: f32 = 0.05;

/// A specular channel up to this draws no specular layer.
const LEAST_SPECULAR: f32 = 0.01;

/// A `light` as its load step leaves it (`light_postprocess`).
#[derive(Debug, Clone)]
pub struct H2LightDefinition {
    pub tag: TagReference,
    pub interpolation: RgbInterpolation,
    /// `size modifer`: what its value multiplies its shape by, at 0 and at 1.
    pub size: [f32; 2],
    pub specular: [[f32; 3]; 2],
    pub diffuse: [[f32; 3]; 2],
    pub brightness: [f32; 2],
    pub color_animation: Option<Arc<TagFunction>>,
    pub brightness_animation: Option<Arc<TagFunction>>,
    pub synchronized: bool,
    /// The diffuse pass's variant its `diffuse contrast` picks.
    pub diffuse_layer: Dx9Layer,
    pub radius: f32,
    pub specular_radius: f32,
    /// `duration`: how many seconds it lasts when an effect makes it, or 0 for
    /// ever.
    pub effect_duration: f32,
    /// The second `falloff function`: how it dims over that duration.
    pub effect_falloff: u8,
    /// Not `no illumination`; and not both `ignore parent object` and `ignore
    /// all parents`. With those two it still shines, on all but the object it
    /// hangs on (Sapien `0x814DC0`).
    pub lights_model: bool,
    pub no_specular: bool,
    pub no_shadow: bool,
    pub environment_casts: bool,
    pub objects_cast: bool,
    pub ignore_parent: bool,
    pub dont_shadow_parent: bool,
    pub ignore_all_parents: bool,
    pub first_person_only: bool,
    pub third_person_only: bool,
    /// None for a sphere, and for a type that lights nothing: `orthogonal`, on
    /// which `sub_946960` asserts, or a cone with a spherical falloff.
    pub frustum: Option<H2Frustum>,
    /// The outline of a frustum that no light pass draws.
    pub unlit_outline: Option<LightShape>,
    /// The tag's image also applies if a placement supplies a custom frustum.
    pub gel: Option<TagImage>,
    pub flare: Option<Arc<LensFlareDefinition>>,
    /// Read later at the attachment's place; the light form does not load volumes.
    pub light_volume: Option<TagReference>,
    /// Its `type` is `sphere`.
    pub sphere: bool,
    /// One on an object is never on; one the scenario places is.
    pub no_illumination: bool,
    /// `default lightmap setting` is `lightmaps only`: no object makes it.
    pub lightmaps_only: bool,
    /// `only in dynamic envmap?`: no view's passes draw it (Sapien `0xAA68D0`).
    pub dynamic_envmap_only: bool,
    /// The least radius its bounding sphere takes.
    pub bounding_radius: f32,
    /// How far past its sphere it begins to fade out, by its `illumination
    /// fade`.
    pub fade_begins: f32,
    /// Where the shadow, independently of illumination, starts to fade.
    pub shadow_fade_begins: f32,
}

/// The shape of a light that throws its gel, distances from its near plane.
#[derive(Debug, Clone, PartialEq)]
pub struct H2Frustum {
    /// 0 for a `pyramid`, whose near end is a point (Sapien `0x9F6640`).
    pub near_width: f32,
    /// `height stretch` by the gel's aspect.
    pub stretch: f32,
    /// Half its angle across, radians.
    pub half_view: f32,
    pub falloff: f32,
    pub cutoff: f32,
    pub gel: Option<TagImage>,
}

/// The vectors `lightaccum_frustum_no_specular_gel` reads as c33 to c36, in a
/// light's frame of `sub_946960`. All but `apex` take the vector to the light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2GelRows {
    pub apex: [f32; 3],
    pub rows: [[f32; 4]; 4],
}

/// A light as it shines at one moment, in the world.
#[derive(Debug, Clone)]
pub struct H2LitLight {
    /// What `sub_947870` hands the passes: its colors times its brightness. A
    /// frustum's stands at its apex with a radius of 1, its reach being in the
    /// rows.
    pub light: Dx9Light,
    /// None for a sphere.
    pub gel: Option<H2GelRows>,
    /// The picture a frustum throws; none: white.
    pub gel_image: Option<TagImage>,
    /// Its specular layer does not draw: a sphere's never outside a cinematic
    /// (`sub_947870` zeroes the color), nor one of a color up to 0.01.
    pub no_specular: bool,
    /// The sphere it fades out by ([`H2LightDefinition::fade`]).
    pub size_sphere: BoundingSphere,
}

/// The `light` group's load step (Sapien `0xA51670`), which the kit's tags have
/// not been through: two sizes, two diffuse colors or two brightnesses of
/// nothing are 1; without specular colors they are the diffuse ones, with `no
/// specular` black; a specular radius of 0 is the radius, a height stretch of 0
/// is 1, the field of view 1 to 120 degrees. `gel` comes with its height over
/// its width.
fn light_postprocess(tag: TagReference, root: TagStruct<'_>, gel: Option<(TagImage, f32)>, flare: Option<Arc<LensFlareDefinition>>) -> H2LightDefinition {
    let flagged = |option: &str| root.has_flag("flags", option);
    let or_whole = |bounds: [f32; 2]| if bounds.iter().all(|bound| *bound < UNSET) { [1.0, 1.0] } else { bounds };
    let colors = |lower: &str, upper: &str| Some([root.rgb(lower), root.rgb(upper)]).filter(|colors| colors.iter().flatten().any(|channel| *channel >= UNSET));
    let saturated = |colors: [[f32; 3]; 2]| colors.map(|color| color.map(|channel| channel.clamp(0.0, 1.0)));
    let diffuse = colors("diffuse lower bound", "diffuse upper bound").unwrap_or([[1.0; 3]; 2]);
    let no_specular = flagged("no specular");
    let specular = if no_specular { [[0.0; 3]; 2] } else { colors("specular lower bound", "specular upper bound").unwrap_or(diffuse) };
    let brightness = root.bounds("brightness bounds");
    let radius = root.real("radius");
    let specular_radius = root.real("specular radius");
    let animation = |block: &str| tag_function_at(root.elements(block).first()?, "function").map(Arc::new);
    let no_illumination = flagged("no illumination");
    let ignore_parent = flagged("ignore parent object");
    let ignore_all_parents = flagged("ignore all parents");
    let (frustum, unlit_outline) = read_frustum(root, gel.as_ref());
    H2LightDefinition {
        tag,
        interpolation: RgbInterpolation {
            hsv: root.has_flag("interpolation flags", "blend in hsv"),
            long_way: root.has_flag("interpolation flags", "...more colors"),
        },
        size: or_whole(root.bounds("size modifer")),
        specular: saturated(specular),
        diffuse: saturated(diffuse),
        brightness: if brightness == [0.0; 2] { [1.0; 2] } else { brightness },
        color_animation: animation("color animation"),
        brightness_animation: animation("brightness animation"),
        synchronized: root.fields().filter(|field| field.name() == "flags")
            .find_map(|field| field.flag("synchronized"))
            .is_some_and(|flag| flag.is_set()),
        diffuse_layer: Dx9Layer::diffuse_with_contrast(Some(&*root.option("diffuse contrast"))),
        radius,
        specular_radius: if specular_radius == 0.0 { radius } else { specular_radius },
        effect_duration: root.real("duration"),
        effect_falloff: effect_falloff(root),
        lights_model: !no_illumination && !(ignore_parent && ignore_all_parents),
        no_specular,
        no_shadow: flagged("no shadow"),
        environment_casts: !flagged("environment doesnt cast stencil shadows"),
        objects_cast: !flagged("objects don't cast stencil shadows"),
        ignore_parent,
        dont_shadow_parent: flagged("don't shadow parent"),
        ignore_all_parents,
        first_person_only: flagged("only render in first person"),
        third_person_only: flagged("only render in third person"),
        frustum,
        unlit_outline,
        gel: gel.map(|(image, _)| image),
        flare,
        light_volume: root.reference("light volume").map(reference_of),
        sphere: root.option("type") == "sphere",
        no_illumination,
        lightmaps_only: root.option("default lightmap setting") == "lightmaps only",
        dynamic_envmap_only: flagged("only in dynamic envmap?"),
        bounding_radius: root.real("bounding radius"),
        fade_begins: fade_begins(&root.option("illumination fade"), ILLUMINATION_FADE_BEGINS),
        shadow_fade_begins: fade_begins(&root.option("shadow fade"), SHADOW_FADE_BEGINS),
    }
}

/// The `falloff function` of the effect parameters: the second field of that
/// name, the first being how the light falls off with distance.
fn effect_falloff(root: TagStruct<'_>) -> u8 {
    let second = root.fields().filter(|field| field.name() == "falloff function").nth(1);
    let index = second.and_then(|field| field.enum_index());
    index.and_then(|index| u8::try_from(index).ok()).unwrap_or(0)
}

/// The shape `sub_8EB100` and `sub_8E84F0` read from a frustum `light`. The load
/// step makes `directional` of a frustum's default `falloff geometry`.
fn read_frustum(root: TagStruct<'_>, gel: Option<&(TagImage, f32)>) -> (Option<H2Frustum>, Option<LightShape>) {
    let kind = root.option("type");
    let orthogonal = kind == "orthogonal";
    if !orthogonal && kind != "pyramid" && kind != "projective" {
        return (None, None);
    }
    let falloff_geometry = root.option("falloff geometry");
    let directional = falloff_geometry == "default" || falloff_geometry == "directional";
    let stretch = root.real("height stretch");
    let aspect = gel.map_or(1.0, |(_, aspect)| *aspect);
    let near_width = if kind == "pyramid" { 0.0 } else { root.real("near width") };
    let stretch = if stretch == 0.0 { aspect } else { stretch * aspect };
    let [narrowest, widest] = FIELD_OF_VIEW;
    let field_of_view = if orthogonal { 0.0 } else { root.real("field of view").clamp(narrowest, widest).to_radians() };
    let falloff = root.real("falloff distance");
    let cutoff = root.real("cutoff distance");
    if orthogonal || !directional {
        return (None, Some(LightShape::Frustum { near_width, height_scale: stretch, field_of_view, falloff, cutoff }));
    }
    (Some(H2Frustum { near_width, stretch, half_view: field_of_view * 0.5, falloff, cutoff, gel: gel.map(|(image, _)| image.clone()) }), None)
}

/// What a light's bounds are read at.
#[derive(Debug, Clone, Copy)]
struct Values {
    /// Its colors and its brightness.
    color: f32,
    /// Its size, and the bounds of its lens flare.
    scale: f32,
}

impl Values {
    /// Of a light the scenario places.
    const PLACED: Self = Self::both(1.0);

    const fn both(value: f32) -> Self {
        Self { color: value, scale: value }
    }
}

/// What a light's bounds come to: colors from 0 to 1, and what multiplies them
/// and its shape.
struct Shine {
    diffuse: [f32; 3],
    specular: [f32; 3],
    brightness: f32,
    size: f32,
}

/// The shape a light shines in: its tag's, or the one its placement gives.
enum Shape {
    /// The larger of its two radii.
    Sphere(f32),
    Frustum(H2Frustum),
}

impl Shape {
    fn size_sphere(&self, [position, forward, up]: [[f32; 3]; 3], around: BoundingSphere, size: f32) -> BoundingSphere {
        match self {
            Self::Sphere(_) => around,
            Self::Frustum(frustum) => frustum.sphere(position, forward, up, size),
        }
    }
}

fn between([from, to]: [f32; 2], at: f32) -> f32 {
    (1.0 - at) * from + at * to
}

/// Stable stand-ins for the game's transient light datum indices. The light
/// and its flare must use the same code; view sorting and suppression cannot
/// affect it.
fn part_animation_code(key: PartKey) -> u32 {
    key.run.rotate_left(11) ^ key.slot
}

fn level_animation_code(light: &LevelLight) -> u32 {
    match light.source {
        LightSource::Scenario(index) => index,
        LightSource::Marker { bsp, marker } => u32::from(bsp).rotate_left(11) ^ marker,
        LightSource::Object { object, attachment } | LightSource::Effect { object, attachment } => {
            part_animation_code(PartKey { run: object, slot: attachment })
        }
    }
}

impl H2LightDefinition {
    /// It does not light the object it hangs on, nor that object's parents:
    /// `ignore parent object` counts only with `ignore all parents`, flags
    /// 0x2800 together (Sapien `0x814E93`).
    pub fn unlit_parents(&self) -> bool {
        self.ignore_parent && self.ignore_all_parents
    }

    /// Those objects cast none of its shadow: `don't shadow parent` with
    /// `ignore all parents`, flags 0x3000 together (Sapien `0x814EA1`).
    pub fn shadowless_parents(&self) -> bool {
        self.dont_shadow_parent && self.ignore_all_parents
    }

    pub(crate) fn read(cx: &BuildContext<'_>) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let flare = root.reference("lens flare").and_then(|flare| cx.noted(cx.runtime::<LensFlareDefinition>(flare, &())));
        let gel = root.reference("gel map").map(|gel| {
            let gel = TagImage { bitmap: reference_of(gel), image: 0 };
            let aspect = gel_aspect(cx, &gel);
            (gel, aspect)
        });
        Ok(light_postprocess(own_reference(cx), root, gel, flare))
    }

    /// What its bounds are read at `now` (`sub_8ED2A0`); none for one that an
    /// effect made and whose duration is over (`sub_8EE2E0` deletes it). One
    /// without a duration has its upper colors and brightness whatever the
    /// effect's scale, which works on its size alone.
    fn values(&self, now: &CarriedNow<'_>) -> Option<Values> {
        let scale = now.scales[0].or_zero();
        if !now.made_by_effect {
            return Some(Values::both(scale));
        }
        if self.effect_duration <= 0.0 {
            return Some(Values { color: 1.0, scale });
        }
        let share = now.age / self.effect_duration;
        (share <= 1.0).then(|| Values::both(scale * (1.0 - transition_function_evaluate(self.effect_falloff, share))))
    }

    /// `sub_8ED2A0` at `time`, seconds on the world's clock. None while the
    /// light has no size or its colors are too dark to count.
    fn shine(&self, at: Values, time: f64, code: u32) -> Option<Shine> {
        let time = self.animation_time(time, code);
        let bounds = |[lower, upper]: [[f32; 3]; 2]| rgb_colors_interpolate_halo2(self.interpolation, lower, upper, at.color);
        let mut diffuse = bounds(self.diffuse);
        if let Some(function) = &self.color_animation {
            let by = function.evaluate_color(time, 0.0);
            diffuse = [diffuse[0] * by.red, diffuse[1] * by.green, diffuse[2] * by.blue];
        }
        let [diffuse, specular] = [diffuse, bounds(self.specular)].map(|color| color.map(|channel| channel.clamp(0.0, 1.0)));
        let size = between(self.size, at.scale);
        if size <= 0.0 || [diffuse, specular].iter().all(|&color| dot(color, color) <= LEAST_VISIBLE_COLOR) {
            return None;
        }
        let animated = self.brightness_animation.as_ref().map_or(1.0, |function| function.evaluate(time, 0.0));
        let brightness = (between(self.brightness, at.color) * animated * 2.0).clamp(0.0, BRIGHTEST);
        Some(Shine { diffuse, specular, brightness, size })
    }

    /// MCC 0x9F53D0 samples animation at game ticks, with a per-light offset
    /// of up to 60 seconds unless the tag sets `synchronized`.
    fn animation_time(&self, time: f64, code: u32) -> f32 {
        let rate = MCC_TICK_RATE as u32;
        let offset = if self.synchronized { 0 } else { (4999u32.wrapping_mul(code) & 0x7fff_ffff) % (60 * rate) };
        let ticks = (time * f64::from(rate) + 1e-6).floor();
        ((ticks + f64::from(offset)) / f64::from(rate)) as f32
    }

    /// The light in `shape` at `place`: its position, its forward and its up.
    /// `around` is its bounding sphere there. None while it does not count, and
    /// for one that no pass draws, though the game counts that one among the
    /// lights a view chooses from.
    fn lit_as(&self, shape: Shape, place: [[f32; 3]; 3], around: BoundingSphere, shine: &Shine) -> Option<H2LitLight> {
        if self.dynamic_envmap_only || around.radius <= UNSET {
            return None;
        }
        let [position, forward, up] = place;
        let Shine { diffuse, specular, brightness, size } = *shine;
        let size_sphere = shape.size_sphere(place, around, size);
        let [color, specular] = [diffuse, specular].map(|color| color.map(|channel| channel * brightness));
        match shape {
            Shape::Sphere(radius) => {
                let radius = radius * size;
                (radius > UNSET).then_some(H2LitLight {
                    light: Dx9Light { position, color, specular, radius },
                    gel: None,
                    gel_image: None,
                    no_specular: true,
                    size_sphere,
                })
            }
            Shape::Frustum(frustum) => {
                let rows = frustum.rows(position, forward, up, size)?;
                let light = Dx9Light { position: rows.apex, color, specular, radius: 1.0 };
                Some(H2LitLight {
                    light,
                    gel: Some(rows),
                    no_specular: !has_specular(&light),
                    size_sphere,
                    gel_image: frustum.gel,
                })
            }
        }
    }

    /// It as it shines `now` on an object or from an effect's part. None while it
    /// does not count, and for one that is never on there.
    pub(crate) fn lit(&self, now: &CarriedNow<'_>, key: PartKey) -> Option<H2LitLight> {
        let (_, shine) = self.carried_shine(now, key)?;
        let shape = if self.sphere { Shape::Sphere(self.radius.max(self.specular_radius)) } else { Shape::Frustum(self.frustum.clone()?) };
        self.lit_as(shape, place_of(now), self.reach(now), &shine)
    }

    fn carried_shine(&self, now: &CarriedNow<'_>, key: PartKey) -> Option<(Values, Shine)> {
        // Unlike attachments, an effect's lights are created on (0x9F7250).
        if (self.no_illumination || self.lightmaps_only) && !now.made_by_effect {
            return None;
        }
        let values = self.values(now)?;
        let shine = self.shine(values, now.time, part_animation_code(key))?;
        Some((values, shine))
    }

    /// It as it shines at `time`, seconds on the world's clock, where the
    /// scenario placed it as `light` (`light_new_from_scenario` `0x8EB8E0`): in
    /// the shape it has there, whatever its flags say.
    pub fn lit_in_level(&self, light: &LevelLight, time: f64) -> Option<H2LitLight> {
        let shape = self.shape_in_level(light)?;
        let bounds = light.search.bounds;
        let around = BoundingSphere { radius: bounds.radius.max(self.bounding_radius), ..bounds };
        let shine = self.shine(Values::PLACED, time, level_animation_code(light))?;
        self.lit_as(shape, [light.position, light.forward, light.up], around, &shine)
    }

    /// `shape`, the tag's own or the `custom geometry` of a placement
    /// (`sub_8EB100`), with what only the tag says. None for the tag's own of a
    /// type that lights nothing.
    fn shape_in_level(&self, light: &LevelLight) -> Option<Shape> {
        match light.shape {
            LightShape::Sphere { radius } if radius == self.radius => {
                (self.sphere || self.frustum.is_some()).then(|| Shape::Sphere(radius.max(self.specular_radius)))
            }
            // The specular radius keeps its share of the tag's radius.
            LightShape::Sphere { radius } => {
                let share = if self.radius == 0.0 || self.specular_radius == 0.0 { 1.0 } else { self.specular_radius / self.radius };
                Some(Shape::Sphere(radius.max(share * radius)))
            }
            LightShape::Frustum { near_width, height_scale, field_of_view, falloff, cutoff } => Some(Shape::Frustum(H2Frustum {
                near_width,
                stretch: height_scale,
                half_view: field_of_view * 0.5,
                falloff,
                cutoff,
                gel: self.gel.clone(),
            })),
        }
    }

    /// What its lens flare takes from it `now`: its diffuse color, without the
    /// brightness, and the value the flare's bounds go by. None while the light
    /// does not count: `light_submit_lens_flares` runs over the view's visible
    /// lights (Sapien `0x9F9790`).
    pub fn flare_glow(&self, now: &CarriedNow<'_>, key: PartKey) -> Option<([f32; 3], f32)> {
        if self.reach(now).radius <= UNSET {
            return None;
        }
        let (at, shine) = self.carried_shine(now, key)?;
        Some((shine.diffuse, at.scale))
    }

    /// The same of one the scenario places, at `time`, whose value is 1. There a
    /// `no illumination` light is on too.
    pub fn flare_color_in_level(&self, light: &LevelLight, time: f64) -> Option<[f32; 3]> {
        if light.search.bounds.radius.max(self.bounding_radius) <= UNSET {
            return None;
        }
        self.shine(Values::PLACED, time, level_animation_code(light)).map(|shine| shine.diffuse)
    }

    /// How much of `lit`, a light of this tag, is left at its distance from an
    /// eye at `eye` (Sapien `0x9F94D0`): what multiplies its color. A view
    /// collects neither it nor its lens flare at 0.0001 or less (`0x9F7580`).
    pub fn fade(&self, lit: &H2LitLight, eye: [f32; 3]) -> f32 {
        left_at(&lit.size_sphere, self.fade_begins, ILLUMINATION_FADE_LENGTH, eye)
    }

    /// The shadow strength a frustum has left at the eye (Sapien `0x9F94D0`).
    /// A sphere draws no shadow, regardless of the tag's shadow flags.
    pub fn shadow_strength(&self, lit: &H2LitLight, eye: [f32; 3]) -> f32 {
        if self.no_shadow || lit.gel.is_none() {
            return 0.0;
        }
        left_at(&lit.size_sphere, self.shadow_fade_begins, SHADOW_FADE_LENGTH, eye).min(self.fade(lit, eye))
    }

    /// Its bounding sphere at its place `now` (Sapien `0x9F8120`), as large as
    /// its upper size makes it: a frustum's reaches the corners of its far end.
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let [center, ..] = place_of(now);
        let reach = match &self.frustum {
            Some(frustum) => frustum.farthest(),
            None if self.no_specular => self.radius,
            None => self.radius.max(self.specular_radius),
        };
        BoundingSphere { center, radius: (reach * self.size[1]).max(self.bounding_radius) }
    }

    /// Whether it changes with time alone.
    pub(crate) fn animates(&self) -> bool {
        self.color_animation.is_some() || self.brightness_animation.is_some()
    }
}

/// `rasterizer_render_light`'s flag 1: whether a frustum takes implementation 0.
pub fn has_specular(light: &Dx9Light) -> bool {
    light.specular.iter().any(|channel| *channel > LEAST_SPECULAR)
}

/// `sub_946960`: a color past 1 goes to the pass halved or quartered, for a
/// variant that scales its output back up, as passes saturate on the way. Drawn
/// here with the first variant that many times: the same pass again is the same
/// sum.
pub fn overbrighten(light: &Dx9Light) -> (Dx9Light, usize) {
    let brightest = light.color.iter().chain(&light.specular).copied().fold(0.0, f32::max);
    let (scale, draws) = match brightest {
        value if value <= 1.0 => (1.0, 1),
        value if value <= 2.0 => (0.5, 2),
        _ => (0.25, 4),
    };
    let scaled = |color: [f32; 3]| color.map(|channel| (channel * scale).clamp(0.0, 1.0));
    (Dx9Light { color: scaled(light.color), specular: scaled(light.specular), ..*light }, draws)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::light_locations::LightSearch;
    use crate::objects::lights::tests::{curve, now};
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
    use crate::scenario::scenario_level_assembly::{LevelLightDefinition, LevelLightKind};
    use blam_tags::math::{RealBounds, RealRgbColor};
    use blam_tags::{TagFieldData, TagFile};

    const FIRST: PartKey = PartKey { run: 0, slot: 0 };

    /// The definition of a `light` with these fields and flags set.
    fn made(fields: &[(&str, TagFieldData)], flags: &[&str]) -> H2LightDefinition {
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo2_mcc/light.json")).expect("a definition");
        let mut root = tag.root_mut();
        for (name, value) in fields {
            root.field_path_mut(name).expect("a field of the light").set(value.clone()).expect("a value");
        }
        assert_eq!(root.set_flags("flags", flags, true), flags.len());
        light_postprocess(TagReference::default(), tag.root(), None, None)
    }

    fn bounds(lower: f32, upper: f32) -> TagFieldData {
        TagFieldData::RealBounds(RealBounds { lower, upper })
    }

    fn color(red: f32, green: f32, blue: f32) -> TagFieldData {
        TagFieldData::RealRgbColor(RealRgbColor { red, green, blue })
    }

    /// `type` and the like by its number.
    fn option(value: i16) -> TagFieldData {
        TagFieldData::ShortEnum { value, name: None }
    }

    /// A white sphere of radius 4 whose brightness of a half shines at 1.
    fn sphere() -> H2LightDefinition {
        made(&[("radius", TagFieldData::Real(4.0)), ("brightness bounds", bounds(0.5, 0.5))], &[])
    }

    /// A cone 6 long, a quarter turn wide.
    fn cone() -> H2LightDefinition {
        made(
            &[
                ("type", option(2)),
                ("near width", TagFieldData::Real(1.0)),
                ("field of view", TagFieldData::Real(90.0)),
                ("falloff distance", TagFieldData::Real(3.0)),
                ("cutoff distance", TagFieldData::Real(6.0)),
            ],
            &[],
        )
    }

    /// Hung on an object by a function at `value`.
    fn attached(value: f32) -> CarriedNow<'static> {
        CarriedNow { scales: [FunctionValue { value, on: value > 0.0 }, FunctionValue::ON], ..now(FunctionsAt::EMPTY, false) }
    }

    /// `age` seconds after an effect scaled by `scale` made it.
    fn made_by_effect(age: f32, scale: f32) -> CarriedNow<'static> {
        CarriedNow { scales: [FunctionValue { value: scale, on: true }, FunctionValue::ON], age, ..now(FunctionsAt::EMPTY, true) }
    }

    /// At the origin along +x, in `shape`.
    fn placed(shape: LightShape) -> LevelLight {
        let bounds = BoundingSphere { center: [0.0; 3], radius: shape.reach() };
        LevelLight {
            source: LightSource::Scenario(0),
            bsp: None,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            shape,
            reach: shape.reach(),
            kind: LevelLightKind::Placed,
            definition: LevelLightDefinition::Tag(TagReference::default()),
            gel: None,
            flare: None,
            cinematic_only: false,
            casts_shadow: false,
            cluster: None,
            search: LightSearch { point: [0.0; 3], bounds, falls_back: true, owner: None, end: None },
            gobo: None,
        }
    }

    /// Sapien `0x814DC0` tests the stored flags with the masks 0x2800 and
    /// 0x3000: `ignore parent object` (bit 11) and `don't shadow parent` (bit
    /// 12) each count only together with `ignore all parents` (bit 13).
    #[test]
    fn a_lamps_parent_flags_count_only_with_ignore_all_parents() {
        let stored = |value: u32| made(&[("flags", TagFieldData::LongFlags { value, names: Vec::new() })], &[]);
        let rules = |light: H2LightDefinition| (light.unlit_parents(), light.shadowless_parents());
        assert_eq!(rules(stored(0x2800)), (true, false));
        assert_eq!(rules(stored(0x3000)), (false, true));
        assert_eq!(rules(stored(0x3800)), (true, true));
        assert_eq!(rules(stored(0x0800)), (false, false), "ignore parent object alone");
        assert_eq!(rules(stored(0x1000)), (false, false), "don't shadow parent alone");
        assert_eq!(rules(stored(0x2000)), (false, false), "ignore all parents alone");
        assert_eq!(rules(made(&[], &["ignore parent object", "ignore all parents"])), (true, false), "by name too");
    }

    /// The load step (Sapien `0xA51670`) of a tag with nothing in it.
    #[test]
    fn an_empty_tag_is_white_and_whole() {
        let empty = made(&[], &[]);
        assert_eq!((empty.size, empty.brightness), ([1.0; 2], [1.0; 2]));
        assert_eq!([empty.diffuse, empty.specular], [[[1.0; 3]; 2]; 2]);
        assert!(empty.sphere && empty.lights_model && empty.frustum.is_none() && !empty.animates());
        assert_eq!((empty.effect_falloff, empty.fade_begins), (0, 20.0));
        assert!(empty.lit(&attached(1.0), FIRST).is_none(), "it reaches nothing");
    }

    /// The specular color and radius are the diffuse ones unless the tag has its
    /// own, and black with `no specular`; colors stay inside 0 to 1.
    #[test]
    fn the_specular_light_takes_after_the_diffuse() {
        let blue = [("radius", TagFieldData::Real(3.0)), ("diffuse upper bound", color(0.0, 0.5, 2.0))];
        let light = made(&blue, &[]);
        assert_eq!((light.specular, light.specular_radius), ([[0.0; 3], [0.0, 0.5, 1.0]], 3.0));
        assert_eq!(made(&blue, &["no specular"]).specular, [[0.0; 3]; 2]);
        let own = made(&[("specular radius", TagFieldData::Real(5.0)), ("specular lower bound", color(1.0, 0.0, 0.0))], &[]);
        assert_eq!((own.specular, own.specular_radius), ([[1.0, 0.0, 0.0], [0.0; 3]], 5.0));
    }

    /// A pyramid starts from a point whatever its `near width`; an angle past
    /// 120 degrees is 120; a cone with a spherical falloff and an `orthogonal`
    /// light throw nothing.
    #[test]
    fn only_a_cone_with_a_directional_falloff_is_a_frustum() {
        let shaped = |kind: i16, falloff: i16| {
            made(
                &[
                    ("type", option(kind)),
                    ("falloff geometry", option(falloff)),
                    ("near width", TagFieldData::Real(2.0)),
                    ("field of view", TagFieldData::Real(150.0)),
                    ("cutoff distance", TagFieldData::Real(1.0)),
                ],
                &[],
            )
        };
        let near = |light: &H2LightDefinition| light.frustum.as_ref().map(|frustum| (frustum.near_width, frustum.stretch, frustum.half_view));
        let widest = 60f32.to_radians();
        assert_eq!(near(&shaped(2, 0)), Some((2.0, 1.0, widest)));
        assert_eq!(near(&shaped(3, 1)), Some((0.0, 1.0, widest)));
        for unlit in [shaped(0, 0), shaped(1, 0), shaped(2, 2)] {
            assert_eq!(near(&unlit), None);
        }
        assert!(matches!(shaped(1, 0).unlit_outline, Some(LightShape::Frustum { field_of_view, .. }) if field_of_view == 0.0));
        assert!(matches!(shaped(2, 2).unlit_outline, Some(LightShape::Frustum { field_of_view, .. }) if field_of_view > 0.0));
        assert!(shaped(1, 0).lit(&attached(1.0), FIRST).is_none());
    }

    /// The brightness doubles and runs by the value, the color follows its
    /// bounds; a light that is black at 0 is out there.
    #[test]
    fn a_light_shines_by_its_value() {
        let light = H2LightDefinition { diffuse: [[0.0; 3], [0.5, 0.25, 1.0]], specular: [[0.0; 3]; 2], brightness: [0.5, 1.0], ..sphere() };
        let full = light.lit(&attached(1.0), FIRST).expect("lit at 1").light;
        assert_eq!((full.position, full.color, full.radius), ([5.0, 6.0, 7.0], [1.0, 0.5, 2.0], 4.0));
        assert!(light.lit(&attached(0.0), FIRST).is_none(), "black at 0");
        let half = light.lit(&attached(0.5), FIRST).expect("lit at a half").light;
        assert!((half.color[2] - 0.75).abs() < 1e-6, "{half:?}");
        let glaring = H2LightDefinition { brightness: [9.0; 2], ..light };
        assert_eq!(glaring.lit(&attached(1.0), FIRST).expect("lit").light.color, [2.0, 1.0, 4.0], "4 at most");
    }

    /// A light counts once either color's squared length passes 0.05, however
    /// bright it is, on an object and in the level alike, and its flare with it.
    #[test]
    fn a_dim_light_draws_neither_itself_nor_its_flare() {
        for (diffuse, specular, drawn) in [(0.12, 0.0, false), (0.13, 0.0, true), (0.12, 0.12, false), (0.0, 0.13, true)] {
            let light = H2LightDefinition { diffuse: [[diffuse; 3]; 2], specular: [[specular; 3]; 2], brightness: [2.0; 2], ..sphere() };
            let says = format!("{diffuse} and {specular}");
            let placement = placed(LightShape::Sphere { radius: 4.0 });
            assert_eq!(light.lit(&attached(1.0), FIRST).is_some(), drawn, "{says}");
            assert_eq!(light.lit_in_level(&placement, 0.0).is_some(), drawn, "{says}");
            assert_eq!(light.flare_glow(&attached(1.0), FIRST), drawn.then_some(([diffuse; 3], 1.0)), "{says}");
            assert_eq!(light.flare_color_in_level(&placement, 0.0), drawn.then_some([diffuse; 3]), "{says}");
        }
        let faint = H2LightDefinition { brightness: [0.01; 2], ..sphere() };
        assert!(faint.lit(&attached(1.0), FIRST).is_some(), "its brightness does not count");
        assert!(faint.flare_color_in_level(&placed(LightShape::Sphere { radius: 0.0 }), 0.0).is_none());
        assert!(made(&[], &[]).flare_glow(&attached(1.0), FIRST).is_none());
    }

    /// Hung on an object a `no illumination` light is off and its flare too;
    /// placed in the scenario both are on. With both parent flags one shines,
    /// but not on its object; with one of them on that too.
    #[test]
    fn a_light_is_on_where_it_is_placed() {
        let radius = [("radius", TagFieldData::Real(4.0))];
        let dark = made(&radius, &["no illumination"]);
        let placement = placed(LightShape::Sphere { radius: 4.0 });
        assert!(!dark.lights_model && dark.lit(&attached(1.0), FIRST).is_none() && dark.flare_glow(&attached(1.0), FIRST).is_none());
        assert!(dark.lit_in_level(&placement, 0.0).is_some() && dark.flare_color_in_level(&placement, 0.0).is_some());
        assert!(dark.lit(&made_by_effect(0.0, 1.0), FIRST).is_some());
        let both = made(&radius, &["ignore parent object", "ignore all parents"]);
        assert!(!both.lights_model && both.lit(&attached(1.0), FIRST).is_some());
        assert!(made(&radius, &["ignore parent object"]).lights_model && made(&radius, &["ignore all parents"]).lights_model);
        let baked = made(&[("radius", TagFieldData::Real(4.0)), ("default lightmap setting", option(2))], &[]);
        assert!(baked.lit(&attached(1.0), FIRST).is_none());
        assert!(made(&radius, &["only in dynamic envmap?"]).lit(&attached(1.0), FIRST).is_none());
    }

    /// One that an effect made dims over its duration and is gone after it; one
    /// without a duration stays, its scale working on its size alone.
    #[test]
    fn an_effects_light_dims_over_its_duration_and_is_gone_after_it() {
        let light = H2LightDefinition { diffuse: [[0.0; 3], [1.0; 3]], effect_duration: 2.0, ..sphere() };
        let red = |age: f32, scale: f32| light.lit(&made_by_effect(age, scale), FIRST).map(|lit| lit.light.color[0]);
        assert_eq!((red(0.0, 1.0), red(1.0, 1.0), red(2.1, 1.0)), (Some(1.0), Some(0.5), None));
        assert_eq!(red(0.0, 0.5), Some(0.5));
        let lasting = H2LightDefinition { effect_duration: 0.0, size: [0.0, 1.0], ..light };
        let lit = lasting.lit(&made_by_effect(100.0, 0.5), FIRST).expect("it stays").light;
        assert_eq!((lit.color, lit.radius), ([1.0; 3], 2.0));
    }

    /// Its animations run on the world's clock.
    #[test]
    fn an_animated_light_changes_with_the_clock() {
        let light = H2LightDefinition { brightness_animation: Some(curve(None)), ..sphere() };
        let red = |time: f64| light.lit(&CarriedNow { time, ..attached(1.0) }, FIRST).expect("lit").light.color[0];
        assert!(light.animates());
        assert!(red(0.25) < red(0.75), "{} {}", red(0.25), red(0.75));
    }

    #[test]
    fn unsynchronized_lights_have_stable_individual_phases() {
        let light = sphere();
        let second = part_animation_code(PartKey { run: 0, slot: 1 });
        assert_eq!(light.animation_time(0.25, second), (15.0 + 1399.0) / 60.0);
        assert_eq!(light.animation_time(0.25, part_animation_code(FIRST)), 0.25);
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo2_mcc/light.json")).expect("a definition");
        let animation_flags = tag.root().fields().find(|field| field.flag("synchronized").is_some())
            .map(|field| field.ordinal()).expect("the animation flags");
        tag.root_mut()
            .field_path_mut(&format!("flags#{animation_flags}"))
            .expect("the second flags field")
            .flag_mut("synchronized")
            .expect("the animation flag")
            .set(true)
            .expect("write the animation flag");
        let synced = light_postprocess(TagReference::default(), tag.root(), None, None);
        assert_eq!(synced.animation_time(0.25, second), 0.25);
    }

    /// A placement's `custom geometry` replaces the tag's shape and scales the
    /// specular radius with it.
    #[test]
    fn a_placement_gives_its_own_shape() {
        let light = H2LightDefinition { specular_radius: 8.0, ..sphere() };
        let radius = |shape| light.lit_in_level(&placed(shape), 0.0).map(|lit| lit.light.radius);
        assert_eq!(radius(LightShape::Sphere { radius: 4.0 }), Some(8.0), "the tag's own");
        assert_eq!(radius(LightShape::Sphere { radius: 1.0 }), Some(2.0));
        let beam = LightShape::Frustum { near_width: 1.0, height_scale: 1.0, field_of_view: 0.5, falloff: 1.0, cutoff: 2.0 };
        let lit = light.lit_in_level(&placed(beam), 0.0).expect("a sphere's tag placed as a cone");
        assert!(lit.gel.is_some() && lit.light.radius == 1.0);
        let bitmap = TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: r"lights\gel".to_owned() };
        let gel = TagImage { bitmap, image: 0 };
        let gelled = H2LightDefinition { gel: Some(gel.clone()), ..light };
        assert_eq!(gelled.lit_in_level(&placed(beam), 0.0).expect("a sphere placed as a projector").gel_image, Some(gel));
        let parallel = made(&[("type", option(1)), ("radius", TagFieldData::Real(4.0))], &[]);
        assert!(parallel.lit_in_level(&placed(LightShape::Sphere { radius: 4.0 }), 0.0).is_none(), "`orthogonal` lights nothing");
        assert!(parallel.lit_in_level(&placed(LightShape::Sphere { radius: 5.0 }), 0.0).is_some());
    }

    /// A sphere draws no specular outside a cinematic, a cone does with a color
    /// above 0.01.
    #[test]
    fn spheres_draw_no_specular() {
        assert!(sphere().lit(&attached(1.0), FIRST).expect("lit").no_specular);
        assert!(!cone().lit(&attached(1.0), FIRST).expect("lit").no_specular);
        let matte = H2LightDefinition { specular: [[0.0; 3]; 2], ..cone() };
        assert!(matte.lit(&attached(1.0), FIRST).expect("lit").no_specular);
    }

    /// Its bounding sphere takes the upper size, leaves the specular radius out
    /// with `no specular`, and is never under the tag's `bounding radius`.
    #[test]
    fn a_lights_bounding_sphere_follows_its_tag() {
        let light = H2LightDefinition { size: [1.0, 2.0], radius: 3.0, specular_radius: 5.0, ..sphere() };
        let reach = |light: &H2LightDefinition| light.reach(&attached(0.0));
        assert_eq!(reach(&light), BoundingSphere { center: [5.0, 6.0, 7.0], radius: 10.0 });
        assert_eq!(reach(&H2LightDefinition { no_specular: true, ..light.clone() }).radius, 6.0);
        assert_eq!(reach(&H2LightDefinition { bounding_radius: 20.0, ..light }).radius, 20.0);
        // 13 across at 6.
        assert!((reach(&cone()).radius - (36.0f32 + 2.0 * 6.5 * 6.5).sqrt()).abs() < 1e-4);
    }

    #[test]
    fn a_light_fades_with_the_eyes_distance() {
        let light = sphere();
        let lit = light.lit_in_level(&placed(LightShape::Sphere { radius: 4.0 }), 0.0).expect("lit");
        assert_eq!([24.0, 29.0, 34.0].map(|x| light.fade(&lit, [x, 0.0, 0.0])), [1.0, 0.5, 0.0]);
    }

    #[test]
    fn a_projectors_shadow_fades_independently_of_its_light() {
        let definition = H2LightDefinition { shadow_fade_begins: 0.0, ..cone() };
        let lit = definition.lit(&attached(1.0), FIRST).expect("lit");
        let [x, y, z] = lit.size_sphere.center;
        let eye = [x + lit.size_sphere.radius + 2.5, y, z];
        assert_eq!(definition.fade(&lit, eye), 1.0);
        assert!((definition.shadow_strength(&lit, eye) - 0.5).abs() < 1e-5);
        assert_eq!(H2LightDefinition { no_shadow: true, ..definition }.shadow_strength(&lit, eye), 0.0);
        let ball = sphere();
        let lit = ball.lit(&attached(1.0), FIRST).expect("lit");
        assert_eq!(ball.shadow_strength(&lit, lit.light.position), 0.0);
    }

    #[test]
    fn a_bright_light_is_scaled_down_and_drawn_again() {
        let light = |color, specular| Dx9Light { position: [0.0; 3], color, specular, radius: 1.0 };
        for (color, dim, draws) in [([0.5, 1.0, 0.25], [0.5, 1.0, 0.25], 1), ([2.0, 1.0, 0.5], [1.0, 0.5, 0.25], 2), ([4.0, 2.0, 1.0], [1.0, 0.5, 0.25], 4)] {
            let (light, times) = overbrighten(&light(color, [0.0; 3]));
            assert_eq!((light.color, times), (dim, draws));
        }
        assert_eq!(overbrighten(&light([1.0; 3], [3.0; 3])).1, 4, "the brighter of the two decides");
    }
}
