//! A laid-out HUD turned into what the GPU draws: one quad per widget, with
//! the shader, bitmap and colour and scalar inputs the game would give it.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_sim::interface::chud::chud_bitmaps::WidgetImage;
use blam_sim::interface::chud::chud_definitions::{HudDefinition, Layer, Render, ScreenMode, Widget, WidgetKind};
use blam_sim::interface::chud::chud_globals_definitions::{Curvature, HudGlobals};
use blam_sim::interface::chud::chud_layout::{
    Affine, ELITE, Extent, GameStates, Motion, Values, curvature_basis, is_count, lay_out, safe_area, still_moving,
};
use blam_sim::interface::chud::chud_text::HudText;
use blam_sim::interface::chud::hud_interfaces_halo1::CeLook;
use blam_sim::interface::chud::new_hud_definitions_halo2::SpecialHudType;
use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render_methods::render_method_definitions_halo2::H2HudValues;
use blam_shade::interface::TextureKind;
use blam_tags::math::matrix_math::RealAffine2d;
use blam_tags::math::{RealPoint2d, RealVector2d};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_load::HudArt;
use super::chud_shader_definitions::HudPass;
use super::chud_shaders_halo1::{PICTURE_SLOTS, ce_blend, ce_draw, ce_pass};
use super::chud_shaders_halo2::{H2HudState, ShaderMap, h2_custom_colors};
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;

/// How a HUD draws its widgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Look {
    /// Through the kit's own HUD shaders, coloured and bent as in game.
    #[default]
    Game,
    /// Each widget's bitmap as it is, flat, as Foundation shows them. No game
    /// draws this, so its pass is ours
    /// ([`BITMAPS_PASS`](super::chud_shader_definitions::BITMAPS_PASS)).
    Bitmaps,
}

/// How a quad blends over what is under it: a Reach, Halo 3 or ODST
/// widget's `render_blend_mode` (the engine's [`AlphaBlendMode`]), or a
/// Halo 2 or CE pass's D3D9 blend, kept whole (equation, factors and constant).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Blend {
    Opaque,
    Gen3(AlphaBlendMode),
    Dx9(Dx9Blend),
}

// A D3D9 blend holds only enums and bytes, so it compares exactly.
impl Eq for Blend {}

impl std::hash::Hash for Blend {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Opaque => {}
            Self::Gen3(mode) => mode.hash(state),
            Self::Dx9(blend) => {
                (blend.equation as u8, blend.source as u8, blend.destination as u8, blend.constant).hash(state);
            }
        }
    }
}

impl Blend {
    /// Laid over by its alpha: the Bitmaps look.
    pub const ALPHA: Self = Self::Gen3(AlphaBlendMode::AlphaBlend);

    /// A Halo 2 pass's `alpha-blend`, `None` where it draws opaque.
    fn of_h2(blend: Option<Dx9Blend>) -> Self {
        blend.map_or(Self::Opaque, Self::Dx9)
    }

    /// A widget's `render_blend_mode` by its option name (`"alpha blend"`):
    /// every mode the enum names, laid over by alpha where it names none.
    fn of(name: &str) -> Self {
        match name.parse::<AlphaBlendMode>() {
            Ok(AlphaBlendMode::Opaque) => Self::Opaque,
            Ok(mode) => Self::Gen3(mode),
            Err(_) => Self::ALPHA,
        }
    }
}

/// One quad to draw.
#[derive(Clone)]
pub struct HudQuad {
    pub collection: usize,
    pub widget: usize,
    /// The widget's shader file and its pass, which [`Look::Bitmaps`]
    /// draws without.
    pub shader: Option<(String, Arc<HudPass>)>,
    pub image: Option<WidgetImage>,
    /// The texture source ready to queue for this image.
    pub(super) texture: Option<MaterialTexture>,
    /// Where its sprite lands on the virtual screen.
    pub transform: Affine,
    /// Its origin on the virtual screen.
    pub origin: RealPoint2d,
    /// How far its origin reaches across its sprite: see `LaidOut::share`.
    pub share: RealVector2d,
    /// Its animation's fade.
    pub alpha: f32,
    pub colors: [[f32; 4]; 6],
    pub scalars: [f32; 6],
    pub blend: Blend,
    /// A Halo 2 or CE pass's constants, by register.
    pub constants: Vec<(u32, [f32; 4])>,
    /// The rows of a CE pass's vertex registers that are the widget's own.
    pub vertex_constants: Vec<(u32, [f32; 4])>,
    /// The color a placed pass's vertices have: CE's tints, else white.
    pub vertex_color: [f32; 4],
    /// A Halo 2 or CE shader's own bitmaps, on the slots they sample from.
    pub maps: Option<Arc<[ShaderMap]>>,
    /// `no curvature (and on top)`: drawn flat.
    pub flat: bool,
    /// Its animation slides it along its bitmap, which repeats across.
    pub wraps: bool,
    /// Edges that stretch out past the screen, per axis (low, high).
    pub extend: [[bool; 2]; 2],
}

/// What one frame of the HUD draws, back to front.
#[derive(Clone)]
pub struct HudScene {
    pub quads: Arc<[HudQuad]>,
    pub curvature: Curvature,
    pub background: [f32; 3],
    pub look: Look,
    /// A widget on screen is still playing a `time` animation, so it must
    /// be drawn again.
    pub moving: bool,
    /// Bitmaps drawn larger than their pixels show them as crisp squares,
    /// not smoothed between as the game does.
    pub crisp_pixels: bool,
}

impl HudScene {
    /// Where a point of the virtual screen lands in a picture `screen`
    /// pixels wide and high, as the HUD's vertex shader puts it: through
    /// the curvature (unless `flat`) and onto the safe area.
    pub fn project(&self, point: RealPoint2d, screen: RealVector2d, flat: bool) -> RealPoint2d {
        let size = self.curvature.virtual_size;
        let across = RealPoint2d { x: 2.0 * point.x / size.i - 1.0, y: 2.0 * point.y / size.j - 1.0 };
        let bent = if flat { across } else { self.bend(across) };
        let area = safe_area(screen, &self.curvature);
        RealPoint2d {
            x: area.x0 + (area.x1 - area.x0) * 0.5 * (1.0 + bent.x),
            y: area.y0 + (area.y1 - area.y0) * 0.5 * (1.0 + bent.y),
        }
    }

    /// The point of the virtual screen that [`Self::project`] puts at
    /// `point` of the picture.
    pub fn unproject(&self, point: RealPoint2d, screen: RealVector2d, flat: bool) -> RealPoint2d {
        let area = safe_area(screen, &self.curvature);
        let bent = RealPoint2d {
            x: 2.0 * (point.x - area.x0) / (area.x1 - area.x0).max(1e-3) - 1.0,
            y: 2.0 * (point.y - area.y0) / (area.y1 - area.y0).max(1e-3) - 1.0,
        };
        let across = if flat { bent } else { self.unbend(bent) };
        let size = self.curvature.virtual_size;
        RealPoint2d { x: (across.x + 1.0) * 0.5 * size.i, y: (across.y + 1.0) * 0.5 * size.j }
    }

    /// Where the curvature takes a point of the safe area, -1 to 1 from
    /// edge to edge.
    pub fn bend(&self, RealPoint2d { x, y }: RealPoint2d) -> RealPoint2d {
        let basis = curvature_basis(&self.curvature.points);
        let monomials = [x * x * y * y, x * x * y, x * x, x * y * y, x * y, x, y * y, y, 1.0];
        monomials.iter().zip(basis).fold(RealPoint2d::ZERO, |sum, (monomial, slot)| sum + slot * *monomial)
    }

    /// The point the curvature takes to `target` (the inverse of
    /// [`Self::bend`]), found by Newton's method from `target` itself: a
    /// gentle curvature is near enough to flat that a few steps settle it.
    pub fn unbend(&self, target: RealPoint2d) -> RealPoint2d {
        point_taken_to(|point| self.bend(point), target, target, 1e-5).0
    }
}

/// The point `map` takes within `near` of `target` on each axis, found by
/// Newton's method from `from`, and where it does take it: the nearest found
/// where 12 steps, or a `map` gone flat, end short.
pub fn point_taken_to(map: impl Fn(RealPoint2d) -> RealPoint2d, target: RealPoint2d, from: RealPoint2d, near: f32) -> (RealPoint2d, RealPoint2d) {
    const STEP: f32 = 1e-3;
    let mut point = from;
    for _ in 0..12 {
        let position = map(point);
        let miss = target - position;
        if miss.i.abs().max(miss.j.abs()) < near {
            return (point, position);
        }
        // The map near `point`: what a step along each axis moves.
        let slope = RealAffine2d {
            across: (map(RealPoint2d { x: point.x + STEP, ..point }) - position) * (1.0 / STEP),
            down: (map(RealPoint2d { y: point.y + STEP, ..point }) - position) * (1.0 / STEP),
            position: RealPoint2d::ZERO,
        };
        let Some(step) = slope.invert(miss.as_point(), 1e-6) else { return (point, position) };
        point = point + step.as_vector();
    }
    (point, map(point))
}

/// How far past the virtual screen's edges a sprite is still drawn, as a
/// share of its size: the real screen reaches past the safe area the
/// virtual screen fills.
const MESH_MARGIN: f32 = 0.25;

/// The longest side, in virtual pixels, of one cell of a bent sprite's
/// mesh: fine enough that the curvature bends it smoothly.
const MESH_CELL: f32 = 24.0;

/// The triangles (three local points each, 0 to 1 across the sprite) a quad
/// placed by `transform` draws as on a virtual screen `virtual_size`
/// pixels: the part of the sprite near the screen, in cells small enough
/// to bend with the curvature (unless `flat`). Edges in `extend` (per axis,
/// low and high side) reach on out to the screen's margin, past 0 or 1,
/// where the sprite's edge pixels stretch. The curvature bends each
/// corner, so four corners alone leave a sprite's edges straight; and a
/// sprite reaching far past the screen (the boot-up's grid, 188 screens
/// wide) would put its corners where the curvature's polynomial runs wild.
pub fn quad_mesh(transform: &Affine, virtual_size: RealVector2d, flat: bool, extend: [[bool; 2]; 2]) -> Vec<RealPoint2d> {
    let RealVector2d { i: width, j: height } = virtual_size;
    // The part of the sprite over the screen and its margin, found by
    // taking the screen's corners back into the sprite.
    let (mut low, mut high) = (RealPoint2d::ZERO, RealVector2d::ONE.as_point());
    let (margin_x, margin_y) = (width * MESH_MARGIN, height * MESH_MARGIN);
    let corners = [
        [-margin_x, -margin_y],
        [width + margin_x, -margin_y],
        [-margin_x, height + margin_y],
        [width + margin_x, height + margin_y],
    ]
    .map(|corner| transform.invert(corner.into(), 1e-6));
    if let [Some(a), Some(b), Some(c), Some(d)] = corners {
        for axis in 0..2 {
            let corners = [a, b, c, d].map(|corner| corner[axis]);
            let least = corners.into_iter().fold(f32::INFINITY, f32::min);
            let most = corners.into_iter().fold(f32::NEG_INFINITY, f32::max);
            low[axis] = if extend[axis][0] { least.min(0.0) } else { least.max(0.0) };
            high[axis] = if extend[axis][1] { most.max(1.0) } else { most.min(1.0) };
        }
        if low.x >= high.x || low.y >= high.y {
            return Vec::new();
        }
    }
    // Where cells break along each axis: at the sprite's own edges where it
    // stretches past them, so the stretched part holds its edge pixels
    // (texture coordinates are held to the sprite per point, and would
    // otherwise smear the sprite across a cell reaching past it), then in
    // cells short enough to bend with the curvature.
    let breaks = |axis: usize| {
        let per_unit = if axis == 0 { transform.across } else { transform.down }.length();
        let mut edges = vec![low[axis]];
        edges.extend([0.0, 1.0].into_iter().filter(|&edge| edge > low[axis] && edge < high[axis]));
        edges.push(high[axis]);
        let mut points = vec![low[axis]];
        for pair in edges.windows(2) {
            let cells =
                if flat { 1 } else { ((per_unit * (pair[1] - pair[0]) / MESH_CELL).ceil() as usize).clamp(1, 64) };
            points.extend((1..=cells).map(|cell| pair[0] + (pair[1] - pair[0]) * cell as f32 / cells as f32));
        }
        points
    };
    let (across, down) = (breaks(0), breaks(1));
    let mut triangles = Vec::with_capacity((across.len() - 1) * (down.len() - 1) * 6);
    for rows in down.windows(2) {
        for columns in across.windows(2) {
            let corners =
                [[columns[0], rows[0]], [columns[1], rows[0]], [columns[0], rows[1]], [columns[1], rows[1]]]
                    .map(RealPoint2d::from);
            triangles.extend([corners[0], corners[1], corners[2], corners[2], corners[1], corners[3]]);
        }
    }
    triangles
}

const LETTERS: [&str; 6] = ["A", "B", "C", "D", "E", "F"];

/// The value a colour output names: a custom colour, else the skin's
/// colour of that name, else white.
fn color_value(name: &str, render: &Render, globals: &HudGlobals) -> [f32; 4] {
    if let Some(letter) = name.strip_prefix("custom color ")
        && let Some(index) = LETTERS.iter().position(|known| *known == letter)
        && index < 4
    {
        return render.custom_colors[index];
    }
    globals.color(name).unwrap_or([1.0; 4])
}

/// The value a scalar output names: a custom scalar, the widget's external
/// inputs as the values have them, an animation as 1 and the
/// flash off.
fn scalar_value(name: &str, render: &Render, externals: [f32; 2]) -> f32 {
    if let Some(letter) = name.strip_prefix("custom scalar ")
        && let Some(index) = LETTERS.iter().position(|known| *known == letter)
        && index < 4
    {
        return render.custom_scalars[index];
    }
    match name {
        "zero" | "flash animation" => 0.0,
        "external input A" => externals[0],
        "external input B" => externals[1],
        _ => 1.0,
    }
}

/// A meter's scalars with its fill (A over E) counted in rounds, for a
/// meter the game feeds round counts but whose E holds no maximum here
/// (Reach's tags set it `zero`; Halo 3's and ODST's lists have no `zero`,
/// so theirs reads external input A, a share no more than 1): its
/// value (0 to 1) fills that share of the `rounds` its ticks number, as
/// `chud_meter` compares each tick's blue value, n / 255, with A / E.
///
/// `chud_meter_shield` compares each tick's blue value, n, with A and B
/// themselves: ticks up to B (the shield before its recent damage) fill,
/// and those past A (the shield now) flash. Its value and recent damage (0
/// to 1) count in ticks the same way, B as the shield plus its damage.
fn meter_scalars(mut values: [f32; 6], file: Option<&str>, rounds: Option<u32>) -> [f32; 6] {
    let Some(rounds) = rounds.map(|rounds| rounds as f32) else {
        return values;
    };
    let ticks = |share: f32| (share.clamp(0.0, 1.0) * rounds).round() + 0.5;
    match file {
        Some("chud_meter") if values[4] <= 1.0 => {
            values[0] = ticks(values[0]);
            values[4] = 255.0;
        }
        Some("chud_meter_shield") => {
            let shield = values[0];
            values[0] = ticks(shield);
            values[1] = ticks(shield + values[1]);
        }
        _ => {}
    }
    values
}

/// A widget's scalar outputs A to F, from its render data and its
/// external inputs' values. An external input counts against a maximum in
/// output E (a meter's rounds, or 255 for the energy weapons' heat), so
/// where E is more than 1 its share, 0 to 1, reads as that share of the
/// maximum.
pub fn scalars(render: &Render, externals: [f32; 2]) -> [f32; 6] {
    let mut values = render.scalar_outputs.each_ref().map(|name| scalar_value(name, render, externals));
    let maximum = values[4];
    if maximum > 1.0 {
        for (value, name) in values.iter_mut().zip(&render.scalar_outputs) {
            if name.starts_with("external input") {
                *value *= maximum;
            }
        }
    }
    values
}

/// What the text widget `widget` writes for `values`, and the font it writes
/// it in: its message, or its number. `None` for a bitmap widget.
pub fn widget_string(text: &HudText, widget: &Widget, values: &Values) -> Option<(usize, String)> {
    let WidgetKind::Text { font, input, format } = &widget.kind else { return None };
    let whole = |value: f32| format!("{}", value.round() as i64);
    // Halo 2's: `hud_input1` or `2`, its input's game value.
    let string = if let Some(slot) = input.strip_prefix("hud_input").and_then(|slot| slot.parse::<usize>().ok()) {
        let value = values.of(&widget.base).get(slot.wrapping_sub(1)).copied().unwrap_or(0.0);
        if format.number { whole(value) } else { String::new() }
    } else if widget.base.ce.is_some() {
        // Halo CE's: the game value it names, a count of rounds or grenades,
        // padded to its digits where it shows leading zeros.
        let value = values.get(input);
        if is_count(input) {
            format!("{:0width$}", value.max(0.0).round() as i64, width = format.digits)
        } else {
            text.string(input, *format, value)
        }
    } else {
        let no_render = Render::default();
        let render = widget.base.render.as_ref().unwrap_or(&no_render);
        // `chud_out_a` to `_f`: which scalar output a number shows.
        let output = input.strip_prefix("chud_out_").and_then(|letter| letter.bytes().next()).map_or(0, |letter| {
            usize::from(letter.to_ascii_lowercase().saturating_sub(b'a')).min(5)
        });
        let value = scalars(render, values.of(&widget.base))[output];
        // A count is written as the number it is, not as a share.
        let counted = render.scalar_outputs[output]
            .strip_prefix("external input ")
            .and_then(|letter| widget.base.external_inputs.get(usize::from(letter.bytes().next()? == b'B')))
            .is_some_and(|name| is_count(name));
        if counted && format.number { whole(value) } else { text.string(input, *format, value) }
    };
    Some((*font, string))
}

/// The HUD a scene draws, with what the kit gives its widgets.
#[derive(Clone, Copy)]
pub struct HudSources<'a> {
    pub hud: &'a HudDefinition,
    pub globals: &'a HudGlobals,
    /// Its widgets' bitmaps and shaders.
    pub art: &'a HudArt,
}

/// What a scene is drawn for: the screen mode, game state and values, and
/// how it looks.
pub struct SceneSettings<'a> {
    pub mode: ScreenMode,
    /// Groups and widgets switched off.
    pub hidden: &'a HiddenLayers,
    pub states: &'a GameStates,
    pub values: &'a Values,
    /// How widgets move: animated, and booting up.
    pub motion: Motion,
    /// The tab's game clock in seconds, including while widget motions settle.
    pub shader_seconds: f64,
    pub look: Look,
    /// Bend the HUD through the globals' curvature, as the game does.
    pub curved: bool,
    /// Draw the crosshair where the globals lower it, as the games
    /// shipped, not at the centre (MCC's Centered Crosshair setting).
    pub lowered_crosshair: bool,
    pub background: [f32; 3],
    /// Show a bitmap's pixels as crisp squares when zoomed in.
    pub crisp_pixels: bool,
}

/// The widget groups (by collection) and widgets (by collection and
/// widget) switched off, as layers are in an image editor. A group switched off hides every widget in it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct HiddenLayers {
    /// Whole HUDs switched off, where several draw together.
    pub huds: HashSet<Layer>,
    pub collections: HashSet<usize>,
    pub widgets: HashSet<(usize, usize)>,
}

impl HiddenLayers {
    pub fn hides(&self, collection: usize, widget: usize) -> bool {
        self.collections.contains(&collection) || self.widgets.contains(&(collection, widget))
    }
}

/// The picture behind the HUD, which a scope's mask filters: the scene's one
/// background color.
fn picture_maps(background: [f32; 3]) -> Arc<[ShaderMap]> {
    let [red, green, blue] = background.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8);
    let picture = TextureTable::constant(TextureKind::D2, [red, green, blue, 255], SamplerState::LINEAR_CLAMP);
    PICTURE_SLOTS.into_iter().map(|slot| ShaderMap { slot, texture: picture.clone(), address: None }).collect()
}

/// The scene `settings` ask for.
pub fn build_scene(sources: &HudSources<'_>, settings: &SceneSettings<'_>) -> HudScene {
    let HudSources { hud, globals, art } = *sources;
    let SceneSettings { mode, hidden, states, values, motion, shader_seconds, look, curved, lowered_crosshair, background, crisp_pixels } = *settings;
    let elite = values.get(ELITE) >= 0.5;
    let mut texts = HashMap::new();
    for (collection, group) in hud.collections.iter().enumerate() {
        if hidden.huds.contains(&group.layer) {
            continue;
        }
        for (index, widget) in group.widgets.iter().enumerate() {
            let key = (collection, index);
            if !hidden.hides(collection, index)
                && let Some(text) = art.text_image(key, widget, values)
            {
                texts.insert(key, text);
            }
        }
    }
    let image_of = |key: &(usize, usize)| {
        art.images.get(key).and_then(|image| image.image(elite)).or_else(|| texts.get(key).map(Arc::as_ref))
    };
    let mut curvature = globals.curvature(mode);
    // ODST lowers the whole middle of its screen in its curvature (its
    // centre point sits 0.17 down, the crosshair location), so its
    // crosshair is lowered already.
    let lowered_by_curvature = curvature.points[4].y.abs() > 1e-3;
    if lowered_crosshair && !lowered_by_curvature {
        // Measured in game (Reach, 1280 by 720): a location of 0.17 lowers
        // the crosshair anchor 98 virtual pixels, 0.8 of the virtual height
        // per unit, before the bend and safe frame.
        let height = curvature.virtual_size.j;
        curvature.crosshair = globals.crosshair_location * (height * 0.8);
    }
    let mut laid_out = lay_out(hud, mode, &curvature, states, values, motion, &|collection, widget| {
        image_of(&(collection, widget)).map(|art| Extent { size: art.image.size, reach: art.image.reach })
    });
    laid_out.retain(|quad| {
        !hidden.huds.contains(&hud.collections[quad.collection].layer) && !hidden.hides(quad.collection, quad.widget)
    });
    let moving = motion.animate
        && laid_out.iter().any(|quad| {
            let base = &hud.collections[quad.collection].widgets[quad.widget].base;
            base.active_animation
                .as_ref()
                .is_some_and(|animation| still_moving(animation, &base.active_animation_input, motion.clock))
        });
    let mut quads = Vec::with_capacity(laid_out.len());
    let no_render = Render::default();
    let h2_state = H2HudState::preview(elite, values);
    for mut quad in laid_out {
        let key = (quad.collection, quad.widget);
        let widget = &hud.collections[quad.collection].widgets[quad.widget];
        let render = widget.base.render.as_ref().unwrap_or(&no_render);
        let h2 = art.h2_shading.get(&key);
        let ce = widget.base.ce.as_ref();
        let shader = match h2 {
            Some(shading) => Some((shading.key.clone(), shading.pass.clone())),
            None => ce
                .map(|look| ce_pass(look, values, states))
                .or_else(|| globals.shader_file(render).map(Cow::Borrowed))
                .and_then(|file| {
                    let pass = art.passes.get(&*file)?.draw.as_ref().ok()?.clone();
                    Some((file.into_owned(), pass))
                }),
        };
        // CE's overlays blend bitmaps of their own over a sprite that is a
        // widget already, so the bare look has nothing to add for them.
        let ce_maps = match ce {
            Some(CeLook::Multitexture(overlay)) => match art.ce_maps.get(&key) {
                Some(maps) if look == Look::Game => {
                    quad.transform.position = quad.transform.position + overlay.quad_offset(values, states);
                    Some(Arc::clone(maps))
                }
                _ => continue,
            },
            Some(CeLook::ScopeMask(_)) if look == Look::Game => Some(picture_maps(background)),
            _ => None,
        };
        // Nothing draws without its shader. Halo 2 leaves out a widget that
        // names none too (Sapien `0x86637E` for bitmaps, `0x867014` for text);
        // one that can't be made is in [`HudArt::problems`].
        if look == Look::Game && (shader.is_none() || art.h2_screen_readers.contains(&key)) {
            continue;
        }
        let art_image = image_of(&key);
        let image = art_image.map(|art| {
            let mut image = art.image.clone();
            // The animation's window, inside the sprite's own.
            if let Some([scale_x, scale_y, left, top]) = quad.texture {
                let [sprite_x, sprite_y, sprite_left, sprite_top] = image.uv;
                image.uv = [
                    sprite_x * scale_x,
                    sprite_y * scale_y,
                    sprite_left + sprite_x * left,
                    sprite_top + sprite_y * top,
                ];
            }
            image
        });
        let special = widget.base.h2_special;
        let shield_meter = look == Look::Game && h2.is_some() && special == SpecialHudType::UnitShieldMeter;
        let layers = if shield_meter { h2_state.shield_layers().count() as u8 } else { 1 };
        let blend = match (h2, ce) {
            (Some(shading), _) if look == Look::Game => Blend::of_h2(shading.blend),
            (None, Some(ce)) if look == Look::Game => ce_blend(ce),
            _ if look == Look::Bitmaps => Blend::ALPHA,
            _ => Blend::of(&render.blend),
        };
        for layer in 0..layers {
            let inputs = if shield_meter { h2_state.shield_inputs(layer) } else { values.of(&widget.base) };
            let (constants, vertex_constants, vertex_color) = match (h2, ce) {
                (Some(shading), _) if look == Look::Game => {
                    let hud = H2HudValues { fade: quad.alpha, colors: h2_custom_colors(special, layer, &h2_state) };
                    (shading.constants(shader_seconds, &hud, inputs, values), Vec::new(), [1.0; 4])
                }
                (None, Some(ce)) if look == Look::Game => {
                    let draw = ce_draw(ce, values, states, quad.alpha);
                    (draw.constants, draw.vertex_constants, draw.vertex_color)
                }
                _ => (Vec::new(), Vec::new(), [1.0; 4]),
            };
            quads.push(HudQuad {
                collection: quad.collection,
                widget: quad.widget,
                origin: quad.origin,
                share: quad.share,
                shader: shader.clone(),
                image: image.clone(),
                texture: art_image.map(|image| image.texture.clone()),
                transform: quad.transform,
                alpha: quad.alpha,
                colors: render.color_outputs.each_ref().map(|name| color_value(name, render, globals)),
                scalars: meter_scalars(
                    scalars(render, inputs),
                    globals.shader_file(render),
                    image.as_ref().and_then(|image| image.meter_rounds),
                ),
                blend,
                constants,
                vertex_constants,
                vertex_color,
                maps: h2.filter(|shading| !shading.maps.is_empty()).map(|shading| Arc::clone(&shading.maps)).or_else(|| ce_maps.clone()),
                flat: widget.base.flat || !curved,
                wraps: quad.texture.is_some(),
                extend: quad.extend,
            });
        }
    }
    HudScene {
        quads: quads.into(),
        curvature,
        background,
        look,
        moving,
        crisp_pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_meter_counted_in_rounds_reads_full() {
        let render = Render {
            custom_scalars: [0.0, 0.0, 0.0, 32.0],
            scalar_outputs: ["external input A", "zero", "one", "one", "custom scalar D", "one"].map(str::to_owned),
            ..Render::default()
        };
        assert_eq!(scalars(&render, [1.0, 0.0]), [32.0, 0.0, 1.0, 1.0, 32.0, 1.0]);
        // Bloom and the like stay at rest.
        assert_eq!(scalars(&render, [0.0, 0.0])[0], 0.0);
        // Partway counts its share of the rounds: the focus rifle's heat at
        // 70% fills 70% of its meter, not one tick.
        assert_eq!(scalars(&render, [0.75, 0.0])[0], 24.0);
    }

    /// Half of a 32-round meter fills ticks 1 to 16 (blue 1/255 to 16/255).
    #[test]
    fn a_meter_fills_its_share_of_its_rounds() {
        let fill = |value: f32| {
            let values = meter_scalars([value, 0.0, 1.0, 0.1, 0.0, value], Some("chud_meter"), Some(32));
            values[0] / values[4]
        };
        assert!(fill(0.5) > 16.0 / 255.0 && fill(0.5) < 17.0 / 255.0);
        assert!(fill(0.0) < 1.0 / 255.0);
        assert!(fill(1.0) > 32.0 / 255.0);
        // Halo 3's and ODST's E reads external input A, the same share as
        // A: still counted in rounds, every tick of a full meter lit.
        let values = meter_scalars([1.0, 0.0, 1.0, 0.1, 1.0, 1.0], Some("chud_meter"), Some(32));
        assert_eq!((values[0], values[4]), (32.5, 255.0));
        // A full shield with no recent damage fills every tick, flashing
        // none; a half one with a quarter just lost fills three quarters,
        // flashing the quarter past half.
        let shield = |value: f32, damage: f32| meter_scalars([value, damage, 0.7, 0.2, 0.0, 1.0], Some("chud_meter_shield"), Some(16));
        assert_eq!(&shield(1.0, 0.0)[..2], [16.5, 16.5]);
        assert_eq!(&shield(0.5, 0.25)[..2], [8.5, 12.5]);
        // A crosshair's scalars are left alone.
        assert_eq!(meter_scalars([0.5; 6], Some("chud_crosshair"), Some(32)), [0.5; 6]);
    }

    /// A group switched off hides all its widgets; a widget switched off
    /// hides only itself.
    #[test]
    fn hidden_layers_hide_a_group_or_one_widget() {
        let mut hidden = HiddenLayers::default();
        hidden.collections.insert(1);
        hidden.widgets.insert((2, 0));
        assert!(hidden.hides(1, 0) && hidden.hides(1, 5));
        assert!(hidden.hides(2, 0) && !hidden.hides(2, 1));
        assert!(!hidden.hides(0, 0));
    }

    /// A small bent sprite splits into cells about 24 pixels across; a flat
    /// one stays one quad; one reaching far past the screen keeps only its
    /// part near the screen, and one wholly off it draws nothing.
    #[test]
    fn a_quad_meshes_the_part_near_the_screen() {
        let size = RealVector2d { i: 1280.0, j: 720.0 };
        let placed = |width: f32, height: f32, left: f32, top: f32| Affine {
            across: RealVector2d { i: width, j: 0.0 },
            down: RealVector2d { i: 0.0, j: height },
            position: RealPoint2d { x: left, y: top },
        };
        let none = [[false; 2]; 2];
        assert_eq!(quad_mesh(&placed(48.0, 24.0, 100.0, 100.0), size, false, none).len(), 2 * 6);
        assert_eq!(quad_mesh(&placed(48.0, 24.0, 100.0, 100.0), size, true, none).len(), 6);
        // The boot grid: 188 screens wide, centred.
        let grid = quad_mesh(&placed(240_640.0, 200.0, -119_680.0, 260.0), size, false, none);
        let reach = grid.iter().map(|point| point[0]).fold(0.0_f32, f32::max)
            - grid.iter().map(|point| point[0]).fold(1.0_f32, f32::min);
        assert!(reach < 0.01, "{reach}");
        assert!(!grid.is_empty() && grid.len() < 64 * 64 * 6);
        assert!(quad_mesh(&placed(48.0, 24.0, 5000.0, 100.0), size, false, none).is_empty());
        // A scope's quarter, stretching up and left only: out to the
        // margin's top-left, but no further right or down than itself.
        let quarter = quad_mesh(&placed(320.0, 320.0, 320.0, 40.0), size, true, [[true, false], [true, false]]);
        let least = |axis: usize| quarter.iter().map(|point| point[axis]).fold(f32::INFINITY, f32::min);
        let most = |axis: usize| quarter.iter().map(|point| point[axis]).fold(f32::NEG_INFINITY, f32::max);
        assert!((least(0) - (-320.0 - 320.0) / 320.0).abs() < 1e-4, "{}", least(0));
        assert!((least(1) - (-180.0 - 40.0) / 320.0).abs() < 1e-4, "{}", least(1));
        assert_eq!((most(0), most(1)), (1.0, 1.0));
    }

    /// Unbending undoes the bend, inside the safe area and out past it.
    #[test]
    fn unbend_undoes_the_curvature() {
        let mut points = Curvature::flat().points;
        // Reach's widescreen: the edge midpoints pulled in.
        points[1] = RealPoint2d { x: -0.98, y: 0.0 };
        points[3] = RealPoint2d { x: 0.0, y: -0.92 };
        points[5] = RealPoint2d { x: 0.0, y: 0.92 };
        points[7] = RealPoint2d { x: 0.98, y: 0.0 };
        let scene = HudScene {
            quads: Arc::from([]),
            curvature: Curvature { points, ..Curvature::flat() },
            background: [0.0; 3],
            look: Look::Game,
            moving: false,
            crisp_pixels: false,
        };
        for target in [[0.0, -1.0], [0.5, 0.9], [-1.1, 1.08]].map(RealPoint2d::from) {
            let back = scene.bend(scene.unbend(target));
            assert!((back[0] - target[0]).abs() < 1e-4 && (back[1] - target[1]).abs() < 1e-4, "{target:?} {back:?}");
        }
        // The top edge's middle, bent in to -0.92, comes from past the
        // virtual screen's edge.
        assert!(scene.unbend(RealPoint2d { x: 0.0, y: -1.0 }).y < -1.0);
    }

    #[test]
    fn a_colour_output_reads_its_custom_colour_or_the_skin() {
        let mut render = Render::default();
        render.custom_colors[1] = [0.5, 0.25, 0.0, 1.0];
        let globals = HudGlobals {
            colors: vec![
                ("crosshair enemy", [1.0, 0.0, 0.0, 1.0]),
                ("highlight", [0.0, 0.5, 1.0, 1.0]),
            ],
            ..HudGlobals::default()
        };
        assert_eq!(color_value("custom color B", &render, &globals), [0.5, 0.25, 0.0, 1.0]);
        assert_eq!(color_value("crosshair enemy", &render, &globals), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(color_value("highlight", &render, &globals), [0.0, 0.5, 1.0, 1.0]);
        assert_eq!(color_value("color animation A", &render, &globals), [1.0; 4]);
    }

    /// A flat curvature puts the virtual screen's corners on the safe
    /// area's.
    #[test]
    fn the_corners_land_on_the_safe_area() {
        let scene = HudScene {
            quads: Arc::from([]),
            curvature: Curvature::flat(),
            background: [0.0; 3],
            look: Look::Game,
            moving: false,
            crisp_pixels: false,
        };
        let screen = RealVector2d { i: 1000.0, j: 500.0 };
        let RealPoint2d { x, y } = scene.project(RealPoint2d::ZERO, screen, false);
        assert!((x - 50.0).abs() < 1e-3 && (y - 25.0).abs() < 1e-3, "{x} {y}");
        let RealPoint2d { x, y } = scene.project(RealPoint2d { x: 1280.0, y: 720.0 }, screen, false);
        assert!((x - 950.0).abs() < 1e-3 && (y - 475.0).abs() < 1e-3, "{x} {y}");
    }
}
