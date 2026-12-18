//! Halo 2's object shadows in a lightmapped level ("lightmap shadows",
//! `render_scene` step 7). Package G-H2b (no Ares counterpart: Halo 2's
//! `render\render_objects.cpp`, `render\render_lod_new.cpp`,
//! `rasterizer\rasterizer_lights.cpp`, `rasterizer\dx11\
//! rasterizer_dx11_shadowbuffer.cpp`, read in MCC `halo2_tag_test.exe`, M
//! addresses).
//!
//! Not a depth-compared shadow map: each caster's silhouette is drawn into
//! target 10 (cleared white), blurred, and projected onto what lies under
//! it. Per caster (`render_lightmap_shadow_object` M `0x6BA7F0`):
//!
//! 1. **Who** (`render_lightmap_shadows` M `0x6BB480`, `render_object_get_
//!    lightmap_shadow_alpha` M `0x6B66A0`): a rendered object with no parent
//!    whose definition's `lightmap shadow mode` is `always`, or `default`
//!    and it is a biped or a vehicle (`never` casts nothing); a creature
//!    draws a blob instead (not ported). Its alpha is its shadow fade
//!    ([`halo2_shadow_fade`], `render_object_compute_fade` M `0x6BFB90`)
//!    × its lighting record's `shadow opacity`; ≤ 0.09 casts nothing. A
//!    killed biped's alpha is instead its time since it last moved
//!    ([`halo2_dead_biped_shadow_alpha`]): a body placed `dead` in a level
//!    at rest casts nothing ([`halo2_casts_at_rest`]).
//! 2. **The light** ([`Halo2LightmapShadow::new`]): the static fake light
//!    `M 0xE9C8E0` (projective, field of view 0.005556 as stored, height
//!    scale 1, falloff geometry 1, no gel) aimed down the record's `shadow
//!    direction` from the object's bounding-sphere centre, with `near width`
//!    = 2·R, `falloff distance` = m + r, `cutoff distance` = m + 2r (m =
//!    max(|d.x|, |d.y|), r = R = the bounding radius, at least 0.0002;
//!    `render_lightmap_shadow_expand_bounds` M `0x6BB2F0` grows both over
//!    child objects; a definition with no `bounding radius` takes its
//!    model's `model object data`, the object postprocess M `0x8DDEA0`); up = `cross(d, (0,1,0))`, or `cross(d, (−1,0,0))`
//!    when |d.y| ≥ 0.9, normalised. The geometry (`sub_8EB3A0`,
//!    `sub_8E84F0`) moves the apex back by `near width / (2 tan(fov/2))`.
//! 3. **The constants** ([`Halo2LightmapShadow::constants`]):
//!    `rasterizer_light_begin` M `0x947870` → `sub_946960` writes c31..c38,
//!    `rasterizer_shadow_apply_set_constants` M `0x9487F0` c40..c48. The
//!    two vertex shaders (`shadow_buffer_generation_lightmap`,
//!    `shadow_buffer_application_lightmap`, classification 0 and 1 alike
//!    in world space) read c31, c33, c34, c35, c40 and c41, c44, c45.
//! 4. **The passes**: render layer 10 (`shadow_generate` implementation 0:
//!    `(0, 0, 0, 1)`) into target 10, `rasterizer_shadow_target_blur` M
//!    `0x938EE0` (two 4-tap passes, 10 → 11 → 10, steps 1 and 1.5), then
//!    render layer 11 (`shadow_apply_combined` implementation 4) over the
//!    receivers, multiplied in.
//!
//! The per-window tracker (`render_shadow_tracker_update` M `0x6DEE90`,
//! `render_shadow_tracker_limit(…, 4, 0.005)` M `0x6DF410`) takes the
//! collect's casters (the window's visible objects in order, at most 32),
//! puts the player's own first, sorts the rest by projected size
//! ([`halo2_shadow_projected_size`], `sub_6A92D0`, largest first; mode 2 of
//! `sub_6E07A0`) and keeps the first four. A caster new to the tracker
//! starts at its full alpha; one ranked past four fades out with a speed
//! growing 0.005 a frame (gone in about 20 frames), one ranked back in
//! fades in alike; one no longer collected is dropped at once
//! ([`Halo2ShadowTracker`]). A still view takes its settled state
//! ([`Halo2ShadowTracker::settle`], [`halo2_shadow_strengths`]: the four
//! largest at their alpha, the rest 0).
//!
//! Checked against the game (`ida_q_halo2.md` §2): the mode rule, `!has
//! parent`, the dead biped's two seconds, the 0.09 cut and the 32/4
//! tracker match. Not modelled, none of which changes a level at rest
//! without camouflage: the object flag veto (`obj[+6] & 1`, bit 16 of the
//! `+4` flags, meaning not traced), which casts nothing; active camouflage,
//! which multiplies the alpha by `1 − camo` (`unit[+764]`, and the `0x11000088`
//! camo function on units); a child that casts nothing borrowing its
//! ultimate parent's alpha (the draw then skips any child anyway); and the
//! creature blob.

use std::collections::HashMap;

use crate::geometry::geometry_sampling::{object_struct, read_tag};
use crate::render::render_objects_static_lighting_halo2::rotate_euler;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::plus;
use blam_tags::math::real_math::scaled;
use blam_tags::math::real_math::unit_above;

/// Target 10's side at the top quality (`Q/4`, Q = 1024; the apply's own
/// comment: "a largest shadow map buffer (which is 256px)").
pub const HALO2_SHADOW_TARGET_SIDE: u32 = 256;
/// Casters collected per view (`render_lightmap_shadows_collect` M
/// `0x6B8BA0`).
pub const HALO2_SHADOW_COLLECT: usize = 32;
/// Casters the tracker keeps at full strength.
pub const HALO2_SHADOW_FULL_STRENGTH: usize = 4;
/// At or below this alpha a caster casts nothing (`0x6BA7F0`).
pub const HALO2_SHADOW_ALPHA_CUT: f32 = 0.09;
/// `GLOBAL lightmap shadow darkening` (`M 0xEB9CAC`).
pub const HALO2_SHADOW_DARKENING: f32 = 1.0;
/// The fake light's stored field of view (`M 0xE9C908`).
pub const FAKE_LIGHT_FIELD_OF_VIEW: f32 = 0.005_555_555_7;
/// The extent factors `M 0xEB9F30` and `M 0xEB9F34`.
const EXTENT_LEAD: f32 = 2.0;
const EXTENT_TAIL: f32 = 1.0;
/// The bounding radius floor (`0x6BA7F0`).
const MIN_RADIUS: f32 = 0.000_2;
/// `rasterizer_blur_target`'s arguments for target 10: two passes, a step
/// of 1 grown by `1 + box` (box 0.5) a pass, and the alpha weight `clamp01(
/// 0·0.5 + 0.5)`.
pub const HALO2_SHADOW_BLUR_STEPS: [f32; 2] = [1.0, 1.5];
pub const HALO2_SHADOW_BLUR_ALPHA: f32 = 0.5;

/// An object definition's `lightmap shadow mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightmapShadowMode {
    /// Bipeds and vehicles only.
    #[default]
    Default,
    Never,
    Always,
}

impl LightmapShadowMode {
    /// By the option's name; an unknown name is `default`.
    pub fn from_name(name: &str) -> Self {
        match name {
            "never" => Self::Never,
            "always" => Self::Always,
            _ => Self::Default,
        }
    }

    /// Whether an object of this mode casts: `kind_is_unit` for a biped or
    /// a vehicle (object types 0 and 1), `has_parent` for a child (which
    /// never casts its own).
    pub fn casts(self, kind_is_unit: bool, has_parent: bool) -> bool {
        !has_parent
            && match self {
                Self::Default => kind_is_unit,
                Self::Never => false,
                Self::Always => true,
            }
    }
}

/// What a definition gives its shadow: the mode, the bounding sphere, and
/// its model's fade values (`model` +80..+116).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Halo2ShadowCasting {
    pub mode: LightmapShadowMode,
    pub bounding_radius: f32,
    pub bounding_offset: [f32; 3],
    /// The model's `shadow fade distance` option: 0 super high … 4 super
    /// low, 5 never.
    pub shadow_fade_distance: u16,
    /// The model's `reduce to L1` … `L5` as stored (+92..+108).
    pub reduce: [f32; 5],
}

/// `definition`'s shadow values (its model's, when it has one), or `None`
/// when the tag does not read.
pub fn halo2_shadow_casting_read(p: &BackendTags, definition: &TagReference, warnings: &mut Vec<String>) -> Option<Halo2ShadowCasting> {
    let tag = read_tag(p, definition, warnings)?;
    let object = object_struct(tag.root(), 0)?;
    let o = object.read_point3d("bounding offset");
    let mut out = Halo2ShadowCasting {
        mode: object.read_enum_name("lightmap shadow mode").map_or(LightmapShadowMode::Default, |n| LightmapShadowMode::from_name(&n)),
        bounding_radius: object.read_real("bounding radius").unwrap_or(0.0),
        bounding_offset: [o.x, o.y, o.z],
        shadow_fade_distance: 5,
        reduce: [0.0; 5],
    };
    if let Some(model) = tag_ref_field(&object, "model").and_then(|r| read_tag(p, &r, warnings)) {
        let root = model.root();
        out.shadow_fade_distance = root.read_int_any("shadow fade distance").map_or(5, |v| v.clamp(0, 5) as u16);
        for (k, value) in out.reduce.iter_mut().enumerate() {
            *value = root.read_real(&format!("reduce to L{}", k + 1)).unwrap_or(0.0);
        }
        // The object group's postprocess (M `0x8DDEA0`): a definition with
        // no bounding radius takes its model's `model object data[0]`
        // radius and offset.
        if out.bounding_radius <= 0.0
            && let Some(data) = root.field("model object data").and_then(|f| f.as_block()).and_then(|b| b.element(0))
        {
            let o = data.read_point3d("offset");
            out.bounding_radius = data.read_real("radius").unwrap_or(0.0);
            out.bounding_offset = [o.x, o.y, o.z];
        }
    }
    Some(out)
}

/// Each of `level.objects`' shadow values, each definition read once.
pub fn halo2_shadow_castings_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<Option<Halo2ShadowCasting>> {
    let mut by_definition: HashMap<String, Option<Halo2ShadowCasting>> = HashMap::new();
    level
        .objects
        .iter()
        .map(|o| {
            let definition = level.scenario.placements.get(o.placement as usize)?.definition.as_ref()?;
            let key = format!("{}|{}", crate::tag_files::reference_group_name(definition), definition.path.to_ascii_lowercase());
            by_definition.entry(key).or_insert_with(|| halo2_shadow_casting_read(p, definition, warnings)).clone()
        })
        .collect()
}

/// How long a killed biped's shadow stands at full after it last moved, in
/// seconds; it is gone one second later (`render_object_get_lightmap_
/// shadow_alpha` M `0x6B66A0`, the constant M `0xBACA30`).
pub const HALO2_DEAD_BIPED_SHADOW_HOLD: f32 = 2.0;

/// A killed biped's shadow alpha `seconds` after it last moved
/// (`render_object_get_lightmap_shadow_alpha` M `0x6B66A0`): for an object
/// of type 0 (biped) whose `+0x10A` bit 2 is set (`object_kill`, damage.cpp
/// M `0x899670`, which `unit_place` M `0x88AE70` calls for a placement
/// flagged `dead`), the alpha is `clamp01(1 − (t − 2))`, t = (game time −
/// `+0xBC`) in seconds; the biped update (bipeds.cpp M `0x8B5240`) sets
/// `+0xBC` to the game time on every tick the object is not at rest. So a
/// dead body casts for two seconds after it settles, fades over the third,
/// and casts nothing after. Vehicles and live bipeds are untouched.
pub fn halo2_dead_biped_shadow_alpha(seconds: f32) -> f32 {
    (1.0 - (seconds - HALO2_DEAD_BIPED_SHADOW_HOLD)).clamp(0.0, 1.0)
}

/// Whether a placement casts in a level at rest (the preview's: every
/// object has lain still for longer than any shadow lasts): its mode
/// casts ([`LightmapShadowMode::casts`]) and it is not a biped placed
/// `dead` ([`halo2_dead_biped_shadow_alpha`] at rest is 0).
pub fn halo2_casts_at_rest(mode: LightmapShadowMode, group: Option<u32>, has_parent: bool, dead: bool) -> bool {
    let dead_biped = dead && group == Some(u32::from_be_bytes(*b"bipd"));
    mode.casts(casts_by_default(group), has_parent) && !(dead_biped && halo2_dead_biped_shadow_alpha(f32::INFINITY) <= 0.0)
}

/// Whether a definition group (its tag) is a unit that casts by default
/// (object types 0 biped and 1 vehicle).
pub fn casts_by_default(group: Option<u32>) -> bool {
    group == Some(u32::from_be_bytes(*b"bipd")) || group == Some(u32::from_be_bytes(*b"vehi"))
}

/// The object's bounding sphere at a placement (position, yaw/pitch/roll,
/// scale): the offset turned and scaled from the position, the radius
/// scaled `[inferred: object_new's bounding sphere, not re-read]`.
pub fn bounding_sphere(casting: &Halo2ShadowCasting, position: [f32; 3], rotation: blam_tags::math::RealEulerAngles3d, scale: f32) -> ([f32; 3], f32) {
    let offset = rotate_euler(rotation, casting.bounding_offset);
    (std::array::from_fn(|k| position[k] + offset[k] * scale), casting.bounding_radius * scale)
}

/// `render_object_compute_fade`'s shadow alpha for an object of bounding
/// `radius` at LOD distance `distance` (the camera distance × the view's
/// field-of-view scale): 1 up to the cutoff its `shadow fade distance`
/// names (`reduce to L5` for super high … `L2` for low; none for super low
/// and never), then linearly to 0 over 7 radii; ≤ 0.095 is 0. Kept in a
/// byte as the game keeps it.
pub fn halo2_shadow_fade(casting: &Halo2ShadowCasting, radius: f32, distance: f32) -> f32 {
    let span = radius * 7.0;
    let n = 4 - i32::from(casting.shadow_fade_distance);
    let cutoff = if n <= 0 { f32::MAX } else { casting.reduce[n.min(4) as usize] };
    let fade = if distance >= cutoff + span {
        0.0
    } else if distance > cutoff {
        let f = 1.0 - (distance - cutoff) / span;
        if f < 0.0 || f.min(1.0) <= 0.095 { 0.0 } else { f.min(1.0) }
    } else {
        1.0
    };
    ((fade * 255.0) as u8) as f32 / 255.0
}

/// A caster's alpha: its fade × its record's shadow opacity, `None` at or
/// below [`HALO2_SHADOW_ALPHA_CUT`].
pub fn halo2_lightmap_shadow_alpha(fade: f32, opacity: f32) -> Option<f32> {
    let alpha = fade * opacity;
    (opacity > 0.0 && alpha > HALO2_SHADOW_ALPHA_CUT).then_some(alpha)
}

/// The tracker's ordering key for a caster of bounding `radius` whose
/// centre lies `depth` along the view direction (`sub_6A92D0`: `2·r·k /
/// max(|depth|, 0.1)`, k the projection's pixel scale, the same for every
/// caster of a view and dropped here). The view depth, not the distance:
/// two casters the same distance away rank by how far ahead they lie.
pub fn halo2_shadow_projected_size(radius: f32, depth: f32) -> f32 {
    radius / depth.abs().max(0.1)
}

/// The settled tracker: of the casters' on-screen sizes (in collect order,
/// at most [`HALO2_SHADOW_COLLECT`] taken), the
/// [`HALO2_SHADOW_FULL_STRENGTH`] largest at 1, the rest 0.
pub fn halo2_shadow_strengths(sizes: &[f32]) -> Vec<f32> {
    let taken = sizes.len().min(HALO2_SHADOW_COLLECT);
    let mut order: Vec<usize> = (0..taken).collect();
    order.sort_by(|&a, &b| sizes[b].total_cmp(&sizes[a]).then(a.cmp(&b)));
    let mut out = vec![0.0; sizes.len()];
    for &i in order.iter().take(HALO2_SHADOW_FULL_STRENGTH) {
        out[i] = 1.0;
    }
    out
}

/// The tracker's fade acceleration a frame (`render_shadow_tracker_limit`'s
/// last argument, 0.005 at the collect's call).
pub const HALO2_SHADOW_TRACKER_STEP: f32 = 0.005;
/// Frames a second the tracker steps at `[inferred: it steps once a drawn
/// frame; taken at the game's tick, MCC's 60, game_rules::MCC_TICK_RATE]`.
pub const HALO2_SHADOW_TRACKER_RATE: f32 = crate::game::game_rules::MCC_TICK_RATE;
/// The most limit frames [`Halo2ShadowTracker::settle`] runs (a fade from 1
/// takes 20).
const SETTLE_FRAMES: usize = 256;

/// One caster the collect hands the tracker: its key (any id stable from
/// frame to frame), its alpha (fade × opacity) and its projected size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2ShadowCandidate {
    pub key: usize,
    pub alpha: f32,
    pub size: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TrackedShadow {
    candidate: Halo2ShadowCandidate,
    /// The alpha drawn (`+24`) and its fade speed (`+20`).
    strength: f32,
    velocity: f32,
}

/// The per-window shadow tracker (`render_shadow_tracker_update` M
/// `0x6DEE90`, `render_shadow_tracker_limit` M `0x6DF410` with limit 4 and
/// step 0.005; module doc). Each frame [`Self::update`] matches the
/// collect's casters by key: a known one takes the new alpha and size and
/// keeps its strength and speed, a new one joins at full strength (its
/// alpha) and speed 0, one not collected is dropped (the last entry takes
/// its place); then [`Self::limit`] sorts by size (largest first, ties
/// keep their order) and, past the first four, speeds the fade out by the
/// step (speed −= 0.005, strength += speed, clamped to 0..alpha; at
/// strength 0 the speed resets), and within the first four, below its
/// alpha, speeds the fade in alike (at or above it the speed resets and
/// the strength stays).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2ShadowTracker {
    entries: Vec<TrackedShadow>,
}

impl Halo2ShadowTracker {
    /// `render_shadow_tracker_update`: at most [`HALO2_SHADOW_COLLECT`]
    /// casters taken.
    pub fn update(&mut self, collected: &[Halo2ShadowCandidate]) {
        let collected = &collected[..collected.len().min(HALO2_SHADOW_COLLECT)];
        let mut matched = vec![false; collected.len()];
        let mut kept = vec![false; self.entries.len()];
        for (e, entry) in self.entries.iter_mut().enumerate() {
            if let Some(k) = collected.iter().position(|c| c.key == entry.candidate.key) {
                entry.candidate = collected[k];
                matched[k] = true;
                kept[e] = true;
            }
        }
        let mut e = 0;
        while e < self.entries.len() {
            if kept[e] {
                e += 1;
            } else {
                self.entries.swap_remove(e);
                kept.swap_remove(e);
            }
        }
        for (k, candidate) in collected.iter().enumerate() {
            if !matched[k] && self.entries.len() < HALO2_SHADOW_COLLECT {
                self.entries.push(TrackedShadow { candidate: *candidate, strength: candidate.alpha, velocity: 0.0 });
            }
        }
    }

    /// `render_shadow_tracker_limit(…, 4, 0.005)`: one frame.
    pub fn limit(&mut self) {
        // `sub_6E07A0` mode 2: an exchange sort, largest size first, ties
        // in place (a stable sort orders alike).
        self.entries.sort_by(|a, b| b.candidate.size.total_cmp(&a.candidate.size));
        let step = HALO2_SHADOW_TRACKER_STEP;
        for (rank, entry) in self.entries.iter_mut().enumerate() {
            let alpha = entry.candidate.alpha;
            if rank >= HALO2_SHADOW_FULL_STRENGTH {
                if entry.strength <= 0.0 {
                    entry.velocity = 0.0;
                    continue;
                }
                entry.velocity -= step;
            } else {
                if alpha <= entry.strength {
                    entry.velocity = 0.0;
                    continue;
                }
                entry.velocity += step;
            }
            entry.strength = (entry.strength + entry.velocity).max(0.0).min(alpha);
        }
    }

    /// The settled state for `collected`: updated, then limited until no
    /// fade moves (a still view's picture).
    pub fn settle(&mut self, collected: &[Halo2ShadowCandidate]) {
        self.update(collected);
        for _ in 0..SETTLE_FRAMES {
            let before = self.clone();
            self.limit();
            if *self == before {
                break;
            }
        }
    }

    /// Each tracked key's drawn alpha.
    pub fn strengths(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.entries.iter().map(|e| (e.candidate.key, e.strength))
    }

    /// Whether a fade is under way (a live view keeps drawing).
    pub fn fading(&self) -> bool {
        self.entries.iter().any(|e| e.velocity != 0.0)
    }
}

/// The tracker frames between level times `from` and `to` (seconds) at
/// [`HALO2_SHADOW_TRACKER_RATE`]: whole frames crossed, none going back.
pub fn halo2_shadow_tracker_frames(from: f32, to: f32) -> usize {
    let frame = |t: f32| (t.max(0.0) * HALO2_SHADOW_TRACKER_RATE).floor() as i64;
    (frame(to) - frame(from)).max(0) as usize
}

/// The vertex constants the two shadow vertex shaders read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2ShadowConstants {
    /// The apex, w 1.
    pub c31: [f32; 4],
    /// The map's u and v rows (w 0).
    pub c33: [f32; 4],
    pub c34: [f32; 4],
    /// The forward row (its w unread by the vertex shaders).
    pub c35: [f32; 4],
    /// The generation's depth: `(d/cutoff, −apex back/cutoff)`.
    pub c40: [f32; 4],
    /// `(−d, 0)`: the facing term.
    pub c41: [f32; 4],
    /// The near-fade mask's u and v rows.
    pub c44: [f32; 4],
    pub c45: [f32; 4],
}

impl Halo2ShadowConstants {
    /// In the order the stages' `u_shadow` array holds them.
    pub fn rows(&self) -> [[f32; 4]; 8] {
        [self.c31, self.c33, self.c34, self.c35, self.c40, self.c41, self.c44, self.c45]
    }
}

/// One caster's fake light (module doc, step 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo2LightmapShadow {
    /// The object's bounding-sphere centre (the light state's position).
    pub center: [f32; 3],
    /// Forward (the shadow direction, normalised), up and left
    /// (`cross(forward, up)`, the geometry's +28).
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub left: [f32; 3],
    /// r and R (`0x6BB2F0`).
    pub radius: f32,
    pub lateral_radius: f32,
    /// The definition's +32, +44 and +48 for this caster.
    pub near_width: f32,
    pub falloff: f32,
    pub cutoff: f32,
    /// `tan(fov/2)` (the geometry's +76; × height scale 1 its +80).
    pub tan_half: f32,
    /// How far the apex sits behind the centre (the geometry's +40), and
    /// the apex (+44).
    pub apex_back: f32,
    pub apex: [f32; 3],
}

impl Halo2LightmapShadow {
    /// The light of a caster at `center` with radii `radius` (r) and
    /// `lateral` (R), down `direction`; `None` for no direction.
    pub fn new(center: [f32; 3], radius: f32, lateral: f32, direction: [f32; 3]) -> Option<Self> {
        let forward = unit_above(direction, 1e-6)?;
        let (r, lateral) = (radius.max(MIN_RADIUS), lateral.max(MIN_RADIUS));
        let m = forward[0].abs().max(forward[1].abs()) + EXTENT_LEAD * r;
        let falloff = m - r;
        let cutoff = EXTENT_TAIL * r + m - r;
        let near_width = lateral * 2.0;
        let k = if forward[1].abs() >= 0.9 { [-1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let up = unit_above(cross(forward, k), 1e-6)?;
        let left = cross(forward, up);
        let tan_half = (FAKE_LIGHT_FIELD_OF_VIEW * 0.5).tan();
        let apex_back = (near_width / tan_half) * 0.5;
        let apex = plus(center, scaled(forward, -apex_back));
        Some(Self { center, forward, up, left, radius: r, lateral_radius: lateral, near_width, falloff, cutoff, tan_half, apex_back, apex })
    }

    /// The constants (module doc, step 3), falloff geometry 1: `v128 =
    /// −1/(cutoff − falloff)`.
    pub fn constants(&self) -> Halo2ShadowConstants {
        let (f, l) = (self.forward, self.left);
        let v128 = -1.0 / (self.cutoff - self.falloff);
        let half = v128 * 0.5;
        let row = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        // c33 = (L·(−1/tan) + f)·v128/2; c34 = ((f × L)·(−1/(tan·hs)) + f)·v128/2.
        let along_u = plus(scaled(l, -1.0 / self.tan_half), f);
        let fl = cross(f, l);
        let along_v = plus(scaled(fl, -1.0 / self.tan_half), f);
        let c35 = row(scaled(f, v128), (self.apex_back + self.falloff) * v128);
        let inverse_cutoff = 1.0 / self.cutoff;
        let s = if self.cutoff > self.falloff { 1.0 / (self.cutoff - self.falloff) } else { 1000.0 };
        let near = plus(self.center, scaled(f, 0.01));
        let start = plus(self.center, scaled(f, self.falloff));
        Halo2ShadowConstants {
            c31: row(self.apex, 1.0),
            c33: row(scaled(along_u, half), 0.0),
            c34: row(scaled(along_v, half), 0.0),
            c35,
            c40: row(scaled(f, inverse_cutoff), -self.apex_back * inverse_cutoff),
            c41: row(scaled(f, -1.0), 0.0),
            c44: row(scaled(f, -100.0), -100.0 * dot(near, scaled(f, -1.0))),
            c45: row(scaled(f, s), -s * dot(start, f)),
        }
    }

    /// Where world point `p` falls in the map, as both shaders compute it
    /// (`(dot(D, c33), dot(D, c34)) / dot(D, c35)`, D = apex − p).
    pub fn map_coordinates(&self, p: [f32; 3]) -> [f32; 2] {
        let c = self.constants();
        let d: [f32; 3] = std::array::from_fn(|k| self.apex[k] - p[k]);
        let w = dot(d, [c.c35[0], c.c35[1], c.c35[2]]);
        [dot(d, [c.c33[0], c.c33[1], c.c33[2]]) / w, dot(d, [c.c34[0], c.c34[1], c.c34[2]]) / w]
    }

    /// The near-fade mask's coordinates at `p` (`oT1`): `1 − 100·t` and
    /// `(t − falloff)/(cutoff − falloff)`, t the distance past the centre.
    pub fn fade_coordinates(&self, p: [f32; 3]) -> [f32; 2] {
        let c = self.constants();
        let q = [p[0], p[1], p[2], 1.0];
        let dot4 = |a: [f32; 4]| a[0] * q[0] + a[1] * q[1] + a[2] * q[2] + a[3] * q[3];
        [dot4(c.c44), dot4(c.c45)]
    }

    /// The shadow's visibility box (`0x6BA7F0`, `sub_4214D0` over the light's
    /// frame): from the centre along forward to `cutoff`, ±`near width`/2
    /// across and up. Origin, axes (forward, left, up), lower and upper.
    pub fn volume(&self) -> ([f32; 3], [[f32; 3]; 3], [f32; 3], [f32; 3]) {
        let h = self.near_width * 0.5;
        (self.center, [self.forward, self.left, self.up], [0.0, -h, -h], [self.cutoff, h, h])
    }

    /// The box's eight corners.
    pub fn volume_corners(&self) -> [[f32; 3]; 8] {
        let (origin, axes, lower, upper) = self.volume();
        std::array::from_fn(|i| {
            let pick = |k: usize| if (i >> k) & 1 == 0 { lower[k] } else { upper[k] };
            let mut p = origin;
            for (k, axis) in axes.iter().enumerate() {
                p = plus(p, scaled(*axis, pick(k)));
            }
            p
        })
    }
}

/// The 4-tap blur's kernel for pass `pass` (0 or 1) over a `side`² target
/// (`rasterizer_blur_target` M `0x938F30`, mode 1): taps at `(∓½, ∓½)·s/side`
/// in the game's order, colour weight 0.25, alpha weight
/// [`HALO2_SHADOW_BLUR_ALPHA`].
pub fn halo2_shadow_blur_kernel(pass: usize, side: u32) -> [[f32; 4]; 4] {
    let step = HALO2_SHADOW_BLUR_STEPS[pass.min(1)];
    let h = 0.5 * step / side.max(1) as f32;
    let a = HALO2_SHADOW_BLUR_ALPHA;
    [[-h, -h, 0.25, a], [h, -h, 0.25, a], [h, h, 0.25, a], [-h, h, 0.25, a]]
}

/// The horizontal field of view the LOD distance is scaled against
/// (`field_of_view_scale = horizontal fov / default`, Ares `observer.cpp`
/// 2380) `[inferred: 70°, the units' default camera field of view]`.
pub const DEFAULT_HORIZONTAL_FIELD_OF_VIEW: f32 = 70.0 * std::f32::consts::PI / 180.0;

/// One placed caster as the engine chooses it: what the view's collect and
/// the tracker read. A renderer pairs it with its own draws.
#[derive(Debug, Clone)]
pub struct Halo2ShadowCaster {
    /// Its `Level::objects` index and its drawn instance.
    pub object: usize,
    pub instance: u32,
    pub light: Halo2LightmapShadow,
    pub casting: Halo2ShadowCasting,
    /// Its bounding radius and its record's shadow opacity.
    pub radius: f32,
    pub opacity: f32,
}

/// The view's field-of-view scale (Ares' `observer_result.field_of_view_scale`
/// `[inferred: Halo 2's default field of view]`): the view's horizontal field
/// of view over [`DEFAULT_HORIZONTAL_FIELD_OF_VIEW`].
pub fn field_of_view_scale(view: &crate::render::render_view::View) -> f32 {
    let p = view.projection[0][0];
    if p > 0.0 { 2.0 * (1.0 / p).atan() / DEFAULT_HORIZONTAL_FIELD_OF_VIEW } else { 1.0 }
}

/// The view's collect (`render_lightmap_shadows_collect` M `0x6B8BA0`):
/// each caster the view sees (its instance in `visible` when given, else
/// its sphere in the frustum) whose shadow fade is above 0, keyed by its
/// caster index, its alpha the fade and its size the tracker's key.
pub fn caster_candidates<C: std::borrow::Borrow<Halo2ShadowCaster>>(
    casters: &[C],
    view: &crate::render::render_view::View,
    visible: Option<&std::collections::HashSet<u32>>,
) -> Vec<Halo2ShadowCandidate> {
    let planes = view.frustum();
    let scale = field_of_view_scale(view);
    let mut out = Vec::new();
    for (k, caster) in casters.iter().enumerate() {
        let caster = caster.borrow();
        let c = caster.light.center;
        let seen = match visible {
            Some(visible) => visible.contains(&caster.instance),
            None => !planes.iter().any(|p| p[0] * c[0] + p[1] * c[1] + p[2] * c[2] - p[3] > caster.radius),
        };
        if !seen {
            continue;
        }
        let d: [f32; 3] = std::array::from_fn(|i| c[i] - view.position[i]);
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let fade = halo2_shadow_fade(&caster.casting, caster.radius, distance * scale);
        if fade <= 0.0 {
            continue;
        }
        // The tracker's key (`sub_6A92D0`): the size over the view depth.
        let size = halo2_shadow_projected_size(caster.radius, d[0] * view.forward[0] + d[1] * view.forward[1] + d[2] * view.forward[2]);
        out.push(Halo2ShadowCandidate { key: k, alpha: fade, size });
    }
    out
}

/// Each caster's drawn alpha (`render_lightmap_shadow_object` M
/// `0x6BA7F0`): its fade this frame (`collected`) × the tracker's strength
/// × its record's opacity, 0 at or below the 0.09 cut. The fade counts
/// twice for a caster that joined faded (its strength starts at its fade),
/// as in the game.
pub fn tracked_alphas<C: std::borrow::Borrow<Halo2ShadowCaster>>(
    casters: &[C],
    collected: &[Halo2ShadowCandidate],
    tracker: &Halo2ShadowTracker,
) -> Vec<f32> {
    let mut out = vec![0.0; casters.len()];
    for (k, strength) in tracker.strengths() {
        let (Some(caster), Some(fade)) = (casters.get(k), collected.iter().find(|c| c.key == k).map(|c| c.alpha)) else { continue };
        out[k] = halo2_lightmap_shadow_alpha(fade * strength, caster.borrow().opacity).unwrap_or(0.0);
    }
    out
}

/// Each caster's settled alpha from `view` (a still; 0 casts nothing).
pub fn caster_alphas<C: std::borrow::Borrow<Halo2ShadowCaster>>(casters: &[C], view: &crate::render::render_view::View) -> Vec<f32> {
    let mut tracker = Halo2ShadowTracker::default();
    let collected = caster_candidates(casters, view, None);
    tracker.settle(&collected);
    tracked_alphas(casters, &collected, &tracker)
}

#[cfg(test)]
mod caster_tests {
    use super::*;
    use crate::camera::flying_camera::FlyingCamera;

    fn caster(center: [f32; 3]) -> Halo2ShadowCaster {
        Halo2ShadowCaster {
            object: 0,
            instance: 0,
            light: Halo2LightmapShadow::new(center, 0.5, 0.5, [0.0, 0.0, -1.0]).unwrap(),
            casting: Halo2ShadowCasting { shadow_fade_distance: 5, ..Halo2ShadowCasting::default() },
            radius: 0.5,
            opacity: 1.0,
        }
    }

    /// A caster in front of the camera casts at full strength; one behind it
    /// does not (the control); only the four largest of six cast.
    #[test]
    fn casters_in_view_cast() {
        let view = FlyingCamera::default().view([640, 360]);
        let ahead: [f32; 3] = std::array::from_fn(|k| view.position[k] + view.forward[k] * 5.0);
        let behind: [f32; 3] = std::array::from_fn(|k| view.position[k] - view.forward[k] * 5.0);
        let alphas = caster_alphas(&[caster(ahead), caster(behind)], &view);
        assert!((alphas[0] - 1.0).abs() < 1e-6, "{alphas:?}");
        assert_eq!(alphas[1], 0.0, "the control: behind the eye");
        let six: Vec<Halo2ShadowCaster> = (1..=6).map(|k| caster(std::array::from_fn(|i| view.position[i] + view.forward[i] * (2.0 + k as f32)))).collect();
        let alphas = caster_alphas(&six, &view);
        assert_eq!(alphas.iter().filter(|a| **a > 0.0).count(), 4);
        assert_eq!(alphas[4], 0.0, "the farther two fade out");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32, tolerance: f32) -> bool {
        (a - b).abs() <= tolerance
    }

    /// Straight down: the centre maps to the middle of the map, a point R
    /// across to an edge, and the map is near-orthographic (a point a radius
    /// lower lands where the centre's column does). The control: a point
    /// past the edge falls outside 0..1.
    #[test]
    fn the_centre_maps_to_the_middle_and_r_to_an_edge() {
        let s = Halo2LightmapShadow::new([10.0, 5.0, 2.0], 0.5, 0.5, [0.0, 0.0, -2.0]).expect("a light");
        assert_eq!(s.forward, [0.0, 0.0, -1.0]);
        let [u, v] = s.map_coordinates(s.center);
        assert!(near(u, 0.5, 1e-4) && near(v, 0.5, 1e-4), "{u} {v}");
        let across = plus(s.center, scaled(s.left, 0.5));
        let edge = s.map_coordinates(across);
        assert!(near(edge[0], 0.0, 1e-3) && near(edge[1], 0.5, 1e-3), "{edge:?}");
        let up_edge = s.map_coordinates(plus(s.center, scaled(s.up, 0.5)));
        assert!(near(up_edge[1], 1.0, 1e-3) || near(up_edge[1], 0.0, 1e-3), "{up_edge:?}");
        let below = s.map_coordinates([10.0, 5.0, 1.5]);
        assert!(near(below[0], 0.5, 1e-4) && near(below[1], 0.5, 1e-4));
        let past = s.map_coordinates(plus(s.center, scaled(s.left, 0.75)));
        assert!(past[0] < 0.0, "the control: past R is off the map ({past:?})");
    }

    /// The extents: falloff m + r, cutoff m + 2r, near width 2R; the apex
    /// sits `near width / (2 tan(fov/2))` back.
    #[test]
    fn the_light_takes_the_casters_extents() {
        let s = Halo2LightmapShadow::new([0.0; 3], 0.4, 0.6, [0.6, 0.0, -0.8]).unwrap();
        assert!(near(s.falloff, 0.6 + 0.4, 1e-6) && near(s.cutoff, 0.6 + 0.8, 1e-6) && near(s.near_width, 1.2, 1e-6));
        assert!(near(s.apex_back * s.tan_half * 2.0, 1.2, 1e-4));
        assert!(near(dot(s.forward, s.up), 0.0, 1e-6) && near(dot(s.up, s.up), 1.0, 1e-5));
        // Facing up the y axis picks the other reference.
        let y = Halo2LightmapShadow::new([0.0; 3], 0.4, 0.4, [0.0, 1.0, 0.0]).unwrap();
        assert!(near(dot(y.up, y.up), 1.0, 1e-5));
        assert!(Halo2LightmapShadow::new([0.0; 3], 0.4, 0.4, [0.0; 3]).is_none(), "the control: no direction, no light");
    }

    /// The near-fade mask: above the centre u is past 1, from 0.01 below it
    /// 0; v runs 0..1 from falloff to cutoff.
    #[test]
    fn the_fade_coordinates_mask_above_and_past_the_cutoff() {
        let s = Halo2LightmapShadow::new([0.0; 3], 0.5, 0.5, [0.0, 0.0, -1.0]).unwrap();
        assert!(s.fade_coordinates([0.0, 0.0, 0.1])[0] > 1.0);
        assert!(near(s.fade_coordinates([0.0, 0.0, -0.01])[0], 0.0, 1e-4));
        assert!(near(s.fade_coordinates([0.0, 0.0, -s.falloff])[1], 0.0, 1e-4));
        assert!(near(s.fade_coordinates([0.0, 0.0, -s.cutoff])[1], 1.0, 1e-4));
    }

    /// The fade: none for `fade never`, 1 inside the cutoff, linear over 7
    /// radii, cut at 0.095.
    #[test]
    fn the_shadow_fades_past_its_detail_cutoff() {
        let casting = Halo2ShadowCasting { shadow_fade_distance: 0, reduce: [10.0, 8.0, 6.0, 4.0, 2.0], ..Halo2ShadowCasting::default() };
        // Super high: L5 (index 4) = 2.
        assert_eq!(halo2_shadow_fade(&casting, 1.0, 1.5), 1.0);
        assert!(near(halo2_shadow_fade(&casting, 1.0, 2.0 + 3.5), 0.5, 1.0 / 255.0));
        assert_eq!(halo2_shadow_fade(&casting, 1.0, 2.0 + 6.5), 0.0, "0.07 is under the cut");
        let never = Halo2ShadowCasting { shadow_fade_distance: 5, ..casting };
        assert_eq!(halo2_shadow_fade(&never, 1.0, 500.0), 1.0);
        let low = Halo2ShadowCasting { shadow_fade_distance: 3, ..casting };
        assert_eq!(halo2_shadow_fade(&low, 1.0, 7.9), 1.0, "low fades from L2 = 8");
    }

    #[test]
    fn modes_and_strengths() {
        assert!(LightmapShadowMode::Default.casts(true, false) && !LightmapShadowMode::Default.casts(false, false));
        assert!(LightmapShadowMode::Always.casts(false, false) && !LightmapShadowMode::Always.casts(false, true));
        assert!(!LightmapShadowMode::Never.casts(true, false));
        assert_eq!(halo2_shadow_strengths(&[1.0, 5.0, 3.0, 2.0, 4.0, 0.5]), vec![0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
        assert_eq!(halo2_lightmap_shadow_alpha(1.0, 0.05), None);
        assert_eq!(halo2_lightmap_shadow_alpha(0.5, 0.5), Some(0.25));
        let k = halo2_shadow_blur_kernel(1, 256);
        assert!(near(k[2][0], 0.75 / 256.0, 1e-9) && k[0][2] == 0.25 && k[0][3] == 0.5);
    }

    /// A killed biped casts for two seconds after it last moved, fades over
    /// the third, then casts nothing; at rest a dead biped does not cast.
    /// The controls: a live biped and a dead vehicle (the rule is bipeds'
    /// only) still cast at rest.
    /// The ordering key divides by the view depth (floored at 0.1), not the
    /// distance: a caster off to the side at the same distance ranks larger
    /// (the control: on the axis, depth and distance agree).
    #[test]
    fn the_ordering_key_is_the_view_depth() {
        assert_eq!(halo2_shadow_projected_size(0.5, 5.0), 0.1);
        assert_eq!(halo2_shadow_projected_size(0.5, -5.0), 0.1);
        assert_eq!(halo2_shadow_projected_size(0.5, 0.0), 5.0);
        // Distance 5 both, one ahead (depth 5), one 60° off (depth 2.5).
        assert!(halo2_shadow_projected_size(0.5, 2.5) > halo2_shadow_projected_size(0.5, 5.0));
    }

    fn candidates(sizes: &[f32]) -> Vec<Halo2ShadowCandidate> {
        sizes.iter().enumerate().map(|(key, &size)| Halo2ShadowCandidate { key, alpha: 1.0, size }).collect()
    }

    fn strength_of(t: &Halo2ShadowTracker, key: usize) -> Option<f32> {
        t.strengths().find(|&(k, _)| k == key).map(|(_, s)| s)
    }

    /// The tracker: five casters join at full strength; the fifth largest
    /// fades out with a growing speed (1 − 0.005·n(n+1)/2: 0.895 after 6
    /// frames, gone in 20) while the four stay at 1; settled, it matches
    /// [`halo2_shadow_strengths`]. Ranked back in, it fades in alike (0.015
    /// after 2 frames, full by the 20th) while the newly fifth fades out. A
    /// caster no longer collected is dropped at once and a new one joins
    /// at full. The control: with four casters nothing fades.
    #[test]
    fn the_tracker_fades_casters_past_four() {
        let mut t = Halo2ShadowTracker::default();
        let five = candidates(&[5.0, 4.0, 3.0, 2.0, 1.0]);
        t.update(&five);
        assert!((0..5).all(|k| strength_of(&t, k) == Some(1.0)), "new casters join at full");
        for _ in 0..6 {
            t.limit();
        }
        assert!(near(strength_of(&t, 4).unwrap(), 1.0 - 0.005 * 21.0, 1e-5), "{:?}", strength_of(&t, 4));
        assert!((0..4).all(|k| strength_of(&t, k) == Some(1.0)));
        assert!(t.fading());
        for _ in 0..14 {
            t.limit();
        }
        assert_eq!(strength_of(&t, 4), Some(0.0), "gone after 20 frames");
        // Its fade speed is still −0.1: `render_shadow_tracker_limit`
        // (`0x6DF410`) zeroes a ranked-out caster's speed only on the next
        // frame at strength 0, and the top-four branch adds 0.005 to the
        // speed it finds (`+20 += 0.005`, zeroed only at its alpha). One
        // more frame clears it, so the fade back in starts from rest.
        t.limit();
        assert_eq!(strength_of(&t, 4), Some(0.0));
        assert!(!t.fading(), "the faded caster's speed is cleared");
        let mut settled = Halo2ShadowTracker::default();
        settled.settle(&five);
        let want = halo2_shadow_strengths(&[5.0, 4.0, 3.0, 2.0, 1.0]);
        assert!((0..5).all(|k| strength_of(&settled, k) == Some(want[k])));
        assert!(!settled.fading());
        // Caster 4 now the largest: it fades in, caster 3 fades out.
        let swapped = candidates(&[5.0, 4.0, 3.0, 2.0, 6.0]);
        t.update(&swapped);
        t.limit();
        t.limit();
        assert!(near(strength_of(&t, 4).unwrap(), 0.015, 1e-6), "{:?}", strength_of(&t, 4));
        assert!(near(strength_of(&t, 3).unwrap(), 0.985, 1e-6));
        for _ in 0..18 {
            t.limit();
        }
        assert_eq!(strength_of(&t, 4), Some(1.0));
        assert_eq!(strength_of(&t, 3), Some(0.0));
        // Dropped at once; a new one at full.
        t.update(&[swapped[0], swapped[1], Halo2ShadowCandidate { key: 9, alpha: 0.8, size: 0.5 }]);
        assert_eq!(strength_of(&t, 4), None);
        assert_eq!(strength_of(&t, 9), Some(0.8));
        // The control: four casters, nothing fades.
        let mut four = Halo2ShadowTracker::default();
        four.update(&candidates(&[4.0, 3.0, 2.0, 1.0]));
        for _ in 0..30 {
            four.limit();
        }
        assert!((0..4).all(|k| strength_of(&four, k) == Some(1.0)));
        assert!(!four.fading());
        // 0.1 s at the tracker's rate (MCC's 60 ticks a second: six frames).
        assert_eq!(halo2_shadow_tracker_frames(0.0, 0.1), (0.1 * HALO2_SHADOW_TRACKER_RATE).floor() as usize);
        assert_eq!(halo2_shadow_tracker_frames(0.0, 0.1), 6);
        assert_eq!(halo2_shadow_tracker_frames(0.1, 0.1), 0);
        assert_eq!(halo2_shadow_tracker_frames(0.5, 0.1), 0, "never back");
    }

    #[test]
    fn a_dead_biped_at_rest_casts_nothing() {
        assert_eq!(halo2_dead_biped_shadow_alpha(0.0), 1.0);
        assert_eq!(halo2_dead_biped_shadow_alpha(2.0), 1.0);
        assert!(near(halo2_dead_biped_shadow_alpha(2.5), 0.5, 1e-6));
        assert_eq!(halo2_dead_biped_shadow_alpha(3.0), 0.0);
        assert_eq!(halo2_dead_biped_shadow_alpha(f32::INFINITY), 0.0);
        assert!(!halo2_casts_at_rest(LightmapShadowMode::Default, Some(u32::from_be_bytes(*b"bipd")), false, true));
        assert!(!halo2_casts_at_rest(LightmapShadowMode::Always, Some(u32::from_be_bytes(*b"bipd")), false, true));
        assert!(halo2_casts_at_rest(LightmapShadowMode::Default, Some(u32::from_be_bytes(*b"bipd")), false, false), "the control: a live biped casts");
        assert!(halo2_casts_at_rest(LightmapShadowMode::Default, Some(u32::from_be_bytes(*b"vehi")), false, true), "the control: a dead vehicle casts");
        assert!(!halo2_casts_at_rest(LightmapShadowMode::Default, Some(u32::from_be_bytes(*b"bipd")), true, false), "a child never casts its own");
    }
}
