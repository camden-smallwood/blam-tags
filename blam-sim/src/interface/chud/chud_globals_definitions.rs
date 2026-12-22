//! The HUD globals (`chud_globals_definition`): each screen mode's virtual
//! screen, safe frame and bend, the skins' colours, and the shaders widgets
//! draw with. Halo 2 and CE have no such tag: their screens are flat
//! ([`HudGlobals::flat`]).

use blam_tags_definitions::runtime::TagStructDecode;
use blam_tags_definitions::game::game_globals::GameGlobalsPlayerControl;
use blam_tags_definitions::interface::chud::chud_globals_definitions::{
    ChudCurvatureInfo, ChudGlobalsDefinitionStructDefinition,
    ChudGlobalsDefinitionStructDefinitionMotionSensorFlags as MotionSensorFlags, ChudSkinInfo,
};
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint2d, RealVector2d, RealVector3d};

use super::chud_definitions::{Render, ScreenMode, ScreenModes};
use super::{argb_parts, named, real_argb_parts};
use crate::tag_files::decode_block;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// Where the HUD globals sit in every kit that has them.
pub const GLOBALS_PATH: &str = "ui\\chud\\globals";

/// One `curvature infos` element: the virtual screen, safe frame and bend
/// for the screen modes it covers.
#[derive(Debug, Clone, PartialEq)]
pub struct Curvature {
    pub modes: ScreenModes,
    /// TL, CL, BL, TM, CM, BM, TR, CR, BR: where the corners, edge midpoints
    /// and centre of the HUD land, -1 to 1.
    pub points: [RealPoint2d; 9],
    pub virtual_size: RealVector2d,
    /// `global safe frame horiz.` and `vert.`: the share of the screen the
    /// HUD may use.
    pub safe_frame: RealVector2d,
    /// `safe frame horizontal ding` and `vertical ding`, as shares of the
    /// player's window: the tags give them in virtual pixels (Reach's
    /// halfscreen dings 5 of its 1152 across and 19 of its 400 down), as
    /// measured on a capture of the game's split screen.
    pub ding: RealVector2d,
    /// How many players' windows split the screen across and down: one by
    /// one in fullscreen, one by two in halfscreen, two by two in
    /// quarterscreen. The layout shows the first (top, or top left).
    pub split: RealVector2d,
    /// Where the motion sensor's anchor sits, in virtual pixels.
    pub sensor_origin: RealPoint2d,
    /// How much the 3D motion sensor's tilt squashes what hangs from it
    /// toward its origin, down the screen: the cosine of the globals' `3d
    /// motion tracker tilt` when they `use 3d motion sensor`, else 1.
    pub sensor_squash: f32,
    /// How far the crosshair anchor sits from the centre, in virtual
    /// pixels: nothing centred, or the globals' crosshair location
    /// lowered.
    pub crosshair: RealVector2d,
    /// Halo 3's bend, which its shaders take as it is; [`Self::points`]
    /// then follow it at the nine points.
    pub sphere: Option<Sphere>,
    /// Halo 3's skin's `grenade anchor offset`: how far apart its four
    /// grenade anchors sit along the top left (a best guess; Reach places
    /// its grenades itself).
    pub grenade_spacing: f32,
    /// The share of the screen kept back on each axis for a television's
    /// title-safe area: a tenth, except Halo 2's, which insets its anchors
    /// instead.
    pub title_safe: f32,
    /// How far in from the virtual screen's edges its edge and corner
    /// anchors sit: Halo 2's 48 units, else none.
    pub anchor_inset: RealVector2d,
    /// The curvature info's `state message v. offset`, `bottom state v.
    /// offset`, `bottom primary v. offset` and `message anchor v. offset`:
    /// how far down the virtual screen (shares of its height) the side
    /// state messages, the two bottom-message anchors and messaging sit.
    /// Halo 3 and ODST only.
    pub message_downs: Option<[f32; 4]>,
    /// The curvature info's `message anchor h. offset`: how far across
    /// messaging sits (Halo 3's 0, ODST's 1, the right edge).
    pub message_across: Option<f32>,
    /// ODST's `pda message horizontal offset` and `vertical offset`, as
    /// shares of the virtual screen: where its pda message and center2
    /// anchors sit. Only ODST's globals have them, and its layout follows
    /// its own rules where they're set (measured in Tag Test, 18 Dec 2026).
    pub pda: Option<RealPoint2d>,
    /// Reach's `fireteam state h. offset` and `v. offset`: where its
    /// fireteam state message anchor sits, as shares of the virtual screen.
    pub fireteam: Option<RealPoint2d>,
    /// The HUD globals' own spacings for the backpack, scoreboard and
    /// metagame anchors (Halo 3, ODST and Reach).
    pub spacing: Option<GlobalsSpacing>,
}

/// Where the HUD globals hang the anchors the game moves with the player:
/// in virtual pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalsSpacing {
    /// The skin's `backpack_equipment v.offset` with one weapon held: how
    /// far below the top the backpack weapon and equipment sit.
    pub backpack: f32,
    /// The skin's `scoreboard spacing size`: the enemy's score above the
    /// friendly one.
    pub scoreboard: f32,
    /// `metagame s.b. primary height` and `other height`: the metagame bar
    /// above the first player, and each player below the one before.
    pub metagame: [f32; 2],
}

/// Halo 3's curvature: the virtual screen laid on a sphere between four
/// corner directions and seen in perspective from `project`'s offset, as
/// its shaders' `chud_transform` bends it. The globals give it as `source
/// fov y` (the screen's height, as an angle), `source aspect` (how much
/// wider than the virtual screen's shape it spans) and `dest offset z`
/// (where it is seen from, toward the sphere from its centre).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Top left, top right, bottom right, bottom left: `chud_basis_0` to
    /// `_3`.
    pub basis: [RealVector3d; 4],
    /// `chud_project_scale_and_offset`: x and y scale, z offset, and how
    /// far a widget's own depth pushes it (none).
    pub project: [f32; 4],
}

impl Sphere {
    pub fn of(fov_y: f32, source_aspect: f32, offset_z: f32, virtual_size: RealVector2d) -> Self {
        let tan_y = (fov_y * 0.5).tan();
        let tan_x = tan_y * source_aspect * virtual_size.i / virtual_size.j.max(1.0);
        let corner = |x: f32, y: f32| RealVector3d { i: x * tan_x, j: y * tan_y, k: 1.0 }.normalized();
        let basis = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
        // Scaled so the corners land on the safe area's corners.
        let RealVector3d { i, j, k } = basis[2];
        let depth = offset_z + k;
        Self { basis, project: [depth / i.max(1e-6), depth / j.max(1e-6), offset_z, 0.0] }
    }

    /// Where it takes the virtual screen's point at `at` (0 to 1 from its
    /// top left), -1 to 1 across the safe area: `chud_transform`.
    pub fn bend(&self, at: RealPoint2d) -> RealPoint2d {
        let [top_left, top_right, bottom_right, bottom_left] = self.basis;
        let top = along_great_circle(top_left, top_right, at.x);
        let bottom = along_great_circle(bottom_left, bottom_right, at.x);
        let seen = along_great_circle(top, bottom, at.y).normalized();
        let depth = 1.0 / (self.project[2] + seen.k).max(1e-5);
        RealPoint2d { x: seen.i * self.project[0] * depth, y: seen.j * self.project[1] * depth }
    }

    /// Its bend at the corners, edge middles and centre, as Reach's nine
    /// curvature points.
    fn points(&self) -> [RealPoint2d; 9] {
        std::array::from_fn(|index| self.bend(RealPoint2d { x: (index / 3) as f32 * 0.5, y: (index % 3) as f32 * 0.5 }))
    }
}

/// `t` of the way from `a` to `b` round the great circle through both, as
/// the shaders' `normals_interpolate` turns it.
fn along_great_circle(a: RealVector3d, b: RealVector3d, t: f32) -> RealVector3d {
    let cosine = (a.dot(b) / (a.length_squared() * b.length_squared()).sqrt().max(1e-12)).clamp(-1.0, 1.0);
    let angle = cosine.acos() * t;
    let axis = a.cross(b).normalized();
    if angle.abs() < 1e-9 || axis.length_squared() < 0.5 {
        return a;
    }
    let (sine, cosine) = angle.sin_cos();
    a * cosine + axis * (a.dot(axis) * (1.0 - cosine)) + axis.cross(a) * sine
}

impl Curvature {
    /// A flat 1280 by 720 screen, for globals without one.
    pub fn flat() -> Self {
        Self {
            modes: ScreenModes::NONE,
            points: std::array::from_fn(|index| RealPoint2d { x: (index / 3) as f32 - 1.0, y: (index % 3) as f32 - 1.0 }),
            virtual_size: RealVector2d { i: 1280.0, j: 720.0 },
            safe_frame: RealVector2d::ONE,
            ding: RealVector2d::ZERO,
            split: RealVector2d::ONE,
            // Reach's, bottom left of its widescreen.
            sensor_origin: RealPoint2d { x: 88.0, y: 656.0 },
            sensor_squash: 1.0,
            crosshair: RealVector2d::ZERO,
            sphere: None,
            grenade_spacing: 0.0,
            title_safe: 0.1,
            anchor_inset: RealVector2d::ZERO,
            message_downs: None,
            message_across: None,
            pda: None,
            fireteam: None,
            spacing: None,
        }
    }
}

/// The parts of `chud_globals_definition` a HUD is laid out and drawn by.
#[derive(Debug, Clone, Default)]
pub struct HudGlobals {
    /// Each shader type's source file (`chud_meter`), from the pixel
    /// shader its `shaders` element names.
    pub shader_files: Vec<Option<String>>,
    /// How many skins the globals have.
    pub skins: usize,
    /// The skin's curvature infos.
    pub curvatures: Vec<Curvature>,
    /// The skin's colours, by the colour output that names each
    /// (`"crosshair normal"`).
    pub colors: Vec<(&'static str, [f32; 4])>,
    /// The skin's HUD messages (`chud text`), the strings text
    /// widgets name.
    pub text: Option<String>,
    /// `globals`' player control `crosshair location`, -1 to 1 from the
    /// screen's middle: where the game draws a lowered crosshair.
    pub crosshair_location: RealVector2d,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct HudSkin(pub usize);

impl Curvature {
    /// In split screen the game scales the HUD evenly, by the safe area's
    /// height over the virtual height, and hangs widgets from the window's
    /// own edges, so they keep their shape (a round crosshair stays round)
    /// in a window flatter or squarer than the virtual screen. Widening (or
    /// narrowing) the virtual screen to the safe area's shape does both:
    /// its edges stay on the window's, its middle in the middle. Fullscreen
    /// stretches as authored, which matches the game within a pixel.
    fn evened(mut self, mode: ScreenMode) -> Self {
        if self.split == RealVector2d::ONE || self.virtual_size.j <= 0.0 {
            return self;
        }
        let area = super::chud_layout::safe_area(RealVector2d { i: mode.aspect(), j: 1.0 }, &self);
        let (width, height) = (area.x1 - area.x0, area.y1 - area.y0);
        if width > 0.0 && height > 0.0 {
            self.virtual_size.i = (self.virtual_size.j * width / height).round();
        }
        self
    }
}

impl HudGlobals {
    /// A game's with no HUD globals tag (Halo 2, CE): a flat screen in each
    /// mode, as many units high as `high` says and as wide as the mode's
    /// shape, finished by `finish`.
    pub fn flat(high: impl Fn(ScreenMode) -> f32, finish: impl Fn(Curvature) -> Curvature) -> Self {
        let curvatures = ScreenMode::ALL
            .into_iter()
            .map(|mode| {
                let high = high(mode);
                finish(Curvature {
                    modes: ScreenModes::of(&[mode]),
                    virtual_size: RealVector2d { i: (high * mode.aspect()).round(), j: high },
                    title_safe: 0.0,
                    ..Curvature::flat()
                })
            })
            .collect();
        Self { skins: 1, curvatures, ..Self::default() }
    }

    /// The curvature for `mode`: the first that covers it, else the first.
    pub fn curvature(&self, mode: ScreenMode) -> Curvature {
        self.curvatures
            .iter()
            .find(|curvature| curvature.modes.covers(mode))
            .or_else(|| self.curvatures.first())
            .cloned()
            .map_or_else(Curvature::flat, |curvature| Curvature { split: mode.split(), ..curvature })
            .evened(mode)
    }

    /// The shader file `render` draws with, of those the globals list: the
    /// one named for its shader type (`meter shield` is
    /// `chud_meter_shield`), or the type's own where they differ.
    pub fn shader_file(&self, render: &Render) -> Option<&str> {
        let listed = |named: &str| self.shader_files.iter().flatten().find(|file| *file == named).map(String::as_str);
        let name = render.shader_name.strip_suffix(" (don't use)").unwrap_or(&render.shader_name);
        listed(&format!("chud_{}", name.replace([' ', '-'], "_"))).or_else(|| {
            listed(match name {
                // Reach's: its globals list no `chud_really_simple`.
                "really simple" => "chud_cheap",
                "anti-alias" => "chud_simple",
                "d-dmg" => "chud_directional_damage",
                "ddamage apply" => "chud_directional_damage_apply",
                "navpoints" => "chud_navpoint",
                "distortion and blur" => "chud_turbulence",
                _ => return None,
            })
        })
    }

    /// The skin colour a colour output names, if the globals have one.
    pub fn color(&self, name: &str) -> Option<[f32; 4]> {
        self.colors.iter().find(|(output, _)| *output == name).map(|(_, color)| *color)
    }
}

/// The skin's colours, by the colour outputs that name them.
fn skin_colors(skin: &ChudSkinInfo, game: GameId) -> Vec<(&'static str, [f32; 4])> {
    if game == GameId::HaloReach {
        return [
            ("primary background", skin.primary_background_haloreach),
            ("secondary background", skin.secondary_background_haloreach),
            ("highlight", skin.highlight_background_haloreach),
            ("flash", skin.flash_background_haloreach),
            ("crosshair normal", skin.crosshair_normal_haloreach),
            ("crosshair enemy", skin.crosshair_enemy_haloreach),
            ("crosshair friendly", skin.crosshair_friendly_haloreach),
            ("navpt normal", skin.navpt_normal_haloreach),
            ("navpt ally", skin.navpt_ally),
            ("navpt neutral", skin.navpt_neutral_haloreach),
            ("navpt enemy", skin.navpt_enemy_haloreach),
            ("navpt dead", skin.navpt_dead_haloreach),
            ("navpt laser point open", skin.navpt_laser_point_unlocked),
            ("navpt laser point locked", skin.navpt_laser_point_locked),
            ("navpt text", skin.navpt_text),
            ("msg flash self", skin.msg_flash_self_haloreach),
            ("msg flash friend", skin.msg_flash_friend_haloreach),
            ("msg flash enemy", skin.msg_flash_enemy_haloreach),
            ("msg flash neutral", skin.msg_flash_neutral_haloreach),
            ("invincible shield", skin.invincible_shield_haloreach),
            ("player navpoint (firing)", skin.player_navpoint_firing_haloreach),
            ("player navpoint (taking damage)", skin.player_navpoint_taking_damage_haloreach),
            ("player navpoint (speaking)", skin.player_navpoint_speaking_haloreach),
            ("player navpoint (coop spawning)", skin.player_navpoint_coop_spawning),
            ("custom 0", skin.custom_0),
            ("custom 1", skin.custom_1),
            ("custom 2", skin.custom_2),
            ("neutral territory", skin.neutral_territory),
            ("fire team triangle (close)", skin.fire_team_triangle_close),
            ("fire team triangle (far)", skin.fire_team_triangle_far),
            ("fire team triangle border (close)", skin.fire_team_triangle_border_close),
            ("fire team triangle border (far)", skin.fire_team_triangle_border_far),
        ]
        .into_iter()
        .filter_map(|(name, color)| Some((name, real_argb_parts(color?))))
        .collect();
    }
    [
        ("primary background", skin.primary_background),
        ("secondary background", skin.secondary_background),
        ("highlight", skin.highlight_background),
        ("flash", skin.flash_background),
        ("crosshair normal", skin.crosshair_normal),
        ("crosshair enemy", skin.crosshair_enemy),
        ("crosshair friendly", skin.crosshair_friendly),
        ("blip (base)", skin.blip_base),
        ("blip (self)", skin.blip_self),
        ("blip (enemy)", skin.blip_enemy),
        ("blip (neutral)", skin.blip_neutral),
        ("blip (friend)", skin.blip_friend),
        ("blip (ping)", skin.blip_ping),
        ("blip (custom onscreen)", skin.blip_custom_onscreen),
        ("blip (custom offscreen)", skin.blip_custom_offscreen),
        ("navpt normal", skin.navpt_normal),
        ("navpt neutral", skin.navpt_neutral),
        ("navpt enemy", skin.navpt_enemy),
        ("navpt dead", skin.navpt_dead),
        ("msg flash self", skin.msg_flash_self),
        ("msg flash friend", skin.msg_flash_friend),
        ("msg flash enemy", skin.msg_flash_enemy),
        ("msg flash neutral", skin.msg_flash_neutral),
        ("invincible shield", skin.invincible_shield),
        ("player navpoint (standing by)", skin.player_navpoint_standing_by),
        ("player navpoint (firing)", skin.player_navpoint_firing),
        ("player navpoint (taking damage)", skin.player_navpoint_taking_damage),
        ("player navpoint (speaking)", skin.player_navpoint_speaking),
    ]
    .into_iter()
    .filter_map(|(name, color)| Some((name, argb_parts(color?))))
    .collect()
}

/// One `curvature infos` element, with what its skin and the globals add.
fn curvature(info: &ChudCurvatureInfo, game: GameId, sensor_squash: f32, spacing: GlobalsSpacing, grenade_spacing: f32) -> Curvature {
    let virtual_size = RealVector2d { i: info.virtual_width as f32, j: info.virtual_height as f32 };
    // Halo 3 bends by a sphere, the others by nine points.
    let sphere = info
        .source_fov_y
        .zip(info.source_aspect)
        .zip(info.dest_offset_z)
        .map(|((fov, aspect), offset)| Sphere::of(fov.0, aspect, offset, virtual_size));
    let mut points = sphere.as_ref().map_or_else(
        || {
            [
                info.curvature_point_tl_1_1,
                info.curvature_point_cl_1_0,
                info.curvature_point_bl_1_1,
                info.curvature_point_tm_0_1,
                info.curvature_point_cm_0_0,
                info.curvature_point_bm_0_1,
                info.curvature_point_tr_1_1,
                info.curvature_point_cr_1_0,
                info.curvature_point_br_1_1,
            ]
            .map(Option::unwrap_or_default)
        },
        Sphere::points,
    );
    if game == GameId::HaloReach {
        reach_curvature_postprocess(&mut points);
    }
    let share = |ding: f32, size: f32| if size > 0.0 { ding / size } else { 0.0 };
    Curvature {
        modes: ScreenModes::of_flags(&info.supported_res_flags),
        points,
        virtual_size,
        safe_frame: RealVector2d { i: info.global_safe_frame_fraction_horizontal, j: info.global_safe_frame_fraction_vertical },
        ding: RealVector2d {
            i: share(info.safe_frame_horizontal_ding, virtual_size.i),
            j: share(info.safe_frame_vertical_ding, virtual_size.j),
        },
        split: RealVector2d::ONE,
        sensor_origin: info.sensor_origin,
        sensor_squash,
        crosshair: RealVector2d::ZERO,
        sphere,
        title_safe: 0.1,
        anchor_inset: RealVector2d::ZERO,
        message_downs: Some([
            info.state_message_v_offset,
            info.bottom_state_v_offset,
            info.bottom_primary_v_offset,
            info.message_anchor_v_offset,
        ]),
        message_across: Some(info.message_anchor_h_offset),
        pda: info.pda_message_horizontal_offset.zip(info.pda_message_vertical_offset).map(|(x, y)| RealPoint2d { x, y }),
        fireteam: info.fireteam_state_h_offset.zip(info.fireteam_state_v_offset).map(|(x, y)| RealPoint2d { x, y }),
        grenade_spacing,
        spacing: Some(spacing),
    }
}

/// Reach 0x140BF53A0 installs a flat grid before deriving the polynomial
/// basis if both outer corners fail its validity check.
fn reach_curvature_postprocess(points: &mut [RealPoint2d; 9]) {
    if [points[0].x, points[0].y, points[8].x, points[8].y].into_iter().all(|coordinate| coordinate < 0.0001) {
        *points = Curvature::flat().points;
    }
}

impl RuntimeTag for HudGlobals {
    type Params = HudSkin;
    const LAYER: u8 = layer::MODEL;

    fn build(cx: &BuildContext<'_>, skin: &HudSkin) -> Result<Self, TagLoadError> {
        let game = super::chud_definitions::hud_game(cx)?;
        let tag = cx.own()?;
        Ok(read_globals(cx, &tag, game, skin.0))
    }

    fn heap_bytes(&self) -> usize {
        self.shader_files.capacity() * size_of::<Option<String>>()
            + self.shader_files.iter().flatten().map(String::capacity).sum::<usize>()
            + self.curvatures.capacity() * size_of::<Curvature>()
            + self.colors.capacity() * size_of::<(&'static str, [f32; 4])>()
            + self.text.as_ref().map_or(0, String::capacity)
    }
}

fn read_globals(cx: &BuildContext<'_>, tag: &blam_tags::TagFile, game: GameId, skin: usize) -> HudGlobals {
    let (globals, _) = ChudGlobalsDefinitionStructDefinition::decode_root(tag.root(), game);
    let shader_files = globals
        .shaders
        .iter()
        .map(|shader| {
            let path = named(&shader.pixel_shader.path)?;
            Some(path.rsplit('\\').next().unwrap_or(&path).to_owned())
        })
        .collect();
    let crosshair_location = super::chud_sources::game_globals(cx)
        .and_then(|tag| decode_block::<GameGlobalsPlayerControl>(tag.root(), "player control", game).0.into_iter().next())
        .and_then(|control| control.crosshair_location)
        .unwrap_or_default()
        .as_vector();
    let skins = globals.skins.len();
    let Some(skin) = globals.skins.get(skin).or_else(|| globals.skins.first()) else {
        return HudGlobals { shader_files, crosshair_location, ..HudGlobals::default() };
    };
    // Measured in game: a widget anchored to the motion sensor, whatever its
    // group's scripting class, lies on the tilted sensor, squashed to the
    // cosine of the tilt toward the sensor's origin (a 45 degree tilt draws a
    // square grid 0.71 as tall, its offset from the sensor too).
    let sensor_squash =
        if globals.motion_sensor_flags.is_some_and(|flags| flags.contains(MotionSensorFlags::Use3dMotionSensor)) {
            globals._3d_motion_tracker_tilt.map_or(1.0, |tilt| tilt.to_radians().cos())
        } else {
            1.0
        };
    let spacing = GlobalsSpacing {
        backpack: skin.config_info.backpack_and_equipment_vertical_offset_single_wield,
        scoreboard: skin.config_info.scoreboard_spacing,
        metagame: [globals.metagame_s_b_primary_height, globals.metagame_s_b_other_height],
    };
    HudGlobals {
        skins,
        shader_files,
        curvatures: skin
            .curvature_infos
            .iter()
            .map(|info| curvature(info, game, sensor_squash, spacing, skin.config_info.grenade_anchor_offset))
            .collect(),
        colors: skin_colors(skin, game),
        text: named(&skin.chud_text.path),
        crosshair_location,
    }
}
