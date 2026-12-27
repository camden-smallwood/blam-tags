//! Filesystem helpers for tag-reference resolution. Halo stores
//! cross-tag links as backslash-separated relative paths
//! (`objects\characters\masterchief`); turning one into a real
//! `PathBuf` needs (a) the `tags/` ancestor of the input as a root
//! and (b) the target group's extension appended on the end.

use std::path::{Path, PathBuf};

use crate::tag_files::tag_fields::TagFieldData;
use crate::TagStruct;

/// Find the `tags/` ancestor of `path` and return everything up to
/// and including it. Returns `None` if `path` doesn't canonicalize
/// or no `tags/` component is found.
///
/// The folder name is matched without regard to ASCII case, since a kit
/// on a case-insensitive disk may spell it `Tags`. When the path holds
/// more than one, the innermost (last) wins: a kit kept under some other
/// `tags` folder still roots at its own. On Windows the canonical path's
/// verbatim `\\?\` prefix is dropped, so the root compares equal to (and
/// joins like) the ordinary paths callers build.
pub fn derive_tags_root(path: &Path) -> Option<PathBuf> {
    use std::path::{Component, Prefix};

    let abs = path.canonicalize().ok()?;
    let mut acc = PathBuf::new();
    let mut found = None;
    for component in abs.components() {
        match component {
            Component::Prefix(prefix) => match prefix.kind() {
                Prefix::VerbatimDisk(letter) => acc.push(format!("{}:", char::from(letter))),
                Prefix::VerbatimUNC(server, share) => {
                    let mut unc = std::ffi::OsString::from(r"\\");
                    unc.push(server);
                    unc.push(r"\");
                    unc.push(share);
                    acc.push(unc);
                }
                _ => acc.push(component),
            },
            _ => acc.push(component),
        }
        if matches!(component, Component::Normal(s) if s.eq_ignore_ascii_case("tags")) {
            found = Some(acc.clone());
        }
    }
    found
}

/// Extract a tag file's stem (filename without extension) for
/// output-path construction. Falls back to `default` for paths
/// without a usable stem.
pub fn tag_stem(path: &Path, default: &str) -> String {
    path.file_stem().and_then(|s| s.to_str()).unwrap_or(default).to_owned()
}

/// Read a `tag_reference` field's relative path, dropping null/empty
/// references. Accepts a `/`-separated path so it transparently
/// handles tag-reference fields nested inside inherited parent
/// structs (e.g. `object/model` on a `.crate` whose `obje` parent is
/// inlined as a named substruct).
pub fn tag_ref_path(s: &TagStruct<'_>, path: &str) -> Option<String> {
    let v = s.field_path(path)?.value()?;
    let TagFieldData::TagReference(r) = v else { return None; };
    let (_, p) = r.group_tag_and_name?;
    if p.is_empty() { None } else { Some(p) }
}

/// Resolve a Halo-style relative tag path (`objects\foo\bar`) against
/// an absolute `tags_root` and stamp on the target group's extension.
///
/// Always APPENDS `.{ext}` to the filename — never replaces an existing
/// dot-suffix. Authoring names can contain literal dots (e.g.
/// `decal_road_stripe_short_1.bitmap`) and the engine's tag-ref
/// resolver appends the group extension without stripping, producing
/// on-disk files like `..._1.bitmap.decal_system`. Using
/// `Path::set_extension` here would strip the `.bitmap` portion and
/// miss those files. An empty `ext` adds nothing: the 1999 tools' files have
/// no extension.
pub fn resolve_tag_path(tags_root: &Path, rel: &str, ext: &str) -> PathBuf {
    let rel_path: PathBuf = rel.split('\\').collect();
    let p = tags_root.join(&rel_path);
    let mut s = p.into_os_string();
    if !ext.is_empty() {
        s.push(".");
        s.push(ext);
    }
    PathBuf::from(s)
}

/// The tag path for a path relative to a `tags` folder: its components
/// joined with `\\`, the separator Halo tag paths use on every host. The
/// inverse of [`resolve_tag_path`]; a file's extension is kept, so strip it
/// first when the result should name the tag rather than its file.
pub fn relative_tag_path(rel: &Path) -> String {
    rel.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("\\")
}

/// The separator between a tag path's folders and its name, on every host.
pub const SEPARATOR: char = '\\';

/// `value` after `prefix`, when it starts with it in any ASCII letter case,
/// as tag paths and the containers' package paths are compared. `None`, not
/// a panic, when `prefix`'s length falls inside one of `value`'s characters.
pub fn strip_prefix_ignore_ascii_case<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    value
        .get(..prefix.len())
        .filter(|candidate| candidate.eq_ignore_ascii_case(prefix))
        .map(|_| &value[prefix.len()..])
}

/// A tag path's last segment: `objects\\props\\crate` is `crate`.
pub fn name(path: &str) -> &str {
    path.rsplit_once(SEPARATOR).map_or(path, |(_, name)| name)
}

/// `name` inside the folder `parent`; an empty `parent` is the top of the
/// tags folder.
pub fn join(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}{SEPARATOR}{name}")
    }
}

/// The Unreal path a Campaign Evolved pak files a tag path under, beneath its
/// `Tags` root: `objects\crate` is `objects/crate`. Unreal separates with `/`.
pub fn to_unreal(path: &str) -> String {
    path.split(SEPARATOR).filter(|segment| !segment.is_empty()).collect::<Vec<_>>().join("/")
}

/// The tag path for an Unreal path beneath a Campaign Evolved pak's `Tags`
/// root: the inverse of [`to_unreal`].
pub fn from_unreal(path: &str) -> String {
    path.split('/').filter(|segment| !segment.is_empty()).collect::<Vec<_>>().join("\\")
}

/// Why a path read out of tag or package data cannot become a file inside an
/// output folder. Callers that report a refusal should name the input they were
/// given; the reason says what is wrong with it, not where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsafePath {
    /// A segment is `..`, which points above the folder the result is joined
    /// onto -- or is made only of dots and spaces (`.. .`, `...`), which Windows
    /// trims back to `..` or to nothing when it creates the name.
    ParentDirectory,
    /// A segment holds a character Windows refuses (`:`, `*`, `?`, `"`, `<`,
    /// `>`, `|`) or a control character. All of these are legal on macOS and
    /// Linux, which is the argument for refusing them everywhere: a tag that
    /// extracts to one tree on a Mac and to another — or nowhere — on Windows is
    /// the bug. `:` also covers NTFS alternate data streams (`name.txt::$DATA`),
    /// and it matters to [`PathBuf::push`] itself, which on Windows throws away
    /// everything before a `c:` segment.
    InvalidCharacter,
    /// Nothing was left to write: the input was empty, or only a drive prefix,
    /// separators and `.` segments. An empty result joins to the output folder
    /// itself, which is a directory, not a file to create.
    Empty,
}

impl std::fmt::Display for UnsafePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ParentDirectory => write!(f, "it climbs out of the folder with a .. segment"),
            Self::InvalidCharacter => write!(f, "it holds a character no file system accepts"),
            Self::Empty => write!(f, "it names no file"),
        }
    }
}

impl std::error::Error for UnsafePath {}

/// Turn a path that came from tag or package data into a relative [`PathBuf`]
/// that cannot escape the folder it is joined onto. Both separators count as
/// separators on every host, one leading drive prefix (`c:\mcc\…`) is dropped,
/// empty and `.` segments are dropped, and every other way out is refused.
///
/// Refused, not rewritten: dropping a `..` quietly merges
/// `source\..\model\foo.JMS` with `model\foo.JMS`, so one hostile tag overwrites
/// another entry's bytes. A caller that reports the refusal instead keeps the
/// rest of its extraction.
///
/// Everything that writes a file where a tag says to should come through here.
/// The copies this replaces were each wrong in its own way. The shell's stripped
/// the drive and leading separators but kept `..`, so a recorded path escaped on
/// every host. Baboon's import-info extractor dropped only the
/// `Component::ParentDir` that `Path` parses out, which misses `" .."`: a padded
/// segment parses as an ordinary name, and Windows trims the trailing space when
/// the file is created, putting the `..` back. Baboon's shader source exporter
/// filters `".."` and trims afterwards, in the opposite order, so it has the same
/// padded hole — it still needs to come here.
pub fn contained_path(input: &str) -> Result<PathBuf, UnsafePath> {
    let mut out = PathBuf::new();
    for segment in strip_drive_prefix(input).split(['/', '\\']) {
        // Trim before the `..` test — `" .."` is `..` once trimmed, and a
        // filter on the untrimmed text waves it through.
        let segment = segment.trim();
        if segment.is_empty() || segment == "." {
            continue;
        }
        // Windows drops a name's trailing dots and spaces when it creates it, so
        // `.. .` is created as `..`. Take the name Windows will write, on every
        // host, so one tag extracts to one tree; a name that is nothing but dots
        // and spaces is a way out (or nowhere) and is refused.
        let written = segment.trim_end_matches(['.', ' ']);
        if written.is_empty() {
            return Err(UnsafePath::ParentDirectory);
        }
        if written.chars().any(is_unwritable_char) {
            return Err(UnsafePath::InvalidCharacter);
        }
        out.push(written);
    }
    if out.as_os_str().is_empty() {
        return Err(UnsafePath::Empty);
    }
    Ok(out)
}

/// Drop a leading Windows drive prefix (`c:`) — the one absolute form these
/// paths carry, since Bungie's importer recorded its authoring machine's path.
/// Only the first is a prefix: a `c:` anywhere else is a segment, and the `:`
/// rule refuses it. A drive letter is one ASCII byte followed by one ASCII `:`,
/// so slicing at 2 lands on a UTF-8 boundary whatever follows it.
fn strip_drive_prefix(input: &str) -> &str {
    match input.as_bytes() {
        [drive, b':', ..] if drive.is_ascii_alphabetic() => &input[2..],
        _ => input,
    }
}

/// Whether `ch` cannot appear in a file name. The set is Windows's — the strict
/// host we know about — with control characters, which every host takes
/// literally and no user can then open.
fn is_unwritable_char(ch: char) -> bool {
    matches!(ch, ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_control()
}

/// Whether Windows reserves `name` for a device, so no file or folder can
/// have it: `CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9` and `LPT1`-`LPT9`, in
/// any case. The reservation covers the part before the first dot, so
/// `nul.wav` is the device too, and ignores trailing spaces there.
pub fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
    let numbered = |prefix: &str| {
        stem.strip_prefix(prefix)
            .is_some_and(|digit| digit.len() == 1 && digit.bytes().all(|byte| (b'1'..=b'9').contains(&byte)))
    };
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || numbered("COM") || numbered("LPT")
}

/// An untrusted name (an animation, a sound, a script, a mod) made into one
/// file or folder name that every host writes as given.
///
/// [`contained_path`] is the rule for a whole path and refuses what it cannot
/// keep; this one is for a single name and always gives one back:
///
/// - a separator (`/`, `\`), a character Windows refuses (`:`, `*`, `?`, `"`,
///   `<`, `>`, `|`) or a control character becomes `_`;
/// - leading and trailing dots and white space go, since Windows drops the
///   trailing ones when it creates the name and a leading dot hides the file;
/// - a name with nothing left is `fallback`;
/// - a name Windows reserves for a device ([`is_windows_reserved_name`]) gets
///   a leading `_`.
pub fn safe_file_name(untrusted: &str, fallback: &str) -> String {
    let cleaned: String = untrusted
        .chars()
        .map(|c| if c == '/' || c == '\\' || is_unwritable_char(c) { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        fallback.to_owned()
    } else if is_windows_reserved_name(trimmed) {
        format!("_{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

/// Map a tag group FOURCC (big-endian u32 such as `rmtr`) to the
/// matching on-disk file extension. Returns `None` for unknown
/// groups — caller falls back to a sensible default (typically
/// `"shader"` for the render-method family).
///
/// Halo's tag-ref payload stores the group FOURCC alongside the
/// path, but the path itself is extension-less. Composing the right
/// extension is essential for non-`rmsh` shader chains (terrain,
/// water, foliage, decal, etc.). Source: MCC tag dump filenames.
pub fn group_tag_to_extension(group: u32) -> Option<&'static str> {
    // Combined group-FOURCC -> on-disk-extension table, generated from the
    // tag_index of EVERY MCC title's definitions/<game>/_meta.json (H3 priority
    // on the rare cross-game FOURCC collision). Regenerate by merging those
    // tables if a new group is added. Hand-maintaining a partial list is what
    // made the mainmenu storm (device_machine) resolve to a missing .machine.
    let fourcc = group.to_be_bytes();
    Some(match &fourcc {
        b"$#!+" => "cache_file_sound",
        b"*cen" => "scenario_scenery_resource",
        b"*eap" => "scenario_weapons_resource",
        b"*ehi" => "scenario_vehicles_resource",
        b"*fsc" => "scenario_effect_scenery_resource",
        b"*igh" => "scenario_lights_resource",
        b"*ipd" => "scenario_bipeds_resource",
        b"*qip" => "scenario_equipment_resource",
        b"*rea" => "scenario_creature_resource",
        b"*sce" => "scenario_sound_scenery_resource",
        b"/**/" => "scenario_comments_resource",
        b"<fx>" => "sound_effect_template",
        b"?rmc" => "shader_contrail",
        b"?rmp" => "shader_particle",
        b"BooM" => "stereo_system",
        b"DECP" => "decorators",
        b"DECR" => "decorator_set",
        b"DeLa" => "ui_widget_definition",
        b"LMMg" => "lightmap_model_globals",
        b"LMgS" => "lightmapper_globals",
        b"Lbsp" => "scenario_lightmap_bsp_data",
        b"MGS2" => "light_volume",
        b"PRTM" => "particle_model",
        b"SDzs" => "streamingzoneset",
        b"Soul" => "ui_widget_collection",
        b"ZZAP" => "lightning_system",
        b"achi" => "achievements",
        b"actr" => "actor",
        b"actv" => "actor_variant",
        b"adlg" => "ai_dialogue_globals",
        b"ai**" => "scenario_ai_resource",
        b"aigl" => "ai_globals",
        b"airs" => "airstrike",
        b"ant!" => "antenna",
        b"antr" => "model_animations",
        b"argd" => "device_arg_device",
        b"armg" => "armormod_globals",
        b"assd" => "asset_depot_storage",
        b"atgf" => "atmosphere_globals",
        b"aulp" => "authored_light_probe",
        b"avat" => "avatar_awards",
        b"bbcr" => "big_battle_creature",
        b"bdpd" => "death_program_selector",
        b"beam" => "beam_system",
        b"bink" => "bink",
        b"bipd" => "biped",
        b"bitm" => "bitmap",
        b"bkey" => "gui_button_key_definition",
        b"bloc" => "crate",
        b"bmp3" => "gui_bitmap_widget_definition",
        b"bsdt" => "breakable_surface",
        b"capg" => "custom_app_globals",
        b"cddf" => "collision_damage",
        b"cdmg" => "continuous_damage_effect",
        b"cfxs" => "camera_fx_settings",
        b"chad" => "chud_animation_definition",
        b"char" => "character",
        b"chdg" => "challenge_globals_definition",
        b"chdt" => "chud_definition",
        b"chgd" => "chud_globals_definition",
        b"chmt" => "chocolate_mountain_new",
        b"cin*" => "scenario_cinematics_resource",
        b"cine" => "cinematic",
        b"cisc" => "cinematic_scene",
        b"cisd" => "cinematic_scene_data",
        b"citr" => "cinematic_transition",
        b"clu*" => "scenario_cluster_data_resource",
        b"clwd" => "cloth",
        b"cmoe" => "camo",
        b"cmps" => "compute_shader",
        b"cmpu" => "compute_shader",
        b"cnmp" => "controller_mapping",
        b"cntl" => "contrail_system",
        b"coag" => "commendation_aggregator_list",
        b"coll" => "collision_model",
        b"coln" => "colony",
        b"colo" => "color_table",
        b"comg" => "commendation_globals_definition",
        b"coms" => "communication_sounds",
        b"cont" => "contrail",
        b"cook" => "reward_globals_definition",
        b"coop" => "coop_spawning_globals_definition",
        b"cpem" => "cheap_particle_emitter",
        b"cpgd" => "cookie_purchase_globals",
        b"cptl" => "cheap_particle_type_library",
        b"crea" => "creature",
        b"crte" => "cortana_effect_definition",
        b"crvs" => "curve_scalar",
        b"csdt" => "camera_shake",
        b"ctrl" => "device_control",
        b"cub*" => "scenario_cubemap_resource",
        b"culo" => "cui_logic",
        b"cusc" => "cui_screen",
        b"cust" => "cui_static_data",
        b"dc*s" => "scenario_decorators_resource",
        b"dctr" => "decorator_set",
        b"dec*" => "scenario_decals_resource",
        b"deca" => "decal",
        b"decs" => "decal_system",
        b"devc" => "input_device_defaults",
        b"devi" => "device",
        b"devo" => "cellular_automata",
        b"dgr*" => "scenario_devices_resource",
        b"dmp*" => "scenario_dumplings_resource",
        b"dobc" => "detail_object_collection",
        b"dpnd" => "dependency",
        b"draw" => "rasterizer_cache_file_globals",
        b"drdf" => "damage_response_definition",
        b"dspn" => "device_dispenser",
        b"dsrc" => "gui_datasource_definition",
        b"ebhd" => "particle_emitter_boat_hull_shape",
        b"effe" => "effect",
        b"effg" => "effect_globals",
        b"efsc" => "effect_scenery",
        b"egfd" => "effect_global_force",
        b"egor" => "screen_effect",
        b"elec" => "lightning",
        b"ents" => "entity",
        b"eqip" => "equipment",
        b"ffgd" => "firefight_globals",
        b"ffgt" => "GameEngineFirefightVariantTag",
        b"flag" => "flag",
        b"flck" => "flock",
        b"fldy" => "fluid_dynamics",
        b"fog " => "planar_fog",
        b"fogg" => "atmosphere_fog",
        b"font" => "font",
        b"foot" => "material_effects",
        b"forg" => "forge_globals",
        b"form" => "formation",
        b"fpch" => "patchy_fog",
        b"frag" => "fragment",
        b"frms" => "frame_event_list",
        b"fwtg" => "user_interface_fourth_wall_timing_definition",
        b"fxtt" => "fx_test",
        b"garb" => "garbage",
        b"gcrg" => "game_completion_rewards_globals",
        b"gegl" => "game_engine_globals",
        b"gggl" => "game_globals_grenade_list",
        b"ggol" => "game_globals_ordnance_list",
        b"gint" => "giant",
        b"gldf" => "cheap_light",
        b"glps" => "global_pixel_shader",
        b"glvs" => "global_vertex_shader",
        b"glw!" => "glow",
        b"gmeg" => "game_medal_globals",
        b"goof" => "multiplayer_variant_settings_interface_definition",
        b"gpdt" => "game_progression",
        b"gpix" => "global_cache_file_pixel_shaders",
        b"gptd" => "game_performance_throttle",
        b"grfr" => "grounded_friction",
        b"grhi" => "grenade_hud_interface",
        b"grup" => "gui_group_widget_definition",
        b"hcfd" => "havok_collision_filter",
        b"hlmt" => "model",
        b"hlsl" => "hlsl_include",
        b"hmt " => "hud_message_text",
        b"hsc*" => "scenario_hs_source_file",
        b"hscn" => "script_container",
        b"hsdt" => "script",
        b"hud#" => "hud_number",
        b"hudg" => "hud_globals",
        b"igpd" => "incident_global_properties_definition",
        b"iimz" => "instance_imposter_definition",
        b"impo" => "imposter_model",
        b"info" => "tag_import_information",
        b"ingd" => "incident_globals_definition",
        b"item" => "item",
        b"itmc" => "item_collection",
        b"iuii" => "InfinityUIImages",
        b"jmad" => "model_animation_graph",
        b"jmrq" => "sandbox_text_value_pair_definition",
        b"jpt!" => "damage_effect",
        b"kccd" => "KillCamCameraParamter",
        b"ldsc" => "load_screen_globals",
        b"lens" => "lens_flare",
        b"lgtd" => "loadout_globals_definition",
        b"licn" => "light_cone",
        b"lifi" => "device_light_fixture",
        b"ligh" => "light",
        b"locs" => "location_name_globals_definition",
        b"lrig" => "light_rig",
        b"lsnd" => "sound_looping",
        b"lst3" => "gui_list_widget_definition",
        b"lswd" => "leaf_system",
        b"ltmp" => "scenario_structure_lightmap",
        b"ltvl" => "light_volume_system",
        b"mach" => "device_machine",
        b"mat " => "material",
        b"matg" => "globals",
        b"mats" => "material_shader",
        b"mcsr" => "mouse_cursor_definition",
        b"mdl3" => "gui_model_widget_definition",
        b"mdlg" => "ai_mission_dialogue",
        b"mdsv" => "model_dissolve_definition",
        b"mech" => "medal_challenge_aggregator_list",
        b"meco" => "medal_commendation_aggregator_list",
        b"metr" => "meter",
        b"mffn" => "muffin",
        b"mgee" => "multiplayerEffects",
        b"mgls" => "megalogamengine_sounds",
        b"mgs2" => "light_volume",
        b"mlib" => "emblem_library",
        b"mmvo" => "main_menu_voiceover",
        b"mod2" => "gbxmodel",
        b"mode" => "render_model",
        b"motl" => "multiplayer_object_type_list",
        b"mpdt" => "material_physics",
        b"mply" => "multiplayer_scenario_description",
        b"msit" => "megalo_string_id_table",
        b"mtsb" => "material_shader_bank",
        b"mulg" => "multiplayer_globals",
        b"muxg" => "mux_generator",
        b"narg" => "NarrativeGlobals",
        b"nclt" => "new_cinematic_lighting",
        b"ngpr" => "preferences_network_game",
        b"nhdt" => "new_hud_definition",
        b"obje" => "object",
        b"paas" => "polyart_asset",
        b"pach" => "tag_package_manifest",
        b"part" => "particle",
        b"patg" => "patch_globals",
        b"pcaa" => "pca_animation",
        b"pcec" => "pgcr_enemy_to_category_mapping_definition",
        b"pctl" => "particle_system",
        b"pdti" => "pgcr_damage_type_image_mapping_definition",
        b"pecp" => "particle_emitter_custom_points",
        b"pegd" => "player_enlistment_globals_definition",
        b"perf" => "performance_throttles",
        b"pfmc" => "performance_template",
        b"pfnd" => "pathfinding",
        b"pfpt" => "planar_fog_parameters",
        b"pggd" => "player_grade_globals_definition",
        b"phmo" => "physics_model",
        b"phys" => "physics",
        b"pixl" => "pixel_shader",
        b"plac" => "placeholder",
        b"play" => "cache_file_resource_layout_table",
        b"pman" => "particleman",
        b"pmcg" => "player_model_customization_globals",
        b"pmdf" => "particle_model",
        b"pmov" => "particle_physics",
        b"pphy" => "point_physics",
        b"ppod" => "portrait_poses_definition",
        b"prf*" => "scenario_performances_resource",
        b"prfb" => "prefab",
        b"prog" => "progression",
        b"proj" => "projectile",
        b"prt3" => "particle",
        b"rain" => "rain_definition",
        b"rasg" => "rasterizer_globals",
        b"rm  " => "render_method",
        b"rmb " => "shader_beam",
        b"rmbk" => "shader_black",
        b"rmbl" => "rumble",
        b"rmcs" => "shader_custom",
        b"rmct" => "shader_cortana",
        b"rmd " => "shader_decal",
        b"rmdf" => "render_method_definition",
        b"rmfl" => "shader_foliage",
        b"rmfs" => "shader_fur_stencil",
        b"rmfu" => "shader_fur",
        b"rmgl" => "shader_glass",
        b"rmhg" => "shader_halogram",
        b"rmla" => "render_model_lightmap_atlas",
        b"rmlv" => "shader_light_volume",
        b"rmmm" => "shader_mux_material",
        b"rmmx" => "shader_mux",
        b"rmop" => "render_method_option",
        b"rmsh" => "shader",
        b"rmsk" => "shader_skin",
        b"rmss" => "shader_screen",
        b"rmt2" => "render_method_template",
        b"rmtr" => "shader_terrain",
        b"rmw " => "shader_water",
        b"rmwf" => "shader_waterfall",
        b"rsod" => "render_skins_object_globals",
        b"rwrd" => "render_water_ripple",
        b"sFdT" => "scenario_faux_data",
        b"sLdT" => "scenario_lightmap",
        b"sadt" => "spring_acceleration",
        b"sbnk" => "soundbank",
        b"sbsp" => "scenario_structure_bsp",
        b"scen" => "scenery",
        b"scex" => "shader_transparent_chicago_extended",
        b"schi" => "shader_transparent_chicago",
        b"scmb" => "sound_combiner",
        b"scn3" => "gui_screen_widget_definition",
        b"scnr" => "scenario",
        b"scol" => "scenario_ordnance_list",
        b"sddt" => "structure_design",
        b"sdzg" => "scenario_required_resource",
        b"sefc" => "area_screen_effect",
        b"senv" => "shader_environment",
        b"sfx+" => "sound_effect_collection",
        b"sgla" => "shader_transparent_glass",
        b"sgp!" => "sound_global_propagation",
        b"sgrp" => "sound_response",
        b"shad" => "shader",
        b"shdr" => "shader",
        b"shit" => "shield_impact",
        b"shvr" => "shared_variables",
        b"sict" => "self_illumination",
        b"sidt" => "simulated_input",
        b"sigd" => "SuppressedIncident",
        b"siin" => "simulation_interpolation",
        b"sily" => "text_value_pair_definition",
        b"sirg" => "sound_incident_response",
        b"sirp" => "scenario_interpolator",
        b"skin" => "user_interface_list_skin_definition",
        b"skn3" => "gui_skin_definition",
        b"sky " => "sky",
        b"sky*" => "scenario_sky_references_resource",
        b"skya" => "sky_atm_parameters",
        b"slag" => "silent_assist_globals",
        b"slit" => "shader_light_response",
        b"smap" => "shared_cache_file_layout",
        b"smdt" => "survival_mode_globals",
        b"smet" => "structure_meta",
        b"sncl" => "sound_classes",
        b"snd!" => "sound",
        b"snde" => "sound_environment",
        b"snmm" => "sound_mix_mastering",
        b"snmx" => "sound_mix",
        b"soso" => "shader_model",
        b"sotr" => "shader_transparent_generic",
        b"spas" => "shader_pass",
        b"spda" => "scenario_pda",
        b"spk!" => "sound_dialogue_constants",
        b"spla" => "shader_transparent_plasma",
        b"spnr" => "spawner",
        b"sqtm" => "squad_template",
        b"srad" => "sound_radio_settings",
        b"ssao" => "ssao_definition",
        b"ssce" => "sound_scenery",
        b"ssdf" => "SpawnSettings",
        b"sslt" => "scenario_structure_lighting_resource",
        b"stem" => "shader_template",
        b"stli" => "scenario_structure_lighting_info",
        b"str#" => "string_list",
        b"stse" => "structure_seams",
        b"styl" => "style",
        b"swat" => "shader_transparent_water",
        b"tag+" => "tag_database",
        b"tagc" => "tag_collection",
        b"tdtl" => "liquid",
        b"term" => "device_terminal",
        b"trac" => "tracer_system",
        b"trak" => "camera_track",
        b"trg*" => "scenario_trigger_volumes_resource",
        b"ttag" => "test_tag",
        b"txt3" => "gui_text_widget_definition",
        b"udlg" => "dialogue",
        b"ugh!" => "sound_cache_file_gestalt",
        b"uihg" => "user_interface_hud_globals_definition",
        b"uise" => "user_interface_sounds_definition",
        b"uiss" => "style_sheet_list",
        b"unhi" => "unit_hud_interface",
        b"unic" => "multilingual_unicode_string_list",
        b"unit" => "unit",
        b"ustr" => "unicode_string_list",
        b"uttt" => "tag_template_unit_test",
        b"vaas" => "vectorart_asset",
        b"vchd" => "vector_hud_definition",
        b"vcky" => "virtual_keyboard",
        b"vehc" => "vehicle_collection",
        b"vehi" => "vehicle",
        b"vmdx" => "vision_mode",
        b"vrtx" => "vertex_shader",
        b"vtgl" => "variant_globals",
        b"vtsh" => "vertex_shader",
        b"wacd" => "gui_widget_animation_collection_definition",
        b"wadt" => "chud_widget_animation_data_template",
        b"want" => "tag_dependency_list",
        b"wave" => "wave_template",
        b"wclr" => "gui_widget_color_animation_definition",
        b"wdst" => "chud_widget_datasource_template",
        b"weap" => "weapon",
        b"weat" => "weather_system",
        b"wetn" => "scenario_wetness_bsp_data",
        b"wezr" => "game_engine_settings_definition",
        b"wfon" => "gui_widget_font_animation_definition",
        b"wgan" => "gui_widget_animation_definition",
        b"wgit" => "user_interface_screen_widget_definition",
        b"wgtz" => "user_interface_globals_definition",
        b"whip" => "cellular_automata2d",
        b"wigl" => "user_interface_shared_globals_definition",
        b"wind" => "wind",
        b"wpdp" => "water_physics_drag_properties",
        b"wpdt" => "chud_widget_placement_data_template",
        b"wphi" => "weapon_hud_interface",
        b"wpos" => "gui_widget_position_animation_definition",
        b"wrdt" => "chud_widget_render_data_template",
        b"wrot" => "gui_widget_rotation_animation_definition",
        b"wscl" => "gui_widget_scale_animation_definition",
        b"wsdt" => "chud_widget_state_data_template",
        b"wspr" => "gui_widget_sprite_animation_definition",
        b"wtuv" => "gui_widget_texture_coordinate_animation_definition",
        b"wxcg" => "weather_globals",
        b"zone" => "cache_file_resource_gestalt",
        // Dump-artifact corrections: guerilla's _meta.json mangled the first
        // byte of these two render-method FOURCCs (it lists `?rmc`/`?rmp`); the
        // real runtime groups are `rmco`/`rmp ` (the contrail/particle shader
        // chains the renderer resolves).
        b"rmco" => "shader_contrail",
        b"rmp " => "shader_particle",
        _ => return None,
    })
}

/// The file extension of `group_tag`: `names`' name for it first (it covers
/// every group of its game, `collision_model` and `physics_model` among
/// them), then the built-in table ([`group_tag_to_extension`]).
pub fn group_extension(names: &crate::text::TagNameIndex, group_tag: u32) -> Option<&str> {
    names
        .name_for(group_tag)
        .or_else(|| group_tag_to_extension(group_tag))
}

/// `rel` without a trailing `.ext`, in any letter case: a reference that
/// already carries its extension would otherwise get a second one appended.
pub fn strip_extension_ignore_ascii_case<'a>(rel: &'a str, ext: &str) -> &'a str {
    if ext.is_empty() {
        return rel;
    }
    let Some(dot) = rel.len().checked_sub(ext.len() + 1) else {
        return rel;
    };
    match rel.get(dot..) {
        Some(tail) if tail.starts_with('.') && tail[1..].eq_ignore_ascii_case(ext) => &rel[..dot],
        _ => rel,
    }
}

/// The path a reference to the tag at `path` (a tag path that may carry its
/// group's extension) names: `path` without `group_tag`'s extension
/// ([`group_extension`]) where it ends in it, else without whatever
/// extension its name ends in. A dot in a folder, or one that starts the
/// name, is not an extension.
pub fn reference_path_without_group_extension(
    path: &str,
    group_tag: u32,
    names: &crate::text::TagNameIndex,
) -> String {
    if let Some(extension) = group_extension(names, group_tag) {
        let stripped = strip_extension_ignore_ascii_case(path, extension);
        if stripped.len() != path.len() {
            return stripped.to_owned();
        }
    }
    let start = path.rfind(SEPARATOR).map_or(0, |separator| separator + 1);
    match path[start..].rfind('.') {
        Some(dot) if dot > 0 => path[..start + dot].to_owned(),
        _ => path.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the group's own extension is taken off a reference's path where
    /// it ends in it (`decal.bitmap.bitmap`), in any case; otherwise the
    /// name's last extension, never a dot in a folder or one starting the
    /// name.
    #[test]
    fn a_reference_path_drops_only_its_groups_extension() {
        let names = crate::text::TagNameIndex::default();
        let bitmap = u32::from_be_bytes(*b"bitm");
        assert_eq!(reference_path_without_group_extension(r"objects\decal.bitmap.bitmap", bitmap, &names), r"objects\decal.bitmap");
        assert_eq!(reference_path_without_group_extension(r"objects\decal.BITMAP", bitmap, &names), r"objects\decal");
        assert_eq!(reference_path_without_group_extension(r"objects\decal.model", bitmap, &names), r"objects\decal");
        assert_eq!(reference_path_without_group_extension(r"a.b\.hidden", bitmap, &names), r"a.b\.hidden");
        assert_eq!(strip_extension_ignore_ascii_case("x.bitmap", ""), "x.bitmap");
        assert_eq!(strip_extension_ignore_ascii_case("bitmap", "bitmap"), "bitmap");
    }

    /// One table over the cases every former sanitizer handled: a parent
    /// segment, a drive, a device name, trailing dots, a `:` inside a name,
    /// a UNC prefix and multi-byte text.
    #[test]
    fn untrusted_names_and_paths_are_made_safe_or_refused() {
        let paths: &[(&str, Result<&str, UnsafePath>)] = &[
            ("..", Err(UnsafePath::ParentDirectory)),
            ("a\\..\\b", Err(UnsafePath::ParentDirectory)),
            (" .. \\x", Err(UnsafePath::ParentDirectory)),
            ("c:", Err(UnsafePath::Empty)),
            ("c:\\mcc\\a.jms", Ok("mcc/a.jms")),
            // A drive-relative path loses its drive like an absolute one.
            ("x:y\\a.jms", Ok("y/a.jms")),
            ("\\\\server\\share\\a.jms", Ok("server/share/a.jms")),
            ("dir\\a.", Ok("dir/a")),
            ("données\\éclair.jms", Ok("données/éclair.jms")),
        ];
        for (input, want) in paths {
            let got = contained_path(input);
            match want {
                Ok(want) => assert_eq!(got, Ok(want.split('/').collect::<PathBuf>()), "{input:?}"),
                Err(why) => assert_eq!(got, Err(*why), "{input:?}"),
            }
        }
        let names: &[(&str, &str)] = &[
            ("..", "fallback"),
            ("", "fallback"),
            (" . ", "fallback"),
            ("c:", "c_"),
            ("con", "_con"),
            ("NUL.wav", "_NUL.wav"),
            ("com1", "_com1"),
            ("com0", "com0"),
            ("console", "console"),
            ("a.", "a"),
            ("x:y", "x_y"),
            ("a/b\\c", "a_b_c"),
            ("\\\\server", "__server"),
            ("tab\there", "tab_here"),
            ("éclair", "éclair"),
        ];
        for (input, want) in names {
            assert_eq!(safe_file_name(input, "fallback"), *want, "{input:?}");
        }
        assert!(is_windows_reserved_name("lpt9.txt"));
        assert!(is_windows_reserved_name("Aux "));
        assert!(!is_windows_reserved_name("lpt10"));
    }

    /// A kit whose folder is spelled `Tags` still has a tags root, and of
    /// two `tags` folders on the path the innermost is the one returned.
    #[test]
    fn the_tags_root_matches_any_case_and_takes_the_innermost_folder() {
        let base = crate::test_kits::TempDir::new("blam-tags-root");
        let file_dir = base.join("tags").join("kit").join("Tags").join("objects");
        std::fs::create_dir_all(&file_dir).expect("temp folders");
        let file = file_dir.join("crate.scenery");
        std::fs::write(&file, b"").expect("temp file");

        let root = derive_tags_root(&file).expect("a tags root");
        assert_eq!(root.file_name().and_then(|name| name.to_str()), Some("Tags"));
        assert_eq!(root.parent().and_then(|kit| kit.file_name()).and_then(|name| name.to_str()), Some("kit"));
        assert!(!root.to_string_lossy().starts_with(r"\\?\"), "no verbatim prefix: {}", root.display());
    }

    #[test]
    fn tag_paths_and_disk_paths_convert_both_ways() {
        let root = Path::new("kit").join("tags");
        let file = resolve_tag_path(&root, "objects\\props\\crate", "scenery");
        assert_eq!(file, root.join("objects").join("props").join("crate.scenery"));
        let rel = file.strip_prefix(&root).unwrap().with_extension("");
        assert_eq!(relative_tag_path(&rel), "objects\\props\\crate");
        // A dot in a name is part of it.
        assert_eq!(relative_tag_path(Path::new("bitmaps/probe. multipurpose")), "bitmaps\\probe. multipurpose");
    }

    /// The escape this exists for: a tag-supplied path that climbs out of the
    /// folder it is extracted into.
    #[test]
    fn a_tag_path_cannot_climb_out_of_the_output_folder() {
        for escape in [
            r"..\..\evil.txt",
            "source/../../evil.txt",
            r"c:\mcc\source\..\..\evil.JMS",
            r"a\b\..\c",
        ] {
            assert_eq!(contained_path(escape), Err(UnsafePath::ParentDirectory), "{escape:?}");
        }
    }

    /// A `..` padded with spaces is still `..`. Both copies this replaces were
    /// fooled by it: one filtered the text `".."` before trimming, so a padded
    /// segment survived to be trimmed into one; the other dropped only what
    /// `Path` lexically parses as a parent directory, which a padded segment is
    /// not. It then climbs out on Windows at the moment it hits the disk, where
    /// a trailing space or dot is trimmed from each component.
    #[test]
    fn a_padded_parent_directory_is_refused_too() {
        for padded in [" ..", ".. ", "\t..", "a/ ../ b", r"data\ ..\ ..\evil"] {
            assert_eq!(contained_path(padded), Err(UnsafePath::ParentDirectory), "{padded:?}");
        }
    }

    /// Windows trims a name's trailing dots and spaces when it creates it, so
    /// `.. .` becomes `..` there. A name of nothing but dots and spaces is refused,
    /// and any other name is taken as Windows will write it, on every host.
    #[test]
    fn a_name_windows_would_trim_to_a_parent_is_refused_and_others_are_trimmed_as_windows_does() {
        for dotted in [".. .", "a\\.. .\\b", "...", ". .", "a/... /b"] {
            assert_eq!(contained_path(dotted), Err(UnsafePath::ParentDirectory), "{dotted:?}");
        }
        assert_eq!(contained_path("objects/foo.mat "), Ok(Path::new("objects").join("foo.mat")));
        assert_eq!(contained_path("objects/foo."), Ok(Path::new("objects").join("foo")));
        assert_eq!(contained_path("objects. ./foo"), Ok(Path::new("objects").join("foo")));
    }

    /// The shape these paths actually carry is the authoring tool's absolute
    /// Windows path, which becomes relative to the output folder.
    #[test]
    fn a_leading_drive_is_dropped_and_a_drive_further_in_is_refused() {
        assert_eq!(
            contained_path(r"C:\mcc\release\h3\source\objects\brute\brute.JMS"),
            Ok(Path::new("mcc")
                .join("release")
                .join("h3")
                .join("source")
                .join("objects")
                .join("brute")
                .join("brute.JMS"))
        );
        assert_eq!(contained_path(r"source\C:\evil.JMS"), Err(UnsafePath::InvalidCharacter));
        assert_eq!(contained_path("foo.txt::$DATA"), Err(UnsafePath::InvalidCharacter));
    }

    /// A verbatim (`\\?\`) path must not come back as a folder named `?`, which
    /// is a legal macOS name and a Windows failure.
    #[test]
    fn a_rooted_path_comes_back_relative_or_refused() {
        assert_eq!(contained_path("/etc/passwd"), Ok(Path::new("etc").join("passwd")));
        assert_eq!(contained_path(r"\\server\share\foo.JMS"), Ok(Path::new("server").join("share").join("foo.JMS")));
        assert_eq!(contained_path(r"\\?\C:\Windows\foo"), Err(UnsafePath::InvalidCharacter));
    }

    #[test]
    fn both_separators_split_on_every_host() {
        let expected = Path::new("a").join("b").join("c.JMS");
        assert_eq!(contained_path("a/b/c.JMS"), Ok(expected.clone()));
        assert_eq!(contained_path(r"a\b\c.JMS"), Ok(expected));
        // A dot in a name is part of the name, as in `resolve_tag_path`.
        assert_eq!(contained_path("probe. multipurpose"), Ok(PathBuf::from("probe. multipurpose")));
    }

    /// Names arrive in every language. The byte-slicing bug class this avoids —
    /// `stem[len - 2..]` panicking mid-character — must not come back here.
    #[test]
    fn a_multibyte_name_is_kept_whole() {
        assert_eq!(contained_path(r"武器\kǎn.wav"), Ok(Path::new("武器").join("kǎn.wav")));
    }

    /// An empty result joins to the output folder itself, so a path that names
    /// no file is a refusal rather than a path.
    #[test]
    fn a_path_that_names_no_file_is_refused() {
        for empty in ["", "   ", "c:", "\\", "///", ".", "./.", r"\\\\\\"] {
            assert_eq!(contained_path(empty), Err(UnsafePath::Empty), "{empty:?}");
        }
    }

    /// What every caller depends on, stated over everything rather than over the
    /// inputs the rule happens to like: for any path a tag could supply, the
    /// result is either a refusal or a path that resolves inside the folder it is
    /// joined onto. This is the one test that catches a re-introduced copy of the
    /// shell's old behaviour on its own.
    #[test]
    fn no_input_resolves_outside_the_folder_it_joins() {
        let base = Path::new("/out/base");
        for input in [
            // Ordinary.
            r"c:\mcc\source\foo.JMS",
            "a/b/c",
            r"武器\kǎn.wav",
            "/etc/passwd",
            "a\\ b.JMS",
            r"server\share\deep\nested\name.tag",
            "probe. multipurpose",
            // Hostile.
            r"..\..\evil.txt",
            "source/../../evil.txt",
            r"data\ ..\ ..\evil",
            r"C:\..\..\evil",
            "foo.txt::$DATA",
            r"\\?\C:\Windows\foo",
            "",
            "   ",
            ".",
        ] {
            if let Ok(relative) = contained_path(input) {
                let joined = base.join(relative);
                assert!(joined.starts_with(base) && joined != base, "{input:?} -> {joined:?}");
            }
        }
    }
}
