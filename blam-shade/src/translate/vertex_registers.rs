//! What the vertex shaders of the kits' surfaces read, and where it is here.
//!
//! The text of a stage is the kit's own ([`kit_vertex_stage`]). It reads its
//! constants from one bank `c`, and its vertices as the game packs them. This
//! file writes in front of it where both come from: each `c[n]` becomes the
//! row that the game writes to that register, by the name the renderer gives
//! it, and each input is filled from ours before the stage runs.
//!
//! All rows are of four, a lone number in `x`:
//!
//! - `u_texture_rows[10]`, `u_tints[6]`: what the shader and its animations
//!   give. For Halo 2 they are a pass's `Cn0` to `Cn9` (c(18 + n), MCC Sapien
//!   `0xA7ED5A`) and `Vn10` to `Vn15` (c(192 + n), `0xA7ECAB`);
//!   `u_water_rows[5]`: c21 to c25 of a `water` shader's draw (`0x8120C0`);
//! - `u_object[3]`, `u_bones[192]` (`[3]` for a mesh of one node),
//!   `u_object_center`: the placement, three rows for each node, and the
//!   middle of the object in the world (`w` 1; without it the placement's own
//!   origin). What a draw leaves 0 is not applied, so a level's own surfaces
//!   and an object without a pose write nothing;
//! - `u_light_direct`, `u_light_indirect`, `u_light_position`,
//!   `u_light_falloff`, `u_gel_rows[4]`, `u_ce_point[6]`, `u_ce_light[5]`,
//!   `u_h2_fog[4]`, `u_prt[120]`, `u_prt_light`: the draw's light and fog;
//! - `shadow_c[49]`: c31 to c48 of Halo 2's shadow and gel passes, by their own
//!   numbers.
//!
//! The eye, the view's axes and the size of the target come from the header of
//! the View row.
//!
//! **Equal depth.** Every stage of a surface works its position out by the
//! kit's own lines, from the same [`node_row`](NODE_ROW), so passes laid over
//! each other meet bit for bit.
//!
//! [`kit_vertex_stage`]: super::decorator_vertex_shaders_halo2::kit_vertex_stage

use std::fmt::Write as _;

use super::decorator_vertex_shaders_halo2::{OWN_DEPTH, StageEnds, dx9_outputs, unfed};
use super::vertex_stages::CLASSIFICATIONS;
use crate::link_dx9::{replace_reads, static_vertex_row, word_count};
use crate::shader_library::ShaderFile;

/// How a stage's vertices get into the world.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    /// By the placement alone.
    World,
    /// By the mesh's one node, then the placement.
    Rigid,
    /// By their weighted nodes, then the placement.
    Skinned,
}

// ---------------------------------------------------------------- Halo 2

/// The `vertex_shader` tags that draw surfaces, and how many geometry
/// classifications each has. The lightmap passes of a level
/// ([`BAKED_LIGHTMAPS`]) have seven.
pub(super) const HALO2_SURFACES: [(&str, usize); 53] = [
    ("transparent_generic_default", 7),
    ("transparent_generic_reflection", 7),
    ("transparent_generic_offset", 7),
    ("stencil_env_bumped_tangentspace", 7),
    ("lightmap_dynamic_tex_detail", 7),
    ("lightmap_dynamic_tex_env", 7),
    ("lightmap_dynamic_tex_mark", 7),
    ("lightmap_dynamic_tex_env_stencil", 7),
    ("lightmap_dynamic_tex_mark_stencil", 7),
    ("lightmap_dynamic_tex_stencil", 7),
    ("lightmap_dynamic_env", 7),
    ("lightmap_dynamic", 7),
    ("lightmap_dynamic_tex", 7),
    ("lightmap_dynamic_tex_detail_blend", 7),
    ("hologram", 7),
    ("texture_camera", 7),
    ("transparent_active_camo_viewer_normal", 7),
    ("prt", 3),
    ("prt_lightmap", 3),
    ("stencil_texture", 7),
    ("stencil_emissive", 7),
    ("stencil_env", 7),
    ("lightaccum_sphere_diffuse_tex", 7),
    ("lightaccum_sphere_diffuse", 7),
    ("lightaccum_sphere_diffuse_tex_detail", 7),
    ("lightaccum_frustum_no_specular_gel_tex", 7),
    ("lightaccum_frustum_no_specular_gel", 7),
    ("lightaccum_frustum_no_specular_gel_tex_detail", 7),
    ("stencil_light_specular_tangentspace_sphere", 7),
    ("lightaccum_frustum_tex", 7),
    ("lightaccum_frustum", 7),
    ("lightaccum_frustum_tex_detail", 7),
    ("lightaccum_frustum_no_specular_tex", 7),
    ("lightaccum_frustum_tex_first_person", 7),
    ("lightaccum_frustum_no_specular_tex_detail", 7),
    ("lightaccum_frustum_tex_first_person_detail", 7),
    ("lightaccum_frustum_tex_first_person_change_color", 7),
    ("lightaccum_frustum_no_specular", 7),
    ("water_edge_blend", 1),
    ("lightmap_dynamic_tex_change_color", 7),
    ("lightmap_dynamic_tex_change_color_env", 7),
    ("lightmap_dynamic_tex_change_color_default", 7),
    ("stencil_env_super_fast", 7),
    ("transparent_simple_world", 1),
    ("water_pool", 2),
    ("water_pool_static", 2),
    ("water_static", 2),
    ("shadow_buffer_generation", 7),
    ("shadow_buffer_generation_lightmap", 7),
    ("shadow_buffer_application_3tap", 7),
    ("shadow_buffer_application_1tap", 7),
    ("shadow_buffer_application_lightmap", 7),
    ("fog_planar", 7),
];

/// How the lightmap passes of a level begin.
pub(super) const BAKED_LIGHTMAPS: [&str; 2] = ["lightmap_perpixel", "lightmap_pervertex"];

/// A surface's vertex shader of Halo 2, for one kind of vertex.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Halo2Surface {
    /// The tag.
    path: String,
    /// Its name without the ending of a sky's.
    stem: String,
    form: Form,
    /// Which of the tag's codes.
    code: usize,
    /// A `*_sky` shader: its vertices are on the far plane.
    pub(super) far: bool,
}

impl Halo2Surface {
    /// `None`: the tag draws no surface.
    pub(super) fn of(path: &str, form: Form) -> Option<Self> {
        let leaf = super::vertex_stages::leaf(path);
        let far = leaf.ends_with("_sky");
        let stem = leaf.trim_end_matches("_sky").to_owned();
        let codes = HALO2_SURFACES.iter().find(|(name, _)| *name == stem).map(|(_, codes)| *codes);
        let codes = codes.or_else(|| BAKED_LIGHTMAPS.iter().any(|prefix| stem.starts_with(prefix)).then_some(7))?;
        // Of a shader without a code for the vertices, the one for vertices in
        // the world does the same with vertices that are brought there first.
        let code = match form {
            Form::World => 0,
            Form::Rigid if codes > 1 => 1,
            Form::Skinned if codes > 6 => 6,
            Form::Rigid | Form::Skinned => 0,
        };
        Some(Self { path: path.to_owned(), stem, form, code, far })
    }

    pub(super) fn file(&self) -> ShaderFile {
        ShaderFile::Tag { group: *b"vrtx", name: self.path.clone(), field: CLASSIFICATIONS[self.code].1 }
    }

    /// Whether `Cn0` to `Cn9` hold a map's scale and offset instead of a
    /// transform's two rows.
    pub(super) fn uses_scale_rows(&self) -> bool {
        !matches!(self.stem.as_str(), "transparent_generic_default" | "transparent_generic_reflection" | "transparent_generic_offset")
    }

    /// Whether they also carry lone values, which a pass gives by component.
    pub(super) fn takes_row_values(&self) -> bool {
        matches!(self.stem.as_str(), "transparent_active_camo_viewer_normal" | "transparent_generic_offset" | "prt" | "prt_lightmap")
    }

    /// The stage of the translated `text`.
    pub(super) fn stage(&self, text: &str) -> Result<String, String> {
        let camouflage = self.stem == "transparent_active_camo_viewer_normal";
        // They put a caster into a map of the light's, not into the view.
        let caster = self.stem.starts_with("shadow_buffer_generation");
        let ends = if caster {
            StageEnds { turned: false, after: "" }
        } else if camouflage {
            // The shader reads the frame behind it by the game's rows, which
            // run down, and a target's run up.
            StageEnds { turned: false, after: "    v_tc2 = vec4(-v_tc2.xy, 1.0 - v_tc2.z, v_tc2.w);\n" }
        } else {
            StageEnds { turned: true, after: "" }
        };
        let feed = Feed {
            form: self.form,
            // The code for vertices in the world has no nodes of its own.
            brought: self.code == 0,
            node_index: "node_indices() / 255.0",
            // No mesh has both: `prt_lightmap` adds its vertices' own light to
            // the transferred, and those of an object with transfer have none.
            color: if self.stem.starts_with("prt") { "vec4(0.0, 0.0, 0.0, 1.0)" } else { "vec4(a_lightmap_color, 1.0)" },
            page: true,
        };
        bound(text, &feed, &ends, &mut |row| match row {
            Register::Fixed(row) => self.register(row),
            // A pass's nodes are at c50, its transfer's clusters at c70.
            Register::Computed { row, base: 50..=52 } => Some(format!("node_row(int({row}) - 50)")),
            Register::Computed { row, base: 70..=74 } => Some(format!("u_prt[int({row}) - 70]")),
            Register::Computed { .. } => None,
        })
    }

    /// What the game has in register `row` (the view's: MCC Sapien
    /// `0xA6E660`).
    fn register(&self, row: u32) -> Option<String> {
        let sphere = self.stem.starts_with("lightaccum_sphere_") || self.stem == "stencil_light_specular_tangentspace_sphere";
        let water = matches!(self.stem.as_str(), "water_pool" | "water_pool_static" | "water_static");
        let shadow = self.stem.starts_with("shadow_buffer_");
        let lit = self.stem.starts_with("lightmap_") || self.stem == "stencil_texture";
        Some(match row {
            // The shaders work out where they are on the screen for the game's
            // rows, which run down. With this row turned they get the target's
            // own, and the position is turned back after them.
            1 if self.stem != "transparent_active_camo_viewer_normal" => "(-baboon_view_row(1))".to_owned(),
            0..=3 => format!("baboon_view_row({row})"),
            4 => "vec4(view_right(), 1.0)".to_owned(),
            5 => "vec4(view_up(), 0.5)".to_owned(),
            6 => "vec4(view_back(), 2.0)".to_owned(),
            7 => "vec4(baboon_draw_eye.xyz, 767.8125)".to_owned(),
            // From the clip position to the place on the screen.
            8 => "vec4(0.5, 0.0, 0.0, 0.5)".to_owned(),
            9 => "vec4(0.0, -0.5, 0.0, 0.5)".to_owned(),
            10 => OWN_DEPTH.to_owned(),
            12..=15 => format!("u_h2_fog[{}]", row - 12),
            // The secondary atmospheric fog, which only this shader reads.
            16 if self.stem == "fog_planar" => "u_h2_secondary_fog".to_owned(),
            31..=48 if shadow => format!("shadow_c[{row}]"),
            21..=25 if water => format!("water_row({})", row - 21),
            26 if lit => "u_light_direct".to_owned(),
            27 if lit => "u_light_indirect".to_owned(),
            18..=27 => format!("u_texture_rows[{}]", row - 18),
            31 | 32 => "vec4(u_light_position.xyz, 1.0)".to_owned(),
            33 | 34 => format!("u_gel_rows[{}]", row - 33),
            35 if sphere => "vec4(0.0, 0.0, 0.0, u_light_falloff.x)".to_owned(),
            35 | 36 => format!("u_gel_rows[{}]", row - 33),
            50..=52 => format!("node_row({})", row - 50),
            68 => "u_prt_light".to_owned(),
            // The scale of the packed weights, and the rows of a cluster.
            69 => "vec4(1.0, 4.0, 0.0, 0.0)".to_owned(),
            // The scale and offset of a packed position and texcoord: ours are
            // whole.
            170 => "vec4(1.0, 1.0, 1.0, 0.0)".to_owned(),
            171 => "vec4(0.0)".to_owned(),
            172 => "vec4(1.0, 1.0, 0.0, 0.0)".to_owned(),
            202..=207 => format!("u_tints[{}]", row - 202),
            _ => return None,
        })
    }
}

// --------------------------------------------------------------- Halo CE

/// The passes of Halo CE's surfaces, without the `_m` of a file for skinned
/// vertices: the kit's file for vertices in the world and the one for skinned.
/// Without the first, the second does the same with one node, the placement.
///
/// `model.vsh` is `model_fogged.vsh` without the planar fog in the first
/// color's alpha, which is 0 where the view has no such fog, so the second
/// draws all models.
pub(super) const HALO1_SURFACES: [(&str, Option<&str>, &str); 18] = [
    ("model", None, "model_fogged"),
    ("environment_fog_screen", Some("environment_fog_screen"), "model_fog_screen"),
    ("model_fog_screen", Some("environment_fog_screen"), "model_fog_screen"),
    ("model_active_camouflage", None, "model_active_camouflage"),
    ("transparent_generic", Some("transparent_generic"), "transparent_generic_m"),
    ("transparent_generic_reflection", Some("transparent_generic_reflection"), "transparent_generic_reflection_m"),
    ("transparent_generic_object_centered", Some("transparent_generic_object_centered"), "transparent_generic_object_centered_m"),
    ("transparent_generic_viewer_centered", Some("transparent_generic_viewer_centered"), "transparent_generic_viewer_centered_m"),
    ("transparent_generic_screenspace", Some("transparent_generic_screenspace"), "transparent_generic_screenspace_m"),
    ("transparent_generic_lit", None, "transparent_generic_lit_m"),
    ("transparent_glass_diffuse_light", Some("transparent_glass_diffuse_light"), "transparent_glass_diffuse_light_m"),
    ("transparent_glass_tint", Some("transparent_glass_tint"), "transparent_glass_tint_m"),
    ("transparent_glass_reflection_flat", Some("transparent_glass_reflection_flat"), "transparent_glass_reflection_flat_m"),
    ("transparent_glass_reflection_bumped", Some("transparent_glass_reflection_bumped"), "transparent_glass_reflection_bumped_m"),
    ("transparent_meter", Some("transparent_meter"), "transparent_meter_m"),
    ("transparent_plasma", None, "transparent_plasma_m"),
    ("transparent_water_opacity", Some("transparent_water_opacity"), "transparent_water_opacity_m"),
    ("transparent_water_reflection", Some("transparent_water_reflection"), "transparent_water_reflection_m"),
];

/// A surface's vertex shader of Halo CE, for one kind of vertex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Halo1Surface {
    stem: &'static str,
    /// The kit's file, without its folder and extension.
    pub(super) file: &'static str,
    form: Form,
    /// Whether the file is the one for vertices in the world.
    in_world: bool,
    /// Whether the surface has a lightmap page, and its texcoords with it.
    page: bool,
}

impl Halo1Surface {
    /// `None`: the file draws no surface.
    pub(super) fn of(stem: &str, skinned: bool) -> Option<Self> {
        let &(stem, world, model) = HALO1_SURFACES.iter().find(|(known, ..)| *known == stem)?;
        let (file, form) = if skinned { (model, Form::Skinned) } else { (world.unwrap_or(model), Form::World) };
        Some(Self { stem, file, form, in_world: !skinned && world.is_some(), page: false })
    }

    pub(super) fn on_page(self) -> Self {
        Self { page: true, ..self }
    }

    /// The stage of the translated `text`.
    pub(super) fn stage(&self, text: &str) -> Result<String, String> {
        // `T2.y` bends the frame behind the surface by the game's rows, which
        // run down, and a target's run up.
        let after = if self.stem == "model_active_camouflage" { "    v_tc2.y = -v_tc2.y;\n" } else { "" };
        let feed = Feed { form: self.form, brought: self.in_world, node_index: "node_indices()", color: "vec4(1.0)", page: self.page };
        bound(text, &feed, &StageEnds { turned: false, after }, &mut |row| match row {
            Register::Fixed(row) => self.register(row),
            Register::Computed { row, base: 29..=31 } => Some(format!("node_row(int({row}) - 29)")),
            Register::Computed { .. } => None,
        })
    }

    /// What the game has in register `row`
    /// (`rasterizer_dx9_vsh_constants.h`).
    fn register(&self, row: u32) -> Option<String> {
        let own = match row {
            // The view (MCC Sapien `0x4C2990`), and the fog's gradients and
            // densities, with the rows of a node.
            0..=3 => return Some(format!("baboon_view_row({row})")),
            4 => return Some("vec4(baboon_draw_eye.xyz, 2.0)".to_owned()),
            5 => return Some("vec4(-view_back(), 0.5)".to_owned()),
            6..=8 => return Some(format!("u_gel_rows[{}]", row - 6)),
            9 => return Some("vec4(u_texture_rows[9].xyz, 3.0)".to_owned()),
            27 => "vec4(view_right(), 0.0)",
            28 => "vec4(view_up(), 0.0)",
            _ => match self.stem {
                "model" => match row {
                    10 => "vec4(u_texture_rows[2].xy, 0.0, u_texture_rows[3].y)",
                    11 => "u_texture_rows[0]",
                    12 => "vec4(u_texture_rows[1].xy, u_texture_rows[3].x, u_texture_rows[1].w)",
                    13 => "faded(u_tints[0])",
                    14 => "faded(u_tints[1])",
                    _ => return light_register(row),
                },
                "model_active_camouflage" => match row {
                    // The reach of the bend, and a pixel of the target.
                    10 => "vec4(u_texture_rows[0].xy, 1.0 / baboon_draw_params.y, 1.0 / baboon_draw_params.z)",
                    12 => "u_texture_rows[1]",
                    _ => return None,
                },
                "environment_fog_screen" | "model_fog_screen" => match row {
                    10 => "u_texture_rows[1]",
                    11 => "vec4(u_texture_rows[0].x, 0.0, 0.0, 0.0)",
                    12 => "vec4(0.0, u_texture_rows[0].y, 0.0, 0.0)",
                    _ => return None,
                },
                "transparent_glass_diffuse_light" => match row {
                    10 => "u_texture_rows[2]",
                    _ => return light_register(row),
                },
                "transparent_glass_tint" | "transparent_glass_reflection_flat" => match row {
                    10 => "u_texture_rows[2]",
                    12 => GLASS_NUMBERS,
                    _ => return None,
                },
                "transparent_glass_reflection_bumped" | "transparent_water_reflection" => match row {
                    // The map's own scale, and what moves it.
                    10 => {
                        "vec4(u_texture_rows[0].xy * u_texture_rows[2].xy, u_texture_rows[0].zw * u_texture_rows[2].xy + u_texture_rows[2].zw)"
                    }
                    12 => GLASS_NUMBERS,
                    _ => return None,
                },
                "transparent_meter" => match row {
                    11 => "vec4(1.0, 0.0, 0.0, 0.0)",
                    12 => "vec4(0.0, 1.0, 0.0, 0.0)",
                    _ => return None,
                },
                "transparent_plasma" => match row {
                    11 => "u_texture_rows[6]",
                    12 => "u_texture_rows[7]",
                    13..=18 => return Some(format!("u_texture_rows[{}]", row - 13)),
                    _ => return None,
                },
                // `transparent_generic*`. The maps' transforms are eight rows
                // from c13, written last (MCC Sapien `0x7B1800`), so they
                // stand over the two point lights that the group's lighting
                // put at c15 to c20 (`0x4C2690`). `transparent_generic_lit_m`
                // takes them for those lights, as the game does.
                _ => match row {
                    12 => "vec4(0.0, 0.0, u_texture_rows[8].x, 0.0)",
                    13..=20 => return Some(format!("u_texture_rows[{}]", row - 13)),
                    21..=25 => return Some(format!("u_ce_light[{}]", row - 21)),
                    _ => return None,
                },
            },
        };
        Some(own.to_owned())
    }
}

/// `C_GLASS_ZERO` and `C_GLASS_ONE` of c12.
const GLASS_NUMBERS: &str = "vec4(0.0, 1.0, 0.0, 0.0)";

/// The lights of a model or a pane: two point lights of three rows (the place
/// and one over the radius squared, the direction and `spot a`, the color and
/// `spot b`), two distant ones (the direction, the color), the ambient color.
fn light_register(row: u32) -> Option<String> {
    Some(match row {
        15..=20 => format!("u_ce_point[{}]", row - 15),
        21 => "u_light_direct".to_owned(),
        22..=24 => format!("u_texture_rows[{}]", row - 17),
        25 => "u_texture_rows[4]".to_owned(),
        _ => return None,
    })
}

// --------------------------------------------------------------- binding

/// A register a stage reads.
enum Register<'a> {
    Fixed(u32),
    /// By a computed row, from register `base` on.
    Computed { row: &'a str, base: u32 },
}

/// How the inputs of a stage are filled.
struct Feed {
    form: Form,
    /// Whether the vertices are brought into the world before the stage.
    brought: bool,
    /// The node indices as the shader multiplies them.
    node_index: &'static str,
    /// `COLOR0`.
    color: &'static str,
    /// Whether the mesh has the texcoords of a lightmap page.
    page: bool,
}

impl Feed {
    /// The value for the input `semantic`, a `vec4`. `None`: no mesh has one.
    fn value(&self, semantic: &str) -> Option<&'static str> {
        Some(match semantic {
            "POSITION0" if self.brought => "vec4(brought_point(), 1.0)",
            "POSITION0" => "vec4(a_position, 1.0)",
            "NORMAL0" if self.brought => "vec4(brought(mesh_axis(a_normal, vec3(0.0, 0.0, 1.0))), 1.0)",
            "NORMAL0" => "vec4(mesh_axis(a_normal, vec3(0.0, 0.0, 1.0)), 1.0)",
            "TANGENT0" if self.brought => "vec4(brought(mesh_axis(a_tangent, vec3(1.0, 0.0, 0.0))), 1.0)",
            "TANGENT0" => "vec4(mesh_axis(a_tangent, vec3(1.0, 0.0, 0.0)), 1.0)",
            "BINORMAL0" if self.brought => "vec4(brought(mesh_axis(a_binormal, vec3(0.0, 1.0, 0.0))), 1.0)",
            "BINORMAL0" => "vec4(mesh_axis(a_binormal, vec3(0.0, 1.0, 0.0)), 1.0)",
            "TEXCOORD0" => "vec4(a_texcoord, 0.0, 1.0)",
            "BLENDINDICES0" => self.node_index,
            "BLENDWEIGHT0" => "node_weights()",
            "TEXCOORD1" if self.page => "vec4(a_lightmap_texcoord, 0.0, 1.0)",
            "COLOR0" => self.color,
            // The way a lightmap's light comes in.
            "COLOR1" => "vec4(a_incident_radiosity, 1.0)",
            "TEXCOORD6" => "vec4(floor(a_prt_cluster + 0.5), 0.0, 0.0, 1.0)",
            "TEXCOORD7" => "a_prt_weights",
            _ => return None,
        })
    }
}

/// The translated `text` with its registers and inputs in place.
fn bound(text: &str, feed: &Feed, ends: &StageEnds<'_>, register: &mut dyn FnMut(Register<'_>) -> Option<String>) -> Result<String, String> {
    let mut unknown = None;
    let mut source = String::with_capacity(text.len());
    let mut before = String::new();
    for line in text.lines() {
        if line.starts_with("uniform vec4 c[") {
            continue;
        }
        let input = line.strip_prefix("in ").and_then(|input| input.strip_suffix(';')).and_then(|input| input.split_once(' '));
        let Some((ty, name)) = input else {
            let _ = writeln!(source, "{line}");
            continue;
        };
        let part = match ty {
            "vec4" => "",
            "vec3" => ".xyz",
            "vec2" => ".xy",
            "float" => ".x",
            _ => return Err(format!("an input of {ty}: {name}")),
        };
        let _ = writeln!(source, "{ty} {name};");
        let _ = match name.strip_prefix("a_").and_then(|semantic| feed.value(semantic)) {
            Some(value) => writeln!(before, "    {name} = ({value}){part};"),
            None => writeln!(before, "    {name} = {};", unfed(ty)),
        };
    }
    let source = replace_reads(&source, "c", true, &mut |row| {
        let row = row.unwrap_or_default();
        let read = match static_vertex_row(row) {
            Some(row) => register(Register::Fixed(row)),
            None => last_number(row).and_then(|base| register(Register::Computed { row, base })),
        };
        read.unwrap_or_else(|| {
            unknown.get_or_insert_with(|| format!("c[{row}] is no register the game fills for this shader"));
            "vec4(0.0)".to_owned()
        })
    })?;
    if let Some(unknown) = unknown {
        return Err(unknown);
    }
    let stage = dx9_outputs(source, &before, ends);
    let pieces = pieces(&stage, feed.form);
    let used = format!("{pieces}{stage}");
    let mut whole = String::with_capacity(used.len() + 512);
    for (ty, name) in MESH {
        if word_count(&used, name) > 0 {
            let _ = writeln!(whole, "in {ty} {name};");
        }
    }
    whole.push_str(&used);
    Ok(whole)
}

/// The register a computed row counts from: the last of its numbers that is
/// not 0, as `(l_a0.x + (29 + 0))` has it.
fn last_number(row: &str) -> Option<u32> {
    let words = row.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'));
    let numbers = words.filter_map(|word| word.split('.').next().filter(|whole| !whole.is_empty())?.parse::<u32>().ok());
    let numbers: Vec<u32> = numbers.collect();
    let base = numbers.iter().rposition(|number| *number >= 29)?;
    Some(numbers[base..].iter().sum())
}

/// What a mesh has.
const MESH: [(&str, &str); 12] = [
    ("vec3", "a_position"),
    ("vec3", "a_normal"),
    ("vec2", "a_texcoord"),
    ("vec3", "a_tangent"),
    ("vec3", "a_binormal"),
    ("vec4", "a_node_indices"),
    ("vec4", "a_node_weights"),
    ("vec2", "a_lightmap_texcoord"),
    ("vec3", "a_incident_radiosity"),
    ("vec3", "a_lightmap_color"),
    ("float", "a_prt_cluster"),
    ("vec4", "a_prt_weights"),
];

/// The uniforms and functions `text` reads, and those they read in turn.
fn pieces(text: &str, form: Form) -> String {
    let nodes = match form {
        Form::World => WORLD_ROW,
        Form::Rigid => RIGID_ROW,
        Form::Skinned => NODE_ROW,
    };
    let brought = match form {
        Form::World => WORLD_BROUGHT,
        Form::Rigid | Form::Skinned => NODES_BROUGHT,
    };
    let brought_row = if form == Form::Skinned { SKINNED_BROUGHT_ROW } else { RIGID_BROUGHT_ROW };
    let weights = if form == Form::Skinned { NODE_WEIGHTS } else { NO_WEIGHTS };
    let all: [(&[&str], &str); 26] = [
        (&["u_texture_rows"], "uniform vec4 u_texture_rows[10];"),
        (&["u_tints"], "uniform vec4 u_tints[6];"),
        (&["water_row"], WATER_ROW),
        (&["shadow_c"], "uniform vec4 shadow_c[49];"),
        (&["u_light_direct"], "uniform vec4 u_light_direct;"),
        (&["u_light_indirect"], "uniform vec4 u_light_indirect;"),
        (&["u_light_position"], "uniform vec4 u_light_position;"),
        (&["u_light_falloff"], "uniform vec4 u_light_falloff;"),
        (&["u_gel_rows"], "uniform vec4 u_gel_rows[4];"),
        (&["u_ce_light"], "uniform vec4 u_ce_light[5];"),
        (&["u_ce_point"], "uniform vec4 u_ce_point[6];"),
        (&["u_h2_fog"], "uniform vec4 u_h2_fog[4];"),
        (&["u_h2_secondary_fog"], "uniform vec4 u_h2_secondary_fog;"),
        (&["u_prt_light"], "uniform vec4 u_prt_light;"),
        // Thirty clusters of four rows, c70 to c189.
        (&["u_prt"], "uniform vec4 u_prt[120];"),
        (&["view_back"], VIEW_BACK),
        (&["view_right"], VIEW_RIGHT),
        (&["view_up"], VIEW_UP),
        (&["mesh_axis"], MESH_AXIS),
        (&["given", "turned"], TURNED),
        (&["object_row", "u_object"], OBJECT_ROW),
        (&["faded"], FADED),
        (&["node_indices", "node_weights"], weights),
        (&["node_row"], nodes),
        (&["brought_row"], brought_row),
        (&["brought_point", "brought"], brought),
    ];
    let mut wanted: Vec<&str> = Vec::new();
    // A piece only reads those before it.
    for (names, piece) in all.iter().rev() {
        let read = |name: &&str| word_count(text, name) > 0 || wanted.iter().any(|piece| word_count(piece, name) > 0);
        if names.iter().any(read) {
            wanted.push(*piece);
        }
    }
    let mut out = String::new();
    for piece in wanted.iter().rev() {
        let _ = writeln!(out, "{}", piece.trim_end());
    }
    out
}

/// c21 to c25 of a draw of a `water` shader: what `0x8120C0` writes from the
/// active BSP's first water definition after the pass's own constants (MCC
/// Sapien `0x812340`, called by the section draw at `0xAA8234`). A draw
/// without them leaves them 0 (c21's `w` is ½ in any), and the pass's own
/// `Cn3` to `Cn7` stand there. `water_pool` then takes the definition's
/// center for its sun, as in the game.
const WATER_ROW: &str = "uniform vec4 u_water_rows[5];
vec4 water_row(int at) {
    return u_water_rows[0].w != 0.0 ? u_water_rows[at] : u_texture_rows[3 + at];
}";

/// The view's axes, out of its matrix. `w` is the distance along the view; a
/// parallel view has none, and looks along what its other two axes span.
const VIEW_BACK: &str = "vec3 view_back() {
    mat4 view = baboon_draw_view_projection;
    vec3 ahead = vec3(view[0].w, view[1].w, view[2].w);
    if (dot(ahead, ahead) > 0.0) {
        return -normalize(ahead);
    }
    return normalize(cross(vec3(view[0].x, view[1].x, view[2].x), vec3(view[0].y, view[1].y, view[2].y)));
}";

const VIEW_RIGHT: &str = "vec3 view_right() {
    mat4 view = baboon_draw_view_projection;
    vec3 back = view_back();
    vec3 across = vec3(view[0].x, view[1].x, view[2].x);
    return normalize(across - back * dot(across, back));
}";

const VIEW_UP: &str = "vec3 view_up() {
    mat4 view = baboon_draw_view_projection;
    vec3 back = view_back();
    vec3 up = vec3(view[0].y, view[1].y, view[2].y);
    return normalize(up - back * dot(up, back));
}";

/// An axis of the vertex. The stages divide by its length, and a mesh made
/// here may have none.
const MESH_AXIS: &str = "vec3 mesh_axis(vec3 own, vec3 without) {
    return dot(own, own) > 0.00000001 ? own : without;
}";

const TURNED: &str = "bool given(vec4 a, vec4 b, vec4 c) {
    return dot(a, a) + dot(b, b) + dot(c, c) > 0.0;
}
vec3 turned(vec4 x, vec4 y, vec4 z, vec3 value) {
    vec3 along = vec3(dot(x.xyz, value), dot(y.xyz, value), dot(z.xyz, value));
    float squared = dot(along, along);
    return squared > 0.0 ? along * inversesqrt(squared) : along;
}";

/// Row `lane` of the placement.
const OBJECT_ROW: &str = "uniform vec4 u_object[3];
vec4 object_row(int lane) {
    if (given(u_object[0], u_object[1], u_object[2])) {
        return u_object[lane];
    }
    return vec4(lane == 0 ? 1.0 : 0.0, lane == 1 ? 1.0 : 0.0, lane == 2 ? 1.0 : 0.0, 0.0);
}";

/// The reflection's tint with its fade, once for the whole object, by the
/// depth of its middle (MCC Sapien `0x61EEF0`: `+180` to `+188` of the draw's
/// data), so a large vehicle does not lose it part by part.
const FADED: &str = "uniform vec4 u_object_center;
vec4 faded(vec4 tint) {
    vec2 range = u_texture_rows[8].xy;
    if (range.x == 0.0) {
        return tint;
    }
    vec3 center = u_object_center.w > 0.0 ? u_object_center.xyz : vec3(u_object[0].w, u_object[1].w, u_object[2].w);
    float along = dot(view_back(), baboon_draw_eye.xyz - center);
    return vec4(tint.rgb, tint.a * clamp((along - range.x) / (range.y - range.x), 0.0, 1.0));
}";

/// The nodes of a vertex. One without any has node -1, which is none.
const NODE_WEIGHTS: &str = "vec4 node_weights() {
    float total = dot(a_node_weights, vec4(1.0));
    return total > 0.0001 ? a_node_weights / total : vec4(1.0, 0.0, 0.0, 0.0);
}
vec4 node_indices() {
    float total = dot(a_node_weights, vec4(1.0));
    return total > 0.0001 ? floor(a_node_indices + 0.5) * vec4(greaterThan(a_node_weights, vec4(0.0))) : vec4(-1.0);
}";

/// Of a mesh without weights.
const NO_WEIGHTS: &str = "vec4 node_weights() {
    return vec4(1.0, 0.0, 0.0, 0.0);
}
vec4 node_indices() {
    return vec4(-1.0);
}";

/// Row `at` of the nodes' matrices, three for each, with the placement in
/// them, as the game has them. From -3 on, those of no node.
///
/// Sixty-four nodes: the games have 63 at most (`NODEMATRIX_COUNT` of
/// `rasterizer_dx9_vsh_constants.h`).
const NODE_ROW: &str = "uniform vec4 u_bones[192];
vec4 node_row(int at) {
    int lane = at < 0 ? at + 3 : at % 3;
    vec4 placed = object_row(lane);
    if (at < 0 || !given(u_bones[0], u_bones[1], u_bones[2])) {
        return placed;
    }
    int first = at - lane;
    return placed.x * u_bones[first] + placed.y * u_bones[first + 1] + placed.z * u_bones[first + 2] + vec4(0.0, 0.0, 0.0, placed.w);
}";

/// [`NODE_ROW`] for a mesh of one node.
const RIGID_ROW: &str = "uniform vec4 u_bones[3];
vec4 node_row(int at) {
    vec4 placed = object_row(at < 0 ? at + 3 : at % 3);
    if (at < 0 || !given(u_bones[0], u_bones[1], u_bones[2])) {
        return placed;
    }
    return placed.x * u_bones[0] + placed.y * u_bones[1] + placed.z * u_bones[2] + vec4(0.0, 0.0, 0.0, placed.w);
}";

/// [`NODE_ROW`] for a mesh without nodes.
const WORLD_ROW: &str = "vec4 node_row(int at) {
    return object_row(at < 0 ? at + 3 : at % 3);
}";

const RIGID_BROUGHT_ROW: &str = "vec4 brought_row(int lane) {
    return node_row(lane);
}";

/// The weighted nodes as the kit's codes for skinned vertices add them up.
const SKINNED_BROUGHT_ROW: &str = "vec4 brought_row(int lane) {
    vec4 nodes = node_indices() * 3.0;
    vec4 weights = node_weights();
    vec4 sum = weights.w * node_row(int(nodes.w) + lane);
    sum = (weights.z * node_row(int(nodes.z) + lane)) + sum;
    sum = (weights.y * node_row(int(nodes.y) + lane)) + sum;
    float rest = -weights.y + (-weights.z + (-weights.w + 1.0));
    return (rest * node_row(int(nodes.x) + lane)) + sum;
}";

/// Vertices by their nodes, for a stage that has none.
const NODES_BROUGHT: &str = "float brought_lane(vec4 by) {
    return (a_position.x * by.x + a_position.y * by.y + a_position.z * by.z) + by.w;
}
vec3 brought_point() {
    return vec3(brought_lane(brought_row(0)), brought_lane(brought_row(1)), brought_lane(brought_row(2)));
}
vec3 brought(vec3 axis) {
    return turned(brought_row(0), brought_row(1), brought_row(2), axis);
}";

/// The same by the placement, which a level's own surfaces do not have.
const WORLD_BROUGHT: &str = "float brought_lane(vec4 by) {
    return (a_position.x * by.x + a_position.y * by.y + a_position.z * by.z) + by.w;
}
vec3 brought_point() {
    if (!given(u_object[0], u_object[1], u_object[2])) {
        return a_position;
    }
    return vec3(brought_lane(u_object[0]), brought_lane(u_object[1]), brought_lane(u_object[2]));
}
vec3 brought(vec3 axis) {
    return given(u_object[0], u_object[1], u_object[2]) ? turned(u_object[0], u_object[1], u_object[2], axis) : axis;
}";

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows as the translator writes them.
    #[test]
    fn a_computed_row_counts_from_its_register() {
        for (row, base) in [
            ("(l_a0.x + 50)", 50),
            ("((l_a0.x + 70) + 3)", 73),
            ("int(((l_a0.x + 29.0) + 0.0))", 29),
            ("int((l_r10.x + float((29 + 2))))", 31),
        ] {
            assert_eq!(last_number(row), Some(base), "{row}");
        }
        assert_eq!(last_number("l_a0.x"), None);
    }

    /// A shader without a code for a mesh's vertices takes them in the world.
    #[test]
    fn a_surface_takes_the_code_for_its_vertices() {
        let code = |name: &str, form| Halo2Surface::of(name, form).map(|surface| (surface.code, surface.far));
        assert_eq!(code("rasterizer\\vertex_shaders_dx9\\transparent_generic_default_sky", Form::Skinned), Some((6, true)));
        assert_eq!(code("lightmap_pervertex_tex", Form::Rigid), Some((1, false)));
        assert_eq!(code("prt", Form::Skinned), Some((0, false)));
        assert_eq!(code("water_pool", Form::Rigid), Some((1, false)));
        assert_eq!(code("transparent_simple_world", Form::Rigid), Some((0, false)));
        assert_eq!(code("decorator", Form::World), None);
    }

    /// The game's register of each kind of value (MCC Sapien `0xA7ED5A`,
    /// `0xA7ECAB`, `0x8120C0`).
    #[test]
    fn halo_2_registers_are_the_games() {
        let read = |name: &str, row| Halo2Surface::of(name, Form::World).and_then(|surface| surface.register(row));
        assert_eq!(read("transparent_generic_default", 20).as_deref(), Some("u_texture_rows[2]"));
        assert_eq!(read("lightmap_dynamic_tex", 26).as_deref(), Some("u_light_direct"));
        assert_eq!(read("transparent_generic_offset", 26).as_deref(), Some("u_texture_rows[8]"));
        // `Vn11` to `Vn15` of a change-color lightmap are c203 to c207.
        assert_eq!(read("lightmap_dynamic_tex_change_color", 207).as_deref(), Some("u_tints[5]"));
        assert_eq!(read("water_static", 24).as_deref(), Some("water_row(3)"));
        assert_eq!(read("water_edge_blend", 24).as_deref(), Some("u_texture_rows[6]"));
        assert_eq!(read("shadow_buffer_application_1tap", 35).as_deref(), Some("shadow_c[35]"));
        assert_eq!(read("fog_planar", 14).as_deref(), Some("u_h2_fog[2]"));
        assert_eq!(read("fog_planar", 16).as_deref(), Some("u_h2_secondary_fog"));
        assert_eq!(read("prt", 16), None);
        assert_eq!(read("prt", 200), None);
    }

    /// The maps' transforms stand over the point lights (MCC Sapien
    /// `0x7B1800`); a model keeps them.
    #[test]
    fn halo_ce_registers_are_the_games() {
        let read = |name: &str, row| Halo1Surface::of(name, true).and_then(|surface| surface.register(row));
        assert_eq!(read("transparent_generic_lit", 15).as_deref(), Some("u_texture_rows[2]"));
        assert_eq!(read("transparent_generic_lit", 25).as_deref(), Some("u_ce_light[4]"));
        assert_eq!(read("model", 15).as_deref(), Some("u_ce_point[0]"));
        assert_eq!(read("model", 22).as_deref(), Some("u_texture_rows[5]"));
        assert_eq!(read("transparent_glass_tint", 12).as_deref(), Some(GLASS_NUMBERS));
    }
}
