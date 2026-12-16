//! Ares `render/render_patchy_fog`: Halo 3's patchy fog (`queue_patchy_fog`, MCC `0x18028431C`; the eight
//! sheets' constants are `render_patchy_fog.cpp:294-412`'s).

use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render::ExplicitMaterial;
use crate::render::render::Layer;
use crate::render::render::LayerMaterials;
use crate::render::render::LayerTargets;
use crate::render::render::attribute;
use crate::render::render::explicit_sampler_name;
use crate::render::render::missing_texture;
use crate::render::render::pick_kind;
use crate::render::render::push_f32s;
use std::sync::{Arc, Mutex};

use blam_tags::TagStruct;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::TextureKey;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use blam_sim::math::bounds::Aabb;
use blam_sim::math::bounds::IDENTITY_TRANSFORM;
use blam_sim::math::bounds::cross;
use blam_sim::math::bounds::dot;
use blam_sim::math::bounds::normalize;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render::render_mesh::VertexAttribute;
use crate::render::render_mesh::VertexFormat;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_mesh::VertexLayout;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
#[cfg(test)]
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use blam_shade::hlsl::emit::Stage;
use crate::render::views::render_player_view::BlockValue;
use crate::render::views::render_player_view::Halo3LevelState;
use crate::render::views::render_player_view::Halo3ViewGlobals;
use crate::render::views::render_player_view::halo3_global;
use crate::render::views::render_player_view::write_block;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Explicit;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
/// The patchy fog quad.
pub const PATCHY_FOG: DrawableTags = DrawableTags::PATCHY_FOG;

// ---------------------------------------------------------------- patchy fog

/// The skya root fields patchy fog reads (1-h3 D.1.1), by name: loose tags
/// carry older layouts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchyFogGlobals {
    pub fog_bitmap: Option<String>,
    pub texture_repeat_rate: f32,
    pub distance_between_sheets: f32,
    pub depth_fade_factor: f32,
    pub transparent_sort_distance: f32,
    /// `Transparent sort layer`, 0 (`invalid`) read as normal.
    pub sort_layer: SortLayer,
}

/// One atmosphere setting's patchy-fog fields (`Flags` bit 0 `Enable
/// Atmosphere`, bit 2 `Patchy Fog`; 1-h3 D.2.3).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchyFogSetting {
    pub enabled: bool,
    pub patchy: bool,
    pub sea_level: f32,
    pub sheet_density: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
}

pub fn flag_set(root: &TagStruct<'_>, field: &str, bit: u32, name: &str) -> bool {
    root.read_flag_names(field)
        .is_some_and(|flags| flags.iter().any(|(b, n)| *b == bit || n.eq_ignore_ascii_case(name)))
}

pub fn read_vector(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

impl PatchyFogGlobals {
    /// From a `sky_atm_parameters` root.
    pub fn read(skya: &TagStruct<'_>) -> Self {
        let layer = skya.read_int_any("Transparent sort layer").unwrap_or(0);
        PatchyFogGlobals {
            fog_bitmap: skya.read_tag_ref_path("Fog Bitmap").filter(|p| !p.is_empty()),
            texture_repeat_rate: skya.read_real("Texture repeat rate").unwrap_or(0.0),
            distance_between_sheets: skya.read_real("Distance between sheets").unwrap_or(0.0),
            depth_fade_factor: skya.read_real("Depth fade factor").unwrap_or(0.0),
            transparent_sort_distance: skya.read_real("Transparent sort distance").unwrap_or(0.0),
            sort_layer: match layer {
                1..=3 => SortLayer(layer as u8),
                _ => SortLayer::NORMAL,
            },
        }
    }
}

impl PatchyFogSetting {
    /// From an `atmosphere settings` element.
    pub fn read(setting: &TagStruct<'_>) -> Self {
        PatchyFogSetting {
            enabled: flag_set(setting, "Flags", 0, "Enable Atmosphere"),
            patchy: flag_set(setting, "Flags", 2, "Patchy Fog"),
            sea_level: setting.read_real("Sea Level").unwrap_or(0.0),
            sheet_density: setting.read_real("Sheet density").unwrap_or(0.0),
            full_intensity_height: setting.read_real("Full intensity height").unwrap_or(0.0),
            half_intensity_height: setting.read_real("Half intensity height").unwrap_or(0.0),
            wind_direction: read_vector(setting, "Wind direction"),
        }
    }

    /// Every `atmosphere settings` element of a skya root.
    pub fn read_all(skya: &TagStruct<'_>) -> Vec<Self> {
        skya.field("atmosphere settings")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|s| Self::read(&s)).collect())
            .unwrap_or_default()
    }
}

/// The weighted fields patchy fog reads (`s_weighted_atmosphere_parameters`
/// +0x58, +0x64..+0x70).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyFogWeighted {
    pub reference_datum_plane: f32,
    pub density: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
}

impl PatchyFogWeighted {
    /// `accumulate_atmosphere_settings` (MCC `0x1801C4F44`): for every
    /// enabled setting, `w ×` its sea level; the patchy fields only from
    /// settings flagged `Patchy Fog`. `weights` are the view's cluster
    /// weights by setting (B-6's atmosphere).
    pub fn accumulate(settings: &[PatchyFogSetting], weights: &[f32]) -> Self {
        let mut out = Self::default();
        for (setting, &w) in settings.iter().zip(weights) {
            if !setting.enabled {
                continue;
            }
            out.reference_datum_plane += w * setting.sea_level;
            if setting.patchy {
                out.density += w * setting.sheet_density;
                out.full_intensity_height += w * setting.full_intensity_height;
                out.half_intensity_height += w * setting.half_intensity_height;
                for k in 0..3 {
                    out.wind_direction[k] += w * setting.wind_direction[k];
                }
            }
        }
        out
    }

    /// Whether the callback draws (`render_patchy_fog.cpp:221-224`): density
    /// above 0.001 and a fog bitmap.
    pub fn draws(&self, globals: &PatchyFogGlobals) -> bool {
        self.density > 0.001 && globals.fog_bitmap.is_some()
    }
}

/// `c_patchy_fog`'s state for one view (D.5.3). The camera is still between
/// frames in the preview but for the user's moves and turns, which
/// `advance` takes as the engine's `get_relative_movement` does.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchyFogState {
    pub distance_to_first_sheet: f32,
    pub starting_sheet: u32,
    pub roll: f32,
    pub lateral: [f32; 100],
    pub vertical: [f32; 100],
    /// The last frame's eye, forward and up (`m_last_eye_position`,
    /// `m_last_forward`, `m_last_up`); `None` before the first frame.
    pub(crate) last: Option<([f32; 3], [f32; 3], [f32; 3])>,
}

impl Default for PatchyFogState {
    fn default() -> Self {
        Self { distance_to_first_sheet: 0.0, starting_sheet: 0, roll: 0.0, lateral: [0.0; 100], vertical: [0.0; 100], last: None }
    }
}

/// The view's near distance the sheets start at: the free camera's
/// (`blam_sim::camera::flying_camera`), the engine's `near_z`.
pub const PATCHY_FOG_NEAR: f32 = blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR;

/// Halo 3's `quaternion_to_euler_angles` (Ares `math/real_math.cpp`, MCC
/// `0x18018B1C0`) of `(i, j, k, w)`: `[yaw, pitch, roll]` in its own order,
/// `pitch` the turn about forward and `roll` the turn up or down (Halo 4
/// names them the other way round, `sky_atm::patchy_fog_halo4`).
pub fn halo3_quaternion_to_euler(q: [f32; 4]) -> [f32; 3] {
    let [x, y, z, w] = q;
    let (xx, yy, zz, ww) = (x * x, y * y, z * z, w * w);
    let yaw = (2.0 * (x * y + z * w)).atan2(xx - yy - zz + ww);
    let pitch = (2.0 * (z * y + x * w)).atan2(-xx - yy + zz + ww);
    let numerator = -2.0 * (z * x - y * w);
    let denominator = xx + yy + zz + ww;
    let roll = if denominator != 0.0 { (numerator / denominator).clamp(-1.0, 1.0).asin() } else { 0.0 };
    [yaw, pitch, roll]
}

/// `c_patchy_fog::get_relative_movement` (Ares `render_patchy_fog.cpp`,
/// MCC `0x1806B31B0`) then `find_euler_angles` (`0x1806B34E0`): the turn
/// from the last basis (`forward`, `up`) to this one, in the last basis, as
/// [`halo3_quaternion_to_euler`]'s angles.
pub fn halo3_relative_turn(last_forward: [f32; 3], last_up: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let last_left = cross(last_up, last_forward);
    let relative = |v: [f32; 3]| [dot(last_forward, v), dot(last_left, v), dot(last_up, v)];
    let (f, u) = (relative(forward), relative(up));
    let left = cross(u, f);
    let q = blam_sim::sky_atm::patchy_fog_halo4::matrix3x3_rotation_to_quaternion([f, left, u]);
    halo3_quaternion_to_euler(q)
}

impl PatchyFogState {
    /// One frame of `dt` seconds (D.5.3, `render_patchy_fog.cpp`): the eye's
    /// movement less the wind's drift, split along the view; the first
    /// sheet moves by the forward part and is kept within one sheet
    /// spacing of the near plane, whole sheets stepping the attribute index
    /// (mod 100); each sheet's noise offset moves by the sideways and
    /// upward parts over the spacing, and by the camera's turn since the
    /// last frame (`d_theta = −yaw`, `d_phi = −roll`, whole: Halo 3 and
    /// ODST (`atlas_tag_test` `0x14095C870`) damp nothing, unlike Reach and
    /// Halo 4) times the sheet's distance over the spacing, so a sheet's
    /// noise stays on the world as the camera turns; the turn about forward
    /// turns the texture basis (`m_roll −= pitch`). The first frame moves
    /// nothing (the engine's first frame from a cleared state reads the
    /// eye's offset from the origin and a half turn; the preview starts its
    /// sheets where it is [deviation, the still pictures]).
    pub fn advance(&mut self, view: &View, wind: [f32; 3], spacing: f32, dt: f32) {
        let spacing = spacing.max(1e-3);
        let forward = view.forward;
        let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
        let up = cross(right, forward);
        let (movement, turn) = match self.last {
            Some((eye, last_forward, last_up)) => (std::array::from_fn(|k| view.position[k] - eye[k]), halo3_relative_turn(last_forward, last_up, forward, up)),
            None => ([0.0; 3], [0.0; 3]),
        };
        self.last = Some((view.position, forward, up));
        let (d_theta, d_phi) = (-turn[0], -turn[2]);
        self.roll -= turn[1];
        let net: [f32; 3] = std::array::from_fn(|k| movement[k] - wind[k] * dt);
        let (forward_motion, upward_motion, rightward_motion) = (dot(net, forward), dot(net, up), dot(net, right));
        self.distance_to_first_sheet -= forward_motion;
        let near = PATCHY_FOG_NEAR;
        while self.distance_to_first_sheet < near {
            self.distance_to_first_sheet += spacing;
            self.starting_sheet = (self.starting_sheet + 1) % 100;
        }
        while self.distance_to_first_sheet > near + spacing {
            self.distance_to_first_sheet -= spacing;
            self.starting_sheet = (self.starting_sheet + 99) % 100;
        }
        let (c, s) = (self.roll.cos(), self.roll.sin());
        let basis = [c, s, -s, c];
        for i in 0..8 {
            let attr = ((self.starting_sheet + i) % 100) as usize;
            let scale = (self.distance_to_first_sheet + i as f32 * spacing) / spacing;
            self.lateral[attr] += (rightward_motion / spacing) * basis[0] + (upward_motion / spacing) * basis[2];
            self.vertical[attr] += (rightward_motion / spacing) * basis[1] + (upward_motion / spacing) * basis[3];
            self.lateral[attr] += scale * d_theta * basis[0] + scale * d_phi * basis[2];
            self.vertical[attr] += scale * d_theta * basis[1] + scale * d_phi * basis[3];
        }
    }
}

/// `inverse_z_transform` for `view`'s projection: with clip `z = A·z_e + B`,
/// `w = C·z_e + D` (OpenGL eye space, looking down −z), the shader's
/// `t = xy·depth + zw; view_z = t.x / −t.y` gives the distance `−z_e` when
/// `xyzw = (D, −C, −B, A)`. For the free camera's reversed infinite
/// projection that is `(0, 1, −near, 0)`: distance `near / depth`.
pub fn inverse_z_transform(view: &View) -> [f32; 4] {
    let p = &view.projection;
    let (a, b, c, d) = (p[2][2], p[3][2], p[2][3], p[3][3]);
    [d, -c, -b, a]
}

/// `window_pixel_bounds`: the quad's corner (`texcoord`, +y at the top of
/// the view) to the scene depth's texture coordinate. The window is the
/// whole screen, so the centre is 0.5 and the half extents 0.5
/// (`render_patchy_fog.cpp` builds them from the window's pixel rectangle;
/// its +0.5-pixel term is D3D9's texel centre, which wgpu does not have).
/// The engine's `w` is −0.5: D3D's texture row 0 is the top of the
/// screen. Here the passes turn clip y over (`halo3_view_projection`), so
/// the targets hold the picture in GL row order, the top of the view at
/// the last row, and `w` is +0.5. With the engine's sign the fog read the
/// depth of the row mirrored about the centre: sky seen above a wall laid
/// hard-edged sheets on the floor below it, and near geometry was fogged
/// as if it were far (guardian).
pub const PATCHY_FOG_WINDOW_BOUNDS: [f32; 4] = [0.5, 0.5, 0.5, 0.5];

/// The patchy fog pixel constants for `view` (D.5.4), but the seven
/// atmosphere vectors, which the material answers per draw from the level's
/// view globals ([`ExplicitMaterial`]).
pub fn patchy_fog_constants(
    view: &View,
    globals: &PatchyFogGlobals,
    weighted: &PatchyFogWeighted,
    state: &PatchyFogState,
) -> Vec<(String, Vec<f32>)> {
    let s = globals.distance_between_sheets.max(1e-3);
    let (half, full) = (weighted.half_intensity_height, weighted.full_intensity_height);
    let mut out: Vec<(String, Vec<f32>)> = Vec::new();
    let mut put = |name: String, value: Vec<f32>| out.push((name, value));
    put("inverse_z_transform".into(), inverse_z_transform(view).to_vec());
    let (c, sn) = (state.roll.cos(), state.roll.sin());
    put("texcoord_basis".into(), vec![c, sn, -sn, c]);
    put(
        "attenuation_data".into(),
        vec![
            full + weighted.reference_datum_plane,
            if half == full { 10000.0 } else { std::f32::consts::LN_2 / (half - full) },
            globals.depth_fade_factor,
            s,
        ],
    );
    put("eye_position".into(), vec![view.position[0], view.position[1], view.position[2], 1.0]);
    put("window_pixel_bounds".into(), PATCHY_FOG_WINDOW_BOUNDS.to_vec());
    let nearest = ((state.distance_to_first_sheet - PATCHY_FOG_NEAR) / s).min(1.0);
    let furthest = 1.0 - nearest;
    let density = weighted.density;
    put("sheet_fade_factors0".into(), vec![density * nearest, density, density, density]);
    put("sheet_fade_factors1".into(), vec![density, density, density, density * furthest]);
    let depth = |i: u32| state.distance_to_first_sheet + i as f32 * s;
    put("sheet_depths0".into(), (0..4).map(depth).collect());
    put("sheet_depths1".into(), (4..8).map(depth).collect());
    let repeat = globals.texture_repeat_rate / std::f32::consts::TAU;
    let p = &view.projection;
    let (half_fov_x, half_fov_y) = ((1.0 / p[0][0]).atan(), (1.0 / p[1][1]).atan());
    for i in 0..8u32 {
        let attr = ((state.starting_sheet + i) % 100) as usize;
        let scale = depth(i) / s;
        let t = (attr * 77) % 100;
        let hash = [(t % 10) as f32 / 10.0, (t / 10) as f32 / 10.0];
        // The off-centre term is 0 for the symmetric frustum.
        let centre = [state.lateral[attr] * repeat + hash[0], state.vertical[attr] * repeat + hash[1]];
        put(
            format!("tex_coord_transform{i}"),
            vec![centre[0], centre[1], repeat * half_fov_x * scale, repeat * half_fov_y * scale],
        );
    }
    out
}

/// The patchy fog quad's vertex: position (homogeneous) and the NDC corner.
pub const PATCHY_FOG_STRIDE: u32 = 24;

/// `s_vertex_in` of `patchy_fog_hlsl` on PC: `POSITION0` float4,
/// `TEXCOORD0` float2.
pub fn patchy_fog_layout() -> VertexLayout {
    VertexLayout {
        stride: PATCHY_FOG_STRIDE,
        attributes: vec![attribute("POSITION0", VertexFormat::Float32x4, 0), attribute("TEXCOORD0", VertexFormat::Float32x2, 16)],
    }
}

/// The quad (D.5.2): the four NDC corners at view depth 1, un-projected to
/// world space, as two triangles; texcoord = the corner. Its sort point is
/// `eye + forward × sort distance`.
pub fn patchy_fog_quad(view: &View, sort_distance: f32) -> MeshDesc {
    let forward = view.forward;
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let p = &view.projection;
    let (tx, ty) = (1.0 / p[0][0], 1.0 / p[1][1]);
    let corners = [[-1.0f32, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]];
    let mut vertices = Vec::with_capacity(4 * PATCHY_FOG_STRIDE as usize);
    let mut points = Vec::with_capacity(4);
    for [x, y] in corners {
        let world: [f32; 3] = std::array::from_fn(|k| view.position[k] + forward[k] + right[k] * x * tx + up[k] * y * ty);
        points.push(world);
        push_f32s(&mut vertices, &[world[0], world[1], world[2], 1.0, x, y]);
    }
    let sort: [f32; 3] = std::array::from_fn(|k| view.position[k] + forward[k] * sort_distance);
    MeshDesc {
        layout: patchy_fog_layout(),
        vertices: Arc::from(vertices),
        indices: Arc::from(vec![0u32, 1, 2, 0, 2, 3]),
        parts: vec![MeshPart {
            index_start: 0,
            index_count: 6,
            material: MaterialId(0),
            kind: PartKind::Transparent,
            sort: Some(SortPoint { position: sort, farther: 0.0, plane: None }),
        }],
        streams: Vec::new(),
        bounds: Aabb::from_points(points),
    }
}

/// The frame a view's patchy fog quad lies in: local `(x, y, 1, 1)` to the
/// quad's point at texcoord `(x, y)` (view depth 1, [`patchy_fog_quad`]'s
/// construction): `eye + forward + right · x · tan_x + up · y · tan_y`.
pub fn patchy_fog_frame(view: &View) -> blam_sim::render::render_view::Mat4 {
    let forward = view.forward;
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let p = &view.projection;
    let (tx, ty) = (1.0 / p[0][0], 1.0 / p[1][1]);
    let e = view.position;
    [
        [right[0] * tx, right[1] * tx, right[2] * tx, 0.0],
        [up[0] * ty, up[1] * ty, up[2] * ty, 0.0],
        [forward[0], forward[1], forward[2], 0.0],
        [e[0], e[1], e[2], 1.0],
    ]
}

/// The world transform taking the quad built for `built` to `view`'s own
/// quad, point for point by texcoord: what the engine draws each frame
/// (`render_patchy_fog.cpp` un-projects the screen's corners at view depth
/// 1 through each view's inverse view-projection). The level's quad is
/// fixed at load (the scene is immutable), so the pass's vertex stage
/// takes its `world_space` through this ([`PATCHY_FOG_WORLD`]) and its
/// `View_Projection` is the view's times this: each pixel's view ray
/// (height fade, sun) and its place on the screen are `view`'s own.
pub fn patchy_fog_world_transform(built: &View, view: &View) -> blam_sim::render::render_view::Mat4 {
    use blam_sim::render::render_view::{MAT4_IDENTITY, mat_mul};
    let inverse = crate::render::render_lightmap_shadows::invert4(&patchy_fog_frame(built)).unwrap_or(MAT4_IDENTITY);
    mat_mul(&patchy_fog_frame(view), &inverse)
}

/// The uniform the patched vertex stage takes `world_space` through
/// ([`patchy_fog_world_transform`]).
pub const PATCHY_FOG_WORLD: &str = "baboon_patchy_world";

/// The translated `patchy_fog` vertex line passing the vertex's position
/// through as `world_space`, and its replacement through
/// [`PATCHY_FOG_WORLD`].
pub const PATCHY_FOG_WORLD_LINE: (&str, &str) =
    ("(l_vertex_out.world_space = l_vertex_in.position);", "(l_vertex_out.world_space = (baboon_patchy_world * l_vertex_in.position));");

/// `material`'s stages and interface with [`PATCHY_FOG_WORLD`]: a `mat4`
/// appended to the uniform block (both stages declare the block whole), and
/// the vertex stage's `world_space` taken through it. An error (nothing
/// changed) when the translation does not hold the lines patched.
pub fn patch_patchy_fog_world(material: &mut ExplicitMaterial) -> Result<(), String> {
    use blam_shade::interface::{UniformMember, ValueType};
    let mut interface = material.pass.interface.as_deref().cloned().ok_or("patchy fog: no interface")?;
    let block = interface.block.as_mut().ok_or("patchy fog: no uniform block")?;
    let offset = block.size.div_ceil(16) * 16;
    block.members.push(UniformMember { name: PATCHY_FOG_WORLD.to_owned(), ty: ValueType::Mat4, offset, stride: 0, count: 1 });
    block.size = offset + 64;
    let mut stages = Vec::new();
    let mut ids = Vec::new();
    for stage in &material.stages {
        let StageSource::Glsl { source, fragment } = &stage.source else { return Err("patchy fog: a stage not in GLSL".to_owned()) };
        let start = source.find("uniform hlsl_Params {").ok_or("patchy fog: no uniform block in a stage")?;
        let end = start + source[start..].find("\n};").ok_or("patchy fog: an unclosed uniform block")?;
        let mut text = format!("{}\n    mat4x4 {PATCHY_FOG_WORLD};{}", &source[..end], &source[end..]);
        if !*fragment {
            let (line, patched) = PATCHY_FOG_WORLD_LINE;
            if !text.contains(line) {
                return Err("patchy fog: the vertex stage has no world_space line".to_owned());
            }
            text = text.replace(line, patched);
        }
        let patched = ShaderStage { source: StageSource::Glsl { source: Arc::from(text), fragment: *fragment }, ..stage.clone() };
        ids.push((stage.id(), patched.id()));
        stages.push(patched);
    }
    let renamed = |id: ShaderId| ids.iter().find(|(old, _)| *old == id).map_or(id, |(_, new)| *new);
    material.pass.fragment = material.pass.fragment.map(renamed);
    material.pass.vertex = renamed(material.pass.vertex);
    material.pass.interface = Some(Arc::new(interface));
    material.stages = stages;
    Ok(())
}

/// The patchy fog drawable: its mesh (layer-local), material and state.
pub struct PatchyFog {
    pub mesh: MeshId,
    pub material: Arc<ExplicitMaterial>,
    pub globals: PatchyFogGlobals,
    pub state: PatchyFogState,
}

/// `_alpha_blend_multiply_add` (`rasterizer_states.cpp:447-455`):
/// `dst = src + dst·(1 − src.a)`, colour and alpha.
pub fn multiply_add_blend() -> BlendKey {
    let component = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    };
    BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component }))
}

/// Patchy fog as a layer (explicit shader 56, drawn by the level frame's
/// sorted transparents stage: its instance is tagged `SKY` so the stage
/// selects it and the cull keeps it whenever a cluster is visible, and its
/// one part is transparent, so no opaque sky stage draws it), when the skya
/// can draw it: a fog bitmap. Whether a frame draws it is the weighted
/// density's ([`PatchyFogWeighted::draws`]), applied by
/// [`patchy_fog_follow`] each frame. `None` (the note in `notes`) when the
/// skya has no fog bitmap or the pass does not translate.
pub fn patchy_fog_layer(
    shaders: &mut Halo3Shaders,
    materials: &mut dyn LayerMaterials,
    targets: &LayerTargets,
    level: Option<Arc<Halo3LevelState>>,
    globals: PatchyFogGlobals,
    view: &View,
    notes: &mut Vec<String>,
) -> Option<(Layer, PatchyFog)> {
    let Some(bitmap) = globals.fog_bitmap.clone() else {
        notes.push("patchy fog: the skya has no Fog Bitmap".to_owned());
        return None;
    };
    let mut desc = patchy_fog_quad(view, globals.transparent_sort_distance);
    let state = PassState {
        blend: [multiply_add_blend(); 4],
        depth_write: false,
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    };
    let mut material =
        match ExplicitMaterial::explicit(shaders, Halo3Explicit::PatchyFog, desc.layout.id(), state, TRANSPARENT_ENTRY, globals.sort_layer) {
            Ok(material) => material,
            Err(error) => {
                notes.push(format!("patchy fog: {error}"));
                return None;
            }
        };
    let mut layer = Layer { name: "halo3 patchy fog", ..Layer::default() };
    if let Err(error) = patch_patchy_fog_world(&mut material) {
        layer.notes.push(format!("{error}: the view ray is the built camera's"));
    }
    // Sampler 0: the fog bitmap, wrap, bilinear; sampler 1: depth, clamp, point.
    let mut textures = Vec::new();
    let bilinear_wrap = SamplerState { filter: crate::rasterizer::rasterizer_sampler_state_cache::Filter::Bilinear, ..SamplerState::wrap() };
    for name in &material.texture_names() {
        let texture = match explicit_sampler_name(name) {
            "tex_noise" => materials.bitmap(&bitmap, bilinear_wrap),
            // Sampler 1: `_surface_depth_stencil`, clamp, point.
            "tex_scene_depth" => Some(MaterialTexture::frame(targets.depth, SamplerState::point_clamp())),
            _ => materials.frame_texture(name),
        };
        match texture {
            Some(texture) => textures.push(texture),
            None => {
                layer.notes.push(format!("patchy fog: no texture for {name}"));
                textures.push(missing_texture(name));
            }
        }
    }
    material.textures = textures;
    material.globals = level;
    layer.shaders.clone_from(&material.stages);
    let material = Arc::new(material);
    layer.scene.materials.push(MaterialEntry { passes: material.clone() });
    desc.parts[0].material = MaterialId(0);
    layer.bytes += (desc.vertices.len() + desc.indices.len() * 4) as u64;
    layer.scene.meshes.push(MeshEntry { desc });
    layer.scene.instances.push(Instance {
        mesh: MeshId(0),
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: PATCHY_FOG.union(DrawableTags::SKY),
        pick: PickId::new(pick_kind::PATCHY_FOG, 0),
    });
    Some((layer, PatchyFog { mesh: MeshId(0), material, globals, state: PatchyFogState::default() }))
}
