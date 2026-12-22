//! A Reach level's structure on the wgpu renderer: each cluster's and
//! instance's parts lit as R-E's draw bindings say (`reach_bsp_lighting`,
//! `update_cluster_instance_stream_and_determine_lighting_attributes` M
//! `0x14080CF80`), shaded with [`ReachMaterial`]s on Reach's `world` and
//! `rigid` vertices.
//!
//! - **The vertex.** Reach's `s_world_vertex` / `s_rigid_vertex` (kit
//!   `hlsl_vertex_types.fx`) carry a four-float position whose w is the
//!   binormal's handedness (`always_local_to_view`: `binormal = cross(N, T) ×
//!   (w·2 − 1)`), texcoord, normal and tangent; the lightmap texcoord is the
//!   second stream (`TEXCOORD1`), a per-pixel instance's own UV set where it
//!   has one. [`reach_level_layout`], 56 bytes.
//! - **Lighting** ([`ReachPartLighting`]): a cluster part flagged `per vertex
//!   lightmap part` with a per-vertex binding draws `static_per_vertex`
//!   (its block a storage buffer, its probes from the record's offset);
//!   else per pixel where the BSP's Lbsp has the dual-vMF maps; else the
//!   default (`static_sh` with the sky's `default dual vmf`). An instance
//!   takes its record's path (per vertex, its probe, its own per-pixel UVs,
//!   or the default).
//! - **Entries** ([`part_entries`]): an opaque part draws `albedo` then its
//!   static entry; a part that `cannot render two pass` (as the game sets
//!   it at load: every `rmfl` part, [`cannot_render_two_pass`]) draws its
//!   single-pass twin in the single-pass stage; a transparent part draws its
//!   static entry among the transparents (digest section 1a). A decal
//!   family draws at the albedo decals' stage.
//!
//! Materials are resolved as the object preview resolves them (the GL
//! preview's `resolve_model_textures_with`: maps, values, animations), so a
//! structure part reads its method exactly as an object part does.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use blam_sim::geometry::geometry_definitions::LevelMesh;

use blam_tags::render_model::RenderMeshPart;
use blam_sim::scenario::scenario_lightmap_reach::{ReachBspLighting, ReachInstanceLighting};
use blam_tags_definitions::runtime::TagReference;
use blam_tags::bitmap::BitmapFormat;
use blam_tags::math::RealPoint2d;
use blam_tags::render_method::RenderMethod;

use crate::render::views::render_player_view_reach::ALBEDO;
use crate::render::views::render_player_view_reach::SINGLE_PASS;
use crate::render::views::render_player_view_reach::SINGLE_PASS_FAR;
use crate::render::views::render_player_view_reach::STATIC_LIGHTING;
use crate::render::render::frame_caches_off;
use crate::rasterizer::rasterizer_stipple_reach::{unfade, with_fade_stencil};
use blam_sim::render::lighting_interface_reach::{LightingPolicy, ReachLighting, per_pixel_compress_constant, single_pass_entry, static_entry};
use crate::render_methods::render_method_submit_reach::FedSemantics;
use crate::render_methods::render_method_submit_reach::LIT;
use crate::render_methods::render_method_submit_reach::ReachLevelBindings;
use crate::render_methods::render_method_submit_reach::ReachMaterial;
use crate::render_methods::render_method_submit_reach::ReachVertexSpec;
use crate::render_methods::render_method_submit_reach::decal_entries;
use crate::render_methods::render_method_submit_reach::handedness_w;
use crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders;
use blam_sim::models::models::RenderModelMaterial;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::DepthConvention;
use crate::render::views::render_player_view::BitmapSource;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::StorageData;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::SortLayer;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_plain::PlainMaterial;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, ValueType};
use blam_tags::tag_file_backends::TagSource;

mod passes;
mod coplanar;
pub(crate) use coplanar::separate as separate_coplanar_parts;
use passes::StructurePasses;

const CAMPAIGN_STRUCTURE: &str = "campaign_reach_structure";

/// Bytes of a [`reach_level_layout`] vertex.
pub const LEVEL_STRIDE: usize = 56;

/// The semantics [`reach_level_layout`] feeds.
const LEVEL_SEMANTICS: [(&str, &[ValueType]); 5] = [
    ("POSITION0", &[ValueType::Vec3, ValueType::Vec4]),
    ("NORMAL0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD0", &[ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
    ("TANGENT0", &[ValueType::Vec3, ValueType::Vec4]),
    ("TEXCOORD1", &[ValueType::Vec2, ValueType::Vec3, ValueType::Vec4]),
];

/// Reach's structure vertex (see the module doc): position (w the
/// handedness), normal, texcoord, tangent, lightmap texcoord; all floats.
pub fn reach_level_layout() -> VertexLayout {
    use crate::rasterizer::rasterizer_vertex_definitions::attribute;
    VertexLayout {
        stride: LEVEL_STRIDE as u32,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x4, 0),
            attribute("NORMAL0", VertexFormat::Float32x3, 16),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 28),
            attribute("TANGENT0", VertexFormat::Float32x3, 36),
            attribute("TEXCOORD1", VertexFormat::Float32x2, 48),
        ],
    }
}

/// The vertex a structure pass is translated on: `world` for clusters,
/// `rigid` for instances, both fed by [`reach_level_layout`].
pub fn level_spec(vertex: Halo3Vertex) -> ReachVertexSpec {
    let semantics: FedSemantics = &LEVEL_SEMANTICS;
    ReachVertexSpec { vertex, layout: reach_level_layout(), semantics }
}

/// `mesh`'s vertices as [`reach_level_layout`] records, the lightmap
/// texcoords from `uvs` where given (a per-pixel instance's own set).
pub fn reach_level_vertices(mesh: &LevelMesh, uvs: Option<&[RealPoint2d]>) -> Vec<u8> {
    use crate::rasterizer::rasterizer_vertex_definitions::world_texcoord;
    let world = mesh.vertex_type == blam_tags::render_model::MeshVertexType::World;
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * LEVEL_STRIDE);
    for (i, v) in mesh.vertices.iter().enumerate() {
        let uv = uvs.and_then(|u| u.get(i)).copied().unwrap_or(v.lightmap_texcoord);
        let (n, t, b) = ([v.normal.i, v.normal.j, v.normal.k], [v.tangent.i, v.tangent.j, v.tangent.k], [v.binormal.i, v.binormal.j, v.binormal.k]);
        // Sapien declarations 0x1423D0EB0 / 0x1423D0F30: only the world
        // stream uses half UVs. The rigid stream has its own UV bounds.
        let base = [v.texcoord.x, v.texcoord.y];
        let base = if world { base.map(world_texcoord) } else { base };
        for x in [v.position.x, v.position.y, v.position.z, handedness_w(n, t, b), n[0], n[1], n[2], base[0], base[1], t[0], t[1], t[2], uv.x, uv.y] {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    bytes
}

/// How a structure part draws (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachPartLighting {
    PerPixel,
    /// The BSP's per-vertex block `block`.
    PerVertex { block: u16 },
    /// Its own probe (an instance's record).
    Probe,
    /// No lightmap path: `static_sh` with the sky's light.
    Default,
}

impl ReachPartLighting {
    /// The lightmap rule's kind, for the entry.
    pub fn kind(self) -> ReachLighting {
        match self {
            Self::PerPixel => ReachLighting::PerPixel,
            Self::PerVertex { .. } => ReachLighting::PerVertex,
            Self::Probe => ReachLighting::Probe,
            Self::Default => ReachLighting::Unlit(LightingPolicy::SingleProbe),
        }
    }
}

/// A cluster part's path: per vertex when flagged and its cluster has a
/// per-vertex binding (X `0x826edd20`: "only parts flagged `per vertex
/// lightmap part` read it"), else per pixel when the BSP has the maps, else
/// the default. A `foliage` part (a `shader_foliage` material) is never
/// lightmapped on a cluster: MCC's cluster-part gate (reach_tag_test
/// `sub_140807890`) answers 0 for a part whose render method is `rmfl`, and
/// `select_mesh_entry_point_for_pass` (`0x14084C910`) then takes the mesh's
/// unlit entry. Instances have no such gate
/// (`update_cluster_instance_stream_and_determine_lighting_attributes`,
/// `0x14080CF80`).
pub fn cluster_part_lighting(part: &RenderMeshPart, lighting: &ReachBspLighting, cluster: usize, foliage: bool) -> ReachPartLighting {
    if foliage {
        return ReachPartLighting::Default;
    }
    let per_vertex = lighting.clusters.get(cluster).copied().flatten();
    match per_vertex {
        Some(binding) if part.flags.per_vertex_lightmap_part => ReachPartLighting::PerVertex { block: binding.block },
        _ if lighting.per_pixel.is_some() => ReachPartLighting::PerPixel,
        _ => ReachPartLighting::Default,
    }
}

/// An instance's path from its record; per pixel only with its own UV set
/// of the mesh's size and the BSP's maps (else the default).
pub fn instance_part_lighting(record: Option<&ReachInstanceLighting>, has_uvs: bool, per_pixel_maps: bool) -> ReachPartLighting {
    match record {
        Some(ReachInstanceLighting::PerVertex { block, .. }) => ReachPartLighting::PerVertex { block: *block },
        Some(ReachInstanceLighting::Probe { .. }) => ReachPartLighting::Probe,
        Some(ReachInstanceLighting::PerPixel) if has_uvs && per_pixel_maps => ReachPartLighting::PerPixel,
        _ => ReachPartLighting::Default,
    }
}

/// The entries a structure part draws (see the module doc), those its
/// definition has: `(frame entry, rmdf entry)`. An opaque two-pass
/// `instance` part also answers [`SINGLE_PASS_FAR`] with its single-pass
/// twin, which the far stage draws when its instance is beyond the
/// single-pass distance (MCC Reach's visible entry bit 4).
pub fn part_entries(entry_points: &[String], transparent: bool, cannot_two_pass: bool, instance: bool, lighting: ReachPartLighting) -> Vec<(EntryName, &'static str)> {
    let has = |entry: &str| entry_points.iter().any(|known| known == entry);
    let kind = lighting.kind();
    let lit = static_entry(kind);
    let mut out = Vec::new();
    if transparent {
        out.push((LIT, lit));
    } else if cannot_two_pass {
        if let Some(single) = single_pass_entry(kind) {
            out.push((SINGLE_PASS, single));
        }
    } else {
        out.push((ALBEDO, "albedo"));
        out.push((LIT, lit));
        if instance && let Some(single) = single_pass_entry(kind) {
            out.push((SINGLE_PASS_FAR, single));
        }
    }
    out.retain(|(_, entry)| has(entry));
    out
}

/// Whether a structure part lays its depth in Reach's z prepass (frame
/// stage 2), as `c_structure_renderer::render_z_prepass` (reach_tag_test
/// `0x14080CBA0`, on while `render_debug_enable_z_prepass` holds its
/// initial 1) walks it in `sub_14080BF10`: a visible cluster's part whose
/// render method is a `shader`, `shader_terrain` or `shader_mux` (`rmsh`,
/// `rmtr`, `rmmx`); a visible instance's part whose method is `rmsh`,
/// `rmtr` or `rmmm` (the game's own list: no Reach group is `rmmm`, so an
/// instanced mux part lays none), under 4000 indices and not `is water
/// surface`. The material also checks the resolved blend mode and alpha
/// test: both are runtime postprocess values. Foliage, decals, water and
/// the rest lay no depth before the decorators.
pub fn z_prepass_draws(group: Option<u32>, instance: bool, part: &RenderMeshPart) -> bool {
    let groups: [&[u8; 4]; 3] = if instance { [b"rmsh", b"rmtr", b"rmmm"] } else { [b"rmsh", b"rmtr", b"rmmx"] };
    let Some(group) = group else { return false };
    if !groups.iter().any(|g| u32::from_be_bytes(**g) == group) {
        return false;
    }
    !instance || (part.index_count < 4000 && !part.flags.is_water_surface)
}

/// Whether a structure part `cannot render two pass` as the game sets the
/// flag when the BSP connects to its scenario, overwriting the tag's bit:
/// `structure_bsp_postprocess_setup_render_geometry_flags_and_specialized_render_types`
/// (X `0x82FEA690`, called from `structure_bsp_connect_to_scenario_resources_locked`
/// `0x82FECAC8`; MCC reach_tag_test's render-model twin `sub_140289660`
/// keeps the rule) sets bit 9 (`0x200`) on every part whose render method
/// is `rmfl` (foliage) and clears it on every other part; a water surface
/// part (bit 0) takes specialised render 6 and keeps it clear. The
/// iterators then draw such a part only single-pass: the albedo walk skips
/// it (mask `0x200`, `render_albedo` `0x826EC618`), static lighting too
/// (mask `0x300`, `0x826ECAC8`), and the single-pass walk draws it at any
/// distance (`s_render_type_single_pass::handle_structure_instance_part`
/// `0x826F08D8`; MCC `0x140809DC0`: `flags & 0x200 || far && !(flags & 0x80)`).
pub fn cannot_render_two_pass(group: Option<u32>, part: &RenderMeshPart) -> bool {
    #[cfg(test)]
    if FOLIAGE_TWO_PASS.with(std::cell::Cell::get) {
        return false;
    }
    !part.flags.is_water_surface && group == Some(u32::from_be_bytes(*b"rmfl"))
}

#[cfg(test)]
thread_local! {
    /// Tests' control only: with this set on the loading thread, a level
    /// loads as before the game's rule was ported, every part two-pass
    /// (albedo, then static lighting), so a picture test can show the
    /// two-pass relight the rule removes.
    pub static FOLIAGE_TWO_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A structure part's material: its Reach material (`None` where its method
/// did not build: the game frame draws nothing for it), and the debug
/// colourings' flat colour on the structure's vertices (as
/// `Halo3LevelMaterial` answers them).
pub struct StructureMaterial {
    pub game: Option<Arc<ReachMaterial>>,
    plain: PlainMaterial,
    // Populated when the material is moved into a scene's immutable entry.
    passes: Option<StructurePasses>,
}

impl StructureMaterial {
    fn is_plain(entry: EntryName) -> bool {
        entry.0.starts_with("plain_")
    }

    fn game(&self, entry: EntryName) -> Option<&ReachMaterial> {
        if Self::is_plain(entry) { None } else { self.game.as_deref() }
    }
}

/// A faded instance's entries (`crate::rasterizer::rasterizer_stipple_reach::FADED_PASSES`) draw the
/// pass's own entry in mode 16; every other method answers for the pass's
/// own entry.
impl MaterialPasses for StructureMaterial {
    fn lod_biases(&self) -> Vec<(String, blam_sim::bitmaps::bitmap_images::LodBias)> {
        self.game.as_ref().map_or_else(Vec::new, |game| game.lod_biases())
    }

    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        if let Some(game) = &self.game {
            game.animated_images(visit);
        }
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        if Self::is_plain(entry) {
            let layout = reach_level_layout().id();
            return self.plain.pass(entry, vertex).map(|pass| PassRef { layout, ..pass });
        }
        if !frame_caches_off(CAMPAIGN_STRUCTURE)
            && let Some(pass) = self.passes.as_ref().and_then(|passes| passes.pass(entry))
        {
            return pass;
        }
        let (entry, faded) = unfade(entry);
        let pass = self.game.as_ref()?.pass(entry, vertex)?;
        Some(if faded { with_fade_stencil(pass) } else { pass })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let entry = crate::rasterizer::rasterizer_stipple_reach::unfade(entry).0;
        if Self::is_plain(entry) { self.plain.textures(entry) } else { Vec::new() }
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        let entry = crate::rasterizer::rasterizer_stipple_reach::unfade(entry).0;
        if Self::is_plain(entry) { self.plain.uniforms(entry) } else { Vec::new() }
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        if !frame_caches_off(CAMPAIGN_STRUCTURE) {
            // ReachMaterial puts per-instance values in every game block.
            return self.game(entry).is_none();
        }
        let entry = unfade(entry).0;
        self.game(entry).is_none_or(|game| game.merges_instances(entry))
    }

    fn stencil_reference(&self, entry: EntryName) -> Option<u32> {
        // Objects and structure share these stages. Whole structure clears
        // the object bit; faded draws use the stage's own stipple level.
        matches!(entry, ALBEDO | STATIC_LIGHTING).then_some(crate::rasterizer::rasterizer_stipple_reach::WHOLE_LEVEL)
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        let cached = !frame_caches_off(CAMPAIGN_STRUCTURE);
        let (entry, _) = if cached { passes::base_entry(entry) } else { unfade(entry) };
        let Some(game) = self.game(entry) else { return false };
        if cached
            && let Some(shared) = self.passes.as_ref().and_then(|passes| passes.shares_stage_bindings(entry, game))
        {
            return shared;
        }
        game.shares_stage_bindings(entry)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let entry = if frame_caches_off(CAMPAIGN_STRUCTURE) { unfade(entry) } else { passes::base_entry(entry) }.0;
        match self.game(entry) {
            Some(game) => game.draw_textures(entry, draw),
            None => self.textures(entry),
        }
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let entry = if frame_caches_off(CAMPAIGN_STRUCTURE) { unfade(entry) } else { passes::base_entry(entry) }.0;
        match self.game(entry) {
            Some(game) => game.draw_uniforms(entry, draw),
            None => self.uniforms(entry),
        }
    }

    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> {
        let cached = !frame_caches_off(CAMPAIGN_STRUCTURE);
        let entry = if cached { passes::base_entry(entry) } else { unfade(entry) }.0;
        if cached && self.passes.as_ref().is_some_and(|passes| passes.without_storage(entry)) {
            return Vec::new();
        }
        self.game(entry).map_or_else(Vec::new, |game| game.draw_storage(entry, draw))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.game.as_ref().and_then(|game| game.stage(id)).or_else(|| self.plain.stage(id))
    }

    fn sort_layer(&self) -> SortLayer {
        self.game.as_ref().map_or(SortLayer::NORMAL, |game| game.sort_layer())
    }
}

/// A Reach bitmap as MCC Reach's DirectX 11 rasterizer creates it
/// (`rasterizer_bitmap_format_to_dxgi_format`, Reach Sapien `0x140B70010`,
/// table `0x141B3E9B0`): `dxn_mono_alpha` (format 44) is
/// `DXGI_FORMAT_BC5_UNORM` (83), sampled as (luminance, alpha, 0, 1) with no
/// swizzle. `blam_tags` decodes it the Xbox 360's way, (L, L, L, A); the
/// per-pixel lightmap's direction map is `dxn_mono_alpha`, and the DX11
/// path of `normalvmfTextureFetch` (kit `lightmap_sampling.fx`) reads it
/// `.xyxy`: the bandwidth in x, the visibility mask (the sun's shadow) in
/// y. Read (L, L, L, A), `.xyxy` put the bandwidth in the mask too, and
/// every per-pixel surface took the same partial sun, shadowed or not
/// (REACH-LM, forge_halo's flat rocks and sunlit cave floor). Its blocks are
/// BC5's (luminance the first half), so it goes up as `dxn`.
pub struct ReachBitmap(pub BitmapSource);

impl ReachBitmap {
    pub fn texture(self, sampler: SamplerState) -> MaterialTexture {
        let key = TextureKey::in_source(self.0.source.root_path(), &format!("{}:{:?}:reach", self.0.path, self.0.kind), self.0.image.max(0) as u32);
        MaterialTexture { key, sampler, source: Arc::new(self) }
    }
}

/// The format MCC Reach uploads a stored `format` as (see [`ReachBitmap`]).
pub fn reach_upload_format(format: BitmapFormat) -> BitmapFormat {
    if format == BitmapFormat::DxnMonoAlpha { BitmapFormat::Dxn } else { format }
}

impl TextureSource for ReachBitmap {
    fn load(&self) -> Result<OwnedTexture, String> {
        let mut texture = self.0.load()?;
        if let OwnedTexture::Bitmap { format, .. } = &mut texture {
            *format = reach_upload_format(*format);
        }
        Ok(texture)
    }
}

/// What a structure part lit by `part` binds of its BSP's `lighting` (the
/// per-pixel maps and scalar, or the per-vertex block; the direction LUT
/// is a method parameter, bound with the material's others), with the light table index `sky_light` a draw lit by no probe
/// reads. Water's parts bind the same (`reach::water`).
pub fn reach_level_bindings(source: &TagSource, lighting: Option<&ReachBspLighting>, part: ReachPartLighting, sky_light: Option<u32>) -> ReachLevelBindings {
    let clamp = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };
    let bitmap = |reference: &TagReference, kind: InterfaceTextureKind, sampler: SamplerState| -> MaterialTexture {
        BitmapSource { source: source.clone(), path: reference.path.clone(), image: 0, kind }.texture(sampler)
    };
    let mut out = ReachLevelBindings { sky_light, ..Default::default() };
    match part {
        ReachPartLighting::PerPixel => {
            if let Some((direction, intensity, scalar)) = lighting.and_then(|l| l.per_pixel.as_ref()) {
                let direction = BitmapSource { source: source.clone(), path: direction.path.clone(), image: 0, kind: InterfaceTextureKind::D2 };
                out.direction = Some(ReachBitmap(direction).texture(clamp));
                out.intensity = Some(bitmap(intensity, InterfaceTextureKind::D2Array, clamp));
                out.compress = per_pixel_compress_constant(*scalar);
            }
        }
        ReachPartLighting::PerVertex { block } => {
            if let Some(buffer) = lighting.and_then(|l| l.per_vertex.get(usize::from(block))).and_then(Option::as_ref) {
                out.per_vertex = Some((StorageData::new(Arc::from(buffer.bytes.as_slice())), buffer.hdr_scale));
            }
        }
        ReachPartLighting::Probe | ReachPartLighting::Default => {}
    }
    out
}

/// A structure material a part asks for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StructureKey {
    bsp: u8,
    material: u16,
    lighting: ReachPartLighting,
    vertex: Halo3Vertex,
    cannot_two_pass: bool,
    /// Whether the part draws in the z prepass ([`z_prepass_draws`]).
    z_prepass: bool,
}

/// A render method read and resolved once.
struct Method {
    method: RenderMethod,
    /// Its dynamic environment map uniforms.
    dynamic: Vec<String>,
    gen3: Arc<crate::render_methods::render_method_submit::Gen3Material>,
}

/// What [`ReachStructureBuilder::finish`] made.
#[derive(Debug, Clone, Default)]
pub struct StructureBuildStats {
    pub materials: usize,
    pub built: usize,
    /// Each refusal, once.
    pub failures: Vec<String>,
}

impl StructureBuildStats {
    fn fail(&mut self, why: String) {
        if !self.failures.contains(&why) {
            self.failures.push(why);
        }
    }
}

/// Per BSP, what its structure passes bind (the lightmap maps, blocks and
/// scalar, and the sky light's index), by [`blam_sim::scenario::scenario_constants::BspIndex`].
pub struct BspBindings {
    pub bsp: u8,
    pub lighting: ReachBspLighting,
}

/// Builds a level's structure materials: requests first (as the scene walks
/// parts), then every requested material resolved and translated at once.
pub struct ReachStructureBuilder {
    source: TagSource,
    names: blam_tags::text::TagNameIndex,
    /// Each request with its method and its debug colour.
    requests: Vec<(StructureKey, Option<TagReference>, [f32; 4])>,
    index: HashMap<StructureKey, u32>,
    pub stats: StructureBuildStats,
    /// Whether materials also translate their re-render light pass
    /// ([`Self::with_dynamic_lights`]).
    dynamic_lights: bool,
}

impl ReachStructureBuilder {
    pub fn new(source: &TagSource, definitions_root: &Path) -> Self {
        let game = source.game().map_or("haloreach", |g| g.as_str());
        Self {
            source: source.clone(),
            names: blam_tags::text::TagNameIndex::load_game_folder(definitions_root, game).unwrap_or_default(),
            requests: Vec::new(),
            index: HashMap::new(),
            stats: StructureBuildStats::default(),
            dynamic_lights: false,
        }
    }

    /// Translate each material's re-render light pass too (the level has
    /// re-render `stli` lights: `materials::DYNAMIC_LIGHT`). A method whose
    /// pass does not translate keeps its other passes (the reason in the
    /// stats).
    #[must_use]
    pub fn with_dynamic_lights(mut self, on: bool) -> Self {
        self.dynamic_lights = on;
        self
    }

    /// The material `bsp`'s `material` (method `method`) drawn with
    /// `lighting` on `vertex`: its index among the builder's materials.
    /// `colour` is what the debug colourings draw it in.
    /// `z_prepass`: the part lays its depth in the z prepass
    /// ([`z_prepass_draws`]; an opaque method's, the material decides).
    #[allow(clippy::too_many_arguments)]
    pub fn request(&mut self, bsp: u8, material: u16, method: Option<&TagReference>, lighting: ReachPartLighting, vertex: Halo3Vertex, cannot_two_pass: bool, z_prepass: bool, colour: [f32; 4]) -> u32 {
        let key = StructureKey { bsp, material, lighting, vertex, cannot_two_pass, z_prepass };
        if let Some(&found) = self.index.get(&key) {
            return found;
        }
        let at = self.requests.len() as u32;
        self.requests.push((key.clone(), method.cloned(), colour));
        self.index.insert(key, at);
        at
    }

    /// Every requested material, in request order; `None` where its method
    /// did not resolve or translate (the reason is in the stats returned).
    /// `bindings` are per BSP; `sky_lights` per BSP the light table index a
    /// draw lit by no probe reads (its BSP's sky, `scenario_sky::structure_sky_index`);
    /// `shaders` translate.
    pub fn finish(mut self, shaders: &mut ReachShaders, bindings: &[BspBindings], sky_lights: &[(u8, u32)]) -> (Vec<StructureMaterial>, StructureBuildStats) {
        let requests = std::mem::take(&mut self.requests);
        let reader = crate::host::loader_for(shaders.host(), &self.source, true);
        let mut caches = crate::host::resolve_caches(&self.source);
        let mut methods: HashMap<String, Option<Arc<Method>>> = HashMap::new();
        let mut level_bindings: HashMap<(u8, ReachPartLighting), Arc<ReachLevelBindings>> = HashMap::new();
        let mut out = Vec::with_capacity(requests.len());
        // Every method resolved first, then the passes the loop below asks
        // for translated ahead on several threads (LOAD-PERF F). A method's
        // failure is noted where the loop first meets it, as before.
        let mut resolved = self.resolve_methods(&reader, &mut caches, &requests);
        self.prewarm(shaders, &requests, &resolved);
        for (key, reference, colour) in &requests {
            let method = match reference {
                Some(reference) => {
                    let id = format!("{}.{}", reference.path, blam_sim::tag_files::reference_group_name(reference)).to_ascii_lowercase();
                    if let Some(known) = methods.get(&id) {
                        known.clone()
                    } else {
                        let made = match resolved.remove(&id).unwrap_or_else(|| self.method(&reader, &mut caches, reference).map(Arc::new)) {
                            Ok(method) => Some(method),
                            Err(why) => {
                                self.stats.fail(why);
                                None
                            }
                        };
                        methods.insert(id, made.clone());
                        made
                    }
                }
                None => None,
            };
            let level = match level_bindings.get(&(key.bsp, key.lighting)) {
                Some(known) => Arc::clone(known),
                None => {
                    let sky_light = sky_lights.iter().find(|(bsp, _)| *bsp == key.bsp).map(|&(_, light)| light);
                    let made = Arc::new(self.bindings(bindings.iter().find(|b| b.bsp == key.bsp).map(|b| &b.lighting), key.lighting, sky_light));
                    level_bindings.insert((key.bsp, key.lighting), Arc::clone(&made));
                    made
                }
            };
            let made = match &method {
                Some(method) => self.material(shaders, method, key, level),
                None => Err(format!("BSP {} material {}: no render method", key.bsp, key.material)),
            };
            let game = match made {
                Ok(material) => {
                    self.stats.built += 1;
                    Some(Arc::new(material))
                }
                Err(why) => {
                    self.stats.fail(why);
                    None
                }
            };
            out.push(StructureMaterial { game, plain: PlainMaterial::new(*colour), passes: None });
        }
        self.stats.materials = out.len();
        (out, self.stats)
    }

    /// The finished materials as scene entries.
    pub fn entries(materials: Vec<StructureMaterial>) -> Vec<MaterialEntry> {
        materials.into_iter().map(|mut material| {
            material.passes = material.game.as_deref().map(StructurePasses::new);
            MaterialEntry { passes: Arc::new(material) }
        }).collect()
    }

    /// Each distinct method `requests` names, resolved in their order, by
    /// the key [`Self::finish`] keeps them under.
    fn resolve_methods(
        &self,
        reader: &TagLoader,
        caches: &mut crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
        requests: &[(StructureKey, Option<TagReference>, [f32; 4])],
    ) -> HashMap<String, Result<Arc<Method>, String>> {
        let mut resolved = HashMap::new();
        for (_, reference, _) in requests {
            let Some(reference) = reference else { continue };
            let id = format!("{}.{}", reference.path, blam_sim::tag_files::reference_group_name(reference)).to_ascii_lowercase();
            resolved.entry(id).or_insert_with(|| {
                
                self.method(reader, caches, reference).map(Arc::new)
            });
        }
        resolved
    }

    /// The passes [`Self::material`] will ask for, translated ahead into
    /// the load's memo (LOAD-PERF F): its entries, vertex and sampler
    /// states. Changes nothing it gets; outside a load's memo, nothing runs.
    fn prewarm(&self, shaders: &mut ReachShaders, requests: &[(StructureKey, Option<TagReference>, [f32; 4])], resolved: &HashMap<String, Result<Arc<Method>, String>>) {
        use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
        if blam_shade::hlsl::program_memo::current().is_none() {
            return;
        }
        let mut passes = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (key, reference, _) in requests {
            let Some(reference) = reference else { continue };
            let id = format!("{}.{}", reference.path, blam_sim::tag_files::reference_group_name(reference)).to_ascii_lowercase();
            let Some(Ok(method)) = resolved.get(&id) else { continue };
            let Some(definition) = shaders.definition(&method.method.definition_path) else { continue };
            if definition.name == "water" {
                continue;
            }
            let transparent = method.gen3.blend != blam_tags::render_method::AlphaBlendMode::Opaque;
            let wanted = if definition.is_decal() {
                decal_entries(&definition.entry_points, method.gen3.after_lighting).unwrap_or_default()
            } else {
                part_entries(&definition.entry_points, transparent, key.cannot_two_pass, key.vertex == Halo3Vertex::Rigid, key.lighting)
            };
            let options: Vec<usize> = method.method.options.iter().map(|option| (*option).max(0) as usize).collect();
            let groups = crate::render_methods::render_method_submit::sampler_groups(&method.gen3);
            let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
            let vertex = level_spec(key.vertex).vertex;
            for (_, entry) in wanted {
                if seen.insert((id.clone(), entry, vertex)) {
                    passes.extend(Halo3Shaders::prewarm_pass(&definition, &options, entry, vertex, &states));
                }
            }
        }
        crate::rasterizer::rasterizer_shader_definitions_gen3::prewarm_passes(shaders.host(), &self.source, &passes);
    }

    fn method(&self, reader: &TagLoader, caches: &mut crate::rasterizer::rasterizer_shader_definitions::ResolveCaches, reference: &TagReference) -> Result<Method, String> {
        let group = reference.group.filter(|&group| self.names.name_for(group).is_some()).ok_or_else(|| format!("{}: unknown group {}", reference.path, blam_sim::tag_files::reference_group_name(reference)))?;
        let preview = RenderModelMaterial { shader_path: reference.path.clone(), shader_group: group, ..Default::default() };
        let resolved = crate::host::RenderLoader::host(reader).resolve_model_textures(reader, caches, std::slice::from_ref(&preview));
        let gen3 = resolved.first().and_then(|r| r.gen3.clone()).ok_or_else(|| format!("{}: no gen3 material", reference.path))?;
        let method = blam_sim::tag_files::tag_loader::reach_read_method(reader, &reference.path, blam_sim::tag_files::reference_group_name(reference), group)?;
        let dynamic = blam_sim::tag_files::tag_loader::reach_dynamic_cubemaps(reader, &method);
        Ok(Method { method, dynamic, gen3 })
    }

    fn bindings(&self, lighting: Option<&ReachBspLighting>, part: ReachPartLighting, sky_light: Option<u32>) -> ReachLevelBindings {
        reach_level_bindings(&self.source, lighting, part, sky_light)
    }

    fn material(&mut self, shaders: &mut ReachShaders, method: &Method, key: &StructureKey, level: Arc<ReachLevelBindings>) -> Result<ReachMaterial, String> {
        let definition = shaders.definition(&method.method.definition_path).ok_or_else(|| format!("{} did not read", method.method.definition_path))?;
        if definition.name == "water" {
            return Err(format!("{}: water draws on its own vertex (stage 11), not ported", definition.path));
        }
        let transparent = method.gen3.blend != blam_tags::render_method::AlphaBlendMode::Opaque;
        let wanted = if definition.is_decal() {
            decal_entries(&definition.entry_points, method.gen3.after_lighting).unwrap_or_default()
        } else {
            part_entries(&definition.entry_points, transparent, key.cannot_two_pass, key.vertex == Halo3Vertex::Rigid, key.lighting)
        };
        if wanted.is_empty() {
            return Err(format!("{}: no entry for {:?}", definition.path, key.lighting));
        }
        // Faces culled as MCC Reach culls them in every pass:
        // `render_mesh_part_default` (reach_tag_test 0x14084BAB0) sets the
        // method's mode, `sub_1407F1090`: none for `rmfl` (foliage), else
        // 2, D3D11 CULL_FRONT with clockwise fronts (the state word's
        // initial 0x2F, `sub_140895D00`): the counter-clockwise faces stay,
        // as our one-sided objects' `CullKey::BACK` keeps them. Decals stay
        // two-sided [deviation: coplanar sheets, kept as before].
        let two_sided = method.method.group_tag == crate::render_methods::render_method_submit_reach::FOLIAGE_GROUP || definition.is_decal();
        let spec = level_spec(key.vertex);
        let mut made = ReachMaterial::with_entries(shaders, &method.method, Arc::clone(&method.gen3), &wanted, &spec, DepthConvention::Direct, two_sided, Some(level))?
            .with_dynamic_cubemaps(method.dynamic.clone());
        if self.dynamic_lights
            && !transparent
            && let Err(why) = made.add_dynamic_light(shaders, &method.method, &spec, DepthConvention::Direct, two_sided)
        {
            self.stats.fail(format!("re-render light pass: {why}"));
        }
        // What a re-render light's map draws the part with: entry 10
        // (`generate_shadow` reach_tag_test 0x14082DD80 draws the structure
        // through `c_structure_renderer::render_shadows_generate` 0x14080B9B0,
        // pass 3).
        if self.dynamic_lights && !transparent {
            made.add_shadow_generate(shaders, &definition, &method.method, &spec, DepthConvention::Direct);
        }
        // Stage 2's depth (`c_structure_renderer::render_z_prepass`): an
        // opaque method without cutouts occludes the decorators and the
        // single-pass stage.
        if key.z_prepass && !transparent && !definition.is_decal() {
            made.add_z_prepass(shaders, &definition, &method.method, &spec, DepthConvention::Direct, two_sided);
        }
        Ok(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::geometry::geometry_definitions::MeshOwner;
    use blam_tags::render_model::{RenderMesh, RenderVertex};
    use blam_sim::scenario::scenario_lightmap_reach::ClusterPerVertex;
    use blam_tags::math::{RealPoint3d, RealVector3d};
    use blam_tags::render_model::GeometryPartType;

    fn part(per_vertex: bool) -> RenderMeshPart {
        let mut part = RenderMeshPart { material_index: 0, index_start: 0, index_count: 3, part_type: GeometryPartType::OpaqueNonShadowing, sort_position: None, flags: Default::default() };
        part.flags.per_vertex_lightmap_part = per_vertex;
        part
    }

    /// A flagged part of a cluster with a per-vertex binding reads its
    /// block; an unflagged part of the same cluster reads the maps; with no
    /// maps, the default. The control: the flag alone, without a binding,
    /// is not per vertex.
    #[test]
    fn cluster_parts_take_the_lightmap_path_their_flags_and_bindings_say() {
        let tag = |path: &str| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.to_owned() };
        let mut lighting = ReachBspLighting {
            per_pixel: Some((tag("a"), tag("b"), 2.0)),
            clusters: vec![Some(ClusterPerVertex { block: 3, offset: 10, hdr_scale: 1.0 }), None],
            ..Default::default()
        };
        assert_eq!(cluster_part_lighting(&part(true), &lighting, 0, false), ReachPartLighting::PerVertex { block: 3 });
        assert_eq!(cluster_part_lighting(&part(false), &lighting, 0, false), ReachPartLighting::PerPixel);
        assert_eq!(cluster_part_lighting(&part(true), &lighting, 1, false), ReachPartLighting::PerPixel, "flagged, but no binding");
        lighting.per_pixel = None;
        assert_eq!(cluster_part_lighting(&part(false), &lighting, 0, false), ReachPartLighting::Default);
    }

    /// The z prepass's parts (`sub_14080BF10`): a cluster's `shader`,
    /// `shader_terrain` and `shader_mux` parts; an instance's `shader` and
    /// `shader_terrain` parts under 4000 indices that are not water. The
    /// controls: foliage, decals and an instanced mux lay none, nor does
    /// a part with no method.
    #[test]
    fn z_prepass_parts_follow_the_game() {
        let group = |g: &[u8; 4]| Some(u32::from_be_bytes(*g));
        let small = part(false);
        let mut big = part(false);
        big.index_count = 4000;
        let mut water = part(false);
        water.flags.is_water_surface = true;
        for g in [b"rmsh", b"rmtr", b"rmmx"] {
            assert!(z_prepass_draws(group(g), false, &small), "cluster {g:?}");
            assert!(z_prepass_draws(group(g), false, &big), "a cluster part has no index limit");
        }
        for g in [b"rmsh", b"rmtr"] {
            assert!(z_prepass_draws(group(g), true, &small), "instance {g:?}");
            assert!(!z_prepass_draws(group(g), true, &big), "an instance part of 4000 indices");
            assert!(!z_prepass_draws(group(g), true, &water), "an instanced water part");
        }
        for g in [b"rmfl", b"rmd ", b"rmw ", b"rmcs", b"rmgl"] {
            assert!(!z_prepass_draws(group(g), false, &small) && !z_prepass_draws(group(g), true, &small), "{g:?}");
        }
        assert!(!z_prepass_draws(group(b"rmmx"), true, &small), "the game's instance list names rmmm, not rmmx");
        assert!(!z_prepass_draws(None, false, &small));
    }

    /// The ramp in m10_030 offsets its cutouts with a height map in the
    /// colour passes. Its shadow pass uses the original UVs. That pass is
    /// still needed for a light's shadow map, but must never occlude the
    /// scene behind the ramp in camera depth.
    #[test]
    fn m10_grate_skips_camera_prepass_and_keeps_alpha_tested_shadows() {
        use crate::render::render_lightmap_shadows::SHADOW_GENERATE;
        use crate::render::views::render_player_view_reach::Z_PREPASS;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(blam_tags::game::GameId::HaloReach) else { return };
        let mut shaders = ReachShaders::new(&crate::host::test_host(), &source);
        let mut builder = ReachStructureBuilder::new(&source, &blam_tags::test_kits::definitions_root()).with_dynamic_lights(true);
        for (slot, name) in ["m10_grate", "m10_concrete"].into_iter().enumerate() {
            let method = TagReference { group: Some(u32::from_be_bytes(*b"rmsh")), path: format!("levels\\solo\\m10\\shaders\\{name}") };
            builder.request(0, slot as u16, Some(&method), ReachPartLighting::PerPixel, Halo3Vertex::Rigid, false, true, [1.0; 4]);
        }
        let (materials, stats) = builder.finish(&mut shaders, &[], &[]);
        assert_eq!(stats.built, 2, "{:?}", stats.failures);
        let entries = ReachStructureBuilder::entries(materials);
        let grate = &entries[0].passes;
        for entry in [ALBEDO, STATIC_LIGHTING, SINGLE_PASS_FAR, SHADOW_GENERATE] {
            let pass = grate.pass(entry, VertexKind::Rigid).expect("the grate retains its colour and shadow passes");
            let fragment = grate.stage(pass.fragment.expect("cutout pixel shader")).unwrap();
            let crate::rasterizer::rasterizer_shader_definitions::StageSource::Glsl { source, .. } = fragment.source else { panic!("translated GLSL") };
            assert!(source.contains("calc_alpha_test_on_ps"), "{entry:?} lost the alpha test");
            if entry != SHADOW_GENERATE {
                assert!(source.contains("calc_parallax_simple_ps"), "{entry:?} lost the height offset");
                assert_eq!(pass.state.depth_write, entry != STATIC_LIGHTING);
                assert_eq!(pass.state.stencil, crate::render::views::render_player_view_reach::reach_stencil_mode(16));
            }
        }
        assert!(grate.pass(Z_PREPASS, VertexKind::Rigid).is_none());
        let concrete = entries[1].passes.pass(Z_PREPASS, VertexKind::Rigid).expect("solid concrete still occludes");
        assert!(concrete.fragment.is_none());
    }

    /// The BSP postprocess's `cannot render two pass` (X `0x82FEA690`): set
    /// for an `rmfl` part whatever the tag's bit, cleared for every other
    /// group even where the tag sets it, and clear on a water surface. So
    /// m10's vasewillow foliage (instance part, per vertex, `foliage`
    /// definition's entries) draws `single_pass_per_vertex` alone in the
    /// single-pass stage, no albedo and no static lighting: one lit draw per
    /// instance, as the MCC Sapien capture shows. The control: the same part
    /// under a `shader` draws two-pass (albedo, static, far twin).
    #[test]
    fn foliage_parts_cannot_render_two_pass() {
        let group = |g: &[u8; 4]| Some(u32::from_be_bytes(*g));
        let plain = part(false);
        let mut flagged = part(false);
        flagged.flags.cannot_render_two_pass = true;
        let mut water = part(false);
        water.flags.is_water_surface = true;
        assert!(cannot_render_two_pass(group(b"rmfl"), &plain), "foliage, tag bit clear");
        assert!(!cannot_render_two_pass(group(b"rmsh"), &flagged), "the tag's bit is overwritten");
        assert!(!cannot_render_two_pass(group(b"rmfl"), &water), "water takes specialised render 6");
        assert!(!cannot_render_two_pass(None, &plain));
        // `shaders\foliage.render_method_definition`'s entry points.
        let foliage: Vec<String> = [
            "albedo", "static_per_pixel", "static_sh", "static_per_vertex", "shadow_generate", "static_prt_ambient", "single_pass_per_pixel", "single_pass_per_vertex",
            "single_pass_single_probe", "single_pass_single_probe_ambient", "imposter_static_lighting_sh", "imposter_static_lighting_prt_ambient",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let lighting = ReachPartLighting::PerVertex { block: 0 };
        let willow = cannot_render_two_pass(group(b"rmfl"), &plain);
        assert_eq!(part_entries(&foliage, false, willow, true, lighting), [(SINGLE_PASS, "single_pass_per_vertex")]);
        let control = cannot_render_two_pass(group(b"rmsh"), &plain);
        assert_eq!(
            part_entries(&foliage, false, control, true, lighting),
            [(ALBEDO, "albedo"), (LIT, "static_per_vertex"), (SINGLE_PASS_FAR, "single_pass_per_vertex")]
        );
    }

    /// A foliage part of a cluster takes the default whatever its flags and
    /// the cluster's binding (MCC's cluster-part gate answers 0 for `rmfl`,
    /// reach_tag_test `sub_140807890`). The control: the same flagged part of
    /// the same cluster, not foliage, reads its per-vertex block, and an
    /// unflagged one the maps.
    #[test]
    fn foliage_cluster_parts_are_never_lightmapped() {
        let tag = |path: &str| TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.to_owned() };
        let lighting = ReachBspLighting {
            per_pixel: Some((tag("a"), tag("b"), 2.0)),
            clusters: vec![Some(ClusterPerVertex { block: 3, offset: 10, hdr_scale: 1.0 })],
            ..Default::default()
        };
        assert_eq!(cluster_part_lighting(&part(true), &lighting, 0, true), ReachPartLighting::Default);
        assert_eq!(cluster_part_lighting(&part(false), &lighting, 0, true), ReachPartLighting::Default);
        assert_eq!(cluster_part_lighting(&part(true), &lighting, 0, false), ReachPartLighting::PerVertex { block: 3 }, "control");
        assert_eq!(cluster_part_lighting(&part(false), &lighting, 0, false), ReachPartLighting::PerPixel, "control");
    }

    /// An instance follows its record; a per-pixel record needs its own UVs
    /// and the maps.
    #[test]
    fn instances_follow_their_record() {
        let probe = ReachInstanceLighting::Probe { probe: 2, terms: [[0.0; 4]; 4] };
        assert_eq!(instance_part_lighting(Some(&probe), false, true), ReachPartLighting::Probe);
        assert_eq!(instance_part_lighting(Some(&ReachInstanceLighting::PerVertex { block: 4, hdr_scale: 1.0 }), false, false), ReachPartLighting::PerVertex { block: 4 });
        assert_eq!(instance_part_lighting(Some(&ReachInstanceLighting::PerPixel), true, true), ReachPartLighting::PerPixel);
        assert_eq!(instance_part_lighting(Some(&ReachInstanceLighting::PerPixel), false, true), ReachPartLighting::Default);
        assert_eq!(instance_part_lighting(None, true, true), ReachPartLighting::Default);
    }

    /// Opaque: albedo then the static entry; transparent: the static entry
    /// alone; single-pass: the twin alone; an entry the definition lacks is
    /// dropped (the control: the full list differs from a short one).
    #[test]
    fn part_entries_follow_the_digest() {
        let full: Vec<String> = ["albedo", "static_per_pixel", "static_sh", "single_pass_per_pixel", "static_per_vertex"].iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(part_entries(&full, false, false, false, ReachPartLighting::PerPixel), [(ALBEDO, "albedo"), (LIT, "static_per_pixel")]);
        assert_eq!(part_entries(&full, true, false, false, ReachPartLighting::Default), [(LIT, "static_sh")]);
        assert_eq!(part_entries(&full, false, true, false, ReachPartLighting::PerPixel), [(SINGLE_PASS, "single_pass_per_pixel")]);
        assert_eq!(part_entries(&full, false, false, false, ReachPartLighting::PerVertex { block: 0 }), [(ALBEDO, "albedo"), (LIT, "static_per_vertex")]);
        // An instance part also answers the far stage with its twin; a
        // cluster part (above) does not.
        assert_eq!(
            part_entries(&full, false, false, true, ReachPartLighting::PerPixel),
            [(ALBEDO, "albedo"), (LIT, "static_per_pixel"), (SINGLE_PASS_FAR, "single_pass_per_pixel")]
        );
        let short: Vec<String> = vec!["albedo".to_owned()];
        assert_eq!(part_entries(&short, false, false, true, ReachPartLighting::PerPixel), [(ALBEDO, "albedo")]);
    }

    /// F17: a per-vertex structure part's lit pass (forge_halo's rocks,
    /// `shader_terrain`, `static_per_vertex`) reads the direction LUT as the
    /// DX11 compile names it, `UserParameterTexture_g_direction_lut`, a
    /// method parameter the GL preview's material never binds (none of its
    /// entries reads it). It binds the parameter's default bitmap,
    /// `rasterizer\direction_lut_1002`, not the white stand-in (which
    /// pointed every probe's lobe along (1, 1, 1) and left sideways-facing
    /// rocks near black): its texel 16 decodes, `.wzyx`, to the LUT's
    /// direction 16 as blam-sim reads it. The control: the same method on
    /// the default path reads no LUT.
    #[test]
    fn a_per_vertex_part_binds_the_direction_lut() {
        use blam_sim::tag_files::test_kits::kit_root;
        use blam_sim::tag_files::test_kits::kit_source_at;
        use blam_tags::game::GameId;
        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let source = kit_source_at(&root, GameId::HaloReach);
        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut builder = ReachStructureBuilder::new(&source, &blam_tags::test_kits::definitions_root());
        let rocks = TagReference { group: Some(u32::from_be_bytes(*b"rmtr")), path: "levels\\multi\\forge_halo\\shaders\\forge_halo_rocks".to_owned() };
        let per_vertex = builder.request(0, 0, Some(&rocks), ReachPartLighting::PerVertex { block: 0 }, Halo3Vertex::Rigid, false, false, [1.0; 4]);
        let default = builder.request(0, 0, Some(&rocks), ReachPartLighting::Default, Halo3Vertex::Rigid, false, false, [1.0; 4]);
        let (built, stats) = builder.finish(&mut shaders, &[], &[]);
        let game = |at: u32| built[at as usize].game.clone().unwrap_or_else(|| panic!("material {at} did not build: {stats:?}"));
        let material = game(per_vertex);
        let keys = material.bound_texture_keys(LIT);
        let bound: Vec<_> = keys.iter().filter(|(name, _)| name.ends_with("g_direction_lut")).collect();
        assert_eq!(bound.len(), 1, "the per-vertex pass reads the LUT once: {keys:?}");
        assert_eq!(bound[0].0, "UserParameterTexture_g_direction_lut");
        assert!(!crate::render_methods::render_method_submit_reach::is_stand_in(&bound[0].1), "a stand-in: {keys:?}");
        let lut = material.parameter_texture("UserParameterTexture_g_direction_lut").expect("the LUT is a parameter texture");
        let blam_sim::bitmaps::bitmap_images::Image::Flat(image) = &*lut.image else { panic!("a flat LUT") };
        assert_eq!((image.width, image.height), (92, 1));
        let tag = crate::host::loader(&crate::host::test_host(), &source).load("rasterizer\\direction_lut_1002", "bitmap", *b"bitm").unwrap();
        let expected = blam_sim::scenario::scenario_lightmap_reach::direction_lut_read(&tag).unwrap()[16];
        // The decode biases each signed word's high byte by 128.
        let channel = |c: usize| (f32::from(image.rgba[16 * 4 + c]) - 128.0) / 127.0;
        let got = [channel(3), channel(2), channel(1)];
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 0.02, "texel 16 {got:?}, the LUT's {expected:?}");
        }
        let control = game(default).bound_texture_keys(LIT);
        assert!(control.iter().all(|(name, _)| !name.ends_with("g_direction_lut")), "{control:?}");
    }

    /// Why a parameter texture that binds the stand-in is what the game
    /// does too, if it is (`render_method_submit`'s bitmap loop, Ares
    /// `render_methods/render_method_submit.cpp` 1917-1945: an extern is
    /// filled at draw time by `set_dynamic_extern_texture`; a `NONE`
    /// reference with no extern binds nothing).
    fn game_leaves_unbound(reader: &blam_sim::tag_files::tag_loader::TagLoader, method: &blam_tags::render_method::RenderMethod, uniform: &str) -> Option<&'static str> {
        use crate::render_methods::render_method_submit::ParameterBinding;
        use crate::render_methods::render_method_submit::parameter_binding;
        // `shadow_generate.fx`: a dynamic light entry declares it
        // `PARAM_SAMPLER_2D_FIXED(shadow_depth_map_1, 5)`, the sampler the
        // re-render light binds its shadow map to; no method value names it
        // (`pass_textures`' `dynamic_light` branch binds the light's map).
        if uniform == "UserParameterTexture_shadow_depth_map_1" {
            return Some("the re-render light's shadow map, a fixed sampler the light binds");
        }
        match parameter_binding(reader, method, uniform)? {
            ParameterBinding::Extern(_) => Some("an extern, filled at draw time"),
            ParameterBinding::Nothing => Some("no value and no default: the game binds nothing"),
            ParameterBinding::Bitmap { path, .. } => reader.load(&path, "bitmap", *b"bitm").is_err().then_some("its bitmap is missing from the kit: a NONE reference, nothing bound"),
        }
    }

    /// Each method parameter texture (`UserParameterTexture_<name>`) a
    /// structure part's or a placed object's pass reads in `level` that
    /// binds the stand-in: `(failures, allowed)`, a failure being one the
    /// game binds a bitmap for, by material and entry.
    fn parameter_texture_fallthroughs(level: &str) -> Option<(Vec<String>, Vec<String>)> {
        use blam_sim::tag_files::tag_fields::elements;
        use blam_sim::tag_files::tag_fields::object_block;
        use blam_sim::tag_files::test_kits::kit_root;
        use blam_sim::tag_files::test_kits::kit_source_at;
        use blam_tags::game::GameId;
        use blam_shade::interface::{TextureOrigin, texture_binding_name};
        let root = kit_root(GameId::HaloReach)?;
        let source = kit_source_at(&root, GameId::HaloReach);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let Ok(scenario) = reader.load(level, "scenario", *b"scnr") else {
            eprintln!("kit skipped: no {level}.scenario");
            return None;
        };
        // (group tag, extension, path) of each render method.
        type Method = (u32, String, String);
        let reference = |element: &blam_tags::TagStruct<'_>, field: &str| -> Option<Method> {
            let (group, path) = element.read_tag_ref_with_group(field)?;
            Some((group, blam_tags::paths::group_tag_to_extension(group)?.to_owned(), path))
        };
        let unique = |list: &mut Vec<Method>| {
            list.sort_by_key(|a| a.2.to_ascii_lowercase());
            list.dedup_by(|a, b| a.2.eq_ignore_ascii_case(&b.2));
        };
        // Structure: every BSP material on every lightmap path and vertex.
        let mut structure: Vec<Method> = Vec::new();
        for bsp in elements(scenario.root(), "structure bsps") {
            let Some(path) = bsp.read_tag_ref_path("structure bsp") else { continue };
            let Ok(sbsp) = reader.load(&path, "scenario_structure_bsp", *b"sbsp") else { continue };
            structure.extend(elements(sbsp.root(), "materials").iter().filter_map(|m| reference(m, "render method")));
        }
        unique(&mut structure);
        // Objects: each palette's object, its model's render model's materials.
        let mut objects: Vec<Method> = Vec::new();
        for palette in ["scenery palette", "crate palette", "machine palette", "control palette", "biped palette", "vehicle palette", "weapon palette", "equipment palette"] {
            for entry in elements(scenario.root(), palette) {
                let Some((group, path)) = entry.read_tag_ref_with_group("name") else { continue };
                let Some(extension) = blam_tags::paths::group_tag_to_extension(group) else { continue };
                let Ok(tag) = reader.load(&path, extension, group.to_be_bytes()) else { continue };
                let Some(model) = object_block(&tag, "model").and_then(|holder| holder.read_tag_ref_path("model")).filter(|p| !p.is_empty()) else { continue };
                let Ok(model) = reader.load(&model, "model", *b"hlmt") else { continue };
                let Some(render) = model.root().read_tag_ref_path("render model").filter(|p| !p.is_empty()) else { continue };
                let Ok(render) = reader.load(&render, "render_model", *b"mode") else { continue };
                objects.extend(elements(render.root(), "materials").iter().filter_map(|m| reference(m, "render method")));
            }
        }
        unique(&mut objects);

        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut materials: Vec<(String, Arc<crate::render_methods::render_method_submit_reach::ReachMaterial>, Arc<blam_tags::render_method::RenderMethod>)> = Vec::new();
        let mut builder = ReachStructureBuilder::new(&source, &blam_tags::test_kits::definitions_root()).with_dynamic_lights(true);
        let lightings = [ReachPartLighting::PerVertex { block: 0 }, ReachPartLighting::PerPixel, ReachPartLighting::Probe, ReachPartLighting::Default];
        let mut asked = Vec::new();
        for (i, (group, extension, path)) in structure.iter().enumerate() {
            let Ok(method) = blam_sim::tag_files::tag_loader::reach_read_method(&reader, path, extension, *group) else { continue };
            let method = Arc::new(method);
            let request = TagReference { group: Some(*group), path: path.clone() };
            for lighting in lightings {
                for vertex in [Halo3Vertex::World, Halo3Vertex::Rigid] {
                    for single in [false, true] {
                        let at = builder.request(0, i as u16, Some(&request), lighting, vertex, single, false, [1.0; 4]);
                        asked.push((at, format!("{path} {lighting:?} {vertex:?}{}", if single { " single-pass" } else { "" }), Arc::clone(&method)));
                    }
                }
            }
        }
        let (built, _) = builder.finish(&mut shaders, &[], &[]);
        for (at, label, method) in asked {
            if let Some(game) = built[at as usize].game.clone() {
                materials.push((label, game, method));
            }
        }
        let mut caches = crate::host::resolve_caches(&source);
        for (group, extension, path) in &objects {
            let preview = blam_sim::models::models::RenderModelMaterial { shader_path: path.clone(), shader_group: *group, ..Default::default() };
            let resolved = crate::host::test_host().resolve_model_textures(&reader, &mut caches, std::slice::from_ref(&preview));
            let Some(gen3) = resolved.first().and_then(|r| r.gen3.clone()) else { continue };
            let Ok(read) = blam_sim::tag_files::tag_loader::reach_read_method(&reader, path, extension, *group) else { continue };
            let Ok(made) = crate::render_methods::render_method_submit_reach::ReachMaterial::new(&mut shaders, &read, gen3, blam_sim::render::render_view::DepthConvention::Direct, false) else { continue };
            materials.push((format!("{path} (object)"), Arc::new(made), Arc::new(read)));
        }
        println!("{level}: {} structure methods, {} object methods, {} materials", structure.len(), objects.len(), materials.len());
        let (mut failures, mut allowed) = (Vec::new(), Vec::new());
        for (label, material, method) in &materials {
            for (entry, keys) in material.all_bound_texture_keys() {
                for (name, key) in keys {
                    if texture_binding_name(&name).0 != TextureOrigin::UserParameter || !crate::render_methods::render_method_submit_reach::is_stand_in(&key) || material.binds_at_draw(&name) {
                        continue;
                    }
                    match game_leaves_unbound(&reader, method, &name) {
                        Some(why) => allowed.push(format!("{name}: {why} ({label} {})", entry.0)),
                        None => failures.push(format!("{label} {}: {name}", entry.0)),
                    }
                }
            }
        }
        // The control: a name no method declares does fall through.
        let Some((_, material, _)) = materials.first() else { panic!("{level}: no material built") };
        assert!(crate::render_methods::render_method_submit_reach::is_stand_in(&material.key_for_binding("UserParameterTexture_no_such_parameter", InterfaceTextureKind::D2)), "an unknown name resolved");
        for list in [&mut failures, &mut allowed] {
            list.sort();
            list.dedup();
        }
        Some((failures, allowed))
    }

    /// F17 guard: on forge_halo and m10, every method parameter texture a
    /// structure part's pass (each lightmap path, world and rigid, two-pass
    /// and single-pass, with the re-render light pass) or a placed object's
    /// pass reads binds the bitmap the game binds (the method's own, its
    /// option's or `global_shader_options`' default), never the stand-in.
    /// The stand-in is allowed only where the game binds no bitmap either
    /// (`game_leaves_unbound`: an extern filled at draw time, a parameter
    /// with no value and no default, a bitmap missing from the kit) and for
    /// the dynamic environment maps (the instance's cubemap at draw time).
    /// The control (inside): an unknown name does fall through.
    #[test]
    fn every_parameter_texture_a_level_pass_reads_binds_a_bitmap() {
        let mut failures = Vec::new();
        for level in ["levels\\multi\\forge_halo\\forge_halo", "levels\\solo\\m10\\m10"] {
            let Some((found, allowed)) = parameter_texture_fallthroughs(level) else { continue };
            let mut reasons: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            for line in &allowed {
                *reasons.entry(line.split(" (").next().unwrap_or(line).to_owned()).or_default() += 1;
            }
            for (reason, count) in &reasons {
                println!("{level}: allowed {count}× {reason}");
            }
            for line in &found {
                println!("falls through: {line}");
            }
            failures.extend(found);
        }
        assert!(failures.is_empty(), "{} parameter textures fall through to the stand-in where the game binds a bitmap (listed above)", failures.len());
    }

    /// F17: a Reach halogram's lit pass no longer binds `opacity_texture`.
    /// `halogram.fx` includes `entry_points.fx`, whose
    /// `calc_alpha_blend_opacity` samples `opacity_texture` in blend.fx's
    /// `#else` branch; a halogram's definition has no `alpha_blend_source`
    /// category, so every `ALPHA_BLEND_SOURCE(..)` test is false and nothing
    /// reads the sample. fxc removes it (no `halogram_templates` template
    /// names `opacity_texture`); the wgpu emitter now does too (dead
    /// locals). The control: `for_forge_glass` (`shader`, template
    /// `_0_1_0_1_1_1_0_3_0_0_0_3`, `alpha_blend_source` 3: opacity map
    /// alpha) still reads it, bound to its own bitmap.
    #[test]
    fn a_halogram_reads_no_opacity_texture_and_glass_still_does() {
        use blam_sim::tag_files::test_kits::kit_root;
        use blam_sim::tag_files::test_kits::kit_source_at;
        use blam_tags::game::GameId;
        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let source = kit_source_at(&root, GameId::HaloReach);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let mut shaders = crate::rasterizer::rasterizer_shader_definitions_reach::ReachShaders::new(&crate::host::test_host(), &source);
        let mut caches = crate::host::resolve_caches(&source);
        let mut build = |path: &str, group: &[u8; 4]| {
            let group = u32::from_be_bytes(*group);
            let extension = blam_tags::paths::group_tag_to_extension(group).expect("a render method group");
            let preview = blam_sim::models::models::RenderModelMaterial { shader_path: path.to_owned(), shader_group: group, ..Default::default() };
            let resolved = crate::host::test_host().resolve_model_textures(&reader, &mut caches, std::slice::from_ref(&preview));
            let gen3 = resolved.first().and_then(|r| r.gen3.clone()).unwrap_or_else(|| panic!("{path}: no gen3 material"));
            let method = blam_sim::tag_files::tag_loader::reach_read_method(&reader, path, extension, group).unwrap();
            crate::render_methods::render_method_submit_reach::ReachMaterial::new(&mut shaders, &method, gen3, blam_sim::render::render_view::DepthConvention::Direct, false).unwrap()
        };
        let opacity = "UserParameterTexture_opacity_texture";
        for halogram in ["levels\\shared\\shaders\\lights\\fx_lightvolume_comb_dusty_red", "levels\\solo\\m10\\shaders\\m10_computer_screen_holo"] {
            let material = build(halogram, b"rmhg");
            let passes = material.all_bound_texture_keys();
            assert!(!passes.is_empty(), "{halogram}: no pass");
            for (entry, keys) in &passes {
                assert!(keys.iter().all(|(name, _)| name != opacity), "{halogram} {}: {keys:?}", entry.0);
            }
        }
        let glass = build("objects\\levels\\forge\\shaders\\for_forge_glass", b"rmsh");
        let bound: Vec<_> = glass.all_bound_texture_keys().into_iter().flat_map(|(_, keys)| keys).filter(|(name, _)| name == opacity).collect();
        assert!(!bound.is_empty(), "the glass reads its opacity map");
        assert!(bound.iter().all(|(_, key)| !crate::render_methods::render_method_submit_reach::is_stand_in(key)), "{bound:?}");
    }

    #[test]
    fn forge_halo_cliff_uses_the_world_uv_stream_before_interpolation() {
        use blam_tags::render_model::MeshVertexType;
        // Imported mesh 130, part 27, triangle 359. Interpolating the raw
        // tag values first collapses the vertical gradient of the cliff.
        let coords = [[1.0484993, 0.73670787], [1.044216, 0.73649], [1.0349629, 0.7361146]];
        let vertices = coords.map(|[x, y]| RenderVertex { texcoord: RealPoint2d { x, y }, ..Default::default() });
        let mut mesh = LevelMesh { mesh: RenderMesh { vertices: vertices.to_vec(), vertex_type: MeshVertexType::World, ..Default::default() }, ..Default::default() };
        let texcoords = |mesh: &LevelMesh| reach_level_vertices(mesh, None).as_chunks::<LEVEL_STRIDE>().0.iter()
            .map(|row| [28, 32].map(|at| f32::from_le_bytes(row[at..at + 4].try_into().unwrap()))).collect::<Vec<_>>();
        assert_eq!(texcoords(&mesh), [[1.0488281, 0.7368164], [1.0439453, 0.7363281], [1.0351563, 0.7363281]]);
        mesh.vertex_type = MeshVertexType::Rigid;
        assert_eq!(texcoords(&mesh), coords);
    }

    /// 56-byte records: the position's w the handedness, the lightmap
    /// texcoord last, an instance's own UVs in place of the mesh's.
    #[test]
    fn level_vertices_carry_handedness_and_the_lightmap_texcoord() {
        let v = RenderVertex {
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tangent: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            binormal: RealVector3d { i: 0.0, j: -1.0, k: 0.0 },
            lightmap_texcoord: RealPoint2d { x: 0.25, y: 0.75 },
            ..Default::default()
        };
        let mesh = LevelMesh { mesh: RenderMesh { vertices: vec![v], indices: vec![0], ..Default::default() }, owner: MeshOwner::Cluster(0), ..Default::default() };
        let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let bytes = reach_level_vertices(&mesh, None);
        assert_eq!(bytes.len(), LEVEL_STRIDE);
        assert_eq!(float(&bytes, 12), 0.0, "a mirrored binormal: w = 0");
        assert_eq!((float(&bytes, 48), float(&bytes, 52)), (0.25, 0.75));
        let own = reach_level_vertices(&mesh, Some(&[RealPoint2d { x: 0.5, y: 0.5 }]));
        assert_eq!(float(&own, 48), 0.5);
        let layout = reach_level_layout();
        assert_eq!(layout.attributes.iter().map(|a| a.format.size()).sum::<u32>(), layout.stride);
    }
}
