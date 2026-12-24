//! What every builder of a material is given, and what builders share: one
//! pass for equal requests, one way from a tag's sampler to ours, and what the
//! place a material stands in adds to it.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use blam_shade::engine_constants::EngineConstant;
use blam_shade::interface::{BlockLifetime, MAX_SAMPLERS, TextureKind, WgpuInterface};
use blam_shade::shader_library::{PassRequest, PassResult, ShaderFault, ShaderFaultKind, ShaderFile, ShaderSession, TranslatedPass};
use blam_shade::stage::{ShaderId, ShaderStage};
use blam_sim::bitmaps::bitmap_images::{Sampler, mcc_sampler_filter};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::render_methods::surface_shader::{SurfaceShader, made_stand_in, made_stand_in_name};
use blam_sim::scenario::scenario_lightmap_halo4::Halo4BspLighting;
use blam_sim::tag_files::Tags;
use blam_tags::TagKey;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::{LoadPool, RequestSink, panic_detail};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::render_method_submit::{MaterialPasses, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, StorageData};

/// What every builder of a material is given: one a job, shared by its
/// workers. A load gets it from
/// [`LoadCx::materials`](crate::main::preview_load::LoadCx::materials), an edit
/// or a refresh from
/// [`MaterialStores::build`](crate::render::render_world::MaterialStores::build).
/// Notes go to `tags`' report.
pub struct MaterialBuild<'a> {
    pub game: GameId,
    pub tags: &'a Tags,
    pub shaders: &'a ShaderSession,
    pub passes: &'a PassStore,
    pub textures: &'a TextureTable,
    pub sink: &'a RequestSink,
    pub(crate) pool: Option<&'a LoadPool>,
    /// The level's `anisotropy level` of its performance throttles; 1.0
    /// without a level.
    pub anisotropy_level: f32,
}

impl<'a> MaterialBuild<'a> {
    pub(crate) fn with_load_pool(mut self, pool: &'a LoadPool) -> Self {
        self.pool = Some(pool);
        self
    }

    pub(crate) fn translate_passes(&self, requests: &[PassRequest]) -> Vec<PassResult> {
        let pass = |request: &PassRequest| self.shaders.pass(request);
        // Layers and material keys may already be using the load's workers.
        // Borrow only the places still free in that same pool.
        match self.pool {
            Some(pool) if requests.len() > 1 => pool.map(requests, pass),
            Some(_) | None => requests.iter().map(pass).collect(),
        }
    }
}

/// What `make` makes for the parts that draw with `shader`. A panic in it costs
/// those parts alone: it becomes a note that names the shader, and the rest of
/// the load goes on.
pub(crate) fn guarded_material<T: Default>(tags: &Tags, shader: Option<&TagKey>, make: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(make)).unwrap_or_else(|panic| {
        tags.note(crashed(tags, shader, panic.as_ref()));
        T::default()
    })
}

/// [`guarded_material`] for a maker that answers with an error: a panic in it
/// becomes that error, which names the shader, and the caller notes it as it
/// notes any other.
pub(crate) fn guarded_result<T>(tags: &Tags, shader: Option<&TagKey>, make: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(make)).unwrap_or_else(|panic| Err(crashed(tags, shader, panic.as_ref())))
}

fn crashed(tags: &Tags, shader: Option<&TagKey>, panic: &(dyn std::any::Any + Send)) -> String {
    format!("{}: making its material crashed: {}", shader_name(tags, shader), panic_detail(panic))
}

/// Why [`made_or_stand_in`]'s maker made nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unmade {
    /// The shader draws nothing here, as in the game: no stand-in.
    Nothing,
    /// We could not make it (its note is made).
    Failed,
}

/// What `make` makes of `shader`, the shader of `key` on a model or a
/// structure. Where we fail to make it ([`Unmade::Failed`]), the game's
/// stand-in for the shader's group is made in its place, with a note: a
/// material we fail to make stands as the game's stand-in, the same way a tag
/// that can't be read does ([`made_stand_in`]). Halo CE has none and keeps the
/// part undrawn. A shader that is [`SurfaceShader::Failed`] already had its
/// stand-in tried when it loaded.
pub(crate) fn made_or_stand_in<T>(
    cx: &MaterialBuild<'_>,
    key: Option<&TagKey>,
    shader: &SurfaceShader,
    make: impl Fn(&SurfaceShader) -> Result<T, Unmade>,
) -> Option<T> {
    if matches!(shader, SurfaceShader::Failed { .. }) {
        return None;
    }
    match make(shader) {
        Ok(made) => return Some(made),
        Err(Unmade::Nothing) => return None,
        Err(Unmade::Failed) => {}
    }
    let stand_in = made_stand_in(cx.tags, key?)?;
    let made = make(&stand_in).ok()?;
    cx.tags.note(format!(
        "{}: drawn as {} where its material could not be made",
        shader_name(cx.tags, key),
        key.and_then(|key| made_stand_in_name(cx.tags, key.group)).unwrap_or_default(),
    ));
    Some(made)
}

/// The shader of a surface, as a note names it.
pub(crate) fn shader_name(tags: &Tags, shader: Option<&TagKey>) -> String {
    match shader {
        None => "a material without a shader".to_owned(),
        Some(shader) => match tags.group_name(shader.group) {
            Some(group) => format!("{}.{group}", shader.name),
            None => shader.name.to_string(),
        },
    }
}

/// Sends a finished material's stages and pictures ahead, so that its
/// pipelines and textures are on their way before the first frame asks.
pub(crate) fn request_ahead(sink: &RequestSink, material: &dyn MaterialPasses) {
    material.passes(&mut |_, _, pass| {
        sink.stage(&pass.vertex);
        if let Some(fragment) = &pass.fragment {
            sink.stage(fragment);
        }
    });
    if !warm_all_images() {
        return;
    }
    material.images(&mut |texture, kind| {
        if texture.frame_target().is_none() {
            sink.texture(texture, kind);
        }
    });
}

/// Diagnostic control: let the warm draw bindings request their textures
/// without first requesting every image of every material. Animated frames
/// can then arrive late; keep the full sweep in normal editor builds.
pub(crate) fn warm_all_images() -> bool {
    #[cfg(feature = "test-support")]
    {
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALL.get_or_init(|| std::env::var_os("BLAM_WARM_BOUND_ONLY").is_none() && !camera_images_only())
    }
    #[cfg(not(feature = "test-support"))]
    true
}

#[cfg(feature = "test-support")]
pub(crate) fn camera_images_only() -> bool {
    static CAMERA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CAMERA.get_or_init(|| std::env::var_os("BLAM_CAMERA_IMAGES").is_some())
}

/// A shader that did not become a pass, as one line for the user.
pub(crate) fn fault_text(fault: &ShaderFault) -> String {
    let what = &fault.what;
    match &fault.why {
        ShaderFaultKind::MissingFile(file) => match file {
            ShaderFile::Include(name) | ShaderFile::Kit(name) => format!("{what}: {name} is missing"),
            ShaderFile::Embedded { shader, file } => format!("{what}: {shader} does not hold {file}"),
            ShaderFile::Tag { name, field, .. } => format!("{what}: {name} has no {field}"),
        },
        ShaderFaultKind::Translate(why) | ShaderFaultKind::Link(why) => format!("{what}: {why}"),
        ShaderFaultKind::NoSuchEntry => format!("{what}: no such entry"),
        ShaderFaultKind::TooManySamplers { interface } => {
            format!("{what}: {} textures, and a pass binds {MAX_SAMPLERS} samplers", interface.textures.len())
        }
    }
}

/// The one way from a tag's sampler to ours: address modes U, V and W, and the
/// filter that `game` makes of the stored mode
/// ([`mcc_sampler_filter`]; `level` is [`MaterialBuild::anisotropy_level`]).
///
/// `game` `None`: a pass that sets its sampler itself (decorators, screen
/// passes, light shafts); the stored mode stays. The border is transparent
/// black in every game.
pub fn baked_sampler(sampler: Sampler, game: Option<GameId>, level: f32) -> SamplerState {
    let address = |mode| match mode {
        BitmapAddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
        BitmapAddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
        BitmapAddressMode::BlackBorder => wgpu::AddressMode::ClampToBorder,
        // wgpu cannot mirror once.
        BitmapAddressMode::Wrap | BitmapAddressMode::MirrorOnce | BitmapAddressMode::MirrorOnceBorder => wgpu::AddressMode::Repeat,
    };
    let (filter, anisotropy) = match mcc_sampler_filter(game, sampler.filter, level) {
        BitmapFilterMode::Point => (Filter::Point, 1),
        BitmapFilterMode::Bilinear | BitmapFilterMode::LightprobeTextureArray => (Filter::Bilinear, 1),
        BitmapFilterMode::Anisotropic2Expensive => (Filter::Anisotropic, 2),
        BitmapFilterMode::Anisotropic3Expensive => (Filter::Anisotropic, 3),
        BitmapFilterMode::Anisotropic4Expensive => (Filter::Anisotropic, 4),
        BitmapFilterMode::Anisotropic8 => (Filter::Anisotropic, 8),
        BitmapFilterMode::Anisotropic16 => (Filter::Anisotropic, 16),
        BitmapFilterMode::Trilinear
        | BitmapFilterMode::Anisotropic1
        | BitmapFilterMode::ComparisonPoint
        | BitmapFilterMode::ComparisonBilinear
        | BitmapFilterMode::Unused0
        | BitmapFilterMode::Unused1
        | BitmapFilterMode::TextureArrayQuadlinear
        | BitmapFilterMode::TextureArrayQuadanisotropic2 => (Filter::Trilinear, 1),
    };
    let [u, v] = sampler.address.map(address);
    let address = [u, v, address(sampler.address_w)];
    let border = address.contains(&wgpu::AddressMode::ClampToBorder).then_some([0.0; 4]);
    SamplerState { address, filter, anisotropy, border, lod: sampler.mips }
}

/// The sampler slot of each texture when a pass has more textures than a stage
/// has samplers (Metal's 16): textures with equal states share a slot, slots
/// in texture order. Where that is still too many, states that differ in their
/// anisotropy alone count as equal, and the slot takes the first one's.
/// `None` for 16 textures or fewer: each has its own.
///
/// `states` holds one state for each of `interface.textures`.
pub fn shared_samplers(interface: &WgpuInterface, states: &[SamplerState]) -> Option<Box<[u8]>> {
    if interface.textures.len() <= MAX_SAMPLERS as usize {
        return None;
    }
    let exact = slots_by(states, |a, b| normalized(a) == normalized(b));
    let slots = if exact.iter().max().is_some_and(|&last| last >= MAX_SAMPLERS as usize) {
        slots_by(states, |a, b| without_anisotropy(a) == without_anisotropy(b))
    } else {
        exact
    };
    Some(slots.into_iter().map(|slot| u8::try_from(slot).unwrap_or(u8::MAX)).collect())
}

/// For each state the number of the first one it equals, counted over the
/// distinct ones.
fn slots_by(states: &[SamplerState], equal: impl Fn(SamplerState, SamplerState) -> bool) -> Vec<usize> {
    let mut distinct: Vec<SamplerState> = Vec::new();
    states
        .iter()
        .map(|&state| {
            distinct.iter().position(|&known| equal(known, state)).unwrap_or_else(|| {
                distinct.push(state);
                distinct.len() - 1
            })
        })
        .collect()
}

/// The anisotropy of a filter that has none does not count.
fn normalized(state: SamplerState) -> SamplerState {
    let anisotropy = match state.filter {
        Filter::Anisotropic => state.anisotropy,
        Filter::Point | Filter::PointMinified | Filter::Bilinear | Filter::Trilinear | Filter::TrilinearCrisp => 1,
    };
    SamplerState { anisotropy, ..state }
}

fn without_anisotropy(state: SamplerState) -> SamplerState {
    let filter = match state.filter {
        Filter::Anisotropic => Filter::Trilinear,
        Filter::Point | Filter::PointMinified | Filter::Bilinear | Filter::Trilinear | Filter::TrilinearCrisp => state.filter,
    };
    SamplerState { filter, anisotropy: 1, ..state }
}

/// Pipeline identity. A pass whose fragment was removed may still carry the
/// original interface, so the bucket also compares the interface.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PassKey {
    vertex: ShaderId,
    fragment: Option<ShaderId>,
    layout: VertexLayoutId,
    state: PassState,
    rows: PassRows,
}

#[derive(Default)]
struct KeptPasses {
    probe_stages: HashMap<ShaderId, Weak<ShaderStage>>,
    by_key: HashMap<PassKey, Vec<Weak<Pass>>>,
    /// The number of entries at which the dead ones are swept out.
    sweep_at: usize,
}

/// Same stages, layout and state: the same [`Pass`]. It holds none of them
/// itself, so a pass lives as long as a material that draws with it. Clones
/// share the entries.
#[derive(Clone, Default)]
pub struct PassStore(Arc<Mutex<KeptPasses>>);

impl PassStore {
    /// The probe variant is derived from the complete translated vertex
    /// text. Never hold the pass table lock while rewriting or hashing it.
    pub(super) fn probe_stage(&self, original: ShaderId, make: impl FnOnce() -> Option<Arc<ShaderStage>>) -> Option<Arc<ShaderStage>> {
        if let Some(stage) = self.0.lock().unwrap_or_else(PoisonError::into_inner).probe_stages.get(&original).and_then(Weak::upgrade) {
            return Some(stage);
        }
        let made = make()?;
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.probe_stages.len() >= Self::FIRST_SWEEP {
            kept.probe_stages.retain(|_, weak| weak.strong_count() != 0);
        }
        let slot = kept.probe_stages.entry(original).or_default();
        if let Some(stage) = slot.upgrade() {
            return Some(stage);
        }
        *slot = Arc::downgrade(&made);
        Some(made)
    }

    /// Entries below which nobody sweeps.
    const FIRST_SWEEP: usize = 256;

    /// `object`: how many nodes an Object block of the pass has room for. A
    /// pass that declares none reads no object row, whatever is asked here.
    pub fn pass(&self, translated: &TranslatedPass, layout: VertexLayoutId, state: PassState, object: ObjectRows) -> PassRef {
        let object = if translated.interface.block(BlockLifetime::Object).is_some() { object } else { ObjectRows::None };
        let rows = PassRows { family: translated.family, object };
        let key = PassKey {
            vertex: translated.vertex.id(),
            fragment: translated.fragment.as_ref().map(|stage| stage.id()),
            layout,
            state: state.clone(),
            rows,
        };
        // Nothing in here can leave the map half changed, so a lock that a
        // panicking worker held is as good as any.
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // Depth-only draws can share the same vertex stage and still carry
        // different bindings inherited from their full passes.
        let same = |pass: &PassRef| pass.interface.as_ref().is_some_and(|interface| interface == &translated.interface);
        if let Some(pass) = kept.by_key.get(&key).into_iter().flatten().filter_map(Weak::upgrade).find(same) {
            return pass;
        }
        let pass = Arc::new(Pass {
            vertex: translated.vertex.clone(),
            fragment: translated.fragment.clone(),
            layout,
            interface: Some(translated.interface.clone()),
            state,
            rows,
        });
        if kept.by_key.len() >= kept.sweep_at.max(Self::FIRST_SWEEP) {
            kept.by_key.retain(|_, passes| {
                passes.retain(|pass| pass.strong_count() > 0);
                !passes.is_empty()
            });
            kept.sweep_at = kept.by_key.len() * 2;
        }
        let same_key = kept.by_key.entry(key).or_default();
        same_key.retain(|pass| pass.strong_count() > 0);
        same_key.push(Arc::downgrade(&pass));
        pass
    }

    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).by_key.len()
    }
}

/// What the place a material is used in adds to it, fixed for the material's
/// life: made from the lightmap, the probes and the cluster data.
#[derive(Debug, Clone, Default)]
pub struct SurfaceInputs {
    /// Lightmap pages of the BSP; an instance's
    /// [`InstanceLighting`](crate::render::render_instance::InstanceLighting)
    /// names its page. With one page the material's sharing is `Stage`, else
    /// `Object`.
    pub lightmap: Option<Arc<LightmapPages>>,
    /// Engine constants of the place that live as long as the material
    /// (`p_lightmap_compress_constant_0`, `vs_bsp_lightmap_compress_constant`).
    pub constants: Vec<(EngineConstant, Box<[[f32; 4]]>)>,
    /// `ByteAddressBuffer`s by the shader's name: light per vertex, one buffer
    /// a BSP; the offset is in the Object row.
    pub storage: Vec<(&'static str, StorageData)>,
}

impl SurfaceInputs {
    /// Halo 4 and H2A's BSP bindings. Probe placement and the per-vertex
    /// texel offset stay in the Object row.
    pub fn halo4(cx: &MaterialBuild<'_>, bsp: &Halo4BspLighting) -> Self {
        let [red, green, blue] = bsp.debug_ambient;
        let constants = [
            (EngineConstant::VertexLightmapCompressConstant, bsp.vs_compress),
            (EngineConstant::LightmapCompressConstant1, bsp.compress_1),
            (EngineConstant::LightmapCompressConstant2, bsp.compress_2),
            (EngineConstant::LightmapScaleConstants, bsp.scale_constants),
            (EngineConstant::DebugAmbientIntensity, [red, green, blue, 0.0]),
        ];
        Self {
            lightmap: Some(Arc::new(LightmapPages::halo4(cx, bsp))),
            constants: constants.into_iter().map(|(constant, value)| (constant, Box::from([value]))).collect(),
            storage: Vec::new(),
        }
    }
}

/// The pictures of each lightmap page, by the role a shader reads them in.
#[derive(Debug)]
pub struct LightmapPages {
    pub pages: Vec<Vec<(ExternTexture, MaterialTexture)>>,
}

impl LightmapPages {
    /// Halo 4 and H2A pack the BSP's lighting into eight texture slots.
    /// Their four arrays are bound as arrays even when the tag holds one layer.
    pub fn halo4(cx: &MaterialBuild<'_>, bsp: &Halo4BspLighting) -> Self {
        use ExternTexture::*;
        use TextureKind::{D2, D2Array};

        if !bsp.valid {
            return Self { pages: vec![Vec::new()] };
        }

        let bilinear = SamplerState::bilinear_clamp();
        let point = SamplerState::point_clamp();
        const ANALYTIC_SLOT: usize = 2;
        const FIRST_VERTEX_SLOT: usize = 6;
        let slots = [
            (LightmapIntensity, D2Array, bilinear),
            (LightmapDirection, D2Array, bilinear),
            (LightmapAnalytic, D2, bilinear),
            (LightmapOverlayMicro, D2, point),
            (LightmapOverlayMacro, D2, point),
            (LightmapRefinement, D2, bilinear),
            (VertexLight, D2Array, point),
            (VertexOcclusion, D2Array, point),
        ];
        // The pixel submit tests the analytic tag handle before looking up
        // any pixel images. The vertex slots are submitted independently
        // (MCC Sapien H4 0x140C282C0, H2A 0x140C274C0).
        let analytic = bsp.textures.get(ANALYTIC_SLOT).filter(|tag| !tag.is_none());
        let pixels = analytic
            .and_then(|tag| cx.tags.noted(cx.tags.runtime::<BitmapHeader>(tag, &())))
            .is_some();
        let first = if pixels { 0 } else { FIRST_VERTEX_SLOT };
        let mut page = Vec::with_capacity(slots.len() - first);
        for (reference, (role, kind, sampler)) in bsp.textures.iter().zip(slots).skip(first) {
            if !reference.is_none()
                && let Some(key) = cx.tags.noted(cx.tags.key(reference))
                && let Some(image) = lightmap_image(cx, &key, kind, sampler)
            {
                page.push((role, image));
            }
        }
        Self { pages: vec![page] }
    }
}

/// A failed image lookup is a null binding. `TextureTable` can supply a
/// generic opaque fallback for malformed bitmaps, which is not a lightmap.
fn lightmap_image(cx: &MaterialBuild<'_>, key: &TagKey, kind: TextureKind, sampler: SamplerState) -> Option<MaterialTexture> {
    let image = cx.textures.get(cx.tags, &BitmapUse::Tag(key.clone()), 0, kind, sampler)?;
    (image.key.tag() == Some(key)).then_some(image)
}

pub(crate) fn sharpen_falloff(cx: &MaterialBuild<'_>) -> Option<MaterialTexture> {
    let globals = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
    let textures = globals.root().elements("material textures");
    let path = textures.first()?.reference("material textures")?;
    let key = cx.tags.noted(cx.tags.key(path))?;
    lightmap_image(cx, &key, TextureKind::D2, SamplerState::bilinear_clamp())
}

#[cfg(test)]
mod tests {
    use blam_sim::tag_files::test_kits::documents;

    use super::*;

    /// A crash while one material is made costs that material alone: it
    /// becomes a note, and the next one is made.
    #[test]
    fn a_crash_while_a_material_is_made_costs_only_that_material() {
        let tags = documents(GameId::Halo3, Vec::new()).tags();
        let made: Vec<Option<u32>> = [true, false].into_iter().map(|crashes| {
            guarded_material(&tags, None, || {
                assert!(!crashes, "a bad register");
                Some(7)
            })
        }).collect();
        assert_eq!(made, [None, Some(7)]);
        let notes = tags.report().notes();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("making its material crashed: a bad register"), "{notes:?}");
    }

    /// A maker that answers with an error gets the crash as that error, for
    /// the caller to note as it notes the others.
    #[test]
    fn a_crash_becomes_the_makers_error() {
        let tags = documents(GameId::Halo3, Vec::new()).tags();
        let crashed: Result<u32, String> = guarded_result(&tags, None, || panic!("a bad register"));
        assert!(crashed.is_err_and(|why| why.contains("making its material crashed: a bad register")));
        assert_eq!(guarded_result(&tags, None, || Ok::<_, String>(7)), Ok(7));
        assert!(tags.report().notes().is_empty(), "the caller notes it");
    }
}
