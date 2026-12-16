//! Reach's shaders for the wgpu renderer: render-method passes and the
//! engine's explicit shaders, translated from the kit's own HLSL with the
//! emitter's wgpu back end and linked so both stages of a pass agree on every
//! binding.
//!
//! Render-method passes go through S-2's [`Halo3Shaders`]: its
//! [`Gen3Sources`] reads the kit's dialect (Reach's include rule, `_standard_vs`,
//! no `maybe_calc_albedo`), so the same translator serves Reach. What differs is
//! here:
//!
//! - **The entries a level selects** (4-reach-digest.md section 4): `albedo`,
//!   `static_per_pixel`, `static_per_vertex`, `static_sh`,
//!   `static_per_vertex_color`, `static_prt_ambient`, the single-pass twins
//!   (`single_pass_per_pixel`, `_per_vertex`, `_single_probe`,
//!   `_single_probe_ambient`), `shadow_generate`, on `world` (clusters) and
//!   `rigid` (instances).
//! - **The explicit shaders**, which Reach keeps in folders of their own
//!   (`shaders\explicit\`, `shaders\shadows\`), each on the vertex type its
//!   `//@generate` line names: `screen_atm_fog` (explicit 128, five entries),
//!   `shadow_single_pass_apply` (144), `shadow_apply_*`, `patchy_fog` (56),
//!   `planar_fog` (142) and `render_instance_imposter` (117).
//!
//! A stage is kept by [`ShaderId`] (FNV-1a of its text, stage kind first),
//! as S-2 keeps its own.

use std::collections::HashMap;
use std::sync::Arc;

use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;
use blam_tags::render_method::RenderMethodDefinition;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Stage;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use crate::render_methods::render_method_submit::PassRef;
use blam_shade::hlsl::emit::{LinkedPass, Stage};
use blam_shade::interface::WgpuInterface;
use blam_tags::tag_file_backends::TagSource;
pub(crate) use crate::rasterizer::rasterizer_shader_definitions::shader_id;

/// `s_screen_vertex`: the screen fog, the single-pass shadow apply, patchy
/// and planar fog (their sources make their own positions from
/// `SV_VertexID`).
pub const SCREEN_LAYOUT: VertexLayoutId = VertexLayoutId(0x0400);
/// `s_tiny_position_vertex`: the shadow apply boxes.
pub const TINY_POSITION_LAYOUT: VertexLayoutId = VertexLayoutId(0x0401);
/// `s_instance_imposter_vertex` (vertex type 26).
pub const INSTANCE_IMPOSTER_LAYOUT: VertexLayoutId = VertexLayoutId(0x0402);
/// `s_object_imposter_vertex` (`_vertex_type_object_imposter`), as Halo 4's
/// object imposters lay it (`render_objects_halo4::imposters::OBJECT_IMPOSTER_ATTRIBUTES`).
pub const OBJECT_IMPOSTER_LAYOUT: VertexLayoutId = VertexLayoutId(0x0404);
/// The decorators' own fetch (`//@generate decorator`: "defined as 'world'
/// vertex type, even though it really doesn't have a vertex type").
pub const DECORATOR_LAYOUT: VertexLayoutId = VertexLayoutId(0x0403);

/// The layout that reads `shader`'s vertex type.
fn explicit_layout(shader: ReachExplicit) -> VertexLayoutId {
    match shader {
        ReachExplicit::ShadowApply(_) => TINY_POSITION_LAYOUT,
        ReachExplicit::InstanceImposter(_) => INSTANCE_IMPOSTER_LAYOUT,
        ReachExplicit::ObjectImposter(_) => OBJECT_IMPOSTER_LAYOUT,
        ReachExplicit::Decorator(_) => DECORATOR_LAYOUT,
        ReachExplicit::ShieldImpact(_) => crate::render_methods::render_method_submit_reach::reach_skinned_layout().id(),
        ReachExplicit::WaterRipple(_) | ReachExplicit::ScreenAtmFog(_) | ReachExplicit::ShadowSinglePassApply | ReachExplicit::PatchyFog(_) | ReachExplicit::PlanarFog(_) => SCREEN_LAYOUT,
    }
}

/// What an explicit pass is translated from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ExplicitKey {
    shader: ReachExplicit,
    states: Vec<(String, u32)>,
}

/// A Reach kit's passes for the wgpu renderer, translated on first ask.
pub struct ReachShaders {
    methods: Halo3Shaders,
    /// The explicit shaders' own reader (S-2's sources are private to it).
    sources: Gen3Sources,
    stages: HashMap<ShaderId, Halo3Stage>,
    explicit: HashMap<ExplicitKey, Result<PassRef, Arc<str>>>,
}

impl ReachShaders {
    pub fn new(host: &crate::host::Host, source: &TagSource) -> Self {
        Self { methods: Halo3Shaders::new(host, source), sources: Gen3Sources::new(host, source), stages: HashMap::new(), explicit: HashMap::new() }
    }

    /// The host its readers were made for.
    pub fn host(&self) -> &crate::host::Host {
        self.sources.host()
    }

    /// The reader its explicit sources came through, for what a pass binds
    /// from tags (a method's parameter bitmaps: `ReachMaterial`).
    pub fn reader(&self) -> &blam_sim::tag_files::tag_loader::TagLoader {
        self.sources.reader()
    }

    /// The render method definition at `path`, read once.
    pub fn definition(&mut self, path: &str) -> Option<Arc<RenderMethodDefinition>> {
        self.methods.definition(path)
    }

    /// A stage a pass names: an explicit one's, else a render method's.
    pub fn stage(&self, id: ShaderId) -> Option<&Halo3Stage> {
        self.stages.get(&id).or_else(|| self.methods.stage(id))
    }

    /// `definition`'s pass for `entry` on `vertex`, its textures sharing
    /// sampler slots by `states` (S-2's `method_pass`; Reach's sources take
    /// no `maybe_calc_albedo`, so the blend never changes the pass).
    pub fn method_pass(&mut self, definition: &RenderMethodDefinition, options: &[usize], entry: &str, vertex: Halo3Vertex, states: &[(&str, u32)]) -> Result<PassRef, String> {
        self.methods.method_pass(definition, options, entry, vertex, states)
    }

    /// An explicit shader's pass: `<entry>_vs` and `<entry>_ps` of
    /// `shaders\<file>.hlsl` under Reach's base defines with the vertex type
    /// its source generates for.
    pub fn explicit(&mut self, shader: ReachExplicit, states: &[(&str, u32)]) -> Result<PassRef, String> {
        let key = ExplicitKey { shader, states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect() };
        if let Some(known) = self.explicit.get(&key) {
            return known.clone().map_err(|error| error.to_string());
        }
        let layout = explicit_layout(shader);
        let made = translate_explicit(&mut self.sources, shader, states)
            .map(|linked| self.keep(linked, layout))
            .map_err(|error| Arc::<str>::from(format!("{} {}: {error}", shader.file(), shader.entry())));
        self.explicit.insert(key, made.clone());
        made.map_err(|error| error.to_string())
    }

    fn keep(&mut self, linked: LinkedPass, layout: VertexLayoutId) -> PassRef {
        let LinkedPass { vertex, pixel, interface } = linked;
        let vertex_id = shader_id(&vertex, Stage::Vertex);
        let pixel_id = shader_id(&pixel, Stage::Pixel);
        self.stages.entry(vertex_id).or_insert_with(|| Halo3Stage { source: Arc::from(vertex), stage: Stage::Vertex });
        self.stages.entry(pixel_id).or_insert_with(|| Halo3Stage { source: Arc::from(pixel), stage: Stage::Pixel });
        PassRef { vertex: vertex_id, fragment: Some(pixel_id), layout, interface: Some(Arc::<WgpuInterface>::new(interface)), state: PassState::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::tag_files::test_kits::kit_root;
    use blam_sim::tag_files::test_kits::kit_source_at;
    use blam_sim::tag_files::tag_loader::TagLoader;
    use blam_tags::game::GameId;
    use blam_shade::hlsl::naga_check::{block_disagreement, naga_check};
    use blam_tags::render_method::RenderMethod;
    use std::collections::{BTreeMap, BTreeSet};

    fn method(reader: &TagLoader, group: u32, path: &str) -> Option<RenderMethod> {
        let extension = blam_tags::paths::group_tag_to_extension(group)?;
        let tag = reader.load(path, extension, group.to_be_bytes()).ok()?;
        RenderMethod::from_tag(&tag).ok()
    }

    fn validate(shaders: &ReachShaders, pass: &PassRef) -> Result<(), String> {
        let interface = pass.interface.as_deref().ok_or("a pass without an interface")?;
        for id in [Some(pass.vertex), pass.fragment].into_iter().flatten() {
            let stage = shaders.stage(id).ok_or("a pass naming a stage not kept")?;
            let module = naga_check(&stage.source, stage.stage)?;
            if let Some(error) = block_disagreement(&module, interface) {
                return Err(error);
            }
        }
        Ok(())
    }

    /// The gate: every structure material of `20_sword_slayer`'s BSPs, each
    /// level entry its definition has on `world` and `rigid`, and every
    /// explicit shader, translated with the wgpu back end, linked and
    /// validated in naga. Prints passes per entry and the distinct stage
    /// pairs; fails on any refusal (the failures are printed first).
    #[test]
    fn reach_sword_slayer_level_passes_validate_in_naga() {
        let Some(root) = kit_root(GameId::HaloReach) else {
            return;
        };
        let source = kit_source_at(&root, GameId::HaloReach);
        let reader = crate::host::loader(&crate::host::test_host(), &source);
        let Ok(scenario) = reader.load("levels\\multi\\20_sword_slayer\\20_sword_slayer", "scenario", *b"scnr") else {
            eprintln!("kit skipped: no levels\\multi\\20_sword_slayer\\20_sword_slayer.scenario");
            return;
        };
        let mut shaders = ReachShaders::new(&crate::host::test_host(), &source);
        let mut methods: BTreeMap<String, (String, Vec<usize>)> = BTreeMap::new();
        let mut bsps = 0;
        for bsp in blam_sim::tag_files::tag_fields::elements(scenario.root(), "structure bsps") {
            let Some(path) = bsp.read_tag_ref_path("structure bsp") else { continue };
            let Ok(sbsp) = reader.load(&path, "scenario_structure_bsp", *b"sbsp") else { continue };
            bsps += 1;
            for material in blam_sim::tag_files::tag_fields::elements(sbsp.root(), "materials") {
                let Some((group, method_path)) = material.read_tag_ref_with_group("render method") else { continue };
                if let Some(found) = method(&reader, group, &method_path) {
                    let options = found.options.iter().map(|option| (*option).max(0) as usize).collect();
                    methods.insert(method_path, (found.definition_path, options));
                }
            }
        }
        let (mut passes, mut failures, mut water) = (0usize, Vec::new(), 0usize);
        let mut pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut entries: BTreeMap<String, usize> = BTreeMap::new();
        for (tag, (definition_path, options)) in &methods {
            let Some(definition) = shaders.definition(definition_path) else {
                failures.push(format!("{tag}: {definition_path} did not read"));
                continue;
            };
            // Water draws on its own vertex type (MCC's type 18, stage 11:
            // 3-reach-carryover.md section 4.5), never on world or rigid.
            if definition.name == "water" {
                water += 1;
                continue;
            }
            for entry in LEVEL_ENTRIES.iter().filter(|entry| definition.entry_points.iter().any(|known| known.as_str() == **entry)) {
                for vertex in [Halo3Vertex::World, Halo3Vertex::Rigid] {
                    let made = shaders.method_pass(&definition, options, entry, vertex, &[]);
                    match made.and_then(|pass| validate(&shaders, &pass).map(|()| pass)) {
                        Ok(pass) => {
                            passes += 1;
                            *entries.entry((*entry).to_owned()).or_default() += 1;
                            pairs.insert((pass.vertex.0, pass.fragment.map_or(0, |id| id.0)));
                        }
                        Err(error) => failures.push(format!("{tag} {entry} {vertex:?}: {}", error.lines().take(4).collect::<Vec<_>>().join(" "))),
                    }
                }
            }
        }
        for shader in EXPLICIT {
            match shaders.explicit(shader, &[]).and_then(|pass| validate(&shaders, &pass)) {
                Ok(()) => {
                    passes += 1;
                    *entries.entry("explicit".to_owned()).or_default() += 1;
                }
                Err(error) => failures.push(format!("{shader:?}: {}", error.lines().take(4).collect::<Vec<_>>().join(" "))),
            }
        }
        eprintln!("NOTE 20_sword_slayer: {bsps} BSPs, {} structure render methods ({water} water, on their own vertex, skipped); {passes} passes valid, {} distinct stage pairs, {} failed", methods.len(), pairs.len(), failures.len());
        for (entry, count) in &entries {
            eprintln!("NOTE 20_sword_slayer entry {entry}: {count}");
        }
        for failure in failures.iter().take(40) {
            eprintln!("NOTE 20_sword_slayer FAIL {failure}");
        }
        assert!(bsps > 0 && !methods.is_empty(), "20_sword_slayer's BSPs or materials did not read");
        assert!(entries.get("static_per_pixel").is_some_and(|count| *count > 0), "no static_per_pixel pass: the gate would not see the lightmap entry");
        assert!(failures.is_empty(), "{} Reach level passes failed; the NOTE lines say which", failures.len());
    }

    /// Off a level: a pass is translated once, another entry is another
    /// stage, an entry the definition lacks is refused, and an explicit file
    /// that does not exist is refused (the control: the gate's explicit
    /// passes are real files, not refusals that agree).
    #[test]
    fn reach_passes_are_kept_once_and_missing_ones_refused() {
        let Some(root) = kit_root(GameId::HaloReach) else {
            return;
        };
        let source = kit_source_at(&root, GameId::HaloReach);
        let mut shaders = ReachShaders::new(&crate::host::test_host(), &source);
        let definition = shaders.definition("shaders\\shader").expect("Reach's shader definition reads");
        let options = vec![0; 32];
        let albedo = shaders.method_pass(&definition, &options, "albedo", Halo3Vertex::World, &[]).unwrap();
        validate(&shaders, &albedo).unwrap();
        let again = shaders.method_pass(&definition, &options, "albedo", Halo3Vertex::World, &[]).unwrap();
        assert_eq!((again.vertex, again.fragment), (albedo.vertex, albedo.fragment));
        let lit = shaders.method_pass(&definition, &options, "static_sh", Halo3Vertex::Rigid, &[]).unwrap();
        assert_ne!(lit.vertex, albedo.vertex);
        assert!(shaders.method_pass(&definition, &options, "no_such_entry", Halo3Vertex::World, &[]).is_err());
        // The fog table entry: the other four need the emitter's struct cast
        // (notes-r-b-reach.md).
        let fog = shaders.explicit(ReachExplicit::ScreenAtmFog("albedo"), &[]).unwrap();
        assert_eq!(fog.layout, SCREEN_LAYOUT);
        validate(&shaders, &fog).unwrap();
        assert!(shaders.explicit(ReachExplicit::ScreenAtmFog("no_such_entry"), &[]).is_err(), "an entry the file lacks is refused");
    }
}

// ---- Reach's explicit shaders as text and their translation (was blam-shade translate::translate_reach; it
// reads through Gen3Sources, which lives in rasterizer_shader_definitions_gen3) ----
mod translate_reach {
// Reach's explicit shaders as text (no Ares file: the files, entries and vertex types of the explicit shaders a
// Reach level and object draw, `shaders\\explicit\\`, `shaders\\shadows\\`, `shaders\\water\\`,
// `shaders\\decorators\\`), and their translation and link through the gen3 translator. Binding a linked pass to
// a vertex layout and keeping it is blam-render's (`rasterizer::rasterizer_shader_definitions_reach`).

use blam_shade::hlsl::emit::{Backend, LinkedPass, Stage, TranslateOptions, link};
use blam_shade::shader_compiler::shader_define_gen3::base_defines;
use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;

/// The structure entries a Reach level's parts select, in the rmdf's names
/// (1-reach-level.md section 2.4; digest section 4). A definition without one
/// is skipped.
pub const LEVEL_ENTRIES: [&str; 11] = [
    "albedo",
    "static_per_pixel",
    "static_per_vertex",
    "static_sh",
    "static_per_vertex_color",
    "static_prt_ambient",
    "single_pass_per_pixel",
    "single_pass_per_vertex",
    "single_pass_single_probe",
    "single_pass_single_probe_ambient",
    "shadow_generate",
];

/// `shadow_apply`'s variants, by quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachShadowQuality {
    Point,
    Bilinear,
    Faster,
    Fancy,
    /// MCC's `high_quality_shadows`.
    Hq,
}

/// An explicit shader a Reach level draws, with the entry its source
/// renames (`screen_atm_fog`'s `#define screen_atm_fog_with_lights_vs static_sh_vs` ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReachExplicit {
    /// Explicit 128. `albedo` builds the 256² fog table, `default` the strip,
    /// `static_sh` with lights, `static_per_vertex` with desaturation,
    /// `static_per_pixel` both (1-reach-level.md section 5.3).
    ScreenAtmFog(&'static str),
    /// Explicit 144: the shadow mask onto the single-pass output (stage 8).
    ShadowSinglePassApply,
    ShadowApply(ReachShadowQuality),
    /// Explicit 56; `default` or `albedo`.
    PatchyFog(&'static str),
    /// Explicit 142; `default` (the volume) or `albedo` (full screen).
    PlanarFog(&'static str),
    /// Explicit 117: `default` the polygon, `albedo` the atlas card.
    InstanceImposter(&'static str),
    /// `explicit\render_imposter` (`//@generate object_imposter`), an
    /// object's imposter: `default` the lit polygon into the accumulation
    /// and the normal.
    ObjectImposter(&'static str),
    /// A decorator set's shader, `shaders\decorators\<file>` (the
    /// `render shader` option's, `get_decorator_explicit_shader`).
    Decorator(&'static str),
    /// Explicit 58, `shaders\water\water_ripple`, by entry: `shadow_apply`
    /// the underwater fog (`#define underwater_vs shadow_apply_vs`), `albedo`
    /// the ripple apply (`ripple_apply`'s entry 1), `dynamic_light` the
    /// ripple slope (`ripple_slope`'s entry 9), whose vertex function Reach
    /// renames `default_dynamic_light_vs` ([`Self::vertex_function`]).
    WaterRipple(&'static str),
    /// `rasterizer_globals`' explicit shader 61, `explicit\shield_impact`
    /// (`false`), or 119, `explicit\shield_impact_procedural_uv` (`true`):
    /// `default`, on the skinned vertex (`//@generate skinned`), as the GL
    /// preview's `read_reach_shield` translates them
    /// (`Gen3Sources::explicit_pass`). Its vertex stage samples the noise
    /// maps by the pixel stage's names, where the game binds the
    /// oscillation textures to the vertex samplers (`shield_pass`'s
    /// `PLASMA` → `OSCILLATION`): the vertex compile renames them
    /// ([`SHIELD_OSCILLATION`]), so the linked pass binds each apart.
    ShieldImpact(bool),
}

/// What the shield impact's vertex stage reads the oscillation textures as:
/// `#define shield_impact_noise_texture<i> shield_oscillation_texture<i>`
/// in its compile alone. `PIXEL_TEXTURE_AND_SAMPLER` hands its name on
/// unpasted, so the define reaches the declaration (`GlobalTexture_` +
/// the new name) and the sample alike.
pub const SHIELD_OSCILLATION: [(&str, &str); 2] =
    [("shield_impact_noise_texture1", "shield_oscillation_texture1"), ("shield_impact_noise_texture2", "shield_oscillation_texture2")];

impl ReachExplicit {
    /// The file's include path under `shaders\`, without `.hlsl`.
    pub fn file(self) -> &'static str {
        match self {
            Self::ScreenAtmFog(_) => "explicit\\screen_atm_fog",
            Self::ShadowSinglePassApply => "shadows\\shadow_single_pass_apply",
            Self::ShadowApply(ReachShadowQuality::Point) => "shadows\\shadow_apply_point",
            Self::ShadowApply(ReachShadowQuality::Bilinear) => "shadows\\shadow_apply_bilinear",
            Self::ShadowApply(ReachShadowQuality::Faster) => "shadows\\shadow_apply_faster",
            Self::ShadowApply(ReachShadowQuality::Fancy) => "shadows\\shadow_apply_fancy",
            Self::ShadowApply(ReachShadowQuality::Hq) => "shadows\\shadow_apply_hq",
            Self::PatchyFog(_) => "explicit\\patchy_fog",
            Self::PlanarFog(_) => "explicit\\planar_fog",
            Self::InstanceImposter(_) => "explicit\\render_instance_imposter",
            Self::ObjectImposter(_) => "explicit\\render_imposter",
            Self::Decorator(file) => file,
            Self::WaterRipple(_) => "water\\water_ripple",
            Self::ShieldImpact(false) => "explicit\\shield_impact",
            Self::ShieldImpact(true) => "explicit\\shield_impact_procedural_uv",
        }
    }

    /// The entry: `<entry>_vs` / `<entry>_ps`.
    pub fn entry(self) -> &'static str {
        match self {
            Self::ScreenAtmFog(entry)
            | Self::PatchyFog(entry)
            | Self::PlanarFog(entry)
            | Self::InstanceImposter(entry)
            | Self::ObjectImposter(entry)
            | Self::WaterRipple(entry) => entry,
            Self::ShadowSinglePassApply | Self::ShadowApply(_) | Self::Decorator(_) | Self::ShieldImpact(_) => "default",
        }
    }

    /// The vertex function: `<entry>_vs`, but for the ripple slope's
    /// (`#define ripple_slope_vs default_dynamic_light_vs`).
    pub fn vertex_function(self) -> String {
        match self {
            Self::WaterRipple("dynamic_light") => "default_dynamic_light_vs".to_owned(),
            _ => format!("{}_vs", self.entry()),
        }
    }

    /// The vertex type and deform its `//@generate` line names. Types
    /// without a deform of their own keep world's, which their sources never
    /// call.
    pub fn vertex_type(self) -> (&'static str, &'static str) {
        match self {
            Self::ShadowApply(_) => ("s_tiny_position_vertex", "deform_tiny_position"),
            Self::InstanceImposter(_) => ("s_instance_imposter_vertex", "deform_world"),
            Self::ObjectImposter(_) => ("s_object_imposter_vertex", "deform_object_imposter"),
            Self::Decorator(_) => ("s_world_vertex", "deform_world"),
            // `//@generate ripple`: its own input struct, the corners from
            // `SV_VertexID` alone.
            Self::WaterRipple(_) => ("s_ripple_vertex", "deform_world"),
            Self::ShieldImpact(_) => ("s_skinned_vertex", "deform_skinned"),
            Self::ScreenAtmFog(_) | Self::ShadowSinglePassApply | Self::PatchyFog(_) | Self::PlanarFog(_) => ("s_screen_vertex", "deform_world"),
        }
    }
}

/// `shader`'s pass translated and linked: `<entry>_vs` and `<entry>_ps` of `shaders\\<file>.hlsl` under Reach's
/// base defines with the vertex type its source generates for, its textures sharing sampler slots by `states`.
pub fn translate_explicit(sources: &mut Gen3Sources, shader: ReachExplicit, states: &[(&str, u32)]) -> Result<LinkedPass, String> {
    let (vertex_type, deform) = shader.vertex_type();
    let main = match shader {
        ReachExplicit::Decorator(file) => format!("#include \"decorators\\{file}.hlsl\"\n"),
        _ => format!("#include \"{}.hlsl\"\n", shader.file()),
    };
    // Reach's decorators pack a placement's position into one `uint`,
    // `POSITION1`, fed as one (`Gen3Sources::decorator_pass`).
    let integer_inputs: &[&str] = if matches!(shader, ReachExplicit::Decorator(_)) { &["POSITION1"] } else { &[] };
    let target = TranslateOptions { backend: Backend::Wgpu450, sampler_states: states, integer_inputs, ..TranslateOptions::default() };
    let dialect = sources.dialect();
    let entry = shader.entry();
    let mut compile = |stage: Stage, function: &str| {
        let mut defines = base_defines(dialect, 0, stage);
        for (name, value) in &mut defines {
            match name.as_str() {
                "vertex_type" => vertex_type.clone_into(value),
                "deform" => deform.clone_into(value),
                _ => {}
            }
        }
        defines.push(("entry_point".to_owned(), entry.to_owned()));
        if matches!(shader, ReachExplicit::ShieldImpact(_)) && stage == Stage::Vertex {
            defines.extend(SHIELD_OSCILLATION.iter().map(|(from, to)| ((*from).to_owned(), (*to).to_owned())));
        }
        sources.compile_for(target, &defines, &main, function, stage)
    };
    compile(Stage::Vertex, &shader.vertex_function())
        .and_then(|vertex| Ok((vertex, compile(Stage::Pixel, &format!("{entry}_ps"))?)))
        .and_then(|(vertex, pixel)| link(&vertex, &pixel, states))
}

/// Every explicit shader [`ReachExplicit`] names, for the gates.
/// Every explicit shader [`ReachExplicit`] names, for the gate.
pub const EXPLICIT: [ReachExplicit; 21] = [
    ReachExplicit::ScreenAtmFog("albedo"),
    ReachExplicit::ScreenAtmFog("default"),
    ReachExplicit::ScreenAtmFog("static_sh"),
    ReachExplicit::ScreenAtmFog("static_per_vertex"),
    ReachExplicit::ScreenAtmFog("static_per_pixel"),
    ReachExplicit::ShadowSinglePassApply,
    ReachExplicit::ShadowApply(ReachShadowQuality::Point),
    ReachExplicit::ShadowApply(ReachShadowQuality::Bilinear),
    ReachExplicit::ShadowApply(ReachShadowQuality::Faster),
    ReachExplicit::ShadowApply(ReachShadowQuality::Fancy),
    ReachExplicit::ShadowApply(ReachShadowQuality::Hq),
    ReachExplicit::PatchyFog("default"),
    ReachExplicit::PatchyFog("albedo"),
    ReachExplicit::PlanarFog("default"),
    ReachExplicit::PlanarFog("albedo"),
    ReachExplicit::InstanceImposter("default"),
    ReachExplicit::InstanceImposter("albedo"),
    ReachExplicit::ObjectImposter("default"),
    ReachExplicit::WaterRipple("shadow_apply"),
    ReachExplicit::WaterRipple("albedo"),
    ReachExplicit::WaterRipple("dynamic_light"),
];
}
pub use translate_reach::*;

// ---- Reach's global shaders (was blam-shade shader_compiler::global_shaders_reach: an inherent impl on Gen3Sources) ----
mod global_shaders_reach {
// Reach's global shaders as passes (Ares `rasterizer/rasterizer_global_shaders.cpp`, Reach): the `light_apply`
// explicit shaders the screen-space lights draw with, over a full-screen triangle. Which of them a light reads is
// the renderer's (`blam_render::render::render_lights_reach`).

use std::sync::Arc;

use blam_shade::hlsl::emit::{Stage, Translated};
use blam_shade::shader_compiler::shader_compiler_gen3::{Gen3Pass, SCREEN_VERTEX, VERTEX_SKINNED, pass_of};
use blam_shade::shader_compiler::shader_define_gen3::base_defines;
use crate::rasterizer::rasterizer_shader_definitions_gen3::Gen3Sources;

impl Gen3Sources {
    /// One of Reach's `light_apply` explicit shaders (`lights\\<file>`): its
    /// pixel stage only, over a triangle that covers the picture. The game
    /// draws it over the light's volume behind a stencil; outside a light's
    /// reach its falloff is 0, so the whole picture serves. `bones` is the
    /// skinning node limit (blam-sim `models::render_models::SKINNING_NODE_LIMIT`).
    pub fn reach_light_pass(&mut self, file: &str, bones: usize) -> Result<Arc<Gen3Pass>, String> {
        let main = format!("#include \"lights\\{file}.hlsl\"\n");
        let defines = base_defines(self.dialect(), VERTEX_SKINNED, Stage::Pixel);
        let pixel = self.compile(&defines, &main, "default_ps", Stage::Pixel)?;
        let vertex = Translated {
            source: SCREEN_VERTEX.to_owned(),
            uniforms: Vec::new(),
            textures: Vec::new(),
            attributes: Vec::new(),
            interface: None,
            bindings: None,
        };
        // `pass_of` merges the stages' uniforms and textures, which the
        // pixel stage alone has here, but it also rewrites the vertex source
        // as the object passes need it (an invariant position, varyings
        // widened to the pixel stage's, node slots); the full-screen
        // triangle takes none of that, so its own source goes back in.
        let mut pass = pass_of(vertex, pixel, bones);
        SCREEN_VERTEX.clone_into(&mut pass.vertex);
        pass.fullscreen = true;
        Ok(Arc::new(pass))
    }
}
}
