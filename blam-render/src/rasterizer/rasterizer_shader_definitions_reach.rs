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

use blam_shade::shader_compiler::shader_include_gen3::Gen3Sources;
use blam_tags::render_method::RenderMethodDefinition;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Stage;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use crate::render_methods::render_method_submit::PassRef;
use blam_shade::hlsl::emit::{LinkedPass, Stage};
pub use blam_shade::translate::translate_reach::{EXPLICIT, LEVEL_ENTRIES, ReachExplicit, ReachShadowQuality, SHIELD_OSCILLATION, translate_explicit};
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
/// The decorators' own fetch (`//@generate decorator`: "defined as 'world'
/// vertex type, even though it really doesn't have a vertex type").
pub const DECORATOR_LAYOUT: VertexLayoutId = VertexLayoutId(0x0403);

/// The layout that reads `shader`'s vertex type.
fn explicit_layout(shader: ReachExplicit) -> VertexLayoutId {
    match shader {
        ReachExplicit::ShadowApply(_) => TINY_POSITION_LAYOUT,
        ReachExplicit::InstanceImposter(_) => INSTANCE_IMPOSTER_LAYOUT,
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
    pub fn new(source: &TagSource) -> Self {
        Self { methods: Halo3Shaders::new(source), sources: Gen3Sources::new(source), stages: HashMap::new(), explicit: HashMap::new() }
    }

    /// The reader its explicit sources came through, for what a pass binds
    /// from tags (a method's parameter bitmaps: `ReachMaterial`).
    pub fn reader(&self) -> &blam_sim::tag_files::tag_loader::TagReader {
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
    use blam_sim::tag_files::tag_loader::TagReader;
    use blam_tags::game::GameId;
    use blam_shade::hlsl::naga_check::{block_disagreement, naga_check};
    use blam_tags::render_method::RenderMethod;
    use std::collections::{BTreeMap, BTreeSet};

    fn method(reader: &TagReader, group: u32, path: &str) -> Option<RenderMethod> {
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
        let reader = TagReader::new(&source);
        let Ok(scenario) = reader.load("levels\\multi\\20_sword_slayer\\20_sword_slayer", "scenario", *b"scnr") else {
            eprintln!("kit skipped: no levels\\multi\\20_sword_slayer\\20_sword_slayer.scenario");
            return;
        };
        let mut shaders = ReachShaders::new(&source);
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
        let mut shaders = ReachShaders::new(&source);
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
