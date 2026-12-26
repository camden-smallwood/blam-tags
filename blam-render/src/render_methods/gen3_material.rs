//! The material of Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary: one type
//! for every shader of theirs, on every place.
//!
//! A [`SurfaceShader`] is what a shader tag says. Which passes it draws with is
//! a list by place ([`gen3_entries`](crate::render_methods::gen3_entries)): one
//! [`EntrySpec`] a pass. [`Gen3Material::new`] asks the shader library for each
//! and works out, once, where every byte and every picture of it comes from
//! ([`EntryPlan`]). After that nothing is looked up by name: a draw copies the
//! bytes that never move and works out the few that do ([`ValueSource`]).
//!
//! One material serves every instance that shows the shader under one kind of
//! light. What differs from one instance to the next is asked of the draw: the
//! page of the lightmap, the room's cubemap, an object's functions and colors.
//! [`EntryFacts::sharing`] says whether an entry has such values.
//!
//! The rows of the view and of the object are the engine's
//! ([`engine_rows`](crate::render_methods::engine_rows)); a material writes its
//! `Material` block and its `Draw` block. In the `Draw` block it writes the
//! values at rest, and the stage lays its own over them.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use blam_shade::engine_constants::{ConstantTable, EngineConstant, PassScope};
use blam_shade::interface::{
    BlockLifetime, MAX_SAMPLERS, StorageBinding, TextureBinding, TextureKind, TextureOrigin, UniformBlock, UniformMember, ValueType, WgpuInterface,
    texture_binding_name,
};
use blam_shade::shader_library::{PassRequest, PassResult, ShaderFault, ShaderFaultKind, TranslatedPass};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};
use blam_sim::bitmaps::bitmap_images::LodBias;
use blam_sim::cubemaps::cubemap::{ObjectCubemap, ObjectCubemaps};
use blam_sim::objects::object_functions::names::{FunctionName, FunctionsAt};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::parameter_animation::{AnimationOwner, Gen3Animated, Gen3Animation, Gen3Clock, LevelOwner, level_phase};
use blam_sim::render_methods::material_rules::MaterialRules;
use blam_sim::render_methods::material_submit_halo4::blend_constant_in_view;
use blam_sim::render_methods::render_method_forms::{
    BitmapUse, DefaultImage, ExternTexture, FinishedMaterial, FinishedParameter, FinishedRenderMethod, MethodBitmap,
};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::bitmap::BitmapHeader;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_tags::game::GameId;
use blam_tags::material::FunctionInput;
use blam_tags::render_method::{
    AlphaBlendMode, GlobalRenderMethodFlags, RenderMethodBitmapExternMode, RenderMethodDefinition, RenderMethodExtern, RenderMethodOption,
};

use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::render::render_instance::{DrawableTags, InstanceLighting};
use crate::render::render_object_model::PrtKind;
use crate::render::render_rules::RenderRules;
use crate::render::render_structure::LightKind;
use crate::render_methods::engine_rows::{light_texture, view_texture};
use crate::render_methods::gen3_entries::{self, EntryForm, FogRule, LodBiasRule, ShaderEntry, StateRule, halo4, two_sided};
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, Unmade, baked_sampler, fault_text, request_ahead, shared_samplers, sharpen_falloff};
use crate::render_methods::material_pass_rules::{Gen3Rules, MaterialPassRules};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, ObjectRows, PassRef, Sharing, SortLayer, StorageData, VertexKind,
    ViewVariant, next_revision,
};
use crate::render_methods::shader_pass::texture_index;

mod packed_probe;

// ------------------------------------------------------------ what is asked

/// One pass to build. The lists by use are data in
/// [`gen3_entries`](crate::render_methods::gen3_entries).
#[derive(Debug, Clone, Copy)]
pub struct EntrySpec {
    pub entry: EntryName,
    /// The method's entry point or the technique.
    pub shader: ShaderEntry,
    pub vertex: VertexKind,
    pub layout: VertexLayoutId,
    /// Entries that differ by lightmap kind, PRT kind or blend mode ask this;
    /// `false` leaves it out without a note.
    pub when: fn(&EntryCase<'_>) -> bool,
    pub state: StateRule,
    pub scope: PassScope,
}

/// Everything [`EntrySpec::when`] and a [`StateRule`] may look at.
pub struct EntryCase<'a> {
    pub form: &'a SurfaceShader,
    pub light: LightKind,
    pub prt: PrtKind,
    pub two_sided: bool,
    /// Halo 4: as the material's bake leaves it, which keeps
    /// `opaque_alpha_blend` apart from `opaque`.
    pub blend: AlphaBlendMode,
}

// ------------------------------------------------------------ what is kept

/// Any render method or material of Halo 3, ODST, Reach, Halo 4 or H2A, on any
/// place: structure, instance, object, sky, decal, particle.
pub struct Gen3Material {
    revision: u64,
    form: SurfaceShader,
    rules: &'static Gen3Rules,
    materials: &'static MaterialRules,
    entries: Box<[EntryPlan]>,
    /// What [`ValueSource::Animated`] and [`TextureSlotPlan::Frames`] point to.
    animations: Box<[Gen3Animation]>,
    /// What [`ValueSource::LodBias`] points to.
    biases: Box<[LodBias]>,
    sort: MaterialSort,
    // What it was built from, for `again`.
    specs: &'static [EntrySpec],
    light: LightKind,
    prt: PrtKind,
    inputs: SurfaceInputs,
    /// A placement's atlas page. The shader read during refresh has only
    /// the tag's authored image, so the page must travel with the material.
    decal_image: Option<u32>,
}

/// One entry, ready: no name is looked up after this is built.
pub struct EntryPlan {
    probe: Option<Box<packed_probe::Probe>>,
    pub spec: &'static EntrySpec,
    pub pass: PassRef,
    pub facts: EntryFacts,
    /// The `Material` block with everything that never moves already in it.
    fixed: Box<[u8]>,
    #[cfg(test)]
    fixed_names: Vec<String>,
    /// What the clock, an object or the view moves in the `Material` block.
    animated: Box<[(UniformMember, ValueSource)]>,
    /// The `Draw` block's members that the material has a value for.
    draw: Box<[(UniformMember, ValueSource)]>,
    /// One for each of the pass's textures, in its order.
    textures: Box<[TextureSlotPlan]>,
    /// In the same order: what an extern shows when nobody answers.
    stand_ins: Box<[StandIn]>,
    storage: Box<[StorageData]>,
    stencil_reference: Option<u32>,
    blend_constant: BlendConstant,
    submit: SubmitCase,
}

/// Where one member's bytes come from.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueSource {
    /// A value and what animates it; the animations are ranges of the
    /// material's own list.
    Animated { base: Gen3Value, animations: Range<u16> },
    /// The engine's, for the draw that asks: a change color or the tree timer
    /// that a parameter names, a hologram's lights.
    Engine(EngineConstant),
    LodBias(u16),
    /// Halo 4: a register of the baked submit constants that a function moves.
    Submit(u16),
}

pub enum TextureSlotPlan {
    Own(MaterialTexture),
    /// One of a bitmap's images, by a function.
    Frames { images: Arc<[MaterialTexture]>, animation: u16 },
    Extern(ExternTexture, SamplerState),
}

pub enum BlendConstant {
    None,
    Fixed([f64; 4]),
    /// Halo 4: `alpha blend constant` of the tag with the view's fog.
    WithFog,
}

/// The most an edit made necessary, smallest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MaterialChange {
    None,
    Values,
    Textures,
    Passes,
    /// Layer or offset: the part lists are built again.
    Sorting,
}

/// How an extern's slot is answered besides by the stage and by the place.
#[derive(Debug, Clone)]
struct StandIn {
    /// Bound when nobody has the picture. `None`: the slot is no extern.
    picture: Option<MaterialTexture>,
    /// The view may answer. Not where the entry writes the depth it would read.
    view: bool,
    /// The answer comes with its own sampler: a light's gel wraps or clamps as
    /// its tag says.
    keeps_sampler: bool,
}

impl StandIn {
    const NONE: Self = Self { picture: None, view: false, keeps_sampler: false };
}

/// Which of a Halo 4 material's functions run for an entry, and the blend state
/// the game sets for it. Unused by render methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct SubmitCase {
    /// `GetEntrypointRenderPhaseMask`; 0 runs every function.
    phases: u8,
    /// What `ps_material_blend_constant` is worked out from.
    blend: AlphaBlendMode,
}

// ------------------------------------------------------------ building

impl Gen3Material {
    /// `inputs`: lightmap and probes of the place. Entries whose shader fails
    /// are left out with one note each; `Err` only if none is left.
    pub fn new(
        cx: &MaterialBuild<'_>,
        shader: &SurfaceShader,
        entries: &'static [EntrySpec],
        light: LightKind,
        prt: PrtKind,
        inputs: SurfaceInputs,
    ) -> Result<Arc<Self>, String> {
        let material = Arc::new(Self::build(cx, shader, entries, light, prt, inputs, None)?);
        request_ahead(cx.sink, &*material);
        Ok(material)
    }

    pub(crate) fn placed_decal(
        cx: &MaterialBuild<'_>, shader: &SurfaceShader, entries: &'static [EntrySpec], image: Option<u32>,
    ) -> Result<Arc<Self>, String> {
        let material = Arc::new(Self::build(cx, shader, entries, LightKind::None, PrtKind::None, SurfaceInputs::default(), image)?);
        request_ahead(cx.sink, &*material);
        Ok(material)
    }

    /// The same material after its shader changed: keeps every pass whose
    /// request is the same and every texture whose key is the same.
    ///
    /// Both are found again in the stores of `cx`, which hand out one [`Pass`]
    /// for equal stages and one key for equal pixels. The library is asked for
    /// every pass even so: an include may be another one now.
    ///
    /// [`Pass`]: crate::render_methods::render_method_submit::Pass
    pub fn again(&self, cx: &MaterialBuild<'_>, shader: &SurfaceShader) -> Result<(Arc<Self>, MaterialChange), String> {
        let made = Self::build(cx, shader, self.specs, self.light, self.prt, self.inputs.clone(), self.decal_image)?;
        let change = made.change_from(self);
        Ok((Arc::new(made), change))
    }

    pub fn finished(&self) -> &SurfaceShader {
        &self.form
    }

    /// Whether `entry`'s pass gets the engine's picture `role`.
    #[cfg(test)]
    pub(super) fn entry_reads(&self, entry: EntryName, vertex: VertexKind, role: ExternTexture) -> bool {
        let plan = self.entry(entry, vertex).unwrap_or_else(|| panic!("no {entry:?}"));
        plan.textures.iter().any(|slot| matches!(slot, TextureSlotPlan::Extern(own, _) if *own == role))
    }

    pub fn entry(&self, entry: EntryName, vertex: VertexKind) -> Option<&EntryPlan> {
        self.entries.iter().find(|plan| plan.spec.entry == entry && plan.spec.vertex == vertex)
    }

    pub(crate) fn place_uses_bitmap(&self, tag: &blam_tags::TagKey) -> bool {
        self.inputs.lightmap.as_ref().is_some_and(|lightmap| {
            lightmap.pages.iter().flatten().any(|(_, texture)| texture.key.tag() == Some(tag))
        })
    }

    fn build(
        cx: &MaterialBuild<'_>,
        shader: &SurfaceShader,
        specs: &'static [EntrySpec],
        light: LightKind,
        prt: PrtKind,
        inputs: SurfaceInputs,
        decal_image: Option<u32>,
    ) -> Result<Self, String> {
        let selected = decal_image.map(|image| decal_atlas_page(cx, shader, image));
        let shader = selected.as_ref().unwrap_or(shader);
        let rules = gen3_rules(cx.game)?;
        let surface = Surface::of(cx, shader)?;
        let case = EntryCase { form: shader, light, prt, two_sided: two_sided(rules.family, shader), blend: surface.blend() };
        // Every entry with its rows: the first whose shader exists is it.
        let mut groups: Vec<Vec<&'static EntrySpec>> = Vec::new();
        for spec in specs.iter().filter(|spec| (spec.when)(&case)) {
            match groups.iter_mut().find(|rows| rows.iter().any(|row| row.entry == spec.entry && row.vertex == spec.vertex)) {
                Some(rows) => rows.push(spec),
                None => groups.push(vec![spec]),
            }
        }

        let mut builder = Builder {
            cx,
            surface: &surface,
            rules,
            materials: cx.tags.rules().materials,
            inputs: &inputs,
            case: &case,
            animations: Vec::new(),
            ranges: Vec::new(),
            biases: Vec::new(),
        };
        let mut plans: Vec<Option<EntryPlan>> = groups.iter().map(|_| None).collect();
        let mut faults = Vec::new();
        let mut waiting: Vec<usize> = (0..groups.len()).collect();
        let mut row = 0;
        while !waiting.is_empty() {
            let mut asked = Vec::with_capacity(waiting.len());
            let mut requests = Vec::with_capacity(waiting.len());
            for group in waiting.drain(..) {
                if let Some(spec) = groups[group].get(row).copied() {
                    let form = EntryForm::of(cx.game, rules, spec, &case);
                    requests.push(surface.request(spec, &form, rules, None)?);
                    asked.push((group, spec, form));
                }
            }
            for ((group, spec, form), result) in asked.into_iter().zip(cx.translate_passes(&requests)) {
                match result.or_else(|fault| builder.with_shared_samplers(spec, &form, fault)) {
                    Ok(translated) => {
                        for name in &translated.unknown {
                            cx.tags.note(format!("{name}: the renderer has no value for this shader constant, it reads 0"));
                        }
                        plans[group] = Some(builder.plan(spec, form, &translated));
                    }
                    Err(fault) if fault.why == ShaderFaultKind::NoSuchEntry => waiting.push(group),
                    Err(fault) => faults.push(fault_text(&fault)),
                }
            }
            row += 1;
        }
        let plans: Vec<EntryPlan> = plans.into_iter().flatten().collect();
        if plans.is_empty() {
            return Err(if faults.is_empty() { NO_PASSES_HERE.to_owned() } else { faults.join("; ") });
        }
        for fault in faults {
            cx.tags.note(fault);
        }
        let (animations, biases) = (builder.animations.into_boxed_slice(), builder.biases.into_boxed_slice());
        let sort = shader.sort();
        Ok(Self {
            revision: next_revision(),
            form: shader.clone(),
            rules,
            materials: cx.tags.rules().materials,
            entries: plans.into_boxed_slice(),
            animations,
            biases,
            sort: MaterialSort { layer: SortLayer(sort.layer), offset: sort.offset },
            specs,
            light,
            prt,
            inputs,
            decal_image,
        })
    }

    /// The most that differs from `old`, which was built for the same place.
    fn change_from(&self, old: &Self) -> MaterialChange {
        let pairs = || self.entries.iter().zip(&old.entries);
        if self.form.sort() != old.form.sort() {
            MaterialChange::Sorting
        } else if self.entries.len() != old.entries.len()
            || pairs().any(|(new, old)| !std::ptr::eq(new.spec, old.spec) || !(Arc::ptr_eq(&new.pass, &old.pass) || new.pass == old.pass))
        {
            MaterialChange::Passes
        } else if pairs().any(|(new, old)| !new.same_textures(old)) {
            MaterialChange::Textures
        } else if pairs().any(|(new, old)| !new.same_values(old))
            || self.animations != old.animations
            || self.biases != old.biases
            || !self.same_submit(old)
        {
            MaterialChange::Values
        } else {
            MaterialChange::None
        }
    }

    /// Whether every register that a function moves is moved alike. What never
    /// moves is in the blocks.
    fn same_submit(&self, old: &Self) -> bool {
        let (SurfaceShader::Material(new), SurfaceShader::Material(old)) = (&self.form, &old.form) else { return true };
        new.submit == old.submit
    }
}

/// Select the same bitmap used to pick the sprite when baking the placement:
/// a readable alpha map before a base map, or the material's first bitmap.
fn decal_atlas_page(cx: &MaterialBuild<'_>, shader: &SurfaceShader, image: u32) -> SurfaceShader {
    let mut selected = shader.clone();
    let (parameters, index) = match &mut selected {
        SurfaceShader::Method(method) => {
            let parameters = &mut Arc::make_mut(method).parameters;
            let index = ["alpha_map", "base_map"].into_iter().find_map(|name| {
                let index = parameters.iter().position(|parameter| parameter.name.as_ref() == name)?;
                let bitmap = parameters[index].bitmap.as_ref()?;
                let BitmapUse::Tag(key) = &bitmap.bitmap else { return None };
                cx.tags.noted(cx.tags.runtime::<BitmapHeader>(key, &())).map(|_| index)
            });
            (parameters, index)
        }
        SurfaceShader::Material(material) => {
            let parameters = &mut Arc::make_mut(material).parameters;
            let index = parameters.iter().position(|parameter| parameter.bitmap.is_some());
            (parameters, index)
        }
        SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => return selected,
    };
    if let Some(parameter) = index.and_then(|index| parameters.get_mut(index))
        && let Some(bitmap) = parameter.bitmap.as_mut()
    {
        bitmap.image = image;
        parameter.animations = parameter.animations.iter().filter(|animation| animation.writes != Gen3Animated::Frame).cloned().collect();
    }
    selected
}

impl EntryPlan {
    #[cfg(test)]
    pub(super) fn kept_bytes(&self) -> &[u8] {
        &self.fixed
    }

    /// In the order of the pass's textures.
    #[cfg(test)]
    pub(super) fn samplers(&self) -> Vec<SamplerState> {
        self.textures.iter().map(sampler_of).collect()
    }

    /// In the order of the pass's textures: the picture each shows before a
    /// function or the engine picks another; `None` for the engine's own.
    #[cfg(test)]
    pub(super) fn first_pictures(&self) -> Vec<Option<MaterialTexture>> {
        self.textures.iter().map(first_picture).collect()
    }

    /// Whether the material has a value for this member of its own block or the
    /// `Draw` block.
    #[cfg(test)]
    pub(crate) fn gives(&self, member: &str) -> bool {
        self.fixed_names.iter().any(|known| known == member) || self.animated.iter().chain(&self.draw).any(|(known, _)| known.name == member)
    }

    fn same_textures(&self, old: &Self) -> bool {
        let stand_ins = || self.stand_ins.iter().zip(&old.stand_ins);
        self.probe.as_ref().map(|p| &p.texture.key) == old.probe.as_ref().map(|p| &p.texture.key)
            && self.textures.len() == old.textures.len()
            && self.textures.iter().zip(&old.textures).all(|(new, old)| match (new, old) {
                (TextureSlotPlan::Own(new), TextureSlotPlan::Own(old)) => same_texture(new, old),
                (TextureSlotPlan::Frames { images: new, .. }, TextureSlotPlan::Frames { images: old, .. }) => {
                    new.len() == old.len() && new.iter().zip(old.iter()).all(|(new, old)| same_texture(new, old))
                }
                (TextureSlotPlan::Extern(new, sampler), TextureSlotPlan::Extern(old, known)) => new == old && sampler == known,
                (TextureSlotPlan::Own(_) | TextureSlotPlan::Frames { .. } | TextureSlotPlan::Extern(..), _) => false,
            })
            && stand_ins().all(|(new, old)| match (&new.picture, &old.picture) {
                (Some(new), Some(old)) => same_texture(new, old),
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            })
    }

    fn same_values(&self, old: &Self) -> bool {
        let same_blend = match (&self.blend_constant, &old.blend_constant) {
            (BlendConstant::None, BlendConstant::None) | (BlendConstant::WithFog, BlendConstant::WithFog) => true,
            (BlendConstant::Fixed(new), BlendConstant::Fixed(old)) => new == old,
            (BlendConstant::None | BlendConstant::WithFog | BlendConstant::Fixed(_), _) => false,
        };
        let frame = |slot: &TextureSlotPlan| match slot {
            TextureSlotPlan::Frames { animation, .. } => Some(*animation),
            TextureSlotPlan::Own(_) | TextureSlotPlan::Extern(..) => None,
        };
        same_blend
            && self.facts == old.facts
            && self.fixed == old.fixed
            && self.animated == old.animated
            && self.draw == old.draw
            && self.stencil_reference == old.stencil_reference
            && self.submit == old.submit
            && self.textures.iter().map(frame).eq(old.textures.iter().map(frame))
    }
}

fn same_texture(new: &MaterialTexture, old: &MaterialTexture) -> bool {
    new.key == old.key && new.sampler == old.sampler
}

/// Why a shader that has none of the passes asked for makes no material. It
/// draws nothing there, as in the game: that is no failure, and no stand-in
/// takes its place ([`made_or_stand_in`]).
///
/// [`made_or_stand_in`]: crate::render_methods::material_build::made_or_stand_in
pub(crate) const NO_PASSES_HERE: &str = "the shader has none of the passes drawn here";

/// The material of `shader` for [`made_or_stand_in`]: a shader with none of
/// the passes ([`NO_PASSES_HERE`]) is [`Unmade::Nothing`], any other error a
/// failure, with its note.
///
/// [`made_or_stand_in`]: crate::render_methods::material_build::made_or_stand_in
pub(crate) fn unmade(cx: &MaterialBuild<'_>, made: Result<Arc<Gen3Material>, String>) -> Result<Arc<Gen3Material>, Unmade> {
    made.map_err(|why| {
        let unmade = if why == NO_PASSES_HERE { Unmade::Nothing } else { Unmade::Failed };
        cx.tags.note(why);
        unmade
    })
}

fn gen3_rules(game: GameId) -> Result<&'static Gen3Rules, String> {
    match RenderRules::of(Some(game)).materials {
        MaterialPassRules::Gen3(rules) => Ok(rules),
        MaterialPassRules::Dx9(_) | MaterialPassRules::Plain => Err("this game draws with other shaders".to_owned()),
    }
}

// ------------------------------------------------------------ the shader

/// A finished shader with what its definition says about it.
enum Surface<'a> {
    Method(MethodSurface<'a>),
    Material(&'a FinishedMaterial),
}

struct MethodSurface<'a> {
    form: &'a FinishedRenderMethod,
    definition: Arc<RenderMethodDefinition>,
    /// Every parameter the options declare, with the engine's value that
    /// stands for it. The first declaration of a name wins.
    declared: Vec<(String, Option<RenderMethodExtern>)>,
}

impl<'a> Surface<'a> {
    fn of(cx: &MaterialBuild<'_>, shader: &'a SurfaceShader) -> Result<Self, String> {
        match shader {
            SurfaceShader::Method(form) => {
                let definition = cx.tags.runtime::<RenderMethodDefinition>(&form.definition, &()).map_err(|error| error.to_string())?;
                let declared = declared_parameters(cx, form, &definition);
                Ok(Self::Method(MethodSurface { form, definition, declared }))
            }
            SurfaceShader::Material(form) => Ok(Self::Material(form)),
            SurfaceShader::Failed { why, .. } => Err(why.to_string()),
            SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) => Err("a shader of another game".to_owned()),
        }
    }

    fn blend(&self) -> AlphaBlendMode {
        match self {
            Self::Method(method) => method.form.blend,
            Self::Material(form) => form.submit.alpha_blend_mode(),
        }
    }

    fn request(&self, spec: &EntrySpec, form: &EntryForm, rules: &Gen3Rules, shared_samplers: Option<Box<[u8]>>) -> Result<PassRequest, String> {
        let vertex = form.vertex;
        let lod_bias = rules.lod_bias != LodBiasRule::None;
        match (self, &spec.shader) {
            (Self::Method(method), ShaderEntry::Method { entry, own_albedo }) => Ok(PassRequest::Method {
                dialect: method.definition.dialect,
                definition: method.form.definition.name.to_string(),
                options: method.form.options.clone(),
                entry: Box::from(*entry),
                vertex,
                own_albedo: *own_albedo,
                lod_bias,
                shared_samplers,
            }),
            (Self::Material(material), ShaderEntry::Technique { name, vertex_from }) => Ok(PassRequest::Technique {
                shader: material.shader.name.to_string(),
                technique: (*name).to_owned(),
                vertex,
                vertex_from: vertex_from.map(str::to_owned),
                lod_bias,
                shared_samplers,
            }),
            (Self::Method(method), ShaderEntry::Effect { entry, .. }) => Ok(PassRequest::Method {
                dialect: method.definition.dialect,
                definition: method.form.definition.name.to_string(),
                options: method.form.options.clone(),
                entry: Box::from(*entry),
                vertex,
                own_albedo: false,
                lod_bias,
                shared_samplers,
            }),
            (Self::Method(_), ShaderEntry::Technique { .. }) | (Self::Material(_), ShaderEntry::Method { .. } | ShaderEntry::Effect { .. }) => {
                Err(format!("{}: an entry of another kind of shader", spec.entry.0))
            }
        }
    }

    /// The parameter whose bitmap the texture `binding` shows. Halo 4's source
    /// spells its samplers as it likes (`control_map_SpGlRfTexture`), and
    /// parameter names are string ids, which hold lowercase.
    fn texture_parameter(&self, binding: &str) -> Option<&'a FinishedParameter> {
        let parameter = match self {
            Self::Method(method) => {
                let (origin, name) = texture_binding_name(binding);
                if origin == TextureOrigin::UserParameter { method.form.parameter(name) } else { None }
            }
            Self::Material(form) => form.parameters.iter().find(|parameter| parameter.bitmap.is_some() && names_texture(binding, &parameter.name)),
        };
        parameter.filter(|parameter| parameter.bitmap.is_some())
    }
}

impl MethodSurface<'_> {
    /// `None`: no option declares it. `Some(None)`: the shader's own value.
    fn declared(&self, name: &str) -> Option<Option<RenderMethodExtern>> {
        self.declared.iter().find(|(known, _)| known == name).map(|(_, source)| *source)
    }

    /// Which option of a category the shader has, by its place.
    fn option_index(&self, category: &str) -> Option<usize> {
        let category = self.definition.categories.iter().find(|known| known.category_name == category)?;
        let chosen = self.form.option(&category.category_name)?;
        category.options.iter().position(|option| option.option_name == chosen)
    }
}

/// A Halo 4 texture is called as its parameter, with `Texture` behind it.
pub(super) fn names_texture(binding: &str, parameter: &str) -> bool {
    let (Some(head), Some(tail)) = (binding.get(..parameter.len()), binding.get(parameter.len()..)) else { return false };
    head.eq_ignore_ascii_case(parameter) && tail.eq_ignore_ascii_case("Texture")
}

/// The definition's global options first, then each category's chosen option
/// (Halo 3 tool `0x140C4EB10`).
fn declared_parameters(
    cx: &MaterialBuild<'_>,
    form: &FinishedRenderMethod,
    definition: &RenderMethodDefinition,
) -> Vec<(String, Option<RenderMethodExtern>)> {
    let chosen = definition.categories.iter().filter_map(|category| {
        let name = form.option(&category.category_name)?;
        category.options.iter().find(|option| option.option_name == name).map(|option| option.option_path.as_str())
    });
    let mut declared: Vec<(String, Option<RenderMethodExtern>)> = Vec::new();
    for path in std::iter::once(definition.global_options_path.as_str()).chain(chosen).filter(|path| !path.is_empty()) {
        // What cannot be read has its note from the finisher.
        let Ok(option) = cx.tags.runtime::<RenderMethodOption>((b"rmop", path), &()) else { continue };
        for parameter in &option.parameters {
            let name = &parameter.parameter_name;
            if name.is_empty() || declared.iter().any(|(known, _)| known == name) {
                continue;
            }
            let source = parameter.source_extern.as_ref().map(|source| source.get()).filter(|source| *source != RenderMethodExtern::None);
            declared.push((name.clone(), source));
        }
    }
    declared
}

// ------------------------------------------------------------ one entry

/// How far a value or a picture is the same, and whether time or the view
/// moves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Need {
    sharing: Sharing,
    /// Written again each frame.
    animates: bool,
}

impl Need {
    const NOTHING: Self = Self { sharing: Sharing::Stage, animates: false };
    /// The clock or the view, the same for every instance.
    const FRAME: Self = Self { sharing: Sharing::Stage, animates: true };
    const INSTANCE: Self = Self { sharing: Sharing::Object, animates: false };

    fn and(self, other: Self) -> Self {
        Self { sharing: self.sharing.max(other.sharing), animates: self.animates || other.animates }
    }

    /// Of a value on vertices that may be an object's, an instance's or a
    /// sky's. `on_object`, `on_level`: whether time moves it where an object
    /// stands behind the draw, and where none does.
    ///
    /// A named input runs on the clock where there is no object, which the
    /// material cannot know. `Draw` has the block written whenever the world is
    /// drawn, and an object alone in a preview still counts as standing still.
    fn of_a_thing(sharing: Sharing, on_object: bool, on_level: bool) -> Self {
        Self { sharing: if on_level && !on_object { Sharing::Draw } else { sharing }, animates: on_object }
    }
}

/// What is known of a member while its material is built.
enum Known {
    Still(Gen3Value),
    Moves(ValueSource, Need),
}

/// What [`Builder::slot`] says of one texture.
struct Slot {
    plan: TextureSlotPlan,
    stand_in: StandIn,
    need: Need,
    /// A picture of a tag or of the engine, no plain color in its place.
    real: bool,
}

impl Slot {
    fn own(texture: MaterialTexture, real: bool) -> Self {
        Self { plan: TextureSlotPlan::Own(texture), stand_in: StandIn::NONE, need: Need::NOTHING, real }
    }
}

struct Builder<'a> {
    cx: &'a MaterialBuild<'a>,
    surface: &'a Surface<'a>,
    rules: &'static Gen3Rules,
    materials: &'static MaterialRules,
    inputs: &'a SurfaceInputs,
    case: &'a EntryCase<'a>,
    animations: Vec<Gen3Animation>,
    /// Where the animations of a parameter's value stand in `animations`.
    ranges: Vec<(Box<str>, Range<u16>)>,
    biases: Vec<LodBias>,
}

impl Builder<'_> {
    /// Asks again for a pass that samples more textures than a stage has
    /// samplers, now that the states are known that may share one.
    fn with_shared_samplers(&mut self, spec: &'static EntrySpec, form: &EntryForm, fault: Arc<ShaderFault>) -> PassResult {
        let interface = match &fault.why {
            ShaderFaultKind::TooManySamplers { interface } => Arc::clone(interface),
            ShaderFaultKind::MissingFile(_)
            | ShaderFaultKind::Translate(_)
            | ShaderFaultKind::Link(_)
            | ShaderFaultKind::NoSuchEntry => return Err(fault),
        };
        let states: Vec<SamplerState> = interface.textures.iter().map(|binding| sampler_of(&self.slot(spec, &form.state, binding).plan)).collect();
        match self.surface.request(spec, form, self.rules, shared_samplers(&interface, &states)) {
            Ok(request) => self.cx.shaders.pass(&request),
            Err(_) => Err(fault),
        }
    }

    fn plan(&mut self, spec: &'static EntrySpec, mut form: EntryForm, translated: &TranslatedPass) -> EntryPlan {
        let interface = &*translated.interface;
        let fragment = translated.fragment.as_deref().filter(|_| form.pixel);
        mask_unwritten_targets(&mut form.state, fragment.map(blam_shade::stage::ShaderStage::source));

        let mut slots: Vec<Slot> = interface.textures.iter().map(|binding| self.slot(spec, &form.state, binding)).collect();
        if interface.textures.len() > MAX_SAMPLERS as usize {
            share_states(interface, &mut slots);
        }
        let mut need = slots.iter().fold(Need::NOTHING, |need, slot| need.and(slot.need));
        if spec.entry == crate::rasterizer::rasterizer_stipple_odst::STIPPLE {
            need = need.and(Need { sharing: Sharing::Object, animates: false });
        }

        let submit = self.submit_case(spec);
        let (mut fixed, mut animated, mut draw) = (Vec::new(), Vec::new(), Vec::new());
        for (lifetime, member) in interface.members() {
            let in_material = match lifetime {
                BlockLifetime::View | BlockLifetime::Object => continue,
                BlockLifetime::Material => true,
                BlockLifetime::Draw => false,
            };
            for (member, known) in self.member(spec, submit, translated.scope, member) {
                match known {
                    Known::Still(value) if in_material => fixed.push((member, value)),
                    Known::Still(value) => draw.push((member, ValueSource::Animated { base: value, animations: 0..0 })),
                    Known::Moves(source, moved) if in_material => {
                        need = need.and(moved);
                        animated.push((member, source));
                    }
                    Known::Moves(source, _) => draw.push((member, source)),
                }
            }
        }

        let blend_constant = self.blend_constant(&form, submit);
        if matches!(blend_constant, BlendConstant::WithFog) {
            need = need.and(Need::FRAME);
        }
        let (textures, stand_ins): (Vec<TextureSlotPlan>, Vec<StandIn>) = slots.into_iter().map(|slot| (slot.plan, slot.stand_in)).unzip();
        let object = match spec.vertex {
            VertexKind::World | VertexKind::Rigid => ObjectRows::Rigid,
            VertexKind::Skinned | VertexKind::SkinnedBlendshaped => ObjectRows::Skinned,
        };
        let pass = if form.pixel {
            self.cx.passes.pass(translated, form.layout, form.state, object)
        } else {
            self.cx.passes.pass(&depth_alone(translated), form.layout, form.state, object)
        };
        EntryPlan {
            probe: packed_probe::prepare(self, &pass, &textures),
            spec,
            pass,
            facts: EntryFacts { sharing: need.sharing, animates: need.animates, variant: self.variant(spec), copies_frame: None, instanced: false },
            fixed: fixed_bytes(interface.block(BlockLifetime::Material), &fixed),
            #[cfg(test)]
            fixed_names: fixed.iter().map(|(member, _)| member.name.to_string()).collect(),
            animated: animated.into_boxed_slice(),
            draw: draw.into_boxed_slice(),
            textures: textures.into_boxed_slice(),
            stand_ins: stand_ins.into_boxed_slice(),
            storage: interface.buffers.iter().map(|buffer| self.storage(buffer)).collect(),
            stencil_reference: form.stencil_reference,
            blend_constant,
            submit,
        }
    }

    fn storage(&self, buffer: &StorageBinding) -> StorageData {
        static EMPTY: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from(Vec::new())));
        self.inputs.storage.iter().find(|(name, _)| *name == buffer.name).map_or_else(|| EMPTY.clone(), |(_, data)| data.clone())
    }

    // ---------------------------------------------------- fixed state

    fn blend_constant(&self, form: &EntryForm, submit: SubmitCase) -> BlendConstant {
        if let Some(value) = form.blend_constant {
            return BlendConstant::Fixed(value);
        }
        let Surface::Material(material) = self.surface else { return BlendConstant::None };
        if !reads_constant(&form.state) {
            BlendConstant::None
        } else if material.submit.takes_atmosphere_fog() {
            BlendConstant::WithFog
        } else {
            BlendConstant::Fixed(blend_constant_in_view(submit.blend, false).map(f64::from))
        }
    }

    /// Which of the view's rows the entry reads: with its fog, without, or with
    /// a fog of the shader's own.
    fn variant(&self, spec: &EntrySpec) -> ViewVariant {
        const NO_FOG: ViewVariant = ViewVariant(1);
        match (self.surface, self.rules.fog) {
            (Surface::Method(method), FogRule::Halo3) => {
                let flags = &method.form.method.flags;
                if flags.contains(GlobalRenderMethodFlags::UseCustomSetting) {
                    // A setting that is not there is the view's own fog.
                    u16::try_from(method.form.method.custom_fog_setting_index)
                        .ok()
                        .and_then(|setting| setting.checked_add(2))
                        .map_or(ViewVariant::default(), ViewVariant)
                } else if flags.contains(GlobalRenderMethodFlags::DontFogMe) {
                    NO_FOG
                } else {
                    ViewVariant::default()
                }
            }
            // Reach stores a custom setting too and never reads it. Opaque
            // surfaces take their fog from the screen pass.
            (Surface::Method(method), FogRule::Reach) => {
                if self.is_blended(spec) && !method.form.method.flags.contains(GlobalRenderMethodFlags::DontFogMe) {
                    ViewVariant::default()
                } else {
                    NO_FOG
                }
            }
            (Surface::Material(form), FogRule::Halo4) if form.submit.takes_atmosphere_fog() => ViewVariant::default(),
            (Surface::Material(_), FogRule::Halo4 | FogRule::Halo3 | FogRule::Reach) | (Surface::Method(_), FogRule::Halo4) => NO_FOG,
        }
    }

    /// Whether the entry goes over a picture that is already lit.
    fn is_blended(&self, spec: &EntrySpec) -> bool {
        match spec.state {
            StateRule::Blend | StateRule::StructureBlend | StateRule::DecalLit { .. } => self.case.blend != AlphaBlendMode::Opaque,
            StateRule::ShadowedTransparent
            | StateRule::Water
            | StateRule::Hologram
            | StateRule::HologramBlend
            | StateRule::Fringe
            | StateRule::Effect => true,
            StateRule::Opaque
            | StateRule::Lit
            | StateRule::Decal { .. }
            | StateRule::DecalSpecular { .. }
            | StateRule::DecalBump
            | StateRule::PreAlbedo
            | StateRule::Camouflage
            | StateRule::CamouflageOpaque
            | StateRule::CamouflageDepth
            | StateRule::Shield
            | StateRule::Shadow
            | StateRule::AsDecal
            | StateRule::LightAdd
            | StateRule::WaterDepth
            | StateRule::Stencil(_) => false,
        }
    }

    // ---------------------------------------------------- values

    /// `member` with its value; the texture transforms of Halo 4 come row by
    /// row, because functions move them one by one. Nothing: it reads 0.
    fn member(&mut self, spec: &EntrySpec, submit: SubmitCase, scope: PassScope, member: &UniformMember) -> Vec<(UniformMember, Known)> {
        let surface = self.surface;
        let known = if let Some(row) = ConstantTable::of(self.rules.family).named(&member.name) {
            match (surface, row.constant) {
                (Surface::Material(form), EngineConstant::MaterialShaderTransforms) => return self.submit_transforms(form, spec, submit, member),
                (Surface::Material(form), EngineConstant::MaterialBlendConstant) => Some(submit_blend_constant(form, submit)),
                // A hologram's lights turn with its node.
                (Surface::Material(form), EngineConstant::MaterialGenericParameters) => form.submit.is_hologram().then(|| {
                    let need = Need::of_a_thing(Sharing::Object, form.submit.moves(false), form.submit.moves(true));
                    Known::Moves(ValueSource::Engine(row.constant), need)
                }),
                (Surface::Material(_) | Surface::Method(_), constant) => self.engine_constant(scope, constant),
            }
        } else if let Some(texture) = member.name.strip_suffix("_lod_bias") {
            self.lod_bias(texture)
        } else {
            match surface {
                Surface::Method(method) => self.method_value(method, spec, member),
                Surface::Material(form) => self.submit_value(form, spec, submit, &member.name),
            }
        };
        known.map(|known| (member.clone(), known)).into_iter().collect()
    }

    /// A value of the place, else what the engine has at rest. Whatever a stage
    /// adds (a light, a shadow's box) it lays over this one.
    fn engine_constant(&self, scope: PassScope, constant: EngineConstant) -> Option<Known> {
        let of_the_place = self.inputs.constants.iter().find(|(known, _)| *known == constant).map(|(_, rows)| rows);
        if constant == EngineConstant::DynamicEnvironmentBlend {
            return Some(match of_the_place.map(|rows| &**rows) {
                // An object's cube decides, which the material does not know.
                None | Some([]) if self.cx.game == GameId::HaloReach => Known::Moves(ValueSource::Engine(constant), Need::INSTANCE),
                None | Some([]) => Known::Still(Gen3Value::Floats((self.rules.environment_blend)([None; 2], 1.0))),
                Some([row]) => Known::Still(Gen3Value::Floats(*row)),
                // One row for each cubemap of the place.
                Some(_) => Known::Moves(ValueSource::Engine(constant), Need::INSTANCE),
            });
        }
        if let Some(rows) = of_the_place {
            return Some(Known::Still(Gen3Value::FloatArray(rows.to_vec())));
        }
        if CHANGE_COLORS.contains(&constant) {
            return Some(Known::Moves(ValueSource::Engine(constant), Need::INSTANCE));
        }
        if constant == EngineConstant::TreeAnimationCoeff {
            return Some(Known::Moves(ValueSource::Engine(constant), Need::FRAME));
        }
        if scope == PassScope::LightPass && constant == EngineConstant::LightingConstant4 {
            return Some(Known::Still(Gen3Value::Floats([1.0, 1.0, 0.0, 0.0])));
        }
        AT_REST.iter().find(|(known, _)| *known == constant).map(|(_, value)| Known::Still(Gen3Value::Floats(*value)))
    }

    /// `<texture>_lod_bias`: Reach moves some by the window's height, Halo 4 has
    /// one a sampler.
    fn lod_bias(&mut self, texture: &str) -> Option<Known> {
        let bias = self.surface.texture_parameter(texture).and_then(|parameter| parameter.bitmap.as_ref()).map_or(LodBias::NONE, |bitmap| bitmap.lod_bias);
        match self.rules.lod_bias {
            LodBiasRule::None => None,
            LodBiasRule::ViewHeight if bias.by_height => {
                let at = self.biases.iter().position(|known| *known == bias).unwrap_or_else(|| {
                    self.biases.push(bias);
                    self.biases.len() - 1
                });
                Some(Known::Moves(ValueSource::LodBias(index(at)), Need::FRAME))
            }
            LodBiasRule::ViewHeight | LodBiasRule::PerSampler => Some(Known::Still(Gen3Value::Floats([bias.at(0); 4]))),
        }
    }

    /// `UserParameter_<name>` of a render method, in the order of
    /// `update_constants` (Halo 3 Sapien `0x14081E420`): the engine's value the
    /// option names, the category's option, the parameter, a bitmap's
    /// transform.
    fn method_value(&mut self, method: &MethodSurface<'_>, spec: &EntrySpec, member: &UniformMember) -> Option<Known> {
        let name = member.name.strip_prefix("UserParameter_")?;
        if let Some(Some(source)) = method.declared(name) {
            return match source {
                RenderMethodExtern::ObjectChangeColorPrimary => Some(Known::Moves(ValueSource::Engine(CHANGE_COLORS[0]), Need::INSTANCE)),
                RenderMethodExtern::ObjectChangeColorSecondary => Some(Known::Moves(ValueSource::Engine(CHANGE_COLORS[1]), Need::INSTANCE)),
                RenderMethodExtern::ObjectChangeColorTertiary => Some(Known::Moves(ValueSource::Engine(CHANGE_COLORS[2]), Need::INSTANCE)),
                RenderMethodExtern::ObjectChangeColorQuaternary => Some(Known::Moves(ValueSource::Engine(CHANGE_COLORS[3]), Need::INSTANCE)),
                RenderMethodExtern::TreeAnimationTimer => Some(Known::Moves(ValueSource::Engine(EngineConstant::TreeAnimationCoeff), Need::FRAME)),
                RenderMethodExtern::DebugTint => Some(Known::Still(Gen3Value::Floats([1.0, 1.0, 1.0, 0.0]))),
                // Not one the renderer has; the game reads its own there, never
                // the shader's.
                _ => None,
            };
        }
        if let Some(chosen) = name.strip_prefix("category_").and_then(|category| method.option_index(category)) {
            // `CATEGORY_PARAM` declares an int or a float; this fits both.
            return Some(Known::Still(Gen3Value::Floats([chosen as f32; 4])));
        }
        if let Some(parameter) = method.form.parameter(name).filter(|parameter| parameter.bitmap.is_none()) {
            return Some(self.value(spec, parameter, member.ty));
        }
        let bitmap = name.strip_suffix("_xform")?;
        Some(match method.form.parameter(bitmap) {
            Some(parameter) => self.value(spec, parameter, member.ty),
            None => Known::Still(Gen3Value::Floats([1.0, 1.0, 0.0, 0.0])),
        })
    }

    /// A parameter's number, color or transform, as the list of a member of type
    /// `declared` holds it, with what animates it.
    fn value(&mut self, spec: &EntrySpec, parameter: &FinishedParameter, declared: ValueType) -> Known {
        let baked = baked_constant(&parameter.value, declared);
        let Some(need) = value_animations(parameter).map(|animation| self.need(animation, spec.vertex)).reduce(Need::and) else {
            return Known::Still(baked);
        };
        let known = self.ranges.iter().find(|(name, _)| **name == *parameter.name).map(|(_, range)| range.clone());
        let animations = known.unwrap_or_else(|| {
            let start = index(self.animations.len());
            self.animations.extend(value_animations(parameter).cloned());
            let range = start..index(self.animations.len());
            self.ranges.push((parameter.name.clone(), range.clone()));
            range
        });
        Known::Moves(ValueSource::Animated { base: baked, animations }, need)
    }

    /// What `animation` depends on besides the shader.
    ///
    /// World vertices are a level's own surfaces, which no object stands
    /// behind. The others may be an object's, or an instance's or a sky's.
    fn need(&self, animation: &Gen3Animation, vertex: VertexKind) -> Need {
        let (copy, named) = reads(animation);
        let (on_object, on_level) = (animation.moves(false, self.materials), animation.moves(true, self.materials));
        match vertex {
            // A cluster's parts each have a number of their own.
            VertexKind::World if copy => Need { sharing: Sharing::Draw, animates: on_level },
            VertexKind::World => Need { sharing: Sharing::Stage, animates: on_level },
            VertexKind::Rigid | VertexKind::Skinned | VertexKind::SkinnedBlendshaped => {
                let sharing = if copy || named { Sharing::Object } else { Sharing::Stage };
                Need::of_a_thing(sharing, on_object, on_level)
            }
        }
    }

    // ---------------------------------------------------- pictures

    fn slot(&mut self, spec: &EntrySpec, state: &PassState, binding: &TextureBinding) -> Slot {
        let parameter = self.surface.texture_parameter(&binding.name);
        let bitmap = parameter.and_then(|parameter| parameter.bitmap.as_ref());
        let (origin, name) = texture_binding_name(&binding.name);
        // The soft fade's picture is the scene's depth unless the shader names
        // one of its own.
        let soft_fade = origin == TextureOrigin::UserParameter
            && name == "depth_map"
            && bitmap.is_none_or(|bitmap| matches!(bitmap.bitmap, BitmapUse::Empty(_)));
        if soft_fade {
            return self.role(spec, state, binding, ExternTexture::SoftFadeDepth, None, None);
        }
        if let (Some(parameter), Some(bitmap)) = (parameter, bitmap) {
            let sampler = baked_sampler(bitmap.sampler, Some(self.cx.game), self.cx.anisotropy_level);
            if let BitmapUse::Extern(role) = &bitmap.bitmap {
                return self.role(spec, state, binding, *role, Some(parameter), Some(sampler));
            }
            let own = self.own(spec, binding.kind, parameter, bitmap, sampler);
            let Surface::Material(form) = self.surface else { return own };
            if binding.kind == TextureKind::Cube && form.submit.takes_dynamic_cubemap(&binding.name) {
                // The room's cubemap under the sampler of the material's own,
                // which stands in where a place has none (Halo 4 Sapien
                // `0x140C28AB0`, H2A `0x140C274C0`).
                return Slot {
                    plan: TextureSlotPlan::Extern(ExternTexture::DynamicCube0, sampler),
                    stand_in: StandIn { picture: first_picture(&own.plan), view: false, keeps_sampler: false },
                    need: self.role_need(ExternTexture::DynamicCube0),
                    real: true,
                };
            }
            return own;
        }
        if self.cx.game == GameId::Halo3Odst && name == "stipple_texture" && origin != TextureOrigin::UserParameter {
            let globals = self.cx.tags.noted(self.cx.tags.tag((b"rasg", r"globals\rasterizer_globals")));
            let path = globals.and_then(|globals| crate::rasterizer::rasterizer_stipple_odst::dither_bitmap_path(globals.root()));
            if let Some(path) = path {
                return self.table(&path, binding.kind, SamplerState::point_clamp());
            }
        }
        let camouflage = matches!(spec.state, StateRule::Camouflage | StateRule::CamouflageOpaque | StateRule::CamouflageDepth);
        match engine_role(name, binding.kind).filter(|_| origin != TextureOrigin::UserParameter) {
            Some(ExternTexture::SceneColor) if camouflage => self.role(spec, state, binding, ExternTexture::CamoSource, None, None),
            // Halo 4's calm water names the slope only behind its `interaction`,
            // which its technique passes as false.
            Some(ExternTexture::RippleSlope) if matches!(spec.entry, gen3_entries::WATER | gen3_entries::WATER_DEPTH) => {
                Slot::own(self.empty_picture(binding.kind, SamplerState::wrap()), false)
            }
            Some(role) => self.role(spec, state, binding, role, None, None),
            None => Slot::own(self.empty_picture(binding.kind, SamplerState::wrap()), false),
        }
    }

    /// A bitmap of the shader's own, or its images where a function picks one.
    fn own(&mut self, spec: &EntrySpec, kind: TextureKind, parameter: &FinishedParameter, bitmap: &MethodBitmap, sampler: SamplerState) -> Slot {
        let picture = |builder: &Self, image: u32| {
            let found = builder.cx.textures.get(builder.cx.tags, &bitmap.bitmap, image, kind, sampler);
            found.unwrap_or_else(|| builder.empty_picture(kind, sampler))
        };
        let real = matches!(bitmap.bitmap, BitmapUse::Tag(_) | BitmapUse::Missing(_));
        let frame = parameter.animations.iter().find(|animation| animation.writes == Gen3Animated::Frame);
        let count = match (&bitmap.bitmap, frame) {
            (BitmapUse::Tag(tag), Some(_)) => self.cx.tags.runtime::<BitmapHeader>(tag, &()).map_or(0, |header| header.images.len()),
            (BitmapUse::Tag(_) | BitmapUse::Empty(_) | BitmapUse::Missing(_) | BitmapUse::Extern(_), _) => 0,
        };
        let Some(frame) = frame.filter(|_| count > 1) else {
            return Slot::own(picture(self, bitmap.image), real);
        };
        let need = self.need(frame, spec.vertex);
        let images: Arc<[MaterialTexture]> = (0..count).map(|image| picture(self, image as u32)).collect();
        let animation = self.animations.iter().position(|known| known == frame).unwrap_or_else(|| {
            self.animations.push(frame.clone());
            self.animations.len() - 1
        });
        Slot { plan: TextureSlotPlan::Frames { images, animation: index(animation) }, stand_in: StandIn::NONE, need, real }
    }

    /// A picture the engine binds. `parameter` and `own_sampler`: of the shader
    /// that names it.
    fn role(
        &self,
        spec: &EntrySpec,
        state: &PassState,
        binding: &TextureBinding,
        role: ExternTexture,
        parameter: Option<&FinishedParameter>,
        own_sampler: Option<SamplerState>,
    ) -> Slot {
        let kind = binding.kind;
        // A bitmap that shows what is behind the surface keeps its sampler, a
        // material's whatever it shows (Halo 4 Sapien `0x140C279A0`).
        let screen_map = parameter.is_some_and(|parameter| {
            matches!(self.surface, Surface::Material(_)) || self.extern_mode(&parameter.name) == Some(RenderMethodBitmapExternMode::Screen)
        });
        let sampler = own_sampler.filter(|_| screen_map).or_else(|| role_sampler(role)).or(own_sampler).unwrap_or(SamplerState::wrap());
        let black = || TextureTable::constant(kind, [0, 0, 0, 255], sampler);
        let null = || TextureTable::constant(kind, [0; 4], sampler);
        let (picture, view) = match role {
            ExternTexture::Normalization => return Slot::own(TextureTable::normalization(sampler), true),
            ExternTexture::Default(picture) => return Slot::own(self.default_picture(picture, kind, sampler), false),
            ExternTexture::TableCc0236 => return self.table(r"rasterizer\cc0236", kind, sampler),
            ExternTexture::TableDd0236 => return self.table(r"rasterizer\dd0236", kind, sampler),
            ExternTexture::TableC78d78 => return self.table(r"rasterizer\c78d78", kind, sampler),
            // A pass that writes depth cannot read it, and an opaque surface
            // takes its fog from the screen pass.
            ExternTexture::Depth | ExternTexture::SoftFadeDepth | ExternTexture::FogTable => {
                (self.empty_picture(kind, sampler), !state.depth_write && self.is_blended(spec))
            }
            ExternTexture::LightmapDirection | ExternTexture::LightmapIntensity | ExternTexture::LightmapAnalytic
                if matches!(self.surface, Surface::Material(_)) => (null(), false),
            ExternTexture::LightmapDirection
            | ExternTexture::LightmapIntensity
            | ExternTexture::LightmapDominant
            | ExternTexture::LightmapAnalytic
            | ExternTexture::LightmapBump => (black(), false),
            // Missing micro data must have zero alpha: vmf.fxh:711–775
            // enables refinement only where the micro overlay's alpha is positive.
            ExternTexture::LightmapRefinement
            | ExternTexture::LightmapOverlayMicro
            | ExternTexture::LightmapOverlayMacro
            | ExternTexture::VertexLight
            | ExternTexture::VertexOcclusion
            | ExternTexture::VertexWetness => (null(), false),
            ExternTexture::SharpenFalloff => (sharpen_falloff(self.cx).unwrap_or_else(null), false),
            ExternTexture::DynamicCube0 | ExternTexture::DynamicCube1 => {
                let empty = self.materials.empty.of(kind, self.cx.tags);
                let cube = self.cx.textures.get(self.cx.tags, &empty, 0, kind, sampler);
                (cube.unwrap_or_else(|| self.empty_picture(kind, sampler)), true)
            }
            // The tag's own bitmap until there is a picture (Halo 3 Sapien
            // `0x14081D410`, ODST `0x1408A6C50`).
            ExternTexture::ScopeCamera | ExternTexture::SceneCopy => (self.under_the_extern(parameter, kind, sampler), true),
            ExternTexture::SceneColor
            | ExternTexture::Albedo
            | ExternTexture::Normal
            | ExternTexture::ShadowMask
            | ExternTexture::DarkMask
            | ExternTexture::RippleSlope
            | ExternTexture::WaterReflection
            | ExternTexture::CamoSource
            | ExternTexture::AnalyticGobo
            | ExternTexture::SunGel
            | ExternTexture::CloudTexture => (self.empty_picture(kind, sampler), true),
        };
        Slot {
            plan: TextureSlotPlan::Extern(role, sampler),
            stand_in: StandIn { picture: Some(picture), view, keeps_sampler: role_sampler(role).is_none() && own_sampler.is_none() },
            need: self.role_need(role),
            real: true,
        }
    }

    /// How far a role's answer is the same.
    fn role_need(&self, role: ExternTexture) -> Need {
        let pages = self.inputs.lightmap.as_deref().map_or(&[][..], |lightmap| lightmap.pages.as_slice());
        let several = pages.len() > 1 || pages.first().is_some_and(|page| page.iter().filter(|(known, _)| *known == role).count() > 1);
        let of_the_place = pages.iter().flatten().any(|(known, _)| *known == role);
        let of_a_light = matches!(role, ExternTexture::SunGel | ExternTexture::AnalyticGobo | ExternTexture::VertexWetness);
        // Without cubes of the place it is each object's own ([`object_cube`]).
        let of_the_object = matches!(role, ExternTexture::DynamicCube0 | ExternTexture::DynamicCube1) && !of_the_place;
        let sharing = if of_a_light || of_the_object || (several && of_the_place) { Sharing::Object } else { Sharing::Stage };
        Need { sharing, animates: follows_the_view(role) && !of_the_place }
    }

    /// The bitmap a parameter names besides the picture that covers it.
    fn under_the_extern(&self, parameter: Option<&FinishedParameter>, kind: TextureKind, sampler: SamplerState) -> MaterialTexture {
        let path = match (self.surface, parameter) {
            (Surface::Method(method), Some(parameter)) => {
                method.form.method.parameters.iter().find(|known| *known.parameter_name == *parameter.name).map(|known| known.bitmap_path.as_str())
            }
            (Surface::Method(_) | Surface::Material(_), _) => None,
        };
        path.filter(|path| !path.is_empty())
            .and_then(|path| self.cx.tags.key((b"bitm", path)).ok())
            .and_then(|tag| self.cx.textures.get(self.cx.tags, &BitmapUse::Tag(tag), 0, kind, sampler))
            .unwrap_or_else(|| self.empty_picture(kind, sampler))
    }

    fn extern_mode(&self, parameter: &str) -> Option<RenderMethodBitmapExternMode> {
        let Surface::Method(method) = self.surface else { return None };
        method.form.method.parameters.iter().find(|known| known.parameter_name == parameter)?.bitmap_extern_mode
    }

    /// One of `rasterizer_globals`' material textures.
    fn table(&self, name: &str, kind: TextureKind, sampler: SamplerState) -> Slot {
        let found = self.cx.tags.key((b"bitm", name)).ok().and_then(|tag| self.cx.textures.get(self.cx.tags, &BitmapUse::Tag(tag), 0, kind, sampler));
        match found {
            Some(texture) => Slot::own(texture, true),
            None => Slot::own(self.empty_picture(kind, sampler), false),
        }
    }

    /// What a slot shows that nobody fills.
    fn empty_picture(&self, kind: TextureKind, sampler: SamplerState) -> MaterialTexture {
        let empty = &self.materials.empty;
        let picture = match kind {
            TextureKind::D2Array => empty.array,
            TextureKind::D2 | TextureKind::Cube | TextureKind::D3 => empty.flat,
        };
        self.default_picture(picture, kind, sampler)
    }

    fn default_picture(&self, picture: DefaultImage, kind: TextureKind, sampler: SamplerState) -> MaterialTexture {
        let found = self.cx.textures.get(self.cx.tags, &BitmapUse::Empty(picture), 0, kind, sampler);
        found.unwrap_or_else(|| TextureTable::constant(kind, [255; 4], sampler))
    }
}

/// The functions that move a number, a color or a transform. The one that picks
/// a bitmap's image is not among them.
fn value_animations(parameter: &FinishedParameter) -> impl Iterator<Item = &Gen3Animation> {
    parameter.animations.iter().filter(|animation| animation.writes != Gen3Animated::Frame)
}

/// Whether `animation` reads the number of what is drawn, and whether it reads a
/// function by name.
fn reads(animation: &Gen3Animation) -> (bool, bool) {
    if let Some(material) = &animation.material {
        let inputs = [Some(material.inputs.input), Some(material.inputs.range), material.inputs.modifier];
        let any = |wanted: fn(&FunctionInput<FunctionName>) -> bool| inputs.iter().flatten().any(wanted);
        return (
            any(|input| matches!(input, FunctionInput::UniqueId)),
            any(|input| matches!(input, FunctionInput::Object(_) | FunctionInput::Interpolator(_))),
        );
    }
    let names = &*INPUT_NAMES;
    let copy = animation.input == names.unique_id;
    let unnamed = animation.input.is_none() && animation.range.is_none();
    let screen_clock = animation.clock == Gen3Clock::ScaledIndexScreen && (animation.input == names.time || animation.input == names.render_time);
    (copy, !copy && !unnamed && !screen_clock)
}

/// `value` as the game bakes it into the constant list of its template. A
/// template lists a parameter by the type the shader declares, whatever the
/// option's own type is: `layers_of_4` is an `int` option that the shader
/// declares `float`, and stands among the `float constants`.
/// - The real list holds an int or a bool as the number, in all four lanes
///   (Sapien, types 3 and 4: Halo 3 `0x140803F10`, ODST `0x14088D8B0`, Reach
///   `0x140B22A60`).
/// - The int list keeps the integer (Halo 3 `0x140803D10`) and the bool list
///   the switch (`0x140803AD0`).
pub(super) fn baked_constant(value: &Gen3Value, declared: ValueType) -> Gen3Value {
    use ValueType as T;
    match (value, declared) {
        (Gen3Value::Integer(number), T::Float | T::Vec2 | T::Vec3 | T::Vec4 | T::Mat3 | T::Mat4 | T::Mat4x3) => Gen3Value::Floats([*number as f32; 4]),
        (Gen3Value::Integer(_), T::Int | T::IVec2 | T::IVec3 | T::IVec4 | T::UInt | T::UVec2 | T::UVec3 | T::UVec4)
        | (Gen3Value::Floats(_) | Gen3Value::FloatArray(_), _) => value.clone(),
    }
}

/// A value as the four lanes a function writes into; one that is no vector
/// starts at 0.
fn lanes(value: &Gen3Value) -> [f32; 4] {
    match value {
        Gen3Value::Floats(value) => *value,
        Gen3Value::Integer(_) | Gen3Value::FloatArray(_) => [0.0; 4],
    }
}

/// A place in one of a material's lists, which are far shorter than this
/// counts.
fn index(at: usize) -> u16 {
    u16::try_from(at).unwrap_or(u16::MAX)
}

pub(super) fn mask_unwritten_targets(state: &mut PassState, fragment: Option<&blam_shade::stage::StageSource>) {
    use blam_shade::stage::StageSource;

    // The HLSL emitter declares only the targets the pixel entry writes.
    match fragment {
        Some(StageSource::Glsl { source, .. }) => {
            for (index, mask) in state.write_mask.iter_mut().enumerate() {
                let output = format!("layout(location = {index}) out vec4 o_target{index};");
                if *mask != 0 && !source.contains(output.as_str()) {
                    *mask = 0;
                }
            }
        }
        Some(StageSource::Compute(_) | StageSource::Wgsl(_)) => {}
        None => state.write_mask = [0; 4],
    }
}

/// The depth of the vertex stage. The textures stay in the interface, which is
/// one for both stages.
fn depth_alone(translated: &TranslatedPass) -> TranslatedPass {
    TranslatedPass {
        vertex: translated.vertex.clone(),
        fragment: None,
        interface: translated.interface.clone(),
        family: translated.family,
        scope: translated.scope,
        unknown: Box::default(),
        registers: Box::default(),
        samplers: Box::default(),
    }
}

fn fixed_bytes(block: Option<&UniformBlock>, values: &[(UniformMember, Gen3Value)]) -> Box<[u8]> {
    let Some(block) = block else { return Box::default() };
    let mut bytes = vec![0; block.size as usize];
    let mut writer = UniformWriter::new(block, &mut bytes);
    for (member, value) in values {
        writer.write(member, uniform(value));
    }
    bytes.into_boxed_slice()
}

fn uniform(value: &Gen3Value) -> UniformValue<'_> {
    match value {
        Gen3Value::Floats(value) => UniformValue::Vec4(*value),
        Gen3Value::Integer(value) => UniformValue::Int(*value),
        Gen3Value::FloatArray(rows) => UniformValue::Rows(rows),
    }
}

/// The input names that no object answers.
struct InputNames {
    unique_id: FunctionName,
    time: FunctionName,
    render_time: FunctionName,
}

static INPUT_NAMES: LazyLock<InputNames> = LazyLock::new(|| InputNames {
    unique_id: FunctionName::of("unique_id"),
    time: FunctionName::of("time"),
    render_time: FunctionName::of("render_time"),
});

// ------------------------------------------------------------ the engine's

const CHANGE_COLORS: [EngineConstant; 4] = [
    EngineConstant::PrimaryChangeColor,
    EngineConstant::SecondaryChangeColor,
    EngineConstant::TertiaryChangeColor,
    EngineConstant::QuaternaryChangeColor,
];

/// The engine's values that are not 0 where no stage sets them: a whole part, a
/// sprite over its whole sheet, a lightmap without a scale of its own.
const AT_REST: [(EngineConstant, [f32; 4]); 4] = [
    (EngineConstant::Fade, [1.0; 4]),
    (EngineConstant::Sprite, [0.0, 0.0, 1.0, 1.0]),
    (EngineConstant::LightmapCompressConstantUsingDxt, [1.0; 4]),
    // Halo 4 has the switch in its rasterizer, on in every kit.
    (EngineConstant::EnableSharpenedFalloff, [1.0; 4]),
];

fn reads_constant(state: &PassState) -> bool {
    let reads = |component: wgpu::BlendComponent| {
        [component.src_factor, component.dst_factor].iter().any(|factor| matches!(factor, wgpu::BlendFactor::Constant | wgpu::BlendFactor::OneMinusConstant))
    };
    state.blend.iter().filter_map(|blend| blend.state()).any(|blend| reads(blend.color) || reads(blend.alpha))
}

/// The role of a texture the engine declares, by its name without the prefix of
/// its macro. `None`: nobody binds it. Halo 4 puts `_texture` behind the names
/// of its engine textures.
pub(super) fn engine_role(name: &str, kind: TextureKind) -> Option<ExternTexture> {
    let stage_name = ["ps_", "vs_", "tex_"].iter().any(|prefix| name.starts_with(prefix));
    let name = name.strip_suffix("_texture").filter(|_| stage_name).unwrap_or(name);
    Some(match name {
        "albedo_texture" | "ps_view_albedo" => ExternTexture::Albedo,
        "normal_texture" | "ps_view_normal" => ExternTexture::Normal,
        "shadow_mask_texture" | "ps_view_shadow_mask" => ExternTexture::ShadowMask,
        "scene_ldr_texture" | "tex_ldr_buffer" => ExternTexture::SceneColor,
        "sceneTexture_texture" => ExternTexture::CamoSource,
        "depth_buffer" | "tex_scene_depth" | "scene_depth_texture" | "tex_depth_buffer" => ExternTexture::Depth,
        _ if name.starts_with("psDepthSampler") => ExternTexture::Depth,
        "vs_atmosphere_fog_table" => ExternTexture::FogTable,
        _ if kind == TextureKind::D2 && name.ends_with("atm_fog_table") => ExternTexture::FogTable,
        "tex_ripple_buffer_slope_height" | "ps_tex_ripple_buffer_slope_height" | "vs_tex_ripple_buffer_slope_height"
        | "tex_ripple_buffer_slope_height_ps" | "tex_ripple_buffer_slope_height_vs" => ExternTexture::RippleSlope,
        "analytical_gel" => ExternTexture::SunGel,
        // Only `calc_splash_slope_from_one_tile` samples it, which nothing calls.
        "k_ps_sampler_wet_rain_ripple" => ExternTexture::Default(DefaultImage::Black),
        "k_vs_sampler_per_vertex_wetness" if kind == TextureKind::D2 => ExternTexture::VertexWetness,
        "lightprobe_texture_array" | "lightprobe_dir_and_bandwidth_ps" | "ps_bsp_lightprobe_dir_and_bandwidth" => ExternTexture::LightmapDirection,
        "lightprobe_hdr_color_ps" | "ps_bsp_lightprobe_hdr_color" => ExternTexture::LightmapIntensity,
        "dominant_light_intensity_map" => ExternTexture::LightmapDominant,
        "ps_bsp_lightprobe_analytic" => ExternTexture::LightmapAnalytic,
        "ps_bsp_lightprobe_hybrid_refinement" => ExternTexture::LightmapRefinement,
        "ps_lightmap_sharpen_falloff" => ExternTexture::SharpenFalloff,
        "ps_bsp_lightprobe_hybrid_overlay_micro" => ExternTexture::LightmapOverlayMicro,
        "ps_bsp_lightprobe_hybrid_overlay_macro" => ExternTexture::LightmapOverlayMacro,
        "vs_bsp_lightprobe_data" => ExternTexture::VertexLight,
        "vs_bsp_lightprobe_ao_data" => ExternTexture::VertexOcclusion,
        "dynamic_environment_map_0" => ExternTexture::DynamicCube0,
        "dynamic_environment_map_1" => ExternTexture::DynamicCube1,
        "ps_dynamic_light_texture_cube" => ExternTexture::AnalyticGobo,
        _ => return None,
    })
}

/// The sampler the engine gives a role (Halo 3's `submit_extern_texture`,
/// halo3.dll `0x180288510`). `None`: the shader's own, or the picture's.
pub(super) fn role_sampler(role: ExternTexture) -> Option<SamplerState> {
    match role {
        ExternTexture::Depth
        | ExternTexture::SoftFadeDepth
        | ExternTexture::Albedo
        | ExternTexture::Normal
        | ExternTexture::ShadowMask
        | ExternTexture::DarkMask
        | ExternTexture::LightmapOverlayMicro
        | ExternTexture::LightmapOverlayMacro
        | ExternTexture::VertexLight
        | ExternTexture::VertexOcclusion
        | ExternTexture::VertexWetness => Some(SamplerState::point_clamp()),
        ExternTexture::SceneColor
        | ExternTexture::SceneCopy
        | ExternTexture::RippleSlope
        | ExternTexture::WaterReflection
        | ExternTexture::FogTable
        | ExternTexture::CamoSource
        | ExternTexture::LightmapDirection
        | ExternTexture::LightmapIntensity
        | ExternTexture::LightmapAnalytic
        | ExternTexture::LightmapBump
        | ExternTexture::LightmapRefinement
        | ExternTexture::SharpenFalloff
        // Halo 3 Sapien `0x14081DAE0`: clamped on every axis, with one level.
        | ExternTexture::TableCc0236
        | ExternTexture::TableDd0236
        | ExternTexture::TableC78d78 => Some(SamplerState::bilinear_clamp()),
        ExternTexture::LightmapDominant => Some(SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() }),
        ExternTexture::DynamicCube0 | ExternTexture::DynamicCube1 => {
            Some(SamplerState { filter: Filter::Trilinear, ..SamplerState::point_clamp() })
        }
        ExternTexture::ScopeCamera
        | ExternTexture::AnalyticGobo
        | ExternTexture::SunGel
        | ExternTexture::CloudTexture
        | ExternTexture::Normalization
        | ExternTexture::Default(_) => None,
    }
}

/// Whether the view may show another picture for the role in another frame. A
/// frame target is one picture for good, the executor finds what it holds; the
/// clouds and a lamp's pattern move by the rows that go with them.
fn follows_the_view(role: ExternTexture) -> bool {
    match role {
        ExternTexture::ScopeCamera | ExternTexture::VertexWetness => true,
        ExternTexture::SceneColor
        | ExternTexture::SceneCopy
        | ExternTexture::Depth
        | ExternTexture::SoftFadeDepth
        | ExternTexture::Albedo
        | ExternTexture::Normal
        | ExternTexture::ShadowMask
        | ExternTexture::DarkMask
        | ExternTexture::RippleSlope
        | ExternTexture::WaterReflection
        | ExternTexture::FogTable
        | ExternTexture::CamoSource
        | ExternTexture::LightmapDirection
        | ExternTexture::LightmapIntensity
        | ExternTexture::LightmapDominant
        | ExternTexture::LightmapAnalytic
        | ExternTexture::LightmapBump
        | ExternTexture::LightmapRefinement
        | ExternTexture::SharpenFalloff
        | ExternTexture::LightmapOverlayMicro
        | ExternTexture::LightmapOverlayMacro
        | ExternTexture::VertexLight
        | ExternTexture::VertexOcclusion
        | ExternTexture::DynamicCube0
        | ExternTexture::DynamicCube1
        | ExternTexture::AnalyticGobo
        | ExternTexture::SunGel
        | ExternTexture::CloudTexture
        | ExternTexture::TableCc0236
        | ExternTexture::TableDd0236
        | ExternTexture::TableC78d78
        | ExternTexture::Normalization
        | ExternTexture::Default(_) => false,
    }
}

fn sampler_of(plan: &TextureSlotPlan) -> SamplerState {
    match plan {
        TextureSlotPlan::Own(texture) => texture.sampler,
        TextureSlotPlan::Frames { images, .. } => images.first().map_or(SamplerState::wrap(), |image| image.sampler),
        TextureSlotPlan::Extern(_, sampler) => *sampler,
    }
}

/// The picture a slot shows before a function or the engine picks another.
fn first_picture(plan: &TextureSlotPlan) -> Option<MaterialTexture> {
    match plan {
        TextureSlotPlan::Own(texture) => Some(texture.clone()),
        TextureSlotPlan::Frames { images, .. } => images.first().cloned(),
        TextureSlotPlan::Extern(..) => None,
    }
}

/// Textures that share a sampler slot all say the same state: that of the first
/// real picture among them, else of the first. A plain color reads alike through
/// any sampler.
fn share_states(interface: &WgpuInterface, slots: &mut [Slot]) {
    let own: Vec<(u32, SamplerState, bool)> =
        interface.textures.iter().zip(&*slots).map(|(binding, slot)| (binding.sampler_slot, sampler_of(&slot.plan), slot.real)).collect();
    for (slot, (shared, state, _)) in slots.iter_mut().zip(&own) {
        let members = || own.iter().filter(|(known, ..)| known == shared);
        if members().nth(1).is_none() {
            continue;
        }
        let state = members().find(|(.., real)| *real).or_else(|| members().next()).map_or(*state, |(_, state, _)| *state);
        match &mut slot.plan {
            TextureSlotPlan::Own(texture) => texture.sampler = state,
            TextureSlotPlan::Frames { images, .. } => {
                *images = images.iter().map(|image| MaterialTexture { sampler: state, ..image.clone() }).collect();
            }
            TextureSlotPlan::Extern(_, sampler) => *sampler = state,
        }
        slot.stand_in.keeps_sampler = false;
    }
}

// ------------------------------------------------------------ Halo 4's submit constants

/// `GetEntrypointRenderPhaseMask` (halo4_tag_test `0x140880780`) by the
/// technique's name. One that has none, the water's, is asked for by its
/// place, which is its entry point.
pub(super) fn phase_mask(technique: &str) -> u8 {
    const ALBEDO: u8 = 1;
    const LIT: u8 = 2;
    const SINGLE_PASS: u8 = 4;

    if let Ok(entry_point) = technique.parse::<usize>() {
        return blam_tags::material::entry_point_phase_mask(entry_point);
    }
    if technique == "albedo" {
        ALBEDO
    } else if technique.starts_with("static_") || technique == "midnight_spotlight" {
        LIT
    } else if technique.starts_with("single_pass") {
        SINGLE_PASS
    } else {
        0
    }
}

/// `set_alpha_blend_mode`'s constant, of which the view's fog changes the first
/// two lanes.
fn submit_blend_constant(form: &FinishedMaterial, submit: SubmitCase) -> Known {
    if form.submit.takes_atmosphere_fog() {
        Known::Moves(ValueSource::Engine(EngineConstant::MaterialBlendConstant), Need::FRAME)
    } else {
        Known::Still(Gen3Value::Floats(blend_constant_in_view(submit.blend, false)))
    }
}

impl Builder<'_> {
    fn submit_case(&self, spec: &EntrySpec) -> SubmitCase {
        let (Surface::Material(_), ShaderEntry::Technique { name, .. }) = (self.surface, &spec.shader) else { return SubmitCase::default() };
        let blend = halo4::blend_of_entry(spec.entry, self.case.form).unwrap_or(self.case.blend);
        SubmitCase { phases: phase_mask(name), blend }
    }

    /// A member of the material's own: registers of either stage and switches.
    fn submit_value(&mut self, form: &FinishedMaterial, spec: &EntrySpec, submit: SubmitCase, member: &str) -> Option<Known> {
        if let Some(bit) = member.strip_prefix("user_parameter_vertex_bool_").and_then(|bit| bit.parse().ok()) {
            return form.submit.vertex_switch(bit).map(|on| Known::Still(Gen3Value::Integer(i32::from(on))));
        }
        if let Some(bit) = member.strip_prefix("user_parameter_bool_").and_then(|bit| bit.parse().ok()) {
            return form.submit.switch(bit).map(|on| Known::Still(Gen3Value::Integer(i32::from(on))));
        }
        let register = member.strip_prefix("user_vertex_parameter_").or_else(|| member.strip_prefix("user_parameter_"))?.parse().ok()?;
        Some(self.register(form, spec, submit, register))
    }

    /// `ps_material_shader_transforms`, one member a row.
    fn submit_transforms(&mut self, form: &FinishedMaterial, spec: &EntrySpec, submit: SubmitCase, member: &UniformMember) -> Vec<(UniformMember, Known)> {
        (0..member.count.max(1))
            .map(|row| {
                let known = self.register(form, spec, submit, index(row as usize));
                (UniformMember { offset: member.offset + row * member.stride, stride: 0, count: 1, ..member.clone() }, known)
            })
            .collect()
    }

    fn register(&mut self, form: &FinishedMaterial, spec: &EntrySpec, submit: SubmitCase, register: u16) -> Known {
        let moved = form.submit.moving(submit.phases).iter().find(|moving| moving.register == register).copied();
        let Some(moving) = moved else { return Known::Still(Gen3Value::Floats(form.submit.register(register))) };
        // Effects fetch vertices from a buffer, but their material functions
        // still run on the object that owns each draw.
        let need = if spec.state == StateRule::Effect {
            Need::of_a_thing(Sharing::Draw, moving.on_object, moving.on_level)
        } else {
            match spec.vertex {
                VertexKind::World if moving.follows_copy => Need { sharing: Sharing::Draw, animates: moving.on_level },
                VertexKind::World => Need { sharing: Sharing::Stage, animates: moving.on_level },
                VertexKind::Rigid | VertexKind::Skinned | VertexKind::SkinnedBlendshaped => {
                    let sharing = if moving.follows_object || moving.follows_copy { Sharing::Object } else { Sharing::Stage };
                    Need::of_a_thing(sharing, moving.on_object, moving.on_level)
                }
            }
        };
        Known::Moves(ValueSource::Submit(register), need)
    }
}

// ------------------------------------------------------------ drawing

/// What a draw's moving values are worked out from.
struct Moment<'a> {
    draw: &'a DrawContext<'a>,
    owner: AnimationOwner<'a>,
    time: f64,
}

impl<'a> Moment<'a> {
    /// `sharing`: how far the values may be told apart. What a whole stage
    /// shares has nobody's number and nobody's functions.
    fn of(draw: &'a DrawContext<'a>, sharing: Sharing) -> Self {
        let interpolators = FunctionsAt::fixed(&draw.world.assets.interpolators);
        let effect = draw.effect_draw.and_then(|draw| draw.native.as_ref());
        let owner = match (effect, stage_owner(draw), sharing) {
            (Some(effect), _, _) => match effect.owner.filter(|object| object.at() < draw.world.objects.len()) {
                Some(object) => AnimationOwner::Object {
                    functions: draw.world.objects.functions(object),
                    number: object.at() as f32,
                    interpolators,
                },
                None => AnimationOwner::Level { number: 0.0, interpolators },
            },
            // A draw with no object of its own whose stage names one reads
            // that object's functions (`DrawOverrides::functions_of`).
            (None, Some(object), _) => {
                AnimationOwner::Object { functions: draw.world.objects.functions(object), number: object.at() as f32, interpolators }
            }
            (None, None, Sharing::Stage) => AnimationOwner::Level { number: 0.0, interpolators },
            (None, None, Sharing::Object | Sharing::Draw) => owner_of(draw, interpolators),
        };
        Self { draw, owner, time: draw.frame.clock }
    }
}

/// The object the stage hands a draw whose instance has none.
fn stage_owner(draw: &DrawContext<'_>) -> Option<ObjectIndex> {
    let object = draw.overrides?.functions_of?;
    (draw.world.instance(draw.instance).object.is_none() && object.at() < draw.world.objects.len()).then_some(object)
}

/// Whose functions a draw's instance follows, and its number. A sky is a surface
/// of the level, though an object places it.
fn owner_of<'a>(draw: &'a DrawContext<'a>, interpolators: FunctionsAt<'a>) -> AnimationOwner<'a> {
    let instance = draw.world.instance(draw.instance);
    let sky = instance.tags.intersects(DrawableTags::SKY);
    if let Some(object) = instance.object.filter(|object| !sky && object.at() < draw.world.objects.len()) {
        return AnimationOwner::Object { functions: draw.world.objects.functions(object), number: object.at() as f32, interpolators };
    }
    let part = index(draw.part as usize);
    let owner = match instance.cluster {
        _ if sky => return AnimationOwner::Level { number: level_phase(LevelOwner::Sky), interpolators },
        Some((bsp, cluster)) if !instance.tags.intersects(DrawableTags::INSTANCE) => {
            LevelOwner::Cluster { bsp: u16::from(bsp), cluster, part }
        }
        Some(_) | None => LevelOwner::Instance(draw.instance),
    };
    let game = draw.world.assets.game;
    let authored = game.and_then(|game| draw.world.assets.origins.animation_owner(game, draw.instance, draw.mesh, part));
    let number = match (authored, game, owner) {
        (Some(number), _, _) => number as f32,
        (None, Some(GameId::Halo3Odst), LevelOwner::Cluster { cluster, .. }) => f32::from(cluster),
        (None, _, owner) => level_phase(owner),
    };
    AnimationOwner::Level { number, interpolators }
}

impl Gen3Material {
    /// The plan `draw` was looked up with. A wrapper may have given the pass
    /// another state, so the vertex layout is the second thing asked.
    fn drawn(&self, entry: EntryName, pass: &PassRef) -> Option<&EntryPlan> {
        let plans = || self.entries.iter().filter(|plan| plan.spec.entry == entry);
        plans()
            .find(|plan| Arc::ptr_eq(&plan.pass, pass))
            // A dressed pass can replace the render state while retaining
            // the shader pair. Reach world and rigid vertices share a layout
            // but can have different texture and uniform assignments.
            .or_else(|| plans().find(|plan| {
                plan.pass.layout == pass.layout
                    && plan.pass.vertex.id() == pass.vertex.id()
                    && plan.pass.fragment.as_ref().map(|stage| stage.id()) == pass.fragment.as_ref().map(|stage| stage.id())
            }))
            .or_else(|| plans().find(|plan| plan.pass.layout == pass.layout))
            .or_else(|| plans().next())
    }

    fn write(&self, plan: &EntryPlan, writer: &mut UniformWriter<'_>, member: &UniformMember, source: &ValueSource, moment: &Moment<'_>) {
        match source {
            ValueSource::Animated { base, animations } if animations.is_empty() => writer.write(member, uniform(base)),
            ValueSource::Animated { base, animations } => {
                let mut value = lanes(base);
                for animation in self.animations.get(usize::from(animations.start)..usize::from(animations.end)).unwrap_or_default() {
                    animation.apply(&mut value, moment.time, moment.owner, self.materials);
                }
                writer.write(member, UniformValue::Vec4(value));
            }
            ValueSource::Engine(constant) => self.write_engine(plan, writer, member, *constant, moment),
            ValueSource::LodBias(at) => {
                if let Some(bias) = self.biases.get(usize::from(*at)) {
                    writer.write(member, UniformValue::Float(bias.at(moment.draw.frame.view.size[1])));
                }
            }
            ValueSource::Submit(register) => {
                if let SurfaceShader::Material(form) = &self.form {
                    let value = form.submit.register_at(*register, plan.submit.phases, moment.time, moment.owner, self.materials);
                    writer.write(member, UniformValue::Vec4(value));
                }
            }
        }
    }

    fn write_engine(&self, plan: &EntryPlan, writer: &mut UniformWriter<'_>, member: &UniformMember, constant: EngineConstant, moment: &Moment<'_>) {
        let draw = moment.draw;
        if let Some(channel) = CHANGE_COLORS.iter().position(|known| *known == constant) {
            // White where no object is behind the draw.
            let [red, green, blue] = draw.world.object_of(draw.instance).map_or([1.0; 3], |object| object.change_colors[channel]);
            writer.write(member, UniformValue::Vec4([red, green, blue, 1.0]));
        } else if constant == EngineConstant::TreeAnimationCoeff {
            writer.write(member, UniformValue::Vec4((self.rules.tree_timer)(draw.frame.time)));
        } else if constant == EngineConstant::DynamicEnvironmentBlend {
            let rows = self.inputs.constants.iter().find(|(known, _)| *known == constant).map_or(&[][..], |(_, rows)| &**rows);
            let cubemap = draw.world.instance(draw.instance).cubemap;
            let row = cubemap.and_then(|cubemap| rows.get(usize::from(cubemap)).copied());
            let of_object = || {
                let cubemaps = object_cubemaps(draw).unwrap_or_default();
                let choices = [cubemaps.current, cubemaps.last].map(|cubemap| {
                    let (bsp, image) = cube_image(cubemap);
                    draw.world.assets.cubes.choice(bsp, image)
                });
                (self.rules.environment_blend)(choices, cubemaps.blend)
            };
            writer.write(member, UniformValue::Vec4(row.unwrap_or_else(of_object)));
        } else if constant == EngineConstant::MaterialBlendConstant {
            writer.write(member, UniformValue::Vec4(blend_constant_in_view(plan.submit.blend, fog_is_on(draw))));
        } else if constant == EngineConstant::MaterialGenericParameters
            && let SurfaceShader::Material(form) = &self.form
        {
            // `handle_object_part` clips a blended hologram's opaque pass at
            // full alpha and no other pass.
            let clip = if plan.spec.state == StateRule::Hologram && form.submit.is_blended_hologram() { 1.0 } else { 0.0 };
            let rows = form.submit.hologram_rows(hologram_node(draw), clip, moment.time, moment.owner, self.materials);
            writer.write(member, UniformValue::Rows(&rows));
        }
    }

    /// The picture of an extern's slot: the stage's, the place's, that of the
    /// light on the instance, the view's, or what stands in.
    fn answer(&self, stand_in: &StandIn, role: ExternTexture, sampler: SamplerState, draw: &DrawContext<'_>) -> Option<MaterialTexture> {
        let found = draw
            .overrides
            .and_then(|overrides| overrides.role(role, draw.instance).cloned())
            .or_else(|| self.of_the_place(role, draw))
            .or_else(|| object_cube(role, draw))
            .or_else(|| light_texture(role, draw.instance, draw.world, draw.frame))
            .or_else(|| if stand_in.view { view_texture(role, draw.frame) } else { None });
        match found {
            Some(texture) if stand_in.keeps_sampler => Some(texture),
            Some(texture) => Some(MaterialTexture { sampler, ..texture }),
            None => stand_in.picture.as_ref().map(|picture| MaterialTexture { sampler, ..picture.clone() }),
        }
    }

    /// A picture of the lightmap page the instance is on. Where a page has a
    /// role more than once, they are the images of the BSP's cubemaps, and the
    /// instance says which.
    fn of_the_place(&self, role: ExternTexture, draw: &DrawContext<'_>) -> Option<MaterialTexture> {
        let pages = &self.inputs.lightmap.as_deref()?.pages;
        let page = match pages.len() {
            0 | 1 => 0,
            _ => match draw.world.instance(draw.instance).lighting {
                InstanceLighting::PerPixel { page, .. } => usize::from(page),
                InstanceLighting::None | InstanceLighting::PerVertex { .. } | InstanceLighting::Probe(_) | InstanceLighting::Prt => 0,
            },
        };
        let mut pictures = pages.get(page)?.iter().filter(|(known, _)| *known == role).map(|(_, texture)| texture);
        let first = pictures.next()?;
        let Some(second) = pictures.next() else { return Some(first.clone()) };
        match draw.world.instance(draw.instance).cubemap? {
            0 => Some(first.clone()),
            1 => Some(second.clone()),
            image => pictures.nth(usize::from(image) - 2).cloned(),
        }
    }
}

/// The cubemaps of the object drawn. `None` for level geometry, whose cubes are
/// in the material's own pages.
fn object_cubemaps(draw: &DrawContext<'_>) -> Option<ObjectCubemaps> {
    draw.world.instance(draw.instance).object?;
    Some(draw.world.object_of(draw.instance).map(|object| object.cubemaps).unwrap_or_default())
}

/// The image of its BSP's cubemap bitmap.
fn cube_image(cubemap: Option<ObjectCubemap>) -> (BspIndex, Option<u16>) {
    cubemap.map_or((0, None), |cubemap| (cubemap.bsp, Some(cubemap.bitmap_index)))
}

/// The cube an object reflects, as its BSP's scenario entry has it
/// (`render_method_submit_dynamic_cubemap`).
fn object_cube(role: ExternTexture, draw: &DrawContext<'_>) -> Option<MaterialTexture> {
    let of_role = match role {
        ExternTexture::DynamicCube0 => |cubemaps: ObjectCubemaps| cubemaps.current,
        ExternTexture::DynamicCube1 => |cubemaps: ObjectCubemaps| cubemaps.last,
        _ => return None,
    };
    let (bsp, image) = cube_image(of_role(object_cubemaps(draw)?));
    draw.world.assets.cubes.texture(bsp, image).cloned()
}

/// The view has a fog, so blended materials scatter light themselves.
fn fog_is_on(draw: &DrawContext<'_>) -> bool {
    draw.frame.game.halo4().is_some_and(|view| view.fog.fog.enabled)
}

/// The rows of a hologram's node 1, or of its only one
/// (`s_render_hologram_parts::handle_object_part`), in the world.
fn hologram_node(draw: &DrawContext<'_>) -> [[f32; 4]; 3] {
    const ROWS_A_NODE: usize = 3;

    let instance = draw.world.instance(draw.instance);
    let placed = match instance.object.filter(|object| object.at() < draw.world.objects.len()) {
        Some(object) => {
            let nodes = draw.world.objects.row(object).pose.as_deref().map_or(1, |pose| pose.len() / ROWS_A_NODE);
            draw.world.objects.node_world(object, u16::from(nodes > 1))
        }
        None => instance.transform,
    };
    let rows = std::array::from_fn(|row| std::array::from_fn(|column| placed[3 * column + row]));
    studio_turned_node(rows, draw.frame.studio_light, draw.frame.view.forward)
}

/// With the page's light following the camera, the hologram's rig also turns
/// about the vertical by the eye's heading, so its key light keeps the side
/// it was authored on toward the viewer, as the object's own lobes turn toward
/// the camera (`engine_rows` `halo4_object`). The Default light and no light
/// leave it as the node has it.
pub(crate) fn studio_turned_node(rows: [[f32; 4]; 3], studio_light: Option<[f32; 3]>, forward: [f32; 3]) -> [[f32; 4]; 3] {
    if studio_light.is_none_or(|toward| toward == [0.0; 3]) {
        return rows;
    }
    let (sin, cos) = (-forward[1]).atan2(-forward[0]).sin_cos();
    let turn = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
    std::array::from_fn(|row| {
        let mut turned: [f32; 4] = std::array::from_fn(|column| (0..3).map(|k| turn[row][k] * rows[k][column]).sum());
        turned[3] = rows[row][3];
        turned
    })
}

impl MaterialPasses for Gen3Material {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.entry(entry, vertex).map(|plan| plan.pass.clone())
    }

    /// Asked without the vertex kind, so it holds for all of the entry's.
    fn facts(&self, entry: EntryName) -> EntryFacts {
        self.entries.iter().filter(|plan| plan.spec.entry == entry).map(|plan| plan.facts).reduce(join).unwrap_or(EntryFacts {
            sharing: Sharing::Stage,
            animates: false,
            variant: ViewVariant::default(),
            copies_frame: None,
            instanced: false,
        })
    }

    /// Every row's culling is the view's: the game culls by the method's mode
    /// and leaves Render Backfaces to the editor.
    fn culls_by_frame(&self, entry: EntryName) -> bool {
        self.entries.iter().any(|plan| plan.spec.entry == entry)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(plan) = self.drawn(entry, draw.pass) else { return };
        let Some(interface) = plan.pass.interface.as_deref() else { return };
        let moment = Moment::of(draw, plan.facts.sharing);

        for ((binding, slot), stand_in) in interface.textures.iter().zip(&plan.textures).zip(&plan.stand_ins) {
            let at = texture_index(binding);
            match slot {
                TextureSlotPlan::Own(texture) => out.texture(at, texture, binding.kind),
                TextureSlotPlan::Frames { images, animation } => {
                    let frame = self.animations.get(usize::from(*animation));
                    let image = frame.map_or(0, |frame| frame.frame(images.len(), moment.time, moment.owner, self.materials));
                    if let Some(texture) = images.get(image).or_else(|| images.first()) {
                        out.texture(at, texture, binding.kind);
                    }
                }
                TextureSlotPlan::Extern(role, sampler) => {
                    if *role == ExternTexture::VertexLight
                        && let Some(probe) = &plan.probe
                        && draw.pass.vertex.id() == plan.pass.vertex.id()
                        && draw.overrides.and_then(|overrides| overrides.role(*role, draw.instance)).is_none()
                    {
                        out.packed_probe(at, &probe.texture, &probe.vertex);
                        continue;
                    }
                    if let Some(texture) = self.answer(stand_in, *role, *sampler, draw) {
                        out.texture(at, &texture, binding.kind);
                    }
                }
            }
        }
        for (binding, data) in interface.buffers.iter().zip(&plan.storage) {
            out.storage(binding.binding, data);
        }
        if let Some(block) = interface.block(BlockLifetime::Material) {
            out.block(BlockLifetime::Material, block.size, &mut |bytes: &mut [u8]| {
                self.write_material(plan, block, &moment, bytes);
            });
        }
        if let Some(reference) = plan.stencil_reference {
            out.stencil_reference(reference);
        }
        match plan.blend_constant {
            BlendConstant::None => {}
            BlendConstant::Fixed(value) => out.blend_constant(value),
            BlendConstant::WithFog => out.blend_constant(blend_constant_in_view(plan.submit.blend, fog_is_on(draw)).map(f64::from)),
        }
    }

    fn draw_callback_is_noop(&self, entry: EntryName, pass: &PassRef) -> bool {
        // This callback only writes the Draw block of the selected plan.
        self.drawn(entry, pass)
            .and_then(|plan| plan.pass.interface.as_deref())
            .and_then(|interface| interface.block(BlockLifetime::Draw))
            .is_none()
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(plan) = self.drawn(entry, draw.pass) else { return };
        let Some(block) = plan.pass.interface.as_deref().and_then(|interface| interface.block(BlockLifetime::Draw)) else { return };
        let moves = |source: &ValueSource| !matches!(source, ValueSource::Animated { animations, .. } if animations.is_empty());
        let moment = Moment::of(draw, if plan.draw.iter().any(|(_, source)| moves(source)) { Sharing::Draw } else { Sharing::Stage });
        out.block(BlockLifetime::Draw, block.size, &mut |bytes: &mut [u8]| {
            let mut writer = UniformWriter::new(block, bytes);
            for (member, source) in &plan.draw {
                self.write(plan, &mut writer, member, source, &moment);
            }
        });
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        let pages = self.inputs.lightmap.as_deref().map_or(&[][..], |lightmap| lightmap.pages.as_slice());
        for plan in &self.entries {
            let Some(interface) = plan.pass.interface.as_deref() else { continue };
            for ((binding, slot), stand_in) in interface.textures.iter().zip(&plan.textures).zip(&plan.stand_ins) {
                match slot {
                    TextureSlotPlan::Own(texture) => visit(texture, binding.kind),
                    TextureSlotPlan::Frames { images, .. } => images.iter().for_each(|image| visit(image, binding.kind)),
                    TextureSlotPlan::Extern(role, _) => {
                        if *role == ExternTexture::VertexLight && let Some(probe) = &plan.probe {
                            visit(&probe.texture, binding.kind);
                            continue;
                        }
                        for (_, texture) in pages.iter().flatten().filter(|(known, _)| known == role) {
                            visit(texture, binding.kind);
                        }
                        if let Some(picture) = &stand_in.picture {
                            visit(picture, binding.kind);
                        }
                    }
                }
            }
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for plan in &self.entries {
            visit(plan.spec.entry, plan.spec.vertex, &plan.pass);
        }
    }

    fn sort(&self) -> MaterialSort {
        self.sort
    }
}

impl Gen3Material {
    /// The kept bytes, and over them what moves. The writer clears the block, so
    /// the moving members go first; their place in the kept bytes is 0.
    fn write_material(&self, plan: &EntryPlan, block: &UniformBlock, moment: &Moment<'_>, bytes: &mut [u8]) {
        if plan.animated.is_empty() {
            bytes.copy_from_slice(&plan.fixed);
            return;
        }
        let mut writer = UniformWriter::new(block, bytes);
        for (member, source) in &plan.animated {
            self.write(plan, &mut writer, member, source, moment);
        }
        for (byte, fixed) in bytes.iter_mut().zip(&plan.fixed) {
            *byte |= *fixed;
        }
    }
}

/// Facts that hold for both. The vertex kinds of one entry read the same row of
/// the view.
fn join(one: EntryFacts, other: EntryFacts) -> EntryFacts {
    EntryFacts { sharing: one.sharing.max(other.sharing), animates: one.animates || other.animates, ..one }
}
