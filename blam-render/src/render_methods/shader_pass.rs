//! One shader drawn on a mesh or a quad: an engine shader, a technique of a
//! Halo 4 material shader, or our own WGSL.
//!
//! A [`ShaderPass`] is put together by the names the shader itself uses and
//! turned into offsets and numbers once, in [`ShaderPass::build`]:
//!
//! ```ignore
//! ShaderPass::engine(cx, engine_shaders::REACH_SHADOW_APPLY, 0)?
//!     .entry(APPLY)
//!     .layout(position_layout().id())
//!     .state(apply_state)
//!     .texture("depth_buffer", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
//!     .draw_values(&["Shadow_Projection"], Arc::new(move |draw, slots| slots.set(0, UniformValue::Matrix(&projection))))
//!     .build()?
//! ```

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::{
    BlockLifetime, STORAGE_GROUP, StorageBinding, TEXTURE_GROUP, TextureBinding, TextureKind, UNIFORM_GROUP, UniformBlock, UniformMember, ValueType,
    WgpuInterface, texture_binding, texture_binding_name,
};
use blam_shade::shader_library::engine_shaders::{EngineShaderId, EngineVertex};
use blam_shade::shader_library::{Halo1Vertex, PassRequest, ShaderFaultKind, ShaderSession, TranslatedPass, VertexType};
use blam_shade::stage::{ShaderId, ShaderStage, StageSource};
use blam_shade::uniform_writer::{UniformValue, UniformWriter};

use crate::cache::texture_table::TextureTable;
use crate::main::load_pool::RequestSink;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexLayout, screen_quad_layout};
use crate::render::render_stages::OverrideValue;
use crate::render_methods::material_build::{MaterialBuild, PassStore, fault_text, request_ahead, shared_samplers};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing, StorageData, VertexKind,
    ViewVariant, next_revision,
};

/// The entry a pass is listed under that was given no name of its own.
const ANY_ENTRY: EntryName = EntryName("shader_pass");

type WriteDraw = Arc<dyn Fn(&DrawContext<'_>, &mut DrawSlots<'_>) + Send + Sync>;

/// One shader and what it reads, as a material with one pass.
pub struct ShaderPass {
    revision: u64,
    /// `None`: it draws for whatever entry a stage asks.
    entry: Option<EntryName>,
    sort: MaterialSort,
    draw: Option<DrawValues>,
    /// What was asked for, until [`Self::build`].
    recipe: Option<Recipe>,
    /// What [`Self::build`] made of it. Without it there is no pass.
    made: Option<Made>,
}

struct DrawValues {
    names: &'static [&'static str],
    write: WriteDraw,
}

struct Recipe {
    source: Source,
    layout: Option<VertexLayoutId>,
    state: PassState,
    values: Vec<(&'static str, OverrideValue)>,
    textures: Vec<(&'static str, MaterialTexture)>,
    storage: Vec<(&'static str, StorageData)>,
}

enum Source {
    Translated(Box<Translation>),
    Linked(Box<Linked>),
    Wgsl { vertex: Arc<ShaderStage>, fragment: Option<Arc<ShaderStage>>, textures: &'static [TextureKind] },
}

struct Translation {
    /// For errors: the file and the entry.
    what: String,
    request: PassRequest,
    asked: Asked,
    /// `None`: our triangle over the target.
    vertex: Option<VertexType>,
    shaders: ShaderSession,
    passes: PassStore,
    sink: RequestSink,
}

/// Stages the feature linked itself.
struct Linked {
    /// For errors: the kit's file.
    what: String,
    pass: Arc<TranslatedPass>,
    passes: PassStore,
    sink: RequestSink,
}

enum Asked {
    Pass(Arc<TranslatedPass>),
    /// It can only be linked once the samplers of its textures are known.
    TooManySamplers(Arc<WgpuInterface>),
}

/// Ready to bind: no name is looked up after this.
struct Made {
    pass: PassRef,
    vertex: VertexKind,
    /// Names, blocks and bindings; for our own WGSL read from its text, as its
    /// [`Pass::interface`] is `None`.
    interface: Arc<WgpuInterface>,
    /// What to ask the shader library again after an edit of the source.
    request: Option<PassRequest>,
    values: Box<[(BlockLifetime, UniformMember, OverrideValue)]>,
    textures: Box<[BoundTexture]>,
    storage: Box<[(u32, StorageData)]>,
    /// In the order of [`DrawValues::names`].
    slots: Box<[Slot]>,
}

struct BoundTexture {
    index: u32,
    kind: TextureKind,
    texture: MaterialTexture,
}

enum Slot {
    Member(BlockLifetime, UniformMember),
    Texture(u32),
}

impl ShaderPass {
    pub fn engine(cx: &MaterialBuild<'_>, shader: EngineShaderId, case: u16) -> Result<Self, String> {
        let row = shader.row();
        let vertex = match &row.vertex {
            EngineVertex::Screen => None,
            EngineVertex::Own { vertex, .. } => Some(*vertex),
        };
        Self::translated(cx, format!("{} {}", row.file, row.pixel_entry), PassRequest::Engine { shader, case }, vertex)
    }

    /// A technique of a Halo 4 or Halo 2 Anniversary material shader, for a
    /// pass that sets its samplers itself: their level of detail has no bias.
    pub fn technique(cx: &MaterialBuild<'_>, shader: &str, technique: &str, vertex: VertexType) -> Result<Self, String> {
        let request = PassRequest::Technique {
            shader: shader.to_owned(),
            technique: technique.to_owned(),
            vertex,
            vertex_from: None,
            lod_bias: false,
            shared_samplers: None,
        };
        Self::translated(cx, format!("{shader} {technique}"), request, Some(vertex))
    }

    /// A Halo CE pass: `entry` of the kit's pixel shader `file` behind its vertex
    /// shader `vertex` (`screen.vsh`). The vertex registers are the member
    /// [`VERTEX_BANK`](blam_shade::link_dx9::VERTEX_BANK), the pixel registers
    /// `c`, both in rows from register 0, but for `convolution.vsh`,
    /// `lens_flare.vsh` and `screen.vsh`, whose bank has only the rows they
    /// read; the textures `s0` and on. Every such
    /// pass gives its [`Self::layout`].
    pub fn halo1(cx: &MaterialBuild<'_>, vertex: &str, file: &str, entry: &str) -> Result<Self, String> {
        let request =
            PassRequest::Halo1 { vertex: Halo1Vertex::Kit(vertex.to_owned()), file: file.to_owned(), entry: entry.to_owned(), alpha_reference: None };
        Self::translated(cx, format!("{file} {entry}"), request, None)
    }

    fn translated(cx: &MaterialBuild<'_>, what: String, request: PassRequest, vertex: Option<VertexType>) -> Result<Self, String> {
        let asked = match cx.shaders.pass(&request) {
            Ok(pass) => Asked::Pass(pass),
            Err(fault) => match (&fault.why, &request) {
                (ShaderFaultKind::TooManySamplers { interface }, PassRequest::Technique { .. }) => Asked::TooManySamplers(interface.clone()),
                _ => return Err(fault_text(&fault)),
            },
        };
        let translation = Translation { what, request, asked, vertex, shaders: cx.shaders.clone(), passes: cx.passes.clone(), sink: cx.sink.clone() };
        Ok(Self::open(Source::Translated(Box::new(translation))))
    }

    /// Two stages of a kit that the feature linked itself: Halo 2's shadow
    /// passes, whose vertices have to land where the surface's own stage puts
    /// them. `what` names the kit's file in errors.
    pub(crate) fn linked(cx: &MaterialBuild<'_>, what: String, pass: Arc<TranslatedPass>) -> Self {
        Self::open(Source::Linked(Box::new(Linked { what, pass, passes: cx.passes.clone(), sink: cx.sink.clone() })))
    }

    /// Our own WGSL: [`DRAW_WGSL`](blam_shade::engine_constants::DRAW_WGSL) and
    /// the stage's text. `textures`: their kinds in binding order. Members,
    /// textures and buffers are named as the text names them; the name of a
    /// uniform variable stands for its whole block, in rows.
    pub fn wgsl(vertex: Arc<ShaderStage>, fragment: Option<Arc<ShaderStage>>, textures: &'static [TextureKind]) -> Self {
        Self::open(Source::Wgsl { vertex, fragment, textures })
    }

    fn open(source: Source) -> Self {
        let recipe = Recipe { source, layout: None, state: PassState::opaque(), values: Vec::new(), textures: Vec::new(), storage: Vec::new() };
        Self { revision: next_revision(), entry: None, sort: MaterialSort::default(), draw: None, recipe: Some(recipe), made: None }
    }

    fn with(mut self, change: impl FnOnce(&mut Recipe)) -> Self {
        if let Some(recipe) = &mut self.recipe {
            change(recipe);
        }
        self
    }

    /// The one entry it draws for. Without a name it draws for every entry a
    /// stage asks.
    pub fn entry(mut self, entry: EntryName) -> Self {
        self.entry = Some(entry);
        self
    }

    /// The layout of the meshes it is drawn on. Our own WGSL has the plain one
    /// if none is given, a pass over the screen the screen quad's.
    pub fn layout(self, layout: VertexLayoutId) -> Self {
        self.with(|recipe| recipe.layout = Some(layout))
    }

    /// [`PassState::opaque`] if none is given.
    pub fn state(self, state: PassState) -> Self {
        self.with(|recipe| recipe.state = state)
    }

    pub fn sort(mut self, sort: MaterialSort) -> Self {
        self.sort = sort;
        self
    }

    /// A member by the shader's name; an unknown name is an error of
    /// [`Self::build`], not silence. A member nobody sets reads 0.
    pub fn value(self, name: &'static str, value: UniformValue<'_>) -> Self {
        let value = match value {
            UniformValue::Float(value) => OverrideValue::Float(value),
            UniformValue::Vec4(value) => OverrideValue::Vec4(value),
            UniformValue::Rows(rows) => OverrideValue::Rows(rows.into()),
            UniformValue::Int(value) => OverrideValue::Int(value),
            UniformValue::Bool(value) => OverrideValue::Bool(value),
            UniformValue::Matrix(matrix) => OverrideValue::Matrix(*matrix),
        };
        self.with(|recipe| recipe.values.push((name, value)))
    }

    /// A texture by the shader's name, with or without the prefix the
    /// translator's sources give it (`GlobalTexture_`, `LocalTexture_`). One
    /// that nobody sets is white, until a stage's overrides name it.
    pub fn texture(self, name: &'static str, texture: MaterialTexture) -> Self {
        self.with(|recipe| recipe.textures.push((name, texture)))
    }

    /// A read-only buffer by the shader's name. Every buffer the shader
    /// declares needs one.
    pub fn storage(self, name: &'static str, data: StorageData) -> Self {
        self.with(|recipe| recipe.storage.push((name, data)))
    }

    /// What changes from draw to draw or frame to frame: members and textures
    /// by name. `write` is called with one slot for each name, in their order.
    /// It may be asked more than once for one draw, once for each block it
    /// writes to, and gives the same answer each time.
    ///
    /// Its textures are not known before a draw. One of the frame's targets is
    /// therefore given with [`Self::texture`] too, so that the frame knows the
    /// pass reads it.
    pub fn draw_values(mut self, names: &'static [&'static str], write: WriteDraw) -> Self {
        self.draw = Some(DrawValues { names, write });
        self
    }

    pub fn build(mut self) -> Result<Arc<Self>, String> {
        if let Some(recipe) = self.recipe.take() {
            let names = self.draw.as_ref().map_or(&[][..], |draw| draw.names);
            let (made, sink) = recipe.make(names)?;
            self.made = Some(made);
            if let Some(sink) = sink {
                request_ahead(&sink, &self);
            }
        }
        Ok(Arc::new(self))
    }

    /// Its blocks, textures and buffers by name.
    pub(crate) fn interface(&self) -> Option<&Arc<WgpuInterface>> {
        self.made.as_ref().map(|made| &made.interface)
    }

    /// Whether its shader's source gives other stages now. A source that no
    /// longer translates does not count: the pass goes on with what it has.
    pub(crate) fn outdated(&self, shaders: &ShaderSession) -> bool {
        let Some(made) = &self.made else { return false };
        let Some(Ok(now)) = made.request.as_ref().map(|request| shaders.pass(request)) else { return false };
        let id = |stage: &Option<Arc<ShaderStage>>| stage.as_ref().map(|stage| stage.id());
        now.vertex.id() != made.pass.vertex.id() || id(&now.fragment) != id(&made.pass.fragment)
    }

    fn drawn(&self, entry: EntryName) -> Option<&Made> {
        self.made.as_ref().filter(|_| self.entry.is_none_or(|own| own == entry))
    }

    /// The draw's values if `made` has a slot that `wanted` names.
    fn moving(&self, made: &Made, wanted: impl Fn(&Slot) -> bool) -> Option<&DrawValues> {
        self.draw.as_ref().filter(|_| made.slots.iter().any(wanted))
    }
}

impl Recipe {
    fn make(self, draw_names: &[&str]) -> Result<(Made, Option<RequestSink>), String> {
        let Recipe { source, layout, state, values, textures, storage } = self;
        let (what, pass, vertex, interface, request, sink) = match source {
            Source::Translated(translation) => {
                let Translation { what, mut request, asked, vertex, shaders, passes, sink } = *translation;
                let translated = match asked {
                    Asked::Pass(pass) => pass,
                    Asked::TooManySamplers(interface) => {
                        if let PassRequest::Technique { shared_samplers: slots, .. } = &mut request {
                            *slots = shared_samplers(&interface, &sampler_states(&interface, &textures));
                        }
                        shaders.pass(&request).map_err(|fault| fault_text(&fault))?
                    }
                };
                let layout = match (layout, vertex) {
                    (Some(layout), _) => layout,
                    (None, None) => screen_quad_layout().id(),
                    (None, Some(_)) => return Err(format!("{what}: no vertex layout was given")),
                };
                let kind = vertex.map_or(VertexKind::World, vertex_kind);
                let object = match kind {
                    VertexKind::Skinned | VertexKind::SkinnedBlendshaped => ObjectRows::Skinned,
                    VertexKind::World | VertexKind::Rigid => ObjectRows::Rigid,
                };
                let pass = passes.pass(&translated, layout, state, object);
                (what, pass, kind, translated.interface.clone(), Some(request), Some(sink))
            }
            Source::Linked(linked) => {
                let Linked { what, pass: linked, passes, sink } = *linked;
                let layout = layout.ok_or_else(|| format!("{what}: no vertex layout was given"))?;
                let pass = passes.pass(&linked, layout, state, ObjectRows::None);
                (what, pass, VertexKind::World, linked.interface.clone(), None, Some(sink))
            }
            Source::Wgsl { vertex, fragment, textures } => {
                let what = fragment.as_ref().unwrap_or(&vertex).label().to_owned();
                let interface = wgsl_interface(&vertex, fragment.as_ref(), textures).map_err(|why| format!("{what}: {why}"))?;
                let layout = layout.unwrap_or_else(|| VertexLayout::plain().id());
                let rows = PassRows { family: ConstantFamily::Plain, object: ObjectRows::None };
                let pass = Arc::new(Pass { vertex, fragment, layout, interface: None, state, rows });
                (what, pass, VertexKind::World, Arc::new(interface), None, None)
            }
        };

        if !interface.written.is_empty() {
            return Err(format!("{what}: it writes a buffer, which only a hook can give it"));
        }

        let values = values
            .into_iter()
            .map(|(name, value)| own_member(&interface, name).map(|(lifetime, member)| (lifetime, member.clone(), value)))
            .collect::<Result<_, _>>()
            .map_err(|why| format!("{what}: {why}"))?;
        if let Some((name, _)) = textures.iter().find(|(name, _)| named_texture(&interface, name).is_none()) {
            return Err(format!("{what}: no texture {name}"));
        }
        if let Some((name, _)) = storage.iter().find(|(name, _)| !interface.buffers.iter().any(|buffer| buffer.name == *name)) {
            return Err(format!("{what}: no buffer {name}"));
        }
        let storage = interface
            .buffers
            .iter()
            .map(|buffer| match storage.iter().rev().find(|(name, _)| buffer.name == *name) {
                Some((_, data)) => Ok((buffer.binding, data.clone())),
                None => Err(format!("{what}: nothing was given for the buffer {}", buffer.name)),
            })
            .collect::<Result<_, _>>()?;
        let slots = draw_names
            .iter()
            .map(|name| match named_texture(&interface, name) {
                Some(binding) => Ok(Slot::Texture(texture_index(binding))),
                None => own_member(&interface, name).map(|(lifetime, member)| Slot::Member(lifetime, member.clone())),
            })
            .collect::<Result<_, _>>()
            .map_err(|why| format!("{what}: {why}"))?;
        let textures = bound_textures(&interface, &textures);
        Ok((Made { pass, vertex, interface, request, values, textures, storage, slots }, sink))
    }
}

impl Made {
    /// The whole of one block: what is fixed, then what `draw` gives.
    fn write(&self, lifetime: BlockLifetime, draw: Option<(&DrawValues, &DrawContext<'_>)>, bytes: &mut [u8]) {
        let Some(block) = self.interface.block(lifetime) else { return };
        let mut writer = UniformWriter::new(block, bytes);
        for (at, member, value) in &self.values {
            if *at == lifetime {
                writer.write(member, value.as_uniform());
            }
        }
        if let Some((values, draw)) = draw {
            (values.write)(draw, &mut DrawSlots { slots: &self.slots, block: Some((lifetime, writer)), textures: None });
        }
    }
}

/// Where [`ShaderPass::draw_values`] writes: slot `n` is the `n`th name.
pub struct DrawSlots<'a> {
    slots: &'a [Slot],
    /// The block being written; what belongs to another one is asked again when
    /// that is written.
    block: Option<(BlockLifetime, UniformWriter<'a>)>,
    textures: Option<&'a mut Vec<(u32, MaterialTexture)>>,
}

impl DrawSlots<'_> {
    pub fn set(&mut self, slot: usize, value: UniformValue<'_>) {
        debug_assert!(matches!(self.slots.get(slot), Some(Slot::Member(..))), "slot {slot} is no member");
        if let (Some(Slot::Member(lifetime, member)), Some((block, writer))) = (self.slots.get(slot), &mut self.block)
            && lifetime == block
        {
            writer.write(member, value);
        }
    }

    pub fn texture(&mut self, slot: usize, texture: MaterialTexture) {
        debug_assert!(matches!(self.slots.get(slot), Some(Slot::Texture(_))), "slot {slot} is no texture");
        if let (Some(Slot::Texture(index)), Some(textures)) = (self.slots.get(slot), &mut self.textures) {
            textures.push((*index, texture));
        }
    }
}

impl MaterialPasses for ShaderPass {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        self.drawn(entry).map(|made| made.pass.clone())
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        let moves_binding = |slot: &Slot| matches!(slot, Slot::Texture(_) | Slot::Member(BlockLifetime::Material, _));
        let moves_block = |slot: &Slot| matches!(slot, Slot::Member(BlockLifetime::Material, _));
        let made = self.drawn(entry);
        EntryFacts {
            sharing: if made.is_some_and(|made| self.moving(made, moves_binding).is_some()) { Sharing::Draw } else { Sharing::Stage },
            animates: made.is_some_and(|made| self.moving(made, moves_block).is_some()),
            variant: ViewVariant::default(),
            copies_frame: None,
            instanced: self.draw.is_none() && made.is_some_and(|made| made.pass.interface.is_none()),
        }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(made) = self.drawn(entry) else { return };
        let mut moving = Vec::new();
        if let Some(values) = self.moving(made, |slot| matches!(slot, Slot::Texture(_))) {
            (values.write)(draw, &mut DrawSlots { slots: &made.slots, block: None, textures: Some(&mut moving) });
        }
        for bound in &made.textures {
            let texture = moving.iter().rev().find(|(index, _)| *index == bound.index).map_or(&bound.texture, |(_, texture)| texture);
            out.texture(bound.index, texture, bound.kind);
        }
        for (index, data) in &made.storage {
            out.storage(*index, data);
        }
        if let Some(block) = made.interface.block(BlockLifetime::Material) {
            let values = self.moving(made, |slot| matches!(slot, Slot::Member(BlockLifetime::Material, _)));
            out.block(BlockLifetime::Material, block.size, &mut |bytes: &mut [u8]| {
                made.write(BlockLifetime::Material, values.map(|values| (values, draw)), bytes);
            });
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(made) = self.drawn(entry) else { return };
        if let Some(block) = made.interface.block(BlockLifetime::Draw) {
            let values = self.moving(made, |slot| matches!(slot, Slot::Member(BlockLifetime::Draw, _)));
            out.block(BlockLifetime::Draw, block.size, &mut |bytes: &mut [u8]| {
                made.write(BlockLifetime::Draw, values.map(|values| (values, draw)), bytes);
            });
        }
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for bound in self.made.iter().flat_map(|made| &made.textures) {
            visit(&bound.texture, bound.kind);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        if let Some(made) = &self.made {
            visit(self.entry.unwrap_or(ANY_ENTRY), made.vertex, &made.pass);
        }
    }

    fn sort(&self) -> MaterialSort {
        self.sort
    }
}

fn vertex_kind(vertex: VertexType) -> VertexKind {
    match vertex {
        VertexType::Skinned | VertexType::ObjectImposter => VertexKind::Skinned,
        VertexType::Rigid | VertexType::FlatRigid => VertexKind::Rigid,
        VertexType::World
        | VertexType::FlatWorld
        | VertexType::ChudSimple
        | VertexType::ChudFancy
        | VertexType::TinyPosition
        | VertexType::Decorator
        | VertexType::Screen
        | VertexType::PatchyFog
        | VertexType::Ripple
        | VertexType::InstanceImposter
        | VertexType::Particle
        | VertexType::ParticleModel
        | VertexType::LightVolume
        | VertexType::Beam
        | VertexType::Contrail
        | VertexType::Transparent
        | VertexType::Water => VertexKind::World,
    }
}

/// Texture `i` stands at binding `texture_binding(i)`.
pub(crate) fn texture_index(binding: &TextureBinding) -> u32 {
    binding.binding / texture_binding(1)
}

/// A texture by the shader's name, with or without its declaration's prefix.
pub(crate) fn named_texture<'a>(interface: &'a WgpuInterface, name: &str) -> Option<&'a TextureBinding> {
    interface.textures.iter().find(|binding| binding.name == name || texture_binding_name(&binding.name).1 == name)
}

/// A member of the blocks a material writes. The rows of the view and of the
/// object are the engine's, and nobody else's value ever reaches them.
fn own_member<'a>(interface: &'a WgpuInterface, name: &str) -> Result<(BlockLifetime, &'a UniformMember), String> {
    match interface.members().find(|(_, member)| member.name == name) {
        Some((lifetime @ (BlockLifetime::Material | BlockLifetime::Draw), member)) => Ok((lifetime, member)),
        Some((BlockLifetime::View, _)) => Err(format!("{name} is one of the view's values")),
        Some((BlockLifetime::Object, _)) => Err(format!("{name} is one of the object's values")),
        None => Err(format!("no member {name}")),
    }
}

/// The bytes a member takes in its block.
pub(crate) fn member_range(member: &UniformMember) -> Range<usize> {
    let one = match member.ty {
        ValueType::Float | ValueType::Int | ValueType::UInt => 4,
        ValueType::Vec2 | ValueType::IVec2 | ValueType::UVec2 => 8,
        ValueType::Vec3 | ValueType::IVec3 | ValueType::UVec3 => 12,
        ValueType::Vec4 | ValueType::IVec4 | ValueType::UVec4 => 16,
        // 16 bytes a column.
        ValueType::Mat3 => 48,
        ValueType::Mat4 | ValueType::Mat4x3 => 64,
    };
    let start = member.offset as usize;
    let bytes = if member.stride == 0 { one } else { member.stride as usize * member.count as usize };
    start..start + bytes
}

fn given<'a>(textures: &'a [(&'static str, MaterialTexture)], binding: &TextureBinding) -> Option<&'a MaterialTexture> {
    textures.iter().rev().find(|(name, _)| binding.name == *name || texture_binding_name(&binding.name).1 == *name).map(|(_, texture)| texture)
}

/// One state for each texture, to share samplers by. A texture nobody gave
/// takes the state of another one, so that it costs no slot.
fn sampler_states(interface: &WgpuInterface, textures: &[(&'static str, MaterialTexture)]) -> Vec<SamplerState> {
    let any = interface.textures.iter().find_map(|binding| given(textures, binding)).map_or_else(SamplerState::point_clamp, |texture| texture.sampler);
    interface.textures.iter().map(|binding| given(textures, binding).map_or(any, |texture| texture.sampler)).collect()
}

/// What each texture of the pass binds until a draw says otherwise. Textures
/// that share a sampler slot take the sampler of the first one that was given.
fn bound_textures(interface: &WgpuInterface, textures: &[(&'static str, MaterialTexture)]) -> Box<[BoundTexture]> {
    interface
        .textures
        .iter()
        .map(|binding| {
            let mut slot = interface.textures.iter().filter(|other| other.sampler_slot == binding.sampler_slot);
            let sampler = slot.find_map(|other| given(textures, other)).map_or_else(SamplerState::point_clamp, |texture| texture.sampler);
            let texture = match given(textures, binding) {
                Some(texture) => MaterialTexture { sampler, ..texture.clone() },
                None => TextureTable::constant(binding.kind, [255; 4], sampler),
            };
            BoundTexture { index: texture_index(binding), kind: binding.kind, texture }
        })
        .collect()
}

/// The names in the text of a hand-written stage.
#[derive(Default)]
struct WgslNames {
    /// By binding in the uniform group, which is the lifetime.
    blocks: [Option<UniformBlock>; 4],
    /// (binding, name).
    textures: Vec<(u32, String)>,
    buffers: Vec<StorageBinding>,
}

/// Both stages of a hand-written pass as one interface.
fn wgsl_interface(vertex: &Arc<ShaderStage>, fragment: Option<&Arc<ShaderStage>>, kinds: &[TextureKind]) -> Result<WgpuInterface, String> {
    let stages = std::iter::once(vertex).chain(fragment).map(|stage| wgsl_names(stage)).collect::<Result<Vec<_>, _>>()?;
    let mut interface = WgpuInterface::default();
    for names in &stages {
        for (block, own) in interface.blocks.iter_mut().zip(&names.blocks) {
            if block.is_none() {
                block.clone_from(own);
            }
        }
        for buffer in &names.buffers {
            if !interface.buffers.iter().any(|known| known.binding == buffer.binding) {
                interface.buffers.push(buffer.clone());
            }
        }
    }
    interface.textures = (0u32..)
        .zip(kinds)
        .map(|(i, &kind)| {
            let binding = texture_binding(i);
            let declared = stages.iter().flat_map(|names| &names.textures).find(|(at, _)| *at == binding);
            let name = declared.map_or_else(|| format!("texture {i}"), |(_, name)| name.clone());
            TextureBinding { name, kind, binding, sampler_slot: i }
        })
        .collect();
    Ok(interface)
}

/// The names of a stage's text, read once a text: many materials are made of
/// the same few hand-written stages.
fn wgsl_names(stage: &ShaderStage) -> Result<Arc<WgslNames>, String> {
    static READ: LazyLock<Mutex<HashMap<ShaderId, Arc<WgslNames>>>> = LazyLock::new(Mutex::default);
    if let Some(names) = READ.lock().unwrap_or_else(PoisonError::into_inner).get(&stage.id()) {
        return Ok(names.clone());
    }
    let StageSource::Wgsl(text) = stage.source() else { return Err("the stage is not WGSL".to_owned()) };
    let names = Arc::new(read_wgsl(text)?);
    READ.lock().unwrap_or_else(PoisonError::into_inner).insert(stage.id(), names.clone());
    Ok(names)
}

fn read_wgsl(text: &str) -> Result<WgslNames, String> {
    let module = naga::front::wgsl::parse_str(text).map_err(|error| error.emit_to_string(text))?;
    let mut names = WgslNames::default();
    for (_, variable) in module.global_variables.iter() {
        let (Some(at), Some(name)) = (&variable.binding, &variable.name) else { continue };
        let ty = &module.types[variable.ty].inner;
        match at.group {
            UNIFORM_GROUP => {
                if let Some(block) = names.blocks.get_mut(at.binding as usize) {
                    *block = Some(wgsl_block(&module, name, ty));
                }
            }
            TEXTURE_GROUP if matches!(ty, naga::TypeInner::Image { .. }) => names.textures.push((at.binding, name.clone())),
            STORAGE_GROUP => names.buffers.push(StorageBinding { name: name.clone(), binding: at.binding }),
            _ => {}
        }
    }
    Ok(names)
}

/// The members of a uniform variable, and last the variable itself as rows.
fn wgsl_block(module: &naga::Module, name: &str, ty: &naga::TypeInner) -> UniformBlock {
    let whole = |ty, stride, count| UniformMember { name: name.to_owned(), ty, offset: 0, stride, count };
    if let naga::TypeInner::Struct { members, span } = ty {
        let members = members.iter().filter_map(|member| {
            let (ty, stride, count) = wgsl_value(module, &module.types[member.ty].inner)?;
            Some(UniformMember { name: member.name.clone()?, ty, offset: member.offset, stride, count })
        });
        return UniformBlock { size: *span, members: members.chain([whole(ValueType::Vec4, 16, span / 16)]).collect() };
    }
    match wgsl_value(module, ty) {
        Some((ty, stride, count)) => {
            let member = whole(ty, stride, count);
            UniformBlock { size: member_range(&member).end as u32, members: vec![member] }
        }
        None => UniformBlock::default(),
    }
}

/// Type, array stride and length of a value as the writer of blocks knows
/// them. What it has no type for (a struct, an array of matrices) is rows.
fn wgsl_value(module: &naga::Module, ty: &naga::TypeInner) -> Option<(ValueType, u32, u32)> {
    use naga::{ArraySize, TypeInner, VectorSize};
    Some(match ty {
        TypeInner::Scalar(scalar) => (wgsl_vector(*scalar, None)?, 0, 1),
        TypeInner::Vector { size, scalar } => (wgsl_vector(*scalar, Some(*size))?, 0, 1),
        TypeInner::Matrix { columns: VectorSize::Quad, rows: VectorSize::Quad, .. } => (ValueType::Mat4, 0, 1),
        TypeInner::Matrix { columns: VectorSize::Quad, rows: VectorSize::Tri, .. } => (ValueType::Mat4x3, 0, 1),
        TypeInner::Matrix { columns: VectorSize::Tri, rows: VectorSize::Tri, .. } => (ValueType::Mat3, 0, 1),
        TypeInner::Array { base, size: ArraySize::Constant(count), stride } => match &module.types[*base].inner {
            TypeInner::Scalar(scalar) => (wgsl_vector(*scalar, None)?, *stride, count.get()),
            TypeInner::Vector { size, scalar } => (wgsl_vector(*scalar, Some(*size))?, *stride, count.get()),
            _ if stride.is_multiple_of(16) => (ValueType::Vec4, 16, stride / 16 * count.get()),
            _ => return None,
        },
        TypeInner::Struct { span, .. } if span.is_multiple_of(16) => (ValueType::Vec4, 16, span / 16),
        _ => return None,
    })
}

fn wgsl_vector(scalar: naga::Scalar, size: Option<naga::VectorSize>) -> Option<ValueType> {
    use naga::{ScalarKind, VectorSize};
    if scalar.width != 4 {
        return None;
    }
    Some(match (scalar.kind, size) {
        (ScalarKind::Float, None) => ValueType::Float,
        (ScalarKind::Float, Some(VectorSize::Bi)) => ValueType::Vec2,
        (ScalarKind::Float, Some(VectorSize::Tri)) => ValueType::Vec3,
        (ScalarKind::Float, Some(VectorSize::Quad)) => ValueType::Vec4,
        (ScalarKind::Sint, None) => ValueType::Int,
        (ScalarKind::Sint, Some(VectorSize::Bi)) => ValueType::IVec2,
        (ScalarKind::Sint, Some(VectorSize::Tri)) => ValueType::IVec3,
        (ScalarKind::Sint, Some(VectorSize::Quad)) => ValueType::IVec4,
        (ScalarKind::Uint, None) => ValueType::UInt,
        (ScalarKind::Uint, Some(VectorSize::Bi)) => ValueType::UVec2,
        (ScalarKind::Uint, Some(VectorSize::Tri)) => ValueType::UVec3,
        (ScalarKind::Uint, Some(VectorSize::Quad)) => ValueType::UVec4,
        (ScalarKind::Bool | ScalarKind::AbstractInt | ScalarKind::AbstractFloat, _) => return None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use blam_shade::engine_constants::DRAW_WGSL;

    const VERTEX: &str = r"
@vertex fn vs(@location(0) p: vec3<f32>, @builtin(instance_index) at: u32) -> @builtin(position) vec4<f32> {
    return view.view_projection * vec4<f32>(world_position(instances[at], p), 1.0);
}
";

    /// Offsets by WGSL's rules: `look` tint 0, lamps 16, gain 64, steps 68,
    /// turn 80, 144 bytes; `shown` place 0, fade 16, 32 bytes.
    const FRAGMENT: &str = r"
struct Look { tint: vec4<f32>, lamps: array<vec4<f32>, 3>, gain: f32, steps: i32, turn: mat4x4<f32> };
struct Shown { place: vec4<f32>, fade: f32 };
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var picture_sampler: sampler;
@group(1) @binding(2) var depth_buffer: texture_2d<f32>;
@group(2) @binding(0) var<storage, read> weights: array<vec4<f32>>;
@group(3) @binding(1) var<uniform> look: Look;
@group(3) @binding(3) var<uniform> shown: Shown;
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let depth = textureLoad(depth_buffer, vec2<i32>(at.xy), 0).x;
    let color = textureSample(picture, picture_sampler, at.xy * shown.place.xy) * look.tint + look.lamps[1] + weights[0];
    return look.turn * color * shown.fade * look.gain * depth * f32(look.steps);
}
";

    /// Our own WGSL with every kind of binding, for the wrapper's tests too.
    pub(crate) fn own_pass() -> ShaderPass {
        let vertex = ShaderStage::wgsl("test", format!("{DRAW_WGSL}{VERTEX}"), "vs");
        ShaderPass::wgsl(vertex, Some(ShaderStage::wgsl("test", FRAGMENT, "fs")), &[TextureKind::D2, TextureKind::D2])
            .storage("weights", StorageData::new(Arc::from([0u8; 16].as_slice())))
    }

    fn float(bytes: &[u8], at: usize) -> f32 {
        bytes[at..at + 4].try_into().map(f32::from_ne_bytes).expect("four bytes")
    }

    #[test]
    fn values_land_where_the_text_declares_them() {
        let turn: [f32; 16] = std::array::from_fn(|i| i as f32);
        let pass = own_pass()
            .value("tint", UniformValue::Vec4([1.0, 2.0, 3.0, 4.0]))
            .value("lamps", UniformValue::Rows(&[[5.0; 4], [6.0; 4]]))
            .value("turn", UniformValue::Matrix(&turn))
            .value("fade", UniformValue::Float(0.25))
            .build()
            .expect("every name is known");
        let made = pass.made.as_ref().expect("it was built");
        let mut look = vec![9u8; 144];
        made.write(BlockLifetime::Material, None, &mut look);
        assert_eq!([float(&look, 0), float(&look, 12), float(&look, 16), float(&look, 32)], [1.0, 4.0, 5.0, 6.0]);
        assert_eq!([float(&look, 48), float(&look, 64)], [0.0, 0.0], "what nobody sets reads 0");
        assert_eq!([float(&look, 84), float(&look, 140)], [1.0, 15.0]);
        let mut shown = vec![9u8; 32];
        made.write(BlockLifetime::Draw, None, &mut shown);
        assert_eq!([float(&shown, 0), float(&shown, 16)], [0.0, 0.25]);

        let whole = own_pass().value("shown", UniformValue::Rows(&[[1.0; 4], [2.0; 4]])).build().expect("a block by its variable");
        whole.made.as_ref().expect("it was built").write(BlockLifetime::Draw, None, &mut shown);
        assert_eq!([float(&shown, 0), float(&shown, 16)], [1.0, 2.0]);
    }

    /// A name nobody declares would draw a wrong picture without a word.
    #[test]
    fn an_unknown_name_is_an_error_of_build() {
        let nothing: WriteDraw = Arc::new(|_, _| {});
        let picture = TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::wrap());
        let data = StorageData::new(Arc::from([0u8; 16].as_slice()));
        for (name, pass) in [
            ("tin", own_pass().value("tin", UniformValue::Float(1.0))),
            ("pictures", own_pass().texture("pictures", picture)),
            ("weight", own_pass().storage("weight", data)),
            ("faded", own_pass().draw_values(&["fade", "faded"], nothing)),
            // The executor writes it, for all passes at once.
            ("view_projection", own_pass().value("view_projection", UniformValue::Matrix(&[0.0; 16]))),
        ] {
            let why = pass.build().err().unwrap_or_default();
            assert!(why.contains(name), "{name}: {why:?}");
        }
    }

    /// Slot `n` is the `n`th name, whichever block or texture it names.
    #[test]
    fn slots_are_the_names_in_order() {
        let picture = TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::wrap());
        let pass = own_pass().draw_values(&["fade", "depth_buffer", "gain"], Arc::new(|_, _| {})).build().expect("every name is known");
        let made = pass.made.as_ref().expect("it was built");
        let mut room = vec![0u8; 32];
        let block = made.interface.block(BlockLifetime::Draw).expect("the text has a draw block");
        let mut slots = DrawSlots { slots: &made.slots, block: Some((BlockLifetime::Draw, UniformWriter::new(block, &mut room))), textures: None };
        slots.set(0, UniformValue::Float(0.5));
        // Another block's member, and a texture: not while this block is written.
        slots.set(2, UniformValue::Float(7.0));
        slots.texture(1, picture.clone());
        assert_eq!(float(&room, 16), 0.5);
        assert!(room[..16].iter().chain(&room[20..]).all(|&byte| byte == 0));

        let mut bound = Vec::new();
        DrawSlots { slots: &made.slots, block: None, textures: Some(&mut bound) }.texture(1, picture);
        assert_eq!(bound.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [1]);
    }

    /// Values of the Draw block leave the bindings of a whole run the same; a
    /// texture or a member of the Material block does not.
    #[test]
    fn only_what_is_bound_anew_ends_the_sharing() {
        let entry = EntryName("own");
        let facts = |names| own_pass().entry(entry).draw_values(names, Arc::new(|_, _| {})).build().expect("every name is known").facts(entry);
        assert_eq!((facts(&["fade"]).sharing, facts(&["fade"]).animates), (Sharing::Stage, false));
        assert_eq!((facts(&["gain"]).sharing, facts(&["gain"]).animates), (Sharing::Draw, true));
        assert_eq!((facts(&["picture"]).sharing, facts(&["picture"]).animates), (Sharing::Draw, false));
        assert!(!facts(&["fade"]).instanced);

        let still = own_pass().entry(entry).build().expect("nothing is missing");
        assert!(still.facts(entry).instanced);
        assert!(still.pass(entry, VertexKind::Skinned).is_some());
        assert!(still.pass(EntryName("other"), VertexKind::World).is_none());
        let mut kinds = Vec::new();
        still.images(&mut |_, kind| kinds.push(kind));
        assert_eq!(kinds, [TextureKind::D2; 2], "what nobody sets is white, and there");
    }
}
