//! A material that answers for another one: other entry names, another state,
//! another place in the order, some values and textures of its own.
//!
//! Every question it has no answer of its own to goes to the inner material,
//! asked with the entry's inner name. So how far a draw's bindings are the same
//! ([`EntryFacts::sharing`]), where it sorts and what it preloads hold through
//! any number of wrappers.

use std::any::Any;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::{BlockLifetime, TextureKind, WgpuInterface};
use blam_shade::uniform_writer::UniformWriter;
use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer_dynamic_buffer::{BindingWriter, Bindings};
use crate::rasterizer::rasterizer_states::PassState;
use crate::render::render_mesh::SortPlane;
use crate::render::render_stages::{DrawOverrides, TargetRef, TextureSlot};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, Pass, PassRef, Sharing, VertexKind, ViewVariant, next_revision,
};
use crate::render_methods::shader_pass::{ShaderPass, member_range, named_texture, texture_index};

/// Another material with some answers changed. Everything it does not name goes
/// to the inner one, asked with the mapped entry.
///
/// Made with [`Self::new`], its fields set, then [`Self::build`].
pub struct Dressed {
    pub inner: Arc<dyn MaterialPasses>,
    /// (asked, inner's). Entries not listed: [`EntryRest`].
    pub entries: Box<[(EntryName, EntryName)]>,
    pub rest: EntryRest,
    /// The state of a pass by the asked entry and the inner material's state.
    pub state: Option<fn(EntryName, PassState) -> PassState>,
    pub sort: Option<MaterialSort>,
    /// Values and textures by name over what the inner one binds, turned into
    /// offsets when the `Dressed` is made. A name the pass lacks is ignored,
    /// and so is a value of the view or the object, which no material writes.
    /// What a stage lays over a draw goes before these.
    pub overrides: Option<Arc<DrawOverrides>>,
    pub(crate) revision: u64,
    pub(crate) made: Box<[DressedPass]>,
}

/// What an entry that [`Dressed::entries`] does not list draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryRest {
    /// What the inner material draws for it.
    PassOn,
    Nothing,
}

/// One answer of [`MaterialPasses::pass`], worked out ahead.
pub(crate) struct DressedPass {
    /// The asked name.
    entry: EntryName,
    vertex: VertexKind,
    pass: PassRef,
    original: PassRef,
    patches: Patches,
}

/// [`Dressed::overrides`] at the offsets and numbers of one pass; what holds
/// for one instance comes after what holds for all.
#[derive(Clone, Default)]
struct Patches {
    values: Vec<ValuePatch>,
    textures: Vec<TexturePatch>,
}

#[derive(Clone)]
struct ValuePatch {
    instance: Option<u32>,
    block: BlockLifetime,
    at: Range<usize>,
    bytes: Box<[u8]>,
}

#[derive(Clone)]
struct TexturePatch {
    instance: Option<u32>,
    index: u32,
    /// `None`: as the inner material binds it.
    kind: Option<TextureKind>,
    texture: MaterialTexture,
}

impl Dressed {
    /// `inner` unchanged under a revision of its own.
    pub fn new(inner: Arc<dyn MaterialPasses>) -> Self {
        Self {
            inner,
            entries: Box::default(),
            rest: EntryRest::PassOn,
            state: None,
            sort: None,
            overrides: None,
            revision: next_revision(),
            made: Box::default(),
        }
    }

    pub fn build(mut self) -> Arc<Self> {
        let mut drawn: Vec<(EntryName, VertexKind)> = Vec::new();
        self.inner.passes(&mut |entry, vertex, _| drawn.push((entry, vertex)));
        let mut asked: Vec<EntryName> = self.entries.iter().map(|(asked, _)| *asked).collect();
        if self.rest == EntryRest::PassOn {
            for (entry, _) in &drawn {
                if !asked.contains(entry) {
                    asked.push(*entry);
                }
            }
        }
        let mut made = Vec::new();
        for entry in asked {
            let Some(inner) = self.inner_entry(entry) else { continue };
            let mut vertices: Vec<VertexKind> = drawn.iter().filter(|(of, _)| *of == inner).map(|(_, vertex)| *vertex).collect();
            if vertices.is_empty() {
                // It answers names that it does not list: ours are among them.
                vertices.extend([VertexKind::World, VertexKind::Rigid, VertexKind::Skinned]);
            }
            for vertex in vertices {
                if let Some(original) = self.inner.pass(inner, vertex) {
                    let pass = self.with_state(entry, original.clone());
                    let patches = self.patches(&pass);
                    made.push(DressedPass { entry, vertex, pass, original, patches });
                }
            }
        }
        self.made = made.into();
        Arc::new(self)
    }

    /// The same dress on another material: after an edit of the inner one.
    pub(crate) fn around(&self, inner: Arc<dyn MaterialPasses>) -> Arc<Self> {
        let mut dressed = Self::new(inner);
        dressed.entries.clone_from(&self.entries);
        dressed.rest = self.rest;
        dressed.state = self.state;
        dressed.sort = self.sort;
        dressed.overrides.clone_from(&self.overrides);
        dressed.build()
    }

    /// What the inner material calls the entry. `None`: nothing is drawn.
    fn inner_entry(&self, entry: EntryName) -> Option<EntryName> {
        match self.entries.iter().find(|(asked, _)| *asked == entry) {
            Some((_, inner)) => Some(*inner),
            None => match self.rest {
                EntryRest::PassOn => Some(entry),
                EntryRest::Nothing => None,
            },
        }
    }

    fn original_draw<'a>(&'a self, draw: &DrawContext<'a>) -> DrawContext<'a> {
        DrawContext { pass: self.original_pass(draw.pass), ..*draw }
    }

    fn original_pass<'a>(&'a self, pass: &'a PassRef) -> &'a PassRef {
        // The inner material may select bindings by pass identity. World
        // and rigid entries can have the same layout and different bindings.
        self.made.iter().find(|known| Arc::ptr_eq(&known.pass, pass)).map_or(pass, |known| &known.original)
    }

    fn with_state(&self, entry: EntryName, pass: PassRef) -> PassRef {
        let Some(change) = self.state else { return pass };
        let state = change(entry, pass.state.clone());
        if state == pass.state {
            return pass;
        }
        Arc::new(Pass {
            vertex: pass.vertex.clone(),
            fragment: pass.fragment.clone(),
            layout: pass.layout,
            interface: pass.interface.clone(),
            state,
            rows: pass.rows,
        })
    }

    fn patches(&self, pass: &Pass) -> Patches {
        let Some(overrides) = self.overrides.as_deref() else { return Patches::default() };
        let names = names_of(&*self.inner, pass);
        let mut values: Vec<ValuePatch> = Vec::new();
        for (instance, name, value) in &overrides.values {
            let Some(names) = &names else { break };
            let Some((block, member)) = names.members().find(|(_, member)| member.name == *name) else { continue };
            if !matches!(block, BlockLifetime::Material | BlockLifetime::Draw) {
                continue;
            }
            let Some(rows) = names.block(block) else { continue };
            let mut bytes = vec![0u8; rows.size as usize];
            UniformWriter::new(rows, &mut bytes).write(member, value.as_uniform());
            let at = member_range(member);
            if let Some(bytes) = bytes.get(at.clone()) {
                values.push(ValuePatch { instance: *instance, block, at, bytes: bytes.into() });
            }
        }
        let mut textures: Vec<TexturePatch> = Vec::new();
        for (instance, slot, texture) in &overrides.textures {
            let (index, kind) = match slot {
                TextureSlot::Name(name) => match names.as_deref().and_then(|names| named_texture(names, name)) {
                    Some(binding) => (texture_index(binding), Some(binding.kind)),
                    None => continue,
                },
                TextureSlot::Index(index) => {
                    let binding = names.as_deref().and_then(|names| names.textures.iter().find(|binding| texture_index(binding) == *index));
                    (*index, binding.map(|binding| binding.kind))
                }
                // The inner material asks for these itself.
                TextureSlot::Role(_) => continue,
            };
            textures.push(TexturePatch { instance: *instance, index, kind, texture: texture.clone() });
        }
        values.sort_by_key(|patch| patch.instance);
        textures.sort_by_key(|patch| patch.instance);
        Patches { values, textures }
    }

    /// Those of a pass this material answered with.
    fn patches_of(&self, pass: &PassRef) -> Cow<'_, Patches> {
        match self.made.iter().find(|known| Arc::ptr_eq(&known.pass, pass)) {
            Some(known) => Cow::Borrowed(&known.patches),
            None => Cow::Owned(self.patches(pass)),
        }
    }
}

impl Patches {
    fn write(&self, block: BlockLifetime, instance: u32, bytes: &mut [u8]) {
        for patch in &self.values {
            if patch.block == block
                && patch.instance.is_none_or(|own| own == instance)
                && let Some(member) = bytes.get_mut(patch.at.clone())
            {
                member.copy_from_slice(&patch.bytes);
            }
        }
    }

    fn put_textures(&self, instance: u32, bound: &mut Vec<Option<(MaterialTexture, TextureKind)>>) {
        for patch in self.textures.iter().filter(|patch| patch.instance.is_none_or(|own| own == instance)) {
            let index = patch.index as usize;
            let there = bound.get(index).and_then(|slot| slot.as_ref()).map(|(_, kind)| *kind);
            let Some(kind) = patch.kind.or(there) else { continue };
            if bound.len() <= index {
                bound.resize_with(index + 1, || None);
            }
            bound[index] = Some((patch.texture.clone(), kind));
        }
    }
}

/// The names in a pass. Our own WGSL has no interface; who built it knows them.
pub(crate) fn names_of(material: &dyn MaterialPasses, pass: &Pass) -> Option<Arc<WgpuInterface>> {
    if let Some(interface) = &pass.interface {
        return Some(interface.clone());
    }
    let material_type: &dyn Any = material;
    if let Some(own) = material_type.downcast_ref::<ShaderPass>() {
        return own.interface().cloned();
    }
    material_type.downcast_ref::<Dressed>().and_then(|dressed| names_of(&*dressed.inner, pass))
}

fn is_role(slot: TextureSlot) -> bool {
    match slot {
        TextureSlot::Role(_) => true,
        TextureSlot::Name(_) | TextureSlot::Index(_) => false,
    }
}

/// Runs `inner` with our textures by role among those the draw answers: the
/// stage's first, ours where it has none.
fn with_roles(own: &DrawOverrides, draw: &DrawContext<'_>, inner: impl FnOnce(&DrawContext<'_>)) {
    let roles = |list: &DrawOverrides| list.textures.iter().any(|(_, slot, _)| is_role(*slot));
    if !roles(own) {
        return inner(draw);
    }
    let merged;
    let answers = match draw.overrides {
        Some(stage) if roles(stage) || draw.ce_carry.is_some() => {
            let ours = own.textures.iter().filter(|(_, slot, _)| match slot {
                TextureSlot::Role(which) => stage.role(*which, draw.instance).is_none(),
                TextureSlot::Name(_) | TextureSlot::Index(_) => false,
            });
            let textures = stage.textures.iter().filter(|(_, slot, _)| is_role(*slot)).chain(ours).cloned().collect();
            let values = if draw.ce_carry.is_some() {
                stage.values.iter().filter(|(owner, ..)| owner.is_none_or(|slot| slot == draw.instance)).cloned().collect()
            } else {
                Vec::new()
            };
            merged = DrawOverrides { textures, values, ..DrawOverrides::default() };
            &merged
        }
        _ => own,
    };
    let mut seen = *draw;
    seen.overrides = Some(answers);
    inner(&seen);
}

/// What was bound, but for its `Draw` block, said again to `out`.
fn say_again(bound: &Bindings, out: &mut BindingWriter<'_>) {
    debug_assert!(bound.refused.is_none(), "{:?}", bound.refused);
    if let Some(material) = &bound.material {
        out.block(BlockLifetime::Material, material.len() as u32, &mut |bytes: &mut [u8]| bytes.copy_from_slice(material));
    }
    for (index, texture) in (0u32..).zip(&bound.textures) {
        if let Some((texture, kind)) = texture {
            out.texture(index, texture, *kind);
        }
    }
    for (index, data) in (0u32..).zip(&bound.storage) {
        if let Some(data) = data {
            out.storage(index, data);
        }
    }
    if let Some(value) = bound.stencil {
        out.stencil_reference(value);
    }
    if let Some(value) = bound.blend {
        out.blend_constant(value);
    }
    if let Some(pixels) = bound.scissor {
        out.scissor(pixels);
    }
}

impl MaterialPasses for Dressed {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        match self.made.iter().find(|known| known.entry == entry && known.vertex == vertex) {
            Some(known) => Some(known.pass.clone()),
            None => self.inner.pass(self.inner_entry(entry)?, vertex).map(|pass| self.with_state(entry, pass)),
        }
    }

    fn frame_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(TargetRef)) {
        if let Some(inner) = self.inner_entry(entry) {
            self.inner.frame_inputs(inner, visit);
        }
    }

    fn view_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(blam_sim::render_methods::render_method_forms::ExternTexture)) {
        if let Some(inner) = self.inner_entry(entry) {
            self.inner.view_inputs(inner, visit);
        }
    }

    /// The inner material's, unless the dress changed the culling.
    fn culls_by_frame(&self, entry: EntryName) -> bool {
        let Some(inner) = self.inner_entry(entry) else { return false };
        self.made.iter().filter(|known| known.entry == entry).all(|known| known.pass.state.cull == known.original.state.cull)
            && self.inner.culls_by_frame(inner)
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        let Some(inner) = self.inner_entry(entry) else {
            return EntryFacts { sharing: Sharing::Stage, animates: false, variant: ViewVariant::default(), copies_frame: None, instanced: false };
        };
        let mut facts = self.inner.facts(inner);
        if let Some(overrides) = &self.overrides {
            // Bound anew for every draw where one instance differs from another.
            if overrides.values.iter().any(|(instance, ..)| instance.is_some()) || overrides.textures.iter().any(|(instance, ..)| instance.is_some()) {
                facts.sharing = Sharing::Draw;
                facts.instanced = false;
            }
            if !overrides.indices.is_empty() {
                facts.instanced = false;
            }
        }
        facts
    }

    fn ce_carry_writes(&self, entry: EntryName, draw: &DrawContext<'_>) -> crate::render_methods::dx9_material::CeCarryWrites {
        let Some(entry) = self.inner_entry(entry) else { return Default::default() };
        let Some(own) = self.overrides.as_deref().filter(|own| !own.values.is_empty()) else {
            return self.inner.ce_carry_writes(entry, draw);
        };
        let Some(stage) = draw.overrides else {
            return self.inner.ce_carry_writes(entry, &DrawContext { overrides: Some(own), ..*draw });
        };
        // The stage's value has precedence when it supplies the same row.
        let values = own.values.iter().chain(&stage.values)
            .filter(|(owner, ..)| owner.is_none_or(|slot| slot == draw.instance))
            .cloned()
            .collect();
        let merged = DrawOverrides { values, ..DrawOverrides::default() };
        self.inner.ce_carry_writes(entry, &DrawContext { overrides: Some(&merged), ..*draw })
    }

    fn reads_ce_vertex_bank(&self, entry: EntryName) -> bool {
        self.inner_entry(entry).is_some_and(|entry| self.inner.reads_ce_vertex_bank(entry))
    }

    fn may_write_ce_carry(&self, entry: EntryName) -> bool {
        self.inner_entry(entry).is_some_and(|entry| self.inner.may_write_ce_carry(entry))
    }

    fn ce_stage0_sampler(&self, entry: EntryName) -> Option<u32> {
        self.inner.ce_stage0_sampler(self.inner_entry(entry)?)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(inner) = self.inner_entry(entry) else { return };
        let outer = draw.pass;
        let draw = &self.original_draw(draw);
        let Some(overrides) = self.overrides.as_deref() else { return self.inner.bind(inner, draw, out) };
        let patches = self.patches_of(outer);
        if patches.values.is_empty() && patches.textures.is_empty() {
            return with_roles(overrides, draw, |draw| self.inner.bind(inner, draw, out));
        }
        let mut bound = Bindings::default();
        with_roles(overrides, draw, |draw| self.inner.bind(inner, draw, &mut BindingWriter::new(&mut bound, None)));
        if let Some(material) = &mut bound.material {
            patches.write(BlockLifetime::Material, draw.instance, material);
        }
        patches.put_textures(draw.instance, &mut bound.textures);
        say_again(&bound, out);
    }

    fn draw_callback_is_noop(&self, entry: EntryName, pass: &PassRef) -> bool {
        let Some(inner) = self.inner_entry(entry) else { return true };
        self.inner.draw_callback_is_noop(inner, self.original_pass(pass))
            && (self.overrides.is_none() || !self.patches_of(pass).values.iter().any(|patch| patch.block == BlockLifetime::Draw))
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        let Some(inner) = self.inner_entry(entry) else { return };
        let outer = draw.pass;
        let draw = &self.original_draw(draw);
        let Some(overrides) = self.overrides.as_deref() else { return self.inner.bind_draw(inner, draw, out) };
        let patches = self.patches_of(outer);
        let names = if patches.values.iter().any(|patch| patch.block == BlockLifetime::Draw) { names_of(&*self.inner, draw.pass) } else { None };
        let Some(size) = names.and_then(|names| names.block(BlockLifetime::Draw).map(|block| block.size)) else {
            return with_roles(overrides, draw, |draw| self.inner.bind_draw(inner, draw, out));
        };
        let mut room = vec![0u8; size as usize];
        let mut bound = Bindings::default();
        with_roles(overrides, draw, |draw| self.inner.bind_draw(inner, draw, &mut BindingWriter::new(&mut bound, Some(&mut room))));
        patches.write(BlockLifetime::Draw, draw.instance, &mut room);
        say_again(&bound, out);
        out.block(BlockLifetime::Draw, size, &mut |bytes: &mut [u8]| bytes.copy_from_slice(&room));
    }

    fn live_indices(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        if let Some(overrides) = &self.overrides
            && let Ok(at) = overrides.indices.binary_search_by_key(&(draw.instance, draw.part), |(instance, part, _)| (*instance, u32::from(*part)))
        {
            return Some(overrides.indices[at].2.clone());
        }
        self.inner.live_indices(self.inner_entry(entry)?, draw)
    }

    /// Of the textures by role only the frame's own targets are named: what
    /// kind of picture a role is, the pass says that asks for it.
    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.images(visit);
        for patch in self.made.iter().flat_map(|made| &made.patches.textures) {
            if let Some(kind) = patch.kind {
                visit(&patch.texture, kind);
            }
        }
        for (_, slot, texture) in self.overrides.iter().flat_map(|overrides| &overrides.textures) {
            if is_role(*slot) && texture.frame_target().is_some() {
                visit(texture, TextureKind::D2);
            }
        }
    }

    /// The inner entry's, with this entry's own textures: an inner entry the
    /// dress drops (a queue that keeps only the transparent layer) adds none.
    fn entry_images(&self, entry: EntryName, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        let Some(inner) = self.inner_entry(entry) else { return };
        self.inner.entry_images(inner, visit);
        for patch in self.made.iter().filter(|made| made.entry == entry).flat_map(|made| &made.patches.textures) {
            if let Some(kind) = patch.kind {
                visit(&patch.texture, kind);
            }
        }
        for (_, slot, texture) in self.overrides.iter().flat_map(|overrides| &overrides.textures) {
            if is_role(*slot) && texture.frame_target().is_some() {
                visit(texture, TextureKind::D2);
            }
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for made in &self.made {
            visit(made.entry, made.vertex, &made.pass);
        }
    }

    fn sort(&self) -> MaterialSort {
        self.sort.unwrap_or_else(|| self.inner.sort())
    }

    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> {
        self.inner.view_sort(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cache::texture_table::TextureTable;
    use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
    use crate::render::render_stages::OverrideValue;

    /// Names become offsets when the wrapper is made, a name the pass lacks is
    /// nothing, and what holds for one instance goes over what holds for all.
    #[test]
    fn overrides_lie_over_the_inner_values() {
        let inner = crate::render_methods::shader_pass::tests::own_pass().build().expect("nothing is missing");
        let picture = |value| TextureTable::constant(TextureKind::D2, [value; 4], SamplerState::wrap());
        let mut dressed = Dressed::new(inner);
        dressed.overrides = Some(Arc::new(DrawOverrides {
            values: vec![
                (Some(4), "tint", OverrideValue::Vec4([8.0; 4])),
                (None, "tint", OverrideValue::Vec4([2.0; 4])),
                (None, "no such member", OverrideValue::Float(1.0)),
                (None, "view_projection", OverrideValue::Float(1.0)),
                (None, "fade", OverrideValue::Float(0.5)),
            ],
            textures: vec![(None, TextureSlot::Name("depth_buffer"), picture(1)), (Some(4), TextureSlot::Index(0), picture(2))],
            ..DrawOverrides::default()
        }));
        let dressed = dressed.build();
        let known = dressed.made.first().expect("the inner pass is drawn");

        let floats = |block, instance, size| {
            let mut bytes = vec![0xffu8; size];
            known.patches.write(block, instance, &mut bytes);
            bytes
        };
        let look = floats(BlockLifetime::Material, 3, 144);
        assert_eq!(look[..4], 2.0f32.to_ne_bytes());
        assert!(look[16..].iter().all(|&byte| byte == 0xff), "nothing but the member is written");
        assert_eq!(floats(BlockLifetime::Material, 4, 144)[12..16], 8.0f32.to_ne_bytes());
        let shown = floats(BlockLifetime::Draw, 3, 32);
        assert_eq!(shown[16..20], 0.5f32.to_ne_bytes());
        assert!(shown[..16].iter().chain(&shown[20..]).all(|&byte| byte == 0xff));

        let bound = |instance| {
            let mut bound = vec![Some((picture(0), TextureKind::D2)), Some((picture(0), TextureKind::D2))];
            known.patches.put_textures(instance, &mut bound);
            bound.into_iter().flatten().map(|(texture, _)| texture.key).collect::<Vec<_>>()
        };
        assert_eq!(bound(3), [picture(0).key, picture(1).key]);
        assert_eq!(bound(4), [picture(2).key, picture(1).key]);
    }

    /// A queue that keeps one entry of a material (Halo 2's transparent queue
    /// keeps `h2 transparent` of an object's shader and drops its active camo
    /// pass) names only that entry's images: the frame copy the dropped entry
    /// samples is not read by the kept one, which never copies the frame. The
    /// plan takes a lone entry's images for what it reads (`About::of`).
    #[test]
    fn a_dropped_entry_lends_the_kept_one_no_images() {
        use crate::render::render_frame_ids::TargetId;

        const KEPT: EntryName = EntryName("kept");
        const DROPPED: EntryName = EntryName("dropped");
        struct TwoEntries {
            inner: Arc<ShaderPass>,
            own: EntryName,
        }
        impl MaterialPasses for TwoEntries {
            fn revision(&self) -> u64 {
                self.inner.revision()
            }
            fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
                if entry == KEPT || entry == DROPPED { self.inner.pass(self.own, vertex) } else { None }
            }
            fn facts(&self, _entry: EntryName) -> EntryFacts {
                self.inner.facts(self.own)
            }
            fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}
            fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
                self.entry_images(KEPT, visit);
                self.entry_images(DROPPED, visit);
            }
            fn entry_images(&self, entry: EntryName, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
                let target = if entry == DROPPED { TargetRef::Frame(TargetId::Behind) } else { TargetRef::Depth };
                visit(&MaterialTexture::frame(target, SamplerState::wrap()), TextureKind::D2);
            }
            fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
                let mut drawn = Vec::new();
                self.inner.passes(&mut |_, vertex, pass| drawn.push((vertex, pass.clone())));
                for (vertex, pass) in drawn {
                    visit(KEPT, vertex, &pass);
                    visit(DROPPED, vertex, &pass);
                }
            }
        }

        let inner = crate::render_methods::shader_pass::tests::own_pass().build().expect("nothing is missing");
        let mut own = None;
        inner.passes(&mut |entry, _, _| own = own.or(Some(entry)));
        let mut dressed = Dressed::new(Arc::new(TwoEntries { inner, own: own.expect("the pass has an entry") }));
        dressed.entries = Box::new([(KEPT, KEPT)]);
        dressed.rest = EntryRest::Nothing;
        let dressed = dressed.build();
        let targets = |entry: Option<EntryName>| {
            let mut seen = Vec::new();
            let mut visit = |texture: &MaterialTexture, _: TextureKind| seen.push(texture.frame_target());
            match entry {
                Some(entry) => dressed.entry_images(entry, &mut visit),
                None => dressed.images(&mut visit),
            }
            seen
        };
        assert_eq!(targets(Some(KEPT)), [Some(TargetRef::Depth)]);
        assert!(targets(Some(DROPPED)).is_empty(), "the dress draws nothing of the dropped entry");
        assert!(targets(None).contains(&Some(TargetRef::Frame(TargetId::Behind))), "control: what is preloaded is every inner image");
    }
}
