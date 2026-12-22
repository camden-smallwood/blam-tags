//! What every material promises, on small made-up passes: one pass for equal
//! requests, a wrapper that hides nothing of the material inside, samplers from
//! a tag, and textures and buffers that outlive a device.

use std::sync::Arc;

use blam_shade::engine_constants::{ConstantFamily, PassScope};
use blam_shade::interface::{TextureBinding, TextureKind, UniformBlock, WgpuInterface, texture_binding};
use blam_shade::shader_library::TranslatedPass;
use blam_shade::stage::ShaderStage;
use blam_sim::bitmaps::bitmap_images::Sampler;
use blam_sim::render::render_view::View;
use blam_tags::game::GameId;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};

use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{PassState, VertexLayoutId};
use crate::render::render_frame_ids::TargetId;
use crate::render::render_mesh::SortPlane;
use crate::render::render_stages::{CopyWhen, DrawOverrides, OverrideValue, TargetRef, TextureSlot};
use crate::render_methods::dressed::{Dressed, EntryRest};
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::material_build::{PassStore, baked_sampler, shared_samplers};
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, ObjectRows, PassRef, Sharing, SortLayer, StorageData, VertexKind,
    ViewVariant, next_revision,
};

const LIT: EntryName = EntryName("lit");
const GLASS: EntryName = EntryName("glass");
const MIRROR: EntryName = EntryName("mirror");
const VIEW_SORT: ([f32; 3], SortPlane) = ([1.0, 2.0, 3.0], SortPlane { plane: [0.0, 0.0, 1.0, 4.0], radius: 5.0 });

fn translated(text: &str, object: bool) -> TranslatedPass {
    let block = |size| Some(UniformBlock { size, members: Vec::new() });
    TranslatedPass {
        vertex: ShaderStage::wgsl("test", text, "vs"),
        fragment: Some(ShaderStage::wgsl("test", text, "fs")),
        interface: Arc::new(WgpuInterface { blocks: [None, block(16), if object { block(64) } else { None }, None], ..WgpuInterface::default() }),
        family: ConstantFamily::Halo3,
        scope: PassScope::Surface,
        unknown: Box::default(),
        registers: Box::default(),
        samplers: Box::default(),
    }
}

/// Answers something of its own to every question.
struct Glass {
    revision: u64,
    lit: PassRef,
    glass: PassRef,
    picture: MaterialTexture,
}

impl Glass {
    fn new(store: &PassStore) -> Self {
        let pass = |text| store.pass(&translated(text, true), VertexLayoutId(7), PassState::opaque(), ObjectRows::Skinned);
        let picture = TextureTable::constant(TextureKind::Cube, [1, 2, 3, 4], SamplerState::wrap());
        Self { revision: next_revision(), lit: pass("lit"), glass: pass("glass"), picture }
    }
}

impl MaterialPasses for Glass {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        match (entry, vertex) {
            (LIT, VertexKind::Skinned) => Some(self.lit.clone()),
            (GLASS, VertexKind::Skinned) => Some(self.glass.clone()),
            _ => None,
        }
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts {
            sharing: if entry == LIT { Sharing::Stage } else { Sharing::Object },
            animates: entry == GLASS,
            variant: ViewVariant(3),
            copies_frame: (entry == GLASS).then_some(CopyWhen::EachDraw),
            instanced: false,
        }
    }

    fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        visit(&self.picture, TextureKind::Cube);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        visit(LIT, VertexKind::Skinned, &self.lit);
        visit(GLASS, VertexKind::Skinned, &self.glass);
    }

    fn sort(&self) -> MaterialSort {
        MaterialSort { layer: SortLayer::POST, offset: 2.5 }
    }

    fn view_sort(&self, _view: &View) -> Option<([f32; 3], SortPlane)> {
        Some(VIEW_SORT)
    }
}

fn listed(material: &dyn MaterialPasses) -> Vec<(EntryName, VertexKind)> {
    let mut found = Vec::new();
    material.passes(&mut |entry, vertex, _| found.push((entry, vertex)));
    found
}

fn pictures(material: &dyn MaterialPasses) -> Vec<(TextureKey, TextureKind)> {
    let mut found = Vec::new();
    material.images(&mut |texture, kind| found.push((texture.key.clone(), kind)));
    found
}

/// Equal requests are one pass for all who ask, on any clone of the store. A
/// pass without an Object block reads no object row, whatever was asked.
#[test]
fn equal_requests_are_one_pass() {
    let store = PassStore::default();
    let ask = |text, layout, state, object| store.clone().pass(&translated(text, true), VertexLayoutId(layout), state, object);
    let first = ask("a", 1, PassState::opaque(), ObjectRows::Rigid);
    assert!(Arc::ptr_eq(&first, &ask("a", 1, PassState::opaque(), ObjectRows::Rigid)));
    for other in [
        ask("b", 1, PassState::opaque(), ObjectRows::Rigid),
        ask("a", 2, PassState::opaque(), ObjectRows::Rigid),
        ask("a", 1, PassState::depth_only(), ObjectRows::Rigid),
        ask("a", 1, PassState::opaque(), ObjectRows::Skinned),
    ] {
        assert!(!Arc::ptr_eq(&first, &other));
        assert_ne!(first, other);
    }

    let flat = store.pass(&translated("flat", false), VertexLayoutId(1), PassState::opaque(), ObjectRows::Skinned);
    assert_eq!(flat.rows.object, ObjectRows::None);
}

#[test]
fn depth_passes_keep_their_own_interfaces() {
    let store = PassStore::default();
    let ask = |size| {
        let mut shader = translated("vertex", false);
        shader.fragment = None;
        Arc::make_mut(&mut shader.interface).blocks[1] = Some(UniformBlock { size, members: Vec::new() });
        store.pass(&shader, VertexLayoutId(1), PassState::depth_only(), ObjectRows::None)
    };
    let small = ask(16);
    let large = ask(64);
    assert!(Arc::ptr_eq(&small, &ask(16)));
    assert!(!Arc::ptr_eq(&small, &large));
    assert!(Arc::ptr_eq(&large, &ask(64)));
}

/// The store holds no pass itself, and what it knew of dead ones goes.
#[test]
fn passes_nobody_draws_with_are_forgotten() {
    let store = PassStore::default();
    let shader = translated("a", true);
    let kept = store.pass(&shader, VertexLayoutId(0), PassState::opaque(), ObjectRows::Rigid);
    for layout in 1..2000 {
        let pass = store.pass(&shader, VertexLayoutId(layout), PassState::opaque(), ObjectRows::Rigid);
        assert_eq!(Arc::strong_count(&pass), 1);
    }
    assert!(store.entries() <= 256, "{} entries", store.entries());
    assert!(Arc::ptr_eq(&kept, &store.pass(&shader, VertexLayoutId(0), PassState::opaque(), ObjectRows::Rigid)));
}

/// A wrapper that changes nothing gives every answer of the material inside:
/// one that hides `facts` turns the sharing of bindings off, and one that hides
/// `images` lets pictures come in late.
#[test]
fn a_wrapper_passes_every_answer_on() {
    let inner = Arc::new(Glass::new(&PassStore::default()));
    let once = Dressed::new(inner.clone()).build();
    let twice = Dressed::new(once.clone()).build();
    for wrapper in [&once, &twice] {
        assert_ne!(wrapper.revision(), inner.revision());
        for entry in [LIT, GLASS] {
            let pass = wrapper.pass(entry, VertexKind::Skinned);
            assert!(pass.is_some_and(|pass| inner.pass(entry, VertexKind::Skinned).is_some_and(|own| Arc::ptr_eq(&pass, &own))));
            assert!(wrapper.pass(entry, VertexKind::World).is_none());
            assert_eq!(wrapper.facts(entry), inner.facts(entry));
        }
        assert!(wrapper.pass(MIRROR, VertexKind::Skinned).is_none());
        assert_eq!(listed(&**wrapper), listed(&*inner));
        assert_eq!(pictures(&**wrapper), pictures(&*inner));
        assert_eq!(wrapper.sort(), inner.sort());
        assert_eq!(wrapper.view_sort(&View::default()), Some(VIEW_SORT));
    }
    assert_ne!(once.revision(), twice.revision());
}

/// An asked entry draws the inner one's pass with its facts, and with
/// `Nothing` no other entry draws.
#[test]
fn a_wrapper_maps_entries_and_changes_states() {
    let inner = Arc::new(Glass::new(&PassStore::default()));
    let mut dressed = Dressed::new(inner.clone());
    dressed.entries = Box::new([(MIRROR, GLASS)]);
    dressed.rest = EntryRest::Nothing;
    dressed.state = Some(|entry, state| if entry == MIRROR { PassState::depth_only() } else { state });
    dressed.sort = Some(MaterialSort { layer: SortLayer::PRE, offset: -1.0 });
    let dressed = dressed.build();

    assert_eq!(listed(&*dressed), [(MIRROR, VertexKind::Skinned)]);
    assert_eq!(dressed.facts(MIRROR), inner.facts(GLASS));
    assert_eq!(dressed.sort(), MaterialSort { layer: SortLayer::PRE, offset: -1.0 });
    for entry in [LIT, GLASS] {
        assert!(dressed.pass(entry, VertexKind::Skinned).is_none());
        assert_eq!(dressed.facts(entry).sharing, Sharing::Stage);
    }
    let (Some(pass), Some(again)) = (dressed.pass(MIRROR, VertexKind::Skinned), dressed.pass(MIRROR, VertexKind::Skinned)) else {
        panic!("the mapped entry draws");
    };
    assert!(Arc::ptr_eq(&pass, &again), "the same answer for the material's life");
    assert_eq!(pass.state, PassState::depth_only());
    assert_eq!((pass.vertex.id(), pass.layout, pass.rows), (inner.glass.vertex.id(), inner.glass.layout, inner.glass.rows));
}

/// Values for all draws keep the sharing; a value for one instance ends it.
#[test]
fn an_override_of_one_instance_is_bound_for_every_draw() {
    let inner = Arc::new(Glass::new(&PassStore::default()));
    let sharing = |instance| {
        let mut dressed = Dressed::new(inner.clone());
        dressed.overrides = Some(Arc::new(DrawOverrides { values: vec![(instance, "tint", OverrideValue::Float(1.0))], ..DrawOverrides::default() }));
        dressed.build().facts(LIT).sharing
    };
    assert_eq!(sharing(None), Sharing::Stage);
    assert_eq!(sharing(Some(4)), Sharing::Draw);
}

/// The frame has to know which of its targets a pass reads: the ones that a
/// wrapper binds are among the wrapper's pictures.
#[test]
fn a_wrapper_names_the_frame_targets_it_binds() {
    let depth = MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp());
    let mut dressed = Dressed::new(Arc::new(Glass::new(&PassStore::default())));
    let role = TextureSlot::Role(ExternTexture::Depth);
    dressed.overrides = Some(Arc::new(DrawOverrides { textures: vec![(None, role, depth.clone())], ..DrawOverrides::default() }));
    assert!(pictures(&*dressed.build()).contains(&(depth.key, TextureKind::D2)));
}

fn stored(filter: BitmapFilterMode) -> Sampler {
    Sampler { address: [BitmapAddressMode::Clamp, BitmapAddressMode::Mirror], address_w: BitmapAddressMode::Wrap, filter, mips: [Some(1), None] }
}

/// Without a game the stored mode stays; with one it is what that game makes of
/// it: ODST samples nearly every one at 4x (`0x1408A6660` with the row at
/// `0x1410F47F0` + 16).
#[test]
fn a_game_s_filter_is_applied_once() {
    let own = baked_sampler(stored(BitmapFilterMode::Trilinear), None, 1.0);
    assert_eq!((own.filter, own.anisotropy), (Filter::Trilinear, 1));
    let odst = baked_sampler(stored(BitmapFilterMode::Trilinear), Some(GameId::Halo3Odst), 1.0);
    assert_eq!((odst.filter, odst.anisotropy), (Filter::Anisotropic, 4));
}

/// The third axis is its own, and a border on any axis needs its color.
#[test]
fn every_axis_keeps_its_address_mode() {
    let baked = baked_sampler(stored(BitmapFilterMode::Bilinear), None, 1.0);
    assert_eq!(baked.address, [wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::MirrorRepeat, wgpu::AddressMode::Repeat]);
    assert_eq!((baked.border, baked.lod), (None, [Some(1), None]));
    let bordered = Sampler { address_w: BitmapAddressMode::BlackBorder, ..stored(BitmapFilterMode::Bilinear) };
    assert_eq!(baked_sampler(bordered, None, 1.0).border, Some([0.0; 4]));
}

fn textures(count: u32) -> WgpuInterface {
    let texture = |i| TextureBinding { name: format!("t{i}"), kind: TextureKind::D2, binding: texture_binding(i), sampler_slot: i };
    WgpuInterface { textures: (0..count).map(texture).collect(), ..WgpuInterface::default() }
}

#[test]
fn textures_share_samplers_above_sixteen() {
    let state = |mip: u8| SamplerState { lod: [Some(mip), None], ..SamplerState::wrap() };
    assert!(shared_samplers(&textures(16), &[SamplerState::wrap(); 16]).is_none());

    let alternating: Vec<SamplerState> = (0..18).map(|i| state(i % 2)).collect();
    let slots = shared_samplers(&textures(18), &alternating).expect("more than 16 textures");
    assert!(slots.iter().enumerate().all(|(i, &slot)| usize::from(slot) == i % 2));

    // Seventeen states, two of them apart in their anisotropy alone.
    let mut many: Vec<SamplerState> = (0..16).map(state).collect();
    many[0] = SamplerState { filter: Filter::Anisotropic, anisotropy: 4, ..many[0] };
    many.push(SamplerState { anisotropy: 8, ..many[0] });
    let slots = shared_samplers(&textures(17), &many).expect("more than 16 textures");
    assert_eq!(slots[16], 0);
    assert_eq!(slots.iter().max(), Some(&15));
}

#[test]
fn frame_textures_name_their_target_and_bitmaps_do_not() {
    let frame_targets = TargetId::ALL.iter().map(|&id| TargetRef::Frame(id));
    for target in [TargetRef::Hdr, TargetRef::Ldr, TargetRef::Depth].into_iter().chain(frame_targets) {
        let texture = MaterialTexture::frame(target, SamplerState::point_clamp());
        assert_eq!(texture.frame_target(), Some(target));
        assert!(texture.source.load().is_err(), "a frame target is never loaded");
    }
    let white = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::wrap());
    assert_eq!(white.frame_target(), None);
}

/// A sort offset is a distance: 0 in the middle layer for whoever says nothing.
#[test]
fn a_material_without_a_word_sorts_in_the_middle() {
    assert_eq!(MaterialSort::default(), MaterialSort { layer: SortLayer(2), offset: 0.0 });
    assert!(SortLayer::PRE < SortLayer::NORMAL && SortLayer::NORMAL < SortLayer::POST);
}

/// `buffer` bound as a read-only storage buffer on `gpu`'s device: the first
/// validation error, if any.
fn bind_storage(gpu: &Gpu, buffer: &wgpu::Buffer) -> Result<(), wgpu::Error> {
    crate::rasterizer::rasterizer_errors::with_error_scope(gpu, || {
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("storage test"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let _group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("storage test"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        });
    })
}

/// A world's storage outlives its device when the host loses it: on the new
/// device it is made again and binds there. The control: the first device's
/// buffer does not bind on the new one (a validation error, or on the new
/// device's own instance a panic in wgpu).
#[test]
fn storage_is_made_again_on_a_new_device() {
    let name = "storage_is_made_again_on_a_new_device";
    let Some(old) = crate::harness::device::own_gpu_for(name) else { return };
    let Some(new) = crate::harness::device::own_gpu_for(name) else { return };
    let data = StorageData::new(Arc::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8]));
    let first = data.buffer(&old);
    assert!(Arc::ptr_eq(&first, &data.buffer(&old)), "made once for a device");
    assert!(bind_storage(&old, &first).is_ok(), "it binds where it was made");
    // On another instance, as eframe makes one for the new device, wgpu does
    // not even find the old buffer, and panics.
    let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| bind_storage(&new, &first)));
    assert!(!matches!(stale, Ok(Ok(()))), "control: the old device's buffer does not bind on the new one");
    crate::harness::device::lose_device(&old);
    let again = data.buffer(&new);
    assert!(!Arc::ptr_eq(&first, &again), "made again for the new device");
    assert!(Arc::ptr_eq(&again, &data.buffer(&new)), "and once");
    assert_eq!(again.size(), 8);
    bind_storage(&new, &again).expect("the storage binds on the new device");
}
