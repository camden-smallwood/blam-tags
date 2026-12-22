//! Meshes on the GPU, one upload per definition however many instances
//! place it, under the budget; and the buffers a frame streams (its uniform
//! ring and instance records). Owned by B-2.

use std::collections::HashMap;
use std::sync::{Arc, Weak};


use crate::cache::cache_budget::LruStore;
use crate::rasterizer::FrameUniforms;
use crate::rasterizer::Gpu;
use crate::rasterizer::GpuTexture;
use crate::render::render_mesh::MeshDesc;

/// A mesh definition's identity: the address and length of its shared
/// vertex and index arrays, and of its streams' bytes (meshes that share one
/// patch's vertices and indices, each with its own per-instance stream, are
/// different meshes). The cache entry holds every array, so no address can
/// be reused while the entry lives.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MeshKey {
    vertices: usize,
    indices: usize,
    len: usize,
    /// Each stream's (address, length); 0, 0 for one with no bytes. Empty for
    /// a mesh with no streams.
    streams: Vec<(usize, usize)>,
}

impl MeshKey {
    pub fn of(desc: &MeshDesc) -> Self {
        Self {
            vertices: desc.vertices.as_ptr() as usize,
            indices: desc.indices.as_ptr() as usize,
            len: desc.vertices.len() ^ (desc.indices.len() << 1),
            streams: desc.streams.iter().map(|s| s.bytes.as_ref().map_or((0, 0), |b| (b.as_ptr() as usize, b.len()))).collect(),
        }
    }
}

/// A mesh's vertex, index and stream bytes, kept alive with its GPU buffers.
type KeptBytes = (Arc<[u8]>, Arc<[u32]>, Vec<Arc<[u8]>>);

/// A mesh's buffers.
pub struct GpuMesh {
    sequential: std::sync::OnceLock<bool>,
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    /// The extra streams, in `MeshDesc::streams` order (`None` where the
    /// stream has no bytes).
    pub streams: Vec<Option<wgpu::Buffer>>,
    pub bytes: u64,
    _keep: KeptBytes,
}

impl GpuMesh {
    /// Test a placeholder once per immutable upload. Arbitrary index
    /// buffers must never be shortened using the storage record count.
    pub(crate) fn sequential_indices(&self) -> bool {
        *self.sequential.get_or_init(|| self._keep.1.iter().enumerate().all(|(i, &index)| i == index as usize))
    }
}

/// What a frame streams to the GPU, kept from frame to frame.
#[derive(Default)]
pub struct FrameBuffers {
    pub uniforms: FrameUniforms,
    /// The instance records (`stages/executor.rs`), grown as needed.
    pub records: Option<wgpu::Buffer>,
    /// The frame's own targets, by format, size and ordinal (the how-manyth
    /// target of that format and size in the frame: `FrameDesc::target_ordinals`).
    pub targets: Vec<(wgpu::TextureFormat, [u32; 2], u32, Arc<GpuTexture>)>,
    /// FRAME-PERF: draws' texture bind groups, kept from frame to frame.
    pub texture_groups: TextureGroups,
    pub(crate) storage_groups: StorageGroups,
    pub(crate) shared_groups: SharedGroups,
}

/// The exact buffer allocation and layout must survive together. Keep only
/// entries used on the last turn through the renderer; transient effects
/// replace their storage sources each frame.
#[derive(Default)]
pub(crate) struct StorageGroups {
    groups: HashMap<(usize, usize), StorageGroup>,
}

struct StorageGroup {
    _source: crate::render_methods::render_method_submit::StorageData,
    _layout: Arc<wgpu::BindGroupLayout>,
    group: wgpu::BindGroup,
    used: bool,
}

impl StorageGroups {
    pub fn get(&mut self, key: &(usize, usize)) -> Option<wgpu::BindGroup> {
        let found = self.groups.get_mut(key)?;
        found.used = true;
        Some(found.group.clone())
    }

    pub fn insert(&mut self, key: (usize, usize), source: crate::render_methods::render_method_submit::StorageData,
        layout: Arc<wgpu::BindGroupLayout>, group: wgpu::BindGroup) {
        self.groups.insert(key, StorageGroup { _source: source, _layout: layout, group, used: true });
    }

    pub fn next_frame(&mut self) {
        self.groups.retain(|_, group| std::mem::take(&mut group.used));
    }
}

pub(crate) type DrawGroups = (wgpu::BindGroup, Option<wgpu::BindGroup>, wgpu::BindGroup);

/// Uniform and record contents change in place. A resize, a larger binding
/// range or new GPU buffers invalidate every previously bound layout.
#[derive(Default)]
pub(crate) struct SharedGroups {
    buffers: Option<(wgpu::Buffer, u64, wgpu::Buffer)>,
    pub layouts: HashMap<usize, (Arc<crate::rasterizer::rasterizer_shader_definitions::StandardLayout>, DrawGroups)>,
}

impl SharedGroups {
    pub fn bind(&mut self, uniforms: &wgpu::Buffer, size: u64, records: &wgpu::Buffer) {
        if self.buffers.as_ref().is_none_or(|(u, s, r)| u != uniforms || *s != size || r != records) {
            self.layouts.clear();
            self.buffers = Some((uniforms.clone(), size, records.clone()));
        }
    }
}

/// Keep the layout and samplers alive for their address identity, and the
/// exact view of each texture binding.
struct TextureGroup {
    layout: Arc<wgpu::BindGroupLayout>,
    views: Vec<wgpu::TextureView>,
    samplers: Vec<Arc<wgpu::Sampler>>,
    group: wgpu::BindGroup,
    last_used: u64,
}

impl TextureGroup {
    fn matches<'a>(
        &self,
        layout: &Arc<wgpu::BindGroupLayout>,
        views: impl ExactSizeIterator<Item = Option<&'a wgpu::TextureView>>,
        samplers: &[Arc<wgpu::Sampler>],
    ) -> bool {
        Arc::ptr_eq(&self.layout, layout)
            && self.views.len() == views.len()
            && self.samplers.len() == samplers.len()
            && self.views.iter().zip(views).all(|(held, view)| view.is_some_and(|view| held == view))
            && self.samplers.iter().zip(samplers).all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

/// FRAME-PERF: the texture bind groups draws made, by what they bind. A
/// draw binding the same textures and samplers through the same layout as
/// in a recent frame takes the group made then instead of making its own
/// (a bind group is immutable, so the two are the same binding). Groups not
/// used for [`TextureGroups::KEPT_FRAMES`] frames are let go, and with them
/// the textures they held.
#[derive(Default)]
pub struct TextureGroups {
    // The hash selects a bucket; a hit still compares every binding.
    groups: HashMap<u64, Vec<TextureGroup>>,
    /// Each depth-stencil target's depth-only view, kept as the groups are,
    /// so a group sampling it is the same group next frame.
    depth_views: HashMap<wgpu::Texture, (wgpu::TextureView, u64)>,
    frame: u64,
    /// Groups made, and groups taken from the cache, since it was made.
    pub made: u64,
    pub reused: u64,
}

impl TextureGroups {
    /// Frames (`run_frame` calls, over every view) a group is kept unused.
    pub const KEPT_FRAMES: u64 = 8;

    fn binding_hash<'a>(
        &self,
        layout: &Arc<wgpu::BindGroupLayout>,
        views: impl ExactSizeIterator<Item = Option<&'a wgpu::TextureView>>,
        samplers: &[Arc<wgpu::Sampler>],
    ) -> Option<u64> {
        use std::hash::{BuildHasher, Hash, Hasher};

        let mut hash = self.groups.hasher().build_hasher();
        Arc::as_ptr(layout).hash(&mut hash);
        views.len().hash(&mut hash);
        for view in views {
            view?.hash(&mut hash);
        }
        samplers.len().hash(&mut hash);
        for sampler in samplers {
            Arc::as_ptr(sampler).hash(&mut hash);
        }
        Some(hash.finish())
    }

    /// `texture`'s depth-only view (what sampling a depth-stencil target
    /// binds), made once and kept while used.
    pub fn depth_view(&mut self, texture: &wgpu::Texture) -> wgpu::TextureView {
        let frame = self.frame;
        let entry = self.depth_views.entry(texture.clone()).or_insert_with(|| {
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("sampled depth"),
                aspect: wgpu::TextureAspect::DepthOnly,
                ..wgpu::TextureViewDescriptor::default()
            });
            (view, frame)
        });
        entry.1 = frame;
        entry.0.clone()
    }

    /// Find the group for these bindings without allocating a key.
    pub fn get<'a>(
        &mut self,
        layout: &Arc<wgpu::BindGroupLayout>,
        views: &(impl ExactSizeIterator<Item = Option<&'a wgpu::TextureView>> + Clone),
        samplers: &[Arc<wgpu::Sampler>],
    ) -> Option<wgpu::BindGroup> {
        let hash = self.binding_hash(layout, views.clone(), samplers)?;
        let found = self.groups.get_mut(&hash)?.iter_mut().find(|group| group.matches(layout, views.clone(), samplers))?;
        found.last_used = self.frame;
        self.reused += 1;
        Some(found.group.clone())
    }

    /// Keep a successfully created group and its binding identities.
    pub fn insert<'a>(
        &mut self,
        layout: &Arc<wgpu::BindGroupLayout>,
        views: impl ExactSizeIterator<Item = Option<&'a wgpu::TextureView>> + Clone,
        samplers: &[Arc<wgpu::Sampler>],
        group: wgpu::BindGroup,
    ) {
        let Some(hash) = self.binding_hash(layout, views.clone(), samplers) else { return };
        let bucket = self.groups.entry(hash).or_default();
        if let Some(found) = bucket.iter_mut().find(|entry| entry.matches(layout, views.clone(), samplers)) {
            found.group = group;
            found.last_used = self.frame;
        } else {
            let Some(views) = views.map(|view| view.cloned()).collect::<Option<_>>() else { return };
            bucket.push(TextureGroup {
                layout: Arc::clone(layout),
                views,
                samplers: samplers.to_vec(),
                group,
                last_used: self.frame,
            });
        }
        self.made += 1;
    }

    /// The next frame: groups unused for [`Self::KEPT_FRAMES`] go.
    pub fn next_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        self.groups.retain(|_, bucket| {
            bucket.retain(|group| frame - group.last_used <= Self::KEPT_FRAMES);
            !bucket.is_empty()
        });
        self.depth_views.retain(|_, (_, used)| frame - *used <= Self::KEPT_FRAMES);
    }

    /// Let every group go (a tab closed: what it held is freed now).
    pub fn clear(&mut self) {
        self.groups.clear();
        self.depth_views.clear();
    }

}

impl FrameBuffers {
    /// Cache budget between frames. A single frame can need more targets;
    /// all its outputs must remain addressable until the next submission.
    pub(crate) const KEPT_TARGETS: usize = 24;

    /// A buffer holding `bytes` for the records, made larger when needed.
    pub fn write_records(&mut self, gpu: &Gpu, bytes: &[u8]) -> &wgpu::Buffer {
        let needed = (bytes.len() as u64).max(256).next_multiple_of(256);
        if self.records.as_ref().is_none_or(|b| b.size() < needed) {
            self.records = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance records"),
                size: needed.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let buffer = self.records.as_ref().expect("made above");
        if !bytes.is_empty() {
            gpu.queue.write_buffer(buffer, 0, bytes);
        }
        buffer
    }

    /// Acquire the entire layout before evicting any entry. Otherwise a
    /// later allocation at a different size can evict the still-live
    /// exposure surface, and readback gets a new, blank texture.
    pub(crate) fn frame_targets(&mut self, gpu: &Gpu, layout: &[(wgpu::TextureFormat, [u32; 2], u32)]) -> Vec<Arc<GpuTexture>> {
        let mut held = Vec::with_capacity(layout.len());
        for (i, &(format, size, nth)) in layout.iter().enumerate() {
            // Ordinals make each key unique within the frame. Move the
            // active targets to the front, in layout order.
            let at = self.target_index(gpu, format, size, nth);
            debug_assert!(at >= i);
            self.targets.swap(i, at);
            held.push(Arc::clone(&self.targets[i].3));
        }
        self.targets.truncate(Self::KEPT_TARGETS.max(layout.len()));
        held
    }

    /// The `nth` frame target of `format` at `size`, made on first use. Two
    /// targets of one format in one frame are two `nth`, so two textures.
    pub fn target_nth(&mut self, gpu: &Gpu, format: wgpu::TextureFormat, size: [u32; 2], nth: u32) -> Arc<GpuTexture> {
        let previous = self.targets.len();
        let index = self.target_index(gpu, format, size, nth);
        let texture = Arc::clone(&self.targets[index].3);
        if index == previous && previous >= Self::KEPT_TARGETS {
            // Standalone allocations outside a frame keep the same limit.
            let oldest = self.targets.iter().position(|(_, s, _, _)| *s != size).unwrap_or(0);
            self.targets.swap_remove(oldest);
        }
        texture
    }

    fn target_index(&mut self, gpu: &Gpu, format: wgpu::TextureFormat, size: [u32; 2], nth: u32) -> usize {
        if let Some(index) = self.targets.iter().position(|(f, s, n, _)| *f == format && *s == size && *n == nth) {
            return index;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame target"),
            size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let made = Arc::new(GpuTexture { texture, view, format, size: [size[0], size[1], 1], mips: 1 });
        self.targets.push((format, size, nth, made));
        self.targets.len() - 1
    }
}

/// Meshes on the GPU.
#[derive(Default)]
pub struct MeshCache {
    pub store: LruStore<MeshKey, Arc<GpuMesh>>,
    /// Instanced patches reuse their model but have separate placement
    /// streams. A weak reference keeps the LRU in charge of their lifetime.
    patch_models: HashMap<(usize, usize), Weak<GpuMesh>>,
    /// Uploads made, re-uploads after an eviction included.
    pub uploads: u64,
    pub frame: FrameBuffers,
}

impl MeshCache {
    pub(super) fn forget_evicted_models(&mut self) {
        self.patch_models.retain(|_, model| model.strong_count() > 0);
    }

    /// Camera-independent placements are requested with the spare space
    /// under the joint mesh + texture budget. Already resident meshes
    /// still acquire the requesting tab's ownership.
    pub(crate) fn preload(&mut self, gpu: &Gpu, desc: &MeshDesc, limit: u64) {
        let key = MeshKey::of(desc);
        if self.store.get(&key).is_some() { return; }
        let size = |n: usize| (n.max(4) as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let bytes = size(desc.vertices.len()) + size(std::mem::size_of_val(&*desc.indices))
            + desc.streams.iter().filter_map(|stream| stream.bytes.as_ref().map(|b| size(b.len()))).sum::<u64>();
        if bytes <= limit.saturating_sub(self.store.bytes()) {
            self.upload(gpu, desc, key);
        }
    }

    /// `desc` on the GPU, uploaded if it is not.
    pub fn get_or_upload(&mut self, gpu: &Gpu, desc: &MeshDesc) -> Arc<GpuMesh> {
        let key = MeshKey::of(desc);
        if let Some(found) = self.store.get(&key) {
            return found.clone();
        }
        self.upload(gpu, desc, key)
    }

    fn upload(&mut self, gpu: &Gpu, desc: &MeshDesc, key: MeshKey) -> Arc<GpuMesh> {
        let direct = !crate::render::render::frame_caches_off("campaign_draw");
        let buffer = |label: &str, contents: &[u8], usage: wgpu::BufferUsages| {
            // A zero-sized buffer cannot be bound, and sizes go in 4-byte steps.
            if direct && !contents.is_empty() && contents.len().is_multiple_of(4) {
                return gpu.buffer_with_contents(label, contents, usage);
            }
            let mut padded = contents.to_vec();
            padded.resize(padded.len().max(4).next_multiple_of(4), 0);
            gpu.buffer_with_contents(label, &padded, usage)
        };
        // Each grass block can place the very same blades. Share just
        // their immutable model buffers; cloth and other writable meshes
        // have no per-instance stream and never take this path. A live
        // upload pins both arrays so the addresses cannot have been reused.
        let model = (key.vertices, key.indices);
        let instanced = direct && desc.stream_instances().is_some();
        let shared = instanced.then(|| self.patch_models.get(&model).and_then(Weak::upgrade)).flatten();
        let (vertices, indices) = if let Some(shared) = &shared {
            (shared.vertices.clone(), shared.indices.clone())
        } else {
            let packed;
            let index_bytes = if direct && cfg!(target_endian = "little") {
                bytemuck::cast_slice(&desc.indices)
            } else {
                packed = desc.indices.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>();
                &packed[..]
            };
            let vertices = buffer("mesh vertices", &desc.vertices, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST);
            (vertices, buffer("mesh indices", index_bytes, wgpu::BufferUsages::INDEX))
        };
        let streams: Vec<Option<wgpu::Buffer>> = desc
            .streams
            .iter()
            .map(|stream| stream.bytes.as_ref().map(|bytes| buffer("mesh stream", bytes, wgpu::BufferUsages::VERTEX)))
            .collect();
        // Each patch is charged for the model so the budget stays
        // conservative even after the first user of a model is evicted.
        let bytes = vertices.size() + indices.size() + streams.iter().flatten().map(wgpu::Buffer::size).sum::<u64>();
        self.uploads += 1;
        let kept_streams: Vec<Arc<[u8]>> = desc.streams.iter().filter_map(|s| s.bytes.clone()).collect();
        let mesh = Arc::new(GpuMesh { sequential: Default::default(), vertices, indices, streams, bytes, _keep: (desc.vertices.clone(), desc.indices.clone(), kept_streams) });
        if instanced && shared.is_none() {
            self.patch_models.insert(model, Arc::downgrade(&mesh));
        }
        self.store.insert(key, mesh, bytes).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::Aabb;
    use crate::render::render_mesh::StreamDesc;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;

    #[test]
    fn instanced_patches_share_only_their_immutable_model() {
        let Some(gpu) = crate::harness::device::gpu_for("instanced patches") else { return };
        let mut cache = MeshCache::default();
        let mut patch = MeshDesc {
            layout: VertexLayout::plain(), vertices: Arc::from([0u8; 96]), indices: Arc::from([0, 1, 2]),
            parts: Vec::new(), streams: vec![StreamDesc::per_instance(VertexLayout::plain(), Arc::from([0u8; 32]))],
            bounds: Aabb::EMPTY,
        };
        let first = cache.get_or_upload(gpu, &patch);
        patch.streams[0].bytes = Some(Arc::from([1u8; 32]));
        cache.preload(gpu, &patch, first.bytes * 2 - 1);
        assert_eq!(cache.uploads, 1);
        cache.preload(gpu, &patch, first.bytes * 2);
        let second = cache.get_or_upload(gpu, &patch);
        assert_eq!(cache.uploads, 2);
        assert_eq!(first.vertices, second.vertices);
        assert_eq!(first.indices, second.indices);
        assert_ne!(first.streams, second.streams);
        patch.streams.clear();
        let writable = cache.get_or_upload(gpu, &patch);
        assert_ne!(first.vertices, writable.vertices);
        drop((first, second, writable));
        cache.store.begin_frame();
        cache.store.trim(0);
        cache.forget_evicted_models();
        assert!(cache.patch_models.is_empty());
    }

    /// Two meshes sharing one patch's vertices and indices, each with its
    /// own per-instance stream, are two keys; the same arrays and stream are
    /// one. The control: a mesh with no streams keys as before (the arrays
    /// alone), so it still equals its clone.
    #[test]
    fn meshes_sharing_a_patch_key_apart_by_their_streams() {
        let vertices: Arc<[u8]> = Arc::from(vec![0u8; 36]);
        let indices: Arc<[u32]> = Arc::from(vec![0u32, 1, 2]);
        let mesh = |streams: Vec<StreamDesc>| MeshDesc {
            layout: VertexLayout::plain(),
            vertices: vertices.clone(),
            indices: indices.clone(),
            parts: Vec::new(),
            streams,
            bounds: Aabb { min: [0.0; 3], max: [1.0; 3] },
        };
        let a: Arc<[u8]> = Arc::from(vec![1u8; 72]);
        let b: Arc<[u8]> = Arc::from(vec![1u8; 72]);
        let with_a = mesh(vec![StreamDesc::per_instance(VertexLayout::plain(), a.clone())]);
        let with_b = mesh(vec![StreamDesc::per_instance(VertexLayout::plain(), b)]);
        assert_ne!(MeshKey::of(&with_a), MeshKey::of(&with_b), "one patch, two streams: two meshes");
        assert_eq!(MeshKey::of(&with_a), MeshKey::of(&mesh(vec![StreamDesc::per_instance(VertexLayout::plain(), a)])));
        assert_eq!(MeshKey::of(&mesh(Vec::new())), MeshKey::of(&mesh(Vec::new())));
        assert_ne!(MeshKey::of(&mesh(Vec::new())), MeshKey::of(&with_a));
    }
}
