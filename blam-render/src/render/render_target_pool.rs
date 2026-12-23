//! The textures behind the targets of all views' frames.
//!
//! A frame's targets hold nothing that the next frame needs
//! ([`render_frame_graph`](crate::render::render_frame_graph)), so a texture
//! serves every view and every target of its format, size and usage: two
//! previews of one size take the memory of one. The frame graph also shares
//! compatible scratch colors whose lifetimes do not intersect. What is still
//! wanted when the frame is through, LDR,
//! [`TargetId::PreviousPicture`] and the exposure, belongs to its view alone.
//!
//! That rests on one promise of the host: the encoders of a view are submitted
//! together, never with another view's in between.
//!
//! What a texture was last used for decides how long it stays, not how many
//! there are: a limit by number throws out the targets of one of two views
//! that take turns, each time.

use crate::rasterizer::rasterizer_errors::CreateError;
use crate::rasterizer::Gpu;
use crate::render::render_frame_graph::PhysicalTarget;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_record::{TargetViews, make_target_views};
use crate::render::render_stages::TargetRef;
use crate::render::views::render_view_frame::ViewId;

/// App frames a texture outlives its last use.
pub(super) const AGE: u64 = 60;

/// App frames after which a view's new size counts as its own, and what only
/// the old one needed goes. Short, for a full set of targets is hundreds of
/// megabytes; not at once, for a pane that is being laid out may take two
/// sizes in turn.
const REST: u64 = 4;

/// Textures by format, size, usage; aged by app frame (60), other sizes than a view's own gone when its size rests. One per host.
pub(crate) struct TargetPool {
    app_frame: u64,
    entries: Vec<Entry>,
    views: Vec<ViewSize>,
}

/// One texture and its last use.
struct Entry {
    texture: TargetViews,
    usage: wgpu::TextureUsages,
    view: ViewId,
    id: TargetRef,
    version: u16,
    app_frame: u64,
}

/// The size a view draws at.
struct ViewSize {
    view: ViewId,
    size: [u32; 2],
    /// The app frame in which it took this size; `None` once it rests and the
    /// old size's textures are gone.
    since: Option<u64>,
}

impl TargetPool {
    pub fn new() -> Self {
        Self { app_frame: 0, entries: Vec::new(), views: Vec::new() }
    }

    /// The textures of one frame of `view`, in the order of `targets`. A view
    /// gets the textures of its last frame again while they are there, so
    /// what binds them stays good.
    ///
    /// When memory runs out, everything no view has used in this app frame is
    /// let go of and the texture is asked for once more.
    pub fn acquire(&mut self, gpu: &Gpu, view: ViewId, targets: &[PhysicalTarget]) -> Result<Vec<TargetViews>, CreateError> {
        if let Some(size) = targets.iter().find(|target| matches!(target.id, TargetRef::Hdr | TargetRef::Ldr | TargetRef::Depth)).map(|target| target.size) {
            self.note_size(view, size);
        }
        let mut found: Vec<Option<usize>> = targets.iter().map(|target| self.own(view, target)).collect();
        for (at, target) in targets.iter().enumerate() {
            if found[at].is_none() {
                found[at] = self.spare(target, &found);
            }
            if let Some(place) = found[at] {
                let entry = &mut self.entries[place];
                (entry.view, entry.id, entry.version, entry.app_frame) = (view, target.id, target.version, self.app_frame);
            }
        }
        let held: Vec<Option<TargetViews>> = found.iter().map(|place| place.map(|place| self.entries[place].texture.clone())).collect();
        held.into_iter().zip(targets).map(|(texture, target)| texture.map_or_else(|| self.make(gpu, view, target), Ok)).collect()
    }

    /// Once per app frame, before the first view of it: lets go of what no
    /// view has used for [`AGE`] app frames, and of the old sizes of views
    /// whose new one rests.
    pub fn begin_app_frame(&mut self, app_frame: u64) {
        self.app_frame = app_frame;
        self.entries.retain(|entry| app_frame.saturating_sub(entry.app_frame) <= AGE);
        let Self { entries, views, .. } = self;
        for size in views.iter_mut() {
            if let Some(since) = size.since.filter(|since| app_frame.saturating_sub(*since) >= REST) {
                drop_older(entries, size.view, since);
                size.since = None;
            }
        }
        // The size of a view without a texture says nothing any more.
        views.retain(|size| entries.iter().any(|entry| entry.view == size.view));
    }

    /// The view is hidden, closed or shows another world: what it was the last
    /// to use goes.
    pub fn release_view(&mut self, view: ViewId) {
        self.entries.retain(|entry| entry.view != view);
        self.views.retain(|size| size.view != view);
    }

    /// Give back enough idle scratch to cover `excess`, or as much as is
    /// available. Keep history, this app frame's targets, and the scratch of
    /// visible panes that did not draw. Other holders keep their texture refs.
    pub fn reclaim_idle(&mut self, excess: u64, keep_view: impl Fn(ViewId) -> bool) -> u64 {
        let now = self.app_frame;
        let mut freed = 0;
        self.entries.retain(|entry| {
            if freed >= excess || entry.app_frame == now || crosses_frames(entry.id) || keep_view(entry.view) {
                return true;
            }
            let bytes = entry.bytes();
            freed += bytes;
            bytes == 0
        });
        freed
    }

    /// The memory of all textures, about; one that never leaves the tiles has
    /// none.
    pub fn held_bytes(&self) -> u64 {
        self.entries.iter().map(Entry::bytes).sum()
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn idle_scratch_bytes(&self) -> u64 {
        self.entries.iter().filter(|entry| entry.app_frame != self.app_frame && !crosses_frames(entry.id)).map(Entry::bytes).sum()
    }

    /// The texture `view` last used for the same target.
    fn own(&self, view: ViewId, target: &PhysicalTarget) -> Option<usize> {
        self.entries.iter().position(|entry| entry.view == view && entry.id == target.id && entry.version == target.version && entry.fits(target))
    }

    /// Any other texture that fits and is not in `taken`. The one unused
    /// longest: the others are more likely to be asked for as they are.
    fn spare(&self, target: &PhysicalTarget, taken: &[Option<usize>]) -> Option<usize> {
        if crosses_frames(target.id) {
            return None;
        }
        let free = self.entries.iter().enumerate().filter(|(at, entry)| !crosses_frames(entry.id) && entry.fits(target) && !taken.contains(&Some(*at)));
        free.min_by_key(|(_, entry)| entry.app_frame).map(|(at, _)| at)
    }

    fn make(&mut self, gpu: &Gpu, view: ViewId, target: &PhysicalTarget) -> Result<TargetViews, CreateError> {
        let create = || make_target_views(gpu, label(target.id), target.format, target.size, target.usage, target.mip_levels, target.alternate_view);
        let texture = match create() {
            Err(CreateError::OutOfMemory) => {
                let now = self.app_frame;
                self.entries.retain(|entry| entry.app_frame == now);
                create()?
            }
            made => made?,
        };
        self.entries.push(Entry { texture: texture.clone(), usage: target.usage, view, id: target.id, version: target.version, app_frame: self.app_frame });
        Ok(texture)
    }

    /// Remembers when `view` changed its size. While it goes on changing, at
    /// most the last size's textures stay beside the present ones.
    pub(crate) fn note_size(&mut self, view: ViewId, size: [u32; 2]) {
        let now = self.app_frame;
        match self.views.iter_mut().find(|known| known.view == view) {
            Some(known) if known.size == size => {}
            Some(known) => {
                if let Some(since) = known.since.replace(now) {
                    drop_older(&mut self.entries, view, since);
                }
                known.size = size;
            }
            None => self.views.push(ViewSize { view, size, since: None }),
        }
    }
}

impl Entry {
    fn bytes(&self) -> u64 {
        PhysicalTarget {
            id: self.id, version: self.version, format: self.texture.primary.format,
            size: self.size(), usage: self.usage, mip_levels: self.texture.primary.mips, alternate_view: None,
        }.bytes()
    }

    fn size(&self) -> [u32; 2] {
        [self.texture.primary.size[0], self.texture.primary.size[1]]
    }

    fn fits(&self, target: &PhysicalTarget) -> bool {
        self.texture.primary.format == target.format && self.size() == target.size && self.usage == target.usage
            && self.texture.primary.mips == target.mip_levels
            && target.alternate_view.is_none_or(|format| self.texture.alternate.as_ref().is_some_and(|view| view.format == format))
    }
}

/// What `view` has not used since app frame `since` is of a size it no longer
/// has, or of a stage it no longer draws.
fn drop_older(entries: &mut Vec<Entry>, view: ViewId, since: u64) {
    entries.retain(|entry| entry.view != view || entry.app_frame >= since);
}

/// Targets whose content the view shows or reads after the frame.
fn crosses_frames(id: TargetRef) -> bool {
    matches!(id, TargetRef::Ldr | TargetRef::Frame(TargetId::PreviousPicture | TargetId::Exposure))
}

fn label(id: TargetRef) -> &'static str {
    match id {
        TargetRef::Hdr => "Hdr",
        TargetRef::Ldr => "Ldr",
        TargetRef::Depth => "Depth",
        TargetRef::Frame(id) => id.name(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::device::gpu_for;

    const LEFT: ViewId = ViewId(1);
    const RIGHT: ViewId = ViewId(2);
    const USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT.union(wgpu::TextureUsages::TEXTURE_BINDING);

    fn target(id: TargetRef, size: [u32; 2]) -> PhysicalTarget {
        PhysicalTarget { id, version: 0, format: wgpu::TextureFormat::Rgba8Unorm, size, usage: USAGE, mip_levels: 1, alternate_view: None }
    }

    fn textures(pool: &mut TargetPool, gpu: &Gpu, view: ViewId, targets: &[PhysicalTarget]) -> Vec<wgpu::Texture> {
        pool.acquire(gpu, view, targets).expect("small textures").into_iter().map(|made| made.primary.texture).collect()
    }

    /// Two views of different size draw in turn, one with many targets: both
    /// keep every texture.
    #[test]
    fn views_of_different_size_keep_their_textures() {
        let Some(gpu) = gpu_for("views_of_different_size_keep_their_textures") else { return };
        let mut pool = TargetPool::new();
        let many: Vec<_> = TargetId::ALL.iter().filter(|id| **id != TargetId::PreviousPicture).map(|&id| target(TargetRef::Frame(id), [16, 16])).collect();
        let few = [target(TargetRef::Hdr, [8, 8]), target(TargetRef::Depth, [8, 8])];
        let first = (textures(&mut pool, gpu, LEFT, &many), textures(&mut pool, gpu, RIGHT, &few));
        for app_frame in 1..100 {
            pool.begin_app_frame(app_frame);
            assert!(textures(&mut pool, gpu, LEFT, &many) == first.0 && textures(&mut pool, gpu, RIGHT, &few) == first.1, "app frame {app_frame}");
        }
        assert_eq!(pool.entries.len(), many.len() + few.len());
    }

    /// Two views of one size share what no frame leaves behind, and each has
    /// its own picture. In one frame every target has its own texture.
    #[test]
    fn views_of_one_size_share_all_but_their_pictures() {
        let Some(gpu) = gpu_for("views_of_one_size_share_all_but_their_pictures") else { return };
        let mut pool = TargetPool::new();
        let targets = [TargetRef::Hdr, TargetRef::Ldr, TargetRef::Frame(TargetId::Behind), TargetRef::Frame(TargetId::PreviousPicture)].map(|id| target(id, [8, 8]));
        let left = textures(&mut pool, gpu, LEFT, &targets);
        for (at, texture) in left.iter().enumerate() {
            assert!(!left[..at].contains(texture));
        }
        for _ in 0..2 {
            let right = textures(&mut pool, gpu, RIGHT, &targets);
            assert!(!left.contains(&right[1]) && !left.contains(&right[3]));
            assert!(left.contains(&right[0]) && left.contains(&right[2]) && right[0] != right[2]);
            let again = textures(&mut pool, gpu, LEFT, &targets);
            assert!(again[1] == left[1] && again[3] == left[3]);
        }
        assert_eq!(pool.entries.len(), 6);
        assert_eq!(pool.held_bytes(), 6 * 8 * 8 * 4);
    }

    #[test]
    fn pressure_reclaims_only_idle_scratch_until_it_has_enough() {
        let Some(gpu) = gpu_for("pressure_reclaims_only_idle_scratch_until_it_has_enough") else { return };
        let mut pool = TargetPool::new();
        let current = target(TargetRef::Hdr, [8, 8]);
        let idle = [TargetId::Behind, TargetId::MirrorColor].map(|id| target(TargetRef::Frame(id), [16, 16]));
        let kept = [
            TargetRef::Ldr,
            TargetRef::Frame(TargetId::PreviousPicture),
            TargetRef::Frame(TargetId::Exposure),
        ].map(|id| target(id, [8, 8]));
        let still = target(TargetRef::Hdr, [4, 4]);

        pool.begin_app_frame(1);
        textures(&mut pool, gpu, LEFT, &idle);
        let history = textures(&mut pool, gpu, LEFT, &kept);
        let right = textures(&mut pool, gpu, RIGHT, std::slice::from_ref(&still));
        pool.begin_app_frame(2);
        let left = textures(&mut pool, gpu, LEFT, std::slice::from_ref(&current));

        let before = pool.held_bytes();
        assert_eq!(pool.reclaim_idle(0, |_| false), 0);
        let reclaimed = pool.reclaim_idle(1, |view| view == RIGHT);
        assert_eq!(reclaimed, idle[0].bytes());
        assert_eq!(pool.held_bytes(), before - reclaimed);
        assert_eq!(pool.reclaim_idle(u64::MAX, |view| view == RIGHT), idle[1].bytes());
        assert!(idle.iter().all(|target| pool.own(LEFT, target).is_none()));
        assert_eq!(pool.reclaim_idle(u64::MAX, |view| view == RIGHT), 0);
        assert_eq!(textures(&mut pool, gpu, LEFT, &kept), history);
        assert_eq!(textures(&mut pool, gpu, LEFT, &[current]), left);
        assert_eq!(textures(&mut pool, gpu, RIGHT, &[still]), right);
    }

    #[test]
    fn a_texture_goes_after_sixty_app_frames_without_use() {
        let Some(gpu) = gpu_for("a_texture_goes_after_sixty_app_frames_without_use") else { return };
        let mut pool = TargetPool::new();
        let whole = target(TargetRef::Hdr, [8, 8]);
        let mirror = target(TargetRef::Frame(TargetId::MirrorColor), [4, 4]);
        pool.begin_app_frame(10);
        textures(&mut pool, gpu, LEFT, &[whole.clone(), mirror]);
        for app_frame in 11..=70 {
            pool.begin_app_frame(app_frame);
            textures(&mut pool, gpu, LEFT, std::slice::from_ref(&whole));
        }
        assert_eq!(pool.entries.len(), 2);
        pool.begin_app_frame(71);
        assert_eq!(pool.entries.len(), 1);
        assert_eq!(pool.entries[0].id, TargetRef::Hdr);
        pool.release_view(RIGHT);
        assert_eq!(pool.entries.len(), 1);
        pool.release_view(LEFT);
        assert_eq!(pool.held_bytes(), 0);
    }

    /// A pane dragged through many sizes holds two of them at most, and one
    /// soon after it rests; what does not follow the view's size stays.
    #[test]
    fn old_sizes_go_when_a_view_rests_and_never_pile_up() {
        let Some(gpu) = gpu_for("old_sizes_go_when_a_view_rests_and_never_pile_up") else { return };
        let mut pool = TargetPool::new();
        let map = target(TargetRef::Frame(TargetId::ShadowMap), [4, 4]);
        let mut kept = None;
        for app_frame in 1..=20 {
            pool.begin_app_frame(app_frame);
            let side = 8 + app_frame as u32;
            let drawn = textures(&mut pool, gpu, LEFT, &[target(TargetRef::Hdr, [side, side]), map.clone()]);
            assert!(*kept.get_or_insert(drawn[1].clone()) == drawn[1]);
            assert!(pool.entries.len() <= 3, "app frame {app_frame}");
        }
        for app_frame in 21..=20 + REST {
            pool.begin_app_frame(app_frame);
            textures(&mut pool, gpu, LEFT, &[target(TargetRef::Hdr, [28, 28]), map.clone()]);
        }
        assert_eq!(pool.entries.len(), 2);
    }
}
