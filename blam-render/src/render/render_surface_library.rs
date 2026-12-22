//! Requests to materials, for objects, structures, instances and decals of
//! every game: a builder names what its parts need ([`SurfaceLibrary::request`]),
//! the library makes each thing once ([`SurfaceLibrary::build`]).
//!
//! Workers make the materials in any order; their numbers are given afterwards,
//! in the order of the requests. That order is part of the picture: draws of
//! one state follow each other by material number.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_tags::TagKey;

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::render::render_scene_sink::SceneSink;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId};

/// What a surface draws with. Equal keys are one material of the world.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SurfaceKey {
    /// The shader or material tag. `None`: the slot names none.
    pub shader: Option<TagKey>,
    pub at: MethodPlace,
    /// The rules' own number for what else tells two apart: the kind of light,
    /// a twin, a sky, the class of nodes.
    pub place: u32,
}

/// Collects requests in order, builds them on the load's workers and gives
/// numbers in the order they were asked for.
#[derive(Debug, Clone)]
pub struct SurfaceLibrary<K = SurfaceKey> {
    /// In the order they were first asked for. A key's place never changes.
    asked: Vec<K>,
    places: HashMap<K, usize>,
    /// By place. `None`: asked for and not made yet.
    made: Vec<Option<Arc<[MaterialId]>>>,
}

impl<K> Default for SurfaceLibrary<K> {
    fn default() -> Self {
        Self { asked: Vec::new(), places: HashMap::new(), made: Vec::new() }
    }
}

impl<K: Clone + Eq + std::hash::Hash + Sync> SurfaceLibrary<K> {
    /// The key's place in the list that [`Self::build`] returns; the same key
    /// gives the same place.
    pub fn request(&mut self, key: K) -> usize {
        if let Some(&place) = self.places.get(&key) {
            return place;
        }
        let place = self.asked.len();
        self.places.insert(key.clone(), place);
        self.asked.push(key);
        self.made.push(None);
        place
    }

    /// Runs `make`, on several workers at once, for every key that has no
    /// material yet. It may give several (passes that draw the same triangles
    /// again) or none. The answer is by place, over all keys ever asked for.
    pub fn build(
        &mut self,
        cx: &LoadCx<'_>,
        sink: &mut SceneSink,
        make: impl Fn(&K) -> Vec<MaterialEntry> + Sync,
    ) -> Result<Vec<Arc<[MaterialId]>>, LoadError> {
        let missing = self.missing();
        let made = cx.map(&missing, |key| {
            cx.cancel.check()?;
            Ok(make(key))
        })?;
        for (key, entries) in missing.iter().zip(made) {
            self.add(sink, key, entries);
        }
        Ok(self.made.iter().map(|ids| ids.clone().unwrap_or_default()).collect())
    }

    /// The materials of a key that was built.
    pub fn known(&self, key: &K) -> Option<&Arc<[MaterialId]>> {
        self.made.get(*self.places.get(key)?)?.as_ref()
    }

    /// After the driver has merged the layers.
    pub fn rebase(&mut self, at: SceneBase) {
        for ids in self.made.iter_mut().flatten() {
            *ids = ids.iter().map(|id| MaterialId(id.0 + at.material)).collect();
        }
    }

    /// The keys without materials, in the order they were asked for.
    fn missing(&self) -> Vec<K> {
        let missing = self.asked.iter().zip(&self.made).filter(|(_, ids)| ids.is_none());
        missing.map(|(key, _)| key.clone()).collect()
    }

    /// Puts the materials that were made for `key` into the scene.
    pub(super) fn add(&mut self, sink: &mut SceneSink, key: &K, entries: impl IntoIterator<Item = MaterialEntry>) {
        let place = self.request(key.clone());
        self.made[place] = Some(entries.into_iter().map(|entry| sink.material(entry)).collect());
    }

    /// Whether any matching material was made and must now be rebuilt.
    pub(super) fn forget_where(&mut self, invalid: impl Fn(&K) -> bool) -> bool {
        let mut had = false;
        for (key, ids) in self.asked.iter().zip(&mut self.made) {
            if invalid(key) {
                had |= ids.take().is_some();
            }
        }
        had
    }
}

/// A material that draws nothing, for tests of what builders do with numbers.
#[cfg(test)]
pub(super) mod test_material {
    use std::sync::Arc;

    use blam_shade::interface::TextureKind;

    use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
    use crate::render_methods::render_method_submit::{
        DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialPasses, MaterialTexture, PassRef, Sharing, VertexKind,
        ViewVariant,
    };

    /// Its revision is the number the test gave it.
    struct Nothing(u64);

    impl MaterialPasses for Nothing {
        fn revision(&self) -> u64 {
            self.0
        }

        fn pass(&self, _entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
            None
        }

        fn facts(&self, _entry: EntryName) -> EntryFacts {
            EntryFacts {
                sharing: Sharing::Stage,
                animates: false,
                variant: ViewVariant::default(),
                copies_frame: None,
                instanced: false,
            }
        }

        fn bind(&self, _entry: EntryName, _draw: &DrawContext<'_>, _out: &mut BindingWriter<'_>) {}

        fn images(&self, _visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {}

        fn passes(&self, _visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {}
    }

    pub(in crate::render) fn entry(revision: u64) -> MaterialEntry {
        MaterialEntry { passes: Arc::new(Nothing(revision)), origin: None, wants_scope_camera: false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::scenario::par_map::par_map;
    use blam_tags::StoreId;
    use std::path::Path;

    fn key(shader: &str, place: u32) -> SurfaceKey {
        let shader = TagKey::kit_file(StoreId::of(Path::new("surface library"), None, None), shader);
        SurfaceKey { shader: Some(shader), at: MethodPlace::Tag, place }
    }

    /// What `build` does, without a load: `place` materials for a key.
    fn build(library: &mut SurfaceLibrary, sink: &mut SceneSink, workers: usize) {
        let missing = library.missing();
        let made: Vec<Vec<MaterialEntry>> = par_map(&missing, workers, |key| {
            (0..key.place).map(|pass| test_material::entry(u64::from(key.place * 10 + pass))).collect()
        });
        for (key, entries) in missing.iter().zip(made) {
            library.add(sink, key, entries);
        }
    }

    fn revisions(sink: &SceneSink) -> Vec<u64> {
        sink.scene.materials.iter().map(|material| material.passes.revision()).collect()
    }

    #[test]
    fn numbers_follow_the_requests_and_not_the_workers() {
        for workers in [1, 8] {
            let mut library = SurfaceLibrary::default();
            let mut sink = SceneSink::new(SceneBase { mesh: 0, material: 100, instance: 0 });
            let places = [("b", 2), ("a", 0), ("b", 2), ("c", 1), ("b", 3)].map(|(shader, place)| library.request(key(shader, place)));
            assert_eq!(places, [0, 1, 0, 2, 3], "the same key gives the same place");
            build(&mut library, &mut sink, workers);
            assert_eq!(revisions(&sink), [20, 21, 10, 30, 31, 32], "{workers} workers");
            let known = |shader, place| library.known(&key(shader, place)).map(|ids| ids.to_vec());
            assert_eq!(known("b", 2), Some(vec![MaterialId(100), MaterialId(101)]));
            assert_eq!(known("a", 0), Some(Vec::new()), "made, and it draws nothing");
            assert_eq!(known("c", 1), Some(vec![MaterialId(102)]));
            assert_eq!(known("a", 1), None, "never asked for");
        }
    }

    #[test]
    fn only_what_is_missing_is_made() {
        let mut library = SurfaceLibrary::default();
        let mut sink = SceneSink::default();
        library.request(key("a", 1));
        build(&mut library, &mut sink, 1);
        library.rebase(SceneBase { mesh: 5, material: 40, instance: 6 });
        assert_eq!(library.known(&key("a", 1)).map(|ids| ids.to_vec()), Some(vec![MaterialId(40)]));

        // An edit of the world that now has 50 materials.
        let mut edit = SceneSink::new(SceneBase { mesh: 0, material: 50, instance: 0 });
        library.request(key("a", 1));
        library.request(key("b", 1));
        build(&mut library, &mut edit, 1);
        assert_eq!(edit.scene.materials.len(), 1);
        assert_eq!(library.known(&key("b", 1)).map(|ids| ids.to_vec()), Some(vec![MaterialId(50)]));

        let changed = key("a", 1);
        assert!(changed.shader.as_ref().is_some_and(|shader| library.forget(shader)));
        assert_eq!(library.known(&changed), None);
        assert_eq!(library.missing().len(), 1);
    }
}
