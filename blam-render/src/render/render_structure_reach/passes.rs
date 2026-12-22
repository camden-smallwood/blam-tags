use std::sync::OnceLock;

use super::{ALBEDO, SINGLE_PASS, SINGLE_PASS_FAR};
use crate::rasterizer::rasterizer_stipple_reach::{unfade, with_fade_stencil};
use crate::render::views::render_player_view_reach::{STATIC_LIGHTING, TRANSPARENT, Z_PREPASS};
use crate::render_methods::render_method_submit::{EntryName, MaterialPasses, PassRef, VertexKind};

const COMMON_ENTRIES: [EntryName; 6] = [Z_PREPASS, ALBEDO, STATIC_LIGHTING, SINGLE_PASS, SINGLE_PASS_FAR, TRANSPARENT];

fn common_index(entry: EntryName) -> Option<usize> {
    Some(match entry {
        Z_PREPASS => 0,
        ALBEDO => 1,
        STATIC_LIGHTING => 2,
        SINGLE_PASS => 3,
        SINGLE_PASS_FAR => 4,
        TRANSPARENT => 5,
        _ => return None,
    })
}

pub(super) fn base_entry(entry: EntryName) -> (EntryName, bool) {
    // The ordinary stages need no alias lookup. Keep the aliases themselves
    // with the stages that request them in rasterizer_stipple_reach.
    if entry.0.starts_with("reach_stipple_") { unfade(entry) } else { (entry, false) }
}

struct CommonPass {
    whole: Option<PassRef>,
    faded: Option<PassRef>,
    without_storage: bool,
    shares_stage_bindings: OnceLock<bool>,
}

/// The common structure passes, after ReachMaterial has finished translating
/// them. Their shader pair, layout and state are fixed; ReachMaterial picks
/// the built vertex regardless of the executor's VertexKind.
pub(super) struct StructurePasses([CommonPass; COMMON_ENTRIES.len()]);

impl StructurePasses {
    pub(super) fn new(game: &impl MaterialPasses) -> Self {
        Self(COMMON_ENTRIES.map(|entry| {
            let whole = game.pass(entry, VertexKind::World);
            let without_storage = whole.as_ref().is_none_or(|pass| {
                pass.interface.as_ref().is_some_and(|interface| interface.buffers.is_empty())
            });
            let faded = whole.clone().map(with_fade_stencil);
            CommonPass { whole, faded, without_storage, shares_stage_bindings: OnceLock::new() }
        }))
    }

    /// `None` means this entry is not prepared. `Some(None)` means the
    /// material has no such pass.
    pub(super) fn pass(&self, entry: EntryName) -> Option<Option<PassRef>> {
        let (entry, faded) = base_entry(entry);
        let pass = &self.0[common_index(entry)?];
        Some(if faded { pass.faded.clone() } else { pass.whole.clone() })
    }

    pub(super) fn without_storage(&self, base: EntryName) -> bool {
        common_index(base).is_some_and(|index| self.0[index].without_storage)
    }

    pub(super) fn shares_stage_bindings(&self, base: EntryName, game: &impl MaterialPasses) -> Option<bool> {
        let pass = &self.0[common_index(base)?];
        // For ReachMaterial this answer depends only on the translated
        // bindings and on whether they can read cubemaps, animation frames
        // or gels. Resolve on first use so loading does not resolve textures
        // for stages the material never draws in. The bindings themselves
        // still resolve on the draw; only their eligibility is retained.
        Some(*pass.shares_stage_bindings.get_or_init(|| game.shares_stage_bindings(base)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_shade::interface::{StorageBinding, WgpuInterface};
    use crate::rasterizer::rasterizer_stipple_reach::FADED_PASSES;
    use crate::rasterizer::rasterizer_states::{PassState, ShaderId, VertexLayoutId};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct TestMaterial {
        sharing_queries: AtomicUsize,
    }

    impl MaterialPasses for TestMaterial {
        fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
            let id = COMMON_ENTRIES.iter().position(|&known| known == entry)? as u64;
            (entry != SINGLE_PASS_FAR).then(|| {
                let mut interface = WgpuInterface::default();
                if entry == STATIC_LIGHTING {
                    interface.buffers.push(StorageBinding { name: "per_vertex_lightprobe_buffer".to_owned(), binding: 0 });
                }
                PassRef {
                    vertex: ShaderId(id),
                    fragment: Some(ShaderId(4)),
                    layout: VertexLayoutId(5),
                    interface: Some(Arc::new(interface)),
                    state: PassState::default(),
                }
            })
        }

        fn shares_stage_bindings(&self, entry: EntryName) -> bool {
            self.sharing_queries.fetch_add(1, Ordering::Relaxed);
            entry == ALBEDO
        }
    }

    #[test]
    fn prepared_structure_passes_keep_layout_visibility_and_fade_state() {
        let material = TestMaterial::default();
        let passes = StructurePasses::new(&material);
        for (_, whole, faded, _) in FADED_PASSES {
            for (entry, use_stencil) in [(whole, false), (faded, true)] {
                let expected = material.pass(whole, VertexKind::Rigid)
                    .map(|pass| if use_stencil { with_fade_stencil(pass) } else { pass });
                let actual = passes.pass(entry).expect("prepared entry");
                let key = |pass: PassRef| (pass.vertex, pass.fragment, pass.layout, pass.state, pass.interface);
                assert_eq!(actual.map(key), expected.map(key), "{entry:?}");
            }
        }
        assert_eq!(passes.pass(TRANSPARENT).flatten().unwrap().vertex, material.pass(TRANSPARENT, VertexKind::World).unwrap().vertex);
        assert!(passes.pass(EntryName("other")).is_none());
    }

    #[test]
    fn prepared_structure_passes_only_skip_absent_storage() {
        let passes = StructurePasses::new(&TestMaterial::default());
        for (_, base, faded, _) in FADED_PASSES {
            for entry in [base, faded] {
                assert_eq!(passes.without_storage(base_entry(entry).0), base != STATIC_LIGHTING, "{entry:?}");
            }
        }
        assert!(!passes.without_storage(EntryName("other")));
    }

    #[test]
    fn structure_binding_eligibility_is_queried_once_per_base_entry() {
        let material = TestMaterial::default();
        let passes = StructurePasses::new(&material);
        assert_eq!(material.sharing_queries.load(Ordering::Relaxed), 0);
        for _ in 0..2 {
            for (_, base, faded, _) in FADED_PASSES {
                for entry in [base, faded] {
                    assert_eq!(passes.shares_stage_bindings(base_entry(entry).0, &material), Some(base == ALBEDO));
                }
            }
        }
        assert_eq!(material.sharing_queries.load(Ordering::Relaxed), 5);
    }
}
