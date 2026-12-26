//! One stage's text with its identity.
//!
//! Every stage a renderer hands to the GPU goes through [`ShaderStage`], a
//! translated one and a hand-written one alike. The text is hashed once, when
//! the stage is made; everything after that (compiled modules, pipelines, the
//! order of draws) goes by the id.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

/// Which text a stage has. Equal text, language and entry point give an equal
/// id, in every run of one build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct ShaderId(pub u64);

/// A stage's text in the language it is written in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageSource {
    Wgsl(Arc<str>),
    /// GLSL 450, entry `main` (what the HLSL emitter writes).
    Glsl { source: Arc<str>, fragment: bool },
    /// The same for a compute stage.
    Compute(Arc<str>),
}

impl StageSource {
    pub fn text(&self) -> &Arc<str> {
        match self {
            Self::Wgsl(source) | Self::Glsl { source, .. } | Self::Compute(source) => source,
        }
    }
}

/// One stage's text. Immutable; share it as `Arc<ShaderStage>`. Equal text and
/// entry give an equal id in every run of one build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderStage {
    id: ShaderId,
    label: &'static str,
    source: StageSource,
    entry: Box<str>,
    #[cfg(debug_assertions)]
    position_reads: Box<[Box<str>]>,
}

impl ShaderStage {
    /// Hashes the text once, here and nowhere else. `label` is for captures
    /// only and is not part of the id.
    pub fn new(label: &'static str, source: StageSource, entry: &str) -> Arc<Self> {
        // `DefaultHasher::new` has fixed keys, so the id holds for every run.
        let mut hasher = DefaultHasher::new();
        match &source {
            StageSource::Wgsl(text) => (0_u8, &**text).hash(&mut hasher),
            StageSource::Glsl { source, fragment: false } => (1_u8, &**source).hash(&mut hasher),
            StageSource::Glsl { source, fragment: true } => (2_u8, &**source).hash(&mut hasher),
            StageSource::Compute(source) => (3_u8, &**source).hash(&mut hasher),
        }
        entry.hash(&mut hasher);
        #[cfg(debug_assertions)]
        let position_reads = match &source {
            StageSource::Glsl { source, fragment: true } => {
                crate::hlsl::emit::texels_read_by_position(source).into_iter().map(Box::from).collect()
            }
            StageSource::Glsl { fragment: false, .. } | StageSource::Compute(_) | StageSource::Wgsl(_) => Box::default(),
        };
        Arc::new(Self {
            id: ShaderId(hasher.finish()),
            label,
            source,
            entry: entry.into(),
            #[cfg(debug_assertions)]
            position_reads,
        })
    }

    pub fn wgsl(label: &'static str, source: impl Into<Arc<str>>, entry: &str) -> Arc<Self> {
        Self::new(label, StageSource::Wgsl(source.into()), entry)
    }

    pub fn id(&self) -> ShaderId {
        self.id
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn source(&self) -> &StageSource {
        &self.source
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// A full-target draw can warn about undersized inputs without scanning
    /// or hashing this shader's text during frame preparation.
    #[cfg(debug_assertions)]
    pub fn texels_read_outside(&self, target: [u32; 2], size: impl Fn(&str) -> Option<[u32; 2]>) -> impl Iterator<Item = &str> {
        self.position_reads.iter().map(Box::as_ref).filter(move |name| {
            size(name).is_some_and(|[width, height]| width < target[0] || height < target[1])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_id_is_the_text_the_language_and_the_entry() {
        let stage = ShaderStage::wgsl("one", "fn a() {}", "a");
        assert_eq!(stage.id(), ShaderStage::wgsl("another label", "fn a() {}", "a").id());
        assert_ne!(stage.id(), ShaderStage::wgsl("one", "fn a() { }", "a").id());
        assert_ne!(stage.id(), ShaderStage::wgsl("one", "fn a() {}", "b").id());
        let glsl = |fragment| ShaderStage::new("one", StageSource::Glsl { source: "fn a() {}".into(), fragment }, "a").id();
        assert_ne!(stage.id(), glsl(false));
        assert_ne!(glsl(false), glsl(true));
        let compute = ShaderStage::new("one", StageSource::Compute("fn a() {}".into()), "a").id();
        assert!(![stage.id(), glsl(false), glsl(true)].contains(&compute));
    }

    #[test]
    fn a_stage_gives_back_what_it_was_made_of() {
        let source: Arc<str> = "fn a() {}".into();
        let stage = ShaderStage::wgsl("one", Arc::clone(&source), "a");
        assert_eq!((stage.label(), stage.entry()), ("one", "a"));
        assert!(Arc::ptr_eq(stage.source().text(), &source), "the text is shared, not copied");
    }

    #[cfg(debug_assertions)]
    #[test]
    fn a_full_target_draw_can_check_the_sizes_of_direct_and_flipped_loads() {
        let source = "texelFetch(full_size, position, 0);\n\
                      hlsl_flipped_screen_fetch(half_size, position, 0);\n\
                      texelFetch(gathered, clamp(position, low, high), 0);";
        let stage = ShaderStage::new("screen", StageSource::Glsl { source: source.into(), fragment: true }, "main");
        let sizes = |name: &str| Some(if name == "full_size" { [64, 32] } else { [32, 32] });
        assert_eq!(stage.texels_read_outside([64, 32], sizes).collect::<Vec<_>>(), ["half_size"]);
        assert_eq!(stage.texels_read_outside([32, 32], sizes).count(), 0);
    }
}
