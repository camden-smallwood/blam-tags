//! Halo CE's glows, light volumes, and lightning, shared by every view.

use std::{collections::BTreeMap, sync::Arc};

use blam_tags::TagLoadError;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::classic_effects::{CeSprite, CeSpriteLook, Screen};
use crate::effects::effect_world::{PartKey, WorldStep};
use crate::effects::lens_flares_speartest::Rhythm;
use crate::effects::sort_bias::SortBias;
use crate::game::world_clock::Discontinuity;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::antennas::{PosedWidget, carrier_in_view};
use crate::objects::object_attachments::Carried;
use crate::objects::object_definitions::ObjectModel;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_markers::{MarkerAt, MarkerFallback, MarkerRule};
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::ObjectStates;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::render::render_view::{View, ViewFrame};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::tag_options_halo1::FadeMode;

mod contrail_speartest;
mod emitter_speartest;
mod particle_system_speartest;
mod light_volume;
mod lightning;
mod glow;
pub use contrail_speartest::SpeartestContrail;
pub use particle_system_speartest::SpeartestParticleSystem;
pub use emitter_speartest::{EmitterLocation, EmitterPart, SpeartestEmitter};
pub use glow::{Boundary, CeGlowDefinition, Driven, GlowFlags, NormalDistribution, TrailingDistribution};
pub use light_volume::{CeLightVolumeDefinition, LightVolumeFrame};
pub use lightning::{CeLightningDefinition, CeLightningMarker};
use contrail_speartest::RunningContrail;
use emitter_speartest::RunningEmitter;
use particle_system_speartest::RunningParticleSystem;
use glow::{GlowPool, PosedMarker, RunningGlow, MOST_MARKERS};

#[derive(Debug, Clone, PartialEq)]
pub enum WidgetDefinition {
    Glow(CeGlowDefinition),
    LightVolume(CeLightVolumeDefinition),
    Lightning(CeLightningDefinition),
    /// The 1999 Halo CE.
    Emitter(SpeartestEmitter),
    /// The 1999 Halo CE.
    Contrail(SpeartestContrail),
    /// The 1999 Halo CE.
    ParticleSystem(SpeartestParticleSystem),
}

/// How an attachment of the 1999 Halo CE plays its contrail or its particle
/// system.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachedEffect {
    pub marker: String,
    pub rhythm: Rhythm,
    /// The density at a magnitude of 0 and of 1.
    pub scale: [f32; 2],
}

impl AttachedEffect {
    /// `None` while the attachment is off.
    fn scale(&self, object: ObjectIndex, time: f64) -> Option<f32> {
        let [low, high] = self.scale;
        self.rhythm.magnitude(object, time).map(|magnitude| low + (high - low) * magnitude)
    }
}

/// How the 1999 Halo CE blends a sprite of `mode`. `None`: as no sprite of the
/// kit does, but one ([`SpeartestContrail::adds_by_alpha`]).
fn speartest_blend(mode: &str) -> Option<FramebufferBlend> {
    match mode {
        "add" => Some(FramebufferBlend::Add),
        "alpha blend" => Some(FramebufferBlend::AlphaBlend),
        _ => None,
    }
}

impl WidgetDefinition {
    /// What its sprites are drawn with.
    pub fn looks(&self) -> Vec<&Arc<CeSpriteLook>> {
        match self {
            Self::Glow(glow) => vec![&glow.look],
            Self::LightVolume(volume) => vec![&volume.look],
            Self::Lightning(lightning) => vec![&lightning.look],
            Self::Emitter(emitter) => emitter.looks().collect(),
            Self::Contrail(contrail) => vec![&contrail.look],
            Self::ParticleSystem(system) => system.looks().collect(),
        }
    }
}

impl RuntimeTag for WidgetDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let result = match &cx.key().group.to_be_bytes() {
            b"glw!" => glow::read_glow(cx, root).map(Self::Glow),
            b"mgs2" => light_volume::read_light_volume(cx, root).map(Self::LightVolume),
            b"elec" => lightning::read_lightning(root).map(Self::Lightning),
            b"effe" => emitter_speartest::read(cx, &root).map(Self::Emitter),
            b"cont" => contrail_speartest::read(cx, &root).map(Self::Contrail),
            b"pctl" => particle_system_speartest::read(cx, &root).map(Self::ParticleSystem),
            _ => None,
        };
        result.ok_or_else(|| TagLoadError::NotUsable {
            file: cx.key().name.as_str().to_owned(),
            why: "no usable Halo CE widget".into(),
        })
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Glow(glow) => glow.marker.capacity(),
            Self::LightVolume(volume) => volume.marker.capacity(),
            Self::Lightning(lightning) => lightning.markers.capacity() * size_of::<CeLightningMarker>()
                + lightning.markers.iter().map(|marker| marker.marker.capacity()).sum::<usize>(),
            Self::Emitter(emitter) => emitter.locations.iter().map(|location| location.marker.capacity() + location.parts.capacity() * size_of::<EmitterPart>()).sum(),
            Self::Contrail(contrail) => contrail.heap_bytes(),
            Self::ParticleSystem(system) => system.heap_bytes(),
        }
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn additive(bitmap: TagReference, clamp: bool) -> Arc<CeSpriteLook> {
    blended(bitmap, FramebufferBlend::Add, clamp)
}

fn blended(bitmap: TagReference, blend: FramebufferBlend, clamp: bool) -> Arc<CeSpriteLook> {
    CeSpriteLook {
        bitmap, blend, nonlinear_tint: false, clamp, point_sampled: false,
        fades: FadeMode::None, sort: SortBias::default(), secondary: None,
    }.shared()
}

#[derive(Clone, Copy)]
struct SpriteAt<'a> {
    view: &'a ViewFrame,
    look: &'a Arc<CeSpriteLook>,
    image: u16,
    key: PartKey,
    center: [f32; 3],
    cluster: Option<ClusterReference>,
    object: Option<ObjectIndex>,
}

impl SpriteAt<'_> {
    fn quad(&self, corners: [[f32; 5]; 4], color: [f32; 4]) -> CeSprite {
        CeSprite {
            corners, color, right_color: None, normal: [0.0; 3], center: self.center, image: self.image,
            look: Arc::clone(self.look), key: self.key, cluster: self.cluster, object: self.object, first_person: false,
            shader: None,
        }
    }
}

#[derive(Default)]
pub(crate) struct CeWidgets {
    parts: BTreeMap<PartKey, WidgetRun>,
    glow: GlowPool,
    next: u32,
}

struct WidgetRun {
    posed: PosedWidget<WidgetDefinition>,
    /// A view draws the object it hangs on.
    drawn: bool,
    permutations: Option<Arc<[Option<u16>]>>,
    markers: Vec<MarkerAt>,
    frames: Vec<[f32; 12]>,
    glow_frames: [PosedMarker; MOST_MARKERS],
    glow: RunningGlow,
    emitter: RunningEmitter,
    contrail: RunningContrail,
    system: RunningParticleSystem,
    /// The emitter's location each of `markers` is of.
    locations: Vec<u16>,
    random: CeRandom,
    bolt_seed: u32,
    outputs: [f32; 4],
    active: [bool; 4],
    colors: [[f32; 3]; 4],
}

impl CeWidgets {
    pub(crate) fn new(widgets: Vec<Carried<WidgetDefinition>>) -> Self {
        let mut world = Self::default();
        world.replace(&[], widgets);
        world
    }

    pub(crate) fn replace(&mut self, family: &[ObjectIndex], widgets: Vec<Carried<WidgetDefinition>>) {
        self.parts.retain(|_, run| {
            if family.contains(&run.posed.carried.at.object) {
                run.glow.release(&mut self.glow);
                false
            } else {
                true
            }
        });
        for widget in widgets {
            let key = PartKey { run: u32::MAX, slot: self.next };
            self.next += 1;
            let mut random = CeRandom::for_slot(key.slot as usize);
            self.parts.insert(key, WidgetRun {
                posed: PosedWidget::new(widget), drawn: false, permutations: None, markers: Vec::new(), frames: Vec::new(),
                glow_frames: [PosedMarker::default(); MOST_MARKERS], glow: RunningGlow::new(key.slot),
                emitter: RunningEmitter::default(), contrail: RunningContrail::default(), system: RunningParticleSystem::default(),
                locations: Vec::new(), bolt_seed: random.bits(), random,
                outputs: [0.0; 4], active: [false; 4], colors: [[1.0; 3]; 4],
            });
        }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let step = cx.moment.step;
        let reset = matches!(step.discontinuity, Some(Discontinuity::Start | Discontinuity::Seek));
        if reset {
            for (&key, run) in &mut self.parts {
                run.glow.release(&mut self.glow);
                run.glow = RunningGlow::new(key.slot);
                run.emitter.clear();
                (run.contrail, run.system) = Default::default();
                run.random = CeRandom::for_slot(key.slot as usize);
                run.bolt_seed = run.random.bits();
            }
        }
        let planes: Vec<_> = cx.moment.eyes.iter().map(View::frustum).collect();
        for (&key, run) in &mut self.parts {
            run.posed.follow(cx);
            run.drawn = run.posed.shown && carrier_in_view(&planes, cx.states, run.posed.carried.at.object);
            let markers_changed = run.follow_markers(cx.states);
            let object = run.posed.carried.at.object;
            let functions = FunctionName::HALO1_OUTPUTS.map(|name| cx.states.function(object, name));
            run.outputs = functions.map(|function| function.value);
            run.active = functions.map(|function| function.on);
            run.colors = cx.states.row(object).change_colors;
            if let WidgetDefinition::Glow(glow) = &*run.posed.carried.definition {
                if markers_changed {
                    run.glow.release(&mut self.glow);
                    run.glow = RunningGlow::new(key.slot);
                }
                for (slot, frame) in run.glow_frames.iter_mut().zip(&run.frames) {
                    *slot = PosedMarker {
                        position: [frame[9], frame[10], frame[11]],
                        forward: [frame[0], frame[1], frame[2]],
                        up: [frame[6], frame[7], frame[8]],
                    };
                }
                let markers = &run.glow_frames[..run.frames.len().min(MOST_MARKERS)];
                if run.drawn {
                    run.glow.prepare(glow, markers, &run.outputs, &mut self.glow);
                }
            }
        }
        // 0x4BDE90: no widget update on a frame without a game tick. Visit
        // each glow in creation order before any glow spends another tick. A glow
        // has no update of its own: its draw 0x735B70 steps it, so one whose
        // object no view draws stands still.
        for _ in step.each_tick() {
            for run in self.parts.values_mut() {
                let object = run.posed.carried.at.object;
                match &*run.posed.carried.definition {
                    WidgetDefinition::Glow(_) if !run.drawn => {}
                    WidgetDefinition::Glow(glow) => {
                        let markers = &run.glow_frames[..run.frames.len().min(MOST_MARKERS)];
                        run.glow.tick(glow, markers, &run.outputs, &mut self.glow);
                    }
                    WidgetDefinition::Lightning(_) => {
                        run.bolt_seed = run.random.bits();
                    }
                    WidgetDefinition::Emitter(emitter) => {
                        let markers: Vec<_> = run.locations.iter().copied().zip(run.frames.iter().copied()).collect();
                        run.emitter.tick(emitter, &markers, object, cx.moment.time, &mut run.random);
                    }
                    WidgetDefinition::Contrail(contrail) => run.contrail.tick(contrail, &run.frames, object, cx.moment.time, &mut run.random),
                    WidgetDefinition::ParticleSystem(system) => run.system.tick(system, &run.frames, object, cx.moment.time, &mut run.random),
                    WidgetDefinition::LightVolume(_) => {}
                }
            }
        }
    }

    pub(crate) fn moves(&self) -> bool {
        self.parts.values().any(|run| run.posed.shown && match &*run.posed.carried.definition {
            WidgetDefinition::Glow(glow) => glow.particle_count > 0 || glow.generation > 0.01,
            WidgetDefinition::Lightning(_) => true,
            WidgetDefinition::Emitter(emitter) => emitter.rhythm.is_some_and(|rhythm| rhythm.plays()),
            WidgetDefinition::Contrail(SpeartestContrail { attached, .. }) | WidgetDefinition::ParticleSystem(SpeartestParticleSystem { attached, .. }) => {
                attached.as_ref().is_some_and(|attached| attached.rhythm.plays())
            }
            WidgetDefinition::LightVolume(_) => false,
        })
    }

    /// Whether the widget of `key` is a glow.
    pub(crate) fn is_glow(&self, key: PartKey) -> bool {
        self.parts.get(&key).is_some_and(|run| matches!(&*run.posed.carried.definition, WidgetDefinition::Glow(_)))
    }

    pub(crate) fn quads(&self, view: &View, out: &mut Vec<CeSprite>) {
        let screen = Screen::of(view);
        for (&key, run) in self.parts.iter().filter(|(_, run)| run.posed.shown) {
            let definition = &*run.posed.carried.definition;
            let (look, image) = match definition {
                WidgetDefinition::Glow(glow) => (&glow.look, glow.image),
                WidgetDefinition::LightVolume(volume) => (&volume.look, volume.image),
                WidgetDefinition::Lightning(lightning) => (&lightning.look, lightning.image),
                // Each part has its own.
                WidgetDefinition::Emitter(emitter) => match emitter.looks().next() {
                    Some(look) => (look, 0),
                    None => continue,
                },
                WidgetDefinition::Contrail(contrail) => (&contrail.look, contrail.image),
                WidgetDefinition::ParticleSystem(system) => match system.looks().next() {
                    Some(look) => (look, 0),
                    None => continue,
                },
            };
            let center = run.posed.origin();
            let sprite = SpriteAt { view: &screen.frame, look, image, key, center, cluster: run.posed.cluster, object: Some(run.posed.carried.at.object) };
            let start = out.len();
            match definition {
                WidgetDefinition::Glow(glow) => run.glow.quads(glow, &self.glow, &screen, &sprite, out),
                WidgetDefinition::LightVolume(volume) => {
                    let frame = &run.posed.frame;
                    volume.quads(&run.outputs, run.active, [frame[0], frame[1], frame[2]], &sprite, out);
                }
                WidgetDefinition::Lightning(lightning) if run.frames.len() == lightning.markers.len() => {
                    lightning.quads(&run.outputs, &run.colors, &run.frames, run.bolt_seed, &sprite, out);
                }
                WidgetDefinition::Lightning(_) => {}
                WidgetDefinition::Emitter(emitter) => run.emitter.quads(emitter, &screen, &sprite, out),
                WidgetDefinition::Contrail(contrail) => run.contrail.quads(contrail, &sprite, out),
                WidgetDefinition::ParticleSystem(system) => run.system.quads(system, &screen, &sprite, out),
            }
            // A light volume keeps its marker's point (Halo CE Sapien 0x738685,
            // stored at 0x7387A8), a lightning strip the middle of its points'
            // bounds.
            if matches!(definition, WidgetDefinition::Glow(_)) {
                sort_from_sprite_origins(&mut out[start..]);
            }
        }
    }
}

/// Halo CE Sapien sorts a glow's sprites together from the mean of their
/// origins, which each quad holds as its `center`: `build_sprite` adds each
/// origin and counts it (0x672CBF to 0x672D01), and the flush divides by the
/// count before the submit (0x6723E3, 0x672525).
fn sort_from_sprite_origins(quads: &mut [CeSprite]) {
    if quads.is_empty() {
        return;
    }
    let sum = quads.iter().fold([0.0; 3], |sum: [f32; 3], quad| std::array::from_fn(|axis| sum[axis] + quad.center[axis]));
    let middle = sum.map(|axis| axis / quads.len() as f32);
    for quad in quads {
        quad.center = middle;
    }
}

impl WidgetRun {
    fn follow_markers(&mut self, states: &ObjectStates) -> bool {
        let object = self.posed.carried.at.object;
        let permutations = &states.row(object).permutations;
        let mut changed = false;
        if self.permutations.as_ref().is_none_or(|previous| !Arc::ptr_eq(previous, permutations)) {
            self.permutations = Some(Arc::clone(permutations));
            let previous = std::mem::take(&mut self.markers);
            let model = states.objects().model_of(object);
            let find = |name: &str, most: u8, missing: MarkerFallback| {
                let rule = MarkerRule { empty: MarkerFallback::Origin, missing, most };
                model.map_or_else(|| ObjectModel::default().find(object, name, permutations, &rule),
                    |model| model.find(object, name, permutations, &rule))
            };
            match &*self.posed.carried.definition {
                WidgetDefinition::Glow(glow) => self.markers.extend(find(&glow.marker, glow.most_markers, MarkerFallback::Origin)),
                WidgetDefinition::LightVolume(_) => {}
                WidgetDefinition::Contrail(SpeartestContrail { attached, .. }) => {
                    let marker = attached.as_ref().map_or("", |attached| &attached.marker);
                    self.markers.extend(find(marker, contrail_speartest::MOST_LINES, MarkerFallback::None));
                }
                WidgetDefinition::ParticleSystem(SpeartestParticleSystem { attached, .. }) => {
                    let marker = attached.as_ref().map_or("", |attached| &attached.marker);
                    self.markers.extend(find(marker, particle_system_speartest::MOST_MARKERS, MarkerFallback::None));
                }
                WidgetDefinition::Emitter(emitter) => {
                    self.locations.clear();
                    for (at, location) in (0u16..).zip(&emitter.locations) {
                        let found = find(&location.marker, u8::MAX, MarkerFallback::None);
                        self.locations.extend(found.iter().map(|_| at));
                        self.markers.extend(found);
                    }
                }
                WidgetDefinition::Lightning(lightning) => {
                    for (index, marker) in lightning.markers.iter().enumerate() {
                        let missing = if index == 0 { MarkerFallback::None } else { MarkerFallback::Origin };
                        let Some(at) = find(&marker.marker, 1, missing).into_iter().next() else { break };
                        self.markers.push(at);
                    }
                }
            }
            changed = self.markers != previous;
        }
        self.frames.clear();
        self.frames.extend(self.markers.iter().map(|marker| states.marker(marker)));
        changed
    }
}

#[cfg(test)]
mod lightning_tests;
