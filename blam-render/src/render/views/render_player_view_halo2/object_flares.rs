//! Placing a Halo 2 level's lens flares: a material and a placeholder
//! instance per reflection, and for an object's flares what a view must
//! have collected to submit them. The level build places every flare here,
//! and a live edit (`followers`) those of an object it built again.

use blam_sim::objects::light_locations::LightOwner;
use blam_sim::objects::lights_halo2::H2FlareSubmitter;
use blam_sim::objects::object_attachments_halo2::{Halo2LightDefinition, halo2_light_load};
use blam_sim::render::render_lens_flares_halo2::{LensFlareDefinition, halo2_lens_flare_load, object_flares};
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

use super::*;
use crate::render::render_lens_flares_halo2::{H2FlareSource, H2FlareSubmission, H2LensFlareMaterial, SPRITE_CORNERS};

/// Objects' flares at rest (`render_lens_flares_halo2::object_flares`),
/// placed.
#[derive(Default)]
pub(super) struct H2ObjectFlares {
    pub(super) sources: Vec<H2ObjectFlare>,
    /// Each source's submission and what collects it.
    pub(super) submissions: Vec<Arc<H2FlareSubmission>>,
    pub(super) collected: Vec<H2CollectedFlare>,
    /// Each reflection's source and instance.
    pub(super) reflections: Vec<(usize, u32)>,
}

/// Places flares at the end of a scene, each definition read once.
pub(super) struct FlarePlacer<'a> {
    tag_source: &'a TagSource,
    provider: BackendTags,
    /// The kit's executables, which hold the lens flare blob: without them
    /// no flare is placed.
    library: Option<&'a Library>,
    definitions: HashMap<String, Option<Arc<LensFlareDefinition>>>,
    lights: HashMap<String, Option<Halo2LightDefinition>>,
    warnings: Vec<String>,
    notes: Vec<String>,
}

impl<'a> FlarePlacer<'a> {
    pub(super) fn new(tag_source: &'a TagSource, provider: BackendTags, library: Option<&'a Library>) -> Self {
        Self { tag_source, provider, library, definitions: HashMap::new(), lights: HashMap::new(), warnings: Vec::new(), notes: Vec::new() }
    }

    /// `flare`'s definition; none, noted, for one that does not read.
    pub(super) fn definition(&mut self, flare: &TagReference) -> Option<Arc<LensFlareDefinition>> {
        let (provider, notes) = (&self.provider, &mut self.notes);
        self.definitions
            .entry(flare.path.to_ascii_lowercase())
            .or_insert_with(|| match halo2_lens_flare_load(provider, flare) {
                Ok(definition) => Some(Arc::new(definition)),
                Err(why) => {
                    notes.push(why);
                    None
                }
            })
            .clone()
    }

    /// `source`'s flare placed: its submission, and the instance of each
    /// reflection.
    pub(super) fn place(&mut self, scene: &mut Scene, source: H2FlareSource, definition: &Arc<LensFlareDefinition>) -> (Arc<H2FlareSubmission>, Vec<u32>) {
        let submission = H2FlareSubmission::new(source, Arc::clone(definition));
        let mut instances = Vec::new();
        if let Some(library) = self.library {
            for reflection in 0..definition.reflections.len() {
                match H2LensFlareMaterial::with_submission(library, self.tag_source, Arc::clone(&submission), reflection) {
                    Ok(material) => instances.push(flare_instance(scene, material)),
                    Err(why) => self.notes.push(format!("lens flare: {why}")),
                }
            }
        }
        (submission, instances)
    }

    /// The flares `record`'s object, `owner` as a view collects it, submits
    /// at rest, after those of `out`: its `lens_flare` attachments
    /// (`render_submit.cpp` S 0x8208A0), its lights'
    /// (`light_submit_lens_flares` S 0x9F7E00) and its effects' `lens_flare`
    /// parts, at the rest pose's markers.
    pub(super) fn object(&mut self, scene: &mut Scene, record: &H2ObjectRecord, owner: LightOwner, out: &mut H2ObjectFlares) {
        if self.library.is_none() {
            return;
        }
        for flare in object_flares(record.object, &record.light.flares, record.light.rows.as_deref(), &record.transform, record.state.as_deref()) {
            let collector = match &flare.submitter {
                H2FlareSubmitter::Object => H2FlareCollector::Object(owner),
                H2FlareSubmitter::Effect => H2FlareCollector::Always,
                H2FlareSubmitter::Light(path) => {
                    let (provider, warnings) = (&self.provider, &mut self.warnings);
                    let light = self.lights.entry(path.to_ascii_lowercase()).or_insert_with(|| {
                        let tag = TagReference { group: Some(u32::from_be_bytes(*b"ligh")), path: path.clone() };
                        halo2_light_load(provider, &tag, warnings)
                    });
                    // An unattached light has no object to fall back on.
                    let attached = record.light.flares.get(flare.flare).is_some_and(|at| at.attached());
                    let collected = light.as_ref().and_then(|light| light.flare_light(flare.submit.position, flare.submit.forward, None, attached.then_some(owner)));
                    let Some(collected) = collected else { continue };
                    H2FlareCollector::Light(collected)
                }
            };
            let Some(definition) = self.definition(&flare.submit.flare) else { continue };
            let (submission, instances) = self.place(scene, H2FlareSource::Light(flare.submit.clone()), &definition);
            let source = out.sources.len();
            out.reflections.extend(instances.into_iter().map(|instance| (source, instance)));
            out.collected.push(H2CollectedFlare { collector, object: u32::try_from(record.object).ok() });
            out.submissions.push(submission);
            out.sources.push(flare);
        }
    }

    /// What could not be placed, and why.
    pub(super) fn into_notes(self) -> Vec<String> {
        let mut notes = self.notes;
        notes.extend(self.warnings.into_iter().take(8).map(|w| format!("object flares: {w}")));
        notes
    }
}

/// One reflection's material, its placeholder sprite mesh (the stage sets
/// the corners) and its instance, for a sky's flare and a light's alike.
fn flare_instance(scene: &mut Scene, material: H2LensFlareMaterial) -> u32 {
    scene.materials.push(MaterialEntry { passes: Arc::new(material) });
    let id = MaterialId(scene.materials.len() as u32 - 1);
    let mut desc = crate::effects::effects::placeholder_mesh(SPRITE_CORNERS as u32, id, [0.0; 3], Aabb { min: [-1.0e6; 3], max: [1.0e6; 3] });
    for part in &mut desc.parts {
        part.kind = PartKind::Opaque;
        part.sort = None;
    }
    scene.meshes.push(MeshEntry { desc });
    scene.instances.push(Instance {
        mesh: MeshId(scene.meshes.len() as u32 - 1),
        transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: H2_SCREEN,
        pick: PickId::NONE,
    });
    scene.instances.len() as u32 - 1
}
