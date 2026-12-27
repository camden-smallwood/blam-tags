//! One shader changed: the materials made from it, made again, and nothing
//! else of the world.
//!
//! Every material remembers the shader it was made from ([`MaterialOrigin`]).
//! An edit asks those it can concern for themselves again
//! ([`Gen3Material::again`], [`Dx9Material::again`]). They keep every pass whose
//! request is the same and every texture whose key is, so a number costs its
//! bytes and a blend mode its pipelines. The caller swaps what comes out in
//! one edit of the world: meshes, instances and light stay as they are.

use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use blam_shade::shader_library::ShaderSession;
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::{SurfaceShader, embedded_shader, geometry_shader};
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::render_method::GlobalRenderMethodFlags;
use blam_tags::{ChangedParts, TagChange, TagFieldPath, TagKey, TagReadList, TagReferenceAt};

use crate::cache::texture_cache::TextureKey;
use crate::main::load_pool::panic_detail;
use crate::render::render_lightmap_shadows_dx9::ShadowEntries;
use crate::render::render_world::LevelAssets;
use crate::render_methods::dressed::Dressed;
use crate::render_methods::dx9_material::Dx9Material;
use crate::render_methods::gen3_material::{Gen3Material, MaterialChange};
use crate::render_methods::material_build::{MaterialBuild, request_ahead};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, MaterialPasses};
use crate::render_methods::shader_pass::ShaderPass;

/// Where a world's material came from: the shader as its slot names it, or the
/// tag that holds the shader in one of its structs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MaterialOrigin {
    pub shader: TagKey,
    pub place: MethodPlace,
}

/// What an edit of tags does to the materials of a world.
pub struct MaterialRefresh {
    /// By material id.
    pub replaced: Vec<(MaterialId, MaterialEntry)>,
    /// The largest change among them, those included that wait for the settled
    /// edit; `Sorting` tells the world to build its part lists again. Of an
    /// edit that is not settled, everything was taken in if this is less than
    /// `Passes`.
    pub change: MaterialChange,
    /// The change is not one of shaders only (a BSP, a model, a lightmap): the
    /// caller takes its own path.
    pub beyond: bool,
    /// Why materials stay as they were. What the builders have to say is in
    /// the job's report.
    pub notes: Vec<Arc<str>>,
}

/// The materials of `world` whose shader is another one after `change`, made
/// again. For a worker thread. The caller applies the result as
/// `WorldEdit::materials` in one step, so no picture mixes old and new.
///
/// `read` is what the world was made from. While `change` is not settled only
/// values and textures are done; a pass waits, and the old material stays.
/// A shader that can no longer be made keeps its material and gives a note, as
/// Sapien keeps the loaded tag when reading it again fails (Halo 3
/// `0x1405E10C0`).
pub fn refresh_materials(cx: &MaterialBuild<'_>, world: &LevelAssets, read: &TagReadList, change: &TagChange) -> MaterialRefresh {
    let mut refresh = MaterialRefresh { replaced: Vec::new(), change: MaterialChange::None, beyond: false, notes: Vec::new() };
    // The end of a run of unsettled edits has the version of the last of them.
    // What had to wait then is done now, whether or not that version was noted.
    let concerns_world = if change.settled { read.get(&change.tag).is_some() } else { read.affected_by(change) };
    if matches!(change.parts, ChangedParts::Nothing) || !concerns_world {
        return refresh;
    }
    let Some(edited) = Edited::of(cx.tags, world, change) else {
        refresh.beyond = read.affected_by(change);
        return refresh;
    };
    if edited == Edited::Bitmap {
        cx.textures.changed(&change.tag);
    }

    // The cubes are the world's, made with its load.
    refresh.beyond |= edited == Edited::Bitmap && world.cubes.uses_bitmap(&change.tag);
    let mut job = Job { cx, edited, tag: &change.tag, concerned: HashMap::new(), shaders: HashMap::new(), remade: HashMap::new() };
    let mut notes: BTreeSet<Arc<str>> = BTreeSet::new();
    let mut used = false;
    for (id, entry) in (0u32..).zip(&world.materials) {
        if cx.tags.is_cancelled() {
            break;
        }
        if edited == Edited::Bitmap && place_uses_bitmap(&*entry.passes, &change.tag) {
            // A BSP page was loaded with the place. Rebuilding its shaders
            // alone would keep the old picture in their shared inputs.
            refresh.beyond = true;
        }
        let Some(origin) = &entry.origin else {
            // One shader of the engine has no tag it could be made from again.
            refresh.beyond |= edited == Edited::Text && engine_shader_is_old(&*entry.passes, cx.shaders);
            continue;
        };
        if !job.concerns(origin) {
            continue;
        }
        used = true;
        // One bad tag should cost its own material, not the batch.
        let remade = catch_unwind(AssertUnwindSafe(|| job.again(entry, origin)))
            .unwrap_or_else(|panic| Err(format!("{}: reading this shader crashed: {}", origin.shader.name, panic_detail(panic.as_ref())).into()));
        let (passes, what) = match remade {
            Ok(Some(remade)) => remade,
            Ok(None) => {
                refresh.beyond = true;
                continue;
            }
            Err(why) => {
                notes.insert(why);
                continue;
            }
        };
        let wants_scope_camera = job.shaders.get(origin).map_or(entry.wants_scope_camera, |shader| wants_scope_camera(cx.game, shader));
        if what == MaterialChange::None && wants_scope_camera == entry.wants_scope_camera {
            continue;
        }
        refresh.change = refresh.change.max(what);
        if !change.settled && what >= MaterialChange::Passes {
            continue;
        }
        if what >= MaterialChange::Textures {
            request_ahead(cx.sink, &*passes);
        }
        refresh.replaced.push((MaterialId(id), MaterialEntry { passes, origin: Some(origin.clone()), wants_scope_camera }));
    }
    refresh.beyond |= match edited {
        // The text of a shader nobody here draws with changes no picture.
        Edited::Text => false,
        // The world read it, and none of its materials did.
        Edited::Shader => !used,
        Edited::Bitmap => refresh.replaced.is_empty() && cx.tags.view().read_list().get(&change.tag).is_none(),
    };
    refresh.notes.extend(notes);
    refresh
}

/// The flag `calculate Z camera`, which only a shader of Halo 3, ODST or
/// Reach can ask the scope's stage with.
fn wants_scope_camera(game: GameId, shader: &SurfaceShader) -> bool {
    let has_scope_stage = match game {
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => true,
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
    };
    match shader {
        SurfaceShader::Method(form) => has_scope_stage && form.method.flags.contains(GlobalRenderMethodFlags::CalculateZCamera),
        SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => false,
    }
}

/// An edited tag as the materials see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edited {
    /// Shader source, or a definition that source is written from: every
    /// material is asked, and those whose stages come out the same stay.
    Text,
    /// A shader or a part of one: the materials whose shader reads it.
    Shader,
    /// The textures hold a picture's version, so every material is asked.
    Bitmap,
}

/// Groups whose tags hold shader source, or decide what is written of it:
/// `hlsl_include`, `vertex_shader` and its kin, `pixel_shader` and its kin,
/// Halo 4's `material_shader` and its bank, Halo 2's `shader_pass`, and the
/// definitions and options of render methods.
const TEXT_GROUPS: [&[u8; 4]; 10] = [b"hlsl", b"vtsh", b"vrtx", b"pixl", b"glvs", b"glps", b"mats", b"mtsb", b"spas", b"rmdf"];
const OPTION_GROUP: &[u8; 4] = b"rmop";

/// The shaders themselves with all their child groups (render methods and
/// their templates, Halo 4's `material`, Halo CE's and Halo 2's `shader`), and
/// what Halo 2's are made of.
const SHADER_GROUPS: [&[u8; 4]; 7] = [b"rm  ", b"rmt2", b"mat ", b"shdr", b"shad", b"stem", b"slit"];

impl Edited {
    /// `None`: not a tag of shaders.
    fn of(tags: &Tags, world: &LevelAssets, change: &TagChange) -> Option<Self> {
        let group = change.tag.group;
        let is = |ancestor: &[u8; 4]| group == u32::from_be_bytes(*ancestor) || tags.group_is_a(group, ancestor);
        if group == TagKey::KIT_FILE || is(OPTION_GROUP) || TEXT_GROUPS.into_iter().any(is) {
            Some(Self::Text)
        } else if is(b"bitm") {
            Some(Self::Bitmap)
        } else if SHADER_GROUPS.into_iter().any(is) || only_in_shaders(world, change) {
            Some(Self::Shader)
        } else {
            None
        }
    }
}

/// Whether the change of a tag that is no shader lies wholly in the shaders it
/// holds (a particle's own render method).
fn only_in_shaders(world: &LevelAssets, change: &TagChange) -> bool {
    let ChangedParts::Fields(fields) = &change.parts else { return false };
    let mut places: Vec<TagFieldPath> = Vec::new();
    for origin in world.materials.iter().filter_map(|entry| entry.origin.as_ref()).filter(|origin| origin.shader == change.tag) {
        if let MethodPlace::Embedded(place) = &origin.place
            && let Some(place) = place.parse::<TagFieldPath>().ok()
            && !places.contains(&place)
        {
            places.push(place);
        }
    }
    !fields.is_empty() && fields.iter().all(|field| places.iter().any(|place| holds(place, field)))
}

/// Whether `field` is `place` or lies in it. A place names its fields without
/// their positions, a change with them.
fn holds(place: &TagFieldPath, field: &TagFieldPath) -> bool {
    place.segments.len() <= field.segments.len()
        && place.segments.iter().zip(&field.segments).all(|(own, other)| {
            own.name == other.name && own.index == other.index && (own.ordinal.is_none() || other.ordinal.is_none() || own.ordinal == other.ordinal)
        })
}

/// A material made again and what that took. `None`: of a kind that cannot be.
type Remade = Option<(Arc<dyn MaterialPasses>, MaterialChange)>;

/// One edit's questions, each asked once. The tables are for lookup alone:
/// nothing is done in their order.
struct Job<'a, 'b> {
    cx: &'a MaterialBuild<'b>,
    edited: Edited,
    tag: &'a TagKey,
    concerned: HashMap<&'a MaterialOrigin, bool>,
    shaders: HashMap<&'a MaterialOrigin, SurfaceShader>,
    /// By the old material's address: one that stands in several places comes
    /// out as one again. The world holds them all while the job runs.
    remade: HashMap<*const (), Result<Remade, Arc<str>>>,
}

impl<'a> Job<'a, '_> {
    fn concerns(&mut self, origin: &'a MaterialOrigin) -> bool {
        match self.edited {
            Edited::Text | Edited::Bitmap => true,
            Edited::Shader => {
                origin.shader == *self.tag
                    || *self.concerned.entry(origin).or_insert_with(|| {
                        // A reader of its own: what it finds is no news of this
                        // edit, and its list names this one shader's tags alone.
                        let tags = self.cx.tags.kit().tags();
                        shader_of(&tags, origin);
                        tags.finish().get(self.tag).is_some()
                    })
            }
        }
    }

    fn again(&mut self, entry: &MaterialEntry, origin: &'a MaterialOrigin) -> Result<Remade, Arc<str>> {
        let tags = self.cx.tags;
        let shader = self.shaders.entry(origin).or_insert_with(|| shader_of(tags, origin)).clone();
        if let SurfaceShader::Failed { why, .. } = &shader {
            return Err(why.clone());
        }
        self.remake(&entry.passes, &shader)
    }

    fn remake(&mut self, old: &Arc<dyn MaterialPasses>, shader: &SurfaceShader) -> Result<Remade, Arc<str>> {
        let address = Arc::as_ptr(old).cast::<()>();
        if let Some(known) = self.remade.get(&address) {
            return known.clone();
        }
        let material: &dyn Any = &**old;
        let remade: Result<Remade, Arc<str>> = if let Some(surface) = material.downcast_ref::<Gen3Material>() {
            surface.again(self.cx, shader).map(|(new, change)| Some(with_pictures(&**old, new, change))).map_err(Arc::from)
        } else if let Some(surface) = material.downcast_ref::<Dx9Material>() {
            surface.again(self.cx, shader).map(|(new, change)| Some(with_pictures(&**old, new, change))).map_err(Arc::from)
        } else if let Some(shadows) = material.downcast_ref::<ShadowEntries>() {
            self.remake(&shadows.inner, shader).map(|inner| {
                let (inner, change) = inner?;
                if change == MaterialChange::None {
                    return Some((old.clone(), change));
                }
                let (wrapped, changed_entries) = shadows.around(inner)?;
                Some((wrapped, if changed_entries { change.max(MaterialChange::Passes) } else { change }))
            })
        } else if let Some(dressed) = material.downcast_ref::<Dressed>() {
            self.remake(&dressed.inner, shader).map(|inner| {
                inner.map(|(inner, change)| match change {
                    MaterialChange::None => (old.clone(), change),
                    MaterialChange::Values | MaterialChange::Textures | MaterialChange::Passes | MaterialChange::Sorting => {
                        let dressed: Arc<dyn MaterialPasses> = dressed.around(inner);
                        (dressed, change)
                    }
                })
            })
        } else {
            Ok(None)
        };
        self.remade.insert(address, remade.clone());
        remade
    }
}

/// A picture whose pixels are other ones is no change of the shader, but the
/// material binds it by another key.
fn with_pictures(old: &dyn MaterialPasses, new: Arc<dyn MaterialPasses>, change: MaterialChange) -> (Arc<dyn MaterialPasses>, MaterialChange) {
    let pictures = |material: &dyn MaterialPasses| {
        let mut keys: Vec<TextureKey> = Vec::new();
        material.images(&mut |texture, _| keys.push(texture.key.clone()));
        keys
    };
    let change = if change == MaterialChange::None && pictures(old) != pictures(&*new) { MaterialChange::Textures } else { change };
    (new, change)
}

fn place_uses_bitmap(material: &dyn MaterialPasses, tag: &TagKey) -> bool {
    let kind: &dyn Any = material;
    kind.downcast_ref::<Gen3Material>().is_some_and(|surface| surface.place_uses_bitmap(tag))
        || kind.downcast_ref::<Dressed>().is_some_and(|dressed| place_uses_bitmap(&*dressed.inner, tag))
        || kind.downcast_ref::<ShadowEntries>().is_some_and(|shadows| shadows.uses_bitmap(tag) || place_uses_bitmap(&*shadows.inner, tag))
}

fn shader_of(tags: &Tags, origin: &MaterialOrigin) -> SurfaceShader {
    match &origin.place {
        MethodPlace::Tag => geometry_shader(tags, Some(TagReferenceAt { group: origin.shader.group, name: origin.shader.name.as_str() })),
        MethodPlace::Embedded(_) => embedded_shader(tags, &origin.shader, &origin.place),
    }
}

/// Whether a material is one shader of the engine whose source gives another
/// text now.
fn engine_shader_is_old(material: &dyn MaterialPasses, shaders: &ShaderSession) -> bool {
    let kind: &dyn Any = material;
    if let Some(pass) = kind.downcast_ref::<ShaderPass>() {
        return pass.outdated(shaders);
    }
    kind.downcast_ref::<Dressed>().is_some_and(|dressed| engine_shader_is_old(&*dressed.inner, shaders))
}
