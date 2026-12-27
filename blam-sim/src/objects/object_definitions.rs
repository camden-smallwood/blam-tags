//! What one object definition gives its objects, in every game: its model with
//! regions, markers and skeleton, its variants and their children, its spheres
//! and distances, what it carries, how it is lit and what shadow it casts (Ares
//! `objects/object_definitions`, `models/models.cpp`). Read once for each state
//! of its tag and shared by level and object preview.
//!
//! The load steps `object_postprocess` and `model_postprocess` run here, each
//! part where its value is made: the spheres in
//! [`object_bounds`](crate::objects::object_bounds), the distances in
//! [`object_distances`](crate::objects::object_distances), the imposter of
//! Reach and later in `object_definitions_reach.rs`. Nobody applies a game's
//! default or factor to a value of the definition again.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, compose, frame};
use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::{RenderModel, TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::devices::devices::DeviceDefinition;
use crate::effects::cheap_particles_reach::CheapEmitterDefinition;
use crate::effects::effects::definition::AttachedEffects;
use crate::effects::effects::projectiles::ProjectileDefinition;
use crate::effects::particles::jetwash::JetwashDefinition;
use crate::effects::screen_effect::ScreenEffectDefinition;
use crate::game::game_rules::GameRules;
use crate::items::equipment::EquipmentDefinition;
use crate::items::weapons::WeaponDefinition;
use crate::math::random_math::Random;
use crate::models::imposter_models_reach::ImposterGeometry;
use crate::models::model_definitions::read_region_sort;
use crate::models::model_definitions_halo2::{OverlayShader, read_overlay_shaders};
use crate::models::models::{ModelVariant, VariantChoice, VariantRegion, VariantRoll, read_model_variants, read_variant_instances};
use crate::effects::lens_flares_speartest::{AttachedLight, Rhythm};
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::models::render_models::{node_world_transforms, skeleton_nodes};
use crate::objects::antennas::AntennaDefinition;
use crate::objects::cloth::ClothDefinition;
use crate::objects::damage_reach::ShieldImpactRule;
use crate::objects::light_definitions::LightDefinition;
use crate::objects::object_bounds::{BoundsUse, ObjectBounds};
use crate::objects::object_change_colors::ChangeColors;
use crate::objects::object_distances::ObjectDistances;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_functions::read::ObjectFunctions;
use crate::objects::object_functions::shield::ObjectShieldRules;
use crate::objects::object_lighting_flags::ObjectLightingFlags;
use crate::objects::object_markers_halo1::in_search_order;
use crate::objects::object_placement::ObjectType;
use crate::objects::object_rules::VariantRule;
use crate::objects::object_types::object_type_from_group_tag;
use crate::objects::placed_state::Life;
use crate::objects::widgets_halo1::WidgetDefinition;
use crate::objects::{object_definitions_halo1, object_definitions_reach, object_definitions_speartest};
use crate::physics::havok_broadphase_halo3::{PhysicsModel, VariantPermutation, read_first_variant_region, read_physics_model};
use crate::render::render_lightmap_shadows::ShadowCasterRules;
use crate::tag_files::{LoadedTag, Tags};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::units::units::UnitDefinition;

//================================================================================
// The definition
//================================================================================

/// What one object definition gives its objects. It holds no tag, no index into
/// a table and nothing of a placement.
///
/// A `.model` has one too, for whoever opens it alone: a
/// [`Placeholder`](ObjectType::Placeholder) with what the model itself says and
/// nothing of an object's tag.
#[derive(Debug, Clone)]
pub struct ObjectDefinition {
    pub tag: TagReference,
    pub game: GameId,
    pub kind: ObjectType,
    /// What it draws. `None`: the tag names no model, or the model did not
    /// load, which the load report says.
    pub model: Option<Arc<ObjectModel>>,
    /// Drawn in place of `model` far away.
    pub far_model: Option<FarModel>,
    /// Halo 2: the shaders that `model` is drawn again with, in the game's
    /// order.
    pub overlays: Vec<OverlayShader>,
    pub distances: ObjectDistances,
    /// The sphere of a placement, and that of its lighting. Equal in every
    /// game but Halo CE, which carries lighting's by the model's first node.
    pub bounds: ObjectBounds,
    pub lighting_bounds: ObjectBounds,
    /// The sphere a view tests, around the first node.
    pub cull_bounds: ObjectBounds,
    /// The sphere a moving light tests.
    pub light_receive_bounds: ObjectBounds,
    /// `attach to clusters by dynamic sphere` of Halo 2, Halo 3 and ODST: the
    /// object is listed in clusters, and tested by views, by
    /// [`Self::light_receive_bounds`] (Halo 2 Sapien 0x9C7870, Halo 3 Sapien
    /// 0x140946DA0).
    pub attaches_by_light_sphere: bool,
    pub default_variant: String,
    /// In the tag's order, what they take from their parents merged in, every
    /// permutation with its probability. Empty in Halo CE, where a variant is
    /// the number a permutation's name ends in.
    pub variants: Vec<ModelVariant>,
    /// Whether a variant name the model lacks takes `default_variant`; else
    /// such an object has no variant.
    pub unknown_variant_takes_default: bool,
    /// The model's block `region sort`: region names in drawing order. Empty:
    /// none.
    pub region_sort: Arc<[String]>,
    /// For each of `variants`, the render model's instances that its instance
    /// group chooses.
    pub variant_instances: Vec<u128>,
    /// For each of `variants`, the objects it creates with its own.
    pub variant_objects: Vec<Vec<VariantObject>>,
    pub change_colors: ChangeColors,
    pub attachments: Vec<ObjectAttachment>,
    pub functions: Option<Arc<ObjectFunctions>>,
    /// Reach on: what its engines' and muzzles' blasts throw up.
    pub jetwash: Vec<Arc<JetwashDefinition>>,
    pub shadow: ObjectShadow,
    /// It moves before the others in a tick (`early mover`).
    pub early_mover: bool,
    /// Scenery's `use complex activation`: active with any cluster it reaches.
    pub complex_activation: bool,
    pub lighting: ObjectLightingFlags,
    pub collision: Option<TagReference>,
    pub physics: Option<TagReference>,
    pub cloths: Vec<Arc<ClothDefinition>>,
    pub antennas: Vec<Arc<AntennaDefinition>>,
    /// Halo CE's glows, light volumes and lightnings.
    pub widgets: Vec<Arc<WidgetDefinition>>,
    pub shield: Option<ObjectShieldRules>,
    pub shield_impact: ShieldImpactRule,
    /// Halo CE: the regions of `model` that go with the shield.
    pub shield_regions: Vec<u16>,
    pub camo: Option<CamoRules>,
    /// What only one type of object has.
    pub role: ObjectRole,
    /// Worked out when somebody asks: most objects of a level start none.
    pub effects: AttachedEffects,
    /// What [`Self::carried_function_names`] gives.
    pub function_names: Vec<FunctionName>,
}

/// What only one type of object has.
#[derive(Debug, Clone)]
pub enum ObjectRole {
    Plain,
    Unit(Arc<UnitDefinition>),
    Weapon(Arc<WeaponDefinition>),
    Equipment(Arc<EquipmentDefinition>),
    Device(Arc<DeviceDefinition>),
    Projectile(Arc<ProjectileDefinition>),
    /// With its physics where it is a Halo 3 or ODST crate that stores no
    /// radius: such a crate's sphere is worked out for each placement.
    Crate(Option<Arc<CratePhysics>>),
}

/// The model of an object far away.
#[derive(Debug, Clone)]
pub struct FarModel {
    pub model: Arc<ObjectModel>,
    pub kind: FarModelKind,
}

#[derive(Debug, Clone)]
pub enum FarModelKind {
    /// Halo 3 and ODST: another render model.
    LodRenderModel,
    /// Reach and later: a mesh with its look baked into the vertices. The nodes
    /// of its [`FarModel::model`] are those its vertices name.
    Imposter(Arc<ImposterGeometry>),
}

/// An object that a variant creates with its own (`model_variant_object`),
/// `child_marker` on `parent_marker`.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantObject {
    pub parent_marker: String,
    pub child_marker: String,
    /// Empty: the child's own default.
    pub child_variant: String,
    pub child: TagReference,
}

/// A crate's physics model and, by region name, what its model's first variant
/// says of the region (the records of the permutation sort, `0x140A7AE40`).
#[derive(Debug, Clone, Default)]
pub struct CratePhysics {
    pub model: PhysicsModel,
    pub first_variant: Vec<(String, Option<Vec<VariantPermutation>>)>,
}

/// One entry of an object's `attachments`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectAttachment {
    /// In the tag's block, entries without a tag counted.
    pub index: u16,
    pub tag: TagReference,
    /// The marker's name without the comment that follows it in some of Halo
    /// 2's tags; empty is a name of its own kind (`MarkerRule`).
    pub marker: String,
    pub primary_scale: FunctionName,
    pub secondary_scale: FunctionName,
    /// Which change color tints it.
    pub change_color: Option<u8>,
    /// Reach on, `force always on`: it is there whether its function is active
    /// or not.
    pub force_on: bool,
    pub policy: AttachmentPolicy,
    /// The 1999 Halo CE: what it makes of `tag`.
    pub speartest: Option<SpeartestAttachment>,
}

/// What an attachment of the 1999 Halo CE names, and how it plays it. One can
/// name both, and is two here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeartestAttachment {
    Light(AttachedLight),
    /// An effect, over and over.
    Effect(Rhythm),
    /// A contrail or a particle system, with its density at a magnitude of 0
    /// and of 1.
    Scaled { rhythm: Rhythm, scale: [f32; 2] },
}

/// When an attachment is there at all. No game's `attachments` say it: a
/// light's own tag does (`always on for weapon`), and who hangs the light
/// fills it in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttachmentPolicy {
    pub always_on_for_weapon: bool,
    pub campaign_only: bool,
    pub multiplayer_only: bool,
}

/// Whose camouflage an object wears and which function says how much of it.
#[derive(Debug, Clone, PartialEq)]
pub struct CamoRules {
    /// The tag with the look, where that is not in the object's shaders.
    pub tag: Option<TagReference>,
    pub amount: FunctionName,
    /// Halo 2: a model with `active camo always on` wears this much, whatever
    /// the function says.
    pub always: Option<f32>,
}

impl CamoRules {
    /// `None`: it has no camouflage of its own. Halo 2 gives one to bipeds and
    /// vehicles, and to any object whose model is always camouflaged (MCC
    /// Sapien 0x81D150). The 1999 Halo CE has none.
    fn read(game: GameId, kind: ObjectType, model: Option<&TagStruct<'_>>) -> Option<Self> {
        if game == GameId::HaloCeSpeartest {
            return None;
        }
        let always = game == GameId::Halo2 && model.is_some_and(|model| model.has_flag("flags", "active camo always on"));
        if game == GameId::Halo2 && !always && !matches!(kind, ObjectType::Biped | ObjectType::Vehicle) {
            return None;
        }
        let in_globals = match game {
            GameId::HaloCe | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => true,
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => false,
        };
        let globals = || TagReference { group: Some(u32::from_be_bytes(*b"matg")), path: r"globals\globals".to_owned() };
        Some(Self { tag: in_globals.then(globals), amount: FunctionName::of("active_camouflage"), always: always.then_some(0.99) })
    }
}

impl ObjectDefinition {
    /// Whether it wears the camouflage of the object it hangs on, where it has
    /// none of its own.
    ///
    /// Halo CE draws what hangs on an object with that object's camouflage (MCC
    /// Sapien 0x5E72C0: the effect goes down with the call at 0x5E7863, and
    /// 0x5E7514 puts a unit's own in its place). Halo 2 submits an object's
    /// children inside its camouflaged submission, with its shader and amount
    /// (MCC Sapien 0x672B87, 0x672D03 to 0x672DFD), but for a weapon whose
    /// `multiplayer weapon type` is not `none` (0x674660), which loses both
    /// (0x672D2B to 0x672D49).
    pub fn wears_parents_camouflage(&self) -> bool {
        match self.game {
            GameId::HaloCe => true,
            GameId::Halo2 => !self.is_multiplayer_objective(),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved
            | GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest => false,
        }
    }

    /// Whether it is a weapon with a `multiplayer weapon type`.
    pub fn is_multiplayer_objective(&self) -> bool {
        matches!(&self.role, ObjectRole::Weapon(weapon) if weapon.multiplayer_objective)
    }

    /// The variant `name` picks (`object_lookup_variant_index_from_name`, Ares
    /// `objects.cpp:3804`, Halo 2 0x9C76D0; `model_find_variant_by_name`, Halo
    /// 2 0x61E300, Reach 0x140460280): an empty name takes `default_variant`,
    /// and if that is empty too the first variant; any other name its variant.
    /// A name the model lacks is no variant, or `default_variant` (Reach
    /// 0x140D44CD0).
    pub fn variant_index(&self, name: &str) -> Option<usize> {
        let find = |name: &str| {
            if name.is_empty() {
                (!self.variants.is_empty()).then_some(0)
            } else {
                self.variants.iter().position(|variant| variant.name.eq_ignore_ascii_case(name))
            }
        };
        let wanted = if name.is_empty() { self.default_variant.as_str() } else { name };
        find(wanted).or_else(|| {
            let again = self.unknown_variant_takes_default && !wanted.is_empty();
            again.then(|| find(&self.default_variant)).flatten()
        })
    }

    pub fn variant(&self, name: &str) -> Option<&ModelVariant> {
        self.variants.get(self.variant_index(name)?)
    }

    /// The name of the variant that `name` picks, empty for none: what a change
    /// color's permutations are for (Ares `objects.cpp:6042`).
    pub fn variant_name(&self, name: &str) -> &str {
        self.variant(name).map_or("", |variant| variant.name.as_str())
    }

    /// The objects that the variant `name` picks creates.
    pub fn variant_children(&self, name: &str) -> &[VariantObject] {
        self.variant_index(name).and_then(|index| self.variant_objects.get(index)).map_or(&[], Vec::as_slice)
    }

    /// Every function that something of this definition reads by its name:
    /// attachments, the lights, screen effects and particle emitters among
    /// them, change colors and camouflage. Each once, in that order.
    pub fn carried_function_names(&self) -> &[FunctionName] {
        &self.function_names
    }

    /// What an object that draws `drawn` draws once its shield is gone, as that
    /// of a unit placed dead is: the second permutation of each of
    /// `shield_regions` (Sapien 0x5477C0, 0x5AB370).
    pub fn without_shield(&self, drawn: Arc<[Option<u16>]>) -> Arc<[Option<u16>]> {
        if self.shield_regions.is_empty() {
            return drawn;
        }
        (0u16..).zip(drawn.iter()).map(|(region, drawn)| if self.shield_regions.contains(&region) { Some(1) } else { *drawn }).collect()
    }
}

/// Whether the objects of `game` name their render model themselves, with no
/// `.model` between.
fn names_render_model(game: GameId) -> bool {
    matches!(game, GameId::HaloCe | GameId::HaloCeSpeartest)
}

/// Why an opened object or `.model` (`tag`) has nothing of its own to draw,
/// where it names no render model: an object that names no model, or a
/// `.model` without a render model. `None` where one is named (one that did not
/// load is noted where it is read), and where the game's objects draw no
/// render model tag (Campaign Evolved's Unreal meshes, Halo 5).
pub fn no_model_reason(tags: &Tags, tag: &TagReference, game: GameId) -> Option<&'static str> {
    if matches!(game, GameId::CampaignEvolved | GameId::Halo5) {
        return None;
    }
    let own = tags.tag(tag).ok()?;
    let root = own.root();
    if tag.group == Some(u32::from_be_bytes(*b"hlmt")) {
        return root.reference("render model").is_none().then_some(NO_RENDER_MODEL);
    }
    let object = object_struct(root, 0)?;
    let Some(model) = object.reference("model") else { return Some("This object references no model.") };
    // Halo CE's object names its render model itself.
    if names_render_model(game) {
        return None;
    }
    let model = tags.tag(model).ok()?;
    model.root().reference("render model").is_none().then_some(NO_RENDER_MODEL)
}

const NO_RENDER_MODEL: &str = "This model tag has no render model reference.";

/// The struct in a definition's tag that holds what every object has: the root
/// itself, or the first struct in it, and so on.
pub fn object_struct(s: TagStruct<'_>, depth: u32) -> Option<TagStruct<'_>> {
    // The 1999 Halo CE's has no sphere, and is a tag of its own.
    if s.field("model").is_some() && (s.field("bounding radius").is_some() || s.field("animation graph").is_some() && s.field("type").is_some()) {
        return Some(s);
    }
    if depth >= 4 {
        return None;
    }
    let inner = s.fields().find(|field| field.field_type() == TagFieldType::Struct)?.as_struct()?;
    object_struct(inner, depth + 1)
}

//================================================================================
// Reading it
//================================================================================

fn named(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

fn own_reference(cx: &BuildContext<'_>) -> TagReference {
    TagReference { group: Some(cx.key().group), path: cx.key().name.to_string() }
}

/// The tag being built is not what it should be.
fn unusable(cx: &BuildContext<'_>, why: impl Into<Arc<str>>) -> TagLoadError {
    let group = cx.group_name(cx.key().group);
    TagLoadError::NotUsable { file: format!("{}.{}", cx.key().name, group.as_deref().unwrap_or("object")), why: why.into() }
}

/// An object's `.model`. Halo CE has none: there the object names its render
/// model itself.
struct ModelTag(Option<LoadedTag>);

impl ModelTag {
    fn read(cx: &BuildContext<'_>, object: &TagStruct<'_>, game: GameId) -> Self {
        if names_render_model(game) {
            return Self(None);
        }
        Self(object.reference("model").and_then(|at| cx.noted(cx.tag(at))))
    }

    fn root(&self) -> Option<TagStruct<'_>> {
        self.0.as_ref().map(|tag| tag.root())
    }
}

/// Scenery's own `flags`, which are not its object's. Halo 3 has no such option.
fn complex_activation(kind: ObjectType, own: &TagStruct<'_>) -> bool {
    kind == ObjectType::Scenery
        && own.field("flags").and_then(|field| field.flag("use complex activation")).is_some_and(|flag| flag.is_set())
}

impl RuntimeTag for ObjectDefinition {
    type Params = ();
    const LAYER: u8 = layer::OBJECT;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let game = cx.game().ok_or_else(|| unusable(cx, "the kit's game is not known"))?;
        let own = cx.own()?;
        let root = own.root();
        // What a `.model` lacks of an object's fields reads as not set.
        let (kind, object, model_tag) = if cx.key().group == u32::from_be_bytes(*b"hlmt") {
            (ObjectType::Placeholder, root, ModelTag(Some(own.clone())))
        } else {
            let kind = object_type_from_group_tag(game, cx.key().group.to_be_bytes())
                .ok_or_else(|| unusable(cx, "the game has no objects of this group"))?;
            let object = object_struct(root, 0).ok_or_else(|| unusable(cx, "it holds no object"))?;
            let kind = if game == GameId::HaloCeSpeartest { object_definitions_speartest::kind(cx, &object)? } else { kind };
            (kind, object, ModelTag::read(cx, &object, game))
        };
        let model_root = model_tag.root();
        let model_root = model_root.as_ref();

        let render_model = match game {
            GameId::HaloCe | GameId::HaloCeSpeartest => object.reference("model"),
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5 => model_root.and_then(|model| model.reference("render model")),
        };
        let model = render_model.and_then(|at| {
            let loaded = match cx.runtime::<ObjectModel>(at, &()) {
                // Stock CE scenery can name a legacy `model` even though the
                // kit ships the PC `gbxmodel` at that path.
                Err(TagLoadError::NotFound { .. }) if game == GameId::HaloCe && at.group == u32::from_be_bytes(*b"mode") => {
                    cx.runtime::<ObjectModel>(TagReferenceAt { group: u32::from_be_bytes(*b"mod2"), ..at }, &())
                }
                loaded => loaded,
            };
            cx.noted(loaded)
        });
        let shown = model.as_deref();
        let bounds = |use_: BoundsUse| {
            let mut bounds = ObjectBounds::read_with_model(&object, shown, model_root, game, use_);
            if kind == ObjectType::SoundScenery
                && let Some(radius) = crate::sound::sound_scenery::loaded_bounding_radius(game)
            {
                bounds.radius = radius;
            }
            bounds
        };

        let far_model = read_far_model(cx, model_root, shown, game);
        let distances = read_distances(cx, model_root, shown, game);
        let distances = if far_model.is_some() { distances } else { distances.without_far_model() };

        // Halo CE's objects name what the later games' models do.
        let (collision, physics) = if game == GameId::HaloCe {
            (object.reference("collision model").map(named), object.reference("physics").map(named))
        } else {
            // `physics model` in Halo 2, `physics_model` since.
            let physics = |model: &TagStruct<'_>| model.reference("physics_model").or_else(|| model.reference("physics model")).map(named);
            let collision = |model: &TagStruct<'_>| model.reference("collision model").map(named);
            (model_root.and_then(collision), model_root.and_then(physics))
        };

        let mut lighting = ObjectLightingFlags::read(&root, &object, model_root, kind, game);
        if game == GameId::Halo2Amp && kind == ObjectType::Weapon {
            lighting.own_lightprobe = render_model.is_some_and(|at| names_own_lightprobe(cx, at));
        }
        let mut shield_regions = Vec::new();
        if game == GameId::HaloCe
            && let (Some(collision), Some(model)) = (&collision, shown)
            && let Some(tag) = cx.noted(cx.tag(collision))
        {
            shield_regions = object_definitions_halo1::shield_regions(&tag.root(), model);
        }

        // The rest of what hangs on an object of the 1999 build is not read.
        let (hung, attachments) = if game == GameId::HaloCeSpeartest {
            object_definitions_speartest::note_unread(cx, &object);
            (Hung::read(cx, &object, game), object_definitions_speartest::read_attachments(&object))
        } else {
            (Hung::read(cx, &object, game), read_attachments(&object, game))
        };
        let change_colors = ChangeColors::read(&root, game);
        let camo = shown.and_then(|_| CamoRules::read(game, kind, model_root));
        let function_names = function_names(cx, &attachments, &change_colors, camo.as_ref());
        let tag = own_reference(cx);

        Ok(Self {
            game,
            kind,
            far_model,
            overlays: match (game, model_root) {
                (GameId::Halo2, Some(model)) => read_overlay_shaders(model),
                _ => Vec::new(),
            },
            distances,
            bounds: bounds(BoundsUse::Placement),
            lighting_bounds: bounds(BoundsUse::Lighting),
            cull_bounds: bounds(BoundsUse::Culling),
            light_receive_bounds: bounds(BoundsUse::DynamicLight),
            attaches_by_light_sphere: object.has_flag("flags", "attach to clusters by dynamic sphere"),
            default_variant: object.string_id("default model variant").to_owned(),
            variants: model_tag.0.as_ref().map_or_else(Vec::new, |tag| read_model_variants(tag)),
            unknown_variant_takes_default: match game {
                GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => true,
                GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => false,
            },
            region_sort: model_root.map_or_else(Arc::default, read_region_sort),
            variant_instances: match (&model_tag.0, shown) {
                (Some(tag), Some(model)) if !model.instance_names.is_empty() => {
                    read_variant_instances(tag, &model.instance_names, GameRules::of(Some(game)).objects.none_instance_takes_all)
                }
                _ => Vec::new(),
            },
            variant_objects: model_root.map_or_else(Vec::new, read_variant_objects),
            change_colors,
            attachments,
            functions: ObjectFunctions::read(&root, model_root, game).map(Arc::new),
            jetwash: JetwashDefinition::read_all(&object),
            shadow: ObjectShadow::read(kind, &root, &object, model_root, game),
            early_mover: object.has_flag("flags", "early mover"),
            complex_activation: complex_activation(kind, &root),
            lighting,
            collision,
            physics,
            cloths: hung.cloths,
            antennas: hung.antennas,
            widgets: hung.widgets,
            shield: model_root.and_then(|model| ObjectShieldRules::read(model, game)),
            shield_impact: ShieldImpactRule::read(kind, model_root),
            shield_regions,
            camo,
            // Its unit or item is a tag of its own, of a format nobody reads.
            role: if game == GameId::HaloCeSpeartest { ObjectRole::Plain } else { read_role(cx, &own, &object, model_root, kind, game) },
            effects: AttachedEffects::of(tag.clone(), root),
            function_names,
            tag,
            model,
        })
    }

    fn heap_bytes(&self) -> usize {
        let texts: usize = self.attachments.iter().map(|attachment| attachment.tag.path.len() + attachment.marker.len()).sum();
        let choices = |region: &VariantRegion| size_of::<VariantRegion>() + size_of_val(region.choices.as_slice());
        let variants: usize = self.variants.iter().flat_map(|variant| &variant.regions).map(choices).sum();
        let children: usize = self.variant_objects.iter().map(|objects| size_of_val(objects.as_slice())).sum();
        texts
            + variants
            + children
            + size_of_val(self.attachments.as_slice())
            + size_of_val(self.variants.as_slice())
            + size_of_val(self.variant_instances.as_slice())
            + size_of_val(self.change_colors.initial.as_slice())
    }
}

/// What the game shows of the object far away. An object without a render model
/// has nothing it could take the place of.
fn read_far_model(cx: &BuildContext<'_>, model_root: Option<&TagStruct<'_>>, model: Option<&ObjectModel>, game: GameId) -> Option<FarModel> {
    let (model_root, model) = (model_root?, model?);
    match game {
        GameId::Halo3 | GameId::Halo3Odst => {
            let at = model_root.reference("lod_render_model")?;
            let model = cx.noted(cx.runtime::<ObjectModel>(at, &()))?;
            Some(FarModel { model, kind: FarModelKind::LodRenderModel })
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => object_definitions_reach::read_far_imposter(cx, model_root, model),
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

/// Halo CE has the distances in the render model, the later games in the
/// `.model`.
fn read_distances(
    cx: &BuildContext<'_>,
    model_root: Option<&TagStruct<'_>>,
    model: Option<&ObjectModel>,
    game: GameId,
) -> ObjectDistances {
    let sphere = ObjectBounds::of_compression_bounds(model);
    if game == GameId::HaloCe {
        // A model that didn't load is noted already.
        let gbxmodel = model.and_then(|model| cx.tag(&model.render_model).ok());
        return gbxmodel.map_or(ObjectDistances::None, |tag| ObjectDistances::read(&tag.root(), &sphere, game));
    }
    model_root.map_or(ObjectDistances::None, |root| ObjectDistances::read(root, &sphere, game))
}

pub(crate) fn read_attachments(object: &TagStruct<'_>, game: GameId) -> Vec<ObjectAttachment> {
    let read = |(index, element): (u16, TagStruct<'_>)| {
        let scale = |field: &str| match game {
            // One of the four outputs, `A out` to `D out`.
            GameId::HaloCe => match &*element.option(field) {
                "none" => FunctionName::NONE,
                output => FunctionName::of(output),
            },
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => FunctionName::of(element.string_id(field)),
        };
        let marker = element.string_id("marker");
        Some(ObjectAttachment {
            index,
            tag: named(element.reference("type")?),
            marker: marker.split_once(" #").map_or(marker, |(name, _)| name).to_owned(),
            primary_scale: scale("primary scale"),
            secondary_scale: scale("secondary scale"),
            change_color: change_color_of(&element.option("change color")),
            force_on: element.has_flag("flags", "force always on"),
            policy: AttachmentPolicy::default(),
            speartest: None,
        })
    };
    (0u16..).zip(object.elements("attachments")).filter_map(read).collect()
}

/// The change color an attachment's option names: Halo CE's letters or the
/// later games' words.
fn change_color_of(option: &str) -> Option<u8> {
    match option {
        "A" | "primary" => Some(0),
        "B" | "secondary" => Some(1),
        "C" | "tertiary" => Some(2),
        "D" | "quaternary" => Some(3),
        _ => None,
    }
}

/// What hangs from an object and moves by itself.
#[derive(Default)]
struct Hung {
    cloths: Vec<Arc<ClothDefinition>>,
    antennas: Vec<Arc<AntennaDefinition>>,
    widgets: Vec<Arc<WidgetDefinition>>,
}

impl Hung {
    /// The `widgets` of an object, and its attachments that are cloth. The
    /// widget groups without an arm are read by who runs them (Halo 2 `tdtl`,
    /// Halo 3 `lswd`) or run in no game.
    fn read(cx: &BuildContext<'_>, object: &TagStruct<'_>, game: GameId) -> Self {
        let mut hung = Self::default();
        let field = if matches!(game, GameId::HaloCe | GameId::HaloCeSpeartest) { "reference" } else { "type" };
        for at in object.elements("widgets").iter().filter_map(|widget| widget.reference(field)) {
            match &at.group.to_be_bytes() {
                b"clwd" | b"flag" => hung.cloths.extend(cx.noted(cx.runtime::<ClothDefinition>(at, &()))),
                b"ant!" => hung.antennas.extend(cx.noted(cx.runtime::<AntennaDefinition>(at, &()))),
                b"glw!" | b"mgs2" | b"elec" => hung.widgets.extend(cx.noted(cx.runtime::<WidgetDefinition>(at, &()))),
                _ => {}
            }
        }
        for at in object.elements("attachments").iter().filter_map(|attachment| attachment.reference("type")) {
            if at.group == u32::from_be_bytes(*b"clwd") {
                hung.cloths.extend(cx.noted(cx.runtime::<ClothDefinition>(at, &())));
            }
        }
        hung
    }
}

fn read_variant_objects(model: &TagStruct<'_>) -> Vec<Vec<VariantObject>> {
    let object = |object: &TagStruct<'_>| {
        Some(VariantObject {
            parent_marker: object.string_id("parent marker").to_owned(),
            child_marker: object.string_id("child marker").to_owned(),
            child_variant: object.string_id("child variant name").to_owned(),
            child: named(object.reference("child object")?),
        })
    };
    model.elements("variants").iter().map(|variant| variant.elements("objects").iter().filter_map(object).collect()).collect()
}

fn read_role(
    cx: &BuildContext<'_>,
    own: &LoadedTag,
    object: &TagStruct<'_>,
    model: Option<&TagStruct<'_>>,
    kind: ObjectType,
    game: GameId,
) -> ObjectRole {
    let root = own.root();
    match kind {
        ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant => {
            ObjectRole::Unit(Arc::new(UnitDefinition::read(own, model, kind, game, cx)))
        }
        ObjectType::Weapon => ObjectRole::Weapon(Arc::new(WeaponDefinition::read(&root, game))),
        ObjectType::Equipment => {
            EquipmentDefinition::read(&root, model, game).map_or(ObjectRole::Plain, |equipment| ObjectRole::Equipment(Arc::new(equipment)))
        }
        ObjectType::Machine
        | ObjectType::Control
        | ObjectType::Terminal
        | ObjectType::LightFixture
        | ObjectType::ArgDevice
        | ObjectType::Dispenser => ObjectRole::Device(Arc::new(DeviceDefinition::read(&root, kind, game))),
        // A projectile's flight is a form of its own, which effects ask for too.
        ObjectType::Projectile => {
            cx.noted(cx.runtime::<ProjectileDefinition>(cx.key(), &())).map_or(ObjectRole::Plain, ObjectRole::Projectile)
        }
        ObjectType::Crate => ObjectRole::Crate(read_crate_physics(cx, object, model, game)),
        ObjectType::Scenery
        | ObjectType::SoundScenery
        | ObjectType::Creature
        | ObjectType::EffectScenery
        | ObjectType::Spawner
        | ObjectType::Garbage
        | ObjectType::Placeholder => ObjectRole::Plain,
    }
}

/// The physics a crate's sphere is made of where its tag stores no radius
/// (`calculate_physics_bounding_sphere`, Halo 3 Sapien 0x1404E6AF0).
fn read_crate_physics(cx: &BuildContext<'_>, object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Option<Arc<CratePhysics>> {
    let asks = match game {
        GameId::Halo3 | GameId::Halo3Odst => object.real("bounding radius") <= 0.0,
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo2Amp
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => false,
    };
    let model = model.filter(|_| asks)?;
    let tag = cx.noted(cx.tag(model.reference("physics_model")?))?;
    let physics = read_physics_model(&tag.root());
    let first_variant = physics.regions.iter().map(|(name, _)| (name.clone(), read_first_variant_region(model, name))).collect();
    Some(Arc::new(CratePhysics { model: physics, first_variant }))
}

/// Whether one of the materials a weapon's render model lists asks for a light
/// probe of the weapon's own. The game looks at the parts the weapon draws.
fn names_own_lightprobe(cx: &BuildContext<'_>, render_model: TagReferenceAt<'_>) -> bool {
    let Some(tag) = cx.noted(cx.tag(render_model)) else { return false };
    let materials = tag.root().elements("materials");
    let mut materials = materials.iter().filter_map(|material| material.reference("render method"));
    materials.any(|at| {
        at.group == u32::from_be_bytes(*b"mat ")
            && cx.noted(cx.tag(at)).is_some_and(|material| material.root().has_flag("flags", "allways own lightprobe (weapons only)"))
    })
}

/// [`ObjectDefinition::carried_function_names`]. An attached tag that didn't
/// load is noted by who hangs it.
fn function_names(cx: &BuildContext<'_>, attachments: &[ObjectAttachment], colors: &ChangeColors, camo: Option<&CamoRules>) -> Vec<FunctionName> {
    let mut names = Vec::new();
    for attachment in attachments {
        names.extend([attachment.primary_scale, attachment.secondary_scale]);
        let tag = &attachment.tag;
        match tag.group.map(u32::to_be_bytes).as_ref() {
            Some(b"ligh") if attachment.speartest.is_none() => {
                if let Ok(light) = cx.runtime::<LightDefinition>(tag, &()) {
                    names.extend(light.function_names().iter().copied());
                }
            }
            Some(b"sefc") => {
                if let Ok(screen) = cx.runtime::<ScreenEffectDefinition>(tag, &()) {
                    let falloffs = screen.effects.iter().filter_map(|effect| effect.object_falloff.as_ref());
                    names.extend(falloffs.flat_map(|falloff| [falloff.input, falloff.range]));
                }
            }
            Some(b"cpem") => {
                if let Ok(emitter) = cx.runtime::<CheapEmitterDefinition>(tag, &()) {
                    names.extend([emitter.input, emitter.range]);
                }
            }
            _ => {}
        }
    }
    names.extend(colors.functions.iter().flatten().flat_map(|function| [function.scale_by, function.darken_by]));
    names.extend(camo.map(|camo| camo.amount));
    let mut once: Vec<FunctionName> = Vec::with_capacity(names.len());
    for name in names {
        if !name.is_none() && !once.contains(&name) {
            once.push(name);
        }
    }
    once
}

//================================================================================
// Its shadow
//================================================================================

/// An object's `lightmap shadow mode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightmapShadowMode {
    /// By the object's type.
    #[default]
    Default,
    Never,
    Always,
    /// Since Halo 3: always, and soft.
    Blur,
}

impl LightmapShadowMode {
    pub fn read(object: &TagStruct<'_>) -> Self {
        match &*object.option("lightmap shadow mode") {
            "never" => Self::Never,
            "always" => Self::Always,
            "blur" => Self::Blur,
            _ => Self::Default,
        }
    }
}

/// What an object's tag says of its shadow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectShadow {
    pub mode: LightmapShadowMode,
    pub does_not_cast: bool,
    /// Reach, Halo 4 and Halo 2 Anniversary.
    pub caster: Option<ShadowCasterRules>,
}

/// How an object's shadow is made. What a BSP's flags and a light's own rules
/// say comes on top where it is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowKind {
    None,
    /// No map: the model's `occlusion spheres` darken the ground around them,
    /// drawn as one volume (mode `blur`; Halo 3 Sapien 0x140828760, Reach X
    /// 0x82737810).
    Volume,
    /// Halo CE's and Halo 2's map of the object laid on the ground; in Halo 4
    /// and Halo 2 Anniversary the object is only in the maps of the sun and of
    /// moving lights.
    Map,
    /// A map along the direction of the light that the lightmap gives the
    /// object. In Halo 4 and Halo 2 Anniversary it is in the sun's maps and
    /// those of moving lights too.
    Lightmap,
    /// Halo 4, Halo 2 Anniversary: such a map, small and from the imposter.
    Blob,
}

impl ObjectShadow {
    /// `root` and `model`: the root structs of the object's tag and its
    /// `.model`; `object`: the object struct in the first.
    fn read(kind: ObjectType, root: &TagStruct<'_>, object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Self {
        let caster = match game {
            GameId::HaloCe => return object_definitions_halo1::shadow(object, kind),
            GameId::HaloReach => ShadowCasterRules::reach(kind, root, model),
            GameId::Halo4 | GameId::Halo2Amp => ShadowCasterRules::halo4(kind, root),
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        Self { mode: LightmapShadowMode::read(object), does_not_cast: object.has_flag("flags", "does not cast shadow"), caster }
    }

    /// The shadow of an object of the type `object` (Halo 2 Sapien 0x81AA90;
    /// `render_object_has_lightmap_shadow`, Ares
    /// `render_objects_static_lighting.cpp:645`, Reach haloreach.dll
    /// 0x18046F9C4; Halo 4 Sapien 0x140BD48B0). What hangs on another object is
    /// in the shadow of its root and has none of its own.
    pub fn kind(&self, object: ObjectType, has_parent: bool, life: Life, game: GameId) -> ShadowKind {
        let dead_biped = object == ObjectType::Biped && life == Life::PlacedDead;
        if self.does_not_cast || has_parent || (dead_biped && !GameRules::of(Some(game)).objects.dead.biped_shadow) {
            return ShadowKind::None;
        }
        match self.mode {
            LightmapShadowMode::Default => shadow_by_type(object, game),
            LightmapShadowMode::Never => ShadowKind::None,
            LightmapShadowMode::Always | LightmapShadowMode::Blur => match game {
                GameId::HaloCe | GameId::Halo2 => ShadowKind::Map,
                GameId::Halo2Amp
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest
                    if matches!(object, ObjectType::Equipment | ObjectType::Projectile | ObjectType::SoundScenery) =>
                {
                    ShadowKind::None
                }
                GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved if self.mode == LightmapShadowMode::Blur => {
                    ShadowKind::Volume
                }
                GameId::Halo2Amp
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest => ShadowKind::Lightmap,
            },
        }
    }
}

/// The shadow of an object whose tag leaves it to its type.
fn shadow_by_type(object: ObjectType, game: GameId) -> ShadowKind {
    let moves = matches!(object, ObjectType::Biped | ObjectType::Vehicle);
    match game {
        GameId::HaloCe | GameId::Halo2 if moves => ShadowKind::Map,
        GameId::Halo3 | GameId::Halo3Odst if moves || object == ObjectType::Weapon => ShadowKind::Lightmap,
        GameId::HaloReach | GameId::CampaignEvolved if moves => ShadowKind::Lightmap,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest if moves => ShadowKind::Lightmap,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest if matches!(object, ObjectType::Weapon | ObjectType::Crate) => ShadowKind::Blob,
        GameId::Halo4 | GameId::Halo2Amp | GameId::Halo5 | GameId::HaloCeSpeartest if object == ObjectType::Machine => ShadowKind::Map,
        GameId::HaloCe
        | GameId::Halo2
        | GameId::Halo2Amp
        | GameId::Halo3
        | GameId::Halo3Odst
        | GameId::HaloReach
        | GameId::Halo4
        | GameId::CampaignEvolved
        | GameId::Halo5
        | GameId::HaloCeSpeartest => ShadowKind::None,
    }
}

//================================================================================
// Its model
//================================================================================

/// A render model as objects use it: what can be shown, where things hang and
/// what moves it. Kept under the render model's own tag, so objects that share
/// one share this; the triangles are `RenderGeometry`'s.
#[derive(Debug, Clone, Default)]
pub struct ObjectModel {
    pub render_model: TagReference,
    pub regions: Vec<ModelRegion>,
    /// In the order the game searches them.
    pub markers: Vec<ModelMarker>,
    /// The scale of each of `markers`, which is not in its frames. Halo CE's
    /// have none.
    pub marker_scales: Vec<f32>,
    /// The names of the `instance placements`, in the tag's order, by which a
    /// variant's instance group chooses.
    pub instance_names: Vec<String>,
    /// Parents before children.
    pub nodes: Arc<[RenderModelPreviewNode]>,
    /// Authored child and sibling indices in `nodes` order. Collision model
    /// compatibility compares these links as stored, including sibling order.
    pub node_links: Arc<[ModelNodeLinks]>,
    /// The first of the geometry's `compression info`, since Halo 3.
    pub compression_bounds: Option<Aabb>,
    /// Whose rules choose its permutations.
    pub game: Option<GameId>,
    /// Halo CE: the permutations flagged `cannot be chosen randomly`, by region
    /// and permutation.
    pub not_random: Vec<(u16, u16)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelNodeLinks {
    pub first_child: i16,
    pub next_sibling: i16,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelRegion {
    pub name: String,
    pub permutations: Vec<ModelPermutation>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPermutation {
    pub name: String,
    /// What it draws, -1 for nothing: in Halo CE and Halo 2 the geometry or
    /// section of each detail level, the coarsest first as the tag has them;
    /// later its one mesh.
    pub sections: Vec<i16>,
}

/// A marker at the default pose.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMarker {
    /// The name that markers are asked for by.
    pub group: String,
    /// The region and permutation it belongs to; `None`: any.
    pub region: Option<u16>,
    pub permutation: Option<u16>,
    pub node: u16,
    /// In the object's space.
    pub frame: [f32; 12],
    /// In the node's space.
    pub local: [f32; 12],
}

/// The fields of a permutation that say what it draws.
fn section_fields(game: Option<GameId>) -> &'static [&'static str] {
    match game {
        Some(GameId::HaloCe | GameId::HaloCeSpeartest) => &["super low", "low", "medium", "high", "super high"],
        Some(GameId::Halo2) => {
            &["L1 section index", "L2 section index", "L3 section index", "L4 section index", "L5 section index", "L6 section index"]
        }
        Some(
            GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => &["mesh index"],
    }
}

impl RuntimeTag for ObjectModel {
    type Params = ();
    const LAYER: u8 = layer::MODEL;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let read = RenderModel::from_tag(&tag).map_err(|error| unusable(cx, error.to_string()))?;
        let game = cx.game();

        let permutation = |permutation: &TagStruct<'_>| ModelPermutation {
            name: permutation.string_id("name").to_owned(),
            sections: section_fields(game).iter().map(|field| i16::try_from(permutation.int_or(field, -1)).unwrap_or(-1)).collect(),
        };
        let region = |region: &TagStruct<'_>| ModelRegion {
            name: region.string_id("name").to_owned(),
            permutations: region.elements("permutations").iter().map(permutation).collect(),
        };
        let bounds = root.elements("render geometry/compression info").first().map(|info| {
            // The names lie: the first point is x0 x1 y0, the second y1 z0 z1.
            let [x0, x1, y0] = info.read_point3d("position bounds 0").to_array();
            let [y1, z0, z1] = info.read_point3d("position bounds 1").to_array();
            Aabb { min: [x0, y0, z0], max: [x1, y1, z1] }
        });
        let bounds = if game == Some(GameId::HaloCeSpeartest) { object_definitions_speartest::geometry_bounds(cx)? } else { bounds };
        let in_halo1 = game == Some(GameId::HaloCe);
        let (mut markers, mut marker_scales) = read_markers(&read);
        if in_halo1 {
            in_search_order(&mut markers);
            marker_scales = Vec::new();
        }
        Ok(Self {
            render_model: own_reference(cx),
            regions: root.elements("regions").iter().map(region).collect(),
            markers,
            marker_scales,
            instance_names: read.instance_placements.iter().map(|placement| placement.name.clone()).collect(),
            nodes: skeleton_nodes(&read.nodes).into(),
            node_links: read.nodes.iter().map(|node| ModelNodeLinks {
                first_child: node.first_child_node,
                next_sibling: node.next_sibling_node,
            }).collect(),
            compression_bounds: bounds,
            game,
            not_random: if in_halo1 { object_definitions_halo1::never_random(&root) } else { Vec::new() },
        })
    }

    fn heap_bytes(&self) -> usize {
        let regions: usize = self
            .regions
            .iter()
            .flat_map(|region| &region.permutations)
            .map(|permutation| size_of::<ModelPermutation>() + permutation.name.len() + size_of_val(permutation.sections.as_slice()))
            .sum();
        let names: usize = self.instance_names.iter().map(|name| size_of::<String>() + name.len()).sum();
        regions + names + size_of_val(self.markers.as_slice()) + size_of_val(&*self.nodes) + size_of_val(&*self.node_links)
    }

    /// Of a render model most edits are to its materials and its geometry, and
    /// neither is here.
    fn same(&self, old: &Self) -> bool {
        fn values(node: &RenderModelPreviewNode) -> (&str, i16, [f32; 4], [f32; 3], [[f32; 4]; 3]) {
            (node.name.as_str(), node.parent, node.bind_rotation, node.bind_translation, node.inverse_bind)
        }
        self.render_model == old.render_model
            && self.regions == old.regions
            && self.markers == old.markers
            && self.marker_scales == old.marker_scales
            && self.instance_names == old.instance_names
            && self.compression_bounds == old.compression_bounds
            && self.game == old.game
            && self.not_random == old.not_random
            && self.node_links == old.node_links
            && self.nodes.iter().map(values).eq(old.nodes.iter().map(values))
    }
}

/// The markers of a render model in the tag's order, and their scales.
fn read_markers(model: &RenderModel) -> (Vec<ModelMarker>, Vec<f32>) {
    let nodes: Vec<[f32; 12]> = node_world_transforms(&model.nodes).into_iter().map(|(turn, at)| quaternion_frame(turn, at)).collect();
    let mut markers = Vec::new();
    let mut scales = Vec::new();
    for group in &model.marker_groups {
        for marker in &group.markers {
            // Halo CE's load step makes a marker of no node one of node 0
            // (`gbxmodel_postprocess`, 0x59FA60); the later games' always have
            // one.
            let node = u16::try_from(marker.node_index).unwrap_or(0);
            let local = quaternion_frame(marker.rotation, marker.translation);
            let place = nodes.get(usize::from(node)).unwrap_or(&IDENTITY_TRANSFORM);
            markers.push(ModelMarker {
                group: group.name.clone(),
                region: u16::try_from(marker.region_index).ok(),
                permutation: u16::try_from(marker.permutation_index).ok(),
                node,
                frame: compose(place, &local),
                local,
            });
            scales.push(marker.scale);
        }
    }
    (markers, scales)
}

/// The frame of a turn and a place.
fn quaternion_frame(turn: RealQuaternion, at: RealPoint3d) -> [f32; 12] {
    let turn = turn.normalized();
    let axis = |i: f32, j: f32, k: f32| (turn * RealVector3d { i, j, k }).to_array();
    frame([axis(1.0, 0.0, 0.0), axis(0.0, 1.0, 0.0), axis(0.0, 0.0, 1.0)], at.to_array(), 1.0)
}

impl ObjectModel {
    /// Which permutation of each region an object draws whose variant is
    /// `variant` and whose roll is `roll`; `None`: nothing of the region.
    ///
    /// `object_choose_random_region_permutations` (Halo 2 Sapien 0x61EF80, Halo
    /// 3 0x1404704D0, ODST 0x1405273E0, Reach 0x1405B4070), region by region in
    /// the model's order: one of the permutations the variant lists for the
    /// region, by their weights; one of all that don't start with `~` where it
    /// lists none, each as likely. Halo CE's variant is a number
    /// (`object_definitions_halo1.rs`), which `variant` has as its name.
    pub fn region_permutations(&self, variant: Option<&ModelVariant>, roll: VariantRoll) -> Arc<[Option<u16>]> {
        let mut random = match roll {
            VariantRoll::Likeliest => None,
            VariantRoll::Seeded(seed) => Some(Random::seeded(&[seed])),
        };
        let states = match GameRules::of(self.game).objects.variants {
            VariantRule::ByNumber => {
                let number = variant.and_then(|variant| variant.name.trim().parse().ok()).unwrap_or(0);
                return object_definitions_halo1::region_permutations(self, number, random);
            }
            VariantRule::Weighted => StartingState::MayLose,
            VariantRule::ChosenState => StartingState::AlwaysOne,
        };
        self.regions
            .iter()
            .map(|region| {
                let listed = variant.and_then(|variant| variant.region(&region.name));
                match listed.filter(|listed| !listed.choices.is_empty()) {
                    Some(listed) => region.position(chosen(&listed.choices, states, &mut random)?),
                    None => region.any(&mut random),
                }
            })
            .collect()
    }

    /// Every marker called `name`, whatever its letter case, that an object
    /// draws whose regions show `permutations`, in search order: those of no
    /// region, and those of a region that shows their permutation
    /// (`render_model_get_markers_by_group_index`). With its place in
    /// `markers`. None for an empty name; what that means is `MarkerRule`'s.
    pub fn drawn_markers<'a>(&'a self, name: &'a str, permutations: &'a [Option<u16>]) -> impl Iterator<Item = (u16, &'a ModelMarker)> {
        let numbered = self.markers.iter().enumerate().filter_map(|(index, marker)| Some((u16::try_from(index).ok()?, marker)));
        numbered.filter(move |(_, marker)| !name.is_empty() && marker.group.eq_ignore_ascii_case(name)).filter(move |(_, marker)| {
            let Some(region) = marker.region else { return true };
            let drawn = permutations.get(usize::from(region)).copied().flatten();
            drawn.is_some() && (marker.permutation.is_none() || drawn == marker.permutation)
        })
    }

    /// The scale of the marker at `index` in `markers`, 1 for a place that is
    /// no marker: what Halo 2 sizes a flare or a light volume by where its tag
    /// asks for it.
    pub fn marker_scale(&self, index: Option<u16>) -> f32 {
        index.and_then(|index| self.marker_scales.get(usize::from(index))).copied().unwrap_or(1.0)
    }
}

/// What a permutation's `states` do when it is chosen.
#[derive(Clone, Copy)]
enum StartingState {
    /// It takes one by their probabilities and stays itself for the rest.
    MayLose,
    /// One of those with a probability, always.
    AlwaysOne,
}

/// The name of what one of a region's `choices` draws. `None`: nothing.
fn chosen<'v>(choices: &'v [VariantChoice], states: StartingState, random: &mut Option<Random>) -> Option<&'v str> {
    let choice = &choices[weighted(choices.iter().map(|choice| choice.probability), random)];
    let own = choice.permutation.as_deref();
    let likely: Vec<&(Option<String>, f32)> = choice
        .states
        .iter()
        // Reach's load step removes a state without a name.
        .filter(|(name, probability)| *probability > 0.0 && (name.is_some() || matches!(states, StartingState::MayLose)))
        .collect();
    if likely.is_empty() {
        return own;
    }
    let state = match (states, random.as_mut()) {
        (StartingState::MayLose, Some(random)) => {
            let number = random.unit();
            let mut reached = 0.0f32;
            likely.iter().position(|(_, probability)| {
                reached += probability;
                reached > number
            })
        }
        (StartingState::AlwaysOne, _) | (StartingState::MayLose, None) => {
            Some(weighted(likely.iter().map(|(_, probability)| *probability), random))
        }
    };
    state.map_or(own, |state| likely[state].0.as_deref())
}

/// The first of `weights` at which their running sum reaches a random share of
/// it (Halo 2 Sapien 0x61EF80, Halo 3 0x140470AA0); one alone draws no number.
/// Without `random` the largest, the first of equals. 0 for none.
fn weighted(weights: impl Iterator<Item = f32>, random: &mut Option<Random>) -> usize {
    let weights: Vec<f32> = weights.map(|weight| if weight.is_finite() { weight.max(0.0) } else { 0.0 }).collect();
    if weights.len() <= 1 {
        return 0;
    }
    let Some(random) = random else {
        let largest = weights.iter().copied().fold(0.0, f32::max);
        return weights.iter().position(|weight| *weight == largest).unwrap_or(0);
    };
    let share = random.unit() * weights.iter().sum::<f32>();
    let mut reached = 0.0f32;
    let at = weights.iter().position(|weight| {
        reached += weight;
        reached >= share
    });
    // The running sum may round to less than the whole.
    at.unwrap_or(weights.len() - 1)
}

impl ModelRegion {
    fn position(&self, name: &str) -> Option<u16> {
        let at = self.permutations.iter().position(|permutation| permutation.name.eq_ignore_ascii_case(name))?;
        u16::try_from(at).ok()
    }

    /// What the region draws where no variant says it: one of its permutations
    /// whose name doesn't start with `~`, or the first where all do.
    fn any(&self, random: &mut Option<Random>) -> Option<u16> {
        let open: Vec<u16> =
            (0u16..).zip(&self.permutations).filter(|(_, permutation)| !permutation.name.starts_with('~')).map(|(index, _)| index).collect();
        let at = weighted(open.iter().map(|_| 1.0), random);
        open.get(at).copied().or_else(|| (!self.permutations.is_empty()).then_some(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An opened object that names no model says so; one that names a model
    /// with a render model says nothing.
    #[test]
    fn an_object_without_a_model_says_why() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let reference = |group: &[u8; 4], path: &str| TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
        let fire = reference(b"ssce", "sound\\visual_fx\\fire_inside_windows\\fire_inside_windows");
        assert_eq!(no_model_reason(&tags, &fire, GameId::Halo3), Some("This object references no model."));
        let chief = reference(b"bipd", "objects\\characters\\masterchief\\masterchief");
        assert_eq!(no_model_reason(&tags, &chief, GameId::Halo3), None);
        let model = reference(b"hlmt", "objects\\characters\\masterchief\\masterchief");
        assert_eq!(no_model_reason(&tags, &model, GameId::Halo3), None);
    }

    fn region(name: &str, permutations: &[&str]) -> ModelRegion {
        let permutation = |name: &&str| ModelPermutation { name: (*name).to_owned(), sections: Vec::new() };
        ModelRegion { name: name.to_owned(), permutations: permutations.iter().map(permutation).collect() }
    }

    fn model(game: GameId, regions: Vec<ModelRegion>) -> ObjectModel {
        ObjectModel { regions, game: Some(game), ..ObjectModel::default() }
    }

    #[test]
    fn topology_only_edits_replace_the_runtime_model() {
        let model = ObjectModel {
            node_links: Arc::from([
                ModelNodeLinks { first_child: 1, next_sibling: -1 },
                ModelNodeLinks { first_child: -1, next_sibling: -1 },
            ]),
            nodes: vec![RenderModelPreviewNode::default(); 2].into(),
            ..ObjectModel::default()
        };
        let mut changed = model.clone();
        assert!(changed.same(&model));
        Arc::make_mut(&mut changed.node_links)[0].first_child = -1;
        assert!(!changed.same(&model));
    }

    fn choice(name: Option<&str>, probability: f32, states: &[(&str, f32)]) -> VariantChoice {
        let states = states.iter().map(|(name, probability)| (Some((*name).to_owned()), *probability)).collect();
        VariantChoice { permutation: name.map(str::to_owned), probability, states }
    }

    fn variant(region: &str, choices: Vec<VariantChoice>) -> ModelVariant {
        let region = VariantRegion { name: region.to_owned(), choices, sort: 0.0 };
        ModelVariant { regions: vec![region], ..ModelVariant::default() }
    }

    /// How often each permutation of the model's one region comes out of 2,000
    /// rolls, and how often none.
    fn counts(model: &ObjectModel, variant: Option<&ModelVariant>) -> (Vec<u32>, u32) {
        let mut out = vec![0; model.regions[0].permutations.len()];
        let mut nothing = 0;
        for seed in 0..2_000 {
            match model.region_permutations(variant, VariantRoll::Seeded(seed))[0] {
                Some(drawn) => out[usize::from(drawn)] += 1,
                None => nothing += 1,
            }
        }
        (out, nothing)
    }

    /// A region that the variant lists draws one of its choices by weight, and
    /// nothing where the choice names nothing or what the model lacks. Opened
    /// alone the likeliest, the first of equals.
    #[test]
    fn a_listed_region_rolls_by_weight() {
        let model = model(GameId::Halo3, vec![region("Head", &["base", "helmet", "bald"])]);
        let marine = variant("head", vec![choice(Some("helmet"), 0.75, &[]), choice(Some("bald"), 0.25, &[])]);
        let (drawn, nothing) = counts(&model, Some(&marine));
        assert_eq!((drawn[0], nothing), (0, 0));
        assert!((1_350..1_650).contains(&drawn[1]), "{drawn:?}");
        assert_eq!(model.region_permutations(Some(&marine), VariantRoll::Likeliest)[..], [Some(1)]);
        let even = variant("head", vec![choice(Some("bald"), 0.5, &[]), choice(Some("helmet"), 0.5, &[])]);
        assert_eq!(model.region_permutations(Some(&even), VariantRoll::Likeliest)[..], [Some(2)]);
        for none in [None, Some("cap")] {
            let bare = variant("head", vec![choice(none, 1.0, &[])]);
            assert_eq!(model.region_permutations(Some(&bare), VariantRoll::Seeded(4))[..], [None]);
        }
    }

    /// A region that the variant leaves out, or lists without choices, rolls
    /// over all that don't start with `~`; one alone needs no roll, and where
    /// all are hidden it is the first.
    #[test]
    fn an_unlisted_region_rolls_over_what_is_not_hidden() {
        for game in [GameId::Halo2, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4] {
            let doorway = model(game, vec![region("doorway", &["~hidden", "clear", "blocked"])]);
            for variant in [None, Some(variant("body", Vec::new())), Some(variant("doorway", Vec::new()))] {
                let (drawn, nothing) = counts(&doorway, variant.as_ref());
                assert_eq!((drawn[0], nothing), (0, 0), "{game:?}");
                assert!(drawn[1] > 800 && drawn[2] > 800, "{game:?}: {drawn:?}");
            }
            assert_eq!(doorway.region_permutations(None, VariantRoll::Likeliest)[..], [Some(1)]);
            let hidden = model(game, vec![region("doorway", &["~a", "~b"]), region("empty", &[])]);
            assert_eq!(hidden.region_permutations(None, VariantRoll::Seeded(9))[..], [Some(0), None]);
        }
    }

    /// Up to ODST a state may lose its roll; from Reach on a permutation with
    /// likely states always takes one of them.
    #[test]
    fn a_state_may_lose_before_reach() {
        let states = [("off", 0.0), ("lit", 0.25)];
        let lamp = variant("lamp", vec![choice(Some("base"), 1.0, &states)]);
        let drawn = |game| counts(&model(game, vec![region("lamp", &["base", "off", "lit"])]), Some(&lamp)).0;
        let halo3 = drawn(GameId::Halo3);
        assert_eq!(halo3[1], 0);
        assert!((400..600).contains(&halo3[2]), "{halo3:?}");
        assert_eq!(drawn(GameId::HaloReach), [0, 0, 2_000]);
    }

    /// Halo 2 keeps the weights as stored and takes the first where all are 0.
    #[test]
    fn weights_of_nothing_take_the_first() {
        let model = model(GameId::Halo2, vec![region("body", &["a", "b"])]);
        let variant = variant("body", vec![choice(Some("b"), 0.0, &[]), choice(Some("a"), 0.0, &[])]);
        assert_eq!(counts(&model, Some(&variant)).0, [0, 2_000]);
    }

    /// A marker of a region is there only while the region shows its
    /// permutation; one of no region always.
    #[test]
    fn a_marker_goes_with_its_permutation() {
        let marker = |region, permutation| ModelMarker {
            group: "Muzzle".to_owned(),
            region,
            permutation,
            node: 0,
            frame: IDENTITY_TRANSFORM,
            local: IDENTITY_TRANSFORM,
        };
        let markers = vec![marker(None, None), marker(Some(0), Some(1)), marker(Some(0), None), marker(Some(1), Some(0))];
        let model = ObjectModel { markers, ..ObjectModel::default() };
        let found = |name: &str, permutations: &[Option<u16>]| -> Vec<u16> {
            model.drawn_markers(name, permutations).map(|(index, _)| index).collect()
        };
        assert_eq!(found("muzzle", &[Some(1), None]), [0, 1, 2]);
        assert_eq!(found("muzzle", &[Some(0), Some(0)]), [0, 2, 3]);
        assert_eq!(found("muzzle", &[None, None]), [0]);
        assert!(found("", &[Some(1), None]).is_empty());
    }

    fn shadow(mode: LightmapShadowMode) -> ObjectShadow {
        ObjectShadow { mode, does_not_cast: false, caster: None }
    }

    /// The type decides under `default`; each game has its own list.
    #[test]
    fn each_game_has_its_own_casters() {
        use ShadowKind::{Blob, Lightmap, Map, None};

        let kinds = |game| {
            [ObjectType::Biped, ObjectType::Weapon, ObjectType::Crate, ObjectType::Machine, ObjectType::Scenery]
                .map(|kind| shadow(LightmapShadowMode::Default).kind(kind, false, Life::Alive, game))
        };
        assert_eq!(kinds(GameId::Halo2), [Map, None, None, None, None]);
        assert_eq!(kinds(GameId::Halo3), [Lightmap, Lightmap, None, None, None]);
        assert_eq!(kinds(GameId::HaloReach), [Lightmap, None, None, None, None]);
        assert_eq!(kinds(GameId::Halo4), [Lightmap, Blob, Blob, Map, None]);
        assert_eq!(kinds(GameId::Halo2Amp), kinds(GameId::Halo4));
    }

    /// `does not cast shadow` goes before the mode, a child has no shadow of its
    /// own, a biped placed dead none in Halo 2 and Halo 3, and no mode gives a
    /// thrown thing one since Halo 3.
    #[test]
    fn what_never_casts() {
        let always = shadow(LightmapShadowMode::Always);
        let kind = |shadow: ObjectShadow, object, has_parent, life, game| shadow.kind(object, has_parent, life, game);
        let teleporter = ObjectShadow { does_not_cast: true, ..always };
        assert_eq!(kind(teleporter, ObjectType::Scenery, false, Life::Alive, GameId::Halo2), ShadowKind::None);
        assert_eq!(kind(always, ObjectType::Scenery, false, Life::Alive, GameId::Halo2), ShadowKind::Map);
        assert_eq!(kind(always, ObjectType::Scenery, true, Life::Alive, GameId::Halo3), ShadowKind::None);
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst] {
            assert_eq!(kind(always, ObjectType::Biped, false, Life::PlacedDead, game), ShadowKind::None, "{game:?}");
            assert_ne!(kind(always, ObjectType::Vehicle, false, Life::PlacedDead, game), ShadowKind::None, "{game:?}");
        }
        assert_ne!(kind(always, ObjectType::Biped, false, Life::PlacedDead, GameId::HaloReach), ShadowKind::None);
        assert_eq!(kind(always, ObjectType::Equipment, false, Life::Alive, GameId::Halo4), ShadowKind::None);
        let blur = shadow(LightmapShadowMode::Blur);
        assert_eq!(kind(blur, ObjectType::Giant, false, Life::Alive, GameId::Halo3), ShadowKind::Volume);
        assert_eq!(kind(blur, ObjectType::Giant, false, Life::Alive, GameId::Halo4), ShadowKind::Lightmap);
    }
}
