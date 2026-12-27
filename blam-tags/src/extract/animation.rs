//! Animation extraction: decode every animation in a jmad (or the tag
//! that points at one) and write JMA-family source files.
//!
//! Per-bone rest pose source priority (see [`build_defaults`]):
//!   1. `render_model.nodes[i]/default {translation, rotation}` —
//!      authoritative; used when a render_model is resolved.
//!   2. `jmad.additional node data[i]` — denormalized cache inside the
//!      jmad; the only source reachable from a bare jmad.
//!   3. Identity — bones absent from both.
//!
//! The kind (`JMM/JMA/JMT/JMZ/JMO/JMR/JMW`) is picked from each
//! animation's `animation type` × `frame info type` × `world relative`
//! bit; overlays/replacements compose against the graph-resolved base
//! pose, everything else against the rest pose. This mirrors the logic
//! that used to live in `blam-tag-shell`'s `extract-animation` command.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::animation::classic::{CeAnimation, CeAnimations};
use crate::animation::SizeLayout;
use crate::game::{Game, GameId};
use crate::math::{RealOrientation, RealPoint3d, RealQuaternion, RealVector3d};
use crate::paths::tag_ref_path;
use crate::{
    Animation, AnimationClip, AnimationError, AnimationGroup, JmaKind, ModelAnimationGraph, Pose, Skeleton,
    TagFieldData, TagFile,
};
use crate::animation::{JmaHeader, JMA_FRAME_RATE};

use super::{ExtractError, TagResolver};

/// Outcome of a directory animation export.
#[derive(Debug, Default)]
pub struct AnimSummary {
    /// Number of JMA-family files written.
    pub written: usize,
    /// Number of animations skipped (composite/runtime-blend with no
    /// codec payload, or destination-path collisions).
    pub skipped: usize,
    /// Non-fatal notes (skips, collisions).
    pub warnings: Vec<String>,
}

/// Owned tags resolved from an extraction input. `jmad` is `None` for a
/// direct jmad input (the caller reuses the input borrow); `.model` /
/// object inputs populate `jmad` (from the `animation` ref) and
/// optionally `render_model` (from the `render model` ref).
#[derive(Debug, Default)]
pub struct ResolvedAnimation {
    /// The model_animation_graph tag, when loaded from a reference. `None`
    /// means "the input tag is itself the jmad".
    pub jmad: Option<TagFile>,
    /// The render_model tag, when the owning `.model` referenced one. For
    /// Campaign Evolved this instead holds the `skeleton_model` (its
    /// render_model-minus-geometry), used for the rest pose.
    pub render_model: Option<TagFile>,
    /// Whether the source is Campaign Evolved — detected by the `.model`
    /// carrying a `skeleton model` ref in place of a `render model`. CE
    /// re-rigged on MetaHuman skeletons whose bone basis is 90° off Halo's, so
    /// its JMA export needs [`halo_bone_reorientation`]. Every other game leaves
    /// this `false`.
    pub campaign_evolved: bool,
    /// What resolving the inputs could not load but did without: a
    /// referenced render_model that is missing or will not parse, in which
    /// case the rest pose comes from the jmad's own node data.
    pub warnings: Vec<String>,
}

/// Extract every animation in `input` to `<out_dir>/<actor_name>/animations/`.
///
/// `input` may be a `.model_animation_graph` (jmad), a `.model` (hlmt),
/// any object-inheriting tag that points at a `.model`, a Halo CE
/// `.model_animations` (antr), or a Halo CE object-inheriting tag that points
/// at one. `actor_name` is used both as the folder
/// stem and as the JMA header actor name. `target` is the game whose tools
/// will import the files; it picks the JMA version
/// ([`crate::animation::jma_version`]), so it need not be the game `input` came from.
pub fn animations_to_dir(
    input: &TagFile,
    resolver: &dyn TagResolver,
    out_dir: &Path,
    actor_name: &str,
    target: Game,
) -> Result<AnimSummary, ExtractError> {
    let version = crate::animation::jma_version(target);
    // Halo CE `model_animations` (antr) predates the gen3 codec-pack model
    // entirely — route it through the classic decoder.
    if &input.header.group_tag.to_be_bytes() == b"antr" {
        let model = speartest_model(input, resolver);
        return ce_animations_to_dir(input, model.as_ref(), out_dir, actor_name, version);
    }
    if let Some(ce) = resolve_ce_animation_graph(input, resolver)? {
        return ce_animations_to_dir(&ce.antr, ce.model.as_ref(), out_dir, actor_name, version);
    }

    let resolved = resolve_animation_inputs(input, resolver)?;
    let jmad_tag: &TagFile = resolved.jmad.as_ref().unwrap_or(input);
    let render_model = resolved.render_model.as_ref();

    let animation = Animation::new(jmad_tag)?;
    if animation.is_empty() {
        return Err(ExtractError::msg(format!(
            "tag has no local animations (parent: {:?}) — nothing to extract",
            animation.parent(),
        )));
    }

    let skeleton = Skeleton::from_tag(jmad_tag);
    if skeleton.is_empty() {
        return Err(ExtractError::msg(
            "jmad has no skeleton nodes — JMA export needs a skeleton",
        ));
    }

    let object_space = additional_node_data_is_object_space(&animation);
    let defaults = build_defaults(&skeleton, jmad_tag, render_model, object_space);
    // Reorient MetaHuman-convention rigs to Halo X-down-bone so bones don't
    // import splayed — ONLY for Campaign Evolved; every other game is untouched.
    let reorient = resolved
        .campaign_evolved
        .then(|| halo_bone_reorientation(&skeleton, &defaults))
        .flatten();
    let graph = base_graph(jmad_tag)?;

    let dir = out_dir.join(actor_name).join("animations");
    let mut summary = AnimSummary { warnings: resolved.warnings, ..AnimSummary::default() };
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for group in animation.iter() {
        // Composite / runtime-blend animations (common in Halo 4:
        // `locomote`, `*_composite`) carry no codec payload — nothing to
        // export. Skip with a note rather than aborting the whole tag.
        if group.blob.is_empty() {
            summary.skipped += 1;
            summary.warnings.push(format!(
                "skipped '{}' — no codec payload (composite/runtime-blend animation)",
                display_name(group),
            ));
            continue;
        }

        let filename = anim_filename(group.name.as_deref(), group.index, jma_extension_for(group));
        let dest = dir.join(&filename);
        if !seen.insert(super::output_collision_key(&dest)) {
            summary.warnings.push(format!(
                "skipped '{}' — output path collides with an earlier animation: {}",
                display_name(group),
                dest.display(),
            ));
            summary.skipped += 1;
            continue;
        }

        // One animation whose codec will not decode is a note, like a
        // composite one above: the rest of the graph still exports, and the
        // summary says which animation was skipped and why.
        let clip = match group.decode() {
            Ok(clip) => clip,
            Err(error) => {
                summary.skipped += 1;
                summary.warnings.push(format!("skipped '{}' — {error}", display_name(group)));
                continue;
            }
        };
        write_group_jma(
            group, &clip, &animation, &graph, &skeleton, &defaults, reorient.as_deref(),
            JmaOutput { actor_name, dest: &dest, version },
        )?;
        summary.written += 1;
    }

    Ok(summary)
}

/// The graph that [`Animation::overlay_base_pose`] looks an overlay's base up
/// in. An export has the tag alone, which tells the generation of its game and
/// not the game; the tree of modes and the names of the clips, all that lookup
/// takes, are read alike in every game of a generation.
pub fn base_graph(jmad: &TagFile) -> Result<ModelAnimationGraph, AnimationError> {
    let game = match Game::of(jmad) {
        Game::Halo1 => GameId::HaloCe,
        Game::Halo2 => GameId::Halo2,
        Game::Halo3 => GameId::Halo3,
    };
    ModelAnimationGraph::read(jmad.root(), game)
}

/// Halo CE `model_animations` (antr) directory export. CE stores each
/// animation's frames inline (no gen3 codec pack), with the skeleton in
/// the tag's own `nodes` block — or, where that is empty, the `model`'s (see
/// [`ce_skeleton`]); poses are self-contained and need no render_model.
fn ce_animations_to_dir(
    tag: &TagFile,
    model: Option<&TagFile>,
    out_dir: &Path,
    actor_name: &str,
    version: u16,
) -> Result<AnimSummary, ExtractError> {
    let animations = CeAnimations::new(tag);
    if animations.is_empty() {
        return Err(ExtractError::msg(
            "model_animations has no animations to extract",
        ));
    }
    let skeleton = ce_skeleton(&animations, tag, model);
    if skeleton.is_empty() {
        return Err(ExtractError::msg(CE_NO_SKELETON));
    }
    // Halo CE `additional node data` is parent-local (no conversion).
    // (This is Halo 1 `antr` — a classic Bungie X-down rig, never Campaign
    // Evolved — so no bone-convention reorientation applies.)
    let defaults = ce_defaults(&skeleton, tag, model);

    let dir = out_dir.join(actor_name).join("animations");
    let mut summary = AnimSummary::default();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for group in animations.iter() {
        let extension = ce_jma_extension(group, version);
        let name = group
            .name
            .clone()
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("anim_{}", group.index));
        let filename = anim_filename(group.name.as_deref(), group.index, extension);
        let dest = dir.join(&filename);
        if !seen.insert(super::output_collision_key(&dest)) {
            summary.warnings.push(format!(
                "skipped '{name}' — output path collides with an earlier animation: {}",
                dest.display(),
            ));
            summary.skipped += 1;
            continue;
        }

        let clip = group.decode();
        write_ce_group_jma(group, &clip, &skeleton, &defaults, JmaOutput { actor_name, dest: &dest, version })?;
        summary.written += 1;
    }

    Ok(summary)
}

/// Dispatch on input group_tag to find the jmad + (optional) render_model:
///   - `jmad` → use the input tag as-is; no render_model.
///   - `hlmt` → follow `animation` + `render model` refs.
///   - any other tag with a `model` field (bipd/vehi/scen/weap/eqip/…) →
///     follow `model` to a hlmt, then recurse the hlmt case.
pub fn resolve_animation_inputs(
    input: &TagFile,
    resolver: &dyn TagResolver,
) -> Result<ResolvedAnimation, ExtractError> {
    let group = input.header.group_tag.to_be_bytes();
    match &group {
        b"jmad" => Ok(ResolvedAnimation {
            jmad: None,
            render_model: None,
            campaign_evolved: false,
            warnings: Vec::new(),
        }),
        b"hlmt" => resolve_from_model(input, resolver),
        _ => {
            let model_rel = find_object_model_ref(input).ok_or_else(|| {
                ExtractError::msg(format!(
                    "input group `{}` has no `model` ref — pass a .model_animation_graph, a \
                     .model, or any object-inheriting tag (.biped, .scenery, .weapon, …)",
                    std::str::from_utf8(&group).unwrap_or("?"),
                ))
            })?;
            let model_tag =
                resolver.resolve(&model_rel, "model", u32::from_be_bytes(*b"hlmt"))?;
            resolve_from_model(&model_tag, resolver)
        }
    }
}

/// Pull `animation` + rest-pose refs off a hlmt tag. The rest pose comes from
/// the `render model` ref; when it's null/missing we drop back to
/// additional_node_data only — except Campaign Evolved, which keeps rendering
/// geometry in Unreal and instead carries a `skeleton model` (a render_model
/// minus geometry) whose `nodes` block is the same shape and drops into the
/// same overlay.
fn resolve_from_model(
    model_tag: &TagFile,
    resolver: &dyn TagResolver,
) -> Result<ResolvedAnimation, ExtractError> {
    let root = model_tag.root();
    let jmad_rel = tag_ref_path(&root, "animation")
        .ok_or_else(|| ExtractError::msg("`.model` has no `animation` ref — nothing to extract"))?;
    let jmad = resolver.resolve(
        &jmad_rel,
        "model_animation_graph",
        u32::from_be_bytes(*b"jmad"),
    )?;

    let render_ref = tag_ref_path(&root, "render model");
    let skel_ref = tag_ref_path(&root, "skeleton model");
    // Campaign Evolved is exactly the case with a skeleton_model and no
    // render_model — the tag-intrinsic signal that the rig is MetaHuman-convention.
    let campaign_evolved = render_ref.is_none() && skel_ref.is_some();

    let mut warnings = Vec::new();
    let render_model = match render_ref {
        // A render_model that does not load is the case the jmad's
        // `additional node data` fallback exists for: export with that rest
        // pose and say so, as a missing skeleton_model is tolerated below.
        Some(render_rel) => match resolver.resolve(&render_rel, "render_model", u32::from_be_bytes(*b"mode")) {
            Ok(render_model) => Some(render_model),
            Err(error) => {
                warnings.push(format!(
                    "render model `{render_rel}` did not load ({error}); the rest pose comes from the animation graph's own node data"
                ));
                None
            }
        },
        // CE has no render_model; use the skeleton_model rest pose if present.
        // Tolerant (`.ok()`): a missing skel is just no overlay, not a failure.
        None => skel_ref
            .and_then(|r| resolver.resolve(&r, "skeleton_model", u32::from_be_bytes(*b"skel")).ok()),
    };

    Ok(ResolvedAnimation {
        jmad: Some(jmad),
        render_model,
        campaign_evolved,
        warnings,
    })
}

/// What a Halo CE object animates with: its `model_animations` (antr), and
/// the `gbxmodel` it is drawn with.
pub struct CeAnimationInputs {
    pub antr: TagFile,
    /// The object's gbxmodel, when it has one that loads. Only consulted for
    /// the skeleton of an antr whose own `nodes` block is empty.
    pub model: Option<TagFile>,
}

/// Resolve an object-inheriting Halo CE tag (`.biped`, `.weapon`, `.scenery`,
/// …) to the antr it animates with, from its inherited `animation graph`
/// reference, and its gbxmodel from `model`. CE objects reference their
/// animations directly, with no `.model` in between, and CE animations carry
/// their own rest pose.
///
/// `None` for anything but a CE tag other than an antr; an error for a CE tag
/// with no animation graph to follow.
pub fn resolve_ce_animation_graph(
    input: &TagFile,
    resolver: &dyn TagResolver,
) -> Result<Option<CeAnimationInputs>, ExtractError> {
    let group = input.header.group_tag.to_be_bytes();
    if Game::of(input) != Game::Halo1 || &group == b"antr" {
        return Ok(None);
    }
    let antr_rel = find_object_ref(input, "animation graph").ok_or_else(|| {
        ExtractError::msg(format!(
            "input group `{}` has no `animation graph` ref — pass a .model_animations, or \
             an object tag (.biped, .weapon, .scenery, …) that has one",
            std::str::from_utf8(&group).unwrap_or("?"),
        ))
    })?;
    let ((antr_ext, antr_tag), (model_ext, model_tag)) = if input.speartest_name().is_some() {
        (("models.animations", *b"antr"), ("models", *b"mode"))
    } else {
        (("model_animations", *b"antr"), ("gbxmodel", *b"mod2"))
    };
    let antr = resolver.resolve(&antr_rel, antr_ext, u32::from_be_bytes(antr_tag))?;
    // Tolerant: the model only matters for an antr with no nodes, and that
    // case reports its own error.
    let model = find_object_ref(input, "model")
        .and_then(|r| resolver.resolve(&r, model_ext, u32::from_be_bytes(model_tag)).ok());
    Ok(Some(CeAnimationInputs { antr, model }))
}

/// Why a CE extraction has no skeleton to write against.
pub const CE_NO_SKELETON: &str = "model_animations has no nodes and no gbxmodel with a matching \
    node list to take them from — extract it through an object tag (.biped, .vehicle, …) that \
    uses it";

/// The skeleton a Halo CE antr's animations target.
///
/// Normally the antr's own `nodes` block. Some antrs (33 in haloce_mcc, among
/// them the warthog, ghost and engineer) leave that block empty and animate
/// their gbxmodel's nodes directly: every animation's `node list checksum`
/// equals the model's, as does its `node count`. Wherever the two checksums
/// agree, the gbxmodel's node list is the antr's — checked against all 132
/// object pairs in haloce_mcc whose antr does carry nodes, which differ only
/// in the antr's root naming itself as its parent. Empty if neither applies.
pub fn ce_skeleton(animations: &CeAnimations<'_>, antr: &TagFile, model: Option<&TagFile>) -> Skeleton {
    let own = Skeleton::from_tag(antr);
    if !own.is_empty() {
        return own;
    }
    let Some(model) = model else { return own };
    let checksum = model.root().read_int_any("node list checksum").map(|v| v as i32);
    if animations.iter().all(|a| Some(a.node_list_checksum) == checksum) {
        return Skeleton::from_tag(model);
    }
    // A Speartest antr never carries nodes, and most hold the checksum 0 their
    // JMAs did: the model of its own name is then its model if it has as many
    // nodes.
    if antr.speartest_name().is_some() {
        let skeleton = Skeleton::from_tag(model);
        let fits = |a: &CeAnimation<'_>| {
            a.node_count == skeleton.len() && (a.node_list_checksum == 0 || Some(a.node_list_checksum) == checksum)
        };
        if animations.iter().all(fits) {
            return skeleton;
        }
    }
    own
}

/// The model a Speartest antr animates, which it does not name: the `mode` tag
/// of its own name. `None` for every other tag, and where there is none.
pub fn speartest_model(antr: &TagFile, resolver: &dyn TagResolver) -> Option<TagFile> {
    let name = antr.speartest_name()?;
    resolver.resolve(&name, "models", u32::from_be_bytes(*b"mode")).ok()
}

/// The JMA version a Halo CE antr's own tools read: 16390 for a 1999 Speartest
/// tag, else [`crate::animation::jma_version`]'s.
pub fn own_ce_jma_version(antr: &TagFile) -> u16 {
    if antr.speartest_name().is_some() { 16390 } else { crate::animation::jma_version(Game::Halo1) }
}

/// The rest pose a Halo CE antr's animations fall back to: its own node data,
/// or a Speartest model's nodes, turned round as its animations are.
pub fn ce_defaults(skeleton: &Skeleton, antr: &TagFile, model: Option<&TagFile>) -> Vec<RealOrientation> {
    let nodes = model.filter(|_| antr.speartest_name().is_some());
    let nodes = nodes.and_then(|model| model.root().field("nodes")?.as_block());
    match nodes.filter(|nodes| nodes.len() == skeleton.len()) {
        Some(nodes) => nodes
            .iter()
            .map(|node| RealOrientation {
                translation: node.read_point3d("default translation"),
                rotation: node.read_quat("default rotation").conjugate(),
                scale: 1.0,
            })
            .collect(),
        None => build_defaults(skeleton, antr, None, false),
    }
}

/// Find the inherited `model` tag_reference on an object-inheriting tag.
fn find_object_model_ref(tag: &TagFile) -> Option<String> {
    find_object_ref(tag, "model")
}

/// Find an inherited `object` tag_reference by name. Every object-inheriting
/// group uses one of these inheritance paths; we probe in order and use the
/// first match.
fn find_object_ref(tag: &TagFile, field: &str) -> Option<String> {
    const PARENTS: &[&str] = &["unit/object", "item/object", "device/object", "object"];
    let root = tag.root();
    // A Speartest object is a tag of its own, its unit or item another: the
    // references are at its root.
    let own = tag.speartest_name().map(|_| field.to_owned());
    own.into_iter().chain(PARENTS.iter().map(|parent| format!("{parent}/{field}"))).find_map(|path| {
        match root.field_path(&path)?.value()? {
            TagFieldData::TagReference(r) => r
                .group_tag_and_name
                .map(|(_, name)| name)
                .filter(|s| !s.is_empty()),
            _ => None,
        }
    })
}

/// Build a per-skeleton-bone rest-pose defaults table. Render_model
/// entries (when supplied) take priority; gaps fall through to the jmad's
/// `additional node data`; bones absent from both fall back to identity.
pub fn build_defaults(
    skeleton: &Skeleton,
    jmad: &TagFile,
    render_model: Option<&TagFile>,
    object_space_anim_data: bool,
) -> Vec<RealOrientation> {
    // Lower priority: jmad's `additional node data`, indexed per skeleton
    // node. Reach/H4 store these in object/model space; H2/H3 store them
    // parent-local. Build the per-node table first so we can convert the
    // whole object-space set to local in one parent-aware pass.
    let anim_by_name = transforms_by_name(
        jmad.root().field_path("additional node data").and_then(|f| f.as_block()),
        "node name",
        |elem| elem.read_real("default scale").unwrap_or(1.0),
    );
    let mut anim: Vec<RealOrientation> = skeleton
        .nodes
        .iter()
        .map(|n| {
            anim_by_name
                .get(&n.name)
                .copied()
                .unwrap_or(RealOrientation::IDENTITY)
        })
        .collect();
    // Reach/H4 `additional node data` is object-space → convert to local
    // (Foundry's world_to_local). H2/H3 are already local — leave as-is.
    if object_space_anim_data {
        anim = skeleton.object_to_local(&anim);
    }

    // Higher priority: render_model `nodes[]` (always parent-local). Build
    // a name lookup and overlay it on top of the (now-local) anim defaults.
    let rm_by_name = transforms_by_name(
        render_model.and_then(|rm| rm.root().field_path("nodes").and_then(|f| f.as_block())),
        "name",
        // Render_model's `default scale` is buried inside the inverse
        // matrix; animation rest poses have scale=1.0.
        |_| 1.0,
    );

    skeleton
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| rm_by_name.get(&node.name).copied().unwrap_or(anim[i]))
        .collect()
}

/// Each element of `block` with a non-empty string id `name_field`, by that
/// name: its `default translation`, `default rotation`, and the scale `scale`
/// reads from it. A later element with the same name replaces an earlier one.
fn transforms_by_name(
    block: Option<crate::tag_files::tag_groups::TagBlock<'_>>,
    name_field: &str,
    scale: impl Fn(&crate::tag_files::tag_groups::TagStruct<'_>) -> f32,
) -> HashMap<String, RealOrientation> {
    let mut by_name = HashMap::new();
    let Some(block) = block else { return by_name };
    for i in 0..block.len() {
        let Some(elem) = block.element(i) else {
            continue;
        };
        let Some(name) = elem.read_string_id(name_field) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        by_name.insert(
            name,
            RealOrientation {
                translation: elem.read_point3d("default translation"),
                rotation: elem.read_quat("default rotation"),
                scale: scale(&elem),
            },
        );
    }
    by_name
}

/// Forward-kinematic object-space rotation + position of each node from a set
/// of parent-local transforms.
fn forward_kinematics(
    skeleton: &Skeleton,
    local: &[RealOrientation],
) -> (Vec<RealQuaternion>, Vec<RealVector3d>) {
    let n = skeleton.nodes.len();
    let mut oq = vec![RealQuaternion::IDENTITY; n];
    let mut op = vec![RealVector3d::ZERO; n];
    for i in 0..n {
        let t = local[i].translation;
        let lt = RealVector3d { i: t.x, j: t.y, k: t.z };
        let lr = local[i].rotation.normalized();
        match skeleton.parent_of(i) {
            None => {
                oq[i] = lr;
                op[i] = lt;
            }
            Some(pi) => {
                oq[i] = (oq[pi] * lr).normalized();
                op[i] = op[pi] + oq[pi].rotate(lt);
            }
        }
    }
    (oq, op)
}

/// Reconstruct a clean bind-pose orientation for every bone directly from the
/// skeleton HIERARCHY, returned as a per-bone correction so it composes with
/// [`apply_reorientation`]. **Only call this for Campaign Evolved content** (gate
/// on [`ResolvedAnimation::campaign_evolved`]); other games ship correctly-
/// oriented Halo rigs and must never be touched.
///
/// Campaign Evolved's `skeleton_model`s are UE-derived: characters sit on
/// MetaHuman skeletons (bones down local Y), and vehicle/prop rigs carry UE's
/// per-bone/mirrored bone bases (left bones 180°-flipped). Neither draws down
/// local X the way Halo tooling (Blender toolset, `tool.exe`) expects, so bones
/// import splayed. There is no mirror flag in the tag or the UE skeleton to key
/// off, and the flips are entangled with real joint rotations — so rather than
/// *detect* anything, we rebuild each bone's orientation from the joint
/// positions: point its local **+X down-the-bone** (toward its first child; a
/// leaf continues its parent's direction) with a stable roll (local +Z toward
/// world up). This is ordinary armature construction — convention-independent,
/// clean for any rig — and it drops into the existing pipeline: the geometry is
/// baked against the ORIGINAL node transforms and only the emitted skeleton is
/// re-oriented, so the correction `Cᵢ = worldᵢ⁻¹·world'ᵢ` preserves every joint
/// POSITION (and therefore the skinned result) exactly.
pub fn halo_bone_reorientation(
    skeleton: &Skeleton,
    rest: &[RealOrientation],
) -> Option<Vec<RealQuaternion>> {
    let n = skeleton.nodes.len();
    if n == 0 || rest.len() != n {
        return None;
    }
    let (oq, op) = forward_kinematics(skeleton, rest);

    // Object-space "down-bone" direction: toward the first child, or — for a
    // leaf — continuing the direction of the bone leading into it.
    let down_dir = |i: usize| -> Option<RealVector3d> {
        let d = match skeleton.first_child_of(i) {
            Some(fc) => op[fc] - op[i],
            None => op[i] - op[skeleton.parent_of(i)?],
        };
        let v = d.normalized();
        (v != RealVector3d::ZERO).then_some(v)
    };

    let world_up = RealVector3d { i: 0.0, j: 0.0, k: 1.0 };
    let alt_up = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
    let mut corr = Vec::with_capacity(n);
    // `i` is the bone: it feeds `down_dir` and the parent lookups too.
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        // Target world orientation: local +X along the bone, +Z toward world up
        // (falling back to +Y when the bone is near-vertical so the roll stays
        // well-defined). Bones with no direction (root, coincident joints) keep
        // their authored orientation.
        let new_world = match down_dir(i) {
            Some(x) => {
                let up = if x.dot(world_up).abs() < 0.99 { world_up } else { alt_up };
                let y = up.cross(x).normalized();
                if y == RealVector3d::ZERO {
                    oq[i]
                } else {
                    let z = x.cross(y).normalized();
                    RealQuaternion::from_basis_columns(x, y, z)
                }
            }
            None => oq[i],
        };
        corr.push(oq[i].conjugate() * new_world);
    }
    Some(corr)
}

/// Apply a reorientation (from [`halo_bone_reorientation`]) to one frame of
/// parent-local transforms in place: `L'_i = C_parent⁻¹ · L_i · C_i`, with the
/// local translation rotated by `C_parent⁻¹`. World transforms are unchanged.
pub fn apply_reorientation(
    frame: &mut [RealOrientation],
    skeleton: &Skeleton,
    corr: &[RealQuaternion],
) {
    for i in 0..frame.len().min(corr.len()) {
        let cp_inv = match skeleton.parent_of(i).and_then(|parent| corr.get(parent)) {
            None => RealQuaternion::IDENTITY,
            Some(parent) => parent.conjugate(),
        };
        let new_rot = (cp_inv * frame[i].rotation * corr[i]).normalized();
        let t = frame[i].translation;
        let nt = cp_inv.rotate(RealVector3d { i: t.x, j: t.y, k: t.z });
        frame[i].rotation = new_rot;
        frame[i].translation = RealPoint3d { x: nt.i, y: nt.j, z: nt.k };
    }
}

/// Whether a jmad's `additional node data` rest pose is in object/model
/// space (Reach/H4) rather than parent-local (H2/H3).
pub fn additional_node_data_is_object_space(animation: &Animation<'_>) -> bool {
    animation
        .iter()
        .any(|g| g.data_sizes.as_ref().map(|d| d.layout()) == Some(SizeLayout::Reach))
}

/// Pick the JMA-family kind for a gen3 animation group from its metadata.
pub fn jma_kind_for(group: &AnimationGroup<'_>) -> JmaKind {
    JmaKind::from_kinds(group.kind(), group.frame_info_kind(), group.world_relative)
}

/// The file extension to write a gen3 animation group under: its
/// [`jma_kind_for`] kind, as `JMOX` / `JMRX` when the group has
/// `object-space parent nodes` ([`JmaKind::file_extension`]).
pub fn jma_extension_for(group: &AnimationGroup<'_>) -> &'static str {
    jma_kind_for(group).file_extension(!group.object_space_parents.is_empty())
}

/// Where and how a composed animation is written: the file, the actor name
/// it carries, and the JMA version ([`crate::animation::jma_version`]).
#[derive(Debug, Clone, Copy)]
pub struct JmaOutput<'a> {
    pub actor_name: &'a str,
    pub dest: &'a Path,
    pub version: u16,
}

impl<'a> JmaOutput<'a> {
    /// The JMA header for an animation written here.
    fn header(&self, node_list_checksum: i32, kind: JmaKind, frame_rate: u32) -> JmaHeader<'a> {
        JmaHeader { node_list_checksum, kind, actor_name: self.actor_name, frame_rate, version: self.version }
    }
}

/// Write a composed `pose`, `leading` its reference frame, to `out`: the
/// tail every JMA export shares.
fn finish_jma(
    pose: &Pose,
    leading: &[RealOrientation],
    skeleton: &Skeleton,
    header: &JmaHeader<'_>,
    clip: &AnimationClip,
    dest: &Path,
) -> Result<(), ExtractError> {
    super::write_file(dest, |writer| Ok(pose.write_jma(writer, skeleton, leading, header, Some(&clip.movement))?))
}

/// Compose and write one gen3 animation group as a JMA-family file at
/// `out`. `defaults` is the per-bone rest pose from [`build_defaults`].
#[expect(clippy::too_many_arguments, reason = "each argument is a distinct input of the composition: the group, its clip, the graph it resolves its base in, the rig and its rest pose, and the CE reorientation")]
pub fn write_group_jma(
    group: &AnimationGroup<'_>,
    clip: &AnimationClip,
    animation: &Animation<'_>,
    graph: &ModelAnimationGraph,
    skeleton: &Skeleton,
    defaults: &[RealOrientation],
    reorient: Option<&[RealQuaternion]>,
    out: JmaOutput<'_>,
) -> Result<(), ExtractError> {
    let kind = jma_kind_for(group);
    // Overlay/replacement codec values are deltas authored against a
    // *base* pose (the matching stance), not the bind pose. Resolve that
    // base's first frame; fall back to the rest pose when none is found.
    // Only those two kinds need it, so only they resolve (and copy) it.
    let base = || -> Cow<'_, [RealOrientation]> {
        animation
            .overlay_base_pose(graph, group, skeleton, defaults)
            .map_or(Cow::Borrowed(defaults), Cow::Owned)
    };
    let (mut pose, mut leading): (Pose, Vec<RealOrientation>) = match kind {
        JmaKind::Jmo => {
            let base = base();
            let (mut reference, mut body) = clip.overlay_pose(skeleton, &base);
            body.apply_object_space_corrections(
                &mut reference,
                skeleton,
                &base,
                &group.object_space_parents,
            );
            (body, reference)
        }
        JmaKind::Jmr => {
            let base = base();
            let mut body = clip.replacement_pose(skeleton, &base);
            let mut reference = base.to_vec();
            body.apply_object_space_corrections(
                &mut reference,
                skeleton,
                &base,
                &group.object_space_parents,
            );
            (body, reference)
        }
        _ => (clip.pose(skeleton, Some(defaults)), defaults.to_vec()),
    };

    // Reorient to Halo bone convention (CE MetaHuman rigs), post-composition so
    // every written frame + the leading reference share the correction.
    if let Some(corr) = reorient {
        for frame in &mut pose.frames {
            apply_reorientation(frame, skeleton, corr);
        }
        apply_reorientation(&mut leading, skeleton, corr);
    }

    let header = out.header(group.node_list_checksum, kind, JMA_FRAME_RATE);
    finish_jma(&pose, &leading, skeleton, &header, clip, out.dest)
}

/// Compose and write one Halo CE animation group as a JMA-family file.
///
/// Halo 1 `antr` rigs are classic Bungie X-down rigs, never Campaign
/// Evolved's MetaHuman convention, so no bone reorientation applies here.
pub fn write_ce_group_jma(
    group: &CeAnimation<'_>,
    clip: &AnimationClip,
    skeleton: &Skeleton,
    defaults: &[RealOrientation],
    out: JmaOutput<'_>,
) -> Result<(), ExtractError> {
    let kind = JmaKind::from_kinds(group.kind(), group.frame_info_kind(), group.world_relative);
    // CE has no per-graph base resolution; overlays/replacements compose
    // onto the skeleton rest pose (aim/look overlays are the common case).
    let (pose, leading) = match kind {
        JmaKind::Jmo => {
            let (reference, body) = clip.overlay_pose(skeleton, defaults);
            (body, reference)
        }
        JmaKind::Jmr => (clip.replacement_pose(skeleton, defaults), defaults.to_vec()),
        _ => (clip.pose(skeleton, Some(defaults)), defaults.to_vec()),
    };

    let header = out.header(group.node_list_checksum, kind, group.frame_rate);
    finish_jma(&pose, &leading, skeleton, &header, clip, out.dest)
}

/// The extension of a Halo CE animation's file at JMA `version`. The 1999 tool,
/// the only reader of 16390, knows `jma`, `jmo` and `jmr` alone, and a `jma`'s
/// movement is no different there.
pub fn ce_jma_extension(group: &CeAnimation<'_>, version: u16) -> &'static str {
    match JmaKind::from_kinds(group.kind(), group.frame_info_kind(), group.world_relative) {
        kind @ (JmaKind::Jmo | JmaKind::Jmr) => kind.extension(),
        _ if version <= 16390 => JmaKind::Jma.extension(),
        kind => kind.extension(),
    }
}

/// `<sanitized_name_or_anim_index>.<ext>` for an animation group: the name
/// through [`sanitize`]'s rule, or `anim_<index>` when there is none or
/// nothing usable is left of it.
pub fn anim_filename(name: Option<&str>, index: usize, ext: &str) -> String {
    // An empty name (a Halo CE `string32` reads back as `Some("")`) or one
    // with nothing usable left falls back like a missing one, rather than
    // writing `.JMA`.
    let base = name
        .and_then(super::sanitize_file_stem)
        .unwrap_or_else(|| format!("anim_{index}"));
    format!("{base}.{ext}")
}

/// An animation group's name for a message: its name, or `[<index>]`.
pub fn display_name(group: &AnimationGroup<'_>) -> String {
    group
        .name
        .clone()
        .unwrap_or_else(|| format!("[{}]", group.index))
}

/// Map a tag-internal animation name to an importable on-disk file stem.
///
/// Halo uses `:` as the animation-name token separator; Tool/HABT take the
/// file basename verbatim as the animation name and Foundry's `data_name`
/// is `name.replace(":", " ")`, so the importable stem replaces every `:`
/// with a space and keeps underscores. Only genuinely path-/filename-illegal
/// characters are scrubbed to `_`.
pub fn sanitize(name: &str) -> String {
    super::sanitize_file_stem(name).unwrap_or_else(|| "_".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{anim_filename, apply_reorientation, forward_kinematics, halo_bone_reorientation};
    use crate::math::{RealOrientation, RealPoint3d, RealQuaternion, RealVector3d};
    use crate::{Skeleton, SkeletonNode};

    fn node(name: &str, first_child: i16, next_sibling: i16, parent: i16) -> SkeletonNode {
        SkeletonNode { name: name.to_owned(), first_child, next_sibling, parent }
    }

    fn at(x: f32, y: f32, z: f32, rotation: RealQuaternion) -> RealOrientation {
        RealOrientation { rotation, translation: RealPoint3d { x, y, z }, scale: 1.0 }
    }

    fn close(a: RealVector3d, b: RealVector3d) -> bool {
        (a - b).length() < 1e-4
    }

    /// Reorienting a skeleton moves no joint and changes each bone's world
    /// rotation by exactly its correction, and a bone with a child then points
    /// its local +X at that child. A mirrored limb (turned half round, as the
    /// UE-derived rigs carry them) is the case that went wrong by eye.
    #[test]
    fn reorientation_keeps_every_joint_and_points_bones_at_their_children() {
        let half_turn = RealQuaternion { i: 0.0, j: 0.0, k: 1.0, w: 0.0 };
        let skeleton = Skeleton {
            nodes: vec![
                node("root", 1, -1, -1),
                node("spine", 2, -1, 0),
                node("left arm", 4, 3, 1),
                node("right arm", -1, -1, 1),
                node("left hand", -1, -1, 2),
            ],
        };
        let rest = vec![
            at(0.0, 0.0, 0.0, RealQuaternion::IDENTITY),
            at(0.0, 0.0, 1.0, RealQuaternion::IDENTITY),
            at(0.0, 1.0, 0.0, RealQuaternion::IDENTITY),
            at(0.0, -1.0, 0.0, half_turn),
            at(0.5, 0.0, 0.0, RealQuaternion::IDENTITY),
        ];
        let corrections = halo_bone_reorientation(&skeleton, &rest).expect("a five-bone skeleton");
        let mut reoriented = rest.clone();
        apply_reorientation(&mut reoriented, &skeleton, &corrections);

        let (before_rotation, before_position) = forward_kinematics(&skeleton, &rest);
        let (after_rotation, after_position) = forward_kinematics(&skeleton, &reoriented);
        let x_axis = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        for bone in 0..rest.len() {
            assert!(
                close(after_position[bone], before_position[bone]),
                "{} moved from {:?} to {:?}",
                skeleton.nodes[bone].name,
                before_position[bone],
                after_position[bone]
            );
            let expected = (before_rotation[bone] * corrections[bone]).normalized();
            // A quaternion and its negation are one rotation; compare what
            // they do to an axis.
            assert!(
                close(after_rotation[bone].rotate(x_axis), expected.rotate(x_axis)),
                "{}'s world rotation is not its old one times its correction",
                skeleton.nodes[bone].name
            );
            if let Some(child) = skeleton.first_child_of(bone) {
                let toward = (before_position[child] - before_position[bone]).normalized();
                assert!(
                    close(after_rotation[bone].rotate(x_axis), toward),
                    "{}'s +X does not point at {}",
                    skeleton.nodes[bone].name,
                    skeleton.nodes[child].name
                );
            }
        }
    }

    /// An empty animation name (a Halo CE `string32` reads back as `Some("")`)
    /// gets the generated name, not a hidden `.JMA` with no stem.
    #[test]
    fn an_empty_animation_name_falls_back_to_a_generated_one() {
        assert_eq!(anim_filename(Some(""), 3, "JMA"), "anim_3.JMA");
        assert_eq!(anim_filename(Some(".."), 4, "JMM"), "anim_4.JMM");
        assert_eq!(anim_filename(None, 5, "JMO"), "anim_5.JMO");
        assert_eq!(anim_filename(Some("idle:var1"), 6, "JMA"), "idle var1.JMA");
    }
}
