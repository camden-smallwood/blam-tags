//! Reading a decorator set and finishing it as its load step does: levels,
//! each type's mesh, translucency and thinning.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use super::{Decimation, DecoratorLevel, DecoratorLod, DecoratorSetDefinition, DecoratorShader, DecoratorType};
use crate::decorators::decorator_bake::InstancePlacement;
use crate::decorators::decorator_lod_reach::{decimation_range_of_version_0, decimation_terms, has_four_levels, postprocess};
use crate::objects::object_definitions::ObjectModel;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{LoadedTag, TagLoadError};

impl RuntimeTag for DecoratorSetDefinition {
    type Params = ();
    const LAYER: u8 = layer::MODEL + 5;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let file = format!("{}.decorator_set", cx.key().name);
        let not_usable = |why: &str| TagLoadError::NotUsable { file: file.clone(), why: why.into() };
        let note = |what: String| cx.note(format!("{file}: {what}"));
        let tag = cx.own()?;
        let root = tag.root();
        let game = cx.game();
        let stored = root.elements("decorator types");
        if stored.is_empty() {
            return Err(not_usable("it has no decorator types"));
        }

        let four_levels = has_four_levels(game);
        let slots = if four_levels {
            ["Base", "Lod2", "Lod3", "Lod4"].map(|field| reference(&root, field))
        } else {
            [reference(&root, "render model"), None, None, None]
        };
        let models = load_models(cx, &slots)?.ok_or_else(|| not_usable("it names no render model"))?;
        let (levels, block_cull_end) = read_levels(&root, game, models.each_ref().map(Option::is_some));
        // The mesh names, places and box are the nearest model's.
        let nearest_slot = levels.first().and_then(|level| level.model).map(usize::from)
            .ok_or_else(|| not_usable("it has no usable level"))?;
        let nearest_tag = models[nearest_slot].as_ref().ok_or_else(|| not_usable("its nearest render model did not load"))?;
        let nearest_reference = slots[nearest_slot].as_ref().ok_or(TagLoadError::NoReference)?;
        let model = cx.runtime::<ObjectModel>(nearest_reference, &())?;
        let nearest = NearestModel::read(nearest_tag, &model);

        let stored_names = root.elements("render model instance names");
        let types: Vec<DecoratorType> = stored.iter().map(|element| read_type(element, &stored_names, four_levels)).collect();
        let subparts = subpart_count(nearest_tag);
        let nearest_meshes: Vec<i16> = types.iter().map(|kind| {
            let mesh = mesh_named(&nearest.names, &kind.mesh_name);
            in_mesh(mesh, subparts)
        }).collect();
        note_missing(&types, &nearest_meshes, note);
        let mut type_meshes = nearest_meshes.clone();
        // A further level draws the same subpart of its own mesh, whatever its
        // own placements are called.
        for level in levels.iter().skip(1) {
            let subparts = level.model.and_then(|slot| models[usize::from(slot)].as_ref()).map_or(0, subpart_count);
            type_meshes.extend(nearest_meshes.iter().map(|&mesh| in_mesh(mesh, subparts)));
        }

        let shader = DecoratorShader::of_set(&root, game).unwrap_or_else(|| {
            note("its render shader is no option of the game".to_owned());
            DecoratorShader::first_option(game)
        });
        let [render_model, lod_2, lod_3, lod_4] = slots;
        let [low, high] = nearest.bounds;
        let reach: [f32; 3] = std::array::from_fn(|axis| low[axis].abs().max(high[axis].abs()));
        Ok(Self {
            render_model,
            lod_models: [lod_2, lod_3, lod_4],
            texture: reference(&root, "texture"),
            levels,
            block_cull_end,
            type_meshes,
            shader,
            two_sided: root.has_flag("render flags", "render two sided"),
            no_light_through_geometry: root.has_flag("render flags", "dont sample light through geometry"),
            do_not_desaturate: game == Some(GameId::Halo4) && root.has_flag("render flags", "do not desaturate"),
            hanging: root.option("light sampling pattern") == "hanging",
            cells_31: four_levels && root.has_flag("render flags", "more strictly respect block size"),
            cull_block_size: root.real("cull block size"),
            translucency: translucency(root.real("translucency")),
            wave: ["wavelength X", "wavelength Y", "wave speed", "wave frequency"].map(|field| root.real(field)),
            shaded: ["shaded dark", "shaded bright"].map(|field| root.real(field)),
            early_cull: root.real("early cull"),
            radius: blam_tags::math::real_math::length(reach),
            bounds: nearest.bounds,
            instance_placements: nearest.placements,
            decimation: read_decimation(&root, game),
            lobe_light: lobe_light(game),
            names: nearest.names,
            types,
        })
    }

    fn heap_bytes(&self) -> usize {
        let references = [&self.render_model, &self.texture].into_iter().chain(&self.lod_models);
        let paths: usize = references.flatten().map(|tag| tag.path.capacity()).sum();
        let names: usize = self.names.iter().map(String::capacity).sum();
        let mesh_names: usize = self.types.iter().map(|kind| kind.mesh_name.capacity()).sum();
        paths
            + names
            + mesh_names
            + self.levels.capacity() * size_of::<DecoratorLevel>()
            + self.type_meshes.capacity() * size_of::<i16>()
            + self.instance_placements.capacity() * size_of::<InstancePlacement>()
            + self.names.capacity() * size_of::<String>()
            + self.types.capacity() * size_of::<DecoratorType>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn reference(element: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    element.reference(field).map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() })
}

/// The render models that load. `None`: no slot names one. A slot whose model
/// does not load is left out with a note; if none loads, the first one's reason
/// is the set's.
fn load_models(cx: &BuildContext<'_>, slots: &[Option<TagReference>; 4]) -> Result<Option<[Option<LoadedTag>; 4]>, TagLoadError> {
    let mut models: [Option<LoadedTag>; 4] = [const { None }; 4];
    let mut failed = None;
    for (model, slot) in models.iter_mut().zip(slots) {
        let Some(slot) = slot else { continue };
        match cx.tag(slot) {
            Ok(tag) => *model = Some(tag),
            Err(error @ (TagLoadError::Cancelled | TagLoadError::Changed { .. })) => return Err(error),
            Err(error) => {
                cx.note(error.to_string());
                failed.get_or_insert(error);
            }
        }
    }
    match failed {
        Some(error) if models.iter().all(Option::is_none) => Err(error),
        Some(_) | None => Ok(models.iter().any(Option::is_some).then_some(models)),
    }
}

/// The set's levels, `loads` saying which slots' models load, and where the
/// last of the four ends.
fn read_levels(root: &TagStruct<'_>, game: Option<GameId>, loads: [bool; 4]) -> (Vec<DecoratorLevel>, f32) {
    let ranges = || {
        let starts = ["start point0", "start point1", "start point2", "start point3"].map(|field| root.real(field));
        let ends = ["end point0", "end point1", "end point2", "end point3"].map(|field| root.real(field));
        std::array::from_fn::<_, 4, _>(|slot| [starts[slot], ends[slot]])
    };
    match game {
        Some(GameId::HaloReach | GameId::Halo4) => {
            let ranges = ranges();
            let levels = postprocess(loads, ranges);
            let last = levels.get(3).map_or(ranges[3][1], |level| level.lod.end);
            (levels, last)
        }
        // Its load step finishes four levels, but its draw keeps no level
        // renderer: it shows the first one at any distance (tag_test
        // 0x1408F6A60, Sapien 0x140BEC5C0).
        Some(GameId::Halo2Amp) => {
            let first = postprocess(loads, ranges()).into_iter().next();
            (first.map(|level| DecoratorLevel { lod: DecoratorLod::WHOLE, ..level }).into_iter().collect(), 0.0)
        }
        Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5)
        | None => {
            let lod = DecoratorLod::over(root.real("start fade"), root.real("end fade"));
            (vec![DecoratorLevel { model: Some(0), lod }], 0.0)
        }
    }
}

/// What a set takes from the render model of its nearest level.
struct NearestModel {
    names: Vec<String>,
    placements: Vec<InstancePlacement>,
    /// Least corner, then greatest.
    bounds: [[f32; 3]; 2],
}

impl NearestModel {
    fn read(tag: &LoadedTag, model: &ObjectModel) -> Self {
        let root = tag.root();
        let placements = root
            .elements("instance placements")
            .iter()
            .map(|element| {
                let at = element.read_point3d("position");
                InstancePlacement { position: [at.x, at.y, at.z], scale: element.real_or("scale", 1.0) }
            })
            .collect();
        Self {
            names: model.instance_names.clone(),
            placements,
            bounds: model.compression_bounds.map_or([[0.0; 3]; 2], |bounds| [bounds.min, bounds.max]),
        }
    }
}

/// How many subparts the mesh of a decorator model has: one for each plant.
fn subpart_count(model: &LoadedTag) -> usize {
    model.root().field_path("render geometry/meshes[0]/subparts").and_then(|field| field.as_block()).map_or(0, |block| block.len())
}

fn in_mesh(mesh: i16, subparts: usize) -> i16 {
    if usize::try_from(mesh).is_ok_and(|mesh| mesh < subparts) { mesh } else { -1 }
}

/// A type's `mesh` as the load step rewrites it: the place among the render
/// model's `names` of the name it had in the set's own list, the last of two
/// alike; -1 for a name the model does not have (Halo 3 0x1407F1E40, ODST
/// 0x14087C190, Reach 0x140B1B650). The set's list is what the model was like
/// when the set was made, and models have been changed since.
fn mesh_named(names: &[String], name: &str) -> i16 {
    if name.is_empty() {
        return -1;
    }
    let place = names.iter().rposition(|known| known.eq_ignore_ascii_case(name));
    place.and_then(|place| i16::try_from(place).ok()).unwrap_or(-1)
}

/// Notes the types that draw nothing, as in the game.
fn note_missing(types: &[DecoratorType], meshes: &[i16], note: impl Fn(String)) {
    let mut unnamed = Vec::new();
    let mut gone = Vec::new();
    for (index, kind) in types.iter().enumerate().filter(|(index, _)| meshes[*index] < 0) {
        if kind.mesh_name.is_empty() {
            unnamed.push(index.to_string());
        } else {
            gone.push(format!("\"{}\"", kind.mesh_name));
        }
    }
    if !gone.is_empty() {
        note(format!("its render model no longer has {}, so those types draw nothing", gone.join(", ")));
    }
    if !unnamed.is_empty() {
        note(format!("type {} names no mesh, so it draws nothing", unnamed.join(", ")));
    }
}

/// `translucency A`, `B` and `C`, which the load step works out from the set's
/// `translucency` `t` (ODST 0x14087AB80, Reach 0x140B196B0), and `t`. The tag
/// holds zeros in their place.
fn translucency(t: f32) -> [f32; 4] {
    let u = 1.0 - t;
    let v = u * u * 0.25;
    let a = (1.0 + u) * 0.5 / (1.0 + u + v);
    [a, u * a, v * a + t * 0.5, t]
}

/// Halo 3's decorator shader leaves [`DecoratorSetDefinition::translucency`]
/// alone; the later games' light plants by it.
fn lobe_light(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) => true,
        Some(GameId::Halo3 | GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5) | None => false,
    }
}

/// How the set thins, if it asks to. Halo 4 draws a set of speed 0 whole
/// (0x140BEDE2E: the share is the distance to the power of the speed), and Halo
/// 2 Anniversary's draw thins nothing.
fn read_decimation(root: &TagStruct<'_>, game: Option<GameId>) -> Option<Decimation> {
    let asked = || root.has_flag("render flags", "Use decimation method for random structured decorators");
    let (start_distance, speed) = (root.real("decimation start distance"), root.real("decimation speed"));
    match game {
        Some(GameId::HaloReach) => asked().then(|| {
            let (start, end) = if root.int("version") == 0 {
                decimation_range_of_version_0(start_distance, speed)
            } else {
                (root.real("decimation start"), root.real("decimation end"))
            };
            let (scale, offset) = decimation_terms(start, end);
            Decimation::Reach { scale, offset }
        }),
        Some(GameId::Halo4) => {
            (speed != 0.0 && asked()).then(|| Decimation::Halo4 { speed, start_distance, floor: root.real("decimate to") / 100.0 })
        }
        Some(GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5)
        | None => None,
    }
}

/// A type; `placed_by_the_game` for a set with [`has_four_levels`], whose
/// placement (`place_randomized_decorator`) reads `align random` (Halo 3's is
/// Sapien's, unread).
fn read_type(element: &TagStruct<'_>, instance_names: &[TagStruct<'_>], placed_by_the_game: bool) -> DecoratorType {
    let range = |low: &str, high: &str| [element.real(low), element.real(high)];
    let mesh_name = element.index("mesh").and_then(|index| instance_names.get(index)).map_or("", |name| name.string_id("name"));
    DecoratorType {
        mesh_name: mesh_name.to_owned(),
        random_rotation: element.has_flag("flags", "random rotation"),
        align_random: placed_by_the_game
            && element.has_flag("flags", "align random")
            && !element.has_flag("flags", "align to normal"),
        scale: range("scale min", "scale max"),
        tilt: range("tilt min", "tilt max"),
        wind: range("wind min", "wind max"),
        colors: ["color 0", "color 1", "color 2"].map(|field| element.rgb(field)),
        ground_tint: range("ground tint min", "ground tint max"),
        hover: range("hover min", "hover max"),
        minimum_distance: element.real("minimum distance between decorators"),
        placement_weight: element.read_real("placement weight"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A type finds its mesh by name wherever the model has it now, takes the
    /// later of two alike, and has none once the model lost it.
    #[test]
    fn a_types_mesh_is_found_by_its_name() {
        let names = ["b", "c", "a", "C"].map(str::to_owned);
        assert_eq!(["a", "b", "c", "gone", ""].map(|name| mesh_named(&names, name)), [2, 0, 3, -1, -1]);
        assert_eq!(["a", "b", "c", "gone"].map(|name| in_mesh(mesh_named(&names, name), 3)), [2, 0, -1, -1]);
    }

    /// `translucency A`, `B` and `C` of an opaque set and of a half
    /// translucent one.
    #[test]
    fn the_translucency_terms_follow_the_tags_one_number() {
        let near = |found: [f32; 4], wanted: [f32; 4]| found.iter().zip(wanted).all(|(found, wanted)| (found - wanted).abs() < 1e-5);
        assert!(near(translucency(0.0), [4.0 / 9.0, 4.0 / 9.0, 1.0 / 9.0, 0.0]));
        assert!(near(translucency(0.5), [0.48, 0.24, 0.28, 0.5]));
    }
}
