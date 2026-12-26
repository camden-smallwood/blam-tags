//! What each game does its own way with a scenario: which tags are laid over
//! it, how a placement is bounded and scaled, how the camera's place picks
//! its settings, and which parts a level is assembled of.

/// `GameRules::scenario`.
#[derive(Clone, Copy, Debug)]
pub struct ScenarioRules {
    pub layers: LayerRule,
    pub lightmap: LightmapRule,
    pub bounds: PlacementBounds,
    pub scale: ScaleEdit,
    /// Placements carry an `object id` that stays with them when the block
    /// is reordered. Halo CE's have none.
    pub unique_ids: bool,
    pub settings: SettingBlend,
    pub steps: AssemblySteps,
}

/// Which tags hold a level's blocks beside the scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerRule {
    /// Halo CE (0x53F2B0): `child scenarios` are read by nothing.
    Alone,
    /// Halo 2, Reach: one resource per kind of block; it replaces the
    /// scenario's block.
    Resources,
    /// Halo 3, ODST (0x14041BAA0): a resource per kind, and per structure
    /// BSP a layer whose elements are appended.
    ResourcesAndBspLayers,
    /// Halo 4, H2A (0x1408E2740, 0x1408E0D00): child scenarios, pre-order,
    /// root first; none wins. Every block is appended, elements past the
    /// block's maximum are left out with a note. A block with a maximum of
    /// one keeps the earlier tag's value; script blocks are not merged; a
    /// tag named twice counts once.
    Children,
}

/// How a BSP finds its `Lbsp`, and what a misfit still gives.
#[derive(Clone, Copy, Debug)]
pub struct LightmapRule {
    /// Halo 3 and ODST: the `Lbsp` at the BSP's own position, then the one
    /// whose `bsp reference index` names it. Others: position only.
    pub by_bsp_field: bool,
    /// Halo 3, ODST: a lightmap whose per-pixel set does not fit may still
    /// give per-vertex light.
    pub falls_back_to_per_vertex: bool,
}

/// What bounds a placement when the game asks which clusters it touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementBounds {
    /// Halo 2: no bounds are read, the position alone counts.
    None,
    /// Halo CE: scenery and light fixtures only.
    Halo1Statics,
    /// Halo 3, ODST: `model object data` (0x1409AB180).
    ModelObjectData,
    /// Reach, Halo 4, H2A: the model's runtime sphere.
    ModelSphere,
}

/// What a changed `scale` of a placement needs. The placement's transform
/// carries the scale, so an object at its new scale is its built instances
/// under the new transform, its attachments and children with them, as long
/// as nothing baked into them depends on the scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleEdit {
    /// Halo CE: placements have no scale.
    None,
    /// Halo 2: the builder samples the object's lighting at its scaled size.
    Rebuild,
    /// Halo 3 on: the object's lighting is the load's sample either way.
    Transform,
}

/// How the settings of the camera's place (atmosphere, camera effects,
/// weather) are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingBlend {
    /// Halo CE, Halo 2: the camera's cluster alone; the picture eases over
    /// time.
    Cluster,
    /// Halo 3, ODST: clusters within the search radius weigh by distance
    /// through portals. No setting is setting 0.
    Portals,
    /// Reach, Halo 4, H2A: the cluster's entry, then each dumpling the
    /// camera is in.
    Dumplings,
}

/// Which parts of the assembly a game has. `false`: nothing is read for it.
#[derive(Clone, Copy, Debug)]
pub struct AssemblySteps {
    pub decorators: bool,
    pub decals: bool,
    pub detail_objects: bool,
    pub cubemaps: bool,
}

/// A lightmap that is the BSP's by position, and all or nothing.
const LIGHTMAP_BY_POSITION: LightmapRule = LightmapRule { by_bsp_field: false, falls_back_to_per_vertex: false };

impl ScenarioRules {
    pub const HALO1: Self = Self {
        layers: LayerRule::Alone,
        lightmap: LIGHTMAP_BY_POSITION,
        bounds: PlacementBounds::Halo1Statics,
        scale: ScaleEdit::None,
        unique_ids: false,
        settings: SettingBlend::Cluster,
        steps: AssemblySteps { decorators: false, decals: true, detail_objects: true, cubemaps: false },
    };

    /// Halo 2's decorators are the structure BSP's own.
    pub const HALO2: Self = Self {
        layers: LayerRule::Resources,
        lightmap: LIGHTMAP_BY_POSITION,
        bounds: PlacementBounds::None,
        scale: ScaleEdit::Rebuild,
        unique_ids: true,
        settings: SettingBlend::Cluster,
        steps: AssemblySteps { decorators: true, decals: true, detail_objects: false, cubemaps: false },
    };

    pub const HALO3: Self = Self {
        layers: LayerRule::ResourcesAndBspLayers,
        lightmap: LightmapRule { by_bsp_field: true, falls_back_to_per_vertex: true },
        bounds: PlacementBounds::ModelObjectData,
        scale: ScaleEdit::Transform,
        unique_ids: true,
        settings: SettingBlend::Portals,
        steps: AssemblySteps { decorators: true, decals: true, detail_objects: false, cubemaps: true },
    };

    pub const ODST: Self = Self::HALO3;

    pub const REACH: Self = Self {
        layers: LayerRule::Resources,
        lightmap: LIGHTMAP_BY_POSITION,
        bounds: PlacementBounds::ModelSphere,
        scale: ScaleEdit::Transform,
        unique_ids: true,
        settings: SettingBlend::Dumplings,
        steps: AssemblySteps { decorators: true, decals: true, detail_objects: false, cubemaps: true },
    };

    pub const HALO4: Self = Self { layers: LayerRule::Children, ..Self::REACH };

    /// Halo 2 Anniversary draws no decorators.
    pub const H2A: Self = Self { steps: AssemblySteps { decorators: false, ..Self::HALO4.steps }, ..Self::HALO4 };

    /// No game known, or one whose Sapien was not read: its level does not
    /// open.
    pub const PLAIN: Self = Self {
        layers: LayerRule::Alone,
        lightmap: LIGHTMAP_BY_POSITION,
        bounds: PlacementBounds::None,
        scale: ScaleEdit::None,
        unique_ids: false,
        settings: SettingBlend::Cluster,
        steps: AssemblySteps { decorators: false, decals: false, detail_objects: false, cubemaps: false },
    };
}
