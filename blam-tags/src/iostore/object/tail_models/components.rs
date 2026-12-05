//! Actor and component tails: actor, scene, static-mesh, instanced and model components.

use super::*;

/// An `FColorVertexBuffer` inside a component's per-LOD override colours.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FColorVertexBuffer` (ColorVertexBuffer.h).
pub struct ColorVertexBuffer {
    pub global_strip: u8,
    pub class_strip: u8,
    pub stride: i32,
    pub num_vertices: i32,
    /// The colours, present only when there are vertices *and* audio-visual
    /// data survived stripping.
    pub colors: Option<BulkArray>,
}

/// One entry of `UStaticMeshComponent::LODData`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FStaticMeshComponentLODInfo` (StaticMeshComponent.h).
pub struct StaticMeshComponentLodInfo {
    pub global_strip: u8,
    pub class_strip: u8,
    /// `MapBuildDataId` then `OriginalMapBuildDataId`, written only when
    /// audio-visual data was not stripped (global strip bit 1).
    pub map_build_data: Option<[u8; 32]>,
    /// Three states, and they are genuinely distinct on the wire:
    /// `None` — the class strip flags say override colours are gone, so not
    /// even a flag byte is written; `Some(None)` — the flag is written and
    /// zero; `Some(Some(..))` — the flag is one and a buffer follows.
    pub vertex_colors: Option<Option<ColorVertexBuffer>>,
}

/// The `UStaticMeshComponent` tail: 126,158 exports, median 16 bytes.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UStaticMeshComponent::Serialize` (StaticMeshComponent.cpp).
pub struct StaticMeshComponentTail {
    pub lod_data: Vec<StaticMeshComponentLodInfo>,
    /// `MeshPaintTextureCooked`, behind its own four-byte present flag.
    pub mesh_paint_texture: Option<i32>,
}

impl StaticMeshComponentTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "LODData", r.o - 4)?
        };
        let mut lod_data = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            lod_data.push(read_lod_info(r)?);
        }
        let mesh_paint_texture = if r.u32()? != 0 { Some(r.i32()?) } else { None };
        Ok(StaticMeshComponentTail {
            lod_data,
            mesh_paint_texture,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut (self.lod_data.len() as i32))?;
        for lod in &self.lod_data {
            write_lod_info(ar, lod)?;
        }
        match self.mesh_paint_texture {
            Some(v) => {
                ar.u32(&mut 1)?;
                ar.i32(&mut v.to_owned())
            }
            None => ar.u32(&mut 0),
        }
    }
}

fn read_lod_info(r: &mut Reader) -> Result<StaticMeshComponentLodInfo> {
    let global_strip = r.u8()?;
    let class_strip = r.u8()?;
    // Bit 1 = audio/visual data stripped.
    let map_build_data = if global_strip & 2 == 0 {
        Some(r.take(32)?.try_into().expect("32 bytes"))
    } else {
        None
    };
    let vertex_colors = if class_strip & 1 != 0 {
        None
    } else if r.u8()? != 1 {
        Some(None)
    } else {
        let cb_global = r.u8()?;
        let cb_class = r.u8()?;
        let stride = r.i32()?;
        let num_vertices = r.i32()?;
        let colors = if num_vertices > 0 && cb_global & 2 == 0 {
            Some(BulkArray::read(r, "OverrideVertexColors")?)
        } else {
            None
        };
        Some(Some(ColorVertexBuffer {
            global_strip: cb_global,
            class_strip: cb_class,
            stride,
            num_vertices,
            colors,
        }))
    };
    Ok(StaticMeshComponentLodInfo {
        global_strip,
        class_strip,
        map_build_data,
        vertex_colors,
    })
}

fn write_lod_info(ar: &mut impl Ar, lod: &StaticMeshComponentLodInfo) -> Result<()> {
    ar.u8(&mut lod.global_strip.to_owned())?;
    ar.u8(&mut lod.class_strip.to_owned())?;
    match (&lod.map_build_data, lod.global_strip & 2 == 0) {
        (Some(id), true) => ar.raw(&mut id.to_vec(), 32)?,
        (None, false) => {}
        // The strip flags decide whether these bytes exist, so a model that
        // disagrees with its own flags would write a different length than it
        // read. Fail rather than silently pick one.
        _ => bail!("map build data presence disagrees with the strip flags"),
    }
    match (&lod.vertex_colors, lod.class_strip & 1 != 0) {
        (None, true) => {}
        (Some(v), false) => match v {
            None => ar.u8(&mut 0)?,
            Some(cb) => {
                ar.u8(&mut 1)?;
                ar.u8(&mut cb.global_strip.to_owned())?;
                ar.u8(&mut cb.class_strip.to_owned())?;
                ar.i32(&mut cb.stride.to_owned())?;
                ar.i32(&mut cb.num_vertices.to_owned())?;
                match (&cb.colors, cb.num_vertices > 0 && cb.global_strip & 2 == 0) {
                    (Some(a), true) => a.write(ar)?,
                    (None, false) => {}
                    _ => bail!("override colour presence disagrees with the buffer's flags"),
                }
            }
        },
        _ => bail!("vertex colour presence disagrees with the strip flags"),
    }
    Ok(())
}

/// `UActorComponent`'s tail: the sparse UCS-modified-property list, each entry
/// an `FPackageIndex`, an `FName` and an `FGuid` — 28 bytes.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UActorComponent::Serialize` (ActorComponent.cpp).
pub struct ActorComponentTail {
    pub ucs_modified_properties: Vec<UcsModifiedProperty>,
}

/// `USceneComponent`'s tail: baked bounds, written only when the component asked
/// for them to be computed once for game (see [`scene_component_writes_bounds`]
/// for what the block can and cannot say about that).
///
/// `None` means the property flag was clear, so *nothing* is written — not even
/// the four-byte present flag. That distinction is the whole difficulty: the
/// bytes that exist depend on a value in the property block.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `USceneComponent::Serialize` (SceneComponent.cpp).
pub struct SceneComponentTail {
    pub bounds: Option<Option<[u8; 56]>>,
}

/// The whole tail of a `UStaticMeshComponent` export, chain and all.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UStaticMeshComponent::Serialize` (StaticMeshComponent.cpp).
pub struct StaticMeshComponentChainTail {
    pub actor_component: ActorComponentTail,
    pub scene_component: SceneComponentTail,
    pub static_mesh_component: StaticMeshComponentTail,
}

/// Whether `USceneComponent` writes anything, as far as the export's own
/// property block can tell.
///
/// A heuristic, not the engine's test. UE 5.5.4 `USceneComponent::Serialize`
/// (SceneComponent.cpp:3573) gates on the live `bComputeBoundsOnceForGame`,
/// which includes what the component inherits from its archetype, and a cooked
/// block omits any value equal to the archetype's. So a component whose flag
/// is inherited carries neither flag here, and its bounds are not expected.
/// `bComputedBoundsOnceForGame` is accepted too because it implies the other
/// (SceneComponent.cpp:1421), which covers the inherited case whenever the
/// computed flag differs from the archetype. Resolving the archetype's value
/// would need the template export's block, which no resolver offers yet.
pub(super) fn scene_component_writes_bounds(block: &PropertyBlock) -> bool {
    let flag = |name: &str| matches!(block.get(name), Some(PropValue::Bool(true)));
    flag("bComputeBoundsOnceForGame") || flag("bComputedBoundsOnceForGame")
}

/// `UActorComponent` + `USceneComponent` — the tail of any scene component that
/// appends nothing of its own.
///
/// That is most of them: 42 classes and 151,249 exports in this corpus, from
/// `USpotLightComponent` to `UHaloAudioPlacementComponent`, whose whole tail is
/// these two layers.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `USceneComponent::Serialize` (SceneComponent.cpp).
pub struct SceneComponentChainTail {
    pub actor_component: ActorComponentTail,
    pub scene_component: SceneComponentTail,
}

impl SceneComponentChainTail {
    pub fn read(r: &mut Reader, block: &PropertyBlock) -> Result<Self> {
        let n = bounded_count(r.i32()?, "UCSModifiedProperties", r.o - 4)?;
        let ucs_modified_properties: Vec<UcsModifiedProperty> =
            read_vec(r, "UCSModifiedProperties", n)?;
        let bounds = if scene_component_writes_bounds(block) {
            Some(if r.u32()? != 0 {
                Some(r.take(56)?.try_into().expect("56 bytes"))
            } else {
                None
            })
        } else {
            None
        };
        Ok(SceneComponentChainTail {
            actor_component: ActorComponentTail {
                ucs_modified_properties,
            },
            scene_component: SceneComponentTail { bounds },
        })
    }

    pub fn write(&self, ar: &mut impl Ar, block: &PropertyBlock) -> Result<()> {
        write_vec(ar, &self.actor_component.ucs_modified_properties)?;
        // The property block decides whether these bytes exist, so a model that
        // disagrees with it would change the tail's length.
        match (
            &self.scene_component.bounds,
            scene_component_writes_bounds(block),
        ) {
            (Some(b), true) => match b {
                Some(bounds) => {
                    ar.u32(&mut 1)?;
                    ar.raw(&mut bounds.to_vec(), 56)?;
                }
                None => ar.u32(&mut 0)?,
            },
            (None, false) => {}
            _ => bail!("scene component bounds disagree with the property block"),
        }
        Ok(())
    }
}

impl StaticMeshComponentChainTail {
    pub fn read(r: &mut Reader, block: &PropertyBlock) -> Result<Self> {
        let base = SceneComponentChainTail::read(r, block)?;
        Ok(StaticMeshComponentChainTail {
            actor_component: base.actor_component,
            scene_component: base.scene_component,
            static_mesh_component: StaticMeshComponentTail::read(r)?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar, block: &PropertyBlock) -> Result<()> {
        write_vec(ar, &self.actor_component.ucs_modified_properties)?;

        // The property block decides whether these bytes exist at all, so a
        // model that disagrees with it would change the tail's length.
        match (
            &self.scene_component.bounds,
            scene_component_writes_bounds(block),
        ) {
            (Some(b), true) => match b {
                Some(bounds) => {
                    ar.u32(&mut 1)?;
                    ar.raw(&mut bounds.to_vec(), 56)?;
                }
                None => ar.u32(&mut 0)?,
            },
            (None, false) => {}
            _ => bail!("scene component bounds disagree with the property block"),
        }

        self.static_mesh_component.write(ar)
    }
}

/// `UInstancedStaticMeshComponent`'s own tail: the per-instance transforms and
/// custom float data, plus the cooked render buffers.
///
/// Measured over all 150,779 exports of the three ISMC classes: the transforms
/// are 128-byte `FMatrix`es (3,425,245 of them) and the custom data is
/// 4-byte floats (4,588,932). See `ce_ismc_probe`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UInstancedStaticMeshComponent::Serialize` (InstancedStaticMesh.cpp).
pub struct InstancedStaticMeshComponentTail {
    pub cooked: bool,
    /// The authoring instance buffers, written when the component did not skip
    /// serializing them.
    pub instances: Option<InstanceBuffers>,
    /// The cooked render buffers. Empty in every export measured, so the element
    /// type is not yet known and these stay `BulkArray` — the one place in this
    /// model that would retain bytes, and it has never had any to retain.
    pub render: Option<Option<(BulkArray, BulkArray)>>,
}

#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UInstancedStaticMeshComponent::Serialize` (InstancedStaticMesh.cpp).
pub struct InstanceBuffers {
    pub transforms: TypedBulkArray<InstanceTransform>,
    pub custom_data: TypedBulkArray<f32>,
}

impl InstancedStaticMeshComponentTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let cooked = r.u32()? != 0;
        let instances = if r.u32()? != 0 {
            Some(InstanceBuffers {
                transforms: TypedBulkArray::read(r, "PerInstanceSMData", 128, read_matrix)?,
                custom_data: TypedBulkArray::read(r, "PerInstanceSMCustomData", 4, |b| {
                    f32::from_le_bytes(b.try_into().expect("4 bytes"))
                })?,
            })
        } else {
            None
        };
        let render = if cooked {
            Some(if r.u32()? != 0 {
                Some((
                    BulkArray::read(r, "instance render data")?,
                    BulkArray::read(r, "instance render data")?,
                ))
            } else {
                None
            })
        } else {
            None
        };
        Ok(InstancedStaticMeshComponentTail {
            cooked,
            instances,
            render,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u32(&mut u32::from(self.cooked))?;
        match &self.instances {
            Some(b) => {
                ar.u32(&mut 1)?;
                b.transforms.write(ar, write_matrix)?;
                b.custom_data.write(ar, |v| v.to_le_bytes().to_vec())?;
            }
            None => ar.u32(&mut 0)?,
        }
        // `cooked` decides whether the render flag exists at all, so a model
        // that disagrees with itself would write a different length.
        match (&self.render, self.cooked) {
            (Some(r), true) => match r {
                Some((a, b)) => {
                    ar.u32(&mut 1)?;
                    a.write(ar)?;
                    b.write(ar)?;
                }
                None => ar.u32(&mut 0)?,
            },
            (None, false) => {}
            _ => bail!("render buffer presence disagrees with the cooked flag"),
        }
        Ok(())
    }
}

/// One `FClusterNode` of a hierarchical component's cluster tree
/// (HierarchicalInstancedStaticMeshComponent.h:71, 5.5.4). Bulk-serialized as a
/// memory dump, so the 64 bytes are exactly these fields in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterNode {
    pub bound_min: [f32; 3],
    pub first_child: i32,
    pub bound_max: [f32; 3],
    pub last_child: i32,
    pub first_instance: i32,
    pub last_instance: i32,
    pub min_instance_scale: [f32; 3],
    pub max_instance_scale: [f32; 3],
}

impl ClusterNode {
    pub const SIZE: i32 = 64;

    fn read(b: &[u8]) -> Self {
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().expect("4 bytes"));
        let i = |o: usize| i32::from_le_bytes(b[o..o + 4].try_into().expect("4 bytes"));
        let v = |o: usize| [f(o), f(o + 4), f(o + 8)];
        ClusterNode {
            bound_min: v(0),
            first_child: i(12),
            bound_max: v(16),
            last_child: i(28),
            first_instance: i(32),
            last_instance: i(36),
            min_instance_scale: v(40),
            max_instance_scale: v(52),
        }
    }

    fn write(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(64);
        let mut v = |a: &[f32; 3]| a.iter().for_each(|x| o.extend_from_slice(&x.to_le_bytes()));
        v(&self.bound_min);
        o.extend_from_slice(&self.first_child.to_le_bytes());
        let mut v = |a: &[f32; 3]| a.iter().for_each(|x| o.extend_from_slice(&x.to_le_bytes()));
        v(&self.bound_max);
        o.extend_from_slice(&self.last_child.to_le_bytes());
        o.extend_from_slice(&self.first_instance.to_le_bytes());
        o.extend_from_slice(&self.last_instance.to_le_bytes());
        let mut v = |a: &[f32; 3]| a.iter().for_each(|x| o.extend_from_slice(&x.to_le_bytes()));
        v(&self.min_instance_scale);
        v(&self.max_instance_scale);
        o
    }
}

/// `UHierarchicalInstancedStaticMeshComponent`'s tail: the cluster tree.
///
/// It sits *between* `UInstancedStaticMeshComponent` and
/// `UFoliageInstancedStaticMeshComponent` in the chain, which is why a model
/// built from the ISMC layer alone came up exactly 8 bytes — one empty bulk
/// array — short on every foliage export.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UHierarchicalInstancedStaticMeshComponent::Serialize` (HierarchicalInstancedStaticMeshComponent.cpp).
pub struct HierarchicalInstancedStaticMeshComponentTail {
    pub cluster_tree: TypedBulkArray<ClusterNode>,
}

/// The whole tail of an `UInstancedStaticMeshComponent` export.
///
/// `UPrimitiveComponent` and `UMeshComponent` write nothing. `hierarchical` is
/// present only for the classes that descend through
/// `UHierarchicalInstancedStaticMeshComponent`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UInstancedStaticMeshComponent::Serialize` (InstancedStaticMesh.cpp).
pub struct InstancedStaticMeshComponentChainTail {
    pub actor_component: ActorComponentTail,
    pub scene_component: SceneComponentTail,
    pub static_mesh_component: StaticMeshComponentTail,
    pub instanced: InstancedStaticMeshComponentTail,
    pub hierarchical: Option<HierarchicalInstancedStaticMeshComponentTail>,
}

impl InstancedStaticMeshComponentChainTail {
    pub fn read(r: &mut Reader, block: &PropertyBlock, hierarchical: bool) -> Result<Self> {
        let base = StaticMeshComponentChainTail::read(r, block)?;
        let instanced = InstancedStaticMeshComponentTail::read(r)?;
        let hierarchical = hierarchical
            .then(|| {
                TypedBulkArray::read(r, "ClusterTree", ClusterNode::SIZE, ClusterNode::read).map(
                    |cluster_tree| HierarchicalInstancedStaticMeshComponentTail { cluster_tree },
                )
            })
            .transpose()?;
        Ok(InstancedStaticMeshComponentChainTail {
            actor_component: base.actor_component,
            scene_component: base.scene_component,
            static_mesh_component: base.static_mesh_component,
            instanced,
            hierarchical,
        })
    }

    pub fn write(&self, ar: &mut impl Ar, block: &PropertyBlock) -> Result<()> {
        StaticMeshComponentChainTail {
            actor_component: self.actor_component.clone(),
            scene_component: self.scene_component.clone(),
            static_mesh_component: self.static_mesh_component.clone(),
        }
        .write(ar, block)?;
        self.instanced.write(ar)?;
        if let Some(h) = &self.hierarchical {
            h.cluster_tree.write(ar, |n| n.write())?;
        }
        Ok(())
    }
}

/// Whether a class descends through `UHierarchicalInstancedStaticMeshComponent`,
/// and so writes a cluster tree after the ISMC layer.
pub(super) fn is_hierarchical(class: &str) -> bool {
    matches!(
        class,
        "HierarchicalInstancedStaticMeshComponent" | "FoliageInstancedStaticMeshComponent"
    )
}

/// One element of a `UModelComponent`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FModelElement` (ModelComponent.h).
pub struct ModelElement {
    pub map_build_data_id: Guid,
    pub component: i32,
    pub material: i32,
    pub nodes: Vec<u16>,
}

/// `UModelComponent::Serialize`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UModelComponent::Serialize` (ModelComponent.cpp).
pub struct ModelComponentTail {
    pub model: i32,
    pub elements: Vec<ModelElement>,
    pub component_index: u32,
    pub nodes: Vec<u16>,
}

impl ModelComponentTail {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let model = r.i32()?;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "model elements", r.o - 4)?
        };
        let mut elements = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            elements.push(ModelElement {
                map_build_data_id: {
                    let mut g = Guid::default();
                    g.serialize(r)?;
                    g
                },
                component: r.i32()?,
                material: r.i32()?,
                nodes: read_u16_array(r, "element nodes")?,
            });
        }
        Ok(ModelComponentTail {
            model,
            elements,
            component_index: r.u32()?,
            nodes: read_u16_array(r, "component nodes")?,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.model.to_owned())?;
        ar.i32(&mut (self.elements.len() as i32))?;
        for e in &self.elements {
            e.map_build_data_id.clone().serialize(ar)?;
            ar.i32(&mut e.component.to_owned())?;
            ar.i32(&mut e.material.to_owned())?;
            write_u16_array(ar, &e.nodes)?;
        }
        ar.u32(&mut self.component_index.to_owned())?;
        write_u16_array(ar, &self.nodes)
    }
}

/// `AActor`'s tail: an optional name string, then the actor and instance GUIDs.
///
/// Modeled on its own because several actor classes add nothing of their own —
/// `AStaticMeshActor` alone is 69,832 exports whose whole tail is this.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `AActor::Serialize` (Actor.cpp:844).
pub struct ActorTail {
    pub name: Option<FStr>,
    /// `FActorInstanceGuid`.
    pub actor_guid: Guid,
    pub actor_instance_guid: Guid,
}

impl ActorTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let name = (r.u32()? != 0).then(|| r.fstring()).transpose()?;
        let mut actor_guid = Guid::default();
        actor_guid.serialize(r)?;
        let mut actor_instance_guid = Guid::default();
        actor_instance_guid.serialize(r)?;
        Ok(ActorTail {
            name,
            actor_guid,
            actor_instance_guid,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        match &self.name {
            Some(s) => {
                ar.u32(&mut 1)?;
                ar.fstring(&mut s.clone())?;
            }
            None => ar.u32(&mut 0)?,
        }
        self.actor_guid.clone().serialize(ar)?;
        self.actor_instance_guid.clone().serialize(ar)
    }
}
