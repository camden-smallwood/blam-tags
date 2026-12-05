//! Actor and component tails: actor, scene, static-mesh, instanced and model components.

use super::*;

/// An `FColorVertexBuffer`: a component's per-LOD override colours, and a
/// skeletal mesh LOD's vertex colours (`SkelStreamedData::colors`).
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FColorVertexBuffer` (ColorVertexBuffer.h).
pub struct ColorVertexBuffer {
    pub strip: StripDataFlags,
    pub stride: i32,
    /// The vertex count. The skeletal mesh reader reads it as a `uint32` and
    /// keeps its bits here.
    pub num_vertices: i32,
    /// The colours. In a component's override colours they are present only
    /// when there are vertices *and* audio-visual data survived stripping; in
    /// a skeletal mesh LOD, whenever the count is non-zero.
    pub colors: Option<BulkArray>,
}

/// One entry of `UStaticMeshComponent::LODData`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FStaticMeshComponentLODInfo` (StaticMeshComponent.h).
pub struct StaticMeshComponentLodInfo {
    pub strip: StripDataFlags,
    /// `MapBuildDataId` then `OriginalMapBuildDataId`, written only when
    /// audio-visual data was not stripped (global strip bit 1).
    pub map_build_data: Option<[Guid; 2]>,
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
        let n = native_count(r, "LODData")?;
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

    pub fn write(&self, ar: &mut impl Put) -> Result<()> {
        ar.put_i32(self.lod_data.len() as i32)?;
        for lod in &self.lod_data {
            write_lod_info(ar, lod)?;
        }
        match self.mesh_paint_texture {
            Some(v) => {
                ar.put_u32(1)?;
                ar.put_i32(v)
            }
            None => ar.put_u32(0),
        }
    }
}

fn read_lod_info(r: &mut Reader) -> Result<StaticMeshComponentLodInfo> {
    let strip = StripDataFlags::read(r)?;
    // Bit 1 = audio/visual data stripped.
    let map_build_data = if !strip.audio_visual_stripped() {
        Some([read_one::<Guid>(r)?, read_one::<Guid>(r)?])
    } else {
        None
    };
    let vertex_colors = if strip.class_data_stripped(1) {
        None
    } else if r.u8()? != 1 {
        Some(None)
    } else {
        let cb_strip = StripDataFlags::read(r)?;
        let stride = r.i32()?;
        let num_vertices = r.i32()?;
        let colors = if num_vertices > 0 && !cb_strip.audio_visual_stripped() {
            Some(BulkArray::read(r, "OverrideVertexColors")?)
        } else {
            None
        };
        Some(Some(ColorVertexBuffer {
            strip: cb_strip,
            stride,
            num_vertices,
            colors,
        }))
    };
    Ok(StaticMeshComponentLodInfo {
        strip,
        map_build_data,
        vertex_colors,
    })
}

fn write_lod_info(ar: &mut impl Put, lod: &StaticMeshComponentLodInfo) -> Result<()> {
    lod.strip.write(ar)?;
    match (&lod.map_build_data, !lod.strip.audio_visual_stripped()) {
        (Some(ids), true) => {
            for id in ids {
                id.clone().serialize(ar)?;
            }
        }
        (None, false) => {}
        // The strip flags decide whether these bytes exist, so a model that
        // disagrees with its own flags would write a different length than it
        // read. Fail rather than silently pick one.
        _ => bail!("map build data presence disagrees with the strip flags"),
    }
    match (&lod.vertex_colors, lod.strip.class_data_stripped(1)) {
        (None, true) => {}
        (Some(v), false) => match v {
            None => ar.put_u8(0)?,
            Some(cb) => {
                ar.put_u8(1)?;
                cb.strip.write(ar)?;
                ar.put_i32(cb.stride)?;
                ar.put_i32(cb.num_vertices)?;
                match (&cb.colors, cb.num_vertices > 0 && !cb.strip.audio_visual_stripped()) {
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
/// for them to be computed once for game (see `scene_component_writes_bounds`
/// for what the block can and cannot say about that).
///
/// `None` means the property flag was clear, so *nothing* is written — not even
/// the four-byte present flag. That distinction is the whole difficulty: the
/// bytes that exist depend on a value in the property block.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `USceneComponent::Serialize` (SceneComponent.cpp).
pub struct SceneComponentTail {
    pub bounds: Option<Option<BoxSphereBounds>>,
}

/// Read `USceneComponent`'s bounds: nothing at all unless the property block
/// says they are written, then a four-byte present flag and the bounds.
pub(super) fn read_scene_bounds(
    r: &mut Reader,
    block: &PropertyBlock,
) -> Result<Option<Option<BoxSphereBounds>>> {
    Ok(if scene_component_writes_bounds(block) {
        Some(if r.u32()? != 0 {
            Some(read_one::<BoxSphereBounds>(r)?)
        } else {
            None
        })
    } else {
        None
    })
}

/// Write what [`read_scene_bounds`] read. The property block decides whether
/// these bytes exist, so a model that disagrees with it would change the
/// tail's length and is refused.
pub(super) fn write_scene_bounds(
    ar: &mut impl Put,
    block: &PropertyBlock,
    bounds: &Option<Option<BoxSphereBounds>>,
) -> Result<()> {
    match (bounds, scene_component_writes_bounds(block)) {
        (Some(b), true) => match b {
            Some(bounds) => {
                ar.put_u32(1)?;
                bounds.clone().serialize(ar)?;
            }
            None => ar.put_u32(0)?,
        },
        (None, false) => {}
        _ => bail!("scene component bounds disagree with the property block"),
    }
    Ok(())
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
        let n = native_count(r, "UCSModifiedProperties")?;
        let ucs_modified_properties: Vec<UcsModifiedProperty> =
            read_vec(r, "UCSModifiedProperties", n)?;
        let bounds = read_scene_bounds(r, block)?;
        Ok(SceneComponentChainTail {
            actor_component: ActorComponentTail {
                ucs_modified_properties,
            },
            scene_component: SceneComponentTail { bounds },
        })
    }

    pub fn write(&self, ar: &mut impl Put, block: &PropertyBlock) -> Result<()> {
        write_scene_chain(ar, block, &self.actor_component, &self.scene_component)
    }
}

/// The `UActorComponent` and `USceneComponent` layers every component chain
/// tail starts with: the UCS-modified properties, then the bounds the property
/// block says are there.
fn write_scene_chain(
    ar: &mut impl Put,
    block: &PropertyBlock,
    actor_component: &ActorComponentTail,
    scene_component: &SceneComponentTail,
) -> Result<()> {
    write_vec(ar, &actor_component.ucs_modified_properties)?;
    write_scene_bounds(ar, block, &scene_component.bounds)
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

    pub fn write(&self, ar: &mut impl Put, block: &PropertyBlock) -> Result<()> {
        write_scene_chain(ar, block, &self.actor_component, &self.scene_component)?;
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
                custom_data: TypedBulkArray::read(r, "PerInstanceSMCustomData", 4, |c| c.f32())?,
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

    pub fn write(&self, ar: &mut impl Put) -> Result<()> {
        ar.put_u32(u32::from(self.cooked))?;
        match &self.instances {
            Some(b) => {
                ar.put_u32(1)?;
                b.transforms.write(ar, write_matrix)?;
                b.custom_data.write(ar, |v| v.to_le_bytes().to_vec())?;
            }
            None => ar.put_u32(0)?,
        }
        // `cooked` decides whether the render flag exists at all, so a model
        // that disagrees with itself would write a different length.
        match (&self.render, self.cooked) {
            (Some(r), true) => match r {
                Some((a, b)) => {
                    ar.put_u32(1)?;
                    a.write(ar)?;
                    b.write(ar)?;
                }
                None => ar.put_u32(0)?,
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

    /// The node's fields in order (fields are evaluated as written).
    fn read(c: &mut crate::io::slice::Cursor<'_>) -> Result<Self, crate::io::slice::OutOfBounds> {
        fn v(c: &mut crate::io::slice::Cursor<'_>) -> Result<[f32; 3], crate::io::slice::OutOfBounds> {
            Ok([c.f32()?, c.f32()?, c.f32()?])
        }
        Ok(ClusterNode {
            bound_min: v(c)?,
            first_child: c.i32()?,
            bound_max: v(c)?,
            last_child: c.i32()?,
            first_instance: c.i32()?,
            last_instance: c.i32()?,
            min_instance_scale: v(c)?,
            max_instance_scale: v(c)?,
        })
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

    pub fn write(&self, ar: &mut impl Put, block: &PropertyBlock) -> Result<()> {
        write_scene_chain(ar, block, &self.actor_component, &self.scene_component)?;
        self.static_mesh_component.write(ar)?;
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
        let n = native_count(r, "model elements")?;
        let mut elements = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            elements.push(ModelElement {
                map_build_data_id: read_one::<Guid>(r)?,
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

    pub(super) fn write(&self, ar: &mut impl Put) -> Result<()> {
        ar.put_i32(self.model)?;
        ar.put_i32(self.elements.len() as i32)?;
        for e in &self.elements {
            e.map_build_data_id.clone().serialize(ar)?;
            ar.put_i32(e.component)?;
            ar.put_i32(e.material)?;
            write_u16_array(ar, &e.nodes)?;
        }
        ar.put_u32(self.component_index)?;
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
        let actor_guid = read_one::<Guid>(r)?;
        let actor_instance_guid = read_one::<Guid>(r)?;
        Ok(ActorTail {
            name,
            actor_guid,
            actor_instance_guid,
        })
    }

    pub fn write(&self, ar: &mut impl Put) -> Result<()> {
        match &self.name {
            Some(s) => {
                ar.put_u32(1)?;
                ar.put_fstring(s)?;
            }
            None => ar.put_u32(0)?,
        }
        self.actor_guid.clone().serialize(ar)?;
        self.actor_instance_guid.clone().serialize(ar)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MapBuildDataId` then `OriginalMapBuildDataId`, each an `FGuid`, and
    /// the tail writes back the bytes it read.
    #[test]
    fn a_lod_info_reads_its_map_build_data_as_two_guids_in_order() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1i32.to_le_bytes()); // LODData count
        bytes.extend_from_slice(&[0, 0]); // strip flags: nothing stripped
        bytes.extend((0u8..32).collect::<Vec<_>>());
        bytes.push(0); // no override vertex colours
        bytes.extend_from_slice(&0u32.to_le_bytes()); // no mesh paint texture
        let names: Vec<String> = Vec::new();
        let mut r = Reader::new(&bytes, &names);
        let tail = StaticMeshComponentTail::read(&mut r).unwrap();
        assert_eq!(r.o, bytes.len());
        let [first, second] = tail.lod_data[0].map_build_data.expect("not stripped");
        assert_eq!(first.0[0], i32::from_le_bytes([0, 1, 2, 3]));
        assert_eq!(second.0[0], i32::from_le_bytes([16, 17, 18, 19]));
        let mut w = Writer::new();
        tail.write(&mut w).unwrap();
        assert_eq!(w.into_bytes(), bytes);
    }
}
