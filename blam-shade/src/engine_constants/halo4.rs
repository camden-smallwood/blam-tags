//! Halo 4 and Halo 2 Anniversary: `core\engine_parameters.fxh`, which every
//! `material_shader` carries. The two games declare the same but for
//! `vs_material_generic_parameters`, which Anniversary alone has.
//!
//! The camera's axes and position are read out of the columns of the two
//! camera matrices, and `vs_model_world_matrix[3]` is
//! `vs_model_skinning_matrices` under another name. `vs_atmosphere_fog_table`
//! and the `bsp_lightprobe` names are textures.

engine_constants! {
    TABLE = Halo4 {
        View {
            // `EngineViewVS`.
            ViewProjection = "vs_view_view_projection_matrix": Mat4,
            CameraToWorld = "vs_view_camera_to_world_matrix" | "ps_camera_to_world_matrix": Mat4,
            PreviousViewProjection = "vs_previousViewProjectionMatrix": Mat4,
            ClipPlane = "vs_clip_plane": Vec4,
            // `EngineViewPS`.
            WorldspaceNormalAxis = "ps_worldspace_normal_axis": Mat3,
            Exposure = "ps_view_exposure" | "vs_view_exposure": Vec4,
            AltExposure = "ps_view_self_illum_exposure" | "vs_view_self_illum_exposure": Vec4,
            TilingVposOffset = "ps_tiling_vpos_offset": Vec4,
            // `EngineFrameVS`, `EngineFramePS`.
            Time = "ps_time" | "vs_time": Vec4,
            // `EngineAtmosphere`, `EngineAtmosphereFlags`.
            AtmosphereConstant0 = "s_atmosphere_constant_0": Vec4,
            AtmosphereConstant1 = "s_atmosphere_constant_1": Vec4,
            AtmosphereConstant2 = "s_atmosphere_constant_2": Vec4,
            AtmosphereConstant3 = "s_atmosphere_constant_3": Vec4,
            AtmosphereConstant4 = "s_atmosphere_constant_4": Vec4,
            AtmosphereConstant5 = "s_atmosphere_constant_5": Vec4,
            AtmosphereConstant6 = "s_atmosphere_constant_6": Vec4,
            AtmosphereConstant7 = "s_atmosphere_constant_7": Vec4,
            AtmosphereConstant8 = "s_atmosphere_constant_8": Vec4,
            AtmosphereConstant9 = "s_atmosphere_constant_9": Vec4,
            AtmosphereFogEnable = "s_atmosphere_fog_enable": UInt,
            AtmosphereFogLightEnable = "s_atmosphere_fog_light_enable": UInt,
            // `DepthFadePS`, `VisionModeCorePS`: from depth to distance.
            DepthConstants = "psDepthConstants": Vec4,
            // `EngineMaterialPS`: the target's (w, h, 1/w, 1/h).
            TextureSize = "ps_textureSize": Vec4,
            // decorators\decorators.
            AntialiasScalars = "vs_antialias_scalars": Vec4,
            SoftDepthToDistance = "baboon_soft_depth_to_distance": Vec4,
            // The outer floating-shadow cascade, shared by the view's receivers.
            FloatingShadowInverseFrustumTransform = "vs_floating_shadow_inverse_frustum_transform": Vec4[3],
        }
        Object {
            // `EngineCompressionInfoVS`. The `vs_skinningCompression` rows
            // belong to matrices read from a vertex stream
            // (`USE_VERTEX_STREAM_SKINNING`), which no pass of ours defines.
            PositionCompressionScale = "vs_mesh_position_compression_scale": Vec4,
            PositionCompressionOffset = "vs_mesh_position_compression_offset": Vec4,
            UvCompressionScaleOffset = "vs_mesh_uv_compression_scale_offset": Vec4,
            // `EngineMeshVS`: z the first vertex of the baked light.
            MeshLightmapCompressConstant = "vs_mesh_lightmap_compress_constant": Vec4,
            ObjectVelocity = "vs_object_velocity": Vec4,
            // `EngineMaterialPS`: rows 0 to 3 the object's change colors, as a
            // material's own functions leave them.
            MaterialObjectParameters = "ps_material_object_parameters": Vec4[4],
            // `EngineModelLightingPS`: two vMF lobes, the probe's harmonics
            // and the analytic light with its gobo.
            LightingConstants = "ps_lighting_constants": Vec4[4],
            ModelShLighting = "ps_model_sh_lighting": Vec4[8],
            // `EngineModelLightingPS`: the BSP or object's floating sun.
            FloatingShadowLightDirection = "ps_floating_shadow_light_direction": Vec4,
            FloatingShadowLightIntensity = "ps_floating_shadow_light_intensity": Vec4,
            StaticFloatingShadowSharpening = "ps_static_floating_shadow_sharpening": Vec4,
            AnalyticLightPosition = "ps_analytic_light_position": Vec4,
            AnalyticLightIntensity = "ps_analytic_light_intensity": Vec4,
            AnalyticLightGoboRotationMatrix0 = "ps_analytic_light_gobo_rotation_matrix_0": Vec4,
            AnalyticLightGoboRotationMatrix1 = "ps_analytic_light_gobo_rotation_matrix_1": Vec4,
            AnalyticLightGoboRotationMatrix2 = "ps_analytic_light_gobo_rotation_matrix_2": Vec4,
            // `EngineBSPBoolPS`: which of the lights the instance has.
            UsingFloatingSun = "ps_boolean_using_floating_sun": UInt,
            UsingAnalyticLight = "ps_boolean_using_analytic_light": UInt,
            UsingAnalyticLightGobo = "ps_boolean_using_analytic_light_gobo": UInt,
            UsingStaticLightmapOnly = "ps_boolean_using_static_lightmap_only": UInt,
            // decorators\decorators.
            SimpleLightCount = "v_simple_light_count": UInt,
            SimpleLights = "v_simple_lights": Vec4[40],
            // `float4 vs_model_skinning_matrices[70][3]`.
            Nodes = "vs_model_skinning_matrices": Vec4[210],
        }
        Material {
            // `EngineBSPVS`, `EngineBSPPS`, `EngineBSPBoolPS`: how the BSP's
            // lightmap is packed; the sharpened falloff is on.
            VertexLightmapCompressConstant = "vs_bsp_lightmap_compress_constant": Vec4,
            LightmapCompressConstant1 = "ps_bsp_lightmap_compress_constant_1": Vec4,
            LightmapCompressConstant2 = "ps_bsp_lightmap_compress_constant_2": Vec4,
            LightmapScaleConstants = "ps_bsp_lightmap_scale_constants": Vec4,
            EnableSharpenedFalloff = "ps_bsp_boolean_enable_sharpened_falloff": UInt,
            // `EngineViewPS`, but a value of the BSP's lightmap.
            DebugAmbientIntensity = "ps_debug_ambient_intensity": Vec4,
            // `EngineForgeLightmapVS`, `EngineForgeLightmapPS`.
            VertexForgeLightmapPackingConstant = "vs_forge_lightmap_packing_constant": Vec4,
            ForgeLightmapPackingConstant = "ps_forge_lightmap_packing_constant": Vec4,
            ForgeLightmapCompressConstant = "ps_forge_lightmap_compress_constant": Vec4,
            // `EngineModelVS`, `EngineModelPS`.
            MaterialBlendConstant = "ps_material_blend_constant" | "vs_material_blend_constant": Vec4,
            // `EngineMaterialTransformPS`: by sampler.
            MaterialShaderTransforms = "ps_material_shader_transforms": Vec4[12],
        }
        Draw {
            // `EngineMaterialPS`: what the pass itself passes to its material,
            // so its meaning changes from one kind of draw to the next.
            MaterialGenericParameters = "ps_material_generic_parameters": Vec4[4],
            VertexMaterialGenericParameters = "vs_material_generic_parameters": Vec4[4],
            // `EngineModelPS`: the light of a light pass.
            DynamicLights = "ps_dynamic_lights": Vec4[5],
            DynamicLightGoboRotation = "ps_dynamic_light_gobo_rotation": Mat4x3,
            LightRotation = "ps_light_rotation": Mat4x3,
            CloudConstant = "ps_cloud_constant": Vec4,
            DynamicLightShadowing = "ps_dynamic_light_shadowing": UInt,
            DynamicLightPhysicallyCorrect = "ps_dynamic_light_physically_correct": UInt,
            DynamicLightGobo = "ps_dynamic_light_gobo": UInt,
            // `EngineViewPS`, set by the passes that apply a shadow.
            ShadowDirection = "ps_shadow_direction": Vec4,
            ConstantShadowAlpha = "ps_constant_shadow_alpha": Vec4,
            // `EngineViewVS`, `EngineViewPS`: the sun of a decorator block's
            // cluster.
            AnalyticalLightDirection = "vs_analytical_light_direction" | "ps_analytical_light_direction": Vec4,
            AnalyticalLightIntensity = "vs_analytical_light_intensity": Vec4,
            // `EngineMeshVS`.
            RenderRigidImposter = "vs_render_rigid_imposter": UInt,
        }
    }
}
