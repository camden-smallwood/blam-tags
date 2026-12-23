//! Halo: Reach. Most names stand in `shared\..\hlsl_constant_global_list`; the
//! include of any other is named beside it.
//!
//! Names of the D3D9 half that are no uniforms in the half we translate:
//! `Camera_Position`, `Camera_Right`, `Camera_Up` and `Camera_Backward` are
//! read out of `Camera_To_World`, the vertex stages' `Shadow_Projection` out of
//! `v_lighting_constant_0..3`, and `p_dynamic_light_gel_xform`,
//! `Shadow_Projection_z`, `p_shadow_dir` and `k_ps_active_camo_factor` out of
//! `p_lighting_constant_0..9`. The `lightprobe_*_ps` are textures.

engine_constants! {
    TABLE = Reach {
        View {
            // `ViewVS`.
            ViewProjection = "View_Projection": Mat4,
            CameraToWorld = "Camera_To_World": Mat4,
            ClipPlane = "v_clip_plane": Vec4,
            // `ViewPS`.
            CameraPosition = "Camera_Position_PS": Vec3,
            // On in a frame that makes the shadow mask.
            ShadowMaskEnabled = "shadow_mask_enabled": UInt,
            // `ExposureVS`, `ExposurePS`.
            Exposure = "g_exposure" | "v_exposure": Vec4,
            AltExposure = "g_alt_exposure" | "v_alt_exposure": Vec4,
            // shared\atmosphere_registers, `AtmosphereFogVS`: the vertex fog of
            // the transparent entries. `s_atmosphere_precomputed_LUT_constants`
            // is `float4 lut_data[4]`, `s_fog_light_constants` three `float4`.
            LutConstants = "k_vs_LUT_constants": Vec4[4],
            FogConstants = "k_vs_fog_constants": Vec4[3],
            EnableAtmFog = "k_vs_boolean_enable_atm_fog": UInt,
            // `FogVS`: the planar fog of a surface; off at 0.
            PlanarFogConstant0 = "k_vs_planar_fog_constant_0": Vec4,
            PlanarFogConstant1 = "k_vs_planar_fog_constant_1": Vec4,
            // Sapien 0x140B69AF0 enables the wet surface entries for the view.
            EnableWetEffect = "ps_boolean_enable_wet_effect" | "vs_boolean_enable_wet_effect": UInt,
            // decorators\decorators_registers: (0, 1 / scale, scroll u,
            // scroll v) of sky 0's cloud, 0 without one (Sapien 0x140B1D450
            // uploads it as 0xC0029).
            CloudMotion = "v_cloud_motion": Vec4,
            AntialiasScalars = "antialias_scalars" | "vs_antialias_scalars": Vec4,
            CameraVelocity = "vs_camera_velocity": Vec4,
            TextureSize = "texture_size": Vec2,
            RenderDebugMode = "p_render_debug_mode": Vec4,
            ShaderPcSpecularEnabled = "p_shader_pc_specular_enabled": Float,
            ShaderPcAlbedoLighting = "p_shader_pc_albedo_lighting": Float,
            EnableImposterCapture = "k_boolean_enable_imposter_capture": UInt,
            // Outside of imposters, where the two hold changing colors, only
            // the tessellated deforms read them, which we do not draw.
            HiddenFromCompiler = "k_vs_hidden_from_compiler": Vec4,
            TessellationParameter = "k_vs_tessellation_parameter": Vec4,
            // effects\decal, effects\screen.
            PixelKillEnabled = "pixel_kill_enabled": UInt,
            ScreenspaceXform = "screenspace_xform": Vec4,
            // templated\environment_mapping: (1,0,0), (0,0,1), (0,1,0) (Sapien
            // 0x140B593D0, cases 21 to 23).
            FlatEnvmapMatrixX = "UserParameter_flat_envmap_matrix_x": Vec4,
            FlatEnvmapMatrixY = "UserParameter_flat_envmap_matrix_y": Vec4,
            FlatEnvmapMatrixZ = "UserParameter_flat_envmap_matrix_z": Vec4,
            // templated\self_illumination_halogram.
            GlobalDepthConstants = "UserParameter_global_depth_constants": Vec4,
            GlobalCameraForward = "UserParameter_global_camera_forward": Vec3,
            // templated\foliage uses the same timer for the entire view.
            TreeAnimationCoeff = "UserParameter_g_tree_animation_coeff": Float,
        }
        Object {
            PositionCompressionScale = "Position_Compression_Scale": Vec4,
            PositionCompressionOffset = "Position_Compression_Offset": Vec4,
            UvCompressionScaleOffset = "UV_Compression_Scale_Offset": Vec4,
            // `LightingPS`, `LightingVS` (0 to 3): two vMF lobes.
            LightingConstant0 = "p_lighting_constant_0" | "v_lighting_constant_0": Vec4,
            LightingConstant1 = "p_lighting_constant_1" | "v_lighting_constant_1": Vec4,
            LightingConstant2 = "p_lighting_constant_2" | "v_lighting_constant_2": Vec4,
            LightingConstant3 = "p_lighting_constant_3" | "v_lighting_constant_3": Vec4,
            LightingConstant4 = "p_lighting_constant_4": Vec4,
            LightingConstant5 = "p_lighting_constant_5": Vec4,
            LightingConstant6 = "p_lighting_constant_6": Vec4,
            LightingConstant7 = "p_lighting_constant_7": Vec4,
            LightingConstant8 = "p_lighting_constant_8": Vec4,
            LightingConstant9 = "p_lighting_constant_9": Vec4,
            // `MeshPS`, `MeshVS`.
            AnalyticalLightDirection = "k_ps_analytical_light_direction" | "v_analytical_light_direction": Vec4,
            AnalyticalLightIntensity = "k_ps_analytical_light_intensity" | "v_analytical_light_intensity": Vec4,
            // World-to-picture transform for the light that reaches this receiver.
            AnalyticalGelXform = "p_analytical_gel_xform": Vec4[3],
            BounceLightDirection = "k_ps_bounce_light_direction": Vec4,
            BounceLightIntensity = "k_ps_bounce_light_intensity": Vec4,
            IsUberLightDirectional = "k_ps_bool_is_uber_light_directional": UInt,
            PerVertexLightingOffset = "per_vertex_lighting_offset": Vec4,
            // MeshVS/MeshPS: the BSP atlas offset and single-probe wetness
            // vary per piece (Reach MCC 0x140B69910, 0x140B67A70).
            WetnessConstants = "k_vs_wetness_constants": Vec4,
            WetnessCoefficients = "k_ps_wetness_coefficients": Vec4,
            RainRippleCoefficients = "k_ps_rain_ripple_coefficients": Vec4,
            ObjectVelocity = "object_velocity" | "vs_object_velocity": Vec4,
            ActiveCamoFactor = "k_vs_active_camo_factor": Vec4,
            // A `uint` in `SimpleLightsPS`, an `int` in the decorators.
            SimpleLightCount = "simple_light_count" | "v_simple_light_count": UInt,
            SimpleLights = "simple_lights" | "v_simple_lights": Vec4[40],
            // templated\albedo, effects\decal.
            PrimaryChangeColor = "UserParameter_primary_change_color": Vec3,
            SecondaryChangeColor = "UserParameter_secondary_change_color": Vec3,
            TertiaryChangeColor = "UserParameter_tertiary_change_color": Vec3,
            QuaternaryChangeColor = "UserParameter_quaternary_change_color": Vec3,
            // `float4 Nodes[70][3]`.
            Nodes = "Nodes": Vec4[210],
        }
        Material {
            LightmapCompressConstant0 = "p_lightmap_compress_constant_0": Vec4,
            // The room's cubemap: x and y what is added to the level of the two
            // maps (Sapien 0x140B5A0E0, uploaded at 0x140B5A710 as 0x570001).
            DynamicEnvironmentBlend = "dynamic_environment_blend": Vec4,
        }
        Draw {
            // effects\decal.
            Fade = "fade": Float,
            Sprite = "sprite": Vec4,
            DynamicLightShadowing = "dynamic_light_shadowing": UInt,
            ShadowPixelSize = "shadow_pixel_size": Vec4,
            ConstantShadowAlpha = "k_ps_constant_shadow_alpha": Vec4,
            // Declared once for the view, but each reader has its own: a shield
            // keeps its depth fade there, a filter its focus.
            DepthConstants = "depth_constants": Vec4,
            // shared\dynamic_light_clip_registers.
            DynamicLightClipPlane = "v_dynamic_light_clip_plane": Vec4[6],
            // decorators\decorators_registers.
            DecoratorSunDirection = "sun_direction": Vec3,
            DecoratorSunColor = "sun_color": Vec3,
            // `deform_object_imposter` alone asks.
            RenderRigidImposter = "k_bool_render_rigid_imposter": UInt,
            ImposterChangingColor0 = "k_ps_imposter_changing_color_0": Vec4,
            ImposterChangingColor1 = "k_ps_imposter_changing_color_1": Vec4,
            ImposterChangingColor2 = "k_ps_imposter_changing_color_2": Vec4,
            ImposterChangingColor3 = "k_ps_imposter_changing_color_3": Vec4,
        }
    }
}
