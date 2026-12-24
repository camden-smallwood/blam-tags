//! Halo 3 and ODST. The includes stand in the kits as `rasterizer\hlsl\*`; the
//! two games declare the same names but for the few marked below, and where a
//! name is missing in one of them no stage of it asks.
//!
//! `Camera_Position`, `Camera_Forward`, `Camera_Left` and `Camera_Up` are
//! uniforms in the D3D9 half of the includes alone. The half we translate reads
//! them out of the columns of `View` (`SHADER_CONST_ALIAS`), and
//! `p_dynamic_light_gel_xform` out of `p_lighting_constant_4`.

engine_constants! {
    TABLE = Halo3 {
        View {
            // hlsl_constant_persist.fx, `ViewVS`.
            ViewProjection = "View_Projection": Mat4,
            View = "View": Mat4,
            CameraForward = "Camera_Forward": Vec3,
            CameraLeft = "Camera_Left": Vec3,
            CameraUp = "Camera_Up": Vec3,
            // Every vertex entry of a surface takes the plane's distance for
            // `SV_ClipDistance`, which our stages leave out.
            ClipPlane = "v_clip_plane": Vec4,
            AlwaysTrue = "v_always_true": UInt,
            // `ViewPS`; `Camera_Position` is the vertex stages' name for it.
            CameraPosition = "Camera_Position_PS" | "Camera_Position": Vec3,
            // `ExposureVS`, `ExposurePS`.
            Exposure = "g_exposure" | "v_exposure": Vec4,
            AltExposure = "g_alt_exposure" | "v_alt_exposure": Vec4,
            // `AtmosphereVS`.
            AtmosphereConstant0 = "v_atmosphere_constant_0": Vec4,
            AtmosphereConstant1 = "v_atmosphere_constant_1": Vec4,
            AtmosphereConstant2 = "v_atmosphere_constant_2": Vec4,
            AtmosphereConstant3 = "v_atmosphere_constant_3": Vec4,
            AtmosphereConstant4 = "v_atmosphere_constant_4": Vec4,
            AtmosphereConstant5 = "v_atmosphere_constant_5": Vec4,
            AtmosphereConstantExtra = "v_atmosphere_constant_extra": Vec4,
            // The rest of hlsl_constant_persist.fx.
            TextureSize = "texture_size": Vec2,
            RenderDebugMode = "p_render_debug_mode": Vec4,
            ShaderPcSpecularEnabled = "p_shader_pc_specular_enabled": Float,
            ShaderPcAlbedoLighting = "p_shader_pc_albedo_lighting": Float,
            LdrGamma2 = "LDR_gamma2": UInt,
            HdrGamma2 = "HDR_gamma2": UInt,
            ActuallyCalcAlbedo = "actually_calc_albedo": UInt,
            // global_registers.fx, `GlobalPS`. The bias is 0 in every pass of
            // both editors: Halo 3 Sapien writes the block at 0x14081A9C0 and
            // only a debug setting nobody turns on would change it.
            GlobalMipBias = "ps_global_mip_bias": Float,
            GlobalViewportRes = "ps_global_viewport_res": Vec2,
            GlobalViewportTopLeftPixel = "ps_global_viewport_top_left_pixel": Vec2,
            GlobalViewportResMultipliers = "ps_global_viewport_res_multipliers": Vec2,
            GlobalViewportBoundsUv = "ps_global_viewport_bounds_uv": Vec4,
            GlobalRenderResolution = "ps_global_render_resolution": Vec2,
            GlobalRenderPixelSize = "ps_global_render_pixel_size": Vec2,
            GlobalIsTextureInViewportFlags = "ps_global_is_texture_in_viewport_flags": UInt,
            // decal_registers.fx.
            PixelKillEnabled = "pixel_kill_enabled": UInt,
            // screen_registers.fx (ODST).
            ScreenspaceXform = "screenspace_xform": Vec4,
            // environment_mapping.fx, the `flat envmap matrix` externs: the
            // rows (1,0,0), (0,0,1), (0,1,0), whatever the view (Halo 3 Sapien
            // 0x14081B3C0, cases 40 to 42).
            FlatEnvmapMatrixX = "UserParameter_flat_envmap_matrix_x": Vec4,
            FlatEnvmapMatrixY = "UserParameter_flat_envmap_matrix_y": Vec4,
            FlatEnvmapMatrixZ = "UserParameter_flat_envmap_matrix_z": Vec4,
            // self_illumination_halogram.fx (ODST).
            GlobalDepthConstants = "UserParameter_global_depth_constants": Vec4,
            GlobalCameraForward = "UserParameter_global_camera_forward": Vec3,
            // foliage.fx: a function of the frame clock alone. Keep it out
            // of the retained object rows shared with non-foliage draws.
            TreeAnimationCoeff = "UserParameter_g_tree_animation_coeff": Float,
            // Halo 3's common.fx (soft fade): from depth to distance in the
            // drawing view, in place of the game camera's compiled planes.
            SoftDepthToDistance = "baboon_soft_depth_to_distance": Vec4,
        }
        Object {
            // hlsl_constant_oneshot.fx.
            PositionCompressionScale = "Position_Compression_Scale": Vec4,
            PositionCompressionOffset = "Position_Compression_Offset": Vec4,
            UvCompressionScaleOffset = "UV_Compression_Scale_Offset": Vec4,
            // hlsl_constant_persist.fx, `LightingPS` and `LightingVS`: the same
            // ten rows for both stages.
            LightingConstant0 = "p_lighting_constant_0" | "v_lighting_constant_0": Vec4,
            LightingConstant1 = "p_lighting_constant_1" | "v_lighting_constant_1": Vec4,
            LightingConstant2 = "p_lighting_constant_2" | "v_lighting_constant_2": Vec4,
            LightingConstant3 = "p_lighting_constant_3" | "v_lighting_constant_3": Vec4,
            LightingConstant4 = "p_lighting_constant_4" | "v_lighting_constant_4": Vec4,
            LightingConstant5 = "p_lighting_constant_5" | "v_lighting_constant_5": Vec4,
            LightingConstant6 = "p_lighting_constant_6" | "v_lighting_constant_6": Vec4,
            LightingConstant7 = "p_lighting_constant_7" | "v_lighting_constant_7": Vec4,
            LightingConstant8 = "p_lighting_constant_8" | "v_lighting_constant_8": Vec4,
            LightingConstant9 = "p_lighting_constant_9" | "v_lighting_constant_9": Vec4,
            // hlsl_constant_oneshot.fx.
            DominantLightDirection = "k_ps_dominant_light_direction": Vec4,
            DominantLightIntensity = "k_ps_dominant_light_intensity": Vec4,
            // hlsl_constant_persist.fx: x, y the weight of the two maps.
            DynamicEnvironmentBlend = "dynamic_environment_blend": Vec4,
            // The simple lights that reach the receiver. The pixel stages
            // declare the number as a `float`, the decorators
            // (decorators_registers.fx) as a `float4` of (number, 0, 5, 0).
            SimpleLightCount = "simple_light_count" | "v_simple_light_count": Vec4,
            SimpleLights = "simple_lights" | "v_simple_lights": Vec4[40],
            // shield_impact_registers.fx.
            BoundSphere = "bound_sphere": Vec4,
            ShieldDynamicQuantities = "shield_dynamic_quantities": Vec4,
            ActiveCamoFactor = "k_ps_active_camo_factor": Vec4,
            // albedo.fx, decal.fx: the change color externs.
            PrimaryChangeColor = "UserParameter_primary_change_color": Vec3,
            SecondaryChangeColor = "UserParameter_secondary_change_color": Vec3,
            TertiaryChangeColor = "UserParameter_tertiary_change_color": Vec3,
            QuaternaryChangeColor = "UserParameter_quaternary_change_color": Vec3,
            // `float4 Nodes[70][3]`.
            Nodes = "Nodes": Vec4[210],
        }
        Material {
            // hlsl_constant_persist.fx: how the BSP's lightmap is packed.
            LightmapCompressConstant0 = "p_lightmap_compress_constant_0": Vec4,
            LightmapCompressConstant1 = "p_lightmap_compress_constant_1": Vec4,
            LightmapCompressConstant2 = "p_lightmap_compress_constant_2": Vec4,
            LightmapCompressConstantUsingDxt = "p_lightmap_compress_constant_using_dxt": UInt,
        }
        Draw {
            // decal_registers.fx.
            Fade = "fade": Float,
            Sprite = "sprite": Vec4,
            // hlsl_constant_oneshot.fx.
            DynamicLightShadowing = "dynamic_light_shadowing": UInt,
            ConstantShadowAlpha = "k_ps_constant_shadow_alpha": Vec4,
            DistortBounds = "k_ps_distort_bounds": Vec4,
            // hlsl_constant_persist.fx, `ShadowProjVS`, `DynamicLightClipVS`,
            // `StipplePS` (ODST).
            ShadowProjection = "Shadow_Projection": Mat4,
            DynamicLightClipPlane = "v_dynamic_light_clip_plane": Vec4[6],
            StippleThreshold = "stipple_threshold": Float,
            // decorators_registers.fx: the sun of the block's cluster.
            DecoratorSunDirection = "sun_direction": Vec3,
            DecoratorSunColor = "sun_color": Vec3,
        }
    }
}
