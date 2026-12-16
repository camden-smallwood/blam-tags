

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::decorators::decorator_tag_definitions::DecoratorMesh;
    use blam_sim::decorators::decorator_tag_definitions::DecoratorType;
    use blam_sim::decorators::decorator_placement_reach::Layout;
    use blam_sim::decorators::decorator_bake_reach::unpack_uhend3n;

    fn two_types() -> DecoratorSet {
        let quad = DecoratorMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
            normals: vec![[0.0, -1.0, 0.0]; 4],
            texcoords: vec![[0.0, 0.0]; 4],
            strip: vec![0, 1, 2, 3],
            indices: vec![0, 1, 2, 2, 1, 3],
        };
        let placement = |type_index: usize, x: f32| Placement {
            type_index,
            position: [x, 2.0, 0.5],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            motion: 0.5,
            tint: [1.0; 3],
            ground_tint: 0.0,
        };
        DecoratorSet {
            types: vec![DecoratorType::default(), DecoratorType::default()],
            meshes: vec![quad.clone(), quad].into(),
            placements: vec![placement(0, 1.0), placement(1, 3.0), placement(1, 30.0)],
            layout: Layout { light: 1.0, ..Default::default() },
            ..Default::default()
        }
    }

    /// The patch's placements become the level layer's blocks: gridded by
    /// the cull block size (two cells here), each instance's UHenD3N
    /// position decoding back to its placement within its block's bounds
    /// and its mesh byte the type's `mesh`. The control: a hidden type is
    /// not packed, and the mesh byte without the remap would be the type.
    #[test]
    fn a_sets_placements_become_reachs_blocks() {
        let set = two_types();
        let definition = ReachDecoratorSetDefinition { type_meshes: vec![5, 7], cull_block_size: 10.0, ..ReachDecoratorSetDefinition::default() };
        let decorators = set_blocks(&set, &[true, true], definition.clone());
        let bsp = &decorators.bsps[0];
        let blocks = &bsp.clusters[0];
        assert_eq!(blocks.len(), 2, "{blocks:?}");
        assert_eq!(blocks.iter().map(|b| b.count).sum::<u16>(), 3);
        let buffer = &bsp.buffers[0];
        let mut found = Vec::new();
        for block in blocks {
            for k in 0..usize::from(block.count) {
                let at = block.byte_offset as usize + 16 * k;
                let unit = unpack_uhend3n(u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap()));
                let x = block.bounds_min[0] + unit[0] * block.bounds_size[0];
                found.push((x, buffer[at + 7]));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let xs: Vec<f32> = found.iter().map(|f| f.0).collect();
        assert!(xs.iter().zip([1.0, 3.0, 30.0]).all(|(x, want)| (x - want).abs() < 0.05), "{xs:?}");
        assert_eq!(found.iter().map(|f| f.1).collect::<Vec<_>>(), [5, 7, 7], "the type's mesh, not the type (0, 1, 1)");
        let only = set_blocks(&set, &[true, false], definition);
        assert_eq!(only.bsps[0].clusters[0].iter().map(|b| b.count).sum::<u16>(), 1, "the control: type 1 hidden");
    }

    /// With the Distance card's fade off the set's one level draws whole far
    /// from the camera (the level's rule chooses it, fade 1); the control,
    /// the fade on with the tag's levels, culls it there.
    #[test]
    fn fade_off_draws_the_shown_level_whole() {
        use crate::decorators::decorators_reach::reach_lod_choice;
        use crate::decorators::decorators_reach::reach_lod_distance;
        let mut set = two_types();
        let tag_levels = ReachDecoratorSetDefinition {
            render_model: Some(TagRef { group: "render_model".into(), path: "base".into() }),
            lod_models: [Some(TagRef { group: "render_model".into(), path: "far".into() }), None, None],
            lods: [DecoratorLod { start: 4.0, end: 10.0, ..DecoratorLod::default() }, DecoratorLod { start: 10.0, end: 20.0, ..DecoratorLod::default() }, DecoratorLod::default(), DecoratorLod::default()],
            ..ReachDecoratorSetDefinition::default()
        };
        let x = reach_lod_distance(500.0, 1.0, 1.0, 3.0);
        let whole = preview_definition(tag_levels.clone(), &set, REACH_WHOLE_END);
        let levels: Vec<DecoratorLod> = whole.postprocessed_levels([true, false, false, false]).iter().map(|level| level.lod).collect();
        assert_eq!(levels.len(), 1);
        assert_eq!(reach_lod_choice(&levels, x), Some((0, 1.0, false)), "drawn whole far off");
        assert_eq!(crate::rasterizer::rasterizer_stipple_reach::fade_byte(1.0), 255, "a whole level's byte");
        assert_eq!(whole.lod_models, [None, None, None]);
        set.layout.fade = true;
        let game = preview_definition(tag_levels, &set, REACH_WHOLE_END);
        let levels: Vec<DecoratorLod> = game.postprocessed_levels([true, true, false, false]).iter().map(|level| level.lod).collect();
        assert_eq!(reach_lod_choice(&levels, x), None, "the control: the game's levels cull it");
    }

    /// The frame lays the stipple pattern before the decorators (whose
    /// cross-fade tests it) and composites the accumulation; the control:
    /// the decorators' stage tests a stencil only the pattern stages write.
    #[test]
    fn the_frame_lays_the_pattern_before_the_decorators() {
        let frame = reach_decorator_set_frame(ShaderId(9), [0.0; 3]);
        let names: Vec<&str> = frame.stages.iter().map(|stage| stage.name).collect();
        let pattern = names.iter().position(|n| *n == "reach decorator stipple").expect("the pattern");
        let decorators = names.iter().position(|n| *n == "decorators").expect("the decorators");
        assert!(pattern < decorators && decorators < names.len() - 1, "{names:?}");
        assert_eq!(*names.last().unwrap(), "composite");
        assert_eq!(frame.shaders.len(), 3, "the pattern's three shaders");
        let writes_stencil: Vec<&str> = frame.stages.iter().filter(|s| s.state_override.as_ref().is_some_and(|state| state.stencil.state().write_mask != 0)).map(|s| s.name).collect();
        assert!(writes_stencil.iter().all(|n| *n == "reach decorator stipple") && !writes_stencil.is_empty(), "{writes_stencil:?}");
    }

}
