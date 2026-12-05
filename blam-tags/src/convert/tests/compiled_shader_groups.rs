/// A group that carries `xenon compiled shader` holds microcode no byte
/// order turns into DX9 bytecode, so every one must be refused, whichever
/// MCC game declares it.
#[test]
fn every_group_holding_xenon_shader_microcode_is_a_compiled_shader_group() {
    let root = crate::convert::locate_definitions_root();
    let mut checked = 0;
    for game in ["haloreach_mcc", "halo4_mcc", "halo3_mcc", "halo2amp_mcc"] {
        let Ok(entries) = std::fs::read_dir(root.join(game)) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
            if stem.starts_with('_') || path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            if text.contains("xenon compiled shader") {
                assert!(crate::convert::is_compiled_shader_group(stem), "{game}/{stem} is not refused");
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no definitions were found to check");
    assert!(!crate::convert::is_compiled_shader_group("bitmap"));
}
