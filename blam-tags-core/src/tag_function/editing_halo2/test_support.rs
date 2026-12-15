//! Halo 2 classic shader fixtures for tests of the function and shader
//! parameter writers, shared with the editors' own tests (`test-kits`).

#![allow(
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    reason = "test fixtures: a fixture that cannot be built fails the test that asked for it"
)]

use crate::tag_files::tag_group_editing::{add_block_element, clear_block, set_field_value};
use crate::test_kits::{TempDir, definition};
use crate::{H2Function, TagFieldData, TagFile};

/// An empty Halo 2 `shader` in its classic container.
pub fn h2_classic_shader_tag() -> TagFile {
    let mut tag = TagFile::new(definition("halo2_mcc/shader.json")).unwrap();
    let mut header = vec![0; 64];
    header[36..40].copy_from_slice(b"hsmr");
    header[56..58].copy_from_slice(&0u16.to_le_bytes());
    header[60..64].copy_from_slice(b"!MLB");
    tag.container = crate::tag_files::single_tag_file::TagContainer::Classic {
        engine: crate::tag_files::tag_files_dx9::ClassicEngine::Halo2V4,
        header,
    };
    tag
}

/// A Halo 2 shader with `index + 1` parameters and one animation property
/// on parameter `index`, and the path of that property's function bytes.
pub fn h2_shader_with_animation(index: usize) -> (TagFile, String) {
    let mut tag = h2_classic_shader_tag();
    for _ in 0..=index {
        add_block_element(&mut tag, "parameters").unwrap();
    }
    add_block_element(&mut tag, &format!("parameters[{index}]/animation properties")).unwrap();
    (tag, format!("parameters[{index}]/animation properties[0]/function/data"))
}

/// Write `tag` atomically to a temporary file, which verifies it reads back.
pub fn assert_h2_write_atomic_verifies(tag: &TagFile, name: &str) {
    let folder = TempDir::new(name);
    let path = folder.join(name).with_extension("shader");
    tag.write_atomic(&path)
        .unwrap_or_else(|error| panic!("write_atomic verification failed for {}: {error}", path.display()));
}

/// Fill the byte block at `block_path` with `data`, which must be a Halo 2
/// function.
pub fn seed_halo2_function_byte_block(tag: &mut TagFile, block_path: &str, data: &[u8]) {
    H2Function::parse(data).expect("seed data is an H2 block");
    seed_halo2_raw_function_byte_block(tag, block_path, data);
}

/// Fill the byte block at `block_path` with `data` as it is.
pub fn seed_halo2_raw_function_byte_block(tag: &mut TagFile, block_path: &str, data: &[u8]) {
    clear_block(tag, block_path).unwrap();
    for (index, byte) in data.iter().copied().enumerate() {
        add_block_element(tag, block_path).unwrap();
        set_field_value(tag, &format!("{block_path}[{index}]/Value"), TagFieldData::CharInteger(byte as i8)).unwrap();
    }
}

/// The bytes of the byte block at `block_path`.
pub fn halo2_function_bytes(tag: &TagFile, block_path: &str) -> Option<Vec<u8>> {
    let block = tag.root().field_path(block_path)?.as_block()?;
    block.iter().map(|element| element.read_int_any("Value").map(|value| value as i8 as u8)).collect()
}
