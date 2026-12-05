/// The public catalog is the one the converter loads: it parses as the
/// converter's own type, and carries the reviewed groups a caller would
/// otherwise have to find in a file.
#[test]
fn the_public_catalog_is_the_converters() {
    let text = crate::convert::conversion_mapping_catalog();
    let catalog = crate::convert::ConversionMappingCatalog::load().expect("the embedded catalog loads");
    let value: serde_json::Value = serde_json::from_str(text).expect("JSON");
    assert_eq!(value["version"], 1);
    let covered = value["covered_groups"].as_array().expect("covered_groups");
    assert!(!covered.is_empty());
    assert_eq!(covered.len(), catalog.covered_groups.len());
}
