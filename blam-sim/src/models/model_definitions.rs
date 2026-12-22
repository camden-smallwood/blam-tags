//! What a `.model` says beside its render model, in more than one game (Ares
//! `models/model_definitions.h`): the order its regions are drawn in.

use std::sync::Arc;

use blam_tags::TagStruct;

/// The `region sort` of a `.model`: region names in drawing order (ODST
/// 0x14085E440, Reach 0x140AE7B90, H2A 0x140ADD3E0). Empty for a model without
/// one, and in the games before ODST, whose models have no such block.
pub fn read_region_sort(model: &TagStruct<'_>) -> Arc<[String]> {
    model.elements("region sort").iter().map(|region| region.string_id("name").to_owned()).collect()
}
