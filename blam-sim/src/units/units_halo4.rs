//! Halo 4's optional weapon-specific hand markers.

use blam_tags::TagStruct;

#[derive(Debug, Clone)]
pub(super) struct WeaponHand {
    class: String,
    name: String,
    hands: [String; 2],
}

impl WeaponHand {
    pub(super) fn marker(&self, class: &str, name: &str, hand: usize) -> Option<&str> {
        if self.class != class || self.name != name {
            return None;
        }
        self.hands.get(hand).map(String::as_str).filter(|marker| !marker.is_empty())
    }
}

/// `unit_show_weapon_from_inventory` checks these before the unit's ordinary
/// hand markers (Halo 4 X360 0x84AB9B40).
pub(super) fn weapon_specific_markers(root: &TagStruct<'_>) -> Vec<WeaponHand> {
    root.holder_of("weapon specific markers").map(|holder| holder.elements("weapon specific markers"))
        .unwrap_or_default().iter().map(|entry| WeaponHand {
            class: entry.string_id("weapon class").to_owned(),
            name: entry.string_id("weapon name").to_owned(),
            hands: [entry.string_id("right hand marker").to_owned(), entry.string_id("left hand marker").to_owned()],
        }).collect()
}
