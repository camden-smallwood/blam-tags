//! The owner of each scenario `object names[]` entry, as tool fills it at
//! scenario postprocess (Halo 3 MCC `tool.exe` `0x140D27970`).
//!
//! An object name's `object_type` and `scenario_datum_index` say which
//! placement carries it. Some loose scenarios hold −1 in both for every name
//! though the placements use them (guardian: all 41); tool fills them when
//! not editing, walking the placement blocks in object type order.

/// The placement that carries a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectNameOwner {
    /// The object type (the game's `e_object_type` value: biped 0, vehicle
    /// 1, weapon 2, …, effect scenery 13 in Halo 3).
    pub object_type: u16,
    /// The placement's index in that type's scenario block.
    pub datum: u16,
}

/// What the fill did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ObjectNamesFill {
    /// Per object name: its owner, or `None` when no placement names it.
    pub owners: Vec<Option<ObjectNameOwner>>,
    /// Placements whose name tool clears (sets NONE): an index outside the
    /// names block (`design:object_names:bad_name`) or a name already owned
    /// by an earlier placement (`design:object_names:collision`).
    pub cleared: Vec<ObjectNameOwner>,
}

/// Tool's fill (`0x140D27970`). `placements` lists, per object type that has
/// a scenario block, the type value and each placement's `name` index in
/// block order (`None` for NONE), in increasing type order as tool walks
/// them. Every owner starts as NONE (the loose state; tool's walk only
/// writes owners and treats an owner already set as a collision).
pub fn scenario_object_names_fill(name_count: usize, placements: &[(u16, Vec<Option<u16>>)]) -> ObjectNamesFill {
    let mut fill = ObjectNamesFill { owners: vec![None; name_count], cleared: Vec::new() };
    for (object_type, names) in placements {
        for (datum, name) in names.iter().enumerate() {
            let Some(name) = *name else { continue };
            let here = ObjectNameOwner { object_type: *object_type, datum: datum as u16 };
            match fill.owners.get_mut(usize::from(name)) {
                None => fill.cleared.push(here),
                Some(Some(_)) => fill.cleared.push(here),
                Some(owner) => *owner = Some(here),
            }
        }
    }
    fill
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_placement_wins_and_bad_indices_clear() {
        let f = scenario_object_names_fill(3, &[(0, vec![Some(1), None]), (6, vec![Some(0), Some(1), Some(7)])]);
        assert_eq!(f.owners, [Some(ObjectNameOwner { object_type: 6, datum: 0 }), Some(ObjectNameOwner { object_type: 0, datum: 0 }), None]);
        assert_eq!(f.cleared, [ObjectNameOwner { object_type: 6, datum: 1 }, ObjectNameOwner { object_type: 6, datum: 2 }]);
    }
}
