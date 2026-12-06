"""Exercises the hand-written borrowing facade.

The facade is the part that could not be generated: `TagStruct`, `TagField`,
and `TagBlock` all borrow from the owning `TagFile` in Rust, so here they are
path handles that re-resolve on every access. These tests cover what that
design can plausibly get wrong — values that do not reach the bytes, writes
that change a field's type, and handles that outlive the element they name.
"""

import os

import blam_tags as bt

# Resolved from this file so the tests run from any directory.
SCHEMA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "definitions", "halo3_mcc", "biped.json"
)


def _tag():
    return bt.TagFile.new(SCHEMA)


def _seats(tag):
    return tag.root().field("unit").as_struct().field("seats").as_block()


def test_root_and_navigation():
    tag = _tag()
    root = tag.root()
    assert root.name == "biped_group"
    assert root.path == ""
    assert len(root.field_names()) > 30
    assert root.field("no such field") is None


def test_field_metadata():
    f = _tag().root().field("jump velocity")
    assert f.clean_name == "jump velocity"
    assert f.type_name == "real"
    assert f.field_type == bt.TagFieldType.Real
    # The path is ordinal-qualified so it stays valid amongst same-named
    # siblings. The exact ordinal depends on the schema build, so assert the
    # shape rather than a hard-coded index.
    assert f.path.startswith("jump velocity#")
    assert f.path.removeprefix("jump velocity#").isdigit()


def test_edit_reaches_the_serialized_bytes():
    """A value that reads back correctly but never reaches `write_to_bytes`
    would be indistinguishable from a working edit at the REPL."""
    tag = _tag()
    before = tag.write_to_bytes()
    tag.root().field("jump velocity").set(9.75)
    after = tag.write_to_bytes()

    assert before != after
    assert len(before) == len(after)
    assert bt.TagFile.read_from_bytes(after).root().field("jump velocity").value == 9.75


def test_set_of_value_is_a_round_trip():
    """The design rule for the value layer: what a read produces, a write
    accepts, for every field type present."""
    tag = _tag()
    root = tag.root()
    before = tag.write_to_bytes()
    for name in root.field_names():
        field = root.field(name)
        value = field.value
        if value is None or isinstance(value, list):
            continue  # structural fields and flag lists are set differently
        field.set(value)
    assert tag.write_to_bytes() == before


def test_writes_cannot_change_a_fields_type():
    """The variant comes from what is stored, never from the Python value."""
    field = _tag().root().field("jump velocity")
    try:
        field.set("not a float")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError assigning a str to a real field")


def test_flags_read_as_names_and_set_by_name():
    field = _tag().root().field("flags")
    assert field.value == []
    field.set_flag("turns without animating", True)
    assert field.get_flag("turns without animating") is True
    assert field.value == ["turns without animating"]
    field.set_flag("turns without animating", False)
    assert field.value == []


def test_unknown_flag_raises():
    field = _tag().root().field("flags")
    try:
        field.get_flag("no such flag")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for an unknown flag")


def test_flags_expose_the_raw_mask_and_take_a_bit_index():
    """An unnamed set bit read exactly like a clear one: `value`, `flag_names`
    and `options` list names only, and `set_flag` took only a name."""
    field = _tag().root().field("flags")
    assert field.type_name == "long flags"
    named = {bit for bit, _, _ in field.options().flags}
    unnamed = max(set(range(32)) - named)
    assert field.raw_value == 0
    field.set_flag(unnamed, True)
    assert field.get_flag(unnamed) is True
    assert field.raw_value == 1 << unnamed
    assert field.value == []  # the names cannot show it
    first = min(named)
    field.set_flag(first, True)
    assert field.raw_value == (1 << unnamed) | (1 << first)
    assert len(field.value) == 1
    field.set_flag(unnamed, False)
    assert field.raw_value == 1 << first
    try:
        field.set_flag(32, True)
    except IndexError:
        pass
    else:
        raise AssertionError("expected IndexError for bit 32 of a long flags field")


def test_a_bit_index_on_a_field_that_is_not_flags_is_refused():
    root = _tag().root()
    for name in root.field_names():
        field = root.field(name)
        if field.raw_value is None and field.as_struct() is None and field.as_block() is None:
            break
    else:
        raise AssertionError("the biped root has no plain value field")
    try:
        field.get_flag(0)
    except TypeError:
        pass
    else:
        raise AssertionError(f"expected TypeError for a bit index on {name!r}")


def test_block_growth_and_indexing():
    tag = _tag()
    block = _seats(tag)
    assert len(block) == 0

    assert block.add() == 0
    block.add()
    assert len(block) == 2
    assert block[0].name == "unit_seat_block"
    assert block[-1].path == "unit#0/seats#40[1]"

    try:
        block[99]
    except IndexError:
        pass
    else:
        raise AssertionError("expected IndexError past the end")


def test_block_element_edits_are_independent():
    tag = _tag()
    block = _seats(tag)
    block.add()
    block.add()
    block[0].field("label").set("driver")
    block[1].field("label").set("gunner")
    assert [block[i].field("label").value for i in range(2)] == ["driver", "gunner"]


def test_duplicate_inserts_a_copy_after_the_source():
    tag = _tag()
    block = _seats(tag)
    block.add()
    block.add()
    block[0].field("label").set("driver")
    block[1].field("label").set("gunner")

    assert block.duplicate(0) == 1
    assert [block[i].field("label").value for i in range(3)] == [
        "driver",
        "driver",
        "gunner",
    ]


def test_block_delete_and_clear():
    tag = _tag()
    block = _seats(tag)
    for _ in range(3):
        block.add()
    block.delete(1)
    assert len(block) == 2
    block.clear()
    assert len(block) == 0


def test_block_edits_reach_the_bytes():
    tag = _tag()
    before = len(tag.write_to_bytes())
    block = _seats(tag)
    block.add()
    block[0].field("label").set("driver")
    grown = tag.write_to_bytes()
    assert len(grown) > before
    assert (
        bt.TagFile.read_from_bytes(grown)
        .root()
        .field("unit")
        .as_struct()
        .field("seats")
        .as_block()[0]
        .field("label")
        .value
        == "driver"
    )


def test_handles_inside_an_edited_block_go_stale():
    """Path handles re-resolve, so without this guard a handle to element 0
    would silently start addressing a *different* element after an insert."""
    tag = _tag()
    block = _seats(tag)
    block.add()
    block.add()
    element = block[0]
    field = element.field("label")

    block.insert(0)

    for label, thunk in (("element", lambda: element.name), ("field", lambda: field.value)):
        try:
            thunk()
        except bt.StaleHandleError:
            pass
        else:
            raise AssertionError(f"{label} handle should have gone stale")


def test_handles_outside_an_edited_block_survive():
    """The guard has to be precise, or every edit would invalidate the whole
    tag and the API would be unusable."""
    tag = _tag()
    root = tag.root()
    sibling = root.field("jump velocity")
    block = _seats(tag)
    block.add()

    block.insert(0)

    assert root.name == "biped_group"       # the root
    assert len(block) == 2                  # the edited block itself
    sibling.set(1.5)                        # an unrelated field
    assert sibling.value == 1.5


def test_re_resolving_after_a_structural_edit_works():
    tag = _tag()
    block = _seats(tag)
    block.add()
    block[0].field("label").set("driver")
    block.insert(0)
    # The old handle is stale, but the data moved rather than vanished.
    assert block[1].field("label").value == "driver"


def test_nested_struct_access():
    unit = _tag().root().field("unit").as_struct()
    assert unit is not None
    assert unit.path == "unit#0"
    assert "seats" in unit.field_names()


def test_non_block_field_is_not_a_block():
    assert _tag().root().field("jump velocity").as_block() is None



def _assert_stale(label, thunk):
    try:
        thunk()
    except bt.StaleHandleError:
        pass
    else:
        raise AssertionError(f"{label} handle should have gone stale")


def test_a_descended_handle_goes_stale_when_its_block_is_edited():
    """`descend` builds its path from the typed text, which carries no field
    ordinals; the staleness check compares ordinals, so the typed path has to
    be rebuilt in the resolved form or an edit made through `field()` handles
    never reaches it."""
    tag = _tag()
    block = _seats(tag)
    block.add()
    block.add()
    element = tag.root().descend("unit/seats[1]")

    block.insert(0)

    _assert_stale("descended element", lambda: element.name)


def test_an_edit_through_another_handle_to_the_block_still_stales_old_handles():
    """The staleness record belongs to the tag, not to the handle the edit was
    made through: a second, separately resolved handle to the same block
    inserting an element must stale a field handle taken through the first."""
    tag = _tag()
    first = _seats(tag)
    first.add()
    first.add()
    label = first[1].field("label")

    second = tag.root().descend("unit").field("seats").as_block()
    second.insert(0)

    _assert_stale("field via the other handle", lambda: label.value)


def test_a_handle_into_a_dropped_and_reattached_stream_goes_stale():
    """Removing the dependency-list stream and adding a fresh one leaves a
    struct at the same path, but not the one an old handle named."""
    tag = _tag()
    tag.add_dependency_list(SCHEMA)
    old = tag.dependency_list()
    name = old.field_names()[0]
    field = old.field(name)

    tag.remove_dependency_list()
    tag.add_dependency_list(SCHEMA)

    _assert_stale("dependency list root", lambda: old.name)
    _assert_stale("dependency list field", lambda: field.value)
    assert tag.dependency_list().field(name) is not None


def test_a_descended_block_with_no_index_names_element_zero():
    """The resolver steps into element 0 of a block named with no `[n]`, so the
    handle is inside that element and must go stale when the block changes."""
    tag = _tag()
    block = _seats(tag)
    block.add()
    element = tag.root().descend("unit/seats")

    block.insert(0)

    _assert_stale("defaulted element", lambda: element.name)


def test_a_field_path_handle_starts_at_the_current_edit_count():
    """A child handle is resolved against current data, so an edit that
    happened before it was made must not make it stale."""
    tag = _tag()
    root = tag.root()
    block = _seats(tag)
    block.add()
    block.insert(0)

    label = root.field_path(block.path + "[0]/label")

    assert label is not None
    label.value  # must not raise


def _first_array(struct, depth=0):
    if depth > 4:
        return None
    for field in struct.fields():
        array = field.as_array()
        if array is not None and len(array) >= 2:
            return array
        nested = field.as_struct()
        if nested is not None:
            found = _first_array(nested, depth + 1)
            if found is not None:
                return found
    return None


def test_swapping_array_elements_invalidates_handles_into_them():
    """An array swap leaves the length alone, but a handle into one element
    would otherwise silently read whatever moved there."""
    tag = _tag()
    array = _first_array(tag.root())
    if array is None:
        print("  skip: the biped schema has no array of two or more elements")
        return
    element = array[0]

    array.swap(0, 1)

    _assert_stale("array element", lambda: element.name)
    len(array)  # the array handle itself stays valid


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001 — this is the reporter
            failures += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'FAILED' if failures else 'ALL PASSED'} ({failures} failure(s))")
    raise SystemExit(1 if failures else 0)
