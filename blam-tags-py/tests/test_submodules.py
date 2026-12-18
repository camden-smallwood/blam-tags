"""The generated free functions sit in submodules mirroring their Rust paths.

`blam_tags::math::real_math::dot` is `blam_tags.math.real_math.dot`, and so
on; the extension registers each submodule in `sys.modules`, so it imports
like a package. A function re-exported at a crate root stays at the top.
"""

import importlib

import blam_tags as bt


def test_submodules_import_by_name():
    for name in (
        "blam_tags.math",
        "blam_tags.math.real_math",
        "blam_tags.math.periodic_functions",
        "blam_tags.math.periodic_functions_halo2",
        "blam_tags.animation",
    ):
        module = importlib.import_module(name)
        assert module.__name__ == name


def test_math_functions():
    from blam_tags.math import real_math

    assert real_math.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 32.0
    assert bt.math.real_math.cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) == [0.0, 0.0, 1.0]
    # Not loose at the top of the package.
    assert not hasattr(bt, "dot")


def test_halo2_and_halo3_periodic_functions_are_both_bound():
    from blam_tags.math import periodic_functions, periodic_functions_halo2

    assert periodic_functions.periodic_function_evaluate is not periodic_functions_halo2.periodic_function_evaluate
    # Function type 0 is the identity transition in both games.
    assert periodic_functions.transition_function_evaluate(0, 0.25) == 0.25
    assert periodic_functions_halo2.transition_function_evaluate(0, 0.25) == 0.25
    for module in (periodic_functions, periodic_functions_halo2):
        value = module.periodic_function_evaluate(1, 0.25)
        assert isinstance(value, float)


def test_jma_version():
    from blam_tags.animation import jma_version

    assert jma_version(bt.Game.Halo1) == 16392
    assert jma_version(bt.Game.Halo2) == 16394
    assert jma_version(bt.Game.Halo3) == 16394


def test_crate_root_functions_stay_at_the_top():
    assert bt.parse_group_tag("bitm") == bt.parse_group_tag("bitm")
    assert bt.format_group_tag(bt.parse_group_tag("bitm")) == "bitm"
