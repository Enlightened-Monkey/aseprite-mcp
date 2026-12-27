"""scripts/run_tests.py: every file lands in exactly one part, and the parts are balanced."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_tests", Path(__file__).parents[2] / "scripts" / "run_tests.py")
RT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RT)


def test_every_file_goes_into_exactly_one_balanced_part():
    weights = {"a": 10.0, "b": 6.0, "c": 5.0, "d": 4.0, "e": 1.0}
    parts = RT.split(list(weights), weights, 2)
    assert sorted(f for p in parts for f in p) == sorted(weights)
    assert [sum(weights[f] for f in p) for p in parts] == [14.0, 12.0]
    assert RT.split(["a"], weights, 4) == [["a"]]                      # no empty part


def test_an_untimed_file_is_weighed_by_its_size_on_the_same_scale():
    timed, new = "tests/unit/test_run_tests.py", "tests/conftest.py"
    w = RT.weights_for([timed, new], {timed: 2.0})
    assert w[timed] == 2.0 and w[new] == 2.0 * (RT.ROOT / new).stat().st_size / (RT.ROOT / timed).stat().st_size
