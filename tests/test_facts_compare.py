"""tools/facts_compare.py: certify against a reference copy of its module on saved inputs."""

import json
import pickle
import sys
from pathlib import Path

import pytest

from test_facts import PATCHER, STEERED, VOLATILE, _states
from jennings.coverage import facts as F
from jennings.memory import NATIVE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import facts_compare  # noqa: E402  pylint: disable=wrong-import-position,wrong-import-order

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")


def _saved(tmp_path, src, name):
    """An input file of `src`'s start state certified with values."""
    (state,), play, _ = _states(src)
    doc = {"states": [state], "pc": play, "volatile": VOLATILE, "values": True, "kwargs": {}}
    path = tmp_path / f"{name}.pkl"
    path.write_bytes(pickle.dumps(doc))
    return path


def test_equal_facts_and_refusals_pass(tmp_path, capsys):
    """The module against its own source: equal facts, an equal refusal, both sides timed."""
    paths = [_saved(tmp_path, PATCHER, "patcher"), _saved(tmp_path, STEERED, "steered")]
    assert facts_compare.main([F.__file__, *map(str, paths)]) == 0
    recs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(recs) == 2 and all(
        r["equal"] and min(r["new_s"], r["ref_s"], r["certificate_s"]) >= 0 for r in recs
    )


def test_differing_facts_fail(tmp_path, capsys):
    """A reference whose facts rest on other assumptions differs; one side runs alone."""
    ref = tmp_path / "ref.py"
    text = Path(F.__file__).read_text(encoding="utf-8")
    ref.write_text(text.replace("the host calls the entry", "a host"), encoding="utf-8")
    path = str(_saved(tmp_path, PATCHER, "patcher"))
    assert facts_compare.main([str(ref), path]) == 1
    assert facts_compare.main([F.__file__, path, "--also", str(ref)]) == 1
    rec = facts_compare.compare(F.__file__, path, also=[str(ref)])
    assert rec["equal"] and rec["also_ref_equal"] is False and rec["also_ref_s"] >= 0
    assert facts_compare.compare(str(ref), path, "new").keys() >= {"new_s"}
    assert "equal" not in facts_compare.compare(str(ref), path, "ref")
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["equal"] is False and second["equal"] and not second["also_ref_equal"]
