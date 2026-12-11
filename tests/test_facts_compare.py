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
import verify_compare  # noqa: E402  pylint: disable=wrong-import-position,wrong-import-order

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")


def _saved(tmp_path, src, name):
    """An input file of `src`'s start state certified with values."""
    (state,), play, _ = _states(src)
    doc = {
        "states": [state],
        "pc": play,
        "volatile": VOLATILE,
        "values": True,
        "kwargs": {"inputs": VOLATILE},
    }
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


def test_saved_facts_compare_with_another_build_field_by_field(tmp_path, capsys, monkeypatch):
    """Facts dumped by one run are compared whole with another's; an expired input fails."""
    path = str(_saved(tmp_path, PATCHER, "patcher"))
    dump = tmp_path / "dump"
    assert facts_compare.main([F.__file__, path, "--side", "new", "--dump", str(dump)]) == 0
    assert facts_compare.saved(path, dump).exists()
    assert facts_compare.main([F.__file__, path, "--side", "new", "--against", str(dump)]) == 0
    rec = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rec["against_equal"] and rec["against_differ"] == []
    facts = pickle.loads(facts_compare.saved(path, dump).read_bytes())
    other = facts.__class__(**{**facts.__dict__, "scratch": frozenset({1})})
    assert facts_compare.differing(facts, other) == ["scratch"]
    assert facts_compare.differing("no", facts) == ["refusal"]
    assert facts_compare.differing("no", "no") == []

    def slow(*_):
        raise facts_compare.Expired

    monkeypatch.setattr(facts_compare, "certificates", slow)
    assert facts_compare.compare(F.__file__, path, "new", timeout=60)["expired"] == 60


def test_verdicts_of_every_taint_compare_per_state(tmp_path, capsys):
    """Each distinct state's certificate verified both ways, equal; a refusal recorded."""
    paths = [_saved(tmp_path, PATCHER, "patcher"), _saved(tmp_path, STEERED, "steered")]
    assert verify_compare.main(list(map(str, paths))) == 0
    recs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert recs[0]["equal"] and recs[0]["ok"] and recs[0]["classes_s"] >= 0
    assert len(recs) == 2


def test_whole_runs_time_certify_with_its_own_certificates(tmp_path, capsys):
    """A whole run certifies by itself, saves its facts or refusal, and compares them."""
    paths = [str(_saved(tmp_path, PATCHER, "patcher")), str(_saved(tmp_path, STEERED, "s"))]
    dump = tmp_path / "dump"
    assert facts_compare.main([F.__file__, *paths, "--whole", "--dump", str(dump)]) == 0
    assert facts_compare.main([F.__file__, *paths, "--whole", "--against", str(dump)]) == 0
    recs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all("certificate_s" not in r and r["new_s"] >= 0 for r in recs)
    assert sum(r.get("against_equal", False) for r in recs) == 2
    refusal = pickle.loads(facts_compare.saved(paths[1], dump).read_bytes())
    assert refusal.startswith("Dependent")


def test_a_memo_limit_of_0_takes_every_state_by_its_certificate(tmp_path, capsys):
    """With ``--memo-limit 0`` the facts are the same but proven by a certificate."""
    path = str(_saved(tmp_path, PATCHER, "patcher"))
    dump = tmp_path / "dump"
    assert facts_compare.main([F.__file__, path, "--whole", "--dump", str(dump)]) == 0
    capsys.readouterr()
    args = [F.__file__, path, "--whole", "--memo-limit", "0", "--against", str(dump)]
    assert facts_compare.main(args) == 1
    rec = json.loads(capsys.readouterr().out)
    assert rec["against_differ"] and set(rec["against_differ"]) <= {"certificates", "proven"}
