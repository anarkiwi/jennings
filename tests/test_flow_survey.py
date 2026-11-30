"""tools/flow_survey.py: the flow engine checked against the memo on a sample of tunes."""

import json
import multiprocessing
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import COUNTERS, image
from jennings.memory import NATIVE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import flow_survey  # noqa: E402  pylint: disable=wrong-import-position

PLAY = 0x1000


def states(psid):
    """``(play, states)`` of a test "PSID": 64 KiB of RAM played at :data:`PLAY`."""
    return PLAY, [bytes(psid)]


@pytest.mark.parametrize(
    "got, verdict",
    [
        ({}, flow_survey.SAME),
        ({"accesses": [1]}, "WRONG: misses what the reference found"),
        ({"accesses": [1, 2, 9]}, "WRONG: has what the reference lacks"),
        ({"end": "volatile"}, "WRONG: ends otherwise"),
        ({"stage": "start"}, "did not finish"),
    ],
)
def test_runs_unlike_the_reference_are_told_apart(got, verdict):
    ref = {"stage": "done", "end": "closed", "accesses": [1, 2], "edges": [3]}
    assert flow_survey.compare(ref, {**ref, **got})[0] == verdict


def test_an_open_reference_is_wrong_only_where_something_it_found_is_missing():
    ref = {"stage": "done", "end": "open", "accesses": [1, 2], "edges": []}
    assert flow_survey.compare(ref, {**ref, "accesses": [1, 2, 3]})[0] == "reference open"
    assert flow_survey.compare(ref, {**ref, "accesses": [1]})[0].startswith("WRONG")
    assert flow_survey.compare({"stage": "start"}, ref)[0] == "reference did not finish"


def test_the_sample_is_the_seeds_and_takes_only_psids_with_a_play_address(tmp_path):
    rows = [{"path": f"t{i}.sid", "format": "PSID", "play": 4096} for i in range(9)]
    rows += [{"path": "r.sid", "format": "RSID", "play": 0}]
    index = tmp_path / "index.jsonl"
    index.write_text("\n".join(json.dumps(r) for r in rows))
    a, b = flow_survey.sample(index, 4, 1), flow_survey.sample(index, 4, 1)
    assert a == b and len(a) == 4 and "r.sid" not in a


@pytest.mark.skipif(not NATIVE, reason="native core not built")
def test_a_tune_runs_through_both_engines_and_is_tallied(tmp_path):
    ram, _ = image(COUNTERS)
    (tmp_path / "t.sid").write_bytes(bytes(ram))
    opts = SimpleNamespace(limit=1000, memory=4, states=f"{__name__}:states", wall=60)
    rec = flow_survey.tune(tmp_path / "t.sid", opts, multiprocessing.get_context("fork"))
    assert rec["verdict"] == flow_survey.SAME and rec["got"]["route"] == "memo-first"
    out = tmp_path / "run.jsonl"
    out.write_text(json.dumps(rec) + "\n" + json.dumps({**rec, "verdict": "WRONG: x"}))
    text = flow_survey.tally([json.loads(line) for line in out.read_text().splitlines()])
    assert text[0] == "2 tunes" and "routes: memo-first 2" in text and text[-1].startswith("WRONG")
    assert flow_survey.main(["tally", str(out)]) == 0


def test_a_wall_limit_kills_the_run():
    ctx = multiprocessing.get_context("fork")
    rec = flow_survey.contained(("/nonexistent", "memo", 1, 4, f"{__name__}:states"), 0.01, ctx)
    assert rec["stage"] != "done"


def _done_then_locked(conn, job):
    """Send a finished record, then hold the lock ``job`` shares with the parent a moment."""
    lock, held = job
    conn.send({"stage": "done"})
    with lock:
        held.set()
        time.sleep(0.5)


def test_a_finished_run_is_left_to_release_the_locks_it_shares():
    ctx = multiprocessing.get_context("fork")
    lock, held = ctx.Lock(), ctx.Event()
    rec = flow_survey.contained((lock, held), 60, ctx, _done_then_locked)
    assert rec["why"] is None and rec["exit"] == 0 and held.is_set()
    assert lock.acquire(timeout=5)
