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
    """``(play, states)`` of a test "PSID": the whole RAM image played at :data:`PLAY`."""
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


def latched(psid, play):
    """A machine whose latch at ``$D020`` answers the test tune's reads."""
    from jennings import machine  # pylint: disable=import-outside-toplevel

    assert play == PLAY and len(psid) == 0x10000
    return machine.Machine([machine.Latch(0xD020)], 1000)


@pytest.mark.skipif(not NATIVE, reason="native core not built")
def test_a_tune_runs_on_the_machine_given(tmp_path):
    ram, _ = image("lda $d020\nand #$0f\nclc\nadc #1\nsta $d020\ninc $10\nrts")
    (tmp_path / "t.sid").write_bytes(bytes(ram))
    opts = SimpleNamespace(limit=1000, memory=4, states=f"{__name__}:states", wall=60)
    opts.machine = f"{__name__}:latched"
    rec = flow_survey.tune(tmp_path / "t.sid", opts, multiprocessing.get_context("fork"))
    assert rec["verdict"] == flow_survey.SAME, rec
    assert rec["got"]["end"] == rec["ref"]["end"] == "closed" and rec["got"]["calls"] == 257
    assert flow_survey.machine_of(None, "x", PLAY) is None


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


def test_two_runs_are_compared_by_their_flows(tmp_path, capsys):
    """Runs of the same paths differ where a flow's route, stats or sets do; seconds are summed
    per route and a run that did not finish is named."""
    got = {"stage": "done", "end": "closed", "calls": 0, "route": "fed", "seconds": 2.0}
    got.update(stats={"learned": 1024}, digest=flow_survey.digest([3, 1, 3], [7]))
    rows = [{"path": p, "verdict": "same", "got": got} for p in ("a", "b", "c")]
    other = [dict(r) for r in rows]
    other[1] = {**rows[1], "got": {**got, "digest": flow_survey.digest([1], [7])}}
    other[2] = {**rows[2], "got": {"stage": "start", "why": "wall"}}
    text = flow_survey.compare_runs(rows, other)
    assert text[0] == "3 paths in both" and text[-1] == "1 differ"
    assert "differs in digest: b" in text and any(t.startswith("unfinished: c") for t in text)
    assert "route fed: 2 tunes, 4.0 s against 4.0 s" in text
    assert flow_survey.digest([1, 3], [7]) == got["digest"]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in rows))
    b.write_text("\n".join(json.dumps(r) for r in rows))
    assert flow_survey.main(["compare", str(a), str(b)]) == 0
    assert capsys.readouterr().out.strip().endswith("0 differ")


@pytest.mark.skipif(not NATIVE, reason="native core not built")
def test_a_run_takes_only_the_listed_paths_of_its_sample(tmp_path):
    ram, _ = image(COUNTERS)
    rows = [{"path": f"t{i}.sid", "format": "PSID", "play": PLAY} for i in range(5)]
    for r in rows:
        (tmp_path / r["path"]).write_bytes(bytes(ram))
    index, only, out = tmp_path / "index.jsonl", tmp_path / "only.txt", tmp_path / "out.jsonl"
    index.write_text("\n".join(json.dumps(r) for r in rows))
    only.write_text(f"t1.sid\n{tmp_path / 't3.sid'}\n")
    flow_survey.main(
        [
            "run",
            str(tmp_path),
            str(index),
            str(out),
            "--n",
            "5",
            "--jobs",
            "1",
            "--only",
            str(only),
            "--states",
            f"{__name__}:states",
            "--limit",
            "1000",
            "--memory",
            "4",
        ]
    )
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(Path(r["path"]).name for r in recs) == ["t1.sid", "t3.sid"]
    assert all(len(r["got"]["digest"]) == 64 for r in recs)
