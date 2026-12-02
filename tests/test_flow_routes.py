"""tools/flow_routes.py: each route of memo.flow timed on its own, and orders of them summed."""

import json
import sys
from pathlib import Path

import pytest

from helpers import COUNTERS, image
from jennings import memo
from jennings.coverage import components as C
from jennings.memory import NATIVE
from test_flow_survey import PLAY

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import flow_routes  # noqa: E402  pylint: disable=wrong-import-position


def _rec(first="open", **routes):
    """A record whose first memo ends ``first`` and whose routes take ``(seconds, closed)``."""
    rows = [{"route": "first", "end": first, "seconds": 1.0}]
    rows += [{"route": n, "seconds": s, "closed": c} for n, (s, c) in routes.items()]
    return {"stage": "done", "routes": rows}


def test_an_order_costs_its_routes_until_one_closes():
    rec = _rec(fed=(2.0, False), memo=(3.0, True), far=(5.0, True))
    assert flow_routes.costs(rec, ("fed", "memo", "far")) == (6.0, "memo")
    assert flow_routes.costs(rec, ("fed", "far", "memo")) == (8.0, "far")
    assert flow_routes.costs(_rec("closed"), ("fed",)) == (1.0, "first")
    assert flow_routes.costs({"routes": []}, ("fed",)) is None
    assert flow_routes.costs(_rec(fed=(2.0, False)), ("fed", "memo")) is None
    shut = _rec(fed=(2.0, False), memo=(3.0, False), far=(5.0, False))
    assert flow_routes.costs(shut, ("memo", "fed", "far")) == (11.0, None)
    text = flow_routes.tally([rec, shut, {"stage": "start", "routes": []}])
    assert text[0] == "3 tunes, 2 timed whole"
    assert text[1] == "fed-memo-far: 2 tunes, 17.0 s, closing {'memo': 1, 'None': 1}"


@pytest.mark.skipif(not NATIVE, reason="native core not built")
def test_each_route_is_timed_past_the_first_memo(monkeypatch):
    monkeypatch.setattr(memo, "QUICK", 1)
    ram, _ = image(COUNTERS)
    got = []
    flow_routes.routes(C.machine(ram), PLAY, 1000, got.append)
    assert [r["route"] for r in got] == ["first", *flow_routes.ROUTES]
    by = {r["route"]: r for r in got}
    assert by["first"]["end"] == "open" and by["fed"]["closed"] and by["fed"]["by"] == "fed"
    assert by["memo"]["closed"] and by["far"]["closed"]
    shut = []
    flow_routes.routes(C.machine(ram), PLAY, 1, shut.append)
    assert [r["route"] for r in shut] == ["first"]


@pytest.mark.skipif(not NATIVE, reason="native core not built")
def test_a_run_times_the_listed_tunes_and_is_tallied(tmp_path, capsys):
    ram, _ = image(COUNTERS)
    (tmp_path / "t0.sid").write_bytes(bytes(ram))
    index, out = tmp_path / "index.jsonl", tmp_path / "out.jsonl"
    index.write_text(json.dumps({"path": "t0.sid", "format": "PSID", "play": PLAY}))
    args = [str(tmp_path), str(index), str(out), "--n", "1", "--jobs", "1", "--limit", "1000"]
    flow_routes.main(["run", *args, "--states", "test_flow_survey:states", "--memory", "4"])
    rec = json.loads(out.read_text())
    assert rec["stage"] == "done" and rec["routes"][0]["route"] == "first"
    flow_routes.main(["tally", str(out)])
    assert capsys.readouterr().out.splitlines()[1].startswith("1 tunes, 1 timed whole")
