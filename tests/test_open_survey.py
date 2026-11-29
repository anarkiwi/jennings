"""tools/open_survey.py: which cells keep an open tune's state from repeating."""

import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from helpers import image
from jennings.devices.mpu6502 import REG
from jennings.memory import NATIVE
from test_flow import LATE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import open_survey  # noqa: E402  pylint: disable=wrong-import-position

PLAY = 0x1000
native = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: A counter branched on whose high byte steps once in 65,536 calls: no repeat within a limit.
SLOW = """
    inc v
    bne +
    inc v+1
    bne +
    inc v+2
+   lda v+2
    beq +
    sta hit
+   rts
v   !fill 3, 0
hit !byte 0
"""


def states(psid):
    """``(play, states)`` of a test "PSID": 64 KiB of RAM played at :data:`PLAY`."""
    return PLAY, [bytes(psid)]


@pytest.mark.parametrize(
    "loc, col, want",
    [
        (REG + 1, [0, 1], "register"),
        (REG + 8, [0, 1], "flag"),
        (0x1F0, [0, 1], "stack"),
        (0x10, [5, 5, 5], "constant"),
        (0x10, [0, 1, 2, 3], "counter"),
        (0x10, [0, 0, 1, 1, 2], "clocked counter"),
        (0x10, [1, 2, 4, 9, 18, 36], "shift register"),
        (0x10, [7, 1, 200, 3, 90], "value"),
    ],
)
def test_cells_are_told_apart_by_how_their_values_move(loc, col, want):
    assert open_survey.kind(loc, np.asarray(col, np.uint8), REG) == want


def test_a_period_is_the_least_over_the_second_half_and_none_past_a_quarter():
    assert open_survey.period(np.tile(np.arange(7, dtype=np.uint8), 200)) == 7
    assert open_survey.period(np.arange(256, dtype=np.uint8)) is None


@native
def test_a_counter_nothing_branches_on_is_the_needless_state(monkeypatch):
    monkeypatch.setattr(open_survey, "LEARN", 1 << 10)
    ram, s = image(LATE)
    rec = open_survey.diagnose(bytes(ram), PLAY, 1 << 18, 1 << 12)
    assert open_survey.verdict(rec) == "needless" and rec["learned"] > 1 << 10
    assert rec["fed_period"] == 1 << 16 and rec["fed_tail"] + rec["fed_period"] == rec["fed_at"]
    needless = {c["cell"]: c for c in rec["needless_cells"]}
    assert "$%04X" % s["w"] not in needless and "$%04X" % (s["v"] + 2) in needless
    assert not any(c["fed"] for c in needless.values())


@native
def test_a_slow_counter_branched_on_is_a_fed_cell_without_a_period(monkeypatch):
    monkeypatch.setattr(open_survey, "LEARN", 1 << 10)
    ram, s = image(SLOW)
    rec = open_survey.diagnose(bytes(ram), PLAY, 1 << 14, 1 << 12)
    assert open_survey.verdict(rec) == "fed open"
    assert "$%04X" % (s["v"] + 1) in {c["cell"] for c in rec["open_cells"]}
    assert rec["kept"] and rec["fed_lcm"] < 1 << 12


#: A counter of period 7 indexing a store that a 16-bit counter gates.
GATED = """
    inc k
    lda k
    cmp #7
    bne +
    lda #0
    sta k
+   inc u
    bne +
    inc u+1
+   lda u+1
    cmp #150
    bne +
    ldx k
    sta tab,x
+   rts
k   !byte 0
u   !word 0
tab !fill 8, 0
"""


@native
def test_a_kept_cycle_is_followed_where_the_kept_cells_repeat_within_the_calls_learned():
    ram, _ = image(GATED)
    rec = open_survey.diagnose(bytes(ram), PLAY, 1 << 14, 1 << 12)
    assert rec["fed_end"] == "open" and rec["kept_end"] == "closed"
    assert all(u[0] for u in rec["followed"]["units"]) and not rec["followed"]["runs"]
    ram, _ = image("-   jmp -\n")
    with pytest.raises(RuntimeError):
        open_survey.diagnose(bytes(ram), PLAY, 1 << 12, 1 << 12)


@native
def test_gate_records_are_picked_run_contained_and_tallied(tmp_path, monkeypatch):
    monkeypatch.setattr(open_survey, "LEARN", 1 << 10)
    ram, _ = image(LATE)
    (tmp_path / "t.sid").write_bytes(bytes(ram))
    gate = tmp_path / "gate.jsonl"
    rows = [
        {"path": str(tmp_path / "t.sid"), "ref": {"end": "open"}, "got": {"end": "open"}},
        {"path": "x.sid", "ref": {"end": "closed"}, "got": {"end": "closed", "route": "fallback"}},
    ]
    gate.write_text("\n".join(json.dumps(r) for r in rows))
    assert open_survey.gate_paths(gate, "open") == [rows[0]["path"]]
    assert open_survey.gate_paths(gate, "fallback") == ["x.sid"]
    assert open_survey.gate_paths(gate, "reference") == [rows[0]["path"]]
    opts = SimpleNamespace(
        out=tmp_path / "out.jsonl", limit=1 << 18, window=1 << 12, memory=4, wall=120, jobs=1
    )
    opts.states = f"{__name__}:states"
    monkeypatch.setattr(open_survey.multiprocessing, "get_context", lambda _: FORK)
    open_survey.survey([tmp_path / "t.sid"], opts)
    open_survey.survey([tmp_path / "t.sid"], opts)
    recs = [json.loads(line) for line in opts.out.read_text().splitlines()]
    assert len(recs) == 1 and open_survey.verdict(recs[0]) == "needless"
    text = open_survey.tally(recs + [{"why": "wall"}, {"error": "x"}])
    assert text[0] == "3 tunes" and "needless" in text[1] and text[-1].startswith("cells:")
    assert open_survey.main(["tally", str(opts.out)]) == 0


FORK = multiprocessing.get_context("fork")


def test_a_wall_limit_kills_the_run():
    job = ("/nonexistent", 1, 1, 4, f"{__name__}:states")
    assert open_survey.contained(job, 0.01, FORK)["why"] in ("wall", "died")
