"""tools/return_survey.py: how the calls of a sample of tunes end."""

import json
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import image
from jennings.coverage import components
from jennings.memory import NATIVE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import return_survey  # noqa: E402  pylint: disable=wrong-import-position

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

PLAY = 0x1000
#: ``{kind: play}``: each play's fourth call ends as its kind, the three before by its RTS.
PLAYS = {
    "pull": "    pla\n    pla\n-   jmp -\n",
    "rts-other": "    pla\n    rts\n",
    "rti": "    rti\n",
    "cycles": "-   jmp -\n",
    "jam": "    !byte $02\n",
}
EVERY_FOURTH = "    inc n\n    lda n\n    and #3\n    bne back\n%s\nback:\n    rts\nn !byte 0\n"


def states(psid):
    """``(play, states)`` of a test "PSID": the whole RAM image played at :data:`PLAY`."""
    return PLAY, [bytes(psid)]


def _ram(how):
    return bytes(image(EVERY_FOURTH % PLAYS[how])[0])


@pytest.mark.parametrize("how", sorted(PLAYS))
def test_a_call_is_classed_by_what_ended_it(how):
    mpu = components.machine(_ram(how))
    mpu.sp = 0xF0
    counts, firsts = return_survey.calls(mpu, PLAY, 12, 5000)
    assert counts[return_survey.OWN] >= 3 and firsts[how]["call"] == 3
    assert set(firsts) == {how}
    assert sum(counts.values()) == (4 if how in return_survey.STAYS else 12)


def test_a_pull_is_told_with_where_it_left_the_call():
    ram = _ram("pull")
    _, firsts = return_survey.calls(components.machine(ram), PLAY, 4, 5000)
    first = firsts["pull"]
    assert (first["op"], first["lifted"]) == (0x68, 0)
    assert ram[first["pc"]] == 0x4C and first["ahead"].startswith("4c")


def test_a_sample_is_run_and_tallied(tmp_path, capsys):
    for name in ("pull", "cycles"):
        (tmp_path / f"{name}.sid").write_bytes(_ram(name))
    (tmp_path / "plain.sid").write_bytes(bytes(image("    inc n\n    rts\nn !byte 0\n")[0]))
    (tmp_path / "bad.sid").write_bytes(b"short")
    rows = [{"path": f"{n}.sid", "format": "PSID", "play": PLAY} for n in ("pull", "cycles")]
    rows += [{"path": f"{n}.sid", "format": "PSID", "play": PLAY} for n in ("plain", "bad")]
    index, out = tmp_path / "index.jsonl", tmp_path / "out.jsonl"
    index.write_text("\n".join(json.dumps(r) for r in rows))
    args = [str(tmp_path), str(index), str(out), "--calls", "8", "--jobs", "2"]
    assert return_survey.main(["run", *args, "--states", "test_return_survey:states"]) == 0
    got = {Path(r["path"]).stem: r for r in map(json.loads, out.read_text().splitlines())}
    assert return_survey.kinds(got["pull"]) == {"rts": 6, "pull": 2}
    assert return_survey.kinds(got["cycles"]) == {"rts": 3, "cycles": 1}
    assert return_survey.kinds(got["plain"]) == {"rts": 8}
    assert got["bad"]["stage"] != "done" and not return_survey.kinds(got["bad"])
    capsys.readouterr()
    assert return_survey.main(["tally", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 tunes, 3 run to the end" in text and "1 tunes with no other kind" in text
    assert "pulls by opcode: $68 1" in text and "bad.sid: no result" in text
    assert "pull 2 (call 3" in text and "cycles 1 (call 3" in text


def test_a_tune_is_run_in_a_contained_process(tmp_path):
    path = tmp_path / "t.sid"
    path.write_bytes(_ram("pull"))
    opts = SimpleNamespace(calls=4, memory=12, states="test_return_survey:states", most=1, wall=60)
    rec = return_survey.tune(path, opts, multiprocessing.get_context("forkserver"))
    assert rec["stage"] == "done" and rec["states"][0]["counts"] == {"rts": 3, "pull": 1}
