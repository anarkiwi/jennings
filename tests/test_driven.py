"""jennings.coverage.driven: state the rest does not follow, set apart by runs made again."""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import test_components as T
from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage import driven as D
from jennings.coverage import segments as S
from jennings.memory import NATIVE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import cover_compare  # noqa: E402  pylint: disable=wrong-import-position
import cover_verify  # noqa: E402  pylint: disable=wrong-import-position

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

PLAY = T.PLAY

SONG = """
    inc pos
    lda pos
    cmp #{song}
    bne +
    lda #0
    sta pos
+   tay
    lda notes,y
    sta $d400
    lda gate,y
    beq done
    ldy instr
"""
#: A song, and a byte swept at a table-loaded rate on its gated calls, turning at two bounds.
SWEEP = SONG + """
    lda dir
    bne down
    lda w
    clc
    adc rate,y
    sta w
    cmp #$80
    bcc out
    inc dir
    jmp out
down
    lda w
    sec
    sbc rate,y
    sta w
    cmp #$41
    bcs out
    dec dir
out
{after}
done
    rts
pos !byte 0
dir !byte 0
w !byte $40
instr !byte 1
copy !byte 0
rate !byte 1, 3
notes !fill 256, 7
gate !byte 0
!fill 255, 1
big !fill 256, 1
"""
#: As :data:`SWEEP`, the swept value 16 bits, a carry from its low byte into its high.
WIDE = SONG + """
    lda dir
    bne down
    clc
    lda wl
    adc rate,y
    sta wl
    lda wh
    adc #0
    sta wh
    cmp #$03
    bcc out
    inc dir
    jmp out
down
    sec
    lda wl
    sbc rate,y
    sta wl
    lda wh
    sbc #0
    sta wh
    cmp #$01
    bcs out
    dec dir
out
    lda wl
    sta $d402
    lda wh
    sta $d403
done
    rts
pos !byte 0
dir !byte 0
wl !byte $00
wh !byte $01
instr !byte 1
rate !byte 1, $11
notes !fill 256, 7
gate !byte 0
!fill 255, 1
"""
OUT = "    lda w\n    sta $d402"
#: The swept value indexes a table at one call of the song only.
INDEXED = OUT + "\n    lda pos\n    cmp #4\n    bne done\n    ldy w\n    lda big,y\n    sta $d405"
#: The swept value is copied into a cell the next call reads.
COPIED = OUT + "\n    lda copy\n    sta $d406\n    lda w\n    sta copy"
#: Two bytes, each set one past the other on alternate calls: they close on no song, only apart.
STEPPED = SONG.replace("    ldy instr\n", "") + """
    lda pos
    and #1
    bne odd
    lda b
    clc
    adc #1
    sta a
    jmp out
odd
    lda a
    clc
    adc #1
    sta b
out
    lda a
    bne done
    sta $d404
done
    rts
pos !byte 0
a !byte 0
b !byte 0
notes !fill 256, 7
gate !byte 0
!fill 255, 1
"""


@pytest.fixture(autouse=True)
def _short(monkeypatch):
    """Driven groups looked for on the short songs here."""
    monkeypatch.setattr(V, "_DRIVEN", 64)


def image(src, song=211, after=OUT):
    return T.image(src.format(song=song, after=after))


def joint(ram, cells, calls):
    """The calls to the first repeat of ``cells`` (all of them together) from ``ram``."""
    rows = C.trajectory(ram, PLAY, cells, calls)
    return D.repeat(rows, list(range(len(cells))))


def test_a_sweep_beside_a_song_closes_on_one_song_not_on_their_joint_period():
    ram, s = image(SWEEP)
    period = joint(ram, [s["pos"], s["dir"], s["w"]], 20_000)
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    assert isinstance(cert, V.Segmented) and cert.driven == ((s["dir"], s["w"]),)
    assert cert.calls <= 211 + 2 < period, "one song, not the joint period"
    assert s["dir"] not in cert.feed and s["w"] not in cert.feed and s["pos"] in cert.feed
    assert {t[0] for t in cert.tuples[0]} == {0, 1} and (0, 0x40) in cert.tuples[0]
    assert V.verify(ram, cert) == V.Verdict(True, calls=cert.calls)
    assert T.seen(ram, period) == T.seen(ram, cert.calls) == cover_compare.claimed(cert)
    assert V.from_dict(json.loads(json.dumps(cert.to_dict()))) == cert
    assert V.closure(ram, cert, 100_000).ok


def test_two_bytes_with_a_carry_are_one_group_and_either_way_sound():
    ram, s = image(WIDE)
    cells = (s["dir"], s["wl"], s["wh"])
    period = joint(ram, [s["pos"], *cells], 20_000)
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    assert isinstance(cert, V.Segmented) and cert.driven == (cells,)
    assert cert.calls < period and V.verify(ram, cert).ok
    assert T.seen(ram, period) == cover_compare.claimed(cert)
    apart = tuple((c,) for c in cells)
    search = D._Search(ram, PLAY, {"acc": 0, "max_cycles": C.MAX_CYCLES, "remap": None}, ())
    cut, calls = (cert.cuts, cert.lead), 300
    together = search.grown(calls, D.Way(cut, cert.driven, cert.tuples))[1].forks
    try:
        split = search.grown(calls, D.Way(cut, apart, D._split(cert.tuples[0])), 50 * together)
        each = split[1].forks
    except S.Refused as e:
        assert e.failed == "replay"
        each = 50 * together
    assert each > together > 0, "per address, every combination is run"


def _forced(ram, cells, calls=40):
    """``examine`` of ``calls`` calls with ``cells`` driven, given what they hold."""
    rows = C.trajectory(ram, PLAY, list(cells), 2000)
    tuples = (tuple(map(tuple, np.unique(rows, axis=0).tolist())),)
    return S.examine(ram, PLAY, calls, (), driven=(cells,), tuples=tuples)


@pytest.mark.parametrize("after, failed", [(INDEXED, "accesses"), (COPIED, "autonomy")])
def test_a_sweep_that_feeds_an_address_or_another_cell_is_refused(after, failed):
    ram, s = image(SWEEP, after=after)
    with pytest.raises(S.Refused) as e:
        _forced(ram, (s["dir"], s["w"]))
    assert e.value.failed == failed
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    assert not getattr(cert, "driven", ()), "the joint route stands"
    assert V.verify(ram, cert).ok
    assert T.seen(ram, 20_000) == cover_compare.claimed(cert)


def test_values_that_do_not_close_fall_back_to_the_joint_route(monkeypatch):
    ram, s = image(STEPPED, song=13)
    pair = (s["a"], s["b"])
    comps = C.learn(ram, PLAY, 256)
    assert pair in D.units(comps)
    cuts, driven, tuples, found = D.propose(ram, PLAY, 20_000, comps, learn=256)
    assert driven == (pair,) and len(tuples[0]) == 2 * 256 + 1
    assert found.calls == 13, "the pair closes on every pair its steps reach"
    monkeypatch.setattr(D, "_ROUNDS", 1)
    search = D._Search(ram, PLAY, {"acc": 0, "max_cycles": C.MAX_CYCLES, "remap": None}, ())
    with pytest.raises(S.Refused) as e:
        search.grown(20, D.Way((cuts, 0), driven, tuple(t[:1] for t in tuples)))
    assert e.value.failed == "values"
    with pytest.raises(S.Refused) as e:
        D.propose(ram, PLAY, 20_000, comps, learn=256)
    assert e.value.failed == "repeat", "no group is left that shortens the repeat"
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    assert isinstance(cert, V.Certificate)
    assert cert.calls == joint(ram, [s["pos"], *pair], 20_000)
    rows = C.trajectory(ram, PLAY, list(pair), 20)
    with pytest.raises(S.Refused) as e:
        S.examine(ram, PLAY, 20, cuts, driven=(pair,), tuples=(tuple(map(tuple, rows)),))
    assert e.value.failed == "values"


def test_verify_refuses_a_driven_certificate_altered():
    ram, s = image(SWEEP)
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    fewer = dataclasses.replace(cert, tuples=(cert.tuples[0][1:],))
    assert V.verify(ram, fewer).failed == "values"
    none = dataclasses.replace(cert, driven=(), tuples=())
    assert V.verify(ram, none).failed == "repeat"
    for bad in (
        dataclasses.replace(cert, driven=((s["w"], s["w"]),)),
        dataclasses.replace(cert, tuples=()),
        dataclasses.replace(cert, tuples=(((0,),),)),
        dataclasses.replace(cert, tuples=(((0, 256),),)),
        dataclasses.replace(cert, free=((0, s["w"]),)),
    ):
        assert V.verify(ram, bad).failed == "input"


def test_driven_runs_made_again_are_counted_and_bounded():
    ram, _ = image(SWEEP)
    cert = V.certify(ram, PLAY, 20_000, learn=256, driven=True)
    found = S.examine(
        ram, PLAY, cert.calls, cert.cuts, lead=cert.lead, driven=cert.driven, tuples=cert.tuples
    )
    assert 0 < found.trace.forks <= cert.calls * (len(cert.tuples[0]) - 1)


def test_parts_run_apart_are_the_calls_run_whole():
    ram, s = image(SWEEP)
    kw = {"driven": ((s["dir"], s["w"]),), "tuples": (((0, 0x40), (0, 0x43), (1, 0x80)),)}
    one = S.cut(ram, PLAY, 3 * C.CHUNK, (), lead=5, jobs=1, **kw)
    three = S.cut(ram, PLAY, 3 * C.CHUNK, (), lead=5, jobs=3, **kw)
    for f in dataclasses.fields(one):
        a, b = getattr(one, f.name), getattr(three, f.name)
        if f.name == "again":
            a, b = np.concatenate(a), np.concatenate(b)
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, f.name


def test_units_are_the_sinks_of_the_persistent_memory():
    ram, s = image(SWEEP)
    comps = C.learn(ram, PLAY, 256)
    assert (s["dir"], s["w"]) in D.units(comps)
    assert all(s["pos"] not in u for u in D.units(comps))
    assert D.repeat(np.zeros((3, 0), np.uint8), []) == 0


def test_the_tools_certify_with_and_without_driven_groups(tmp_path, capsys):
    ram, s = image(SWEEP)
    path = tmp_path / "sweep.bin"
    path.write_bytes(bytes(ram))
    assert cover_verify.main([str(path), "--pc", "1000", "--limit", "20000", "--driven"]) == 0
    got = capsys.readouterr()
    assert "| ok |" in got.out and "driven %04X+%04X" % (s["dir"], s["w"]) in got.err
    assert cover_verify.main([str(path), "--pc", "1000", "--limit", "20000"]) == 0
    assert "driven" not in capsys.readouterr().err
    assert cover_compare.main([str(path), "--pc", "1000", "--limit", "20000"]) == 0
    out = capsys.readouterr().out
    assert "certify: Certificate" in out and "driven: Segmented" in out
    assert "the certificates claim the same" in out
