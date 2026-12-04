"""jennings.coverage.facts: run facts of an entry called with given registers."""

import pytest

from test_facts_flow import _player
from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.memory import NATIVE

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: Play reads a table at the X it is entered with, adds with the carry it is entered with and
#: steps a position; ``spare`` is room for a stub.
INDEXED = """
play:
    lda tab,x
    adc #0
    sta out
    tya
    sta outy
    inc pos
    lda pos
    and #3
    sta pos
    rts
tab !byte 10, 20, 30, 40
out !byte 0
outy !byte 0
pos !byte 0
spare !fill 16, 0
"""


def _image(src=INDEXED):
    return _player(src)


def _call(ram, pc, regs):
    """``(accesses, memory)`` of one call of ``pc`` from ``ram`` entered with ``regs``."""
    m = C.machine(ram)
    a, m.x, m.y, m.p = regs
    _, acc = m.run_to_rts_accesses(pc, a, 100000)
    return {int(k) for k in acc if not 0x100 <= int(k) & 0xFFFF < 0x200}, bytes(m.memory)


@pytest.mark.parametrize("regs", [(0, 0, 0, 0x30), (0, 2, 7, 0x31), (0x55, 3, 0xFF, 0xF1)])
def test_a_stubs_call_is_the_call_of_play_entered_with_the_registers(regs):
    ram, syms = _image()
    code = F.stub(syms["play"], regs)
    stubbed = F.entered(ram, syms["spare"], code)
    want, after = _call(ram, syms["play"], regs)
    got, mem = _call(stubbed, syms["spare"], (0, 0, 0, 0x30))
    span = range(syms["spare"], syms["spare"] + len(code))
    assert {k for k in got if k >> 17 not in span} == want
    assert mem[:0x100] == after[:0x100] and mem[0x200 : span.start] == after[0x200 : span.start]
    assert mem[syms["out"]] == ram[syms["tab"] + regs[1]] + (regs[3] & 1)
    assert mem[syms["outy"]] == regs[2]


@pytest.mark.parametrize("values", [False, True])
@pytest.mark.parametrize("memo_limit", [F.MEMO_LIMIT, 0])
def test_facts_with_entry_registers_are_those_of_play_entered_with_them(values, memo_limit):
    ram, syms = _image()
    play, at = syms["play"], syms["spare"]
    plain = F.certify([ram], play, values=values, memo_limit=memo_limit)
    got = F.certify([ram], play, values=values, memo_limit=memo_limit, entry=((0, 2, 5, 0x31), at))
    assert plain.accesses[(play, False)] == {syms["tab"]}
    assert got.accesses[(play, False)] == {syms["tab"] + 2}
    assert set(got.proven) == {play} and got.proven == plain.proven
    span = range(at, at + len(F.stub(play, (0, 0, 0, 0))))
    assert not got.executed & set(span) and got.executed == plain.executed
    assert not any(a in span or b in span for a, b in got.edges)
    assert all(q not in span for q, _ in got.accesses)
    assert got.entry == {**dict.fromkeys(F.REGISTERS, (0,)), "x": (2,), "y": (5,), "c": (1,)}
    assert plain.entry is None
    if values:
        assert all(q not in span for q, _, _ in got.slots)
        assert got.scratch == plain.scratch


def test_the_registers_reach_what_the_plain_entry_does_not():
    ram, syms = _image(
        INDEXED.replace("    lda tab,x\n", "    cpx #1\n    bne +\n    inc extra\n+   lda tab,x\n")
        + "extra !byte 0\n"
    )
    play = syms["play"]
    plain = F.certify([ram], play)
    got = F.certify([ram], play, entry=((0, 1, 0, 0x30), syms["spare"]))
    inc = next(q for q, st in got.accesses if st and got.accesses[(q, st)] == {syms["extra"]})
    assert inc in got.executed and inc not in plain.executed


def test_a_play_that_touches_its_stub_is_unproven():
    ram, syms = _image(INDEXED.replace("    tya\n", "    lda spare+3\n    tya\n"))
    play, at = syms["play"], syms["spare"]
    with pytest.raises(F.Unproven, match="entry stub at \\$%04X" % (at + 3)):
        F.certify([ram], play, entry=((0, 0, 0, 0x30), at))
    with pytest.raises(ValueError, match="within the image"):
        F.certify([ram], play, entry=((0, 0, 0, 0x30), 0xFFFA))
    with pytest.raises(ValueError, match="machine"):
        F.certify([ram], play, entry=((0, 0, 0, 0x30), at), machine=object())
