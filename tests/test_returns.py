"""Calls that do not return by their own RTS: no route proves an orbit, closure or facts from
one."""

import dataclasses

import pytest

from helpers import image
from jennings import kept, memo
from jennings import machine as M
from jennings.coverage import certificate as V
from jennings.coverage import facts as F
from jennings.devices.mpu6502 import HOME
from jennings.memory import NATIVE
from test_memo import PLAY, machine

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

MAX_CYCLES = 5_000
IO = [range(0xD000, 0xE000)]

#: Play jumps to itself.
IDLE = """
    jmp *
"""
#: Play loops forever through a counter whose values repeat within the call.
SPIN = """
-   inc n
    jmp -
n !byte 0
"""
#: Play returns from its first two calls, never from the third.
THIRD = """
    inc n
    lda n
    cmp #3
    bne +
-   jmp -
+   rts
n !byte 0
"""
#: Play returns from its first 255 calls, never from the 256th.
LATE = """
    inc n
    bne +
-   jmp -
+   rts
n !byte 0
"""
#: Play steps X by two to a target odd from the 128th call on, over no new edge.
ODD = """
    inc n
    lda n
    asl
    adc #0
    sta t
    ldx #0
-   inx
    inx
    cpx t
    bne -
    rts
n !byte 0
t !byte 0
"""
#: Play pulls its own return address on its third call, and would go on from there.
PULLS = """
    inc n
    lda n
    cmp #3
    bne +
    pla
    pla
-   jmp -
+   rts
n !byte 0
"""
#: Play pulls its own return address at once, and would return to its caller's caller.
POPS = """
    pla
    pla
    rts
"""
#: ``(source, the calls whose entry states are counted, how the last one ends)``.
STAYS = [(IDLE, 1), (SPIN, 1), (THIRD, 3), (LATE, 256), (ODD, 128)]
STAYS = [(src, states, "cycles") for src, states in STAYS] + [(PULLS, 3, "left"), (POPS, 1, "left")]
NAMES = ["idle", "spin", "third", "late", "odd", "pulls", "pops"]
#: Init keeps the song; play returns for song 0 and never for any other.
BY_SONG = """
init:
    sta n
    rts
play:
    lda n
    beq +
-   jmp -
+   rts
n !byte 0
"""


def _ram(src):
    return bytes(image(src)[0])


def _player(src):
    """The RAM of ``src`` as play at ``PLAY + 1``, after an init that returns at once."""
    return _ram("init:\n    rts\nplay:\n" + src)


@pytest.mark.parametrize("src,states,end", STAYS, ids=NAMES)
def test_the_orbit_ends_at_the_call(src, states, end):
    ram, syms = image(src)
    ram = bytes(ram)
    want = machine(ram).orbit(PLAY, 0, MAX_CYCLES, 1000, volatile=IO)
    assert want[:2] == (end, states)
    cells = memo.state_cells(volatile=IO)
    for grain in memo.GRAINS:
        for fibre in (None, memo.AUTO, [syms.get("n", 0x2000)]):
            got = memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, 1000, grain, fibre, volatile=IO)
            assert got[:2] == want[:2] and list(got[3]) == list(want[3]), (grain, fibre)
        got = memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, 1000, grain, cells=cells)
        assert got[:2] == want[:2], grain


@pytest.mark.parametrize("src,states,end", STAYS, ids=NAMES)
def test_flow_reports_the_call_by_every_route(src, states, end):
    ram = _ram(src)
    for quick in (0, 4, 1 << 18):
        got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1000, quick=quick, learn=16)
        assert got[:2] == (end, states), (quick, got[4]["route"])


def test_flow_past_the_learned_calls_does_not_close(monkeypatch):
    monkeypatch.setattr(memo, "FIRST", 16)
    ram = _ram(LATE)
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 100, quick=0, learn=16)
    assert got[0] == "open" and got[4]["route"] == "fallback"
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1000, quick=0, learn=16)
    assert got[:2] == ("cycles", 256) and got[4]["route"] == "fallback"


@pytest.mark.parametrize("engine", ["native", "python"])
def test_a_followed_unit_that_stays_is_refused(engine, monkeypatch):
    follow = kept.kept_orbit
    monkeypatch.setattr(kept, "kept_orbit", lambda *a, **k: follow(*a, **k, engine=engine))
    assert memo._fed(machine(_ram(ODD)), PLAY, 0, MAX_CYCLES, 64, IO) is None
    even = _ram(ODD.replace("asl\n    adc #0", "and #$7f\n    asl"))
    got = memo._fed(machine(even), PLAY, 0, MAX_CYCLES, 64, IO)
    assert got is not None and got[2]["route"] == "kept"


def _refused(src, **more):
    """Whether neither the closure nor either order of ``certify`` proves play of ``src``."""
    ram = _player(src)
    assert F.closure(ram, PLAY + 1, max_cycles=MAX_CYCLES, **more) is None
    for memo_limit in (F.MEMO_LIMIT, 0):
        with pytest.raises(F.Unproven, match="not its RTS"):
            F.certify([ram], PLAY + 1, max_cycles=MAX_CYCLES, memo_limit=memo_limit, **more)
    return True


@pytest.mark.parametrize("src", [s[0] for s in STAYS], ids=NAMES)
def test_closure_and_certify_refuse(src):
    assert _refused(src)


def test_certify_refuses_a_state_that_stays_beside_one_that_returns():
    ram, syms = image(BY_SONG)
    states = []
    for song in (0, 1):
        m = machine(ram)
        m.run_to_rts(syms["init"], song, MAX_CYCLES)
        states.append(bytes(m.memory))
    facts = F.certify(states[:1], syms["play"], max_cycles=MAX_CYCLES)
    assert facts.proven == {syms["play"]: "closure"}
    with pytest.raises(F.Unproven, match="not its RTS"):
        F.certify(states, syms["play"], max_cycles=MAX_CYCLES)


def test_memo_limit_zero_takes_the_certificate():
    ram = _player("    inc n\n    rts\nn !byte 0\n")
    assert F.certify([ram], PLAY + 1, memo_limit=0).proven == {PLAY + 1: "certificate"}
    assert F.certify([ram], PLAY + 1).proven == {PLAY + 1: "closure"}


def test_the_certificate_closure_reports_the_call():
    ram = _player("    inc n\n    rts\nn !byte 0\n")
    cert, _ = F.certificate(ram, PLAY + 1, max_cycles=MAX_CYCLES)
    assert V.closure(ram, cert, 1000).ok
    got = V.closure(ram, dataclasses.replace(cert, max_cycles=3), 1000)
    assert (got.end, got.ok) == ("cycles", False)


@pytest.mark.parametrize("src,states,end", STAYS, ids=NAMES)
def test_the_machine_paths_end_at_the_call(src, states, end):
    ram = _ram(src)
    mach = M.Machine([M.Latch(0xD020)], 1000)
    want = machine(ram).orbit(PLAY, 0, MAX_CYCLES, 1000, volatile=IO, machine=mach)
    assert want[:2] == (end, states)
    ref = M.reference_orbit(ram, PLAY, 0, MAX_CYCLES, 1000, mach, IO)
    assert ref == (want[0], want[1], list(want[2]), list(want[3]))
    got = memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, 1000, volatile=IO, machine=mach)
    assert got[:2] == want[:2]
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1000, quick=4, machine=mach, volatile=IO)
    assert got[:2] == want[:2]
    assert _refused(src, machine=mach)


@pytest.mark.parametrize("src,op", [("    rti\n", 0x40), ("    pla\n    rts\n", 0x60)])
def test_a_return_that_takes_another_frame_is_not_the_calls_own(src, op):
    ram = _ram(THIRD.replace("-   jmp -\n", src))
    assert op in ram[PLAY + 8 : PLAY + 12]
    for run in (
        lambda m: m.orbit(PLAY, 0, MAX_CYCLES, 100),
        lambda m: memo.orbit(m, PLAY, 0, MAX_CYCLES, 100),
    ):
        m = machine(ram)
        m.sp = 0xF0
        assert run(m)[:2] == ("left", 3)
        assert m.sp > 0xF0


def test_a_call_that_returns_is_left_at_home():
    m = machine(_ram(THIRD))
    assert m.trajectory(PLAY, 0, MAX_CYCLES, 2, [0])[0] == "sp"
    assert (m.sp, m.pc) == (0xFF, HOME)
    m = machine(_ram(PULLS))
    assert m.trajectory(PLAY, 0, MAX_CYCLES, 3, [0])[0] == "left"
    assert m.sp == 0xFF and m.pc != HOME


def test_breaks_that_wrap_the_stack_back_to_the_calls_start_are_no_return():
    ram = _ram("    brk\n")
    assert ram[0xFFFE] == ram[0xFFFF] == ram[0] == 0
    m = machine(ram)
    assert m.trajectory(PLAY, 0, MAX_CYCLES, 1, [0])[0] == "left"
    assert (m.sp, m.pc) == (0xFF, 0)
    assert machine(ram).orbit(PLAY, 0, MAX_CYCLES, 10)[:2] == ("left", 1)
    assert memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, 10)[:2] == ("left", 1)
