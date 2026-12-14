"""Devices answering a proof's reads (docs/devices.md): their bus cycles, contracts and the
generated timing table."""

import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import check_flags_a_stale_file, check_regeneration_is_a_noop, image
from jennings import machine as M
from jennings.devices.mpu6502 import MPU
from jennings.isa import RMW_MNEMONICS, STORE_MNEMONICS
from jennings.memory import NativeMemory
from jennings.opcodes import CYCLES, OPCODES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gen_timing  # pylint: disable=wrong-import-position

PLAY = 0x1000


def machine(ram):
    return MPU(memory=NativeMemory(bytes(ram)))


MAX_CYCLES = 20_000


IO = [range(0xB000, 0xC000)]


def latch():
    return M.Latch(0xB020)


def counter(period=1000):
    return M.Counter(0xB012, period)


def stealer():
    return M.Stealer(0xB011, 1000, 300, 40)


def test_dummy_accesses_reach_the_device():
    log = []

    class Logged(M.Latch):
        def read(self, addr, t, flags):
            log.append(("r", addr, t, flags))
            return super().read(addr, t, flags)

        def write(self, addr, v, t, flags):
            log.append(("w", addr, v, t, flags))
            super().write(addr, v, t, flags)

        def leave(self, t, mem):
            log.append(("leave", t))

        def clone(self):
            return self

    mach = M.Machine([Logged(0xB020)], 1000, entry=500)
    ram = image("inc $b020\nldx #1\nsta $b01f,x\nrts")[0]
    machine(ram).run_to_rts_accesses(PLAY, 0, MAX_CYCLES, machine=mach)
    assert log == [
        ("r", 0xB020, 503, 0),
        ("w", 0xB020, 0xF0, 504, M.DUMMY),
        ("w", 0xB020, 0xF1, 505, 0),
        ("r", 0xB020, 511, M.DUMMY),
        ("w", 0xB020, 0, 512, 0),
        ("leave", 519),
    ]


def test_the_machine_says_what_it_answers():
    mach = M.Machine([counter(), stealer(), latch()], 1000)
    assert mach.answered() == [(0xB011, 0xB014), (0xB020, 0xB021)]
    assert mach.inputs() == [(0xB013, 0xB014)] and mach.controls() == [(0xB011, 0xB012)]
    assert mach.volatile(IO) == [
        range(0xB000, 0xB011),
        range(0xB014, 0xB020),
        range(0xB021, 0xC000),
    ]
    assert mach.volatile(IO, inputs=True) == [
        range(0xB000, 0xB011),
        range(0xB013, 0xB020),
        range(0xB021, 0xC000),
    ]
    c = mach.cap(20_000)
    assert c + stealer().steal_bound(c) <= 20_000 < c + 1 + stealer().steal_bound(c + 1)
    assert mach.writes_controls([PLAY << 17 | 1 << 16 | 0xB011])
    assert not mach.writes_controls([PLAY << 17 | 0xB011, PLAY << 17 | 1 << 16 | 0xB012])
    assert M.Machine([latch()], 1000).cap(77) == 77
    with pytest.raises(ValueError):
        M.Machine([latch()], 0)
    with pytest.raises(ValueError):
        M.Machine([latch(), latch()], 1000).native()


def test_the_table_places_every_opcode_on_its_bus_cycles():
    for op, (mn, md) in OPCODES.items():
        t = M.timing(op)
        assert all(c < t.n for c in t.at) or t.n == 0, hex(op)
        assert t.n == CYCLES[op]
        if mn in STORE_MNEMONICS:
            assert t.writes == 1 << (t.n - 1) and t.at[-1] == t.n - 1
        if mn in RMW_MNEMONICS and md != "acc":
            assert t.rmw and t.at[-1] - t.at[-2] == 2 and t.writes == 3 << (t.n - 2)
    assert M.timing(0xB1).at == (2, 3, 4) and M.timing(0xB1).cross
    assert M.timing(0x20).writes == 0b11000 and M.timing(0x00).at == (2, 3, 4, 5, 6)


def test_regeneration_is_a_noop():
    check_regeneration_is_a_noop(gen_timing)


def test_check_flags_a_stale_file(monkeypatch):
    check_flags_a_stale_file(gen_timing, monkeypatch, "missing-stale-timing.rs")


def test_test_devices_keep_their_contracts():
    s = stealer()
    assert (s.ready(310), s.busy(310), s.busy(100), s.ready(100)) == (340, 310, 300, 100)
    s.write(0xB011, 0, 0, 0)
    assert s.busy(310) == M.NEVER and s.read(0xB011, 0, 0) == 0
    c = counter()
    c.write(0xB012, 0, 7, 0)
    assert c.read(0xB012, 10, 0) == 3 and c.read(0xB013, 10, 0) == 0
    assert np.array_equal(np.frombuffer(c.canon(0, 1007), np.uint8), [0, 0])
