"""Devices answering a proof's reads (docs/devices.md): every proof against plain execution."""

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import check_flags_a_stale_file, check_regeneration_is_a_noop, image
from jennings import memo
from jennings import machine as M
from jennings.coverage import certificate as V
from jennings.coverage import facts as F
from jennings.isa import RMW_MNEMONICS, STORE_MNEMONICS
from jennings.memory import NATIVE
from jennings.opcodes import CYCLES, OPCODES
from test_memo import PLAY, machine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gen_timing  # pylint: disable=wrong-import-position

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

MAX_CYCLES = 20_000
IO = [range(0xB000, 0xC000)]

#: The latch read, bumped and written back each call, beside a byte counter.
LATCHED = """
    lda $b020
    and #$0f
    adc #1
    sta $b020
    sta $11
    ldx $10
    inx
    stx $10
    rts
"""
#: The latch read only from the 64th call on.
LATE = """
    lda $10
    cmp #$40
    bcc +
    lda $b020
+   inc $10
    rts
"""
#: The counter read, a loop as long as its low bits, and read again.
COUNTED = """
    lda $b012
    and #7
    tax
-   dex
    bpl -
    lda $b012
    sta $12
    inc $10
    rts
"""
#: A loop over a table as long as a byte counter, then the counter read.
STALLED = """
    ldx $10
-   lda $2000,x
    dex
    bne -
    lda $b012
    sta $12
    inc $10
    rts
"""
#: The latch read under I/O and, with $01 switched to RAM, the byte beneath it.
BANKED = """
    lda $b020
    sta $12
    lda #$34
    sta $01
    lda $b020
    sta $13
    inc $b020
    lda #$37
    sta $01
    inc $10
    rts
"""


def latch():
    return M.Latch(0xB020)


def counter(period=1000):
    return M.Counter(0xB012, period)


def stealer():
    return M.Stealer(0xB011, 1000, 300, 40)


def orbits(src, devices, period, limit, ram=None):
    """The plain orbit of ``src`` on ``devices``, after asserting the Python reference and the
    memo at every grain give the same."""
    ram = image(src, ram)[0]
    mach = M.Machine(devices, period)
    want = machine(ram).orbit(PLAY, 0, MAX_CYCLES, limit, volatile=IO, machine=mach)
    want = want[0], want[1], list(want[2]), list(want[3])
    assert M.reference_orbit(ram, PLAY, 0, MAX_CYCLES, limit, mach, IO) == want
    for grain in memo.GRAINS:
        got = memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, limit, grain, volatile=IO, machine=mach)
        assert (got[0], got[1], list(got[2]), list(got[3])) == want, grain
    return want


def test_a_latched_register_is_state_and_closes_with_the_ram():
    assert orbits(LATCHED, [latch()], 1000, 600)[:2] == ("closed", 257)


def test_a_part_read_late_restarts_the_search_for_a_repeat():
    assert orbits(LATE, [latch()], 1000, 600)[:2] == ("closed", 65 + 256)
    plain = machine(image(LATE)[0]).orbit(PLAY, 0, MAX_CYCLES, 600, volatile=IO)
    assert plain[:2] == ("volatile", 65)


def test_a_counter_repeats_where_calls_are_frame_locked():
    assert orbits(COUNTED, [counter()], 1000, 600)[:2] == ("closed", 257)
    assert orbits(COUNTED, [counter()], (600, 400), 600)[:2] == ("closed", 257)
    assert orbits(COUNTED, [counter(10)], 11, 3000)[:2] == ("closed", 1281)


def test_an_input_stays_volatile():
    assert orbits("lda $b013\nrts", [counter()], 1000, 10)[:2] == ("volatile", 1)


def test_a_device_schedules_calls_that_jitter_with_their_returns():
    got = orbits(COUNTED, [counter(), M.Irq(0xBC04, 1000)], (), 3000)
    assert got[0] == "closed"
    read = "lda $bc04\nand #3\nsta $12\n" + COUNTED
    assert orbits(read, [counter(), M.Irq(0xBC04, 1000)], (), 3000)[0] == "closed"
    with pytest.raises(ValueError):
        M.Machine([M.Irq(0xBC04, 1000), M.Irq(0xBC05, 1000)]).native()
    with pytest.raises(ValueError):
        M.Machine([latch()]).native()


def test_a_device_gives_the_entry_registers():
    src = "adc #0\nsta $13\nstx $14\nlda $02\nsta $15\n" + COUNTED
    devices = [counter(), M.Irq(0xBC04, 1000)]
    assert orbits(src, devices, (), 3000)[0] == "closed"
    ram, mach, seen = image(src)[0], M.Machine(devices), set()
    M.reference_orbit(ram, PLAY, 0, MAX_CYCLES, 3000, mach, IO, seen)
    got = memo.orbit(machine(ram), PLAY, 0, MAX_CYCLES, 3000, volatile=IO, machine=mach)
    assert set(map(tuple, got[4]["devices"]["entry"])) == seen
    assert {x & 1 for _, x, _, p in seen} == {p & 1 for _, _, _, p in seen} == {0, 1}
    facts = F.certify([ram], PLAY, machine=mach, workers=1)
    assert facts.entry == F.entry_sets(seen)
    assert facts.entry["c"] == (0, 1) and facts.entry["a"] == (0,)
    assert facts.driver == {(2, False), (2, True)}
    assert F.certify([image("inc $10\nrts")[0]], PLAY, workers=1).entry is None


def test_a_device_writes_memory_as_calls_leave_only_where_it_says_so():
    class Unsaid(M.Irq):
        writes_memory = False

        def clone(self):
            return Unsaid(self.addr, self.period, self.origin)

    ram = image("lda $02\nsta $15\nrts")[0]
    mpu = machine(ram)
    mpu.orbit(PLAY, 0, MAX_CYCLES, 5, volatile=IO, machine=M.Machine([M.Irq(0xBC04, 1000)]))
    assert mpu.memory[0x02] == 5 and mpu.memory[0x15] == 4
    with pytest.raises(ValueError):
        machine(ram).orbit(PLAY, 0, MAX_CYCLES, 3, machine=M.Machine([Unsaid(0xBC04, 1000)]))


def test_entry_registers_from_a_device_refuse_the_runs_without_it():
    regs = M.Machine([M.Irq(0xBC04, 1000)])
    assert regs.hosted() and not M.Machine([latch()], 1000).hosted()
    ram = image(LONG)[0]
    got = by_fallback(LONG, regs, 1 << 17, quick=10)
    cells = memo.state_cells([range(0x10000)], regs.volatile(IO))
    want = memo.orbit(
        machine(ram), PLAY, 0, MAX_CYCLES, 1 << 17, volatile=IO, cells=cells, machine=regs
    )
    assert got[:2] == want[:2]
    with pytest.raises(ValueError):
        V.certify(ram, PLAY, 1000, machine=regs)
    with pytest.raises(F.Unproven):
        F.certify([ram], PLAY, machine=regs, memo_limit=10, workers=1)


def test_an_input_is_volatile_only_in_its_parts_banks():
    ram = bytearray(0x10000)
    ram[0], ram[1] = 0x2F, 0x37
    cnt = counter()
    cnt.parts[0].banks = 0xE0
    out = "lda #$34\nsta $01\nlda $b013\nlda #$37\nsta $01\ninc $10\nrts"
    assert orbits(out, [cnt], 1000, 600, ram)[:2] == ("closed", 257)
    assert orbits("lda $b013\nrts", [cnt], 1000, 10, ram)[:2] == ("volatile", 1)


def test_stolen_cycles_move_later_reads():
    assert orbits(STALLED, [counter(), stealer()], 1000, 600)[:2] == ("closed", 257)
    assert orbits(STALLED, [counter(), stealer()], 997, 300)[0] == "open"


def test_a_part_answers_only_in_its_banks():
    ram = bytearray(0x10000)
    ram[0], ram[1], ram[0xB020] = 0x2F, 0x37, 0x09
    lat = M.Latch(0xB020)
    lat.parts[0].banks = 0xE0
    got = orbits(BANKED, [lat], 1000, 600, ram)
    assert got[:2] == ("closed", 257)
    mach = M.Machine([lat], 1000)
    mpu = machine(image(BANKED, ram)[0])
    mpu.orbit(PLAY, 0, MAX_CYCLES, 1, volatile=IO, machine=mach)
    assert (mpu.memory[0x12], mpu.memory[0x13], mpu.memory[0xB020]) == (0xF0, 0x09, 0x0A)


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


def test_errors_and_refusals():
    class Broken(M.Latch):
        def read(self, addr, t, flags):
            raise KeyError("broken")

        def clone(self):
            return Broken(self.addr)

    ram = image(LATCHED)[0]
    with pytest.raises(KeyError):
        machine(ram).orbit(PLAY, 0, MAX_CYCLES, 3, machine=M.Machine([Broken(0xB020)], 1000))
    with pytest.raises(ValueError):
        memo.orbit(
            machine(ram), PLAY, 0, MAX_CYCLES, 3, fibre=[0x10], machine=M.Machine([latch()], 9)
        )


#: A routine whose 16-bit counter outlasts the memo's first calls and touches no device.
LONG = """
    inc $10
    bne +
    inc $11
+   rts
"""


def test_flow_without_device_reads_is_flow_without_a_machine():
    ram = image(LONG)[0]
    kw = {"keep": [range(0x10000)], "volatile": IO, "quick": 1000, "learn": 1 << 10}
    bare = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1 << 17, **kw)
    got = memo.flow(
        machine(ram), PLAY, 0, MAX_CYCLES, 1 << 17, machine=M.Machine([latch()], 9), **kw
    )
    assert bare[4]["route"] == got[4]["route"] == "fed"
    assert bare[:2] == got[:2] and list(bare[2]) == list(got[2]) and list(bare[3]) == list(got[3])


def by_fallback(src, mach, limit, quick=1000):
    """The flow of ``src`` on ``mach``, after asserting it closes by the memo's fallback."""
    kw = {"keep": [range(0x10000)], "volatile": IO, "quick": quick, "learn": 1 << 10}
    got = memo.flow(machine(image(src)[0]), PLAY, 0, MAX_CYCLES, limit, machine=mach, **kw)
    assert got[4]["route"] == "fallback" and got[0] == "closed"
    return got


def test_flow_refuses_a_result_that_writes_a_control():
    by_fallback("lda #1\nsta $b011\n" + LONG, M.Machine([stealer()], 1000), 70_000)


def test_flow_closes_by_the_memo_on_the_machine():
    got = memo.flow(
        machine(image(LATCHED)[0]),
        PLAY,
        0,
        MAX_CYCLES,
        1000,
        volatile=IO,
        machine=M.Machine([latch()], 1000),
    )
    assert got[:2] == ("closed", 257) and got[4]["route"] == "memo-first"
    assert got[4]["devices"]["relevant"] == [(0, 0)] and got[4]["devices"]["reads"] >= 256


def test_facts_closure_on_the_machine():
    ram = bytes(image(LATCHED)[0])
    facts = F.certify([ram], PLAY, ((0xB000, 0xC000),), machine=M.Machine([latch()], 1000))
    assert facts.proven == {PLAY: "closure"} and facts.certificates[0]["calls"] == 257
    assert facts.accesses[(PLAY, False)] == {0xB020}


def test_facts_values_on_the_machine_take_the_certificate_where_a_device_is_read():
    ram = bytes(image("lda $b020\nsta $b400\n" + LONG)[0])
    mach = M.Machine([latch()], 1000)
    facts = F.certify(
        [ram], PLAY, ((0xB000, 0xC000),), True, memo_limit=1 << 17, machine=mach, workers=1
    )
    assert facts.proven == {PLAY: "certificate"}
    quiet = bytes(image(LONG)[0])
    facts = F.certify(
        [quiet], PLAY, ((0xB000, 0xC000),), True, memo_limit=1 << 17, machine=mach, workers=1
    )
    assert facts.proven == {PLAY: "closure"}


def test_certificate_on_the_machine_takes_its_addresses_as_inputs_and_its_cap():
    ram = bytes(image("lda $b020\nsta $b400\n" + LONG)[0])
    cert = V.certify(ram, PLAY, 1 << 17, exclude=(V.C.STACK,), machine=M.Machine([latch()], 1000))
    assert cert.max_cycles == V.C.MAX_CYCLES
    assert [tuple(map(int, r)) for r in cert.reads] == [(PLAY, 0xB020)]
    writes = bytes(image("lda #0\nsta $b011\n" + LONG)[0])
    with pytest.raises(RuntimeError):
        V.certify(writes, PLAY, 1 << 17, exclude=(V.C.STACK,), machine=M.Machine([stealer()], 1000))


def _capsule(dev):
    """A ``"jennings.device.v1"`` capsule over the Python device ``dev`` built with ctypes, as a
    foreign module builds one."""
    u8, u16, u32, u64, vp = (
        ctypes.c_uint8,
        ctypes.c_uint16,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
    )
    held = {}

    def clone(ctx):
        held[len(held) + 1] = dev.clone()
        return len(held)

    fns = [
        ("clone", ctypes.CFUNCTYPE(vp, vp), clone),
        ("drop", ctypes.CFUNCTYPE(None, vp), lambda c: None),
        ("read", ctypes.CFUNCTYPE(u8, vp, u16, u64, u32), lambda c, a, t, f: held[c].read(a, t, f)),
        (
            "write",
            ctypes.CFUNCTYPE(None, vp, u16, u8, u64, u32),
            lambda c, a, v, t, f: held[c].write(a, v, t, f),
        ),
        ("ready", ctypes.CFUNCTYPE(u64, vp, u64), lambda c, t: t),
        ("busy", ctypes.CFUNCTYPE(u64, vp, u64), lambda c, t: M.NEVER),
        ("steal_bound", ctypes.CFUNCTYPE(u64, vp, u64), lambda c, n: 0),
        ("enter", ctypes.CFUNCTYPE(None, vp, u64), lambda c, t: None),
        (
            "canon",
            ctypes.CFUNCTYPE(None, vp, u32, u64, ctypes.POINTER(u8)),
            lambda c, p, t, o: o.__setitem__(0, held[c].value),
        ),
        (
            "save",
            ctypes.CFUNCTYPE(None, vp, ctypes.POINTER(u8)),
            lambda c, o: o.__setitem__(0, held[c].value),
        ),
        (
            "load",
            ctypes.CFUNCTYPE(None, vp, ctypes.POINTER(u8)),
            lambda c, i: held[c].load(bytes([i[0]])),
        ),
        ("leave", ctypes.CFUNCTYPE(None, vp, u64, vp), lambda c, t, m: None),
    ]

    class Ops(ctypes.Structure):
        _fields_ = [(name, kind) for name, kind, _ in fns] + [
            ("next_entry", vp),
            ("entry_regs", vp),
        ]

    class Part(ctypes.Structure):
        _fields_ = [
            ("ranges", ctypes.POINTER(u32)),
            ("nranges", u32),
            ("inputs", ctypes.POINTER(u32)),
            ("ninputs", u32),
            ("controls", ctypes.POINTER(u32)),
            ("ncontrols", u32),
            ("canon_len", u32),
            ("deps", u32),
            ("flags", u32),
            ("banks", u32),
        ]

    class Device(ctypes.Structure):
        _fields_ = [
            ("abi", u32),
            ("size", u32),
            ("ops", ctypes.POINTER(Ops)),
            ("ctx", vp),
            ("parts", ctypes.POINTER(Part)),
            ("nparts", u32),
            ("save_len", u32),
            ("flags", u32),
        ]

    ops = Ops(*[kind(fn) for _, kind, fn in fns])
    ranges = (u32 * 2)(dev.addr, dev.addr + 1)
    part = Part(ranges, 1, None, 0, None, 0, 1, 0, 0, M.ALL_BANKS)
    device = Device(1, ctypes.sizeof(Device), ctypes.pointer(ops), 0, ctypes.pointer(part), 1, 1)
    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [vp, ctypes.c_char_p, vp]
    cap = new(ctypes.addressof(device), b"jennings.device.v1", None)
    return cap, (ops, ranges, part, device, fns, held)


def test_a_capsule_from_another_module_is_a_device():
    cap, keep = _capsule(latch())
    ram = image(LATCHED)[0]
    want = machine(ram).orbit(
        PLAY, 0, MAX_CYCLES, 600, volatile=IO, machine=M.Machine([latch()], 1000)
    )
    got = memo.orbit(
        machine(ram), PLAY, 0, MAX_CYCLES, 600, volatile=IO, machine=M.Machine([cap], 1000)
    )
    assert (got[0], got[1], list(got[2])) == (want[0], want[1], list(want[2]))
    del keep
    other = ctypes.pythonapi.PyCapsule_New
    other.restype, other.argtypes = ctypes.py_object, [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    with pytest.raises(ValueError):
        M.Machine([other(1, b"something.else", None)], 1000).native()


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
