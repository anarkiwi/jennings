"""The native core's Python surface: NativeMemory, drivers, observers, threads."""

import random
import sys
import threading
import timeit
from pathlib import Path

import numpy as np
import pytest

from deity_informant import PcodeVM
from jennings.devices.mpu6502 import MPU, NativeMPU, Remap
from jennings.isa import pointer_bytes
from jennings.memory import NATIVE, NativeMemory

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import difftest  # pylint: disable=wrong-import-position

STACK_OPS = {0x08, 0x28, 0x48, 0x68}


def _ref_run_to_rts(mpu, mem, pc, acc, max_cycles, pcs=None):
    """vagrant_moses.cpu.run_to_rts / pysidtracker.emu.run_to_rts_until, verbatim."""
    start_sp = mpu.sp
    for byte in (0x00, 0x01):
        mem[0x0100 + mpu.sp] = byte
        mpu.sp = (mpu.sp - 1) & 0xFF
    mpu.a, mpu.pc = acc & 0xFF, pc
    start = mpu.processorCycles
    while mpu.sp < start_sp and mpu.processorCycles - start <= max_cycles:
        if pcs is not None and mpu.pc in pcs:
            return True
        mpu.step()
    return False


def _pair(data):
    ref_mem, nat_mem = bytearray(data), NativeMemory(data)
    return (MPU(memory=ref_mem), ref_mem), (MPU(memory=nat_mem), nat_mem)


def _state(mpu):
    return difftest.registers(mpu) + (mpu.jammed,)


def test_backend_selection():
    assert MPU(memory=NativeMemory()).native and not MPU().native
    assert isinstance(NativeMPU(), NativeMPU)
    with pytest.raises(TypeError):
        NativeMPU(memory=bytearray(0x10000))
    mpu = MPU(memory=NativeMemory())
    mpu.memory = mpu.memory
    with pytest.raises(TypeError):
        mpu.memory = NativeMemory()


@pytest.mark.parametrize("seed", range(12))
def test_run_to_rts_matches_reference(seed):
    rng = random.Random(seed)
    data = bytearray(rng.randbytes(0x10000))
    (ref, rmem), (nat, nmem) = _pair(data)
    for pc in [rng.randrange(0x200, 0xF000) for _ in range(6)]:
        sp = rng.randrange(256)
        ref.sp = nat.sp = sp
        cap = rng.choice((50, 500, 5000))
        if seed % 2:
            pcs = {rng.randrange(0x200, 0xF000) for _ in range(200)} | {pc + 3}
            assert _ref_run_to_rts(ref, rmem, pc, sp, cap, pcs) == nat.run_to_rts_until(
                pc, sp, pcs, cap
            )
        else:
            _ref_run_to_rts(ref, rmem, pc, sp, cap)
            nat.run_to_rts(pc, sp, cap)
        assert _state(ref) == _state(nat)
        assert bytes(rmem) == bytes(nmem)


def test_run_to_rts_returns_on_balancing_rts():
    mem = NativeMemory()
    mem[0x1000:0x1006] = [0x20, 0x00, 0x20, 0xE8, 0xE8, 0x60]  # JSR $2000; INX; INX; RTS
    mem[0x2000] = 0x60
    mpu = MPU(memory=mem)
    mpu.run_to_rts(0x1000, 0x42, 1000)
    assert (mpu.pc, mpu.a, mpu.x, mpu.sp) == (0x0002, 0x42, 2, 0xFF)
    assert mpu.run_to_rts_until(0x1000, 0, {0x2000}, 1000) and mpu.pc == 0x2000


def _jams_on_third_call():
    mem = NativeMemory()
    # INC $10; LDA $10; CMP #3; BNE +1; JAM; RTS
    mem[0x1000:0x100A] = [0xE6, 0x10, 0xA5, 0x10, 0xC9, 0x03, 0xD0, 0x01, 0x02, 0x60]
    return MPU(memory=mem)


@pytest.mark.parametrize("calls, stop, rows", [(2, "sp", 2), (5, "jam", 3)])
def test_trajectory_has_a_row_per_call_run_for_any_cells(calls, stop, rows):
    got = _jams_on_third_call().trajectory(0x1000, 0, 1000, calls, [0x10])
    assert got[0] == stop and got[1].tolist() == [[k] for k in range(rows)]
    mpu = _jams_on_third_call()
    got = mpu.trajectory(0x1000, 0, 1000, calls, [])
    assert got[0] == stop and got[1].shape == (rows, 0) and got[1].dtype == np.uint8
    assert mpu.memory[0x10] == min(calls, 3)


def test_run_until_reasons():
    mem = NativeMemory()
    mem[0x1000:0x1003] = [0x4C, 0x00, 0x10]  # JMP $1000
    mpu = MPU(memory=mem, pc=0x1000)
    assert mpu.run_until(max_cycles=300) == "cycles" and mpu.processorCycles == 303
    assert mpu.run_until(stop_pcs=[0x1000]) == "pc"
    assert mpu.run_until(stop_ranges=[(0x0FF0, 0x1001)]) == "pc"
    assert mpu.run_until(stop_ranges=[(0x1001, 0x2000)], max_cycles=9) == "cycles"
    with pytest.raises(ValueError):
        mpu.run_until(stop_ranges=[(0, 0x10001)])
    mem[0x1000:0x1004] = [0xEA, 0x4C, 0x01, 0x10]  # NOP; JMP $1001
    mpu.pc = 0x1000
    assert mpu.run_until(stop_on_idle=True) == "idle" and mpu.pc == 0x1001
    mem[0x1000] = 0x58  # CLI
    mpu.pc, mpu.p = 0x1000, 0x34
    assert mpu.run_until(stop_on_irq=True) == "irq" and mpu.pc == 0x1001
    assert mpu.run_until(stop_on_irq=True, max_cycles=0) == "irq"
    mem[0x1000] = 0x02
    mpu.pc = 0x1000
    assert mpu.run_until() == "jam" and mpu.jammed and mpu.pc == 0x1001
    mem[0x1000:0x1002] = [0x68, 0x02]  # PLA; JAM
    mpu.pc, mpu.sp = 0x1000, 0xF0
    assert mpu.run_until(sp_above=0xF0) == "sp" and mpu.sp == 0xF1
    mpu.pc = 0x1001
    assert mpu.run_until(stop_on_jam=False, max_cycles=10) == "cycles"


def test_stop_from_callback_and_exceptions():
    mem = NativeMemory()
    mem[0x1000:0x1006] = [0xEE, 0x00, 0xC0, 0x4C, 0x00, 0x10]  # INC $C000; JMP $1000
    mpu = MPU(memory=mem, pc=0x1000)
    hits = []

    def on_write(addr, value):
        hits.append(value)
        if len(hits) == 5:
            mpu.stop = True

    mem.subscribe_to_write([0xC000], on_write)
    assert mpu.run_until(max_cycles=10**6) == "stop" and hits == [1, 2, 3, 4, 5]
    assert mpu.pc == 0x1003 and not mpu.stop

    def boom(addr):
        raise KeyError(addr)

    mem.subscribe_to_read([0xC000], boom)
    with pytest.raises(KeyError):
        mpu.run_until(max_cycles=10**6)
    assert mpu.pc == 0x1003
    with pytest.raises(KeyError):
        mpu.pc = 0x1000
        mpu.step()
    with pytest.raises(KeyError):
        _ = mem[0xC000]


def test_callbacks_see_instruction_start_registers_through_stack_and_rmw():
    mem = NativeMemory()
    mem[0x1000:0x1005] = [0x38, 0x20, 0x00, 0x11, 0x00]  # SEC ; JSR $1100 ; BRK
    mem[0x1100:0x1107] = [0x48, 0x68, 0x07, 0x50, 0x08, 0x28, 0x60]
    # PHA ; PLA ; SLO $50 ; PHP ; PLP ; RTS
    mem[0x1200] = 0x40  # RTI
    mem[0xFFFE:0x10000] = [0x00, 0x12]
    mem[0x50] = 0x80
    mpu = MPU(memory=mem, pc=0x1000)
    mpu.a = 0x81
    seen = []

    def regs(*_):
        seen.append((mpu.pc, mpu.sp, mpu.a, mpu.p))

    mem.subscribe_to_read(range(0x100, 0x200), regs)
    mem.subscribe_to_write(list(range(0x100, 0x200)) + [0x50], regs)
    mpu.step()  # SEC
    for take in [mpu.step] * 7 + [mpu.irq, mpu.step, mpu.step]:
        before = (mpu.pc, mpu.sp, mpu.a, mpu.p)
        seen.clear()
        take()
        assert seen and set(seen) == {before}, (hex(before[0]), seen)
    assert mpu.pc == 0x1200 and mem[0x50] == 0


def test_callbacks_see_instruction_start_and_cannot_write_registers():
    mem = NativeMemory()
    mem[0x1000:0x1003] = [0xAD, 0x00, 0xC0]  # LDA $C000
    mpu = MPU(memory=mem, pc=0x1000)
    mpu.processorCycles = 100
    seen = []

    def on_read(addr):
        seen.append((mpu.pc, mpu.processorCycles))
        if len(seen) == 1:
            mpu.a = 1
        return 0x5A

    mem.subscribe_to_read([0xC000], on_read)
    with pytest.raises(RuntimeError):
        mpu.step()
    assert seen == [(0x1000, 100)] and mpu.pc == 0x1003 and mpu.a == 0

    def reenter(addr):
        mpu.run_until(max_cycles=1)

    mem.subscribe_to_read([0xC001], reenter)
    mem[0x1003:0x1006] = [0xAD, 0x01, 0xC0]
    with pytest.raises(RuntimeError):
        mpu.step()


def test_busy_core_refuses_other_threads():
    mem = NativeMemory()
    mem[0x1000:0x1006] = [0xAD, 0x00, 0xC0, 0x4C, 0x00, 0x10]
    mpu = MPU(memory=mem, pc=0x1000)
    entered, release, errors = threading.Event(), threading.Event(), []

    def on_read(addr):
        entered.set()
        release.wait(10)
        mpu.stop = True

    mem.subscribe_to_read([0xC000], on_read)
    t = threading.Thread(target=lambda: errors.append(mpu.run_until()))
    t.start()
    assert entered.wait(10)
    for touch in (lambda: mem[0], lambda: mpu.a, lambda: mpu.run_until(max_cycles=1)):
        with pytest.raises(RuntimeError):
            touch()
    release.set()
    t.join(10)
    assert errors == ["stop"] and mem[0x1000] == 0xAD


def test_threads_match_sequential():
    progs = [random.Random(s).randbytes(0x10000) for s in range(8)]

    def run(data):
        mpu = MPU(memory=NativeMemory(data), pc=0x0800)
        mpu.run_until(max_cycles=200_000, stop_on_jam=False)
        return _state(mpu), bytes(mpu.memory)

    want = [run(d) for d in progs]
    got = [None] * 8

    def work(k):
        got[k] = run(progs[k])

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == want


def _observed_python(data, steps):
    """pysidtracker.emu.observe_data_access's VM hook, minus stack ops (its documented contract)."""
    events = []
    mpu = MPU(memory=bytearray(data))
    mpu.bus_dummies = False

    class Observed(PcodeVM):
        def _rd(self, addr, sz):
            v = PcodeVM._rd(self, addr, sz)
            events.extend(("r", (addr + k) & 0xFFFF) for k in range(sz))
            return v

        def _wr(self, addr, val, sz):
            PcodeVM._wr(self, addr, val, sz)
            events.extend(("w", (addr + k) & 0xFFFF, (val >> 8 * k) & 0xFF) for k in range(sz))

    vm = Observed(b"")
    vm.mem, vm.dummies = mpu._vm.mem, False
    if hasattr(vm, "volatile"):
        vm.volatile = False
    mpu._vm = vm
    mpu.pc = 0x0800
    out = []
    for _ in range(steps):
        op = mpu.memory[mpu.pc]
        mpu.step()
        if op not in STACK_OPS:
            out += events
        events.clear()
    return out, mpu


@pytest.mark.parametrize("seed", range(4))
def test_observe_data_access_matches_engine_loads_and_stores(seed):
    data = random.Random(seed).randbytes(0x10000)
    want, ref = _observed_python(data, 5000)
    mem = NativeMemory(data)
    got = []
    mem.observe_data_access(lambda a: got.append(("r", a)), lambda a, v: got.append(("w", a, v)))
    mpu = MPU(memory=mem, pc=0x0800)
    for _ in range(5000):
        mpu.step()
    assert got == want and _state(mpu) == _state(ref)


def test_observe_data_access_filters_and_last_load():
    mem = NativeMemory()
    prog = [0xB1, 0x10, 0x48, 0x8D, 0x00, 0xB4, 0x8D, 0x01, 0xB4, 0x20, 0x00, 0x20]
    mem[0x1000 : 0x1000 + len(prog)] = prog  # LDA ($10),Y; PHA; STA $B400; STA $B401; JSR
    mem[0x10], mem[0x11], mem[0x3000] = 0x00, 0x30, 0x77
    mem[0x2000] = 0x60
    got = []
    mem.observe_data_access(
        lambda a: got.append(("r", a)),
        lambda a, v: got.append(("w", a, v)),
        reads=[0x3000],
        writes=range(0xB400, 0xB401),
    )
    mpu = MPU(memory=mem, pc=0x1000)
    for _ in range(5):
        mpu.step()
    assert got == [("r", 0x3000), ("w", 0xB400, 0x77)]
    assert mem.last_load == 0x3000
    mem.observe_data_access()
    mpu.pc = 0x1000
    mpu.step()
    assert got == [("r", 0x3000), ("w", 0xB400, 0x77)]


def test_memory_protocols():
    mem = NativeMemory(bytes(range(256)))
    assert len(mem) == 0x10000 and mem[255] == 255 and mem[-1] == 0 and mem[0x10005] == 5
    assert mem[0:8:2] == [0, 2, 4, 6] and list(mem)[:3] == [0, 1, 2]
    view = np.frombuffer(mem, dtype=np.uint8)
    view[0x4000] = 0x99
    assert mem[0x4000] == 0x99 and memoryview(mem)[0x4000] == 0x99
    mem[0x10:0x13] = b"\x01\x02\x03"
    mem[0x20:0x22] = bytearray([9, 8])
    assert bytes(mem)[0x10:0x13] == b"\x01\x02\x03" and mem.count(9) >= 1
    with pytest.raises(ValueError):
        mem[0] = 256
    with pytest.raises(ValueError):
        NativeMemory(bytes(0x10001))
    seen = []
    mem.subscribe_to_write([0x50], lambda a, v: seen.append(v))
    mem.write(0x50, b"\x07")
    assert mem[0x50] == 7 and not seen


def test_page_table_rom_under_ram():
    mem = NativeMemory()
    rom = bytes([0xEA]) * 0x1000
    mem.set_page(0xE, rom)
    assert mem.page_mapped(0xE) and mem[0xE123] == 0xEA
    mem[0xE123] = 0x11
    assert mem[0xE123] == 0xEA and bytes(mem)[0xE123] == 0x11
    mem.set_page(0xE)
    assert not mem.page_mapped(0xE) and mem[0xE123] == 0x11
    for bad in ((16, rom), (1, b"short")):
        with pytest.raises(ValueError):
            mem.set_page(*bad)


@pytest.mark.parametrize(
    "io, counter, control, bit, cpl, lines",
    [
        ((0xB000, 0xC000), 0xB012, 0xB011, 7, 63, 312),
        ((0x6000, 0x8000), 0x7F40, 0x6003, 2, 50, 263),
    ],
)
def test_raster_model_follows_the_cycle_counter(io, counter, control, bit, cpl, lines):
    mem = NativeMemory()
    assert mem.io is None and mem.raster is None
    mem[control] = 0x1B
    mem.raster_model(counter, control, bit, cpl, lines)
    assert mem.raster == (counter, control, bit, cpl, lines)
    mpu = MPU(memory=mem)
    for cycles in (0, cpl * 5, cpl * 300 + 7, cpl * lines * 3 + cpl * 260):
        mpu.processorCycles = cycles
        line = cycles // cpl % lines
        mem.io = io
        assert mem.io == io
        assert mem[counter] == line & 0xFF and mem[counter + 1] == 0
        assert mem[control] == 0x1B & ~(1 << bit) | (line >> 8) << bit
        mem.io = None
        assert mem[counter] == 0 and mem[control] == 0x1B and mem.io is None
    mem.io = io
    mem.raster_model()
    assert mem[counter] == 0 and mem.raster is None


@pytest.mark.parametrize("io", [(0xB000, 0xB800), (0xB000, 0xC001), (0xC000, 0xB000), (5, 6)])
def test_io_takes_a_4k_aligned_range(io):
    with pytest.raises(ValueError, match="4 KiB-aligned"):
        NativeMemory().io = io


@pytest.mark.parametrize(
    "args", [(0xB012,), (0xB012, 0xB011, 8, 63, 312), (0xB012, 0xB011, 7, 0, 312)]
)
def test_raster_model_takes_every_part_or_none(args):
    with pytest.raises(ValueError, match="all of"):
        NativeMemory().raster_model(*args)


def test_raster_wait_loop_exits_natively():
    mem = NativeMemory()
    mem.io = (0xB000, 0xC000)
    mem.raster_model(0xB012, 0xB011, 7, 63, 312)
    mem[0x1000:0x1005] = [0xAD, 0x12, 0xB0, 0xD0, 0xFB]  # LDA $B012; BNE *-3
    mpu = MPU(memory=mem, pc=0x1000)
    assert mpu.run_until(stop_pcs=[0x1005], max_cycles=10**6) == "pc"
    assert mpu.processorCycles // 63 % 312 == 0 and mpu.processorCycles > 0


def test_differential_harness_smoke():
    for seed in range(6):
        assert difftest.run_program(seed, 20_000, seed % 2 == 0) is None


def test_differential_harness_detects_a_divergence(monkeypatch):
    """Sensitivity: a reference raster one line late must show up as a divergence."""
    raster = difftest._Side._raster

    def late(self, addr):
        self.mpu.processorCycles -= difftest.CPL
        try:
            return raster(self, addr)
        finally:
            self.mpu.processorCycles += difftest.CPL

    poll = bytes(
        [0xAD, 0x12, 0x70, 0x8D, 0x00, 0x03, 0x4C, 0x00, 0x08]
    )  # LDA $7012; STA $0300; JMP
    ram = bytearray(0x10000)
    ram[0x0800 : 0x0800 + len(poll)] = poll
    monkeypatch.setattr(
        difftest.Program, "make", classmethod(lambda cls, seed, log: cls(seed, bytes(ram), {}, log))
    )
    assert difftest.run_program(0, 1_000, False) is None
    monkeypatch.setattr(difftest._Side, "_raster", late)
    assert difftest.run_program(0, 1_000, False) is not None


def test_difftest_cli(capsys):
    assert difftest.main(["--programs", "2", "--steps", "2000", "--jobs", "1"]) == 0
    assert "0 diverged" in capsys.readouterr().err


@pytest.mark.parametrize("seed", range(6))
def test_run_until_irq_period_matches_stepped_irqs(seed):
    data = bytearray(random.Random(seed).randbytes(0x10000))
    data[0xFFFE], data[0xFFFF] = 0x00, 0x30
    data[0x3000:0x3004] = bytes((0xE6, 0x02, 0x58, 0x40))  # INC $02; CLI; RTI
    (ref, _rmem), (nat, nmem) = _pair(data)
    period, total = 997, 60_000
    ref.pc = nat.pc = 0x3002
    due = period
    while ref.processorCycles < total:
        ref.step()
        if ref.processorCycles >= due:
            ref.irq()
            due += period
    for end in (total // 2, total):
        nat.run_until(
            max_cycles=end - nat.processorCycles - 1, irq_period=period, stop_on_jam=False
        )
    assert _state(ref) == _state(nat) and nat.irq_due == due
    assert bytes(_rmem) == bytes(nmem)
    nat.irq_due = None
    assert nat.irq_due is None
    with pytest.raises(ValueError):
        nat.run_until(max_cycles=10, irq_period=0)


def _trace_program():
    mem = NativeMemory()
    mem[0x1000:0x1008] = [
        0xA2,
        0x03,
        0xCA,
        0xD0,
        0xFD,
        0x20,
        0x00,
        0x20,
    ]  # LDX #3; DEX; BNE; JSR $2000
    mem[0x2000] = 0x60
    mem[0x1008] = 0x60
    return MPU(memory=mem)


def test_run_to_rts_traced_matches_step_loop():
    mpu, ref = _trace_program(), _trace_program()
    tr = mpu.run_to_rts_traced(0x1000, 0, 1000, regs=True)
    ref.sp -= 2
    ref.pc, ref.a = 0x1000, 0
    rows = []
    while ref.sp < 0xFF:
        pc, cyc = ref.pc, ref.processorCycles
        ref.step()
        rows.append((pc, cyc, ref.a, ref.x, ref.y, ref.sp, ref.p))
    assert len(tr) == len(rows) and len(tr) > 8
    got = list(zip(tr.pc, tr.cycles, tr.a, tr.x, tr.y, tr.sp, tr.p))
    assert got == rows
    assert _trace_program().run_to_rts_traced(0x1000, 0, 1000).a is None


def test_run_until_trace():
    mpu = _trace_program()
    mpu.pc = 0x1000
    reason, tr = mpu.run_until(stop_pcs=[0x2000], trace=True)
    assert reason == "pc" and tr.pc[0] == 0x1000 and tr.pc[-1] == 0x1005
    assert tr.cycles[0] == 0 and tr.x is None
    assert mpu.run_until(max_cycles=5) in ("cycles", "pc", "jam", "sp")
    _, tr = mpu.run_until(max_cycles=0, regs=True)
    assert len(tr) == 1 and len(tr.sp) == 1


def test_steps_matches_trace_rows():
    mem = NativeMemory()
    mem[0x1000:0x1008] = [0xEE, 0x00, 0xC0, 0xEE, 0x00, 0xC0, 0x4C, 0x00]  # INC $C000 x2; JMP
    mem[0x1008] = 0x10
    mpu = MPU(memory=mem, pc=0x1000)
    assert mpu.steps == 0
    seen = []
    mem.observe_data_access(on_write=lambda a, v: seen.append((mpu.steps, v)))
    _, tr = mpu.run_until(max_cycles=40, trace=True)
    assert seen and all(tr.pc[i] in (0x1000, 0x1003) for i, _ in seen)
    assert mpu.steps == len(tr)
    mpu.reset()
    assert mpu.steps == 0


def test_observe_stack_and_last_load_none():
    mem = NativeMemory()
    mem[0x1000:0x1006] = [0x48, 0x68, 0x08, 0x28, 0x20, 0x00]  # PHA PLA PHP PLP JSR $20xx
    mem[0x1006] = 0x20
    mem[0x2000] = 0x60
    assert mem.last_load is None
    got = []
    mem.observe_data_access(lambda a: got.append(("r", a)), lambda a, v: got.append(("w", a)))
    mpu = MPU(memory=mem, pc=0x1000)
    for _ in range(6):
        mpu.step()
    assert got == [] and mem.last_load is None
    mem.observe_data_access(
        lambda a: got.append(("r", a)), lambda a, v: got.append(("w", a)), stack=True
    )
    mpu.pc = 0x1000
    for _ in range(6):
        mpu.step()  # JSR/RTS frames are not PHA/PHP/PLA/PLP accesses
    assert got == [("w", 0x1FF), ("r", 0x1FF), ("w", 0x1FF), ("r", 0x1FF)]
    mem[0x1000:0x1003] = [0xAD, 0x00, 0x00]  # LDA $0000
    mpu.pc = 0x1000
    mpu.step()
    assert mem.last_load == 0


def test_shared_memory_aliases_buffer():
    ram = bytearray(0x10000)
    ram[0x1000:0x1003] = [0xE6, 0x10, 0x60]  # INC $10; RTS
    mem = NativeMemory(ram, share=True)
    mpu = MPU(memory=mem)
    mpu.run_to_rts(0x1000, 0, 100)
    assert ram[0x10] == 1 and mem[0x10] == 1
    ram[0x10] = 7  # host writes show through
    assert mem[0x10] == 7
    for bad in (bytearray(10), bytes(0x10000)):
        with pytest.raises(ValueError):
            NativeMemory(bad, share=True)
    with pytest.raises(ValueError):
        NativeMemory(share=True)
    assert bytes(NativeMemory(ram)) == bytes(ram) and NativeMemory(ram) is not mem


_PROBE_ORG = 0x0800
_PROBES = sorted(
    {0x0000, 0x0001, 0x003F, 0x0040, 0x00FF, 0x0100, 0x01FF, 0xB3FF, 0xB400, 0xB418, 0xB419}
    | {0xBFFF, 0xE000, 0xE03F, 0xE040, 0xFFEF, 0xFFF0, 0xFFFF}
    | set(random.Random(7).sample(range(0x2000, 0xB000), 64))
)


def _probe_mpu():
    """An MPU that loads then stores each probe address once, in order."""
    mem = NativeMemory()
    prog = [b for a in _PROBES for b in (0xAD, a & 0xFF, a >> 8, 0x8D, a & 0xFF, a >> 8)]
    mem[_PROBE_ORG : _PROBE_ORG + len(prog)] = prog
    return MPU(memory=mem, pc=_PROBE_ORG), len(_PROBES)


def _probe(mpu, steps):
    got = []
    mpu.memory.observe_data_access(
        lambda a: got.append(("r", a)), lambda a, v: got.append(("w", a)), **mpu.filters
    )
    mpu.pc = _PROBE_ORG
    for _ in range(2 * steps):
        mpu.step()
    return got


def _flat(spec):
    if isinstance(spec, range):
        return {a & 0xFFFF for a in spec}
    return {a & 0xFFFF for item in spec for a in (item if isinstance(item, range) else (item,))}


@pytest.mark.parametrize(
    "spec",
    [
        range(0xE000, 0x10000),
        range(0, 0x10000),
        range(0xB400, 0xB419),
        range(0xFFF0, 0x10010),
        range(-0x10, 0x10),
        range(0x10, 0x10),
        range(0x40, 0x0),
        range(0, 0x30000),
        range(0x0, 0x10000, 0x40),
        range(0xE040, 0xE000, -1),
        [0xB418, 0x10001, -1],
        [range(0xB400, 0xB419), 0x0040, range(0x0, 0x100, 0xFF)],
        (),
    ],
    ids=repr,
)
def test_observe_data_access_ranges_match_address_lists(spec):
    mpu, steps = _probe_mpu()
    want = _flat(spec)
    for filters in ({"reads": spec, "writes": spec}, {"reads": list(want), "writes": want}):
        mpu.filters = filters
        got = _probe(mpu, steps)
        assert got == [(k, a) for a in _PROBES if a in want for k in "rw"]


def test_observe_data_access_rearm_and_clear_cycles():
    mpu, steps = _probe_mpu()
    cycles = [
        {"reads": range(0xB400, 0xB419), "writes": [0xE000]},
        {"reads": [0x0040], "writes": range(0xFFF0, 0x10000)},
        {},
        {"reads": range(0xE000, 0xE001)},
    ]
    for _ in range(3):
        for filters in cycles:
            mpu.filters = filters
            reads, writes = (_flat(filters.get(k, range(0x10000))) for k in ("reads", "writes"))
            got = _probe(mpu, steps)
            assert got == [
                (k, a) for a in _PROBES for k, s in (("r", reads), ("w", writes)) if a in s
            ]
            mpu.memory.observe_data_access()
            mpu.pc = _PROBE_ORG
            before = list(got)
            for _ in range(2 * steps):
                mpu.step()
            assert got == before


def test_observe_data_access_one_sided_and_stack_cleared():
    mem = NativeMemory()
    mem[0x1000:0x1006] = [0x48, 0x68, 0x8D, 0x00, 0xB4, 0x60]  # PHA; PLA; STA $B400
    got = []

    def run(**kw):
        mem.observe_data_access(**kw)
        mpu = MPU(memory=mem, pc=0x1000)
        for _ in range(3):
            mpu.step()

    def on_write(a, _v):
        got.append(("w", a))

    run(on_write=on_write, reads=[0x01FF, 0xB400], writes=[0x01FF, 0xB400], stack=True)
    assert got == [("w", 0x01FF), ("w", 0xB400)]
    got.clear()
    run(on_write=on_write, reads=[0x01FF, 0xB400], writes=[0x01FF, 0xB400])
    assert got == [("w", 0xB400)]
    got.clear()
    run(on_read=lambda a: got.append(("r", a)), writes=[0xB400], stack=True)
    assert got == [("r", 0x01FF)]


def test_observe_data_access_cost_is_independent_of_the_address_space():
    """Arming and clearing cost about as much as a one-address subscription, not a 64K sweep."""
    mem, cb = NativeMemory(), lambda *a: None

    def best(fn):
        return min(timeit.repeat(fn, number=50, repeat=7))

    unit = best(lambda: mem.subscribe_to_read((0xB012,), cb))
    for fn in (
        lambda: mem.observe_data_access(None, None),
        lambda: mem.observe_data_access(on_write=cb),
        lambda: mem.observe_data_access(on_write=cb, writes=range(0xE000, 0x10000)),
        lambda: mem.observe_data_access(cb, cb, reads=range(0x10000), writes=[0xB418]),
    ):
        assert best(fn) < 50 * unit


def _access_program():
    """LDA $2005,X ; STA $2105,X ; LDA ($10),Y ; RTS with the pointer at $2300."""
    mem = NativeMemory()
    mem[0x1000:0x1009] = [0xBD, 0x05, 0x20, 0x9D, 0x05, 0x21, 0xB1, 0x10, 0x60]
    mem[0x10:0x12] = [0x00, 0x23]
    mem[0x2005], mem[0x2003], mem[0x2300] = 9, 4, 6
    return MPU(memory=mem)


def test_run_to_rts_accesses_logs_every_data_access():
    mpu = _access_program()
    seen = []
    mpu.memory.observe_data_access(on_read=seen.append)
    trace, log = mpu.run_to_rts_accesses(0x1000, 0, 1000)
    assert list(trace.pc) == [0x1000, 0x1003, 0x1006, 0x1008]
    assert [(k >> 17, k >> 16 & 1, k & 0xFFFF) for k in log] == [
        (0x1000, 0, 0x2005),
        (0x1003, 1, 0x2105),
        (0x1006, 0, 0x10),
        (0x1006, 0, 0x11),
        (0x1006, 0, 0x2300),
    ]
    assert seen == [0x2005, 0x10, 0x11, 0x2300] and mpu.memory[0x2105] == 9


def test_remap_redirects_its_instructions():
    mpu = _access_program()
    tables = {pc: np.full(0x10000, -1, np.int32) for pc in (0x1000, 0x1003, 0x1006)}
    tables[0x1000][0x2005] = 0x2003
    tables[0x1003][0x2105] = -2
    tables[0x1006][[0x10, 0x11, 0x2300]] = -2
    remap = Remap(tables, [0xB1])
    _, log = mpu.run_to_rts_accesses(0x1000, 0, 1000, remap)
    assert len(log) == 5 and mpu.memory[0x2105] == 0 and mpu.a == 0
    mpu.memory[0x2300] = 0
    mpu.run_to_rts_accesses(0x1000, 0, 1000, Remap({0x1000: tables[0x1000]}))
    assert mpu.memory[0x2105] == 4
    seen = []
    mpu.memory.observe_data_access(on_read=seen.append)
    mpu.memory[0x2300] = 6
    mpu.run_to_rts(0x1000, 0, 1000, remap)
    assert seen == [0x2003, 0x10, 0x11]
    with pytest.raises(ValueError):
        Remap({0x1000: np.full(5, -1, np.int32)})
    with pytest.raises(ValueError):
        Remap({0x1000: np.full(0x10000, -3, np.int32)})


def test_remap_keeps_zpx_pointer_bytes_indexed_by_x():
    """``LDA ($10,X)`` with X = 4 reads its pointer from $14/$15 as is; $10 is redirected."""
    mem = NativeMemory()
    mem[0x1000:0x1005] = [0xA2, 0x04, 0xA1, 0x10, 0x60]
    mem[0x14:0x16] = mem[0x2014:0x2016] = [0x10, 0x00]
    mem[0x10], mem[0x2010] = 9, 7
    table = np.full(0x10000, -1, np.int32)
    table[:0x100] = np.arange(0x2000, 0x2100)
    mpu = MPU(memory=mem)
    mpu.run_to_rts(0x1000, 0, 100, remap=Remap({0x1002: table}, [0xA1]))
    assert mpu.a == 7


def test_run_to_rts_accesses_bases():
    """Indexed accesses are based on their operand, ``(zp),Y`` on the pointer word its
    loads read (redirected ones included), everything else on the address itself."""
    mpu = _access_program()
    mpu.memory[0x2008] = 1
    mpu.x, mpu.y = 3, 5
    _, log, bases = mpu.run_to_rts_accesses(0x1000, 0, 1000, bases=True)
    assert [k & 0xFFFF for k in log] == [0x2008, 0x2108, 0x10, 0x11, 0x2305]
    assert list(bases) == [0x2005, 0x2105, 0x10, 0x11, 0x2300]
    table = np.full(0x10000, -1, np.int32)
    table[0x11] = 0x2003
    mpu.x = mpu.y = 0
    _, log, bases = mpu.run_to_rts_accesses(0x1000, 0, 1000, Remap({0x1006: table}), True)
    assert list(bases) == [0x2005, 0x2105, 0x10, 0x11, 0x0400]
    assert len(mpu.run_to_rts_accesses(0x1000, 0, 1000)) == 2


def test_digest_of_spans():
    mem = NativeMemory()
    whole, parts = mem.digest(), mem.digest([range(0, 0x100), range(0x200, 0x10000)])
    assert len(whole) == 16 and whole != parts
    mem[0x150] = 1
    assert mem.digest([range(0, 0x100), range(0x200, 0x10000)]) == parts
    assert mem.digest() != whole and mem.digest(range(0x150, 0x151)) != mem.digest([0x151])


def _counter():
    """INC $10 ; LDA $10 ; CMP #3 ; BNE +4 ; LDA #0 ; STA $10 ; RTS: $10 counts 0, 1, 2."""
    mem = NativeMemory()
    mem[0x1000:0x100D] = [0xE6, 0x10, 0xA5, 0x10, 0xC9, 0x03, 0xD0, 0x04]
    mem[0x1008:0x100D] = [0xA9, 0x00, 0x85, 0x10, 0x60]
    return MPU(memory=mem)


def _orbit_by_calls(mpu, limit, keep, volatile=()):
    """The orbit of $1000 by single calls of run_to_rts_accesses and digest."""
    seen, accesses, edges, end = set(), set(), set(), "open"
    for k in range(limit + 1):
        state = mpu.memory.digest(keep)
        if state in seen:
            end = "closed"
            break
        seen.add(state)
        if k == limit:
            break
        trace, log = mpu.run_to_rts_accesses(0x1000, 0, 1000)
        accesses.update(log)
        edges.update(a << 16 | b for a, b in zip(trace.pc[:-1], trace.pc[1:]))
        if any(not k >> 16 & 1 and (k & 0xFFFF) in volatile for k in log):
            end = "volatile"
            break
    return end, len(seen), sorted(accesses), sorted(edges)


# The stack bytes the first call's return address takes are a state of the whole RAM.
@pytest.mark.parametrize(
    "keep,limit,ends",
    [
        (None, 2, ("open", 3)),
        (None, 3, ("open", 4)),
        (None, 100, ("closed", 4)),
        ([range(0, 0x100)], 2, ("open", 3)),
        ([range(0, 0x100)], 3, ("closed", 3)),
        ([range(0x11, 0x10000)], 100, ("closed", 2)),
    ],
)
def test_orbit_is_its_calls_until_a_state_repeats(keep, limit, ends):
    want = _orbit_by_calls(_counter(), limit, range(0x10000) if keep is None else keep)
    end, states, accesses, edges = _counter().orbit(0x1000, 0, 1000, limit, keep)
    assert (end, states, list(accesses), list(edges)) == want
    assert (end, states) == ends


def test_orbit_ends_at_a_volatile_load_or_a_jam():
    want = _orbit_by_calls(_counter(), 100, range(0x10000), volatile={0x10})
    got = _counter().orbit(0x1000, 0, 1000, 100, volatile=[range(0x10, 0x11)])
    assert got[0] == "volatile" and (got[0], got[1], list(got[2]), list(got[3])) == want
    mpu = _counter()
    mpu.memory[0x1000] = 0x02
    assert mpu.orbit(0x1000, 0, 1000, 100)[:2] == ("jam", 1)


def test_orbit_runs_under_a_remap():
    mpu = _counter()
    table = np.full(0x10000, -1, np.int32)
    table[0x10] = -2
    end, states, accesses, _ = mpu.orbit(0x1000, 0, 1000, 100, remap=Remap({0x1000: table}))
    assert (end, states, mpu.memory[0x10]) == ("closed", 2, 0)
    assert 0x1000 << 17 | 1 << 16 | 0x10 in list(accesses)


def _overrun_program():
    """A loop of LDA $2000,X ; STA $2100,X ; INC $2200,X ; LDA ($10),Y ; STA $2300,X ; INY over
    X = 0..15, then RTS: reads, writes, a read-modify-write and an indirect read."""
    mem = NativeMemory()
    code = [0xA2, 0x00, 0xBD, 0x00, 0x20, 0x9D, 0x00, 0x21, 0xFE, 0x00, 0x22, 0xB1, 0x10]
    code += [0x9D, 0x00, 0x23, 0xC8, 0xE8, 0xE0, 0x10, 0xD0, 0xEC, 0x60]
    mem[0x1000 : 0x1000 + len(code)] = code
    rng = np.random.default_rng(5)
    mem[0x2000:0x2400] = rng.integers(0, 256, 0x400).tolist()
    mem[0x3000:0x3100] = rng.integers(0, 256, 0x100).tolist()
    mem[0x10:0x12] = [0x80, 0x20]
    tables = {}
    for pc in (0x1002, 0x1005, 0x1008, 0x100B):
        t = np.full(0x10000, -1, np.int32)
        at = np.arange(0x2000, 0x2400)
        t[at] = rng.choice([-1, -2, 0x3000, 0x30FF], at.size)
        t[[0x10, 0x11]] = -2
        tables[pc] = t
    return mem, tables


def _overrun_model(mpu, tables, pointer_opcodes):
    """The per-access callbacks the remap replaces (gravity-inversion's sidtrace overrun
    model): an access by a table's instruction to an address whose entry is not -1 reads 0
    (-2) or the byte at the entry and writes nothing; a pointer opcode's page-zero pointer
    bytes are accessed as they are."""
    mem = mpu.memory
    ram = memoryview(mem)
    watched = sorted(set().union(*(np.flatnonzero(v != -1).tolist() for v in tables.values())))

    def outside(addr):
        pc = mpu.pc
        src = tables.get(pc)
        if src is None or src[addr] == -1:
            return None
        if ram[pc] in pointer_opcodes and addr in pointer_bytes(ram, pc, mpu.x):
            return None
        return int(src[addr])

    def read(addr):
        src = outside(addr)
        return None if src is None else 0 if src == -2 else ram[src]

    mem.subscribe_to_read(watched, read)
    mem.subscribe_to_write(watched, lambda a, v: None if outside(a) is None else ram[a])


def _remap_state(mpu):
    return bytes(mpu.memory), (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.pc, mpu.processorCycles)


@pytest.mark.parametrize(
    "driver",
    [
        lambda mpu, remap: mpu.run_to_rts(0x1000, 0, 100_000, remap=remap),
        lambda mpu, remap: mpu.run_to_rts_until(0x1000, 0, [0x1016], 100_000, remap=remap),
        lambda mpu, remap: mpu.run_to_rts_accesses(0x1000, 0, 100_000, remap),
        lambda mpu, remap: mpu.run_until(sp_above=0xFE, max_cycles=100_000, remap=remap),
    ],
)
def test_driver_remap_is_the_overrun_model(driver):
    pointer = (0xB1,)
    mem, tables = _overrun_program()
    ref = MPU(memory=NativeMemory(bytes(mem)))
    nat = MPU(memory=mem)
    for mpu in (ref, nat):
        mpu.sp, mpu.pc = 0xFD, 0x1000
        mpu.memory[0x1FE], mpu.memory[0x1FF] = 0xFF, 0x0F
    _overrun_model(ref, tables, pointer)
    want = driver(ref, None)
    got = driver(nat, Remap(tables, pointer))
    if isinstance(want, tuple):
        assert list(want[0].pc) == list(got[0].pc)
    else:
        assert want == got
    assert _remap_state(nat) == _remap_state(ref)
    plain = MPU(memory=NativeMemory(bytes(_overrun_program()[0])))
    plain.sp, plain.pc = 0xFD, 0x1000
    plain.memory[0x1FE], plain.memory[0x1FF] = 0xFF, 0x0F
    driver(plain, None)
    assert _remap_state(plain) != _remap_state(nat)
