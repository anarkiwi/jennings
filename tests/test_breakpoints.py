"""Breakpoints: execute addresses, read and write watchpoints with value conditions, steps, and
the stop report (docs/breakpoints.md)."""

import numpy as np
import pytest

from jennings import machine as M
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU, Breakpoints, Remap, StopInfo
from jennings.memory import NativeMemory

ORG = 0x1000
PROG = """
    LDX #1
    LDA $20
    STA $3000,X
    INC $40
    PHA
    PLA
done: JMP done
"""


def cpu(prog=PROG, mem=None):
    asm = Assembler(MPU())
    code, labels = asm.assemble_program(prog, ORG)
    mem = NativeMemory() if mem is None else mem
    mem[ORG : ORG + len(code)] = code
    mem[0x20], mem[0x40] = 0x7F, 5
    mpu = MPU(memory=mem, pc=ORG)
    return mpu, labels


def watching(**kw):
    b = Breakpoints()
    b.watch(**kw)
    return b


def test_a_read_watch_stops_after_the_instruction_with_the_access():
    mpu, _ = cpu()
    b = watching(lo=0x20, read=True)
    assert mpu.run_until(breaks=b, max_cycles=100) == "read"
    assert mpu.pc == 0x1004 and b.hit == (0x1002, 0x20, 0x7F, False, 2 + 2)
    assert mpu.last_stop == StopInfo("read", 0x1002, 0x20, 0x7F, 4)


def test_a_write_watch_over_a_range_with_a_value():
    mpu, _ = cpu()
    b = watching(lo=0x3000, hi=0x3100, write=True, value=0x7F)
    assert mpu.run_until(breaks=b, max_cycles=100) == "write"
    assert mpu.last_stop == StopInfo("write", 0x1004, 0x3001, 0x7F, 2 + 3 + 4)
    assert mpu.memory[0x3001] == 0x7F


@pytest.mark.parametrize(
    "kw, stops",
    [
        ({"value": 0x99}, False),
        ({"value": 0x06}, True),
        ({"value": 0x06, "unequal": True}, False),
        ({"value": 0x00, "mask": 0xF8}, True),
        ({"changed": True}, True),
    ],
)
def test_write_conditions(kw, stops):
    mpu, _ = cpu()
    b = watching(lo=0x40, write=True, **kw)
    assert (mpu.run_until(breaks=b, max_cycles=100) == "write") == stops
    assert (b.hit is not None) == stops


def test_a_changed_watch_skips_a_write_of_the_same_byte():
    mpu, _ = cpu("LDA #5\nSTA $40\nLDA #6\nSTA $40\nloop: JMP loop")
    b = watching(lo=0x40, write=True, changed=True)
    assert mpu.run_until(breaks=b, max_cycles=100) == "write"
    assert mpu.last_stop.pc == 0x1006 and mpu.last_stop.value == 6


def test_stack_accesses_are_watched():
    mpu, _ = cpu()
    mpu.sp = 0xFF
    b = watching(lo=0x1FF, read=True, write=True)
    assert mpu.run_until(breaks=b, max_cycles=100) == "write"
    assert mpu.last_stop[:3] == ("write", 0x1009, 0x1FF)
    assert mpu.run_until(breaks=b, max_cycles=100) == "read"
    assert mpu.last_stop[:3] == ("read", 0x100A, 0x1FF)


def test_an_execute_breakpoint_reports_its_opcode_and_cycle():
    mpu, labels = cpu()
    b = Breakpoints()
    b.execute(labels["done"])
    assert mpu.run_until(breaks=b, max_cycles=100) == "pc"
    info = mpu.last_stop
    assert info.reason == "pc" and info.pc == info.addr == labels["done"]
    assert info.value == 0x4C and info.cycle == mpu.processorCycles


def test_breaks_mix_execute_and_watch():
    mpu, labels = cpu()
    b = Breakpoints([labels["done"]])
    b.watch(0x40, write=True)
    assert mpu.run_until(breaks=b) == "write"
    assert mpu.run_until(breaks=b) == "pc"
    assert b.hit[0] == labels["done"]


def test_steps_stop_after_that_many_instructions():
    mpu, _ = cpu()
    assert mpu.run_until(max_steps=3) == "steps" and mpu.pc == 0x1007
    assert mpu.last_stop == StopInfo("steps", 0x1007, None, None, mpu.processorCycles)
    assert mpu.run_until(max_steps=0) == "steps" and mpu.pc == 0x1007


def test_cycles_stop_reports_no_hit():
    mpu, _ = cpu()
    assert mpu.last_stop is None
    assert mpu.run_until(max_cycles=3, breaks=Breakpoints()) == "cycles"
    assert mpu.last_stop.addr is None and mpu.last_stop.reason == "cycles"


def test_a_hit_is_kept_until_cleared():
    mpu, _ = cpu()
    b = watching(lo=0x20, read=True)
    mpu.run_until(breaks=b, max_cycles=100)
    assert b.hit is not None
    mpu.run_until(breaks=b, max_cycles=10)
    assert b.hit is not None
    b.clear_hit()
    assert b.hit is None


def test_watches_and_validation():
    b = Breakpoints()
    b.watch(0x10, 0x20, read=True, value=3, mask=0x0F, unequal=True)
    b.watch(0x30, write=True, changed=True)
    assert b.watches == [
        (0x10, 0x20, True, False, 3, 0x0F, True, False),
        (0x30, 0x31, False, True, 0, 0, False, True),
    ]
    for kw in ({"lo": 0x10}, {"lo": 0x10, "hi": 0x10, "read": True}):
        with pytest.raises(ValueError):
            b.watch(**kw)
    with pytest.raises(ValueError):
        b.execute_range(5, 4)
    with pytest.raises(ValueError):
        Breakpoints(ranges=[(0, 0x10001)])
    b.execute_range(0x1000, 0x1001)
    b.execute(-1)


def test_watches_run_with_callbacks_and_a_remap():
    mem = NativeMemory()
    seen = []
    mem.subscribe_to_write([0x3001], lambda a, v: seen.append(v) or v)
    mpu, _ = cpu(mem=mem)
    b = watching(lo=0x3001, write=True)
    assert mpu.run_until(breaks=b, max_cycles=100) == "write" and seen == [0x7F]
    mpu, _ = cpu()
    table = np.full(0x10000, -1, np.int32)
    table[0x20] = 0x21
    remap = Remap({0x1002: table})
    mpu.memory[0x21] = 0x33
    b = watching(lo=0x20, read=True)
    assert mpu.run_until(breaks=b, max_cycles=100, remap=remap) == "read"
    assert mpu.last_stop.value == 0x33 and mpu.a == 0x33


def test_watches_see_device_accesses_in_a_machine_run():
    mpu, _ = cpu("LDA #$05\nSTA $D020\nLDA $D020\nloop: JMP loop")
    b = watching(lo=0xD020, read=True, value=0xF5)
    machine = M.Machine([M.Latch(0xD020)], period=1000)
    assert mpu.run_until(breaks=b, max_cycles=100, machine=machine) == "read"
    assert mpu.last_stop[:4] == ("read", 0x1005, 0xD020, 0xF5)


def test_run_to_rts_until_stops_on_watches():
    mpu, _ = cpu("LDA #1\nSTA $50\nRTS")
    assert mpu.run_to_rts_until(ORG, 0, watching(lo=0x50, write=True), 100)
    assert mpu.last_stop.reason == "write"
    assert not mpu.run_to_rts_until(ORG, 0, watching(lo=0x60, write=True), 100)
    assert mpu.last_stop.reason == "sp"
