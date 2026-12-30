"""``processorCycles`` against py65: branches taken and not, within and across a page, indexed
reads with and without a page cross, interrupts, and the running count over a program."""

import numpy as np
import pytest

from deity_informant_6502.isa import OPCODES
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory

py65 = pytest.importorskip("py65.devices.mpu6502")

BRANCHES = {0x10: (0x80, 0), 0x30: (0x80, 1), 0x50: (0x40, 0), 0x70: (0x40, 1)}
BRANCHES |= {0x90: (0x01, 0), 0xB0: (0x01, 1), 0xD0: (0x02, 0), 0xF0: (0x02, 1)}
#: Opcodes py65 charges differently from the NMOS 6510 (test_mpu6502).
PY65_CYCLE_DEFECT = {0xCE: 3}


def pair(mem):
    """py65's MPU and jennings' on copies of ``mem``."""
    return py65.MPU(memory=bytearray(mem)), MPU(memory=NativeMemory(bytes(mem)))


def cycles_of(mpu, pc, p=0x20, x=0, y=0):
    mpu.pc, mpu.p, mpu.x, mpu.y = pc, p, x, y
    mpu.processorCycles = 0
    mpu.step()
    return mpu.processorCycles, mpu.pc


@pytest.mark.parametrize("op", sorted(BRANCHES))
@pytest.mark.parametrize("taken", [False, True])
@pytest.mark.parametrize("pc,off", [(0x1000, 0x10), (0x10F0, 0x20), (0x1010, 0xE0)])
def test_branch_cycles_match_py65(op, taken, pc, off):
    flag, want = BRANCHES[op]
    p = 0x20 | (flag if taken == bool(want) else 0)
    mem = bytearray(0x10000)
    mem[pc : pc + 2] = (op, off)
    ref, vm = pair(mem)
    got = cycles_of(vm, pc, p)
    assert got == cycles_of(ref, pc, p)
    crossed = ((pc + 2) ^ got[1]) & 0xFF00 != 0
    assert got[0] == (3 + crossed if taken else 2)


def _indexed_reads():
    return [
        op
        for op, (mn, md) in OPCODES.items()
        if md in ("absx", "absy", "indy")
        and mn in ("LDA", "LDX", "LDY", "ADC", "SBC", "AND", "ORA", "EOR", "CMP")
    ]


@pytest.mark.parametrize("op", _indexed_reads())
@pytest.mark.parametrize("cross", [False, True])
def test_indexed_read_cycles_match_py65(op, cross):
    md = OPCODES[op][1]
    mem = bytearray(0x10000)
    base = 0x40F0 if cross else 0x4000
    if md == "indy":
        mem[0x1000:0x1002] = (op, 0x80)
        mem[0x80:0x82] = base.to_bytes(2, "little")
    else:
        mem[0x1000:0x1003] = bytes([op]) + base.to_bytes(2, "little")
    ref, vm = pair(mem)
    got = cycles_of(vm, 0x1000, x=0x20, y=0x20)
    assert got == cycles_of(ref, 0x1000, x=0x20, y=0x20)


def test_interrupt_cycles_match_py65():
    mem = bytearray(0x10000)
    mem[0xFFFA:0x10000] = (0x00, 0x30, 0x00, 0x00, 0x00, 0x20)
    ref, vm = pair(mem)
    for m in (ref, vm):
        m.pc, m.p = 0x1000, 0x20
        m.processorCycles = 0
        m.irq()
        m.nmi()
    assert vm.processorCycles == ref.processorCycles == 14
    assert vm.pc == ref.pc == 0x3000


PROGRAM = """
        LDX #$00
        LDY #$40
outer:  LDA $40F0,X
        STA $4100,Y
        ADC ($80),Y
        INX
        BNE fwd
        DEY
fwd:    CPX #$80
        BCC near
        JMP far
near:   DEY
        BNE outer
        JMP done
far:    INY
        CPY #$C0
        BNE outer
done:   NOP
"""


def test_the_running_count_over_a_program_matches_py65():
    code, labels = Assembler(MPU()).assemble_program(PROGRAM, 0x10E0)
    mem = bytearray(np.random.default_rng(1541).integers(0, 256, 0x10000, dtype=np.uint8))
    mem[0x10E0 : 0x10E0 + len(code)] = code
    ref, vm = pair(mem)
    for m in (ref, vm):
        m.pc, m.sp, m.p = 0x10E0, 0xFF, 0x20
        m.processorCycles = 0
    steps = 0
    while vm.pc != labels["done"] and steps < 20_000:
        rc = PY65_CYCLE_DEFECT.get(ref.memory[ref.pc], 0)
        ref.step()
        vm.step()
        ref.processorCycles += rc
        assert (vm.pc, vm.processorCycles) == (ref.pc, ref.processorCycles)
        steps += 1
    assert vm.pc == labels["done"] and steps > 500
