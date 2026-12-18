"""Several CPUs on one timeline: catch-up sync is exact against lockstep, and a system saves
and loads (docs/multicpu.md)."""

import random

import pytest

from jennings import machine as M
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from jennings.system import System

from helpers import machine_state

ORG, PORT, IRQ_AT = 0x1000, 0xDD00, 0x2000
PAL, DRIVE = 985_248, 1_000_000
OPS = (
    "LDA $DD00",
    "STA $DD00",
    "EOR #${:02X}",
    "ADC #${:02X}",
    "STA ${:02X}",
    "LDX ${:02X}",
    "INX",
    "STX $DD00",
    "NOP",
    "ROL A",
    "CMP $DD00",
    "INC $DD00",
    "BIT $DD00",
)


def program(rng, n=24):
    """A loop of ``n`` random instructions on the port, ending in ``JMP`` to its start."""
    body = [rng.choice(OPS).format(rng.randrange(0x10, 0x100)) for _ in range(n)]
    return "start: " + "\n".join(body) + "\nJMP start"


def mpu_with(src, irq=False):
    asm = Assembler(MPU())
    mem = NativeMemory()
    code, _ = asm.assemble_program(src, ORG)
    mem[ORG : ORG + len(code)] = code
    handler, _ = asm.assemble_program("INC $70\nLDA #0\nSTA $DD00\nRTI", IRQ_AT)
    mem[IRQ_AT : IRQ_AT + len(handler)] = handler
    mem[0xFFFE], mem[0xFFFF] = IRQ_AT & 0xFF, IRQ_AT >> 8
    mpu = MPU(memory=mem, pc=ORG)
    if irq:
        mpu.p &= ~0x04
    return mpu


def build(srcs, quantum, irq_line=None):
    cores = []
    for i, (src, hz) in enumerate(zip(srcs, (PAL, DRIVE, 1_022_727))):
        line = irq_line if i == 0 else None
        mpu = mpu_with(src, irq=line is not None)
        cores.append((mpu, hz, M.Machine([M.Port(PORT, irq_line=line)], period=10**9)))
    return System(cores, quantum)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n", [2, 3])
def test_catch_up_matches_lockstep(seed, n):
    rng = random.Random(seed)
    srcs = [program(rng) for _ in range(n)]
    irq_line = 3 if seed % 2 else None
    runs = []
    for quantum in (1, 97, 20_000):
        system = build(srcs, quantum, irq_line)
        system.run(4000)
        runs.append([machine_state(m) for m in system.mpus] + [system.low])
    assert runs[0] == runs[1] == runs[2]


def test_a_lagger_never_runs_past_the_leader():
    system = build(["start: NOP\nJMP start", "start: NOP\nJMP start"], 1000)
    system.run(5000)
    lead, lag = system.mpus[0], system.mpus[1]
    lead_t = lead.processorCycles * (system.ticks_per_second // PAL)
    lag_t = lag.processorCycles * (system.ticks_per_second // DRIVE)
    assert lag_t >= lead_t - 2 * system.ticks_per_second // DRIVE
    assert system.ticks_per_second == 30_789_000_000


def test_lines_are_wired_and():
    system = build(["LDA #$01\nSTA $DD00\nl: JMP l", "LDA #$02\nSTA $DD00\nl: JMP l"], 100)
    system.run(1000)
    assert system.low == 0x03
    lead, lag = system.mpus[0], system.mpus[1]
    lead.pc = lag.pc = ORG
    lead.memory[ORG + 1] = 0
    system.run(1000)
    assert system.low == 0x02


def test_save_and_load_replay_exactly():
    rng = random.Random(7)
    srcs = [program(rng), program(rng)]
    system = build(srcs, 500, irq_line=5)
    system.run(3000)
    saved = system.save()
    system.run(5000)
    after = [machine_state(m) for m in system.mpus]
    system.run(100)
    system.load(saved)
    system.run(5000)
    assert [machine_state(m) for m in system.mpus] == after
    with pytest.raises(ValueError):
        system.load(saved[:-3])
    with pytest.raises(ValueError):
        system.load(b"\x09" + saved[1:])


def test_construction_checks():
    mpu = mpu_with("NOP")
    for cores, quantum in (([], 1), ([(mpu, PAL)], 0), ([(mpu, 0)], 1)):
        with pytest.raises(ValueError):
            System(cores, quantum)
    watched = mpu_with("NOP")
    watched.memory.subscribe_to_read([0x10], lambda a: 0)
    system = System([(watched, PAL)], 10)
    with pytest.raises(ValueError):
        system.run(10)


def test_wires_refuse_use_after_their_system():
    port = M.Port(PORT)
    machine = M.Machine([port], period=10**9)
    run = machine.start()
    system = System([(mpu_with("STA $DD00\nl: JMP l"), PAL, run)], 10)
    system.run(20)
    del system
    mpu = mpu_with("LDA $DD00\nl: JMP l")
    assert mpu.run_until(max_cycles=20, machine=run) == "cycles" and mpu.a == 0xFF
