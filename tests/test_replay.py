"""Checkpoints and deterministic replay (docs/replay.md)."""

import pytest

from jennings import machine as M
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU, StopInfo
from jennings.memory import NativeMemory
from jennings.replay import Recorder

ORG, IRQ_AT, TIMER = 0x1000, 0x2000, 0xD000
PROG = """
    CLI
loop: INC $50
    LDA $50
    AND #$07
    BNE skip
    STX $60
    INX
skip: JMP loop
"""
HANDLER = """
    PHA
    LDA $D000
    LDA #$C8
    STA $D000
    INC $51
    PLA
    RTI
"""


def cpu():
    asm = Assembler(MPU())
    mem = NativeMemory()
    for at, src in ((ORG, PROG), (IRQ_AT, HANDLER)):
        code, _ = asm.assemble_program(src, at)
        mem[at : at + len(code)] = code
    mem[0xFFFE], mem[0xFFFF] = IRQ_AT & 0xFF, IRQ_AT >> 8
    return MPU(memory=mem, pc=ORG)


def timer():
    return M.Machine([M.Timer(TIMER, 300)], period=10**9)


def state(mpu):
    return (mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p, mpu.processorCycles, mpu.steps), bytes(
        mpu.memory[0:0x10000]
    )


def test_a_snapshot_restores_registers_lines_irq_cadence_and_memory():
    mpu = cpu()
    mpu.set_irq(True, 3)
    mpu.irq_due = 1234
    mpu.run_until(max_cycles=500, irq_period=700)
    snap, before = mpu.snapshot(), state(mpu)
    mpu.set_irq(False, 3)
    mpu.run_until(max_cycles=5000, irq_period=700)
    mpu.memory[0x50] ^= 0xFF
    mpu.restore(snap)
    assert state(mpu) == before and mpu.irq_sources == 8 and mpu.irq_due == snap_due(snap)
    with pytest.raises(ValueError):
        mpu.restore(snap[:20])


def snap_due(snap):
    other = cpu()
    other.restore(snap)
    return other.irq_due


def test_chunked_runs_match_one_run_with_a_periodic_irq():
    one, rec = cpu(), Recorder(cpu(), interval=997, irq_period=1500)
    one.run_until(max_cycles=50_000, irq_period=1500)
    assert rec.run(max_cycles=50_000) == "cycles"
    assert state(rec.mpu) == state(one) and len(rec.checkpoints) > 40


def test_chunked_runs_match_one_run_with_devices():
    one = cpu()
    run = timer().native().start()
    one.run_until(max_cycles=20_000, machine=run)
    rec = Recorder(cpu(), timer(), interval=613)
    rec.run(max_cycles=20_000)
    assert state(rec.mpu) == state(one) and rec.mpu.memory[0x51] > 50
    assert rec.machine.save() == run.save() and run.entered


@pytest.mark.parametrize("machine", [None, timer])
def test_seek_and_step_back_replay_exactly(machine):
    ref = cpu()
    ref_machine = None if machine is None else machine().native().start()
    at = {}
    for n in (1, 500, 1234, 2500):
        ref.run_until(max_steps=n - ref.steps, machine=ref_machine)
        at[n] = state(ref)
    rec = Recorder(cpu(), None if machine is None else machine(), interval=1000)
    rec.run(max_steps=3000)
    for n in (2500, 1234, 1):
        rec.seek(n)
        assert state(rec.mpu) == at[n] and rec.steps == n
    rec.run(max_steps=1233)
    rec.step_back(1233 - 499)
    assert state(rec.mpu) == at[500]


def test_last_write_runs_back_to_the_writer():
    rec = Recorder(cpu(), interval=500)
    rec.run(max_cycles=20_000)
    x = rec.mpu.memory[0x60]
    found = rec.last_write(0x60)
    assert isinstance(found, StopInfo) and found.reason == "write" and found.addr == 0x60
    assert rec.mpu.memory[0x60] == x == found.value
    assert rec.mpu.memory[rec.mpu.pc] == 0xE8
    again = rec.last_write(0x60)
    assert again.cycle < found.cycle and again.value == x - 1


def test_last_write_without_one_stays_put():
    rec = Recorder(cpu(), interval=500)
    rec.run(max_cycles=3000)
    here = state(rec.mpu)
    assert rec.last_write(0x9000) is None and state(rec.mpu) == here


def test_keep_bounds_checkpoints_and_seek_refuses_before_them():
    rec = Recorder(cpu(), interval=100, keep=3)
    rec.run(max_cycles=2000)
    assert len(rec.checkpoints) == 3
    with pytest.raises(ValueError):
        rec.seek(0)
    for kw in ({"interval": 0}, {"keep": 0}):
        with pytest.raises(ValueError):
            Recorder(cpu(), **kw)


def test_a_run_stops_for_its_own_reasons_and_checkpoints_on_the_way():
    rec = Recorder(cpu(), interval=100)
    assert rec.run(max_steps=1000) == "steps" and rec.steps == 1000
    assert rec.checkpoints[-1].cycles <= rec.mpu.processorCycles
    rec.mpu.memory[0x3000] = 0x02
    rec.mpu.pc = 0x3000
    assert rec.run() == "jam"
    assert rec.checkpoint() is rec.checkpoints[-1]


def test_a_machine_run_saves_loads_and_checks_its_layout():
    run = timer().native().start()
    assert not run.entered
    mpu = cpu()
    mpu.run_until(max_cycles=1000, machine=run)
    saved = run.save()
    mpu.run_until(max_cycles=1000, machine=run)
    assert run.save() != saved
    run.load(saved)
    assert run.save() == saved
    with pytest.raises(ValueError):
        run.load(saved[:-1])
