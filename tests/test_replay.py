"""Checkpoints and deterministic replay (docs/replay.md)."""

import pytest

from jennings import machine as M
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU, StopInfo
from jennings.memory import NativeMemory
from jennings.replay import Checkpoints, MPUMachine, Nondeterministic, Recorder

from helpers import machine_state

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


def test_a_snapshot_restores_registers_lines_irq_cadence_and_memory():
    mpu = cpu()
    mpu.set_irq(True, 3)
    mpu.irq_due = 1234
    mpu.run_until(max_cycles=500, irq_period=700)
    snap, before = mpu.snapshot(), machine_state(mpu)
    mpu.set_irq(False, 3)
    mpu.run_until(max_cycles=5000, irq_period=700)
    mpu.memory[0x50] ^= 0xFF
    mpu.restore(snap)
    assert machine_state(mpu) == before and mpu.irq_sources == 8 and mpu.irq_due == snap_due(snap)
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
    assert machine_state(rec.mpu) == machine_state(one) and len(rec.checkpoints) > 40


def test_chunked_runs_match_one_run_with_devices():
    one = cpu()
    run = timer().native().start()
    one.run_until(max_cycles=20_000, machine=run)
    rec = Recorder(cpu(), timer(), interval=613)
    rec.run(max_cycles=20_000)
    assert machine_state(rec.mpu) == machine_state(one) and rec.mpu.memory[0x51] > 50
    assert rec.machine.save() == run.save() and run.entered


@pytest.mark.parametrize("machine", [None, timer])
def test_seek_and_step_back_replay_exactly(machine):
    ref = cpu()
    ref_machine = None if machine is None else machine().native().start()
    at = {}
    for n in (1, 500, 1234, 2500):
        ref.run_until(max_steps=n - ref.steps, machine=ref_machine)
        at[n] = machine_state(ref)
    rec = Recorder(cpu(), None if machine is None else machine(), interval=1000)
    rec.run(max_steps=3000)
    for n in (2500, 1234, 1):
        rec.seek(n)
        assert machine_state(rec.mpu) == at[n] and rec.steps == n
    rec.run(max_steps=1233)
    rec.step_back(1233 - 499)
    assert machine_state(rec.mpu) == at[500]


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
    here = machine_state(rec.mpu)
    assert rec.last_write(0x9000) is None and machine_state(rec.mpu) == here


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


class Counter:
    """A machine of the snapshot protocol that is not a CPU: instruction ``i`` takes
    ``2 + i % 3`` cycles and adds ``i`` to ``total``; ``noise`` makes runs nondeterministic."""

    noise = 0

    def __init__(self, i=0, cycle=0, total=0):
        self.i, self._cycle, self.total = i, cycle, total

    def clone(self):
        return Counter(self.i, self._cycle, self.total)

    def digest(self):
        return bytes([self.i & 0xFF, self.total & 0xFF, self._cycle & 0xFF])

    @property
    def cycle(self):
        return self._cycle

    def run(self, limit):
        while self._cycle < limit:
            self._cycle += 2 + self.i % 3
            self.total += self.i + Counter.noise
            self.i += 1
        return self._cycle


def boundaries(machine, until):
    """Each instruction boundary of a fresh ``machine`` up to ``until``, with its state."""
    out = [(machine.cycle, machine.digest())]
    while machine.cycle < until:
        machine.run(machine.cycle + 1)
        out.append((machine.cycle, machine.digest()))
    return out


def recorded():
    mpu = cpu()
    return MPUMachine(mpu, timer(), irq_period=None), mpu


def test_checkpoints_are_taken_as_the_machine_runs_and_kept_to_a_bound():
    cps = Checkpoints(Counter(), every=10, keep=4)
    assert cps.run(95) == 95 and cps.cycle == 95
    assert [c.cycle for c in cps.saved] == [59, 72, 83, 95]
    assert all(c.state.cycle == c.cycle for c in cps.saved)
    for every, keep in ((0, None), (5, 0)):
        with pytest.raises(ValueError):
            Checkpoints(Counter(), every=every, keep=keep)


def test_a_seek_replays_to_the_same_state_a_straight_run_reaches():
    straight = boundaries(Counter(), 200)
    cps = Checkpoints(Counter(), every=25)
    cps.run(200)
    for at in (0, 17, 51, 133, 199):
        got = cps.seek(at)
        want = next(b for b in straight if b[0] >= at)
        assert (got, cps.machine.digest()) == want
        assert all(c.cycle <= got for c in cps.saved)
    with pytest.raises(ValueError):
        Checkpoints(Counter(), keep=1).seek(-1)


def test_step_back_undoes_instructions_across_checkpoints():
    straight = boundaries(Counter(), 300)
    cps = Checkpoints(Counter(), every=20)
    end = cps.run(300)
    i = [b[0] for b in straight].index(end)
    for n in (1, 3, 9):
        assert cps.step_back(n) == straight[i - n][0]
        assert cps.machine.digest() == straight[i - n][1]
        i -= n
    with pytest.raises(ValueError):
        cps.step_back(10_000)


def test_last_change_stops_just_after_the_last_instruction_that_changed_the_probe():
    machine, _ = recorded()
    cps = Checkpoints(machine, every=1500, progress=False)
    end = cps.run(9000)
    fresh, mpu = recorded()
    last = None
    seen = mpu.memory[0x60]
    while fresh.cycle < end:
        fresh.run(fresh.cycle + 1)
        if mpu.memory[0x60] != seen:
            seen, last = mpu.memory[0x60], fresh.cycle
    assert last is not None
    got = cps.last_change(lambda m: m.mpu.memory[0x60])
    assert got == last and cps.machine.mpu.memory[0x60] == seen
    assert cps.last_change(lambda m: m.mpu.memory[0x7F]) is None
    assert cps.cycle == got


def test_a_replay_that_differs_from_a_checkpoint_is_reported():
    cps = Checkpoints(Counter(), every=10)
    cps.run(100)
    Counter.noise = 1
    try:
        with pytest.raises(Nondeterministic):
            cps.step_back(20)
    finally:
        Counter.noise = 0


def test_an_mpu_machine_clones_independently_and_runs_to_a_boundary():
    machine, mpu = recorded()
    assert machine.run(500) >= 500 and machine.run(10) == machine.cycle
    copy = machine.clone()
    assert copy.digest() == machine.digest() and copy.cycle == machine.cycle
    machine.run(machine.cycle + 2000)
    assert copy.digest() != machine.digest()
    copy.run(machine.cycle)
    assert copy.digest() == machine.digest()
    assert machine_state(copy.mpu) == machine_state(mpu)
    plain = MPUMachine(cpu())
    assert plain.clone().digest() == plain.digest()


class Parked(Counter):
    """A machine whose plain ``run`` stops mid-instruction, at ``limit`` itself, and whose
    ``run(limit, boundary=True)`` parks at the first boundary at or after it."""

    def clone(self):
        return Parked(self.i, self._cycle, self.total)

    def run(self, limit, boundary=False):  # pylint: disable=arguments-differ
        if boundary:
            return super().run(limit)
        self._cycle = max(self._cycle, limit)
        return self._cycle


def test_a_run_callable_is_used_for_the_machine_and_every_clone():
    straight = boundaries(Counter(), 300)
    cps = Checkpoints(Parked(), every=20, run=lambda m, limit: m.run(limit, boundary=True))
    end = cps.run(300)
    i = [b[0] for b in straight].index(end)
    assert cps.step_back(3) == straight[i - 3][0]
    assert cps.machine.digest() == straight[i - 3][1]
    assert cps.seek(100) == next(b[0] for b in straight if b[0] >= 100)


def test_pin_first_keeps_the_first_checkpoint_and_replays_back_to_it():
    straight = boundaries(Counter(), 300)
    cps = Checkpoints(Counter(), every=20, keep=2, pin_first=True)
    end = cps.run(300)
    assert [c.cycle for c in cps.saved][0] == 0 and len(cps.saved) == 3
    assert cps.start == 0
    origin = cps.first()
    assert origin.cycle == 0 and origin is not cps.saved[0].state
    origin.run(50)
    assert cps.saved[0].state.cycle == 0
    i = [b[0] for b in straight].index(end)
    back = straight[i - 40][0]
    assert back < cps.saved[1].cycle
    assert cps.step_back(40) == back
    assert cps.machine.digest() == straight[i - 40][1]
    assert cps.seek(7) == next(b[0] for b in straight if b[0] >= 7)
    assert cps.start == 0


def test_without_pin_first_keep_drops_the_first_checkpoint():
    cps = Checkpoints(Counter(), every=20, keep=2)
    cps.run(300)
    assert len(cps.saved) == 2 and cps.start > 0
    assert cps.first().cycle == cps.start
    with pytest.raises(ValueError):
        cps.seek(7)


def test_a_checkpoint_at_the_pins_cycle_replaces_it():
    cps = Checkpoints(Counter(), every=20, keep=1, pin_first=True)
    cps.run(100)
    cps.seek(0)
    cps.checkpoint()
    assert [c.cycle for c in cps.saved] == [0]
    cps.run(100)
    assert cps.start == 0 and len(cps.saved) == 2


def test_step_back_replays_each_segment_once_and_keeps_the_target_checkpoint():
    visited = []

    def run(machine, limit):
        if limit == machine.cycle + 1:
            visited.append(machine.i)
        return machine.run(limit)

    cps = Checkpoints(Counter(), every=10, run=run)
    cps.run(100)
    target = cps.saved[1]
    first, end = target.state.i, cps.machine.i
    visited.clear()
    assert cps.step_back(end - first) == target.cycle
    assert cps.machine.digest() == target.digest
    assert cps.saved[-1] is target
    assert sorted(visited) == list(range(first, end))


def test_step_back_checks_an_earlier_segment_before_rewinding():
    cps = Checkpoints(Counter(), every=10)
    end = cps.run(100)
    cp = cps.saved[2]
    cp.state.total += 1
    with pytest.raises(Nondeterministic, match=f"cycle {cps.saved[3].cycle}$"):
        cps.step_back(cps.machine.i)
    assert cps.cycle == end


def test_last_write_includes_the_instruction_ending_a_segment():
    rec = Recorder(cpu())
    rec.run(max_steps=2)
    target = rec.checkpoint()
    rec.run(max_steps=2)
    rec.checkpoint()
    rec.run(max_steps=1)
    assert rec.last_write(0x50).value == 1
    assert rec.steps == target.steps
