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
#: The clocks a core of each position may switch between, as a 1571 does.
SWITCHED = ([PAL, 2 * PAL], [DRIVE, 2 * DRIVE], [1_022_727, 2_045_454])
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


def program(rng, n=24, ops=OPS):
    """A loop of ``n`` random instructions on the port, ending in ``JMP`` to its start."""
    body = [rng.choice(ops).format(rng.randrange(0x10, 0x100)) for _ in range(n)]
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


def build(srcs, quantum, irq_line=None, switched=False, timed=None):
    cores = []
    for i, (src, hz) in enumerate(zip(srcs, (PAL, DRIVE, 1_022_727))):
        line = irq_line if i == 0 else None
        mpu = mpu_with(src, irq=line is not None)
        clocks = SWITCHED[i] if switched else None
        extra = {"jitter": True, "extras": True} if timed is not None else {}
        port = M.Port(PORT, irq_line=line, clocks=clocks, **extra)
        cores.append((mpu, clocks or hz, M.Machine([port], period=10**9)))
    system = System(cores, quantum)
    if timed is not None:
        time(system, timed)
    return system


def time(system, seed):
    """Rise times on some lines, one source's own, mid-cycle access where it falls on a
    tick, and seeded read jitter, all from ``seed``."""
    rng = random.Random(seed)
    cycle = max(2, system.ticks_per_second // DRIVE)
    for line in rng.sample(range(8), 4):
        system.set_rise(line, rng.randrange(1, 3 * cycle))
    system.set_rise(rng.randrange(8), rng.randrange(cycle), source=len(system.mpus) - 1)
    for core in range(len(system.mpus)):
        try:
            system.set_access(core, 1, 2)
        except ValueError:
            pass
        system.set_jitter(core, rng.randrange(cycle), seed=rng.randrange(1 << 32))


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


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("n", [2, 3])
def test_clock_switches_at_random_points_match_lockstep(seed, n):
    """Each core switches between two clocks by writing ``$DD01`` at random points."""
    rng = random.Random(100 + seed)
    ops = OPS + ("STA $DD01", "STX $DD01", "INC $DD01")
    srcs = [program(rng, ops=ops) for _ in range(n)]
    runs = []
    for quantum in (1, 97, 20_000):
        system = build(srcs, quantum, irq_line=3 if seed % 2 else None, switched=True)
        system.run(4000)
        runs.append([machine_state(m) for m in system.mpus] + [system.low, system.clocks])
    assert runs[0] == runs[1] == runs[2]
    fixed = build(srcs, 97, irq_line=3 if seed % 2 else None)
    fixed.run(4000)
    assert [m.processorCycles for m in fixed.mpus] != [s[0][6] for s in runs[0][:n]]


def test_a_switched_clock_runs_the_lagger_at_its_new_rate():
    system = build(["start: NOP\nJMP start"] * 2, 1000, switched=True)
    assert system.clocks == [PAL, DRIVE]
    system.run(10_000)
    lag = system.mpus[1].processorCycles
    system.set_clock(1, 2 * DRIVE)
    assert system.clocks == [PAL, DRIVE]
    system.run(10_000)
    assert system.clocks == [PAL, 2 * DRIVE]
    more = system.mpus[1].processorCycles - lag
    assert abs(more - 2 * 10_000 * DRIVE / PAL) < 8
    saved = system.save()
    system.set_clock(1, DRIVE)
    system.run(1000)
    system.load(saved)
    assert system.clocks == [PAL, 2 * DRIVE]
    for core, hz, cycles in ((1, 3 * DRIVE, None), (5, DRIVE, None), (1, DRIVE, 0)):
        with pytest.raises(ValueError):
            system.set_clock(core, hz, cycles)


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


TIMED_OPS = OPS + (
    "STA $DD02",
    "STX $DD03",
    "LDA $DD02",
    "INC $DD03",
    "STA $DD03",
    "LDX $DD02",
    "ORA $DD02",
)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("n", [2, 3])
def test_rise_access_jitter_gates_schedules_and_edges_match_lockstep(seed, n):
    rng = random.Random(300 + seed)
    srcs = [program(rng, ops=TIMED_OPS) for _ in range(n)]
    runs = []
    for quantum in (1, 97, 20_000):
        system = build(srcs, quantum, irq_line=3 if seed % 2 else None, timed=seed)
        system.run(4000)
        runs.append([machine_state(m) for m in system.mpus] + [system.low])
    assert runs[0] == runs[1] == runs[2]
    plain = build(srcs, 97, irq_line=3 if seed % 2 else None)
    plain.run(4000)
    assert [machine_state(m) for m in plain.mpus] != runs[0][:n]


def run_until_lockstep(system, mask, limit):
    """run_until by single leader instructions: the first change, and the leader's state."""
    start = system.now
    base = system.low_at(start) & mask
    while True:
        now = system.now
        events = [now]
        t = start
        while (t := system.next_event(t)) is not None and t <= now:
            events.append(t)
        change = next((t for t in sorted(events) if system.low_at(t) & mask != base), None)
        if change is not None or now >= limit:
            return change, machine_state(system.mpus[0])
        system.run(1)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n", [1, 2, 3])
def test_run_until_stops_where_single_steps_see_the_change(seed, n):
    rng = random.Random(500 + seed)
    srcs = [program(rng, ops=TIMED_OPS) for _ in range(n)]
    results = []
    for quantum in (1, 97, 20_000):
        system = build(srcs, quantum, timed=seed)
        host = system.add_source()
        system.schedule(host, [(system.ticks_per_second // 2000, 1 << 7)])
        got = []
        for _ in range(4):
            mask = 1 << rng.randrange(8)
            limit = system.now + system.ticks_per_second // 500
            got.append((system.run_until(mask, limit), system.now))
        got.append([machine_state(m) for m in system.mpus])
        results.append(got)
        rng = random.Random(500 + seed)
        srcs = [program(rng, ops=TIMED_OPS) for _ in range(n)]
    assert results[0] == results[1] == results[2]
    assert any(r[0] is not None for r in results[0][:4])
    step = build(srcs, 1, timed=seed)
    system = build(srcs, 97, timed=seed)
    for s in (step, system):
        s.set_history(1 << 60)
        s.schedule(s.add_source(), [(s.ticks_per_second // 2000, 1 << 7)])
    rng = random.Random(9)
    for _ in range(3):
        mask = 1 << rng.randrange(8)
        limit = system.now + system.ticks_per_second // 500
        tau = system.run_until(mask, limit)
        want, leader = run_until_lockstep(step, mask, limit)
        assert (tau, machine_state(system.mpus[0])) == (want, leader)
        if tau is None:
            break


def test_a_host_source_drives_schedules_and_has_a_history():
    system = build(["start: NOP\nJMP start"], 1000)
    host = system.add_source()
    assert (host, system.sources) == (1, 2)
    v = system.version
    system.set_rise(2, 50)
    system.drive(host, 2, True, 1000)
    system.drive(host, 2, False, 2000)
    system.schedule(host, [(3000, 1), (4000, 0)], after=2500, mask=1)
    assert [system.low_at(t) for t in (999, 1000, 2049, 2050, 3000, 4000)] == [0, 4, 4, 0, 1, 0]
    assert system.edges(host, 2) == [(1000, True), (2000, False)]
    assert system.edges(host, 0, since=3500) == [(4000, False)]
    assert system.next_event(2000) == 2050 and system.next_event(4000) is None
    assert system.version > v
    system.set_rise(0, 10, source=host)
    assert system.low_at(4009) == 1 and system.low_at(4010) == 0
    system.set_rise(0, None, source=host)
    assert system.low_at(4009) == 0
    system.set_history(100)
    assert system.run_until(1, 10_000) == 3000
    assert system.run_until(1, 10_000) == 4000
    assert system.run_until(1, 10_000) is None and system.now >= 10_000
    for bad in (
        lambda: system.drive(5, 0, True, 0),
        lambda: system.schedule(5, []),
        lambda: system.set_rise(40, 1),
        lambda: system.set_rise(0, None),
        lambda: system.set_access(0, 1, 0),
        lambda: system.set_jitter(3, 1),
    ):
        with pytest.raises(ValueError):
            bad()


def test_a_ports_gate_follows_a_host_line_and_its_edge_read_sees_the_change():
    port = M.Port(PORT, extras=True)
    machine = M.Machine([port], period=10**9)
    mpu = mpu_with("LDA #$08\nSTA $DD02\nLDA #$01\nSTA $DD03\nLDA $DD02\nl: JMP l")
    system = System([(mpu, DRIVE, machine)], 1000)
    host = system.add_source()
    system.drive(host, 1, True, 0)
    system.drive(host, 1, False, 30)
    system.set_history(100)
    system.run(40)
    gate = system.sources - 1
    assert system.edges(gate, 0) == [(5, True), (30, False)]
    assert (system.low_at(29), system.low_at(30)) == (3, 0)
    assert mpu.a == 0x80 | (30 - 15)
