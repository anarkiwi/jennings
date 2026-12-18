# Checkpoints and replay

## Snapshots

`mpu.snapshot()` is everything a run reads that the core keeps, as bytes: the registers
(`Cpu::save_state`), the lines and chip settings (`Cpu::save_lines`), `irq_due`, and the
memory with its RAM and layout (`FlatMemory::save_state`). `mpu.restore(state)` puts it back,
keeping the memory's watches, observers and callbacks.

Devices keep their state across runs in a `MachineRun`: `machine.start()` (a
`jennings.machine.Machine`) makes fresh instances, `run_until(machine=run)` continues them
where the last run on them left off (the first run enters them on the CPU's cycle count),
and `run.save()` and `run.load(state)` checkpoint them. A `Machine` passed itself gives every
run fresh instances.

## Recorder

```python
from jennings.replay import Recorder

rec = Recorder(mpu, machine, interval=100_000, irq_period=19_656, keep=None)
rec.run(max_cycles=10**8, breaks=b)   # run_until with a checkpoint every interval cycles
rec.step_back(10)                     # undo the last 10 instructions
rec.seek(123_456)                     # just after instruction 123,456
info = rec.last_write(0xD418)         # just after the last write of $D418 run since passed
```

| | |
|---|---|
| `Recorder(mpu, machine=None, *, interval=100_000, irq_period=None, keep=None)` | checkpoints `mpu` (and a `MachineRun` of `machine`) now and every `interval` cycles of its runs; `keep` bounds them, dropping the oldest |
| `run(max_cycles=None, breaks=None, max_steps=None, **kw)` | `run_until` with those and `kw`, the recorder's machine run and `irq_period`; the reason it stopped |
| `seek(steps)` | restore the latest checkpoint at or before instruction `steps` and replay to it; later checkpoints are dropped |
| `step_back(n=1)` | `seek(steps - n)` |
| `last_write(addr)` | replay from each checkpoint back to the last write of `addr` the run has since passed, and stop just after it; its `StopInfo`, or None (the run stays put) when there is none since the oldest checkpoint |
| `checkpoint()`, `checkpoints` | take one now; the list of `Checkpoint(steps, cycles, core, machine)` |

A position is an instruction count (`mpu.steps`). A replay runs the same instructions with
the same interrupts, so it reaches the same state when the run is deterministic: the
devices are, and Python callbacks must answer the same way again. A replay does not stop on
JAM or `mpu.stop`.

## Checkpoints over any machine

`Checkpoints` keeps a ring of checkpoints of any machine that offers the snapshot protocol,
and replays from them by cycle:

| | |
|---|---|
| `clone()` | an independent copy |
| `digest()` | bytes that differ when the state does |
| `cycle` | the cycle count, where the next instruction starts |
| `run(limit)` | run to the first instruction boundary at or after cycle `limit` |

`MPUMachine(mpu, machine=None, *, irq_period=None)` gives it to a jennings MPU with a
`Machine`'s devices (a clone's memory has no watches, observers or callbacks). A machine
whose `run` needs an argument to stop at a boundary gets it through `run=`, which
`Checkpoints` calls for the machine and every clone: vagrant-moses' `Machine` (0.37.0 on,
with no drives attached, since it refuses `clone()` with them) is
`Checkpoints(m, run=lambda m, limit: m.run(limit, boundary=True))`.

```python
from jennings.replay import Checkpoints, MPUMachine

cps = Checkpoints(MPUMachine(mpu, machine), every=100_000, keep=64)
cps.run(10**8)                                  # checkpoint every 100,000 cycles
cps.step_back(10)                               # undo the last 10 instructions
cps.seek(123_456)                               # the first boundary at or after a cycle
at = cps.last_change(lambda m: m.mpu.memory[0xD418])   # just after the last change
```

| | |
|---|---|
| `Checkpoints(machine, every=100_000, keep=None, progress=None, *, run=None, pin_first=False)` | checkpoint `machine` now and every `every` cycles of its runs; `keep` bounds them, dropping the oldest; `pin_first` keeps the first whatever `keep` says (`keep` then bounds the others), so replays reach back to it; `progress` shows `last_change`'s replays; `run(machine, limit)` runs a machine in place of `machine.run(limit)` |
| `run(limit)` | run to the first boundary at or after cycle `limit`; the cycle reached |
| `seek(cycle)` | replay from the latest checkpoint at or before `cycle` to the first boundary at or after it; later checkpoints are dropped |
| `step_back(n=1)` | undo the last `n` instructions |
| `last_change(probe)` | replay back to the boundary just after the last instruction that changed `probe(machine)` (a memory byte, a register, a device's state); its cycle, or None (the machine stays put) when none did since the oldest checkpoint |
| `start`, `first()` | the oldest checkpoint's cycle and a fresh clone of it (the first checkpoint, with `pin_first`) |
| `machine`, `cycle`, `checkpoint()`, `saved` | the live machine (replaced by a replay), its cycle; take a checkpoint now; the list of `Saved(cycle, state, digest)` |

A checkpoint keeps an untouched clone, and every replay starts from a fresh clone of it. An
instruction-by-instruction replay (`step_back`, `last_change`) checks the digest at each
checkpoint's cycle it reaches and raises `Nondeterministic` when the state differs, so a
machine whose runs are not deterministic is caught rather than replayed wrongly. A change
is a different `probe` value, so a write of the same value is not one.
