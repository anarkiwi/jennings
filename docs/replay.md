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
