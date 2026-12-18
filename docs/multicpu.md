# Several CPUs on one timeline

A C64 with a 1541 or 1571 drive is two 6502-family CPUs, each with its own bus and devices,
clocked differently, and coupled by the IEC lines; the C64 sees them through CIA2 port A,
the drive through VIA1 port B. `jennings_core::system` runs such a system exactly,
deterministically and faster than real time. jennings stays machine-agnostic (deity-informant
`docs/stack.md`): it knows CPUs, clocks, buses, devices and shared lines, not the C64, the
1541 or IEC, whose devices are vagrant-moses' ([below](#what-vagrant-moses-adds)).

## Clocks and the timeline

Each core has a clock in Hz: C64 PAL 985,248, C64 NTSC 1,022,727, drive 1,000,000 (the 1571
also runs at 2,000,000). Time is exact integers: a tick is `1/L` s, `L` the least common
multiple of the system's clocks (`Wires::lcm`; PAL and 1 MHz give 30,789,000,000), and cycle
`c` of a core at `f` Hz is tick `c * L / f` (`Wires::ticks_per_cycle`). `Wires::new` refuses
clocks whose multiple overflows 64 bits.

### Clock changes

A core may switch clocks while it runs, as the 1571 switches between 1 and 2 MHz through
VIA1 PA5. `Wires::with_clocks(&[&[985_248], &[1_000_000, 2_000_000]])` gives each core the
clocks it may run at, starting at the first, and `L` covers them all. Each core's time is
then a list of runs of cycles at one clock, and `Wires::tick_of(core, cycles)` maps a cycle
through them, so ticks stay continuous across a change.

- A device asks for a change through ABI 3's `w->clock(w, core, hz, t)` (Rust
  `Wire::clock`, Python `wires.clock(hz, t)`). The core runs at `hz` from its machine
  cycle `t` on, and `t + 1` makes the change take effect after the cycle of the access.
- The host asks through `Wires::set_clock(core, hz, cycles)` (Python
  `System.set_clock(core, hz, cycles=None)`, where None means the core's next
  instruction).
- `t` may be ahead of the core but not before its current instruction. A later request
  from the same cycle or earlier replaces any change already planned from there.
- `clock` is the last field of `jn_wires`. A device reads it only when `w->size` covers
  it, and it is refused (0) for a clock the core was not given.
- A lagger catching up stops at the first instruction starting on or after the leader's
  tick, under the clocks as they are when it gets there (`Wires::started` returns false
  there). Catch-up, the wire logs and every read therefore stay exact across changes, on
  either side.
- The tests switch both cores' clocks at random points and hold catch-up to a quantum-1
  lockstep run.
- `System::save` keeps each core's clock runs (state version 2), so a load resumes at the
  clock the core was at, with any change still planned.

## Cores

```rust
pub trait Core {
    fn hz(&self) -> u64;
    /// Where the next instruction starts.
    fn cycles(&self) -> u64;
    /// Run whole instructions while the next starts before cycle `until`, calling
    /// `wires.started(core, cycles)` before each; the cycle count reached.
    fn run(&mut self, until: u64, wires: &Wires) -> u64;
    /// The core's whole state: CPU, lines, memory and devices.
    fn save(&mut self, out: &mut Vec<u8>);
    fn load(&mut self, state: &[u8]) -> Result<(), &'static str>;
}
```

`CpuCore { cpu, mem, machine, hz, index }` is a jennings `Cpu` on a `FlatMemory` with a
`Machine`'s devices; an embedder whose CPU loop is its own (vagrant-moses' C64) implements
`Core` for it.

## Wires

`Wires` holds up to 32 open-collector lines, each low while any core pulls it low. Each
core's drives are kept in time order, `(tick, lines held low)`, so a read at tick `τ` gives
the wired-AND of every core's drive as of `τ`, whichever core has run further. Drives no
core can read any more are trimmed at each quantum.

Devices reach the wires through device ABI 3 ([devices.md](devices.md)):
`attach(ctx, const jn_wires *w, uint32_t core)` on each instance of a machine connected to
the system (`Wires::connect`), and `attach(ctx, NULL, core)` as it leaves.
`w->drive(w, core, line, low, t)` pulls `line` low or releases it and `w->level(w, core,
line, t)` is 1 while it is high, `t` the device's own machine cycle; `w->clock(w, core, hz,
t)` changes the core's clock ([above](#clock-changes)). Within a core, one
device drives a given line. The lines carry no names in jennings: the embedder numbers them
(vagrant-moses: ATN, CLK, DATA, SRQ, RESET). Rust models implement `Model::attach` with
`WIRES = true` and get a `Wire`; Python devices define `attach(wires)` and get a
`jennings._core.Wires` with `drive(line, low, t)` and `level(line, t)`, which refuses use
after its system is gone.

**Parallel cables** (port to port, 8 lines) are designed in and implemented later: up to
four ports on lines 32 to 63 of the same log, each side writing its 8 outputs and direction
mask (`drive_port(w, core, port, out, ddr, t)`) and reading the levels (`port(w, core, port,
t)`), a line floating high where neither side drives it. `jn_wires` carries both, NULL until
then, and a `size`, so adding them changes no layout. A port's handshake lines are serial
lines.

## Sync

The first core leads; the others lag and run only to catch up with it:

1. Before a leader device reads or drives a wire, in an instruction starting at tick `s`, the
   laggers run every instruction that starts before `s`, in start order.
2. At the end of each quantum of leader cycles, and of `System::run`, they run every
   instruction that starts before the leader's next.

So every wire read, the leader's or a lagger's, sees the drives of exactly the instructions
on any core that started before its own, each as of the read's tick: the result of running
the cores instruction by instruction in start order (the leader first on a tie). A system
with a quantum of one leader cycle runs that way, and the tests hold catch-up to it over
random programs. Laggers never run past the leader's time.

An interrupt one core raises on another through a wire needs no mechanism of its own: the
device that senses the wire reads it in its `lines` op, at each of its CPU's poll points, and
on the leader each such read is a catch-up. The system runs in lockstep exactly while such a
device looks.

Every sync point is a function of the system's state, so a run is deterministic, and a
replay from a saved state reaches the same states at the same ticks.

## Save and load

`System::save` writes a format version, the number of cores, each core's clock and
`Core::save` (`CpuCore`: `Cpu::save_state`, `Cpu::save_lines`, `FlatMemory::save_state`,
`Machine::save`), then each core's machine-cycle offset and drive log. `load` checks the
cores, clocks and layouts and restores exactly that.

## Python

```python
from jennings.system import System

system = System([(c64_mpu, 985_248, c64_machine), (drive_mpu, 1_000_000, drive_machine)],
                quantum=19_656)
system.run(985_248)        # one second of the leader, the drive to the same tick
state = system.save()
system.load(state)
system.low                 # the wires held low now, one bit each
```

Each entry is `(mpu, hz)` or `(mpu, hz, machine)`, `hz` a clock or a list of the clocks
the core may run at (`System.clocks` gives each core's current one), `machine` a `Machine` (started for the
system) or a `MachineRun`, whose instances then keep their state with the system's. A core's
memory has nothing watched or observed. `jennings.machine.Port` is a test device: an 8-line
port on the wires, optionally holding IRQ while a wire is low, and with `clocks` switching
its core's clock on writes to its second register.

## Performance

The target is a C64 and a 1541 running together faster than real time on one core of a CI
runner, at least 2,000,000 combined cycles per second of wall time, with VIC-II and the
drive's disk mechanism active. jennings' share is the CPUs and the sync:
`cargo run --release --example bench_system -p jennings-core -- [LEADER_CYCLES] [QUANTUM]`
runs two cores whose loops poll and toggle a port on the wires, so every leader port access
is a sync point, and reports combined cycles per second. The drive side's remaining cost is
its devices.

## What vagrant-moses adds

| Piece | |
|---|---|
| `Drive1541`, `Drive1571` | the drive's memory map and ROMs, VIA1 and VIA2, the disk mechanism (GCR head, stepper, density zones, SYNC, BYTE READY into SO through ABI 2 `lines`, motor), and for the 1571 the WD1770 and CIA, as `jennings.device.v1` devices of a `CpuCore` |
| an IEC port | the C64's CIA2 port A and the drive's VIA1 port B (with the ATN acknowledge gate) driving and sensing ATN, CLK, DATA and SRQ through ABI 3; the drive's VIA1 CA1 reads ATN, and the C64's CIA1 FLAG reads SRQ, in their `lines` ops |
| the C64 as a `Core` | its cycle loop implements `Core`: `Wires::started` before each instruction, its devices' wire accesses through ABI 3 |
| `Machine.attach_drive(unit, model, image)` | builds the system, the C64 leading, a frame as the quantum |
| media | track-level images (G64, NIB, P64) for the mechanism, from the image owner the stack names (nybulah issue 81, step 5) |

nybulah's drive simulator and jennings-handler's `--run` with a mounted disk then sit on
these (nybulah issue 81, steps 4 and 6).

## Decisions

- **Leader:** the C64, fixed. Systems with no clear leader (two drives talking to each other)
  are out of scope.
- **Quantum:** one video frame of the leader, so save points align with frames.
- **Parallel cables:** designed into `Wires` (8-line ports on lines 32 to 63) and
  implemented later; ABI 3 reserves `drive_port` and `port`.
- **Exactness:** laggers catch up to the start of the leader's instruction, not to its
  access, which is what makes every read exact against start-order execution of whole
  instructions.
- **Waking lines:** a device reading the wire in its `lines` op, not a flag.
