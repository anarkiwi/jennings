# Several CPUs on one timeline (design)

Status: approved design; the decisions are [at the end](#decisions).

A C64 with a 1541 or 1571 drive is two 6502-family CPUs, each with its own bus and devices,
clocked differently, and coupled by the IEC lines. The C64 sees the IEC lines through CIA2
port A and the drive through VIA1 port B. This document says what jennings adds so that
such a system runs exactly, deterministically and faster than real time, and what
vagrant-moses then adds. jennings stays machine-agnostic (deity-informant `docs/stack.md`):
it knows CPUs, clocks, buses, devices and shared lines, not the C64, the 1541 or IEC.

## What exists

- `Cpu::step` runs one whole instruction on a `Bus`. `DevBus` places each device access on
  its bus cycle, adds RDY stalls, and since ABI 2 asks devices for IRQ, NMI and SO at the
  poll point ([lines.md](lines.md)).
- A `Machine` is the devices of one run, cloned from templates, and `run_until(machine=...)`
  runs one CPU freely on it.
- vagrant-moses runs the C64 in its own cycle loop (`moses-core` `Machine::run`), calling
  `Cpu::step` at each instruction's execute point. VIC-II, the CIAs and the SIDs are its own.

There is no notion of a second CPU, of time shared between buses, or of a device whose state
both buses see.

## Model

### Clocks and the timeline

Each core has a clock in Hz: C64 PAL 985,248, C64 NTSC 1,022,727, drive 1,000,000 (the 1571
also runs at 2,000,000). Time is kept exactly, as integers, with no floating point:

- each core counts its own cycles `c` (`Cpu::cycles`);
- the system time of core cycle `c` at clock `f` is `c * (L / f)` ticks, where `L` is the
  least common multiple of the system's clocks. A tick is `1/L` s. For PAL and a 1 MHz drive,
  `L = 30,789,000,000`. u128 arithmetic carries this for any run length a session reaches;
- `Clock::to(c, other)` converts a cycle count to the other core's last cycle that started at
  or before it (floor), so conversions are exact and stable both ways.

A system is a set of cores plus shared lines. Each core is a `Cpu` with a bus and its
devices (a jennings `Machine`), or a core an embedder drives itself, such as vagrant-moses'
C64 loop, through a trait:

```rust
pub trait Core {
    /// The core's clock in Hz.
    fn hz(&self) -> u64;
    /// Its cycle count.
    fn cycles(&self) -> u64;
    /// Run whole instructions while the next one starts before cycle `until`; the cycle
    /// count reached. Accesses to shared lines go through `wires`.
    fn run(&mut self, until: u64, wires: &mut Wires) -> u64;
    /// The core's whole state: CPU, lines, memory and devices.
    fn save(&self, out: &mut Vec<u8>);
    fn load(&mut self, state: &[u8]) -> Result<(), &'static str>;
}
```

`CpuCore<B>` implements it for a jennings `Cpu`, a `FlatMemory` and a `Machine`.

### Shared lines

`Wires` is a set of up to 32 open-collector lines, each the wired-AND of what every core's
devices drive onto it (a line is low if anyone pulls it low). A device writes its own drive
of a line at its access cycle and reads the line's level at its access cycle. Both are
stamped in system ticks. `Wires` keeps, per line, the changes newer than the slowest core's
time, so a read at tick `τ` gives the level as of `τ` even when another core has already run
past `τ`. The log is trimmed as the slowest core advances.

Devices reach `Wires` through ABI 3: `attach(ctx, const jn_wires *w, uint32_t core)` at clone
time, with `w->drive(w, core, line, low, t)` and `w->level(w, line, t)` for lines 0 to 31,
`t` the device's own
machine cycle (the system converts it). A device that touches no wires leaves `attach` NULL,
and ABI 1 and 2 devices keep working unchanged. The lines carry no names in jennings: the
embedder numbers them (vagrant-moses: ATN, CLK, DATA, SRQ, RESET).

**Parallel cables** (port to port, 8 lines, as a parallel-cable drive speed-up uses) are part
of the design but implemented later. A port is 8 lines in the same log, numbered from 32: up
to four ports, lines 32 to 63. Unlike a serial line, a port line is driven by whichever side
has it as an output, and reads float high where neither does. Each side writes its 8 output
values and its direction mask at its access cycle (`w->drive_port(w, core, port, out, ddr,
t)`), and reads the 8 levels as of its access cycle (`w->port(w, port, t)`). A port's handshake
lines (a strobe into the other side's interrupt input) are ordinary serial lines, waking where
they raise an interrupt. ABI 3's `jn_wires` carries `drive_port` and `port` from the start,
NULL until ports are implemented, and a `size` field, so adding them changes no layout.

A line that can raise an interrupt on another core (SRQ into the C64's CIA1 FLAG in 1571
burst mode, ATN into the drive's VIA1 CA1) is marked `waking` by the device that senses it.
This is what the sync below needs.

### Sync

Two strategies were weighed.

| | Every cycle (lockstep) | Catch-up |
|---|---|---|
| How | interleave the cores by system time at each instruction (cycle-level lockstep is not available: cores run whole instructions) | one core leads; another runs only when the leader touches a shared line, or a quantum expires |
| Exact | yes, with the wire log for accesses inside an instruction | yes, given the wire log and the rules below |
| Cost | a switch per instruction on each core | a switch per IEC access by the leader; the drive runs in long stretches |
| Fits vagrant-moses' C64 loop | needs a call out per instruction | needs a call out only from its CIA2 port A and its interrupt sources |

The design is **catch-up with a bounded lag**:

1. The core with the most interaction outward leads (the C64). The others lag and are never
   ahead of it by more than one of their instructions.
2. Before the leader reads or drives a wire at tick `τ`, every lagging core runs while its
   next instruction starts before `τ` (`Core::run`). The wire log answers the leader's read
   as of `τ`; a lagging core's instruction that straddles `τ` sees the leader's drive from
   `τ` on, and its own earlier accesses read the log as of their own ticks.
3. A lagging core never runs past the leader's time. When it reads a wire, the leader's
   drive is the one in force since the leader's last change, which happened at a sync point,
   so it is final.
4. A `waking` line that a lagging core drives can interrupt the leader. While a device on
   the leader has such an interrupt enabled, the system syncs the lagging cores at each of
   the leader's instruction poll points (lockstep for that stretch: 1571 burst mode). With
   it disabled, catch-up alone is exact.
5. A quantum (one video frame, say) bounds the lag, so a core that never touches a wire still
   advances, and so save points fall on the same ticks in every run.

Every sync point is a function of the system's state (the leader's accesses, its enabled
interrupts and the quantum), so a run is deterministic and a replay from a saved state
reaches the same states at the same ticks.

### Save and load

`System::save` writes, in order: the format version, each core's clock and `Core::save`
(`Cpu::save_state`, `Cpu::save_lines`, `FlatMemory::save_state`, `Machine::save`), the wire
levels, each core's drives, the wire log, and the quantum's phase. `load` restores exactly
that. Two loads of one state run to bit-identical states, and checkpoints and step-back
replay (one per system, not per core) build on this format.

### Performance

The target is a C64 and a 1541 together running faster than real time on one core of a CI
runner: at least 2,000,000 combined cycles per second of wall time, with VIC-II and the
drive's disk mechanism active, through a KERNAL `LOAD` from a G64. The budget:

- a lagging core costs nothing between sync points other than its own instructions;
- a sync point costs a call to `Core::run` and a wire log append, with no allocation;
- the wire log is a fixed ring, trimmed in place;
- the drive side's cost is its devices, which are vagrant-moses'; the CPU core is not the
  bound.

A benchmark under `tools/` measures system cycles per second with a stub drive device, and
gates a regression in CI the way `tools/bench.py` does for one core.

## What jennings adds

| Piece | Where |
|---|---|
| `Clock` (exact cycle conversions), `Wires` (open-collector lines with a time-stamped log), the `Core` trait, `CpuCore`, `System` (catch-up, quantum, waking lines, save and load) | `jennings-core` `system` |
| ABI 3: `attach` and `jn_wires`, ABI 1 and 2 accepted | `jennings-core` `device`, `include/jennings_device.h` |
| `jennings._core.System` and `jennings.system.System` (cores, clocks, `run(ticks)`, `save`/`load`) | `jennings-py`, `jennings` |
| docs: this file becomes the reference; `devices.md` gains ABI 3 | `docs/` |
| tests: two `CpuCore`s on Python test devices sharing wires, exact against a lockstep reference over random programs; save/load round trips; the benchmark | `tests/`, `tools/` |

None of it names a chip, a machine or a protocol.

## What vagrant-moses adds

| Piece | |
|---|---|
| `Drive1541`, `Drive1571` | the drive's memory map and ROMs, VIA1 and VIA2, the disk mechanism (GCR head, stepper, density zones, SYNC, BYTE READY into SO through ABI 2 `lines`, motor), and for the 1571 the WD1770 and CIA, as `jennings.device.v1` devices of a `CpuCore` |
| an IEC port | the C64's CIA2 port A and the drive's VIA1 port B (with the ATN acknowledge gate) driving and sensing ATN, CLK, DATA and SRQ on `Wires`, ATN marked waking for the drive, SRQ for the C64 |
| the C64 as a `Core` | its cycle loop implements `Core`, calling the system's sync from its CIA2 port A accesses and from the poll points while a waking interrupt is enabled |
| `Machine.attach_drive(unit, model, image)` | builds the system, the C64 leading |
| media | track-level images (G64, NIB, P64) for the mechanism, from the image owner the stack names (nybulah issue 81, step 5) |

nybulah's drive simulator and jennings-handler's `--run` with a mounted disk then sit on
these (nybulah issue 81, steps 4 and 6).

## Decisions

- **Leader:** the C64, fixed. Systems with no clear leader (two drives talking to each other)
  are out of scope.
- **Quantum:** one video frame of the leader, so save points align with frames.
- **Parallel cables:** designed into `Wires` now (8-line ports on the same log, lines 32 to
  63, [above](#shared-lines)) and implemented later; ABI 3 reserves `drive_port` and `port`.
