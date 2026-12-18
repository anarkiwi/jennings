# Devices

A machine's own device models can answer the reads a proof's calls make, in place of
treating an address range as volatile. jennings knows no machine: a machine hands it devices
through a C ABI, each device with the addresses it answers, its state, and how it reads,
writes, advances with cycles and stalls the CPU. `jennings.machine.Machine` puts devices and
the call schedule together; `MPU.run_to_rts_accesses` takes it as `machine=`, and so do
awhbitahl's orbits and proofs (its docs/devices.md says what a machine changes in them). With
no machine every one of them behaves exactly as it does without devices.

## A device

A device is a model with state that the CPU reaches through the addresses it answers. One
device may model several chips that share a scheduler. It is split into **parts**, so that
the closure holds only the state play can see. Each part has:

| field | meaning |
|---|---|
| `ranges` | half-open `[lo, hi)` address ranges the part answers. A load, store or dummy access of an address in them goes to the device, never to RAM. Ranges of different parts and devices must not overlap. |
| `inputs` | the addresses of `ranges` that are external inputs (keyboard, joystick, paddles, light pen): what they read is not a function of the device's state. They stay volatile ([below](#inputs)). |
| `canon_len` | how many bytes the part's canonical state takes. |
| `deps` | a bitmask of the device's other parts whose state this part's reads, stalls or state may depend on. |
| `steals` | whether the part can hold the CPU's RDY line low (DMA a video chip makes, say). |
| `controls` | for a stealing part, the addresses whose writes may change when it steals (a video chip's mode and DMA-enable registers, say). |
| `schedules` | whether the device's `next_entry` or `entry_regs` may depend on the part. Only a device with one of them may set it. |
| `banks` | a bit per effective value `b = (mem[1] \| ~mem[0]) & 7` of the 6510 port in which the part answers its ranges (`JN_ALL_BANKS`, `0xFF`, for every value). |

**Banking.** Each access is routed by the port as it stands at that access. Outside the
part's banks its addresses behave as they do without devices: tracked memory, as the
proof's memory banks it. The part enters the closure only when an access actually reaches
it. The port is CPU knowledge: `$00` holds the data direction and `$01` the port, and pins
set as inputs read 1. In the memo, a unit that accesses an address whose routing turns on
the port has the port's two bytes among its reads, so it is replayed only under the same
banking. A banked part may not cover `$00`/`$01`.

A device has these operations. `t` is always a machine cycle (`u64`, φ2 cycles). For any one
device instance, the `t` of successive calls never decreases.

| operation | meaning |
|---|---|
| `read(addr, t, flags) -> u8` | the byte the CPU reads from `addr` on cycle `t`. The device first advances to `t`, and the read may change its state (clearing interrupt flags, for example). `flags & DUMMY` marks a dummy read the 6510 makes ([timing](#cycles)). |
| `write(addr, v, t, flags)` | the CPU writes `v` to `addr` on cycle `t`. `flags & DUMMY` marks the dummy write of a read-modify-write. |
| `ready(t) -> u64` | the first cycle `>= t` on which RDY is high, so a CPU read may go ahead. Called only for devices with a stealing part. |
| `busy(t) -> u64` | the first cycle `>= t` on which RDY may be low, or `u64::MAX` if it never is with the device's state as it stands. Called only for devices with a stealing part. |
| `steal_bound(n) -> u64` | an upper bound on the cycles the device can steal while the CPU runs `n` cycles of its own, over any run from this instance's state in which the CPU writes none of its stealing parts' `controls` (what `enter` does included). It must not decrease as `n` grows. 0 for a device that never steals. |
| `enter(t)` | a call starts on cycle `t`. The device advances to `t` and applies what the host does around the call (an interrupt acknowledged, for example). |
| `leave(t, mem)` | a call returns, `t` the cycle just after its final `RTS`. The device advances to `t` and applies what the host does after the call returns (interrupt flags acknowledged a fixed number of cycles after play's `RTS`, say). `mem` is the proof's memory ([below](#the-hosts-code-between-calls)): a device that runs the host's code from play's `RTS` to the next `JSR play` (the `RTI`, the idle loop, the IRQ sequence, the OS's interrupt entry and the handler) reads and writes memory through it, and sets `JN_WRITES_MEMORY` in its `flags` if it writes. Not called for a call that ends by a jam, the cycle limit or a stop. |
| `next_entry(t) -> u64` | optional (null where the machine's `period` schedules calls). The cycle the next call enters on, given `t`, the cycle just after the previous call's final `RTS`, after `leave(t)`. The device knows the host's interrupt source and idle loop, so it gives the IRQ latency of the instruction in progress when the interrupt asserts. A value below `t` is taken as `t`. At most one device of a machine has it. |
| `entry_regs(t, regs)` | optional (null where each call takes X, Y and the flags the previous call left, and A from the caller). Writes A, X, Y and P that the call entering on cycle `t` starts with, after `enter(t)`: what the host's handler leaves at its `JSR play`, the P the IRQ pushed from the idle loop included. B and the unused bit of P are not stored. At most one device of a machine has it. |
| `canon(part, t, out)` | write the part's canonical state as of cycle `t` (`canon_len` bytes). The device advances to `t` first. |
| `save(out)`, `load(in)` | copy out, and put back, the device's whole state (`save_len` bytes), its own notion of the current cycle included. |
| `clone() -> instance`, `drop()` | a new, independent instance in the same state; release an instance. |

### What a device must guarantee

A proof is exact only when the device keeps to these rules. They are the device's obligations,
and jennings does not check them.

1. **Determinism.** What `read` returns, what `ready`, `busy` and `canon` give, and the state
   after any operation, depend only on the state before it and the operation's arguments.
2. **Time-shift invariance of the canonical state.** Take two instances, one at cycle `t1` and
   one at cycle `t2`, whose `canon` of a part is equal at those cycles for that part and all
   its `deps`. Run the same operations on both at `t1 + d` and `t2 + d`. Then they read the
   same bytes from that part, and `ready`/`busy` give the same offsets. The parts stay equal
   at `t1 + d` and `t2 + d`. A part whose behaviour depends on where the beam is, or how far a
   timer has counted, must therefore hold that phase in its canonical bytes, relative to `t`.
   It must never hold the absolute cycle.
3. **Parts are closed under `deps`.** A part's behaviour depends only on its own state, the
   state of the parts in its `deps`, the operations on them, and time.
4. **`steal_bound` really is a bound** over every run from the instance's state that writes
   no control address, and `ready`/`busy` agree with each other: `busy(t) = t` wherever
   `ready(t) > t`.
5. **`next_entry` and `entry_regs` follow the state.** What they give depends only on `t`
   and the state of the parts marked `schedules` and their `deps`, and `next_entry` shifts
   with `t`: two instances whose `canon` of those parts is equal at `t1` and `t2` give
   `next_entry` results `e1`, `e2` with `e1 - t1 = e2 - t2`, stay equal in those parts at
   `e1` and `e2`, and give the same `entry_regs` there.
6. **`clone` does not change the instance it copies,** so several threads may clone one
   template at once. Every other operation is called on one instance from one thread at a
   time.

## The native boundary

Devices are written in another extension module (vagrant-moses' native core). They are
called on every access to their addresses, inside jennings' Rust loops, with the GIL released.
The boundary is a C-ABI table of function pointers, handed over in a PyCapsule.

```c
#define JN_DEVICE_ABI 3  /* 1, 2 accepted: their ops end before attach */
#define JN_DUMMY 1u      /* flags: a dummy access */
#define JN_STEALS 1u     /* jn_part.flags: the part can hold RDY low */
#define JN_SCHEDULES 2u  /* jn_part.flags: next_entry depends on the part */
#define JN_ALL_BANKS 0xFFu
#define JN_WRITES_MEMORY 1u /* jn_device.flags: leave writes the proof's memory */
#define JN_DRIVES_IRQ 2u    /* jn_device.flags: lines drives IRQ */
#define JN_DRIVES_NMI 4u    /* jn_device.flags: lines drives NMI */
#define JN_DRIVES_SO 8u     /* jn_device.flags: lines drives SO */
#define JN_LINE_IRQ 1u      /* lines: IRQ held low */
#define JN_LINE_NMI 2u      /* lines: NMI held low */
#define JN_LINE_SO 4u       /* lines: an SO falling edge since last asked */

typedef struct jn_part {
    const uint32_t *ranges;   uint32_t nranges;   /* nranges [lo, hi) pairs */
    const uint32_t *inputs;   uint32_t ninputs;   /* ninputs [lo, hi) pairs within ranges */
    const uint32_t *controls; uint32_t ncontrols; /* writes that may change stalls */
    uint32_t canon_len;
    uint32_t deps;                                 /* bitmask over the device's parts */
    uint32_t flags;                                /* JN_STEALS, JN_SCHEDULES */
    uint32_t banks;                                /* bit b: answered in port bank b */
} jn_part;

typedef struct jn_mem {           /* the proof's memory, valid during one leave */
    void *ctx;
    uint8_t (*read)(void *ctx, uint16_t addr);
    void    (*write)(void *ctx, uint16_t addr, uint8_t v);
} jn_mem;

typedef struct jn_device_ops {
    void   *(*clone)(const void *ctx);
    void    (*drop)(void *ctx);
    uint8_t (*read)(void *ctx, uint16_t addr, uint64_t t, uint32_t flags);
    void    (*write)(void *ctx, uint16_t addr, uint8_t v, uint64_t t, uint32_t flags);
    uint64_t (*ready)(void *ctx, uint64_t t);
    uint64_t (*busy)(void *ctx, uint64_t t);
    uint64_t (*steal_bound)(const void *ctx, uint64_t n);
    void    (*enter)(void *ctx, uint64_t t);
    void    (*canon)(void *ctx, uint32_t part, uint64_t t, uint8_t *out);
    void    (*save)(void *ctx, uint8_t *out);
    void    (*load)(void *ctx, const uint8_t *in);
    void    (*leave)(void *ctx, uint64_t t, const jn_mem *mem);
    uint64_t (*next_entry)(void *ctx, uint64_t t); /* NULL: the machine's period */
    void    (*entry_regs)(void *ctx, uint64_t t, uint8_t regs[4]); /* A X Y P; NULL: carried */
    uint32_t (*lines)(void *ctx, uint64_t t);      /* ABI 2: JN_LINE_* on cycle t; NULL: none */
    void    (*attach)(void *ctx, const jn_wires *w, uint32_t core); /* ABI 3; NULL: no wires */
} jn_device_ops;

typedef struct jn_device {
    uint32_t abi;                 /* JN_DEVICE_ABI */
    uint32_t size;                /* sizeof(jn_device) */
    const jn_device_ops *ops;
    void *ctx;                    /* the template instance */
    const jn_part *parts;  uint32_t nparts;   /* at most 32 */
    uint32_t save_len;
    uint32_t flags;               /* JN_WRITES_MEMORY, JN_DRIVES_* */
} jn_device;
```

The header is `crates/jennings-core/include/jennings_device.h`, and the same types are
`jennings_core::device::{Part, Ops, Device}` (`#[repr(C)]`). A Rust device crate that already
depends on `jennings-core`, as vagrant-moses does, fills them in directly.

The capsule is named `"jennings.device.v1"`, and its pointer is a `jn_device *`. The
`jn_device`, its `ops`, its `parts` and their ranges must stay valid, unchanged, for as long as
the capsule lives. The template `ctx` is only ever passed to `clone`, and is released by the capsule's own
destructor, never by jennings. Each run clones the template
once per device and drops its clones when it ends. Runs on different threads therefore never
share an instance, and a template is left as it was by every run. jennings refuses a capsule
whose `abi` or `size` it does not know, so the layout can only grow behind a new `abi`. It
accepts ABI 1 to 3, reads `lines` only from a device of ABI 2 or later and `attach` only
from one of ABI 3.

Why this boundary:

- **Speed.** A device access is one indirect call, with no Python, no GIL and no allocation.
  With no machine the CPU loop is compiled without devices at all
  ([the CPU side](#the-cpu-side)), so proofs without a machine pay nothing.
- **Soundness of linking.** The two extension modules are built separately, perhaps with
  different Rust compilers. A Rust trait object cannot cross between them safely, because its
  vtable layout is not stable. A `#[repr(C)]` struct of `extern "C"` function pointers has a
  fixed layout. The `abi` and `size` fields reject a mismatched build instead of misreading it.
- **Ownership.** Clone and drop through the table let jennings make instances per run and per
  thread, with no Python object kept alive on the hot path.
- **Python devices.** Any Python object with the same methods (`read`, `write`, `ready`,
  `busy`, `steal_bound`, `enter`, `leave`, `canon`, `save`, `load`, `clone`, and a `parts`
  list, and `next_entry` and `entry_regs` (giving 4 bytes) where it has them; `leave` takes
  a view with `read(addr)` and `write(addr, value)`, and `writes_memory = True` sets
  `JN_WRITES_MEMORY`; `lines(t)` with `drives` its line bits, [below](#lines)) is
  wrapped by jennings in a table of the same kind, whose functions take the GIL. The tests'
  devices and quick prototypes use this. It goes through the same ABI path as a native device,
  only slower.

## Lines

A device that drives the CPU's IRQ, NMI or SO input sets `JN_DRIVES_IRQ`, `JN_DRIVES_NMI` or
`JN_DRIVES_SO` in its `flags` and has `lines` (ABI 2). `lines(t)` advances the device to cycle
`t` and gives `JN_LINE_IRQ` and `JN_LINE_NMI` while it holds those low, and `JN_LINE_SO` once
for each SO falling edge on or before `t` it has not yet reported. Its bits outside the lines
it drives are ignored, and a device that sets a `JN_DRIVES_*` flag without `lines` is refused.
The CPU asks a driving device before each instruction (for SO) and at each instruction's poll
point ([lines.md](lines.md)), always in cycle order with its other operations. A Python
device has `lines(t)` and `drives`, the same bits as `JN_LINE_*`. The IRQ line is the wired-OR
of the devices that hold it and the host's sources.

## Wires

A device on a CPU of a system of several ([multicpu.md](multicpu.md)) reaches the lines the
CPUs share through `attach` (ABI 3), called with the system's `jn_wires` and the instance's
core as the system connects its machine, and with NULL as it leaves. Through them it drives and
senses the lines and can change its core's clock. A device without wires leaves `attach` NULL.
A Python device has `attach(wires)`.

The fields after `level`, `clock` to `gate`, are present when `w->size` covers them
([multicpu.md](multicpu.md#timed-lines)):

| Field | |
|---|---|
| `clock(w, core, hz, t)` | run the core at `hz` from cycle `t` on |
| `schedule(w, core, from, n, t, low, mask)` | replace the core's changes of the lines in `mask` after cycle `from` with `n` changes, `low[i]` from cycle `t[i]`, as a shift register's output that no CPU access makes |
| `edge(w, core, line, after, *t, *high)` | the first cycle after `after` whose access samples `line` at another level, so a serial port sees every pulse, not only the level at its accesses |
| `gate(w, core, out, input, armed, t)` | hold `out` low while `input` is low and `armed` is 0, or high and it is 1, changing at the input's own edges, as an ATN acknowledge gate does |

`level` with `JN_LEVEL_JITTER` or'd into the line samples with the core's read jitter. Python:
`wires.level(line, t, jitter=False)`, `wires.schedule(after, changes, mask)`,
`wires.edge(line, after)` and `wires.gate(out, input, armed, t)`.

## The call schedule

`Machine(devices, period=(), entry=0)`:

- `entry` is the machine cycle at which the first call starts.
- Where a device has `next_entry`, it schedules every later call: call `k + 1` enters on
  `next_entry(R_k)`, `R_k` the cycle after call `k`'s final `RTS`, and `period` is ignored.
- Otherwise `period` is the cycles from one call's entry to the next: an int, or a tuple of
  ints taken in turn (call `k` starts `period[k % len]` cycles after call `k - 1` did).

Each call enters with `A = acc` and the X, Y and flags the previous call left, as a `JSR`
loop leaves them, unless a device has `entry_regs`: then A, X, Y and P are what it gives at
the entry cycle, as an IRQ host's handler leaves them.

This is the host's interrupt schedule: a driver's timer or video interrupt, for
example. Under a real driver the gap between entries jitters by a few cycles from call to
call, because the IRQ asserts on the device's schedule and the 6510 first finishes the
instruction of the idle loop in progress. A fixed `period` is exact for such a host only
over a recorded prefix; `next_entry` is exact throughout. A call `k` starts at `T_k`. While it runs, the machine
cycle is `T_k` plus the cycles the call has taken so far, stolen cycles included. Between
calls the CPU does not touch the devices. `leave` applies what the host does after the call
returns, at the cycle its `RTS` ends, and `next_entry` then gives `T_{k+1}`. Each device
advances, lazily, to `T_{k+1}`, where
`enter` applies the host's accesses before the next call. Both belong to the call's
transition: they run before the next entry's canonical state is taken, in every proof that
runs on the machine. The routes that run without devices need neither, because no result of
theirs rests on a device's state.

### The host's code between calls

Between play's `RTS` and the next `JSR play`, a real host runs its own code: the `RTI`, the
idle loop, the IRQ sequence, the OS's interrupt entry and the handler. That code uses memory
play can reach: the stack (the return address, the IRQ's pushes), RAM interrupt vectors,
`$FFFE/F`, `$00/$01` and the driver itself. A device that models the host runs it in `leave` through
`mem`, the proof's memory, so its reads see what play left and its writes land where play
will read them. The view is RAM as the proof holds it, never a device: the device routes the
host's own I/O accesses by the port, which it reads through the view. jennings applies the
writes to the proof's memory as part of the call's transition, before the next entry's state
is taken, and the memo updates its state and invalidates what they change as for any store.
A device that writes through `mem` without `JN_WRITES_MEMORY` fails the run (`ValueError`).
Every address the host's code reads or writes is listed in `stats["devices"]["driver"]` as
`(addr, store)`, and `Facts.driver` joins them over the states.

A machine is *hosted* (`Machine.hosted()`) where a device gives the entry registers or
writes memory as calls leave. Runs without the machine (the taint routes, the certificate,
values replayed on flat RAM) do not stand for a hosted machine's calls, so they are not used
(awhbitahl's docs/devices.md).

Calls are frame-locked when the schedule puts every entry at the same phase of the devices
(a constant `period` equal to the frame, say, or a `next_entry` whose latency depends only
on where in the frame play returns). Their canonical states then repeat once play's
state repeats, and the closure can find the repeat.

## The CPU side

jennings' 6510 core runs whole instructions. With a machine, a bus adapter
(`jennings_core::device::DevBus`) sits under every other layer, and the CPU core calls it
before and after each instruction (`Bus::begin`/`Bus::settle`, compiled in only for a bus
whose `DEVICES` is true). This is CPU knowledge, the same for every machine.

### Cycles

Each data access reaches the device on the bus cycle the NMOS 6510 makes it, counted from
the instruction's first cycle (`jennings_core::timing`, generated from `cloudchaymber.isa`):

- A load's data read falls on the last cycle, after any page-crossing cycle. A store's write
  also falls on the last cycle.
- A read-modify-write reads on cycle `n - 3`, writes the old value back on `n - 2` (a dummy
  write, `JN_DUMMY`), and writes the new value on `n - 1`.
- Indexed modes make their dummy read of the unfixed address `(base & $FF00) | (addr & $FF)`:
  `abs,X`, `abs,Y` and `(zp),Y` reads when the page is crossed, and their stores and
  read-modify-writes always. `zp,X`, `zp,Y` and `(zp,X)` make their dummy read of the
  zero-page base. A dummy read reaches a device only when the address it falls on is one the
  device answers.
- The pointer bytes of `(zp),Y` fall on cycles 2 and 3, and those of `(zp,X)` on 3 and 4.
  Stack pushes and pulls, `JSR`, `RTS`, `RTI`, `BRK` and `JMP (ind)` fall on their documented
  cycles.
- Dummy fetches of opcode and operand bytes, and the dummy stack reads, are not passed to
  devices. Code and the stack are RAM in every proof. An opcode fetched from an answered
  address is read from the device, at the instruction's first cycle.

**Stolen cycles.** RDY halts the 6510 only on a read cycle, and write cycles always go ahead
(the 6510 never makes more than three in a row). For each instruction, with cycle types read
off the same table, each read cycle waits until `ready(t)`. The cycles waited are added to the
instruction's own, so they appear in `cpu.cycles` and in every per-call count. When
`busy(t0) >= t0 + n` the instruction runs with no stall and no per-cycle work. The answer is
held until the next device access.

### Free runs

`run_until(machine=m)` with a `Machine` runs on fresh instances, entered on the CPU's cycle
count. With `m.start()`, a `MachineRun`, the instances persist across runs and enter only on
the first; `save()` and `load()` checkpoint them ([replay.md](replay.md)).

## Tests

`jennings.machine` holds seven small devices: a latched register (reads give `$F0 | last
written`), a free-running counter (reads give the cycle phase modulo a period), a stealer
(holds RDY low for a fixed window of every frame), an interrupt timer whose
`next_entry` enters each call after the `JMP *` in progress when it wraps, so entries jitter
with where calls return, a one-shot `Timer` holding IRQ or NMI low until its register is
read, `ByteReady`, an SO edge every so many cycles, and `Port`, an 8-line port on a system's
wires. The tests check their contracts, the bus cycles each access falls on
(dummy accesses included), the call schedule, and the generated cycle table against
`cloudchaymber.isa` for every opcode. awhbitahl's orbits and proofs with a machine are tested on
them there.
