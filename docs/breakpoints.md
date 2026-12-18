# Breakpoints

`Breakpoints` (`jennings.devices.mpu6502`, `jennings_core::Breaks`) is the one set of stop
conditions on addresses the drivers take: execute breakpoints, and read and write
watchpoints over address ranges with value conditions. `run_until(breaks=...)` and
`run_to_rts_until(pc, acc, breaks, max_cycles)` check them natively.

```python
from jennings.devices.mpu6502 import MPU, Breakpoints

b = Breakpoints([0x1000, 0x2000], ranges=[(0xE000, 0x10000)])
b.watch(0xD011, write=True)                       # any write
b.watch(0x0400, 0x0800, read=True, value=0x20)    # a read of $20 from screen RAM
b.watch(0x02, write=True, value=0x80, mask=0x80)  # a write with bit 7 set
b.watch(0xFB, write=True, changed=True)           # a write that changes the byte
reason = mpu.run_until(breaks=b, max_cycles=10**6)
mpu.last_stop   # StopInfo(reason, pc, addr, value, cycle)
```

| Method | Stops |
|---|---|
| `Breakpoints(execute=(), ranges=())`, `execute(pc)`, `execute_range(lo, hi)` | before executing an instruction at the address (`"pc"`), the run's first included |
| `watch(lo, hi=None, read=False, write=False, value=None, mask=0xFF, unequal=False, changed=False)` | after an instruction that reads (`"read"`) or writes (`"write"`) a byte in `lo..hi` (`hi` defaults to `lo + 1`) for which `byte & mask == value & mask` (any byte when `value` is None), differing instead with `unequal`; with `changed`, a write must store a byte other than the one it replaces |

A watchpoint sees the data, stack, interrupt-vector and `JMP (ind)` pointer accesses, through
memory callbacks, a `Remap` and a `Machine`'s devices alike; opcode and operand fetches are
execute breakpoints' business. An instruction that meets one completes, and the run stops
after it. Only the first access to meet one in an instruction is reported.

`run_until(max_steps=n)` stops after `n` instructions (`"steps"`): `max_steps=1` is a
single step with every other condition checked. `max_cycles=n` stops once more than `n`
cycles have elapsed.

## The stop report

`mpu.last_stop` is the `StopInfo(reason, pc, addr, value, cycle)` of the last
`run_until` or `run_to_rts_until`:

| `reason` | `pc` | `addr`, `value` | `cycle` |
|---|---|---|---|
| `"pc"` | the breakpoint | the breakpoint, its opcode | the cycle count before the instruction |
| `"read"`, `"write"` | the instruction's start | the address accessed, the byte read or written | the cycle count at the access's bus cycle ([lines.md](lines.md#the-bus-cycle-of-an-access)) |
| any other | PC after the run | None | the cycle count after the run |

`b.hit` is the last breakpoint hit of a run on `b`, `(pc, addr, value, write, cycle)`, kept
until `b.clear_hit()`.

## Cost

A run with no `breaks` and no `max_steps` checks neither. Execute breakpoints
alone add one bitmap test per instruction. Watchpoints wrap the bus for that run only, adding
a bitmap test per data access; the condition is evaluated only for an address in a watched
range. `tools/bench.py` measures each: backends `(d)`, `(e)` and `(e')`.

## Rust

`Breaks` holds the execute set, the watches and the last hit. `Until { breaks, max_steps, .. }`
checks the execute breakpoints; a run on a `WatchBus::new(&mut bus, &breaks)` also stops on
watchpoints (`Stop::Read`, `Stop::Write`), recording the `Hit` in `breaks.hit()`.
`run_to_rts(cpu, bus, pc, acc, Some(&breaks), ..)` takes the same.
