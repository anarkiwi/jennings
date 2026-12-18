# Migrating from py65

jennings mirrors py65's module layout, so migration is a mechanical import swap:

```python
from py65.devices.mpu6502 import MPU        # ->  from jennings.devices.mpu6502 import MPU
from py65.memory import ObservableMemory    # ->  from jennings.memory import ObservableMemory
from py65.disassembler import Disassembler  # ->  dejennings.insn_text(mem, pc, upper=True)
from py65.assembler import Assembler        # ->  from jennings.assembler import Assembler
from py65.utils.addressing import AddressParser  # -> from jennings.utils.addressing ...
```

Then replace the `py65` dependency with `jennings` in `pyproject.toml` /
`requirements.txt`. Its wheels carry the native core; an sdist builds it with a Rust
toolchain.

## Behavioural differences

- **Illegal opcodes now execute.** Code that relied on py65 silently skipping an
  illegal (a 2-byte, 0-cycle no-op) will instead run it. This is the point of the
  migration, but audit any code that fed py65 illegal bytes expecting a skip.
- **Ad-hoc illegal patches become obsolete.** Any local monkey-patch that mutated
  `mpu.instruct` / `mpu.cycletime` to add illegals (e.g. a `patch_illegals()`
  helper) should be deleted — jennings has them built in, and mutating those
  tables has no effect on execution.
- **Memory runs natively.** The MPU runs on a `NativeMemory`: a writable 64 KiB `bytearray`
  is shared, so the caller sees the MPU's writes; a `list` (py65's default) is copied, so read
  and write `mpu.memory` instead. An `ObservableMemory` keeps its observers.
- **Interrupt and SO inputs.** `irq()` and `nmi()` behave as py65's. For hardware timing,
  `set_irq`/`set_nmi` hold the lines, polled where the 6502 polls them, and `so()` is an SO
  edge, in place of `mpu.p |= 0x40` ([lines.md](lines.md)).
- **Cycle of an access.** Inside a callback `mpu.processorCycles` is the count at the
  instruction's start, as in py65; `mpu.access_cycle` adds the access's own bus cycle.
- **`py65.monitor` is not provided.**

## nybulah's drive simulator

`tools/nybulah_sim.py` runs nybulah's drive-simulator tests on py65 and on jennings and
compares the outcomes; see [nybulah.md](nybulah.md).
