# Design

jennings is a py65-compatible façade over a native 6510 core whose opcode semantics are
generated from cloudchaymber's P-Code ([native.md](native.md)).

## Layers

- **`jennings.devices.mpu6502.MPU`** — presents py65's MPU attribute/method
  surface (`Py65`: `a/x/y/sp/p/pc/memory/processorCycles`, `step/reset/irq/nmi`,
  `ByteAt/WordAt`, the `disassemble/instruct/cycletime/extracycles` tables) over the
  native `Core`. Its memory is a `NativeMemory`; `native_memory` makes one of any other.
- **`jennings.memory.ObservableMemory`** — original reimplementation of py65's
  observer memory. An MPU over one runs on `ObservableMemory.native()`, a `NativeMemory`
  over its subject with its read/write observers (and any subscribed later), so traps on a
  device's registers fire on the core's data accesses.
- **`jennings.disassembler` / `jennings.assembler`** — original reimplementations
  that consume the MPU `disassemble` table. Because that table is populated from
  `cloudchaymber.isa.OPCODES` (all 256 opcodes), illegal mnemonics decode and
  assemble with no special-casing.
  `Assembler.assemble_program(text, origin)` takes `;`/newline separated statements
  with labels (`name:` alone or before a statement) and returns
  `(bytes, {label: address})`. Labels work wherever an operand takes a number
  (`name`, `name+1`, `#<name`, `#>name`, branches, indexed, indirect). `.byte` and
  `.word` store comma separated values (numbers, labels, `<name`/`>name`) little endian;
  bare numbers are hex, as in operands (`+10` decimal, `%11` binary). Passes repeat
  until addresses agree, starting with every label at `origin`: an operand is zero page
  only while its label stays on page zero and addresses only move up, giving the
  smallest consistent layout. An undefined label raises `KeyError`, a duplicate
  `ValueError`, a branch beyond -128..127 `OverflowError`. `assemble(statement, pc)`
  is unchanged and still wraps out-of-range branches like py65.

## Why generated

cloudchaymber's P-Code executes all 256 opcodes byte- and cycle-exact (legal opcodes
cross-checked against py65; illegals against their NMS decompositions). Generating the core
from it — rather than porting 6502 semantics a third time — keeps jennings small and
inherits that validation; `tools/difftest.py` checks the core against the P-Code reference
(`tools/reference.py`) instruction by instruction.

## JAM

The 12 NMOS JAM/KIL opcodes lock up real hardware. `MPU.step()` detects them and
sets `mpu.jammed`, but — matching py65 and keeping cycle-bounded drivers safe — it
skips one byte and charges cycles rather than freezing `pc` (a frozen `pc` with a
frozen cycle counter defeats cycle caps and hangs run-to-RTS loops). Callers that
care about the lock-up can inspect `mpu.jammed`.

## Non-goals

The interactive `py65.monitor` is not reimplemented (no observed use).
