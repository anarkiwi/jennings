# Design

jennings is a py65-compatible façade over the deity-informant execution engine.

## Layers

- **`jennings.devices.mpu6502.MPU`** — presents py65's MPU attribute/method
  surface (`a/x/y/sp/p/pc/memory/processorCycles`, `step/reset/irq/nmi`,
  `ByteAt/WordAt`, the `disassemble/instruct/cycletime/extracycles` tables). It
  holds a `deity_informant.PcodeVM` and calls `PcodeVM.step(pc, cache, lift)` for
  each instruction. Registers are properties over `PcodeVM.reg`
  (`0-3` = A/X/Y/SP; `8-14` = C/Z/I/D/B/V/N); `p` packs/unpacks those flags.
- **`jennings.memory.ObservableMemory`** — original reimplementation of py65's
  observer memory. The MPU points the engine's memory (`vm.mem`) directly at the
  caller's object, so read/write observers (e.g. traps on a device's registers) fire on
  engine accesses. `vm.volatile` is forced off, so reads are plain RAM.
- **`jennings.disassembler` / `jennings.assembler`** — original reimplementations
  that consume the MPU `disassemble` table. Because that table is populated from
  deity-informant's `OPS` (all 256 opcodes), illegal mnemonics decode and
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

## Why a façade

deity-informant's lifter + VM already execute all 256 opcodes byte- and
cycle-exact (legal opcodes cross-checked against py65; illegals validated by NMS
decomposition and against sidplayfp). Reusing it — rather than porting 6502
semantics a third time — keeps jennings small and inherits that validation.

## JAM

The 12 NMOS JAM/KIL opcodes lock up real hardware. `MPU.step()` detects them and
sets `mpu.jammed`, but — matching py65 and keeping cycle-bounded drivers safe — it
skips one byte and charges cycles rather than freezing `pc` (a frozen `pc` with a
frozen cycle counter defeats cycle caps and hangs run-to-RTS loops). Callers that
care about the lock-up can inspect `mpu.jammed`.

## Non-goals

The interactive `py65.monitor` is not reimplemented (no observed use).
