# jennings

A py65-compatible 6502/6510 MPU, assembler and disassembler with all 105 NMOS 6510 illegal
opcodes, executed byte- and cycle-exact on a native core. Drop-in for py65: change
`import py65…` to `import jennings…`.

Part of the stack described in deity-informant's [docs/stack.md](https://github.com/anarkiwi/deity-informant/blob/main/docs/stack.md).

## Install

```bash
pip install jennings          # wheels carry the native core; an sdist builds it (Rust)
pip install jennings[dev]     # + test/lint tooling and the P-Code reference's cloudchaymber
```

## Use

```python
from jennings.devices.mpu6502 import MPU
from jennings.memory import ObservableMemory
from jennings.disassembler import Disassembler
from jennings.assembler import Assembler

mpu = MPU(memory=ObservableMemory())     # same API as py65.devices.mpu6502.MPU
mpu.memory[0:2] = [0xAF, 0x10]           # LAX $10, an illegal py65 cannot run
mpu.step()                               # a, x <- mem[$10]; cycle-exact

Assembler(MPU()).assemble("SLO $20")     # [0x07, 0x20]
Assembler(MPU()).assemble_program("loop: DEX; BNE loop", 0x1000)  # (b"\xca\xd0\xfd", {"loop": 0x1000})
Disassembler(MPU()).instruction_at(pc)   # (len, "SLO $20")
```

| Module | What |
|---|---|
| `jennings.devices.mpu6502` | `MPU` on the native core: py65 surface, `run_until`/`run_to_rts` drivers that release the GIL, `save_state`/`load_state` ([docs/native.md](docs/native.md)) |
| `jennings.memory` | `NativeMemory` (banked pages, I/O, raster model, watches, data-access observers) and `ObservableMemory` |
| `jennings.machine` | device models answering a run's reads on their bus cycles, through a C ABI ([docs/devices.md](docs/devices.md)) |
| `jennings.acme` | ACME 0.97 sources assembled byte-identically, and `jennings-acme` ([docs/acme.md](docs/acme.md)) |
| `jennings.isa`, `jennings.opcodes` | opcode classes, the addresses an instruction touches, NMOS ADC/SBC; opcode, cycle and penalty tables |
| `jennings.testing` | the decimal-mode reference model for tests of other 6502 implementations |

Top-level names import lazily from `jennings` ([docs/api.md](docs/api.md)).

```python
from jennings.memory import NativeMemory
mem = NativeMemory(image)                 # 64 KiB, banked 4 KiB pages, watch sets
mem.io = (0xB000, 0xC000)                 # a 4 KiB-aligned I/O range: hooks answer there
mem.raster_model(0xB012, 0xB011, 7, 63, 312)  # counter, control (bit 8 in bit 7), cycles/line, lines
mpu = MPU(memory=mem)
mpu.run_to_rts(play, 0, 200_000)
```

## Command line

```bash
jennings dis prog.bin@0800 0810:0900 --source > g.a  # ACME source that reassembles
jennings xref rom.bin@e000 0300 --labels rom.lbl   # who reads/writes an address
jennings find prog.bin@1000 "8d ?? b4" --dis       # byte pattern search
jennings run prog.bin@1000 -D INIT=1000 -D PLAY=1003 --init --play 1000  # cycles, registers, changed memory
```

See [docs/cli.md](docs/cli.md).

## Compatibility

Mirrors the py65 API surface used in practice: `devices.mpu6502.MPU`
(`.step/.reset/.irq/.nmi`, `a/x/y/sp/p/pc/memory/processorCycles`, `ByteAt/WordAt`,
`disassemble/instruct/cycletime/extracycles`), `memory.ObservableMemory`,
`disassembler.Disassembler`, `assembler.Assembler`, `utils.addressing.AddressParser`. Every
legal opcode is checked against py65 and every illegal against its NMS decomposition. See
[docs/design.md](docs/design.md), [docs/illegal-opcodes.md](docs/illegal-opcodes.md) and
[docs/migrating-from-py65.md](docs/migrating-from-py65.md).

## Limitations

Decimal mode follows the NMOS 6502 (ADC, SBC, ARR, and RRA/ISC through them; no cycle
penalty), including the flags and invalid BCD digits (Bruce Clark, "Decimal Mode").
`py65.monitor` is not reimplemented.
