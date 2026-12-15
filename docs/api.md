# Import surface

## Top-level names

`import jennings` is cheap: the names below load their module on first access
(`jennings.EXPORTS` maps each name to its module).

| Name | Defined in |
| --- | --- |
| `MPU` | `jennings.devices.mpu6502` |
| `Assembler` | `jennings.assembler` |
| `Disassembler` | `jennings.disassembler` |
| `AddressParser` | `jennings.utils.addressing` |
| `ObservableMemory`, `NativeMemory` | `jennings.memory` |

The py65 module paths (`jennings.devices.mpu6502`, `jennings.utils.addressing`, ...) remain the
canonical homes; there are no alias modules. The opcode tables and their helpers are
`cloudchaymber.isa`'s, which jennings does not re-export.
