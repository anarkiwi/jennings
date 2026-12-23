# Import surface

## Top-level names

`import jennings` is cheap: the names below load their module on first access
(`jennings.EXPORTS` maps each name to its module).

| Name | Defined in |
| --- | --- |
| `MPU` | `jennings.devices.mpu6502` |
| `Assembler` | `jennings.assembler` |
| `AddressParser` | `jennings.utils.addressing` |
| `ObservableMemory`, `NativeMemory` | `jennings.memory` |

The py65 module paths (`jennings.devices.mpu6502`, `jennings.utils.addressing`, ...) remain the
canonical homes; there are no alias modules. The opcode tables and their helpers are
`cloudchaymber.isa`'s, which jennings does not re-export.

## Dynamic value provenance

`jennings.provenance.Values(history, accesses, ram, external=(), boundaries=()).origin(event)`
slices backwards from a non-dummy store by zero-based access index. Supply
complete, ordered structured arrays in one clock domain.

* `history` contains strictly increasing instruction start `cycle` and
  fetched `bytes` with opcode first. Include register-only instructions.
* `accesses` contains each data transfer's `cycle`, instruction start
  `start`, `addr`, `value`, `write` and `dummy`. Include stack and indirect
  pointer traffic. Omit instruction fetches.
* `ram` selects transfers to the same physical RAM by address. Mark ROM,
  device reads and other banks false. Supply intervening writes from
  other sources in `external`, ordered by `cycle` with an `addr` column.
* `boundaries` gives ordered hosted call start cycles. Register and branch
  dependencies stop at each entry. RAM definitions can cross entries.
  Include host RAM edits in `external` and start a fresh trace on reset.

Each key is a definition (history index, register or store slot).
Its inputs map to earlier definitions or None at the evidence boundary.
`("read", index)` selects an access and `("O", offset)` a fetched operand.
An empty result means the store could not be bound to a semantic slot.
An implicit stack or status update without a decoded definition ends that path.

By default the graph follows explicit values. Two independent options extend
`origin(event, addressed=True, control=True)`.

* `addressed` includes address operands, index registers, stack pointers
  and indirect pointer reads for loads and stores.
* `control` requires `history["pc"]` and the displacement byte of each
  conditional branch. A `"control"` input points to the active branch's
  `"PC"` definition, whose inputs explain its flag. Branch scope ends at
  the immediate postdominator or the hosted call boundary. This is an
  estimate from the observed PC graph with both conditional successors.
  Unseen successors are exits. Incomplete paths, shared subroutines and
  different code at the same PC can affect the inferred join.
