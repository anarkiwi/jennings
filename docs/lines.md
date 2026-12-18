# Interrupt lines, SO and chip variants

The NMOS 6510's IRQ, NMI and SO inputs, the bus cycle of each access as callbacks see it, and
two settings that differ between chips: the constant ANE and LXA use, and what JAM does.

## Lines

| Input | Kind | Effect |
|---|---|---|
| IRQ | level, wired-OR of up to 32 sources | taken at an instruction's poll point while held low and I is clear |
| NMI | edge | each falling edge is taken once at the next poll point, whatever I |
| SO | edge | each falling edge sets V |

`irq()` and `nmi()` stay py65's: they take the interrupt at once (`irq()` drops it when I is
set). The lines are the hardware model:

```python
mpu.set_irq(True, source=3)   # source 3 holds IRQ low; mpu.irq_sources == 0b1000
mpu.set_irq(False, source=3)  # released; the line is high once every source is
mpu.set_nmi(True)             # a falling edge, taken once; hold it, then release it
mpu.set_nmi(False)
mpu.so()                      # an SO falling edge: V is set
mpu.irq_line, mpu.nmi_line    # the levels the host holds
```

### The poll point

An instruction polls the lines at the start of its last cycle: the line levels on its
second-to-last cycle decide whether the interrupt sequence follows it. A step then runs the
instruction and the 7-cycle sequence (pushes on cycles 2 to 4, the vector on 5 and 6, as
`BRK`), and its cycles include both. The handler's first instruction always runs before
another interrupt is taken.

- A 2-cycle instruction polls on its first cycle.
- A taken branch that stays in its page polls on its first cycle, not its third, so an
  interrupt raised in its last two cycles waits for the next instruction. A taken branch that
  crosses a page polls on its third ([evidence](#taken-branches)).
- `CLI`, `SEI` and `PLP` poll with I as it was before them: after `CLI` one more instruction
  runs before a held IRQ is taken, and an IRQ held during `SEI` is taken after it with I set
  in the pushed P. `RTI` polls with the I it pulls, so a held IRQ re-enters at once.
- A JAM that halts (below) takes no interrupt.

A line changed between steps takes effect on the cycle count it is changed at. A line
changed from a callback takes effect on the cycle of the access the callback is called for
([below](#the-bus-cycle-of-an-access)): raised by a store on the instruction's last cycle, it
is seen by the next instruction's poll, not this one's. An SO edge or a line change from a
callback is applied after the instruction in progress.

`reset()` keeps the levels the host holds and drops an NMI edge not yet taken.

### Taken branches

On the NMOS 6502, a taken branch that stays in its page polls only before its second cycle,
so an IRQ first seen on its second or third cycle is taken after the instruction that
follows. A taken branch that crosses a page polls again before its fourth.

- **Hardware:** blargg's `cpu_interrupts_v2` test ROM, sub-test `5-branch_delays_irq`, runs on
  the NES's 2A03, an NMOS 6502 core. Its readme tabulates the same sweep as hardware gives it.
  - The IRQ comes after a taken in-page `BCC` for 2 cycles, and after the `LDA $100` that
    follows for 5 (4 plus the delayed one).
  - It comes after a page-crossing `BCC` for 4 cycles, and after a `BCS` not taken for 2.

  The NESdev wiki's *CPU interrupts* page describes the polling ("not polled before the
  third cycle on a taken branch" that stays in its page).
- **VICE:** x64sc 3.10 models it. `interrupt_check_irq_delay` in `mainc64cpu.c` needs one
  more cycle of IRQ delay after a branch that `BRANCH` in `6510core.c` marks with
  `OPCODE_DELAYS_INTERRUPT` (taken, no page cross).
- **Measured:** a sweep was run on x64sc 3.10 (PAL, screen and sprites off, so no cycles
  stolen). CIA 1 timer A raised IRQ one cycle later on each run, across
  `LDA #1 / BNE +0 / NOP ...`. The pushed PC put the IRQ after the branch for 2
  consecutive cycles and after the next `NOP` for 3. With `BIT $02` in the branch's place,
  it came after the `BIT` for 3 cycles. These counts do not depend on where an emulator
  starts counting cycles.

jennings gives the same counts. `test_an_irq_swept_across_a_branch_is_taken_after_it_on_as_many_cycles_as_on_x64sc`
holds the in-page branch, a branch not taken, a 3-cycle instruction and a page-crossing
branch to them. A CPU core that takes an IRQ raised on the second cycle of an in-page taken
branch right after the branch differs from hardware and from x64sc.

### Lines from devices

A device of a [machine](devices.md) drives lines through its `lines(t)` operation
([ABI 2](devices.md#lines)): IRQ and NMI levels on cycle `t`, and whether an SO edge fell
since it was last asked. `run_until(machine=...)` runs the CPU with the machine's devices
answering their addresses and driving the lines. A device's lines are read once before each
instruction for SO edges, and once at its poll point for IRQ, NMI and later SO edges, before
any access the device answers on the instruction's last cycle, so every device sees its calls
in cycle order. An SO edge on or before an instruction's first cycle sets V before it runs;
a later one sets V after it. An NMI from a device is a level sampled at poll points: a pulse
that falls and rises between two of them is not seen.

In Rust, `Cpu::lines` holds the host's lines (`Lines::set_irq`, `Lines::set_nmi`), `Cpu::so`
sets V, and a bus gives device lines through `Bus::drives`/`Bus::lines` (`DevBus` asks its
machine's devices). A bus whose host changes lines while the CPU runs sets
`Bus::HOST_LINES` and applies them in `Bus::host_lines` after each instruction.
`Cpu::save_lines`/`load_lines` carry the lines, the opcode, the ANE/LXA constant and the JAM
settings, which `Cpu::save_state` leaves out.

## The bus cycle of an access

Inside a read, write or observer callback, `mpu.access_offset` is the bus cycle of the access
it is called for, counted from the instruction's first (the opcode fetch is cycle 0, the
instruction's last cycle its cycles less one), and `mpu.access_cycle` is
`mpu.processorCycles` (the count at the instruction's start) plus it. Outside a callback both
are None. The cycles are the NMOS 6510's, as a machine's devices see them
([devices.md](devices.md#cycles)):

| Access | Cycle |
|---|---|
| a load or store of `abs`, `zp` and their indexed forms | the last; an indexed read that crosses a page one later |
| a read-modify-write | the read on `n - 3`, the write on `n - 1` |
| the pointer bytes of `(zp),Y` / `(zp,X)` | 2 and 3 / 3 and 4 |
| a push / pull | 2 / 3 |
| `JSR` pushes, `RTS` pulls, `RTI` pulls | 3 and 4; 3 and 4; 3, 4 and 5 |
| an interrupt sequence or `BRK` | pushes on 2, 3 and 4, the vector on 5 and 6 |

An access of an address the instruction reads both as a pointer byte and as data is placed on
the pointer's cycle.

## ANE and LXA

`ANE #imm` gives `(A | magic) & X & imm` and `LXA #imm` gives `(A | magic) & imm` into A and X.
`magic` is the chip's: `$EE` on most NMOS 6510s (`MAGIC`), `$FF` or `$00` on others.
`MPU(magic=0xFF)`, or `mpu.magic = 0x00` at any time; `reset()` keeps it.

## JAM

By default a JAM sets `jammed`, records its PC in `jam_pc` and skips a byte, so drivers do not
hang. `MPU(jam_halts=True)` (or `mpu.jam_halts = True`) halts the CPU instead, as the chip
does: PC stays on the JAM, every later step runs it again, and no interrupt is taken until
`reset()`. `run_until` stops with `"jam"` either way unless `stop_on_jam=False`. `reset()`
clears `jammed` and `jam_pc` and keeps `jam_halts`.
