"""The CPU's IRQ, NMI and SO inputs, JAM halting, ANE/LXA's constant and the bus cycle of each
access (docs/lines.md)."""

import pytest

from jennings import machine as M
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU, Breakpoints
from jennings.memory import NativeMemory

ORG, IRQ_AT, NMI_AT = 0x1000, 0x2000, 0x3000
I_FLAG, V_FLAG = 0x04, 0x40


def image(prog, handlers=("NOP", "NOP")):
    """64 KiB with ``prog`` at :data:`ORG`, the IRQ and NMI handlers and their vectors; and the
    program's labels."""
    asm = Assembler(MPU())
    mem = bytearray(0x10000)
    code, labels = asm.assemble_program(prog, ORG)
    mem[ORG : ORG + len(code)] = code
    for at, src in zip((IRQ_AT, NMI_AT), handlers):
        body, _ = asm.assemble_program(src, at)
        mem[at : at + len(body)] = body
    mem[0xFFFA:0xFFFC] = NMI_AT.to_bytes(2, "little")
    mem[0xFFFE:0x10000] = IRQ_AT.to_bytes(2, "little")
    return mem, labels


def cpu(prog, handlers=("NOP", "NOP"), **kw):
    mem, labels = image(prog, handlers)
    mpu = MPU(memory=NativeMemory(bytes(mem)), **kw)
    mpu.pc = ORG
    return mpu, labels


def test_an_so_edge_sets_v_and_ends_a_bvc_loop():
    mpu, _ = cpu("CLV\nloop: BVC loop\nNOP")
    mpu.step()
    for _ in range(3):
        mpu.step()
        assert mpu.pc == ORG + 1
    mpu.so()
    assert mpu.p & V_FLAG
    mpu.step()
    assert mpu.pc == ORG + 3


def test_irq_is_a_level_taken_after_the_next_instruction():
    mpu, _ = cpu("NOP\nNOP")
    mpu.set_irq()
    assert mpu.irq_line
    mpu.step()
    assert mpu.pc == IRQ_AT and mpu.processorCycles == 2 + 7 and mpu.steps == 1
    assert mpu.p & I_FLAG
    assert [mpu.memory[0x1FF], mpu.memory[0x1FE]] == [0x10, 0x01]
    assert mpu.memory[0x1FD] & 0x30 == 0x20


def test_a_masked_irq_waits_and_cli_unmasks_after_the_next_instruction():
    mpu, _ = cpu("CLI\nNOP\nNOP")
    mpu.p |= I_FLAG
    mpu.set_irq()
    mpu.step()
    assert mpu.pc == ORG + 1, "CLI polls with I as it was"
    mpu.step()
    assert mpu.pc == IRQ_AT


def test_an_irq_after_sei_is_taken_with_i_pushed_set():
    mpu, _ = cpu("SEI\nNOP")
    mpu.set_irq()
    mpu.step()
    assert mpu.pc == IRQ_AT
    assert mpu.memory[0x1FD] & I_FLAG


def test_rti_unmasks_at_once_so_a_held_irq_reenters():
    mpu, _ = cpu("NOP\nNOP", handlers=("RTI", "NOP"))
    mpu.set_irq()
    mpu.step()
    assert mpu.pc == IRQ_AT
    mpu.step()
    assert mpu.pc == IRQ_AT and mpu.memory[0x1FE] == 0x01
    mpu.set_irq(False)
    mpu.step()
    assert mpu.pc == ORG + 1


def test_irq_is_the_wired_or_of_its_sources():
    mpu, _ = cpu("NOP")
    mpu.set_irq(True, 0)
    mpu.set_irq(True, 3)
    mpu.set_irq(False, 0)
    assert mpu.irq_line and mpu.irq_sources == 8
    mpu.set_irq(False, 3)
    assert not mpu.irq_line
    with pytest.raises(ValueError):
        mpu.set_irq(True, 32)


def test_nmi_takes_each_falling_edge_once_whatever_i():
    mpu, _ = cpu("NOP\nNOP\nNOP", handlers=("NOP", "NOP\nNOP\nNOP"))
    mpu.p |= I_FLAG
    mpu.set_nmi()
    assert mpu.nmi_line
    mpu.step()
    assert mpu.pc == NMI_AT
    mpu.step()
    assert mpu.pc == NMI_AT + 1, "a held NMI is not taken again"
    mpu.set_nmi(False)
    mpu.set_nmi(True)
    mpu.step()
    assert mpu.pc == NMI_AT


def test_reset_keeps_held_lines_and_drops_an_untaken_nmi_edge():
    mpu, _ = cpu("NOP")
    mpu.set_irq()
    mpu.set_nmi()
    mpu.reset()
    mpu.pc = ORG
    mpu.p |= I_FLAG
    assert mpu.irq_line and mpu.nmi_line
    mpu.step()
    assert mpu.pc == ORG + 1


def _offsets(prog, addrs, read=True, write=True, **regs):
    """``(op, offset, cycle)`` per callback over ``addrs`` while ``prog`` steps once, and the
    MPU."""
    mpu, _ = cpu(prog)
    for k, v in regs.items():
        setattr(mpu, k, v)
    seen = []

    def note(kind):
        def cb(_addr, _value=None):
            seen.append((kind, mpu.access_offset, mpu.access_cycle))

        return cb

    if read:
        mpu.memory.subscribe_to_read(addrs, note("r"))
    if write:
        mpu.memory.subscribe_to_write(addrs, note("w"))
    mpu.processorCycles = 100
    mpu.step()
    return seen, mpu


@pytest.mark.parametrize(
    "prog,addrs,regs,want",
    [
        ("LDA $4000", [0x4000], {}, [("r", 3)]),
        ("STA $4000", [0x4000], {}, [("w", 3)]),
        ("LDA $40F0,X", [0x4110], {"x": 0x20}, [("r", 4)]),
        ("LDA $4000,X", [0x4020], {"x": 0x20}, [("r", 3)]),
        ("STA $4000,X", [0x4020], {"x": 0x20}, [("w", 4)]),
        ("INC $4000", [0x4000], {}, [("r", 3), ("w", 5)]),
        ("INC $40", [0x40], {}, [("r", 2), ("w", 4)]),
        ("LDA ($80),Y", [0x80, 0x81], {}, [("r", 2), ("r", 3)]),
        ("PHA", [0x1FF], {}, [("w", 2)]),
        ("JSR $2000", [0x1FF, 0x1FE], {}, [("w", 3), ("w", 4)]),
    ],
)
def test_each_access_reports_its_bus_cycle(prog, addrs, regs, want):
    seen, _ = _offsets(prog, addrs, **regs)
    assert [(k, off) for k, off, _ in seen] == want
    assert all(cyc == 100 + off for _, off, cyc in seen)


def test_the_access_cycle_is_none_outside_a_callback():
    mpu, _ = cpu("NOP")
    assert mpu.access_offset is None and mpu.access_cycle is None


def test_an_interrupt_sequence_accesses_on_brks_cycles():
    mpu, _ = cpu("NOP")
    got = []
    mpu.memory.subscribe_to_write([0x1FF, 0x1FE, 0x1FD], lambda a, v: got.append(mpu.access_offset))
    mpu.memory.subscribe_to_read([0xFFFE, 0xFFFF], lambda a: got.append(mpu.access_offset))
    mpu.set_irq()
    mpu.step()
    assert got == [2, 3, 4, 5, 6]


def test_a_line_raised_after_the_poll_point_waits_one_instruction():
    mpu, _ = cpu("STA $4000\nNOP\nNOP")
    mpu.memory.subscribe_to_write([0x4000], lambda a, v: mpu.set_irq())
    mpu.step()
    assert mpu.pc == ORG + 3, "STA polls on its third cycle, before its write"
    mpu.step()
    assert mpu.pc == IRQ_AT


def test_a_line_raised_before_the_poll_point_is_taken_after_its_instruction():
    mpu, _ = cpu("LDA ($80),Y\nNOP")
    mpu.memory.subscribe_to_read([0x80], lambda a: mpu.set_irq())
    mpu.step()
    assert mpu.pc == IRQ_AT


def test_an_nmi_edge_from_a_callback_and_so_after_the_instruction():
    mpu, _ = cpu("STA $4000\nNOP\nNOP")

    def hit(_a, _v):
        mpu.set_nmi()
        mpu.so()

    mpu.memory.subscribe_to_write([0x4000], hit)
    mpu.step()
    assert mpu.pc == ORG + 3 and mpu.p & V_FLAG
    mpu.step()
    assert mpu.pc == NMI_AT


def run_on(prog, devices, stop, max_cycles=200):
    """Run ``prog`` with ``devices`` until PC reaches ``stop``; the PCs executed and the cycle
    count there."""
    mem, labels = image(prog)
    mpu = MPU(memory=NativeMemory(bytes(mem)))
    mpu.pc = ORG
    reason, trace = mpu.run_until(
        max_cycles=max_cycles,
        breaks=Breakpoints([labels.get(stop, stop) if isinstance(stop, str) else stop]),
        trace=True,
        machine=M.Machine(devices, period=1000),
    )
    assert reason == "pc"
    return list(trace.pc), mpu


BRANCH = "CLI\nLDA #1\nBNE next\nnext: NOP\nNOP"


@pytest.mark.parametrize("due,last", [(4, ORG + 3), (5, ORG + 5)])
def test_a_taken_branch_in_its_page_polls_before_its_operand(due, last):
    pcs, mpu = run_on(BRANCH, [M.Timer(0xB000, due)], IRQ_AT)
    assert pcs[-1] == last
    assert mpu.processorCycles == {ORG + 3: 7, ORG + 5: 9}[last] + 7


@pytest.mark.parametrize(
    "op,fill,runs",
    [
        ("BNE tgt", 0, (2, 3)),
        ("BEQ tgt", 0, (2, 2)),
        ("BIT $02", 0, (3, 2)),
        ("BNE tgt", 0xF6, (4, 2)),
    ],
)
def test_an_irq_swept_across_a_branch_is_taken_after_it_on_as_many_cycles_as_on_x64sc(
    op, fill, runs
):
    """Raise IRQ one cycle later each run and count the runs taking it after ``br``, then
    after the instruction following: counts of consecutive cycles, independent of where any
    emulator starts its cycle numbering. A taken branch that stays in its page gives one
    cycle fewer than an instruction of its length (``BIT``) and the next instruction one
    more; one that crosses a page polls as a 4-cycle instruction. x64sc 3.10 gives the same
    counts for the in-page branch, ``BIT`` and ``NOP`` with CIA 1 timer A (docs/lines.md)."""
    prog = f"CLI\nLDA #1\nJMP br\n{'NOP\n' * fill}br: {op}\nNOP\nNOP\ntgt: NOP\nNOP\nNOP"
    _, labels = image(prog)
    br = labels["br"]
    after = labels["tgt"] if op.startswith("BNE") else br + 2
    last = [run_on(prog, [M.Timer(0xB000, due)], IRQ_AT)[0][-1] for due in range(2, 20)]
    assert (last.count(br), last.count(after)) == runs
    assert last.index(after) == last.index(br) + runs[0]


@pytest.mark.parametrize("due,last", [(5, ORG + 3), (6, ORG + 5)])
def test_a_three_cycle_instruction_polls_on_its_second(due, last):
    pcs, _ = run_on("CLI\nLDA #1\nLDA $10\nNOP\nNOP", [M.Timer(0xB000, due)], IRQ_AT)
    assert pcs[-1] == last


def test_a_device_held_irq_is_acknowledged_by_its_read():
    prog = "CLI\nloop: JMP loop"
    mem, _ = image(prog, handlers=("LDA $B000\nRTI", "NOP"))
    mpu = MPU(memory=NativeMemory(bytes(mem)))
    mpu.pc = ORG
    reason, trace = mpu.run_until(
        max_cycles=100, trace=True, machine=M.Machine([M.Timer(0xB000, 10)], period=1000)
    )
    assert reason == "cycles"
    assert list(trace.pc).count(IRQ_AT) == 1


def test_a_device_nmi_is_taken_once_with_i_set():
    pcs, _ = run_on("SEI\nloop: JMP loop", [M.Timer(0xB000, 20, M.LINE_NMI)], NMI_AT)
    assert pcs.count(NMI_AT) == 0 and len(pcs) > 3


@pytest.mark.parametrize("edge,exit_at", [(9, 13), (11, 13), (12, 16)])
def test_a_device_so_edge_sets_v_for_the_instructions_after_it(edge, exit_at):
    prog = "CLV\nloop: BVC loop\ndone: NOP"
    _, mpu = run_on(prog, [M.ByteReady(0xB000, 1000, edge)], "done")
    assert mpu.processorCycles == exit_at


def test_jam_skips_a_byte_and_reports_its_pc():
    mpu, _ = cpu("NOP\nJAM\nNOP")
    assert mpu.jam_pc is None
    mpu.step()
    mpu.step()
    assert mpu.jammed and mpu.jam_pc == ORG + 1 and mpu.pc == ORG + 2


def test_a_halting_jam_stays_put_ignores_interrupts_until_reset():
    mpu, _ = cpu("NOP\nJAM\nNOP", jam_halts=True)
    mpu.pc = ORG
    assert mpu.run_until(max_cycles=100) == "jam"
    assert mpu.jam_pc == ORG + 1 and mpu.pc == ORG + 1
    mpu.set_irq()
    mpu.set_nmi()
    mpu.irq()
    mpu.nmi()
    before = mpu.processorCycles
    mpu.step()
    assert mpu.pc == ORG + 1 and mpu.processorCycles > before
    assert mpu.run_until(max_cycles=20, stop_on_jam=False) == "cycles"
    mpu.reset()
    assert not mpu.jammed and mpu.jam_pc is None and mpu.jam_halts


@pytest.mark.parametrize("magic", [0xEE, 0xFF, 0x00])
def test_ane_and_lxa_or_the_chips_constant_into_a(magic):
    mpu, _ = cpu("ANE #$FF\nLXA #$FF", magic=magic)
    mpu.reset()
    mpu.pc = ORG
    assert mpu.magic == magic
    mpu.a, mpu.x = 0x00, 0xFF
    mpu.step()
    assert mpu.a == magic
    mpu.a = 0x00
    mpu.step()
    assert mpu.a == mpu.x == magic


def test_the_constant_can_change_between_instructions():
    mpu, _ = cpu("ANE #$0F")
    mpu.magic = 0x1FF
    assert mpu.magic == 0xFF
    mpu.a, mpu.x = 0, 0xFF
    mpu.step()
    assert mpu.a == 0x0F


def test_a_machine_runs_without_a_remap_on_plain_memory():
    mpu, _ = cpu("NOP")
    mach = M.Machine([M.Timer(0xB000, 5)], period=1000)
    remap = pytest.importorskip("jennings.devices.mpu6502").Remap({}, ())
    with pytest.raises(ValueError):
        mpu.run_until(max_cycles=10, machine=mach, remap=remap)
    mpu.memory.subscribe_to_read([0x4000], lambda a: None)
    with pytest.raises(ValueError):
        mpu.run_until(max_cycles=10, machine=mach)
