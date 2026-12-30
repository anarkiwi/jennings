"""NMOS 6502 / 6510 CPU with first-class illegal-opcode support.

A py65-compatible ``MPU`` on the native core: all 256 opcodes (incl. the 105 NMOS 6510
illegals py65 stubs) execute byte- and cycle-exact, and the :meth:`MPU.run_until` drivers
release the GIL. Drop-in for ``py65.devices.mpu6502.MPU``; its memory is a
:class:`~jennings.memory.NativeMemory` (:func:`native_memory` makes one of any other).
"""

from collections import namedtuple

from deity_informant_6502.isa import CYCLES, EXTRA, MODE_TOKEN, OPCODES

from jennings.memory import NativeMemory, ObservableMemory
from jennings.profile import TraceProfile

# pylint: disable-next=import-error,no-name-in-module
from jennings._core import Breakpoints, Cancel, Core, Remap

#: The PC the RTS of a call's own frame returns to: one past the return ``run_to_rts`` pushes.
HOME = 0x0002
#: The constant ANE and LXA OR into A on most NMOS 6510s; others show ``0xFF`` or ``0x00``.
MAGIC = 0xEE
#: Line bits a device's ``lines(t)`` gives and its ``drives`` names (docs/devices.md#lines).
LINE_IRQ, LINE_NMI, LINE_SO = 1, 2, 4

#: Why a run stopped (:attr:`MPU.last_stop`): its reason, the PC, a breakpoint hit's address
#: and value (else None), and the cycle count (a watchpoint's: that of the access's bus cycle).
StopInfo = namedtuple("StopInfo", "reason pc addr value cycle")

__all__ = [
    "MPU",
    "Py65",
    "NativeMPU",
    "Remap",
    "Breakpoints",
    "StopInfo",
    "Cancel",
    "Trace",
    "HOME",
    "MAGIC",
    "LINE_IRQ",
    "LINE_NMI",
    "LINE_SO",
    "native_memory",
]


def native_memory(memory=None):
    """``memory`` as a :class:`NativeMemory`: itself, a new one for None, one sharing a writable
    buffer of the whole address space, an ``ObservableMemory``'s with its observers, else a copy."""
    if isinstance(memory, NativeMemory):
        return memory
    if memory is None:
        return NativeMemory()
    if isinstance(memory, ObservableMemory):
        return memory.native()
    try:
        return NativeMemory(memory, share=True)
    except (TypeError, ValueError, BufferError):
        return NativeMemory(bytes(memory[:0x10000]))


def _disassemble_table():
    tbl = [("???", "imp")] * 256
    for op, (mn, mode) in OPCODES.items():
        tbl[op] = (mn, MODE_TOKEN[mode])
    return tbl


def _instruct_table():
    """py65-compatible ``instruct`` table for read-introspection only.

    Every opcode is implemented (none is ``inst_not_implemented``); execution
    runs through the validated engine, so these are never dispatched.
    """
    tbl = []
    for op in range(256):

        def _inst(self, _op=op):  # pragma: no cover - never dispatched
            raise NotImplementedError("MPU.instruct is introspection-only")

        _inst.__name__ = "inst_0x%02x" % op
        tbl.append(_inst)
    return tbl


def _core_reg(name, mask):
    def get(self):
        return getattr(self._core, name)

    def put(self, v):
        setattr(self._core, name, v & mask)

    return property(get, put)


class Trace:
    """Per-instruction record from a traced run: one row per executed instruction.

    ``pc`` (uint16) and ``cycles`` (uint64) are those at the instruction's start;
    ``a``, ``x``, ``y``, ``sp``, ``p`` (uint8, after it) are None unless ``regs`` was
    asked for. Each column is a read-only :class:`memoryview`, so ``numpy.asarray``
    wraps it without a copy.
    """

    def __init__(self, pc, cycles, regs):
        self.pc = memoryview(pc).cast("H")
        self.cycles = memoryview(cycles).cast("Q")
        self.a, self.x, self.y, self.sp, self.p = (
            (memoryview(c) for c in regs) if regs else (None,) * 5
        )

    def __len__(self):
        return len(self.pc)

    def profile(self, sp0, end):
        """Instruction counts and call costs for this register trace (requires NumPy)."""
        return TraceProfile(self.pc, self.cycles, self.sp, sp0, end)


class Py65:
    """py65's ``MPU`` surface every engine shares: flag and vector constants, the opcode tables,
    the masks its widths give and memory peeks. A subclass gives the registers, ``_memory``,
    ``step`` and ``reset``."""

    RESET = 0xFFFC
    NMI = 0xFFFA
    IRQ = 0xFFFE

    NEGATIVE = 128
    OVERFLOW = 64
    UNUSED = 32
    BREAK = 16
    DECIMAL = 8
    INTERRUPT = 4
    ZERO = 2
    CARRY = 1

    BYTE_WIDTH = 8
    BYTE_FORMAT = "%02x"
    ADDR_WIDTH = 16
    ADDR_FORMAT = "%04x"

    disassemble = _disassemble_table()
    instruct = _instruct_table()
    cycletime = list(CYCLES)
    extracycles = list(EXTRA)

    a = x = y = sp = p = pc = 0
    _memory = ()

    def __init__(self):
        """Name the CPU, derive py65's masks from its widths and clear the cycle extras."""
        self.name = "6510"
        self.byteMask = (1 << self.BYTE_WIDTH) - 1
        self.addrMask = (1 << self.ADDR_WIDTH) - 1
        self.addrHighMask = self.byteMask << self.BYTE_WIDTH
        self.spBase = 1 << self.BYTE_WIDTH
        self.excycles = 0
        self.addcycles = False

    def ByteAt(self, addr):
        return self._memory[addr & self.addrMask]

    def WordAt(self, addr):
        return self.ByteAt(addr) + (self.ByteAt((addr + 1) & self.addrMask) << self.BYTE_WIDTH)

    def ProgramCounter(self):
        return self.pc

    def reprformat(self):
        return "%s PC  AC XR YR SP NV-BDIZC\n%s: %04x %02x %02x %02x %02x %s"

    def __repr__(self):
        flags = bin(self.p)[2:].rjust(self.BYTE_WIDTH, "0")
        indent = " " * (len(self.name) + 2)
        return self.reprformat() % (
            indent,
            self.name,
            self.pc,
            self.a,
            self.x,
            self.y,
            self.sp,
            flags,
        )


class MPU(Py65):  # pylint: disable=too-many-public-methods
    """The CPU on the native core over a :class:`NativeMemory` (:func:`native_memory` of
    ``memory``). Watch callbacks see the registers as at the start of the executing
    instruction and may set ``stop``. ``magic`` is the constant ANE and LXA OR into A;
    ``jam_halts`` stops the CPU on a JAM instead of skipping a byte (docs/lines.md)."""

    native = True

    def __init__(self, memory=None, pc=0x0000, *, magic=MAGIC, jam_halts=False):
        super().__init__()
        memory = native_memory(memory)
        self._core = Core(memory)
        self._memory = memory
        self.start_pc = pc
        self.magic = magic
        self.jam_halts = jam_halts
        self.reset()

    @property
    def memory(self):
        return self._memory

    @memory.setter
    def memory(self, mem):
        if mem is not self._memory:
            raise TypeError("the native core's memory is fixed at construction")

    @property
    def bus_dummies(self):
        """Always clear: the core's bus sees data accesses only; a machine places the dummy
        accesses on their bus cycles."""
        return False

    @bus_dummies.setter
    def bus_dummies(self, v):
        if v:
            raise ValueError("the native core makes no dummy bus accesses")

    a = _core_reg("a", 0xFF)
    x = _core_reg("x", 0xFF)
    y = _core_reg("y", 0xFF)
    sp = _core_reg("sp", 0xFF)
    p = _core_reg("p", 0xFF)
    pc = _core_reg("pc", 0xFFFF)
    processorCycles = _core_reg("cycles", (1 << 64) - 1)

    @property
    def native_core(self):
        """The ``jennings._core.Core`` this MPU wraps, for a ``jennings.system.System``."""
        return self._core

    @property
    def steps(self):
        """Instructions executed since reset; in a watch callback, the executing one's index."""
        return self._core.steps

    @steps.setter
    def steps(self, v):
        self._core.steps = v

    @property
    def jammed(self):
        return self._core.jammed

    @jammed.setter
    def jammed(self, v):
        self._core.jammed = bool(v)

    @property
    def magic(self):
        """The constant ANE and LXA OR into A (:data:`MAGIC`, ``0xFF`` or ``0x00``)."""
        return self._core.magic

    @magic.setter
    def magic(self, v):
        self._core.magic = v & 0xFF

    @property
    def jam_halts(self):
        """Whether a JAM halts the CPU on it (PC left there, no interrupt taken until
        :meth:`reset`) instead of skipping a byte."""
        return self._core.jam_halts

    @jam_halts.setter
    def jam_halts(self, v):
        self._core.jam_halts = bool(v)

    @property
    def jam_pc(self):
        """The PC of the last JAM executed since reset, else None."""
        return self._core.jam_pc

    @property
    def access_offset(self):
        """In a callback, the bus cycle of its access counted from the instruction's first
        (0 the opcode fetch, the instruction's cycles less one its last); else None."""
        return self._core.access_offset

    @property
    def access_cycle(self):
        """In a callback, the cycle count of its access's bus cycle (:attr:`processorCycles`
        at the instruction's start plus :attr:`access_offset`); else None."""
        off = self._core.access_offset
        return None if off is None else self._core.cycles + off

    def so(self):
        """A falling edge on SO: V is set (from a callback, after the instruction in
        progress)."""
        self._core.so()

    def set_irq(self, asserted=True, source=0):
        """Hold IRQ low for ``source`` (0 to 31), or release it: the line is the wired-OR of
        its sources, polled where the 6502 polls it (docs/lines.md)."""
        self._core.set_irq(asserted, source)

    def set_nmi(self, asserted=True):
        """Hold NMI low, or release it: the CPU takes each falling edge once."""
        self._core.set_nmi(asserted)

    @property
    def irq_sources(self):
        """The IRQ sources holding the line low, one bit each."""
        return self._core.irq_sources

    @property
    def irq_line(self):
        """Whether the host holds IRQ low."""
        return self._core.irq_sources != 0

    @property
    def nmi_line(self):
        """Whether the host holds NMI low."""
        return self._core.nmi_line

    @property
    def stop(self):
        return self._core.stop

    @stop.setter
    def stop(self, v):
        self._core.stop = bool(v)

    def reset(self):
        self._core.reset(self.start_pc)

    def irq(self):
        self._core.irq()

    def nmi(self):
        self._core.nmi()

    def step(self):
        self._core.step()
        return self

    @property
    def irq_due(self):
        """Cycle count of the next ``run_until(irq_period=...)`` IRQ; None restarts the cadence."""
        return self._core.irq_due

    @irq_due.setter
    def irq_due(self, v):
        self._core.irq_due = v

    def run_until(
        self,
        max_cycles=None,
        breaks=None,
        sp_above=None,
        stop_on_jam=True,
        irq_period=None,
        trace=False,
        regs=False,
        max_steps=None,
        stop_on_idle=False,
        stop_on_irq=False,
        remap=None,
        machine=None,
    ):
        """Run with the GIL released.

        Returns ``"cycles"``, ``"pc"``, ``"read"``, ``"write"``, ``"steps"``, ``"sp"``,
        ``"jam"``, ``"stop"``, ``"idle"`` or ``"irq"``; :attr:`last_stop` says where.

        Before each instruction: SP above ``sp_above``, more than ``max_cycles``
        elapsed, PC at an execute breakpoint of ``breaks`` (:class:`Breakpoints`), or with
        ``stop_on_irq`` the I flag is clear (``"irq"``, so a caller can take an asserted
        interrupt as soon as CLI/PLP/RTI unmask it). After it: an access met a watchpoint of
        ``breaks``, ``max_steps`` instructions ran, ``stop`` set, or a JAM ran; or with
        ``stop_on_idle`` PC and SP are unchanged (``"idle"``: ``JMP *``, a branch to itself);
        with ``irq_period``, :meth:`irq` once the count reaches :attr:`irq_due`.

        With ``trace`` (or ``regs``, which implies it) returns ``(reason, Trace)``, one
        row per executed instruction; ``regs`` adds A/X/Y/SP/P after each. A :class:`Remap`
        redirects its instructions' accesses. A :class:`~jennings.machine.Machine`'s devices,
        fresh from their templates (a ``MachineRun``'s, kept across runs), answer their
        addresses and drive the lines (on a memory with nothing mapped, watched or observed).
        """
        reason, cols = self._core.run_until(
            max_cycles,
            breaks,
            sp_above,
            stop_on_jam,
            irq_period,
            regs if trace or regs else None,
            max_steps,
            stop_on_idle,
            stop_on_irq,
            remap,
            getattr(machine, "native", lambda: machine)(),
        )
        if cols is None:
            return reason
        return reason, Trace(*cols)

    @property
    def last_stop(self):
        """Why the last :meth:`run_until` or :meth:`run_to_rts_until` stopped, a
        :class:`StopInfo`; None before the first."""
        got = self._core.last_stop
        return None if got is None else StopInfo(*got)

    def run_to_rts(self, pc, acc, max_cycles, remap=None):
        """``vagrant_moses.cpu.run_to_rts`` on the native core; a :class:`Remap` redirects
        its instructions' accesses."""
        self._core.run_to_rts(pc, acc, max_cycles, remap)

    def run_to_rts_traced(self, pc, acc, max_cycles, regs=False):
        """:meth:`run_to_rts`, returning a :class:`Trace` of every executed instruction."""
        pcs, cycles, cols = self._core.run_to_rts_traced(pc, acc, max_cycles, regs)
        return Trace(pcs, cycles, cols)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def run_to_rts_accesses(self, pc, acc, max_cycles, remap=None, bases=False, machine=None):
        """:meth:`run_to_rts_traced`, also returning its data accesses in order.

        Returns ``(Trace, accesses)``: ``accesses`` a read-only uint64 :class:`memoryview`,
        one ``pc << 17 | write << 16 | addr`` per data load or store (``pc`` the
        instruction's start). A :class:`Remap` redirects its instructions' accesses. With
        ``bases``, ``(Trace, accesses, bases)``: per access a uint16 base address, the operand
        of an indexed absolute or zero-page mode, the pointer word of ``(zp),Y`` (its pointer
        bytes based on themselves), else the address accessed (see ``docs/native.md``). A
        :class:`~jennings.machine.Machine` answers its addresses (``docs/devices.md``).
        """
        mach = None if machine is None else machine.native()
        got = self._core.run_to_rts_accesses(pc, acc, max_cycles, remap, bases, mach)
        pcs, cycles, log, based = got
        out = Trace(pcs, cycles, None), memoryview(log).cast("Q")
        return out + (memoryview(based).cast("H"),) if bases else out

    def save_state(self, ram=True):
        """The registers and memory as bytes, without the RAM unless ``ram``, for another
        extension to drive this MPU's state (docs/native.md#state); its memory's watches and
        callbacks are ``memory.hooks()``."""
        return self._core.save_state(ram)

    def snapshot(self):
        """Everything a run reads that the core keeps, as bytes: registers, lines and chip
        settings, :attr:`irq_due` and the memory with its RAM (docs/replay.md)."""
        return self._core.snapshot()

    def restore(self, state):
        """Restore a :meth:`snapshot`; the memory's watches and observers are kept."""
        self._core.restore(state)

    def load_state(self, state):
        """Restore a :meth:`save_state`, its RAM if it has one; watches and observers are kept."""
        self._core.load_state(state)

    def run_to_rts_until(self, pc, acc, breaks, max_cycles, remap=None):
        """:meth:`run_to_rts`, stopping at ``breaks`` (:class:`Breakpoints`); True when one
        stopped it (:attr:`last_stop`). A :class:`Remap` redirects its instructions'
        accesses."""
        return self._core.run_to_rts_until(pc, acc, breaks, max_cycles, remap)


NativeMPU = MPU
