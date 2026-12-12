"""NMOS 6502 / 6510 CPU with first-class illegal-opcode support.

A py65-compatible ``MPU`` over deity-informant's hardware-validated ``lift`` +
``PcodeVM`` engine: all 256 opcodes (incl. the 105 NMOS 6510 illegals py65 stubs)
execute byte- and cycle-exact. Drop-in for ``py65.devices.mpu6502.MPU``. Over a
:class:`~jennings.memory.NativeMemory` the MPU is the native core (``native``),
whose :meth:`run_until` drivers release the GIL.
"""

from deity_informant import lift, PcodeVM
from jennings.memory import NATIVE, NativeMemory
from jennings.opcodes import CYCLES, EXTRA, OPCODES, ILLEGAL_OPCODES, MODE_TOKEN

if NATIVE:
    # pylint: disable-next=import-error,no-name-in-module
    from jennings._core import (
        BASE,
        CONST,
        MAX_FORKS,
        MAX_SEGMENTS,
        REG,
        Cancel,
        Census,
        Core,
        Digraph,
        Inputs,
        Learner,
        Remap,
        Stored,
        Valued,
        periods_of,
    )
else:  # pragma: no cover - sdist install without the native core
    Cancel = Census = Core = Digraph = Inputs = Learner = Remap = Stored = Valued = None
    periods_of = None
    REG = 0x10000
    CONST = 0x20000
    BASE = REG + 15
    MAX_SEGMENTS = 256
    MAX_FORKS = 1 << 24

#: The PC the RTS of a call's own frame returns to: one past the return ``run_to_rts`` pushes.
HOME = 0x0002

__all__ = [
    "MPU",
    "NativeMPU",
    "Remap",
    "Learner",
    "Census",
    "Digraph",
    "Cancel",
    "Valued",
    "Stored",
    "Inputs",
    "periods_of",
    "REG",
    "CONST",
    "BASE",
    "HOME",
    "MAX_SEGMENTS",
    "MAX_FORKS",
    "ILLEGAL_OPCODES",
]

# PcodeVM.reg indices: 0-3 A/X/Y/SP; flags C/Z/I/D/B/V/N at 8-14.
_A, _X, _Y, _SP = 0, 1, 2, 3
_FC, _FZ, _FI, _FD, _FB, _FV, _FN = 8, 9, 10, 11, 12, 13, 14

_JAM = frozenset(op for op, (mn, _md) in OPCODES.items() if mn == "JAM")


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


class MPU:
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

    VM = PcodeVM
    native = False

    disassemble = _disassemble_table()
    instruct = _instruct_table()
    cycletime = list(CYCLES)
    extracycles = list(EXTRA)

    def __new__(cls, memory=None, pc=0x0000):
        native = cls is MPU and NATIVE and isinstance(memory, NativeMemory)
        return super().__new__(NativeMPU if native else cls)

    def __init__(self, memory=None, pc=0x0000):
        self._widths()
        self.processorCycles = 0
        self.jammed = False
        self.pc = 0

        # Engine runs on the caller's memory so ObservableMemory observers fire.
        self._vm = self.VM(b"")
        self._cache = {}
        if memory is None:
            memory = 0x10000 * [0x00]
        self.memory = memory

        self.start_pc = pc
        self.reset()

    def _widths(self):
        """Name the CPU, derive py65's masks from its widths and clear the cycle extras."""
        self.name = "6510"
        self.byteMask = (1 << self.BYTE_WIDTH) - 1
        self.addrMask = (1 << self.ADDR_WIDTH) - 1
        self.addrHighMask = self.byteMask << self.BYTE_WIDTH
        self.spBase = 1 << self.BYTE_WIDTH
        self.excycles = 0
        self.addcycles = False

    @property
    def memory(self):
        return self._memory

    @memory.setter
    def memory(self, mem):
        self._memory = mem
        self._vm.mem = mem

    @property
    def bus_dummies(self):
        """Whether the engine makes an instruction's dummy bus accesses (the throw-away reads and
        a read-modify-write's dummy write) besides its data accesses. Clear it when the memory is
        a machine that places them on its own cycles."""
        return self._vm.dummies

    @bus_dummies.setter
    def bus_dummies(self, v):
        self._vm.dummies = bool(v)

    @property
    def a(self):
        return self._vm.reg[_A]

    @a.setter
    def a(self, v):
        self._vm.reg[_A] = v & self.byteMask

    @property
    def x(self):
        return self._vm.reg[_X]

    @x.setter
    def x(self, v):
        self._vm.reg[_X] = v & self.byteMask

    @property
    def y(self):
        return self._vm.reg[_Y]

    @y.setter
    def y(self, v):
        self._vm.reg[_Y] = v & self.byteMask

    @property
    def sp(self):
        return self._vm.reg[_SP]

    @sp.setter
    def sp(self, v):
        self._vm.reg[_SP] = v & self.byteMask

    @property
    def p(self):
        r = self._vm.reg
        return (
            r[_FC]
            | (r[_FZ] << 1)
            | (r[_FI] << 2)
            | (r[_FD] << 3)
            | (r[_FV] << 6)
            | (r[_FN] << 7)
            | self.UNUSED
            | self.BREAK
        )

    @p.setter
    def p(self, v):
        r = self._vm.reg
        r[_FC] = v & 1
        r[_FZ] = (v >> 1) & 1
        r[_FI] = (v >> 2) & 1
        r[_FD] = (v >> 3) & 1
        r[_FV] = (v >> 6) & 1
        r[_FN] = (v >> 7) & 1

    def reset(self):
        self.pc = self.start_pc
        if self.pc is None:
            self.pc = self.WordAt(self.RESET)
        r = self._vm.reg
        r[_A] = r[_X] = r[_Y] = 0
        r[_SP] = self.byteMask
        for i in (_FC, _FZ, _FI, _FD, _FB, _FV, _FN):
            r[i] = 0
        self._vm.cycles = 0
        self.processorCycles = 0
        self.jammed = False

    def _push(self, value):
        self._memory[self.spBase + self._vm.reg[_SP]] = value & self.byteMask
        self._vm.reg[_SP] = (self._vm.reg[_SP] - 1) & self.byteMask

    def _push_word(self, value):
        self._push(value >> self.BYTE_WIDTH)
        self._push(value)

    def irq(self):
        if self._vm.reg[_FI]:
            return
        self._interrupt(self.IRQ)

    def nmi(self):
        self._interrupt(self.NMI)

    def _interrupt(self, vector):
        self._push_word(self.pc)
        self._push((self.p & ~self.BREAK) | self.UNUSED)
        self._vm.reg[_FI] = 1
        self.pc = self.WordAt(vector)
        self.processorCycles += 7

    def ByteAt(self, addr):
        return self._memory[addr & self.addrMask]

    def WordAt(self, addr):
        return self.ByteAt(addr) + (self.ByteAt((addr + 1) & self.addrMask) << self.BYTE_WIDTH)

    def ProgramCounter(self):
        return self.pc

    def step(self):
        pc = self.pc & self.addrMask
        if self._memory[pc] in _JAM:
            # JAM/KIL: flag lock-up, skip a byte + charge cycles (py65-style) so drivers don't hang.
            self.jammed = True
            self.pc = (pc + 1) & self.addrMask
            self._vm.cycles += 2
            self.processorCycles += 2
            return self
        before = self._vm.cycles
        self.pc = self._vm.step(pc, self._cache, lift)
        self.processorCycles += self._vm.cycles - before
        return self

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


class NativeMPU(MPU):  # pylint: disable=too-many-public-methods
    """:class:`MPU` on the native core; ``MPU(memory=NativeMemory())`` returns one.

    :meth:`step` works as on the Python engine; :meth:`run_until` and the
    ``run_to_rts`` drivers are the fast path. Watch callbacks see the registers
    as at the start of the executing instruction and may set ``stop``.
    """

    native = True

    def __init__(self, memory=None, pc=0x0000):  # pylint: disable=super-init-not-called
        if memory is None:
            memory = NativeMemory()
        if not isinstance(memory, NativeMemory):
            raise TypeError("NativeMPU runs on a NativeMemory")
        self._widths()
        self._core = Core(memory)
        self._memory = memory
        self.start_pc = pc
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
        """Always clear: the core's bus sees data accesses only."""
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
        stop_pcs=None,
        sp_above=None,
        stop_on_jam=True,
        irq_period=None,
        trace=False,
        regs=False,
        stop_ranges=None,
        stop_on_idle=False,
        stop_on_irq=False,
        remap=None,
    ):
        """Run with the GIL released.

        Returns ``"cycles"``, ``"pc"``, ``"sp"``, ``"jam"``, ``"stop"``, ``"idle"`` or ``"irq"``.

        Before each instruction: SP above ``sp_above``, more than ``max_cycles``
        elapsed, or PC in ``stop_pcs`` or in a half-open ``(lo, hi)`` of
        ``stop_ranges`` (built natively, so a large window costs no per-call Python
        conversion), or with ``stop_on_irq`` the I flag is clear (``"irq"``, so a
        caller can take an asserted interrupt as soon as CLI/PLP/RTI unmask it).
        After it: ``stop`` set, or a JAM ran; or with ``stop_on_idle`` PC and SP are
        unchanged (``"idle"``: ``JMP *``, a branch to itself);
        with ``irq_period``, :meth:`irq` once the count reaches :attr:`irq_due`.

        With ``trace`` (or ``regs``, which implies it) returns ``(reason, Trace)``, one
        row per executed instruction; ``regs`` adds A/X/Y/SP/P after each. A :class:`Remap`
        redirects its instructions' accesses.
        """
        reason, cols = self._core.run_until(
            max_cycles,
            stop_pcs,
            sp_above,
            stop_on_jam,
            irq_period,
            regs if trace or regs else None,
            stop_ranges,
            stop_on_idle,
            stop_on_irq,
            remap,
        )
        if cols is None:
            return reason
        return reason, Trace(*cols)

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

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def orbit(
        self,
        pc,
        acc,
        max_cycles,
        limit,
        keep=None,
        volatile=None,
        remap=None,
        cells=None,
        machine=None,
    ):
        """Calls of ``pc`` with ``acc`` repeated natively until a state repeats.

        Each call runs as :meth:`run_to_rts_accesses`; before each, the
        :meth:`~jennings.memory.NativeMemory.digest` of RAM at ``keep`` (default all) is taken
        and the calls end at one seen before, after ``limit`` calls, or after a call that
        loads an address of ``volatile`` (spans as ``keep``), jams, does not return within
        ``max_cycles`` or leaves its frame other than by its own RTS. Returns ``(end, states,
        accesses, edges)``: ``end`` ``"closed"``, ``"open"``, ``"volatile"``, ``"jam"``,
        ``"cycles"``, ``"left"`` or ``"stop"``; ``states`` the
        distinct states; ``accesses`` the distinct access keys
        (``pc << 17 | write << 16 | addr``, ``remap`` applied) and ``edges`` the distinct
        ``pc << 16 | next`` of consecutive instructions within a call, both ascending uint64
        :class:`memoryview`. ``cells``, locations (addresses, :data:`REG` + a register index),
        are the state hashed in place of ``keep``'s RAM. A :class:`~jennings.machine.Machine`
        answers its addresses, its relevant parts' states joining the state (docs/devices.md).
        """
        mach = None if machine is None else machine.native()
        end, states, acc_log, edges = self._core.orbit(
            pc, acc, max_cycles, limit, keep, volatile, remap, cells, mach
        )
        return end, states, memoryview(acc_log).cast("Q"), memoryview(edges).cast("Q")

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def trajectory(self, pc, acc, max_cycles, calls, cells, remap=None):
        """``(stop, rows)``: ``calls`` calls of ``pc`` with ``acc`` (as :meth:`run_to_rts`),
        ``rows`` uint8 ``[calls, len(cells)]`` the values of ``cells`` (as :meth:`orbit` takes
        them) at each call's entry; ``stop`` ``"sp"`` unless the last call ended otherwise."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        cells = list(cells)
        stop, rows = self._core.trajectory(pc, acc, max_cycles, calls, cells or [0], remap)
        return stop, np.frombuffer(rows, np.uint8).reshape(-1, len(cells) or 1)[:, : len(cells)]

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def fetch_calls(self, pc, acc, max_cycles, calls, mask, held, length, addressing):
        """``(stop, addr, value, operand, held)``: each fetch by ``calls`` calls of ``pc`` (as
        :meth:`run_to_rts`, whatever ends them) of a cell of ``mask`` as an opcode or operand
        byte, as ``jennings.coverage.facts.fetches`` gives them (``Core.fetch_calls``)."""
        return self._core.fetch_calls(pc, acc, max_cycles, calls, mask, held, length, addressing)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def slot_calls(self, pc, acc, max_cycles, calls, code, *tables, pairs_only=False, census=None):
        """``(stop, keys, pairs, open)``: the data accesses of ``calls`` calls of ``pc`` (as
        :meth:`run_to_rts`, whatever ends them) placed in their instructions, as
        ``jennings.coverage.facts.slots`` takes them (``Core.slot_calls``); with ``pairs_only``
        no slot keys; with a :class:`Census`, the first call of each of its first ``calls``
        classes, restored, from this core's memory as the census started from it."""
        return self._core.slot_calls(
            pc, acc, max_cycles, calls, code, *tables, pairs_only=pairs_only, census=census
        )

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def value_calls(self, valued, pc, acc, max_cycles, calls, census=None):
        """Run ``calls`` calls of ``pc`` with ``acc`` (as :meth:`run_to_rts`) seen at once by a
        :class:`Valued`'s fetches and pairs and, where given, added to a :class:`Census` that
        has run as many (``Core.value_calls``); ``"sp"`` unless the last ended otherwise."""
        return self._core.value_calls(valued, pc, acc, max_cycles, calls, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def stored_calls(self, stored, pc, acc, max_cycles, calls, census=None):
        """Run ``calls`` calls of ``pc`` with ``acc`` (as :meth:`run_to_rts`), every value
        their writes store to a byte of a :class:`Stored` added to it and, where given, each
        added to a :class:`Census` that has run as many (``Core.stored_calls``); ``"sp"``
        unless the last ended otherwise."""
        return self._core.stored_calls(stored, pc, acc, max_cycles, calls, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def class_accesses(self, census, pc, acc, max_cycles, classes):
        """``(stop, accesses, counts)``: the data accesses (as :meth:`run_to_rts_accesses`) of
        the first call of each of the first ``classes`` classes of a :class:`Census`, restored
        from this core's memory as the census started from it, and uint64 counts per call."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        stop, log, counts = self._core.class_accesses(census, pc, acc, max_cycles, classes)
        return stop, np.frombuffer(log, np.uint64), np.frombuffer(counts, np.uint64)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def learn(self, learner, pc, acc, max_cycles, calls, remap=None, census=None):
        """Add ``calls`` calls of ``pc`` with ``acc`` (as :meth:`run_to_rts`) to a
        :class:`Learner`; ``"sp"`` unless the last call ended otherwise. With a :class:`Census`
        of them from this core's state at the learner's first call, each class's first runs."""
        return self._core.learn(learner, pc, acc, max_cycles, calls, remap, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def census(self, census, pc, acc, max_cycles, calls, remap=None):
        """Add ``calls`` calls of ``pc`` with ``acc`` (as :meth:`run_to_rts`) to a
        :class:`Census`; ``"sp"`` unless the last call ended otherwise."""
        return self._core.census(census, pc, acc, max_cycles, calls, remap)

    def restore(self, census, cls):
        """Set the registers and memory to the state the first call of class ``cls`` of a
        :class:`Census` run from this core's memory started from."""
        self._core.restore(census, cls)

    def run_to_rts_until(self, pc, acc, pcs, max_cycles, remap=None):
        """``pysidtracker.emu.run_to_rts_until`` on the native core; a :class:`Remap`
        redirects its instructions' accesses."""
        return self._core.run_to_rts_until(pc, acc, pcs, max_cycles, remap)
