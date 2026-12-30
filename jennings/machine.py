"""Machines whose devices answer the reads of a proof's calls (docs/devices.md).

:class:`Machine` puts devices and the host's call schedule together; :func:`timing` is the
6510 bus-cycle table the native adapter is generated from.
"""

import importlib
from collections import namedtuple

from deity_informant_6502.isa import (
    CYCLES,
    EXTRA,
    OPCODES,
    READ_MNEMONICS,
    RMW_MNEMONICS,
    STORE_MNEMONICS,
)

#: The flag of a dummy access the 6510 makes.
DUMMY = 1
#: No cycle.
NONE = 0xFF
#: The largest machine cycle, what ``busy`` gives where RDY is never low.
NEVER = (1 << 64) - 1

Timing = namedtuple("Timing", "n cross at data writes dummy dummy_cross zdummy rmw index mode")
Timing.__doc__ = """One opcode's bus cycles (docs/devices.md#cycles): base cycles, a page cross's
extra cycle, each access's cycle in order, the data access's index in them, a bit per write
cycle, the dummy reads' cycles, the read-modify-write dummy write, index register and mode."""

_STACK_AT = {
    "PHA": ((2,), 1 << 2),
    "PHP": ((2,), 1 << 2),
    "PLA": ((3,), 0),
    "PLP": ((3,), 0),
    "JSR": ((3, 4), 1 << 3 | 1 << 4),
    "RTS": ((3, 4), 0),
    "RTI": ((3, 4, 5), 0),
    "BRK": ((2, 3, 4, 5, 6), 1 << 2 | 1 << 3 | 1 << 4),
}
#: Index register per mode: 1 X, 2 Y.
_INDEX = {"zpx": 1, "zpy": 2, "absx": 1, "absy": 2, "indx": 1, "indy": 2}
#: Mode numbers as ``timing_gen.rs`` gives them.
MODES = ("impl", "imm", "zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy", "ind", "rel")
_FIRST = {"zp": 2, "zpx": 3, "zpy": 3, "abs": 3, "absx": 3, "absy": 3, "indx": 5, "indy": 4}


def _kind(mn, md):
    """``"r"``, ``"w"``, ``"m"`` or None: how the instruction uses its data address."""
    if md in ("impl", "acc", "imm", "rel", "ind") or mn in ("JMP", "JSR"):
        return None
    if mn in RMW_MNEMONICS:
        return "m"
    if mn in STORE_MNEMONICS:
        return "w"
    if mn in READ_MNEMONICS or mn == "NOP":
        return "r"
    return None


def _data(kind, md):
    """``(at, data, dummy, dummy_cross, zdummy)`` of a memory instruction."""
    zdummy = 2 if md in ("zpx", "zpy", "indx") else NONE
    ptr = {"indx": (3, 4), "indy": (2, 3)}.get(md, ())
    first = _FIRST[md]
    indexed = md in ("absx", "absy", "indy")
    dummy, dummy_cross = (first if indexed else NONE), kind == "r"
    if indexed and kind != "r":
        first += 1
    at = ptr + ((first,) if kind != "m" else (first, first + 2))
    return at, len(ptr), dummy, dummy_cross, zdummy


def timing(op):
    """The :class:`Timing` of opcode ``op``."""
    mn, md = OPCODES[op]
    n, kind = CYCLES[op], _kind(mn, md)
    mode = MODES.index("impl" if md == "acc" else md)
    index = _INDEX.get(md, 0)
    if kind is None:
        at, writes = _STACK_AT.get(mn, ((3, 4) if md == "ind" else (), 0))
        return Timing(n, False, at, NONE, writes, NONE, False, NONE, False, index, mode)
    at, data, dummy, dummy_cross, zdummy = _data(kind, md)
    writes = {"r": 0, "w": 1 << (n - 1), "m": 3 << (n - 2)}[kind]
    cross = EXTRA[op] == 1
    return Timing(n, cross, at, data, writes, dummy, dummy_cross, zdummy, kind == "m", index, mode)


def ranges_of(spans):
    """``[(lo, hi)]`` of ``range`` objects or pairs."""
    return [(r.start, r.stop) if isinstance(r, range) else (int(r[0]), int(r[1])) for r in spans]


#: :attr:`Part.banks` answering whatever the 6510 port holds.
ALL_BANKS = 0xFF


class Part:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """A Python device's part (docs/devices.md#a-device): ``ranges`` it answers, ``inputs``
    among them, ``canon_len`` bytes of canonical state, ``deps`` the parts it depends on,
    ``steals``, ``controls`` whose writes may change its stalls, the port ``banks`` it is in,
    ``schedules`` where the device's ``next_entry`` depends on it."""

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        ranges,
        canon_len,
        *,
        inputs=(),
        deps=0,
        steals=False,
        controls=(),
        banks=ALL_BANKS,
        schedules=False,
    ):
        self.ranges, self.inputs = ranges_of(ranges), ranges_of(inputs)
        self.canon_len, self.deps, self.steals = int(canon_len), int(deps), bool(steals)
        self.controls, self.banks = ranges_of(controls), int(banks)
        self.schedules = bool(schedules)


class Machine:
    """Devices and the call schedule: the first call enters on machine cycle ``entry``, each
    next one where a device's ``next_entry`` puts it, else ``period`` cycles after the one
    before (a tuple of periods taken in turn). ``devices`` are ``"jennings.device.v1"``
    capsules or Python objects (docs/devices.md)."""

    def __init__(self, devices, period=(), entry=0):
        self.devices = tuple(devices)
        self.period = tuple(period) if isinstance(period, (tuple, list)) else (int(period),)
        if self.period and min(self.period) <= 0:
            raise ValueError("periods must be positive")
        self.entry = int(entry)
        self._native = None

    def native(self):
        """The ``jennings._core.Machine`` of these devices and this schedule."""
        if self._native is None:
            core = importlib.import_module("jennings._core")
            self._native = core.Machine(list(self.devices), list(self.period), self.entry)
        return self._native

    def start(self):
        """A ``jennings._core.MachineRun``: instances of the devices that keep their state
        across ``run_until(machine=...)`` runs and save and load it (docs/replay.md)."""
        return self.native().start()

    def answered(self):
        """``[(lo, hi)]``: the addresses the devices answer, inputs included."""
        return self.native().answered()

    def hosted(self):
        """Whether a device gives the registers each call enters with or writes memory as a
        call leaves, so that no run without the machine stands for its calls."""
        return self.native().hosted()

    def inputs(self):
        """``[(lo, hi)]``: the devices' input addresses."""
        return self.native().inputs()

    def volatile(self, spans=(), inputs=False):
        """``[range]``: ``spans`` less the answered addresses, plus the inputs where
        ``inputs``. Without them, what a proof on this machine takes as volatile whatever the
        banks: the bus finds a load of an input in a bank its part answers in."""
        got = self.native().volatile(ranges_of(spans), bool(inputs))
        return [range(lo, hi) for lo, hi in got]

    def cap(self, max_cycles):
        """The largest ``m`` with ``m`` plus the devices' steal bounds of ``m`` within
        ``max_cycles``: the limit under which runs without devices stand for runs with them."""
        return self.native().cap(int(max_cycles))

    def controls(self):
        """``[(lo, hi)]``: the addresses whose writes may change a stealing part's stalls."""
        return self.native().controls()

    def writes_controls(self, accesses):
        """Whether any of ``accesses`` (``pc << 17 | write << 16 | addr``) stores to a control
        address, where :meth:`cap` no longer holds."""
        np = importlib.import_module("numpy")
        a = np.asarray(accesses, np.uint64)
        stores = a[(a >> np.uint64(16)) & np.uint64(1) == 1] & np.uint64(0xFFFF)
        hit = np.zeros(0x10000, bool)
        for lo, hi in self.controls():
            hit[lo:hi] = True
        return bool(hit[stores.astype(np.int64)].any())


def cap(machine, max_cycles):
    """``max_cycles`` lowered for ``machine`` (:meth:`Machine.cap`), or as it is with none."""
    return max_cycles if machine is None else machine.cap(max_cycles)


class _Device:
    """What the test devices share: no stalls, nothing done at a call's entry."""

    def ready(self, t):  # pylint: disable=missing-function-docstring
        return t

    def busy(self, t):  # pylint: disable=missing-function-docstring,unused-argument
        return NEVER

    def steal_bound(self, n):  # pylint: disable=missing-function-docstring,unused-argument
        return 0

    def enter(self, t):  # pylint: disable=missing-function-docstring
        pass

    def leave(self, t, mem):  # pylint: disable=missing-function-docstring
        pass


class Latch(_Device):
    """A test device: one register at ``addr`` reading ``$F0`` with its last written low
    nibble, as a 4-bit colour register does."""

    def __init__(self, addr, value=0):
        self.addr, self.value = addr, value & 0x0F
        self.parts = [Part([(addr, addr + 1)], 1)]

    # pylint: disable=missing-function-docstring,unused-argument
    def read(self, addr, t, flags):
        return 0xF0 | self.value

    def write(self, addr, v, t, flags):
        self.value = v & 0x0F

    def canon(self, part, t):
        return bytes([self.value])

    def save(self):
        return bytes([self.value])

    def load(self, state):
        self.value = state[0]

    def clone(self):
        return Latch(self.addr, self.value)


class Counter(_Device):
    """A test device: a counter at ``addr`` stepping through ``0..period`` once a cycle from
    the cycle it was last written, reading its low byte; ``addr + 1`` is an input."""

    def __init__(self, addr, period, origin=0):
        self.addr, self.period, self.origin = addr, period, origin
        self.parts = [Part([(addr, addr + 2)], 2, inputs=[(addr + 1, addr + 2)])]

    # pylint: disable=missing-function-docstring,unused-argument
    def phase(self, t):
        return (t - self.origin) % self.period

    def read(self, addr, t, flags):
        return self.phase(t) & 0xFF if addr == self.addr else 0

    def write(self, addr, v, t, flags):
        self.origin = t

    def canon(self, part, t):
        return self.phase(t).to_bytes(2, "little")

    def save(self):
        return self.origin.to_bytes(8, "little")

    def load(self, state):
        self.origin = int.from_bytes(state, "little")

    def clone(self):
        return Counter(self.addr, self.period, self.origin)


class Stealer(_Device):
    """A test device: holds RDY low on cycles ``start..start + width`` of every ``frame``
    while enabled; its register at ``addr`` reads and sets the enable bit."""

    def __init__(self, addr, frame, start, width, on=1):
        self.addr, self.frame, self.start, self.width, self.on = addr, frame, start, width, on
        self.parts = [Part([(addr, addr + 1)], 3, steals=True, controls=[(addr, addr + 1)])]

    # pylint: disable=missing-function-docstring,unused-argument
    def read(self, addr, t, flags):
        return self.on

    def write(self, addr, v, t, flags):
        self.on = v & 1

    def ready(self, t):
        p = t % self.frame
        if self.on and self.start <= p < self.start + self.width:
            return t + self.start + self.width - p
        return t

    def busy(self, t):
        if not self.on:
            return NEVER
        p = t % self.frame
        if self.start <= p < self.start + self.width:
            return t
        return t + (self.start - p) % self.frame

    def steal_bound(self, n):
        return self.width * (n // (self.frame - self.width) + 2)

    def canon(self, part, t):
        return bytes([self.on]) + (t % self.frame).to_bytes(2, "little")

    def save(self):
        return bytes([self.on])

    def load(self, state):
        self.on = state[0]

    def clone(self):
        return Stealer(self.addr, self.frame, self.start, self.width, self.on)


class Irq(Counter):
    """A test device: a timer at ``addr`` reading its phase through ``frame`` cycles from the
    cycle it was last written; each call enters seven cycles after the ``JMP *`` of the host's
    idle loop in progress when the timer next wraps ends, with X the phase and C its low bit;
    the host counts the calls at ``$02``."""

    writes_memory = True

    def __init__(self, addr, frame, origin=0):
        super().__init__(addr, frame, origin)
        self.parts = [Part([(addr, addr + 1)], 2, schedules=True)]

    # pylint: disable=missing-function-docstring
    def next_entry(self, t):
        wait = self.period - self.phase(t)
        return t + 3 * -(-wait // 3) + 7

    def leave(self, t, mem):
        mem.write(2, mem.read(2) + 1 & 0xFF)

    def entry_regs(self, t):
        p = self.phase(t)
        return bytes([0, p & 0xFF, 0, 0x20 | p & 1])

    def clone(self):
        return Irq(self.addr, self.period, self.origin)


#: Line bits a device's ``lines(t)`` gives and its ``drives`` names.
LINE_IRQ, LINE_NMI, LINE_SO = 1, 2, 4


class Timer(_Device):
    """A test device: a one-shot timer at ``addr`` holding the ``drives`` line (IRQ or NMI) low
    from cycle ``due`` until the register is read; a read gives ``$80`` while it is held, and
    writing ``v`` re-arms it ``v`` cycles later."""

    # pylint: disable-next=too-many-arguments
    def __init__(self, addr, due, drives=LINE_IRQ, *, acked=False):
        self.addr, self.due, self.drives, self.acked = addr, due, drives, acked
        self.parts = [Part([(addr, addr + 1)], 1)]

    # pylint: disable=missing-function-docstring,unused-argument
    def held(self, t):
        return not self.acked and t >= self.due

    def lines(self, t):
        return self.drives if self.held(t) else 0

    def read(self, addr, t, flags):
        held = self.held(t)
        self.acked |= held
        return 0x80 if held else 0

    def write(self, addr, v, t, flags):
        self.due, self.acked = t + v, False

    def canon(self, part, t):
        return bytes([self.held(t)])

    def save(self):
        return self.due.to_bytes(8, "little") + bytes([self.acked])

    def load(self, state):
        self.due, self.acked = int.from_bytes(state[:8], "little"), bool(state[8])

    def clone(self):
        return Timer(self.addr, self.due, self.drives, acked=self.acked)


class ByteReady(_Device):
    """A test device: a falling edge on SO every ``period`` cycles from ``origin``, as a
    drive's BYTE READY is; ``addr`` reads how many edges have passed."""

    drives = LINE_SO

    def __init__(self, addr, period, origin=0, told=0):
        self.addr, self.period, self.origin, self.told = addr, period, origin, told
        self.parts = [Part([(addr, addr + 1)], 1)]

    # pylint: disable=missing-function-docstring,unused-argument
    def edges(self, t):
        return 0 if t < self.origin else (t - self.origin) // self.period + 1

    def lines(self, t):
        n = self.edges(t)
        fell, self.told = n > self.told, max(self.told, n)
        return LINE_SO if fell else 0

    def read(self, addr, t, flags):
        return self.edges(t) & 0xFF

    def write(self, addr, v, t, flags):
        pass

    def canon(self, part, t):
        return bytes([(t - self.origin) % self.period & 0xFF])

    def save(self):
        return self.told.to_bytes(8, "little")

    def load(self, state):
        self.told = int.from_bytes(state, "little")

    def clone(self):
        return ByteReady(self.addr, self.period, self.origin, self.told)


class Port(_Device):  # pylint: disable=too-many-instance-attributes
    """A test device: an 8-line port on wires ``first..first + 8`` at ``addr``; a read gives
    each line's level as a bit, a write pulls low the lines of its set bits and releases the
    rest. With ``irq_line``, it holds IRQ low while that wire is low. With ``clocks``, a write
    to ``addr + 1`` runs its core at ``clocks[v % len(clocks)]`` from the next cycle on. With
    ``jitter``, its reads take the core's read jitter. With ``extras``:

    - a write to ``addr + 2`` gates line ``v & 7`` on line ``v >> 3 & 7``, armed by bit 6;
    - a write to ``addr + 3`` schedules a pulse on line ``v & 7``, from two cycles on for
      ``(v >> 3 & 7) + 1`` cycles, and makes that line the one ``addr + 2`` reads;
    - a read of ``addr + 2`` gives the cycles to that line's next sampled change (at most
      127, 0 for none known) with bit 7 set when it is then high."""

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        addr,
        first=0,
        irq_line=None,
        out=0,
        clocks=None,
        *,
        jitter=False,
        extras=False,
        sel=0,
    ):
        self.addr, self.first, self.irq_line, self.out = addr, first, irq_line, out
        self.clocks, self.jitter, self.extras, self.sel = clocks, jitter, extras, sel
        span = 4 if extras else (2 if clocks else 1)
        self.parts = [Part([(addr, addr + span)], 2 if extras else 1)]
        self.wires = None
        if irq_line is not None:
            self.drives = LINE_IRQ

    # pylint: disable=missing-function-docstring,unused-argument
    def attach(self, wires):
        self.wires = wires

    def read(self, addr, t, flags):
        if self.wires is None:
            return 0xFF
        if addr == self.addr + 2:
            edge = self.wires.edge(self.first + self.sel, t)
            if edge is None:
                return 0
            return min(127, edge[0] - t) | (0x80 if edge[1] else 0)
        w = self.wires
        return sum(w.level(self.first + i, t, self.jitter) << i for i in range(8))

    def write(self, addr, v, t, flags):
        reg = addr - self.addr
        if reg and self.wires is None:
            return
        if reg == 1 and self.clocks:
            self.wires.clock(self.clocks[v % len(self.clocks)], t + 1)
        elif reg == 2:
            out, inp = self.first + (v & 7), self.first + (v >> 3 & 7)
            if out != inp:
                self.wires.gate(out, inp, bool(v & 0x40), t)
        elif reg == 3:
            self.sel = v & 7
            bit = 1 << self.first + self.sel
            start = t + 2
            self.wires.schedule(t, [(start, bit), (start + (v >> 3 & 7) + 1, 0)], bit)
        elif reg == 0:
            self.out = v
            if self.wires is not None:
                for i in range(8):
                    self.wires.drive(self.first + i, bool(v >> i & 1), t)

    def lines(self, t):
        low = self.wires is not None and not self.wires.level(self.irq_line, t)
        return LINE_IRQ if low else 0

    def canon(self, part, t):
        return self.save()

    def save(self):
        return bytes([self.out, self.sel] if self.extras else [self.out])

    def load(self, state):
        self.out = state[0]
        if self.extras:
            self.sel = state[1]

    def clone(self):
        return Port(
            self.addr,
            self.first,
            self.irq_line,
            self.out,
            self.clocks,
            jitter=self.jitter,
            extras=self.extras,
            sel=self.sel,
        )
