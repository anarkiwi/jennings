"""Machines whose devices answer the reads of a proof's calls (docs/devices.md).

:class:`Machine` puts devices and the host's call schedule together; :func:`timing` is the
6510 bus-cycle table the native adapter is generated from.
"""

import importlib
from collections import namedtuple

from jennings.isa import READ_MNEMONICS, RMW_MNEMONICS, STORE_MNEMONICS
from jennings.opcodes import CYCLES, EXTRA, OPCODES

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


class _Reference:  # pylint: disable=too-many-instance-attributes
    """The calls of :func:`reference_orbit` on clones of ``machine``'s Python devices."""

    def __init__(self, mpu, machine):
        np = importlib.import_module("numpy")
        self.mpu, self.ram = mpu, np.frombuffer(mpu.memory, np.uint8)
        self.devs = [d.clone() for d in machine.devices]
        self.parts, self.where = [], {}
        for d, dev in enumerate(machine.devices):
            first = len(self.parts)
            for i, p in enumerate(dev.parts):
                self.parts.append(
                    (d, i, p, [first + q for q in range(len(dev.parts)) if p.deps >> q & 1])
                )
                for lo, hi in p.ranges:
                    self.where.update({a: len(self.parts) - 1 for a in range(lo, hi)})
        self.relevant = set()
        for q, (_, _, p, _) in enumerate(self.parts):
            if p.steals or p.schedules:
                self.relate(q)
        self.inputs = {a for _, _, p, _ in self.parts for lo, hi in p.inputs for a in range(lo, hi)}
        self.scheduler = next((d for d in self.devs if hasattr(d, "next_entry")), None)
        self.regs = next((d for d in self.devs if hasattr(d, "entry_regs")), None)
        self.period, self.next, self.k, self.offset = machine.period, machine.entry, 0, 0
        self.entered = machine.entry
        self.grew, self.shadow = False, {a: int(self.ram[a]) for a in self.where}
        self.inst = None

    def read(self, addr, t=None, flags=0):
        """A device read at cycle ``t``, or with none the proof's memory as ``leave`` reads it."""
        if t is None:
            return int(self.ram[addr])
        q = self.routed(addr)
        self.relate(q)
        return int(self.devs[self.parts[q][0]].read(addr, t, flags))

    def write(self, addr, v):
        """The proof's memory as ``leave`` writes it."""
        self.ram[addr] = v
        if addr in self.shadow:
            self.shadow[addr] = v

    def routed(self, addr):
        """The part ``addr`` reaches with the 6510 port as it is, or None."""
        q = self.where.get(addr)
        if q is None:
            return None
        bank = (int(self.ram[1]) | ~int(self.ram[0])) & 7
        return q if self.parts[q][2].banks >> bank & 1 else None

    def relate(self, q):
        """Make part ``q`` and its dependences relevant."""
        if q not in self.relevant:
            self.relevant.add(q)
            self.grew = True
            for r in self.parts[q][3]:
                self.relate(r)

    def state(self):
        """The devices' part of the next call's entry state."""
        out = b"".join(
            bytes(self.devs[d].canon(i, self.next))
            for q, (d, i, _, _) in enumerate(self.parts)
            if q in self.relevant
        )
        phased = self.scheduler is None and len(self.period) > 1
        return out + (bytes([self.k % len(self.period)]) if phased else b"")

    def enter(self):
        """A call enters."""
        t = self.next
        self.offset = t - self.mpu.processorCycles
        for d in self.devs:
            d.enter(t)
        self.entered = t
        if self.scheduler is None:
            self.next = t + self.period[self.k % len(self.period)]
        self.k += 1

    def leave(self):
        """A call returns, just past its final ``RTS``."""
        t = self.mpu.processorCycles + self.offset
        for d in self.devs:
            d.leave(t, self)
        if self.scheduler is not None:
            self.next = max(t, int(self.scheduler.next_entry(t)))

    def ready(self, t):
        """The first cycle from ``t`` every device lets a read go ahead on."""
        while True:
            u = t
            for d in self.devs:
                u = d.ready(u)
            if u == t:
                return t
            t = u

    def cycle(self, i):
        """The machine cycle of bus cycle ``i`` of the instruction."""
        inst = self.inst
        while inst["ci"] <= i:
            if not inst["tm"].writes >> inst["ci"] & 1:
                inst["t"] = self.ready(inst["t"])
            inst["at"], inst["t"], inst["ci"] = inst["t"], inst["t"] + 1, inst["ci"] + 1
        return inst["at"]

    def begin(self):
        """Before an instruction: its timing, and the dummy reads it makes."""
        mpu, ram = self.mpu, self.ram
        pc = mpu.pc
        op, tm = int(ram[pc]), timing(int(ram[pc]))
        idx = (0, mpu.x, mpu.y)[tm.index]
        b1, b2 = int(ram[(pc + 1) & 0xFFFF]), int(ram[(pc + 2) & 0xFFFF])
        base = {6: b1 | b2 << 8, 7: b1 | b2 << 8, 9: int(ram[b1]) | int(ram[(b1 + 1) & 0xFF]) << 8}
        base = base.get(tm.mode, 0)
        cross = bool((base ^ (base + idx)) & 0xFF00)
        t0 = mpu.processorCycles + self.offset
        self.inst = {"tm": tm, "op": op, "t": t0, "t0": t0, "ci": 0, "at": t0, "cross": cross}
        self.inst["old"] = None
        if tm.zdummy != NONE and self.routed(b1) is not None:
            self.read(b1, self.cycle(tm.zdummy), DUMMY)
        if tm.dummy != NONE and (not tm.dummy_cross or cross):
            a = base & 0xFF00 | (base + idx) & 0xFF
            if self.routed(a) is not None:
                self.read(a, self.cycle(tm.dummy), DUMMY)

    def slot(self, addr, write):
        """The bus cycle of the instruction's access of ``addr``."""
        mpu, inst = self.mpu, self.inst
        tm = inst["tm"]
        got = importlib.import_module("jennings.isa").addresses(
            self.ram, mpu.pc, mpu.x, mpu.y, mpu.sp, mpu.a
        )
        order = got["stack"] + got["ptr"]
        if addr in order and addr not in got["data"]:
            return tm.at[order.index(addr)]
        if write:
            return tm.at[-1]
        return tm.at[tm.data] + (tm.cross and inst["cross"] and not tm.rmw)

    def on_read(self, addr):
        """The read subscription: the device's byte where it answers."""
        if self.routed(addr) is None:
            return None
        v = self.read(addr, self.cycle(self.slot(addr, False)))
        self.inst["old"] = v
        return v

    def on_write(self, addr, v):
        """The write subscription: the device takes the byte where it answers."""
        q = self.routed(addr)
        if q is None:
            self.shadow[addr] = v
            return v
        dev, i = self.devs[self.parts[q][0]], self.slot(addr, True)
        if self.inst["tm"].rmw:
            dev.write(addr, self.inst["old"], self.cycle(i - 1), DUMMY)
        dev.write(addr, v, self.cycle(i), 0)
        return self.shadow[addr]

    def settle(self, n):
        """After an instruction of ``n`` cycles: the cycles stolen."""
        self.cycle(n - 1)
        return self.inst["t"] - self.inst["t0"] - n


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def reference_orbit(image, pc, acc, max_cycles, limit, machine, volatile=(), entries=None):
    """``(end, states, accesses, edges)`` of calls of ``pc`` on ``machine`` from the 64 KiB
    ``image``, as ``NativeMPU.orbit(..., machine=)`` gives them over all RAM, run in Python
    over ``NativeMPU.step``; ``machine``'s devices must be Python objects. Each call's
    ``(A, X, Y, P)`` at entry is added to the set ``entries`` where one is given."""
    np = importlib.import_module("numpy")
    mem = importlib.import_module("jennings.memory").NativeMemory(bytes(image))
    native = importlib.import_module("jennings.devices.mpu6502")
    mpu, HOME = native.MPU(memory=mem), native.HOME
    ref = _Reference(mpu, machine)
    vol = {a for r in machine.volatile(volatile) for a in r}
    for a in ref.where:
        mem.subscribe_to_read([a], ref.on_read)
        mem.subscribe_to_write([a], ref.on_write)
    accesses, edges, call = set(), set(), {"volatile": False}

    def seen(addr, write):
        accesses.add(mpu.pc << 17 | write << 16 | addr)
        hit = addr in vol or addr in ref.inputs and ref.routed(addr) is not None
        call["volatile"] |= not write and hit

    mem.observe_data_access(lambda a: seen(a, 0), lambda a, v: seen(a, 1))
    states, end, held = 0, "open", set()
    for k in range(limit + 1):
        key = (bytes(np.frombuffer(mem, np.uint8)), ref.state())
        if key in held:
            end = "closed"
            break
        held.add(key)
        states += 1
        if k == limit:
            break
        ref.enter()
        start = mpu.sp
        for byte in (0x00, 0x01):
            mem[0x100 | mpu.sp] = byte
            mpu.sp = (mpu.sp - 1) & 0xFF
        mpu.a, mpu.pc = acc, pc
        if ref.regs is not None:
            mpu.a, mpu.x, mpu.y, mpu.p = bytes(ref.regs.entry_regs(ref.entered))
        if entries is not None:
            entries.add((mpu.a, mpu.x, mpu.y, mpu.p))
        stop = mpu.processorCycles + max_cycles + 1
        prev = None
        while mpu.sp <= start - 1 and mpu.processorCycles < stop:
            if prev is not None:
                edges.add(prev << 16 | mpu.pc)
            prev = mpu.pc
            ref.begin()
            before = mpu.processorCycles
            mpu.step()
            mpu.processorCycles += ref.settle(mpu.processorCycles - before)
        rose = mpu.sp > start - 1
        returned = (mpu.sp, mpu.pc) == (start, HOME)
        if returned:
            ref.leave()
        if ref.grew:
            held.clear()
            ref.grew = False
        if call["volatile"]:
            end = "volatile"
            break
        if mpu.jammed:
            end = "jam"
            break
        if not returned:
            end = "left" if rose else "cycles"
            break
    return end, states, sorted(accesses), sorted(edges)
