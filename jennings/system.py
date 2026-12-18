"""Several CPUs on one timeline: exact clocks, shared open-collector lines and catch-up sync
(docs/multicpu.md)."""

import importlib

__all__ = ["System"]


def _opt(v):
    return None if v is None else int(v)


class System:  # pylint: disable=too-many-public-methods
    """``cores``, each ``(mpu, hz)`` or ``(mpu, hz, machine)``, the first leading; the others
    run only to catch up with it, when its devices touch the wires and every ``quantum`` of
    its cycles. ``hz`` is a clock, or a list of the clocks the core may run at, starting at
    the first. ``machine`` is a :class:`~jennings.machine.Machine` or a ``MachineRun``."""

    def __init__(self, cores, quantum):
        core = importlib.import_module("jennings._core")
        self.mpus, self.machines = [], []
        native = []
        for entry in cores:
            mpu, hz = entry[0], entry[1]
            hz = [int(f) for f in hz] if isinstance(hz, (list, tuple)) else int(hz)
            machine = entry[2] if len(entry) > 2 else None
            if machine is not None and hasattr(machine, "start"):
                machine = machine.start()
            self.mpus.append(mpu)
            self.machines.append(machine)
            native.append((mpu.native_core, hz, machine))
        self._sys = core.System(native, int(quantum))

    def run(self, cycles):
        """Run the leader ``cycles`` more cycles, and the others to the same tick."""
        self._sys.run(int(cycles))

    def save(self):
        """The whole system's state as bytes."""
        return self._sys.save()

    def load(self, state):
        """Restore a :meth:`save` of this system."""
        self._sys.load(state)

    def set_clock(self, core, hz, cycles=None):
        """Run core ``core`` at ``hz`` from its cycle ``cycles`` on (default: its next
        instruction)."""
        self._sys.set_clock(int(core), int(hz), _opt(cycles))

    @property
    def clocks(self):
        """Each core's clock in Hz at its current instruction."""
        return self._sys.clocks

    @property
    def ticks_per_second(self):
        """The timeline's resolution: the least common multiple of the clocks."""
        return self._sys.ticks_per_second

    @property
    def low(self):
        """The wires held low as of the leader's next instruction, one bit each."""
        return self._sys.low

    @property
    def now(self):
        """The tick the leader's next instruction starts on."""
        return self._sys.now

    def run_until(self, mask, limit):
        """Run until the level of a line in ``mask`` differs from its level now, or to tick
        ``limit``: the tick of the change, or None at the limit. The leader stops at its
        first instruction boundary at or after it, the others before it."""
        return self._sys.run_until(int(mask), int(limit))

    def add_source(self):
        """A source of drives that is not a core, driven between runs; its index."""
        return self._sys.add_source()

    @property
    def sources(self):
        """How many sources drive the wires: the cores, then the others and the gates."""
        return self._sys.sources

    def drive(self, source, line, low, at):
        """Pull ``line`` low (``low``) or release it for ``source`` from tick ``at`` on, not
        before the last change of the line by the source."""
        self._sys.drive(int(source), int(line), bool(low), int(at))

    def schedule(self, source, changes, after=None, mask=0xFFFFFFFF):
        """Replace ``source``'s changes of the lines in ``mask`` after tick ``after`` (all
        of them when None) with ``changes``, ``(tick, lines held low)``."""
        changes = [(int(t), int(low)) for t, low in changes]
        self._sys.schedule(int(source), changes, None if after is None else int(after), int(mask))

    def set_rise(self, line, ticks, source=None):
        """A released ``line`` reads low ``ticks`` more: for every source without its own,
        or for ``source`` only (``ticks`` None: the line's again)."""
        self._sys.set_rise(int(line), _opt(ticks), _opt(source))

    def set_access(self, core, num, den):
        """Core ``core``'s devices reach the wires ``num / den`` of the way through a
        cycle."""
        self._sys.set_access(int(core), int(num), int(den))

    def set_jitter(self, core, ticks, seed=0):
        """Jitter core ``core``'s jittered reads by a uniform whole number of ticks in
        ``-ticks..ticks``, seeded."""
        self._sys.set_jitter(int(core), int(ticks), int(seed))

    def set_history(self, ticks):
        """Keep at least ``ticks`` of drives behind the slowest core, for :meth:`edges`."""
        self._sys.set_history(int(ticks))

    def low_at(self, at):
        """The lines low at tick ``at``, one bit each."""
        return self._sys.low_at(int(at))

    def next_event(self, after):
        """The first tick after ``after`` on which a source asserts a line or a release's
        rise ends, whether or not the level changes; None when none is known."""
        return self._sys.next_event(int(after))

    def edges(self, source, line, since=0):
        """``source``'s changes of ``line`` at or after tick ``since``: ``(tick, low)``."""
        return self._sys.edges(int(source), int(line), int(since))

    @property
    def version(self):
        """Changes to the drives so far."""
        return self._sys.version
