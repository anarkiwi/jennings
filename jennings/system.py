"""Several CPUs on one timeline: exact clocks, shared open-collector lines and catch-up sync
(docs/multicpu.md)."""

import importlib

__all__ = ["System"]


class System:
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
        self._sys.set_clock(int(core), int(hz), None if cycles is None else int(cycles))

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
