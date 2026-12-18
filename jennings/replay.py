"""Checkpoints and deterministic replay of a run: step back, and run back to the last write of
an address (docs/replay.md)."""

from collections import namedtuple

from jennings.devices.mpu6502 import Breakpoints

__all__ = ["Checkpoint", "Recorder"]

#: Instruction and cycle counts, the core's ``snapshot()`` and the machine run's ``save()``.
Checkpoint = namedtuple("Checkpoint", "steps cycles core machine")


def _cap(now, target):
    """The ``max_cycles`` that stops a run at the first instruction boundary at or past
    ``target``, from ``now``."""
    return max(target - now - 1, 0) if target > now else None


class Recorder:
    """Runs ``mpu`` with a checkpoint every ``interval`` cycles, and replays from them.

    ``machine`` gives devices whose state persists across runs and is checkpointed;
    ``irq_period`` is ``run_until``'s; ``keep`` bounds the checkpoints, dropping the oldest.
    A replay is exact when the run is deterministic, Python callbacks included.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(self, mpu, machine=None, *, interval=100_000, irq_period=None, keep=None):
        if interval <= 0 or (keep is not None and keep < 1):
            raise ValueError("interval and keep must be positive")
        self.mpu = mpu
        self.machine = None if machine is None else machine.start()
        self.interval, self.irq_period, self.keep = interval, irq_period, keep
        self.checkpoints = []
        self.checkpoint()

    @property
    def steps(self):
        """Instructions executed: the recorder's position."""
        return self.mpu.steps

    def checkpoint(self):
        """Take a checkpoint where the run stands."""
        state = None if self.machine is None else self.machine.save()
        cp = Checkpoint(self.mpu.steps, self.mpu.processorCycles, self.mpu.snapshot(), state)
        while self.checkpoints and self.checkpoints[-1].steps >= cp.steps:
            self.checkpoints.pop()
        self.checkpoints.append(cp)
        if self.keep is not None:
            del self.checkpoints[: -self.keep]
        return cp

    def _restore(self, cp):
        self.mpu.restore(cp.core)
        if self.machine is not None:
            self.machine.load(cp.machine)

    def _run(self, **kw):
        return self.mpu.run_until(machine=self.machine, irq_period=self.irq_period, **kw)

    def _to(self, steps, breaks=None):
        """Replay until instruction ``steps`` or a hit of ``breaks``; the reason."""
        reason = "steps"
        while self.mpu.steps < steps:
            before = self.mpu.steps
            left = steps - before
            reason = self._run(max_steps=left, breaks=breaks, stop_on_jam=False)
            if reason in ("write", "read", "pc") or self.mpu.steps == before:
                break
        return reason

    def run(self, max_cycles=None, breaks=None, max_steps=None, **kw):
        """``run_until`` with checkpoints, its other arguments ``kw``; the reason it stopped."""
        end = None if max_cycles is None else self.mpu.processorCycles + max_cycles + 1
        last = None if max_steps is None else self.mpu.steps + max_steps
        while True:
            due = self.checkpoints[-1].cycles + self.interval
            target = due if end is None else min(due, end)
            left = None if last is None else last - self.mpu.steps
            reason = self._run(
                max_cycles=_cap(self.mpu.processorCycles, target),
                breaks=breaks,
                max_steps=left,
                **kw,
            )
            if self.mpu.processorCycles >= due:
                self.checkpoint()
            if reason != "cycles" or (end is not None and self.mpu.processorCycles >= end):
                return reason

    def _base(self, steps):
        """The latest checkpoint at or before instruction ``steps``."""
        cps = [c for c in self.checkpoints if c.steps <= steps]
        if not cps:
            raise ValueError("no checkpoint at or before instruction %d" % steps)
        return cps[-1]

    def seek(self, steps):
        """Replay to just after instruction ``steps`` from the latest checkpoint before it,
        dropping the checkpoints past it."""
        self._restore(self._base(steps))
        self._to(steps)
        self.checkpoints = [c for c in self.checkpoints if c.steps <= steps]

    def step_back(self, n=1):
        """Undo the last ``n`` instructions."""
        self.seek(self.mpu.steps - n)

    def last_write(self, addr):
        """Run back to just after the last write of ``addr`` that the run has since passed.

        Returns its :class:`~jennings.devices.mpu6502.StopInfo`, or None, leaving the run
        here, when none did since the oldest checkpoint.
        """
        here = self.mpu.steps
        watch = Breakpoints()
        watch.watch(addr, write=True)
        for cp in reversed([c for c in self.checkpoints if c.steps < here]):
            self._restore(cp)
            found = None
            while self._to(here, watch) == "write" and self.mpu.steps < here:
                found = self.mpu.steps, self.mpu.last_stop
            if found is not None:
                self.seek(found[0])
                return found[1]
        self.seek(here)
        return None
