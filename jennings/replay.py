"""Checkpoints and deterministic replay of a run: step back, and run back to the last write of
an address (docs/replay.md)."""

import hashlib
from bisect import bisect_right
from collections import deque, namedtuple
from operator import attrgetter

from tqdm import tqdm

from jennings.devices.mpu6502 import MPU, Breakpoints
from jennings.memory import NativeMemory

__all__ = ["Checkpoint", "Checkpoints", "MPUMachine", "Nondeterministic", "Recorder", "Saved"]

#: Instruction and cycle counts, the core's ``snapshot()`` and the machine run's ``save()``.
Checkpoint = namedtuple("Checkpoint", "steps cycles core machine")


def _cap(now, target):
    """The ``max_cycles`` that stops a run at the first instruction boundary at or past
    ``target``, from ``now``."""
    return max(target - now - 1, 0) if target > now else None


def _latest(entries, field, at):
    """Index of the last of ``entries`` whose ``field`` is at or before ``at``."""
    found = bisect_right(entries, at, key=attrgetter(field))
    if not found:
        raise ValueError("no checkpoint at or before %s %d" % (field, at))
    return found - 1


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

    def seek(self, steps):
        """Replay to just after instruction ``steps`` from the latest checkpoint before it,
        dropping the checkpoints past it."""
        index = _latest(self.checkpoints, "steps", steps)
        self._restore(self.checkpoints[index])
        self._to(steps)
        del self.checkpoints[index + 1 :]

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
        end = here
        for cp in reversed(self.checkpoints):
            if cp.steps >= here:
                continue
            self._restore(cp)
            found = None
            while self._to(end, watch) == "write" and self.mpu.steps < here:
                found = self.mpu.steps, self.mpu.last_stop
            if found is not None:
                self.seek(found[0])
                return found[1]
            end = cp.steps
        self.seek(here)
        return None


#: A :class:`Checkpoints` entry: the cycle, an untouched ``clone()`` and its ``digest()``.
Saved = namedtuple("Saved", "cycle state digest")


class Nondeterministic(RuntimeError):
    """A replay reached a checkpoint's cycle in another state than the checkpoint's."""


class MPUMachine:
    """A jennings ``mpu``, with a :class:`~jennings.machine.Machine`'s devices, as the
    snapshot protocol :class:`Checkpoints` replays: ``clone()``, ``digest()``, ``cycle`` and
    ``run(limit)``. ``irq_period`` is ``run_until``'s. A clone's memory has no watches,
    observers or callbacks."""

    def __init__(self, mpu, machine=None, *, irq_period=None, _run=None):
        self.mpu, self.machine, self.irq_period = mpu, machine, irq_period
        if _run is None and machine is not None:
            _run = machine.start()
        self.machine_run = _run

    def clone(self):
        """An independent copy."""
        mpu = MPU(memory=NativeMemory())
        mpu.restore(self.mpu.snapshot())
        run = None
        if self.machine_run is not None:
            run = self.machine.start()
            run.load(self.machine_run.save())
        return MPUMachine(mpu, self.machine, irq_period=self.irq_period, _run=run)

    def digest(self):
        """A hash of the whole state."""
        h = hashlib.blake2b(self.mpu.snapshot(), digest_size=16)
        if self.machine_run is not None:
            h.update(self.machine_run.save())
        return h.digest()

    @property
    def cycle(self):
        """The cycle count: where the next instruction starts."""
        return self.mpu.processorCycles

    def run(self, limit):
        """Run to the first instruction boundary at or after cycle ``limit``."""
        cap = _cap(self.cycle, limit)
        if cap is not None:
            self.mpu.run_until(
                max_cycles=cap,
                machine=self.machine_run,
                irq_period=self.irq_period,
                stop_on_jam=False,
            )
        return self.cycle


def _run_to(machine, limit):
    return machine.run(limit)


class Checkpoints:
    """A ring of checkpoints of ``machine`` taken every ``every`` cycles as it runs, and
    replays from them, over the snapshot protocol: ``clone()`` an independent copy,
    ``digest()`` bytes, ``cycle`` and ``run(limit)`` to the first instruction boundary at or
    after cycle ``limit`` (:class:`MPUMachine` gives it to a jennings MPU).

    ``keep`` bounds the checkpoints, dropping the oldest. A replay reaching a checkpoint's
    cycle checks its digest and raises :class:`Nondeterministic` on a difference.
    ``pin_first`` keeps the first checkpoint whatever ``keep`` says, ``keep`` then bounding
    the others, so replays reach back to it.
    ``progress`` shows replays that scan back across checkpoints. ``run(machine, limit)``
    replaces ``machine.run(limit)`` for the machine and every clone, for a machine whose
    ``run`` needs an argument to stop at an instruction boundary.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(
        self, machine, every=100_000, keep=None, progress=None, *, run=None, pin_first=False
    ):
        if every <= 0 or (keep is not None and keep < 1):
            raise ValueError("every and keep must be positive")
        self.machine = machine
        self.every, self.keep, self.progress = every, keep, progress
        self.go = run if run is not None else _run_to
        self.pin_first = pin_first
        self.saved = []
        self.checkpoint()

    @property
    def cycle(self):
        """The live machine's cycle."""
        return self.machine.cycle

    @property
    def start(self):
        """The oldest checkpoint's cycle: the first one's, with ``pin_first``."""
        return self.saved[0].cycle

    def first(self):
        """A fresh clone of the oldest checkpoint: the first one, with ``pin_first``."""
        return self.saved[0].state.clone()

    def checkpoint(self):
        """Take a checkpoint where the machine stands."""
        m = self.machine
        cp = Saved(m.cycle, m.clone(), m.digest())
        while self.saved and self.saved[-1].cycle >= cp.cycle:
            self.saved.pop()
        self.saved.append(cp)
        if self.keep is not None:
            first = int(self.pin_first)
            del self.saved[first : max(first, len(self.saved) - self.keep)]
        return cp

    def run(self, limit):
        """Run to the first instruction boundary at or after cycle ``limit``, checkpointing
        every ``every`` cycles; the cycle reached."""
        while self.cycle < limit:
            due = self.saved[-1].cycle + self.every
            before = self.cycle
            self.go(self.machine, min(due, limit))
            if self.cycle >= due:
                self.checkpoint()
            if self.cycle == before:
                break
        return self.cycle

    def seek(self, cycle):
        """Replay from the latest checkpoint at or before ``cycle`` to the first instruction
        boundary at or after it, dropping the checkpoints past it; the cycle reached."""
        index = _latest(self.saved, "cycle", cycle)
        m = self.saved[index].state.clone()
        self.go(m, cycle)
        self.machine = m
        del self.saved[bisect_right(self.saved, m.cycle, lo=index, key=attrgetter("cycle")) :]
        return m.cycle

    def _segments(self):
        """Checkpoint intervals in reverse order with the expected end digest, if saved."""
        end, digest = self.cycle, None
        for cp in reversed(self.saved):
            if cp.cycle < end:
                yield cp, end, digest
            if cp.cycle <= end:
                end, digest = cp.cycle, cp.digest

    def _boundaries(self, m, until, digest):
        """Yield instruction boundaries in one segment and verify its saved endpoint."""
        while m.cycle < until:
            before = m.cycle
            self.go(m, before + 1)
            if m.cycle == before:
                return
            if m.cycle == until and digest is not None and digest != m.digest():
                raise Nondeterministic("replay differs at cycle %d" % m.cycle)
            yield m.cycle

    def step_back(self, n=1):
        """Undo the last ``n`` instructions; the cycle reached."""
        left = n
        for cp, end, digest in self._segments():
            capacity = min(left, end - cp.cycle) + 1 if left >= 0 else None
            marks = deque([cp.cycle], maxlen=capacity)
            marks.extend(self._boundaries(cp.state.clone(), end, digest))
            if len(marks) > left:
                return self.seek(marks[-1 - left])
            left -= len(marks) - 1
        raise ValueError("fewer than %d instructions since the oldest checkpoint" % n)

    def last_change(self, probe):
        """Run back to the boundary just after the last instruction that changed
        ``probe(machine)``, as a memory read or a register, that the run has since passed;
        the cycle there, or None, leaving the machine here, when none did since the oldest
        checkpoint."""
        shown = tqdm(
            total=self.cycle - self.start,
            desc="last change",
            unit="cycle",
            disable=not self.progress,
        )
        try:
            for cp, end, digest in self._segments():
                m = cp.state.clone()
                last, found = probe(m), None
                for at in self._boundaries(m, end, digest):
                    value = probe(m)
                    if value != last:
                        found, last = at, value
                shown.update(end - cp.cycle)
                if found is not None:
                    return self.seek(found)
        finally:
            shown.close()
        return None
