"""Checkpoints and deterministic replay of a run: step back, and run back to the last write of
an address (docs/replay.md)."""

import hashlib
from collections import namedtuple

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
    """The last of ``entries`` whose ``field`` is at or before ``at``."""
    found = [e for e in entries if getattr(e, field) <= at]
    if not found:
        raise ValueError("no checkpoint at or before %s %d" % (field, at))
    return found[-1]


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
        return _latest(self.checkpoints, "steps", steps)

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

    def _base(self, cycle):
        return _latest(self.saved, "cycle", cycle)

    def seek(self, cycle):
        """Replay from the latest checkpoint at or before ``cycle`` to the first instruction
        boundary at or after it, dropping the checkpoints past it; the cycle reached."""
        m = self._base(cycle).state.clone()
        self.go(m, cycle)
        self.machine = m
        self.saved = [c for c in self.saved if c.cycle <= m.cycle]
        return m.cycle

    def _boundaries(self, m, until):
        """Step ``m`` an instruction at a time to cycle ``until``, checking checkpoints;
        each boundary reached."""
        digests = {c.cycle: c.digest for c in self.saved}
        while m.cycle < until:
            before = m.cycle
            self.go(m, before + 1)
            if m.cycle == before:
                return
            want = digests.get(m.cycle)
            if want is not None and want != m.digest():
                raise Nondeterministic("replay differs at cycle %d" % m.cycle)
            yield m.cycle

    def step_back(self, n=1):
        """Undo the last ``n`` instructions; the cycle reached."""
        here = self.cycle
        for cp in reversed(self.saved):
            if cp.cycle >= here:
                continue
            m = cp.state.clone()
            marks = [cp.cycle] + list(self._boundaries(m, here))
            if len(marks) > n:
                return self.seek(marks[-1 - n])
        raise ValueError("fewer than %d instructions since the oldest checkpoint" % n)

    def last_change(self, probe):
        """Run back to the boundary just after the last instruction that changed
        ``probe(machine)``, as a memory read or a register, that the run has since passed;
        the cycle there, or None, leaving the machine here, when none did since the oldest
        checkpoint."""
        here = self.cycle
        ends = [c.cycle for c in self.saved[1:]] + [here]
        segments = [(cp, end) for cp, end in zip(self.saved, ends) if cp.cycle < here]
        shown = tqdm(
            total=here - segments[0][0].cycle if segments else 0,
            desc="last change",
            unit="cycle",
            disable=not self.progress,
        )
        try:
            for cp, end in reversed(segments):
                m = cp.state.clone()
                last, found = probe(m), None
                for at in self._boundaries(m, min(end, here)):
                    value = probe(m)
                    if value != last:
                        found, last = at, value
                shown.update(min(end, here) - cp.cycle)
                if found is not None:
                    return self.seek(found)
        finally:
            shown.close()
        return None
