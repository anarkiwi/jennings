"""Instruction counts and inclusive cycle costs for native CPU traces."""

import importlib


class TraceProfile:
    """Profile a trace or concatenated trace segments.

    PC and cycle columns precede each instruction. Stack pointers follow it.
    Supply the initial stack pointer and final cycle counter at the run boundaries.
    """

    def __init__(self, pc, cycles, sp, sp0, end):
        np = importlib.import_module("numpy")
        if sp is None:
            raise ValueError("profiling requires a trace recorded with regs=True")
        self.pc = np.asarray(pc, dtype=np.uint16)
        self.cycles = np.asarray(cycles, dtype=np.uint64)
        self.sp = np.asarray(sp, dtype=np.uint8)
        if (
            self.pc.ndim != 1
            or self.pc.shape != self.cycles.shape
            or self.pc.shape != self.sp.shape
        ):
            raise ValueError("expected equal-length, one-dimensional trace columns")
        self.sp0 = sp0
        self.end = int(end)
        self._np = np

    @property
    def cycles_after(self):
        """Cycle counter after each instruction, including the last."""
        return (
            self._np.append(self.cycles[1:], self._np.uint64(self.end))
            if len(self.pc)
            else self.cycles
        )

    def hits(self):
        """Instruction counts indexed by address."""
        return self._np.bincount(self.pc, minlength=0x10000)

    def subtree(self, entries):
        """Return inclusive cycles and outermost call count for entry addresses.

        A call includes the instruction raising SP above its entry value, or extends
        to the trace end if unfinished. Stack comparisons assume no wraparound.
        """
        np = self._np
        mark = np.zeros(0x10000, dtype=bool)
        mark[list(entries)] = True
        starts = np.flatnonzero(mark[self.pc])
        if not starts.size:
            return 0, 0
        before = self.sp[starts - 1]
        if starts[0] == 0:
            before[0] = self.sp0
        # Only a rising SP can close a call. Group entries by their return threshold.
        rises = np.flatnonzero(self.sp[1:] > self.sp[:-1]) + 1
        if self.sp[0] > self.sp0:
            rises = np.insert(rises, 0, 0)
        ends = np.empty_like(starts)
        for level in np.unique(before):
            exits = rises[self.sp[rises] > level]
            group = before == level
            ends[group] = np.append(exits + 1, len(self.pc))[np.searchsorted(exits, starts[group])]
        outer = np.r_[True, starts[1:] >= np.maximum.accumulate(ends[:-1])]
        boundaries = np.append(self.cycles, np.uint64(self.end))
        costs = boundaries[ends[outer]] - boundaries[starts[outer]]
        return int(costs.sum()), len(costs)
