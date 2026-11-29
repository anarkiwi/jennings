"""Every event of a routine's calls from a repeat of its kept cells, its sink groups followed.

The fed cells (those tainting an address or a branch, with their ancestors) less the sink
groups nothing else among them depends on are the kept cells; each unit of sinks sharing a site
is followed by its transitions through the kept cells' cycle until it repeats (``docs/memo.md``).
"""

import importlib
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from jennings.devices.mpu6502 import REG

#: The most calls a unit is followed for.
CHAIN = 1 << 24
#: The most situations run in following the units of a routine.
RUNS = 1 << 17
#: ``NativeMPU.p`` bits of the flag locations ``REG + 8`` (C) to ``REG + 14`` (N).
_FLAGS = {8: 0x01, 9: 0x02, 10: 0x04, 11: 0x08, 12: 0x10, 13: 0x40, 14: 0x80}


@dataclass
class Unit:
    """Sink groups followed together: their cells, the kept cells their next values and
    their sites' events depend on (``context``), and what following them ran."""

    cells: list
    context: list
    cols: list = field(default_factory=list)
    table: dict = field(default_factory=dict)
    runs: int = 0
    steps: int = 0


def units(comps):
    """``(kept, units, depth)`` of :class:`~jennings.coverage.components.Components` ``comps``:
    the fed cells less their sink groups, those groups joined where a site depends on two, and
    the longest chain of groups among the fed cells."""
    fed = set(comps.feed)
    g = nx.DiGraph()
    g.add_nodes_from(fed)
    g.add_edges_from((s, c) for c in fed for s in comps.deps.get(c, ()) if s in fed and s != c)
    cond = nx.condensation(g)
    sinks = [set(cond.nodes[n]["members"]) for n in cond if cond.out_degree(n) == 0]
    sites = [set(v) & fed for (_pc, kind), v in comps.sites.items() if kind != "v"]
    joined = []
    for s in sinks:
        touching = [u for u in joined if any(site & s and site & u for site in sites)]
        for u in touching:
            joined.remove(u)
            s = s.union(*touching)
        joined.append(s)
    out = set().union(*joined) if joined else set()
    kept = sorted(fed - out)
    found = []
    for u in joined:
        parents = set().union(*(comps.deps.get(c, ()) for c in u)) & set(kept)
        shared = set().union(*(site for site in sites if site & u)) & set(kept)
        found.append(Unit(sorted(u), sorted(parents | shared)))
    return kept, found, nx.dag_longest_path_length(cond) + 1 if fed else 0


class Machine:
    """One machine reset to a routine's state before each call, its locations (memory, or
    ``REG`` + a register index) set and read in bulk."""

    def __init__(self, state, cells):
        C = importlib.import_module("jennings.coverage.components")
        self.m, self.base = C.machine(state), np.frombuffer(bytes(state.memory), np.uint8)
        self.ram = np.frombuffer(self.m.memory, np.uint8)
        self.regs = state.a, state.x, state.y, state.sp, state.p
        cells = np.asarray(cells, np.int64)
        self.mem = np.flatnonzero(cells < REG)
        self.at = cells[self.mem]
        self.reg = [(i, int(c) - REG) for i, c in enumerate(cells) if c >= REG]

    def put(self, values):
        """Reset to the state, then set the locations to ``values``."""
        m = self.m
        self.ram[:] = self.base
        self.ram[self.at] = values[self.mem]
        m.a, m.x, m.y, m.sp, m.p = self.regs
        for i, r in self.reg:
            if r == 1:
                m.x = int(values[i])
            elif r == 2:
                m.y = int(values[i])
            else:
                bit = _FLAGS[r]
                m.p = m.p | bit if values[i] else m.p & ~bit

    def get(self):
        """The locations' values."""
        out = np.empty(len(self.mem) + len(self.reg), np.uint8)
        out[self.mem] = self.ram[self.at]
        m = self.m
        for i, r in self.reg:
            out[i] = m.x if r == 1 else m.y if r == 2 else bool(m.p & _FLAGS[r])
        return out


@dataclass
class Cycle:
    """The stepped calls: ``rows`` of ``cells`` (the kept cells first) at each entry, the kept
    cells' first repeat (``tail``, ``period``), the routine (``state``; ``entry`` its ``pc``,
    ``acc`` and ``max_cycles``) and its ``volatile`` memory."""

    rows: np.ndarray
    cells: list
    kept: int
    tail: int
    period: int
    machine: Machine
    entry: tuple
    volatile: np.ndarray

    def phase(self, t):
        """The stepped call whose kept cells are those of call ``t``."""
        return t if t < self.tail + self.period else self.tail + (t - self.tail) % self.period

    def call(self, t, unit, own):
        """``(next own state, accesses, edges, kept after)`` of a call from the state at call
        ``t`` with ``unit``'s cells (columns ``unit.cols``) set to ``own``; None where it reads
        volatile memory."""
        row = self.rows[self.phase(t)].copy()
        row[unit.cols] = np.frombuffer(own, np.uint8)
        self.machine.put(row)
        pc, acc, max_cycles = self.entry
        trace, accesses = self.machine.m.run_to_rts_accesses(pc, acc, max_cycles)
        pcs = np.asarray(trace.pc, np.uint64)
        edges = pcs[:-1] << np.uint64(16) | pcs[1:]
        accesses = np.asarray(accesses, np.uint64)
        loads = accesses[(accesses >> np.uint64(16)) & np.uint64(1) == 0] & np.uint64(0xFFFF)
        if self.volatile[loads.astype(np.int64)].any():
            return None
        after = self.machine.get()
        return after[unit.cols].tobytes(), accesses, edges, after[: self.kept].tobytes()


class Events:
    """Accesses and edges gathered in chunks, merged into sorted unique arrays."""

    def __init__(self):
        self.parts, self.size, self.merged = ([], []), 0, (np.zeros(0, np.uint64),) * 2
        self.runs = 0

    def add(self, accesses, edges):
        """Add one call's ``accesses`` and ``edges``."""
        self.parts[0].append(accesses)
        self.parts[1].append(edges)
        self.size += len(accesses) + len(edges)
        if self.size > 1 << 22:
            self.merge()

    def merge(self):
        """``(accesses, edges)`` so far."""
        self.merged = tuple(
            np.unique(np.concatenate([m, *p])) for m, p in zip(self.merged, self.parts)
        )
        self.parts, self.size = ([], []), 0
        return self.merged


def follow(cycle, unit, col, events):
    """Follow ``unit`` from the stepped calls through ``cycle`` until its state at the cycle's
    start repeats, adding the events of each situation the stepped calls did not meet to
    :class:`Events` ``events``; False where a call leaves the kept cycle or reads volatile
    memory, or the routine's situations run pass :data:`RUNS`."""
    rows, end = cycle.rows, cycle.tail + cycle.period
    unit.cols = [col[c] for c in unit.cells]
    ctx = [col[c] for c in unit.context]
    owns = [r.tobytes() for r in rows[:, unit.cols]]
    ctxs = [r.tobytes() for r in rows[:, ctx]]
    keptb = [r.tobytes() for r in rows[: end + 1, : cycle.kept]]
    for t in range(len(rows) - 1):
        unit.table.setdefault((owns[t], ctxs[t]), owns[t + 1])
    own, aligned, t = owns[end], {}, end
    while unit.steps < CHAIN:
        p = cycle.phase(t)
        if p == cycle.tail:
            if own in aligned:
                return True
            aligned[own] = t
        key = (own, ctxs[p])
        if key not in unit.table:
            if events.runs >= RUNS:
                return False
            events.runs += 1
            got = cycle.call(t, unit, own)
            unit.runs += 1
            if got is None:
                return False
            nxt, accesses, edges, after = got
            if after != keptb[cycle.phase(t + 1)]:
                return False
            events.add(accesses, edges)
            unit.table[key] = nxt
        own = unit.table[key]
        unit.steps += 1
        t += 1
    return False


def kept_orbit(comps, entry, state, volatile, calls):
    """``(accesses, edges, stats)`` of every call from ``state`` (``entry`` its ``pc``, ``acc``
    and ``max_cycles``) by a repeat within ``calls`` of the kept cells of ``comps``, each unit
    followed; None where there is no unit, no repeat, or a unit cannot be followed."""
    C = importlib.import_module("jennings.coverage.components")
    kept, found, depth = units(comps)
    if not found:
        return None
    cells = kept + [c for u in found for c in u.cells]
    pc, acc, max_cycles = entry
    rows = np.asarray(C.trajectory(state, pc, cells, calls, acc=acc, max_cycles=max_cycles))
    memo = importlib.import_module("jennings.memo")
    rep = memo._first_repeat(rows[:, : len(kept)]) if kept else (0, 1)
    if rep is None:
        return None
    vol = np.zeros(0x10000, bool)
    for r in volatile:
        vol[r.start : r.stop] = True
    machine = Machine(state, cells)
    cycle = Cycle(rows, cells, len(kept), rep[0], rep[1] - rep[0], machine, entry, vol)
    col = {c: i for i, c in enumerate(cells)}
    learned = np.unique(np.fromiter((a << 16 | b for a, b in comps.edges), np.uint64))
    events = Events()
    if not all(follow(cycle, u, col, events) for u in found):
        return None
    more = events.merge()
    if not np.isin(more[1], learned).all():
        return None
    run = C.Calls(state, pc, acc=acc, max_cycles=max_cycles).run(calls)
    accesses = memo._orbit_keys(run.seen("accesses", calls)[0], volatile)
    if accesses is None:
        return None
    accesses = np.union1d(accesses, more[0])
    edges = np.union1d(run.seen("edges", calls)[0], more[1])
    stats = {"learned": calls, "persistent": len(comps.persistent), "fed": len(comps.feed)}
    stats.update(kept=len(kept), units=len(found), depth=depth, tail=rep[0], period=rep[1] - rep[0])
    stats.update(runs=sum(u.runs for u in found), steps=sum(u.steps for u in found))
    return accesses, edges, stats
