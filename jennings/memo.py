"""An entry's orbit without emulating what is already known.

:func:`orbit` gives what :meth:`~jennings.devices.mpu6502.NativeMPU.orbit` gives, from
determinism alone: calls are cut into units, each memoised on exactly the registers and written
memory it read, so a unit whose reads match a stored one's is replayed rather than run, and a
repeated state is confirmed by comparing the states (see ``docs/memo.md``).
"""

import importlib

#: Where calls are cut into units: a whole call; at subroutine entries and returns; at those
#: and backward branch targets; or at those and inside the units of a start PC that come to be
#: many.
GRAINS = ("call", "sub", "loop", "split")
#: The ``fibre`` that is chosen from the routine: the state it carries that nothing follows.
AUTO = "auto"


def _loose(mpu, pc, **kw):
    """:func:`jennings.coverage.counters.loose`, which needs the ``coverage`` extra, of ``mpu``."""
    return importlib.import_module("jennings.coverage.counters").loose(mpu, pc, **kw)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def orbit(mpu, pc, acc, max_cycles, limit, grain="split", fibre=None, **state):
    """``(end, states, accesses, edges, stats)`` of calls of ``pc`` on the native ``mpu``.

    All but ``stats``, and the memory and registers left, are those of ``mpu.orbit`` with the
    same ``state`` (its ``keep``, ``volatile``, ``remap``, ``cells`` and ``machine``, a
    :class:`~jennings.machine.Machine`). ``grain`` is one of :data:`GRAINS`, ``fibre`` cells to
    set apart (``docs/memo.md``), or :data:`AUTO` for those ``counters.loose`` finds (none where
    a call it learns from fails).
    """
    core = mpu._core
    state["grain"] = GRAINS.index(grain)
    if state.get("machine") is not None:
        state["machine"] = state["machine"].native()
    if fibre == AUTO:
        try:
            fibre = list(_loose(mpu, pc, acc=acc, max_cycles=max_cycles, remap=state.get("remap")))
        except RuntimeError:
            fibre = None
    *found, stats = core.memo_orbit(pc, acc, max_cycles, limit, fibre=fibre, **state)
    return found[0], found[1], memoryview(found[2]).cast("Q"), memoryview(found[3]).cast("Q"), stats


#: Calls :func:`flow` runs the memo to first, returning its result where it ends by then.
QUICK = 1 << 18
#: The fewest calls :func:`flow` learns from.
FIRST = 1 << 10
#: The registers that carry state from one call into the next: X, Y and the flags but B.
STATE_REGS = (1, 2, 8, 9, 10, 11, 13, 14)
#: Census access kinds that read memory (``pc << 19 | kind << 16 | address``).
_READS = (0, 1, 4)


def _orbit_keys(census_accesses, volatile):
    """``NativeMPU.orbit`` access keys (``pc << 17 | write << 16 | address``, data loads and
    stores only, ascending) of census access keys (``pc << 19 | kind << 16 | address``); None
    where one of them reads an address of ``volatile``."""
    np = importlib.import_module("numpy")
    a = np.asarray(census_accesses, np.uint64)
    kind, addr = ((a >> np.uint64(16)) & np.uint64(7)).astype(int), a & np.uint64(0xFFFF)
    vol = np.zeros(0x10000, bool)
    for r in volatile:
        vol[r.start : r.stop] = True
    if (np.isin(kind, _READS) & vol[addr.astype(int)]).any():
        return None
    data = (kind == 0) | (kind == 2)
    write = (kind[data] == 2).astype(np.uint64)
    pc = a[data] >> np.uint64(19)
    return np.unique(pc << np.uint64(17) | write << np.uint64(16) | addr[data])


def _first_repeat(rows):
    """``(i, j)``: the first row ``j`` of uint8 ``rows`` equal to an earlier row ``i``, or None."""
    np = importlib.import_module("numpy")
    rows = np.ascontiguousarray(rows)
    keys = rows.view(np.dtype((np.void, rows.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    again = np.flatnonzero(first[inverse] < np.arange(len(keys)))
    return None if again.size == 0 else (int(first[inverse[again[0]]]), int(again[0]))


class _Seen:  # pylint: disable=too-few-public-methods
    """What :meth:`~jennings.coverage.components.Calls.seen` gives of ``ran``'s accesses and
    edges, kept apart from its census so the census can go."""

    def __init__(self, ran):
        self.calls = ran.calls
        self._got = {name: ran.seen(name, ran.calls) for name in ("accesses", "edges")}

    def seen(self, name, calls):
        """``(items, at)`` of ``name`` first seen in the first ``calls`` calls."""
        items, at = self._got[name]
        n = int(importlib.import_module("numpy").searchsorted(at, calls))
        return items[:n], at[:n]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _learned(state, pc, calls, volatile, kw, cache, cells=()):
    """``(comps, seen, rows)``: the components of ``calls`` calls of ``pc`` from ``state``, the
    :class:`_Seen` of the census they were learned on and its ``{cell: column}`` of ``cells``
    over ``calls + 1`` entries (empty where a call fails), from ``cache`` (by calls) where they
    were the last learned, else learned and kept there alone."""
    if calls not in cache:
        cache.clear()
        C = importlib.import_module("jennings.coverage.components")
        ran = C.Calls(state, pc, cells, **kw)
        comps = C.learn(state, pc, calls, exclude=tuple(volatile), ran=ran, **kw)
        rows = {}
        if cells:
            try:
                got = ran.run(max(ran.calls, calls + 1)).rows(calls + 1)
                rows = {c: got[:, i] for i, c in enumerate(ran.cells)}
            except RuntimeError:
                pass
        cache[calls] = comps, _Seen(ran), rows
    return cache[calls]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _fed(mpu, pc, acc, max_cycles, calls, volatile, cache=None, cells=(), runs=None):
    """``(accesses, edges, stats)`` of every call of ``pc`` from ``mpu``'s state, proven by a
    repeat within ``calls`` calls of the cells the calls' events depend on; else None. The
    learning goes in ``cache`` (see :func:`_learned`), its census recording ``cells``; the kept
    route may run ``runs`` situations at most (None: ``kept.RUNS``)."""
    C = importlib.import_module("jennings.coverage.components")
    np = importlib.import_module("numpy")
    state, kw = C.machine(mpu), {"acc": acc, "max_cycles": max_cycles}
    cache = {} if cache is None else cache
    try:
        comps, seen, held = _learned(state, pc, calls, volatile, kw, cache, cells)
        cells = sorted(comps.feed)
        rows = None
        if cells and set(cells) <= set(held):
            rows = np.ascontiguousarray(np.stack([held[c] for c in cells], axis=1))
        elif cells:
            rows = C.trajectory(state, pc, cells, calls, **kw)
        found = _first_repeat(rows) if cells else (0, 1)
        if found is None:
            kept = importlib.import_module("jennings.kept")
            entry = (pc, acc, max_cycles)
            got = kept.kept_orbit(comps, entry, state, volatile, rows, ran=seen, runs=runs)
            return None if got is None else (got[0], got[1], {"route": "kept", **got[2]})
    except RuntimeError:
        return None
    stats = {"route": "fed", "learned": calls}
    return _events(state, pc, kw, volatile, (found[1], stats, comps, found[0]), seen)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def calls_seen(state, pc, kw, volatile, calls, ran=None):
    """``(accesses, edges)``: the orbit keys of the data accesses and the sorted edge keys of
    the first ``calls`` calls of ``pc`` from ``state``; None where a call loads ``volatile``
    memory. ``ran``, :class:`~jennings.coverage.components.Calls` (or :class:`_Seen`) of at
    least those calls, gives them, else a census of them does."""
    if ran is None or ran.calls < calls:
        ran = importlib.import_module("jennings.coverage.components").Calls(state, pc, **kw)
        ran.run(calls)
    accesses = _orbit_keys(ran.seen("accesses", calls)[0], volatile)
    if accesses is None:
        return None
    return accesses, importlib.import_module("numpy").sort(ran.seen("edges", calls)[0])


def _events(state, pc, kw, volatile, found, ran=None):
    """``(accesses, edges, stats)`` of the first ``calls`` calls of ``pc`` from ``state`` (as
    :func:`calls_seen`), ``found`` ``(calls, stats, comps, tail)``: the fed cells of ``comps``
    repeating first at entry ``calls`` (``tail`` the earlier one, None where unknown)."""
    calls, stats, comps, tail = found
    got = calls_seen(state, pc, kw, volatile, calls, ran)
    if got is None:
        return None
    stats = {**stats, "persistent": len(comps.persistent), "fed": len(comps.feed)}
    if tail is not None:
        stats.update(tail=tail, period=calls - tail)
    return (*got, stats)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _far(mpu, pc, acc, max_cycles, limit, learned, volatile, cache=None, runs=None):
    """:func:`_fed` past the calls learned: the memo over the fed cells alone to their first
    repeat within ``limit`` calls, learned again over the calls to it until no call before
    the repeat adds a fed cell; None where they do not repeat. ``cache`` and ``runs`` as
    :func:`_fed` takes them."""
    C = importlib.import_module("jennings.coverage.components")
    state, kw = C.machine(mpu), {"acc": acc, "max_cycles": max_cycles}
    cache = {} if cache is None else cache
    try:
        (comps, ran, _), tried = _learned(state, pc, learned, volatile, kw, cache), learned
        while True:
            cells = sorted(comps.feed)
            got = orbit(C.machine(mpu), pc, acc, max_cycles, limit, cells=cells, volatile=volatile)
            if got[0] != "closed":
                run = acc, max_cycles, limit, learned, tried
                return _kept_far(mpu, pc, run, comps, volatile, cache, runs)
            if got[1] <= learned:
                stats = {"route": "fed-far", "learned": learned, "memo": got[4]["calls"]}
                return _events(state, pc, kw, volatile, (got[1], stats, comps, None), ran)
            learned = got[1]
            comps, ran, _ = _learned(state, pc, learned, volatile, kw, cache)
    except RuntimeError:
        return None


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _kept_far(mpu, pc, run, comps, volatile, cache=None, runs=None):
    """:func:`_fed` over the calls to the first repeat within ``limit`` of the kept cells of
    ``comps``, learned over ``learned`` calls, by the memo over them alone, where that route has
    not been taken over those calls (``tried``); None where it fails (``run``: ``acc``,
    ``max_cycles``, ``limit``, ``learned``, ``tried``; ``cache`` and ``runs`` as :func:`_fed`
    takes them)."""
    acc, max_cycles, limit, learned, tried = run
    taken = learned == tried
    keep = importlib.import_module("jennings.kept").units(comps)[0]
    if not keep:
        return None
    C = importlib.import_module("jennings.coverage.components")
    got = orbit(C.machine(mpu), pc, acc, max_cycles, limit, cells=keep, volatile=volatile)
    if got[0] != "closed" or (taken and got[1] <= learned):
        return None
    calls, cells = max(got[1], learned), sorted(comps.feed)
    fed = _fed(mpu, pc, acc, max_cycles, calls, volatile, cache, cells, runs)
    if fed is None:
        return None
    return fed[0], fed[1], {**fed[2], "route": fed[2]["route"] + "-far"}


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def flow(mpu, pc, acc, max_cycles, limit, quick=QUICK, learn=QUICK, machine=None, **state):
    """``(end, states, accesses, edges, stats)`` of calls of ``pc`` on the native ``mpu``, proven.

    The memo's over :func:`state_cells` of ``state``'s ``keep`` and ``volatile`` where it ends
    within ``quick`` calls or the limit; else every access and edge, ``states`` 0, from a repeat
    within ``learn`` calls of the cells the calls' events depend on (``docs/memo.md``); else
    the memo's over the limit, or where that stays open a repeat within it of those cells. A
    ``machine`` answers the memo's reads; the rest run without it (``docs/devices.md``).
    """
    C = importlib.import_module("jennings.coverage.components")
    given, keep = state.get("volatile", ()), state.get("keep", (range(0x10000),))
    held = given if machine is None else machine.volatile(given)
    if machine is not None:
        keep = [*keep, *(range(lo, hi) for lo, hi in machine.answered())]
    state = {"cells": state_cells(keep, held), "volatile": given}
    if machine is not None:
        state["machine"] = machine
    first = orbit(C.machine(mpu), pc, acc, max_cycles, min(limit, quick), **state)
    if first[0] != "open" or limit <= quick:
        return (*first[:4], {"route": "memo-first", **first[4]})
    if machine is not None and machine.hosted():
        got = orbit(mpu, pc, acc, max_cycles, limit, **state)
        return (*got[:4], {"route": "fallback", **got[4]})
    volatile = [range(lo, hi) for lo, hi in _spans(given)]
    bare = max_cycles
    if machine is not None:
        volatile += [range(lo, hi) for lo, hi in machine.answered()]
        bare = machine.cap(max_cycles)
    learned, cache = min(limit, max(learn, FIRST)), {}
    fed = _clean(machine, _fed(mpu, pc, acc, bare, learned, volatile, cache))
    if fed is not None:
        return "closed", 0, fed[0], fed[1], fed[2]
    start = C.machine(mpu)
    got = orbit(mpu, pc, acc, max_cycles, limit, **state)
    if got[0] == "open" and limit > learned:
        fed = _clean(machine, _far(start, pc, acc, bare, limit, learned, volatile, cache))
        if fed is not None:
            return "closed", 0, fed[0], fed[1], fed[2]
    return (*got[:4], {"route": "fallback", **got[4]})


def _clean(machine, found):
    """``found``, a result of a route run without ``machine``, unless one of its stores reaches
    a control address, where the machine's steal bound does not hold (``docs/devices.md``)."""
    if found is None or machine is None or not machine.writes_controls(found[0]):
        return found
    return None


def state_cells(keep=(range(0x10000),), volatile=()):
    """The locations of a routine's whole state: the memory of ``keep`` outside ``volatile``
    and :data:`STATE_REGS`, as ``cells`` for :func:`orbit` and ``NativeMPU.orbit``."""
    np = importlib.import_module("numpy")
    mem = np.zeros(0x10000, bool)
    for r in keep:
        mem[r.start : r.stop] = True
    for r in volatile:
        mem[r.start : r.stop] = False
    REG = importlib.import_module("jennings.devices.mpu6502").REG
    return np.flatnonzero(mem).tolist() + [REG + r for r in STATE_REGS]


def _spans(spans):
    """``(lo, hi)`` of each range of ``spans``."""
    return [(r.start, r.stop) for r in spans]
