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
    same ``state`` (its ``keep``, ``volatile``, ``remap`` and ``cells``). ``grain`` is one of
    :data:`GRAINS`, ``fibre`` addresses of tracked cells to set apart (``docs/memo.md``), or
    :data:`AUTO` for those :func:`jennings.coverage.counters.loose` finds from ``mpu``'s state.
    """
    core = mpu._core
    state["grain"] = GRAINS.index(grain)
    if fibre == AUTO:
        fibre = list(_loose(mpu, pc, acc=acc, max_cycles=max_cycles, remap=state.get("remap")))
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


def _fed(mpu, pc, acc, max_cycles, calls, volatile):
    """``(accesses, edges, stats)`` of every call of ``pc`` from ``mpu``'s state, proven by a
    repeat within ``calls`` calls of the cells the calls' events depend on; else None."""
    C = importlib.import_module("jennings.coverage.components")
    state, kw = C.machine(mpu), {"acc": acc, "max_cycles": max_cycles}
    try:
        comps = C.learn(state, pc, calls, exclude=tuple(volatile), **kw)
        cells = sorted(comps.feed)
        rows = C.trajectory(state, pc, cells, calls, **kw) if cells else None
        found = _first_repeat(rows) if cells else (0, 1)
        if found is None:
            kept = importlib.import_module("jennings.kept")
            got = kept.kept_orbit(comps, (pc, acc, max_cycles), state, volatile, rows)
            return None if got is None else (got[0], got[1], {"route": "kept", **got[2]})
    except RuntimeError:
        return None
    return _events(
        state, pc, kw, volatile, found[1], {"route": "fed", "learned": calls}, comps, found[0]
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _events(state, pc, kw, volatile, calls, stats, comps, tail):
    """``(accesses, edges, stats)`` of the first ``calls`` calls of ``pc`` from ``state``,
    the fed cells of ``comps`` repeating first at entry ``calls`` (``tail`` the earlier
    one, None where unknown); None where a call loads ``volatile`` memory."""
    C = importlib.import_module("jennings.coverage.components")
    run = C.Calls(state, pc, **kw).run(calls)
    accesses = _orbit_keys(run.seen("accesses", calls)[0], volatile)
    if accesses is None:
        return None
    edges = importlib.import_module("numpy").sort(run.seen("edges", calls)[0])
    stats = {**stats, "persistent": len(comps.persistent), "fed": len(comps.feed)}
    if tail is not None:
        stats.update(tail=tail, period=calls - tail)
    return accesses, edges, stats


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _far(mpu, pc, acc, max_cycles, limit, learned, volatile):
    """:func:`_fed` past the calls learned: the memo over the fed cells alone to their first
    repeat within ``limit`` calls, learned again over the calls to it until no call before
    the repeat adds a fed cell; None where they do not repeat."""
    C = importlib.import_module("jennings.coverage.components")
    state, kw = C.machine(mpu), {"acc": acc, "max_cycles": max_cycles}
    try:
        comps, tried = C.learn(state, pc, learned, exclude=tuple(volatile), **kw), learned
        while True:
            cells = sorted(comps.feed)
            got = orbit(C.machine(mpu), pc, acc, max_cycles, limit, cells=cells, volatile=volatile)
            if got[0] != "closed":
                run = acc, max_cycles, limit, learned, tried
                return _kept_far(mpu, pc, run, comps, volatile)
            if got[1] <= learned:
                stats = {"route": "fed-far", "learned": learned, "memo": got[4]["calls"]}
                return _events(state, pc, kw, volatile, got[1], stats, comps, None)
            learned = got[1]
            comps = C.learn(state, pc, learned, exclude=tuple(volatile), **kw)
    except RuntimeError:
        return None


def _kept_far(mpu, pc, run, comps, volatile):
    """:func:`_fed` over the calls to the first repeat within ``limit`` of the kept cells of
    ``comps``, learned over ``learned`` calls, by the memo over them alone, where that route has
    not been taken over those calls (``tried``); None where it fails (``run``: ``acc``,
    ``max_cycles``, ``limit``, ``learned``, ``tried``)."""
    acc, max_cycles, limit, learned, tried = run
    taken = learned == tried
    keep = importlib.import_module("jennings.kept").units(comps)[0]
    if not keep:
        return None
    C = importlib.import_module("jennings.coverage.components")
    got = orbit(C.machine(mpu), pc, acc, max_cycles, limit, cells=keep, volatile=volatile)
    if got[0] != "closed" or (taken and got[1] <= learned):
        return None
    fed = _fed(mpu, pc, acc, max_cycles, max(got[1], learned), volatile)
    if fed is None:
        return None
    return fed[0], fed[1], {**fed[2], "route": fed[2]["route"] + "-far"}


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def flow(mpu, pc, acc, max_cycles, limit, quick=QUICK, learn=QUICK, **state):
    """``(end, states, accesses, edges, stats)`` of calls of ``pc`` on the native ``mpu``, proven.

    The memo's over :func:`state_cells` of ``state``'s ``keep`` and ``volatile`` where it ends
    within ``quick`` calls or the limit; else every access and edge, ``states`` 0, from a repeat
    within ``learn`` calls of the cells the calls' events depend on (``docs/memo.md``); else
    the memo's over the limit, or where that stays open a repeat within it of those cells.
    """
    C = importlib.import_module("jennings.coverage.components")
    state = {"cells": state_cells(**state), "volatile": state.get("volatile", ())}
    first = orbit(C.machine(mpu), pc, acc, max_cycles, min(limit, quick), **state)
    if first[0] != "open" or limit <= quick:
        return (*first[:4], {"route": "memo-first", **first[4]})
    volatile = [range(lo, hi) for lo, hi in _spans(state.get("volatile", ()))]
    learned = min(limit, max(learn, FIRST))
    fed = _fed(mpu, pc, acc, max_cycles, learned, volatile)
    if fed is not None:
        return "closed", 0, fed[0], fed[1], fed[2]
    start = C.machine(mpu)
    got = orbit(mpu, pc, acc, max_cycles, limit, **state)
    if got[0] == "open" and limit > learned:
        fed = _far(start, pc, acc, max_cycles, limit, learned, volatile)
        if fed is not None:
            return "closed", 0, fed[0], fed[1], fed[2]
    return (*got[:4], {"route": "fallback", **got[4]})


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
