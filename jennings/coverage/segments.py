"""Calls cut into segments, the state each runs on, and where every segment's state repeats.

:func:`cut` runs the calls, :func:`classify` sorts each segment's feed into its own state,
values held and dependences, :func:`examine` checks that the states repeat and
:func:`propose` looks for cuts under which they do (``docs/coverage.md``).
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import chain

import numpy as np
from tqdm import tqdm

from jennings.coverage import components as C
from jennings.devices.mpu6502 import BASE, MAX_FORKS, MAX_SEGMENTS, periods_of

__all__ = [
    "BASE",
    "MAX_SEGMENTS",
    "Trace",
    "Parts",
    "Found",
    "Refused",
    "cut",
    "classify",
    "examine",
    "candidates",
    "propose",
    "never_repeats",
    "registers_fed",
]

_JSR = 0x20
_VARIES = -1
#: The times a proposal's calls are run again as its free locations and their values grow.
_ROUNDS = 12


class Refused(Exception):
    """Why calls cut into segments cannot be certified: ``failed`` names the condition (as
    :attr:`~jennings.coverage.certificate.Verdict.failed`), ``detail`` says it in words and
    ``call`` is the call that broke it, where one did."""

    def __init__(self, failed, detail, call=None):
        super().__init__(detail)
        self.failed, self.detail, self.call = failed, detail, call


@dataclass(frozen=True)
class Trace:
    """What :func:`cut` saw of the calls it cut; ``feed`` and ``stores`` one row per item.

    Attributes:
        lead: the calls run before the first cut one.
        calls: the cut calls run whose segments are the first's.
        stop: ``"sp"`` unless the last call run ended otherwise.
        odd: ``(call, segment, pc, again)`` of the first call cut otherwise than call
            ``lead``: the segment it did not start alike, the PC it started it at (None: it
            returned) and whether the run before was one made again.
        forks: the runs made again with other values of free locations.
        starts: the PC each segment starts at.
        runs: the runs of each segment: one per cut call, and those made again.
        cycles: the most cycles a run of each segment took.
        entry: uint8 per location: its value at the entry of call ``lead``.
        feed: int64 ``[n, 3]``: a segment, a location some run of it read before writing,
            and the value every such read found (-1 where they differ).
        stores: int64 ``[n, 4]``: a segment, a location some run of it wrote, the runs that
            did, and the value each of them left there (-1 where they differ).
        accesses: the access keys (``pc << 17 | store << 16 | address``) of every call run,
            the leading ones too, ascending.
        edges: their edge keys (``pc << 16 | next``), ascending.
        again: ``(accesses, edges)`` as those, of the runs made again.
        arrivals: ``{pc: n}``: the instructions every cut call arrived at ``n`` times.
        values: ``{location: values}``: what each free location held at the entry of call
            ``lead`` and wherever a run ended, ascending.
        tuples: per driven group, the tuples of values its addresses held together there,
            ascending.
        differs: ``(segment, free, location)``: a run of the segment made again, the free
            location last given another value, left the location otherwise than the call's.
        inputs: the ``(lo, hi)`` input ranges the calls ran with: no feed is of one.
        fed: the input addresses some run read before writing, left out of ``feed``.
    """

    lead: int
    calls: int
    stop: str
    odd: tuple | None
    forks: int
    starts: tuple
    runs: tuple
    cycles: tuple
    entry: np.ndarray = field(repr=False)
    feed: np.ndarray = field(repr=False)
    stores: np.ndarray = field(repr=False)
    accesses: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)
    again: tuple = field(repr=False)
    arrivals: dict = field(repr=False)
    values: dict
    differs: tuple
    tuples: tuple = ()
    inputs: tuple = ()
    fed: tuple = ()


@dataclass(frozen=True)
class Parts:
    """Each segment's feed by who else stores it (:func:`classify`): one item per segment.

    Attributes:
        own: the feed locations only the segment itself stores.
        held: ``{location: value}``: those other segments store that hold one value whenever
            the segment starts.
        free: those of the rest given as free for the segment.
        shared: the other feed locations some segment stores.
        deps: the other segments storing a ``shared`` location.
        groups: the segment with every segment it depends on, directly or through others.
        cells: the ``own`` and ``shared`` locations of its group, ascending: its state.
    """

    own: tuple
    held: tuple
    free: tuple
    shared: tuple
    deps: tuple
    groups: tuple
    cells: tuple


@dataclass(frozen=True)
class Found:
    """What :func:`examine` found of calls cut into segments.

    Attributes:
        trace, parts: the :class:`Trace` and its :class:`Parts`.
        cycles: per segment the ``(preperiod, period)`` of its state's first repeat at the
            entries of the calls from call ``trace.lead`` on, None where it repeats at none.
        feed: the locations of any segment's state, ascending.
        rows: uint8 ``[n + 1, len(feed)]``: those locations at the entry of each of the ``n``
            calls run, the leading ones too, and after the last.
        assumed: addresses in the volatile ranges a segment loads after storing to them.
    """

    trace: Trace
    parts: Parts
    cycles: tuple
    feed: tuple
    rows: np.ndarray
    assumed: tuple

    @property
    def closed(self):
        """Whether every segment's state repeats within the calls."""
        return all(c is not None for c in self.cycles)

    @property
    def calls(self):
        """The calls after which every segment's state has repeated; None unless closed."""
        return max(sum(c) for c in self.cycles) if self.closed else None


def _unpack(raw):
    """``(segment, location, value)`` columns of packed feed or store items."""
    k = np.frombuffer(raw, np.uint64).astype(np.int64)
    value = np.where(k >> 8 & 1 == 1, _VARIES, k & 0xFF)
    return k >> 32, k >> 9 & 0x7FFFFF, value


def _keys(raw):
    return np.frombuffer(raw, np.uint64).astype(np.int64)


def _decoded(got, offset):
    """The arrays of one ``cut_calls`` result, its calls counted from ``offset``."""
    feed, stores = _keys(got["feed"]), _keys(got["stores"])
    odd = got["odd"]
    return {
        "calls": got["calls"],
        "stop": got["stop"],
        "odd": odd and (offset + odd[0], *odd[1:]),
        "forks": got["forks"],
        "starts": tuple(got["starts"]),
        "runs": np.asarray(got["runs"], np.int64),
        "cycles": np.asarray(got["cycles"], np.int64),
        "entry": np.frombuffer(got["entry"], np.uint8),
        "feed": feed,
        "stores": stores,
        "stored": np.frombuffer(got["stored"], np.uint32).astype(np.int64),
        "accesses": _keys(got["accesses"]),
        "edges": _keys(got["edges"]),
        "again": (_keys(got["fork_accesses"]), _keys(got["fork_edges"])),
        "arrivals": _keys(got["arrivals"]),
        "values": set(got["values"]),
        "tuples": {(g, bytes(t)) for g, t in got["tuples"]},
        "differs": set(got["differs"]),
    }


def _joined(keys, counts=None):
    """Packed feed or store keys of several runs of calls as one: a location's value varies
    where it does in one or they differ; ``counts`` (runs per key) summed alike."""
    order = np.argsort(keys >> 9, kind="stable")
    keys = keys[order]
    head = keys >> 9
    start = np.flatnonzero(np.diff(head, prepend=-1))
    first = keys[start]
    alike = np.minimum.reduceat(keys, start) == np.maximum.reduceat(keys, start)
    out = np.where(alike, first, (head[start] << 9) | 1 << 8)
    if counts is None:
        return out, None
    return out, np.add.reduceat(counts[order], start)


def _odd_starts(part, first):
    """``(segment, pc)`` of the first segment ``part``'s calls start otherwise than ``first``'s,
    None where they start alike."""
    a, b = first["starts"], part["starts"]
    if a == b:
        return None
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return at, (b[at] if at < len(b) else None)


def _merge(parts, offsets, wanted):
    """The decoded results ``parts`` of consecutive runs of calls, from call ``offsets[k]`` on
    each, as one run of them; a run after one that ended early or ``wanted[k]`` short is
    dropped, as is one whose calls are cut otherwise than the first's."""
    used = [parts[0]]
    for k in range(1, len(parts)):
        last = used[-1]
        if last["odd"] or last["stop"] != "sp" or last["calls"] != wanted[k - 1]:
            break
        odd = _odd_starts(parts[k], parts[0])
        if odd is not None:
            used.append({**_empty(parts[k]), "odd": (offsets[k], *odd, False)})
            break
        used.append(parts[k])
    out = dict(used[0])
    if len(used) == 1:
        return out
    full = [u for u in used if "feed" in u]
    out["calls"] = sum(u["calls"] for u in used)
    out["stop"], out["odd"] = used[-1]["stop"], used[-1]["odd"]
    out["forks"] = sum(u["forks"] for u in used)
    out["runs"] = np.sum([u["runs"] for u in full], axis=0)
    out["cycles"] = np.max([u["cycles"] for u in full], axis=0)
    out["feed"] = _joined(np.concatenate([u["feed"] for u in full]))[0]
    out["stores"], out["stored"] = _joined(
        np.concatenate([u["stores"] for u in full]), np.concatenate([u["stored"] for u in full])
    )
    for name in ("accesses", "edges"):
        out[name] = np.unique(np.concatenate([u[name] for u in full]))
    out["again"] = tuple(np.unique(np.concatenate([u["again"][i] for u in full])) for i in (0, 1))
    arrivals = full[0]["arrivals"]
    for u in full[1:]:
        arrivals = np.intersect1d(arrivals, u["arrivals"])
    out["arrivals"] = arrivals
    for name in ("values", "tuples", "differs"):
        out[name] = set().union(*(u[name] for u in full))
    return out


def _empty(part):
    """``part`` with nothing of its calls kept: what precedes the first of them."""
    return {"calls": 0, "stop": "sp", "forks": 0, "starts": part["starts"]}


# pylint: disable-next=too-many-arguments
def cut(
    state,
    pc,
    calls,
    cuts,
    *,
    lead=0,
    free=(),
    values=None,
    driven=(),
    tuples=(),
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    grow=False,
    jobs=None,
    forks=0,
    inputs=(),
):
    """The :class:`Trace` of ``calls`` calls of ``pc`` with ``A = acc`` from ``state`` (see
    :func:`~jennings.coverage.components.machine`): the first ``lead`` whole, each of the
    rest cut where it arrives at a PC of ``cuts`` after its first instruction.

    A run that reads a location of ``free`` (``(segment, location)`` pairs) of its segment
    before writing it is made again with each other of its ``values`` (``{location:
    values}``), one reading an address of a ``driven`` group with each of its ``tuples``
    (per group, tuples of values; with ``grow`` those first seen where a run ends too), and so
    on for what those runs read, each part at most ``forks`` of them (0: :data:`MAX_FORKS`).
    The cut calls run in ``jobs`` parts (default: per CPU), each from where a replay gets;
    no feed is of the ``(lo, hi)`` ranges ``inputs``."""
    if not 0 <= lead <= calls:
        raise ValueError("the leading calls are among the calls")
    known = [(loc, v) for loc, vals in sorted((values or {}).items()) for v in vals]
    rows = [(g, bytes(t)) for g, held in enumerate(tuples) for t in held]
    groups = [list(g) for g in driven]
    n = calls - lead
    jobs = max(1, min(jobs or len(os.sched_getaffinity(0)), n // C.CHUNK))
    bounds = [n * k // jobs for k in range(jobs + 1)]
    machines, m = [], C.machine(state)
    for k in range(jobs):
        machines.append(C.machine(m))
        if k + 1 < jobs:
            ahead = bounds[k + 1] - bounds[k] + (lead if k == 0 else 0)
            C.drive(lambda c: m.trajectory(pc, acc, max_cycles, c, [pc], remap)[0], ahead, "replay")

    def part(k):
        got = machines[k]._core.cut_calls(
            pc,
            acc,
            max_cycles,
            bounds[k + 1] - bounds[k],
            sorted(cuts),
            remap,
            lead if k == 0 else 0,
            sorted(free),
            known,
            forks,
            groups,
            rows,
            grow,
        )
        return _decoded(got, lead + bounds[k])

    with ThreadPoolExecutor(jobs) as pool:
        parts = list(pool.map(part, range(jobs)))
    wanted = [bounds[k + 1] - bounds[k] for k in range(jobs)]
    trace = _traced(_merge(parts, [lead + b for b in bounds], wanted), lead, len(groups))
    return _unfed(trace, tuple(inputs))


def registers_fed(trace):
    """The registers (bit ``r`` for :data:`~jennings.coverage.components.REG` + ``r``) some
    run of some segment of ``trace`` reads before writing, :data:`BASE` aside."""
    loc = trace.feed[:, 1]
    regs = np.unique(loc[(loc >= C.REG) & (loc < C.REG + 15)] - C.REG)
    return int(np.bitwise_or.reduce(np.left_shift(1, regs), initial=0))


def _unfed(trace, inputs):
    """``trace`` with no feed of the ranges ``inputs``: those it read go to ``fed``."""
    if not inputs:
        return trace
    at = C.excluded(trace.feed[:, 1], inputs)
    fed = tuple(np.unique(trace.feed[at, 1]).tolist())
    return replace(trace, feed=trace.feed[~at], inputs=inputs, fed=fed)


def _traced(got, lead, groups):
    """The :class:`Trace` of ``got``, :func:`_merge`'s result of calls after ``lead`` whole
    ones run with ``groups`` driven groups."""
    seg, loc, value = _unpack(got["stores"].astype(np.uint64).tobytes())
    held, seen = {}, [[] for _ in range(groups)]
    for cell, v in sorted(got["values"]):
        held.setdefault(cell, []).append(v)
    for g, t in sorted(got["tuples"]):
        seen[g].append(tuple(t))
    arrivals = got["arrivals"]
    return Trace(
        lead=lead,
        calls=got["calls"],
        stop=got["stop"],
        odd=got["odd"],
        forks=got["forks"],
        starts=got["starts"],
        runs=tuple(got["runs"].tolist()),
        cycles=tuple(got["cycles"].tolist()),
        entry=got["entry"],
        feed=np.stack(_unpack(got["feed"].astype(np.uint64).tobytes()), axis=1),
        stores=np.stack((seg, loc, got["stored"], value), axis=1),
        accesses=got["accesses"],
        edges=got["edges"],
        again=got["again"],
        arrivals=dict(zip((arrivals >> 32).tolist(), (arrivals & 0xFFFFFFFF).tolist())),
        values={cell: tuple(vals) for cell, vals in held.items()},
        differs=tuple(sorted(got["differs"])),
        tuples=tuple(tuple(t) for t in seen),
    )


def _holds(seg, loc, value, storers, trace):
    """Whether ``loc`` holds ``value`` whenever segment ``seg`` starts, by its ``storers``
    (``{segment: (runs, value left)}``) and its value at the first cut call's entry alone.

    Going back from ``seg`` through the segments before it, then the call before's after it,
    each that stores it leaves ``value``, up to one that stores it in every run; or every
    segment that stores it leaves ``value`` and the first cut call starts with it."""
    count = len(trace.starts)
    for other in chain(range(seg - 1, -1, -1), range(count - 1, seg - 1, -1)):
        if other in storers:
            runs, left = storers[other]
            if left != value:
                return False
            if runs == trace.runs[other]:
                return True
    return loc != BASE and int(trace.entry[loc]) == value


def _reach(deps):
    """Each node of ``deps`` (``node -> nodes``, by index) with all it reaches."""
    out = []
    for start in range(len(deps)):
        seen, todo = {start}, [start]
        while todo:
            for nxt in deps[todo.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        out.append(frozenset(seen))
    return tuple(out)


def classify(trace, free=(), driven=()):
    """The :class:`Parts` of ``trace``, ``free`` the ``(segment, location)`` pairs and
    ``driven`` the groups it ran with; an address of a driven group is free for every segment.

    A feed location no segment stores is constant and in none of them. :data:`BASE` is
    stored at each call's start before anything reads it, so it is state at no call's entry
    and is left out of ``cells``."""
    count, free, driven = len(trace.starts), set(free), set().union(*driven)
    storers = {}
    for seg, loc, runs, value in trace.stores.tolist():
        storers.setdefault(loc, {})[seg] = (runs, value)
    own, loose, shared, deps = ([set() for _ in range(count)] for _ in range(4))
    held = [{} for _ in range(count)]
    fed = trace.feed[np.isin(trace.feed[:, 1], np.fromiter(storers, np.int64, len(storers)))]
    for seg, loc, value in fed.tolist():
        by = storers[loc]
        if loc in driven:
            loose[seg].add(loc)
        elif set(by) <= {seg}:
            own[seg].add(loc)
        elif value != _VARIES and _holds(seg, loc, value, by, trace):
            held[seg][loc] = value
        elif (seg, loc) in free:
            loose[seg].add(loc)
        else:
            shared[seg].add(loc)
            deps[seg] |= set(by) - {seg}
    groups = _reach(deps)
    cells = tuple(
        tuple(sorted(set().union(*(own[i] | shared[i] for i in g)) - {BASE})) for g in groups
    )
    own, loose, shared, deps = (
        tuple(frozenset(s) for s in part) for part in (own, loose, shared, deps)
    )
    return Parts(own, tuple(held), loose, shared, deps, groups, cells)


def _describe(trace, seg):
    return "segment %d (from $%04X)" % (seg, trace.starts[seg])


def _volatile(trace, volatile):
    """The addresses of ``volatile`` the segments load, inputs aside; raises :class:`Refused`
    where one reads such an address before writing it."""
    at = C.excluded(trace.feed[:, 1], volatile)
    if at.any():
        seg, loc, _ = trace.feed[at][0].tolist()
        how = "%s reads volatile %s before writing it"
        raise Refused("volatile", how % (_describe(trace, seg), C.location(loc)))
    loads = trace.accesses[trace.accesses >> 16 & 1 == 0] & 0xFFFF
    loads = loads[C.excluded(loads, volatile) & ~C.excluded(loads, trace.inputs)]
    return tuple(np.unique(loads).tolist())


def _replayed(trace, calls, max_cycles):
    """Raises :class:`Refused` unless ``trace`` is of ``calls`` calls that each return within
    ``max_cycles`` whatever their segments' runs, with the same segments in each."""
    if trace.stop != "sp":
        how = "a call after %d ended at %r, not its RTS" % (trace.calls, trace.stop)
        raise Refused("replay", how)
    if trace.forks >= MAX_FORKS:
        raise Refused("replay", "more than %d runs made again" % MAX_FORKS)
    if trace.odd is not None:
        call, seg, pc, again = trace.odd
        if again:
            how = "a run of segment %d in call %d with its free locations otherwise ends elsewhere"
            raise Refused("segments", how % (seg - 1, call))
        if seg >= MAX_SEGMENTS:
            raise Refused("segments", "a call has more than %d segments" % MAX_SEGMENTS)
        was = "returns" if seg >= len(trace.starts) else "is at $%04X" % trace.starts[seg]
        now = "returns" if pc is None else "is at $%04X" % pc
        how = "where call %d %s after %d segments, call %d %s"
        raise Refused("segments", how % (trace.lead, was, seg, call, now), call)
    if trace.calls != calls - trace.lead or trace.calls < 1:
        raise Refused("replay", "%d calls ran cut, not %d" % (trace.calls, calls - trace.lead))
    if sum(trace.cycles) > max_cycles:
        how = "the segments' longest runs take %d cycles together, a call at most %d"
        raise Refused("cycles", how % (sum(trace.cycles), max_cycles))


def _loose(trace, parts, values, driven=((), ())):
    """Raises :class:`Refused` unless the runs made again bear out the free locations and
    driven groups (``(groups, tuples)``): each holds one of its ``values`` wherever a run ends,
    no such run leaves a location of a segment's state otherwise than the call's own, and none
    makes an access or edge no call does."""
    for loc, held in sorted(trace.values.items()):
        more = sorted(set(held) - set(values.get(loc, ())))
        if more:
            how = "%s holds $%02X where a run ends, not one of its values"
            raise Refused("values", how % (C.location(loc), more[0]))
    for cells, held, known in zip(*driven, trace.tuples):
        more = sorted(set(known) - set(map(tuple, held)))
        if more:
            how = "%s hold %s where a run ends, not one of their values"
            names = " ".join(C.location(c) for c in cells)
            raise Refused("values", how % (names, " ".join("$%02X" % v for v in more[0])))
    state = set().union(*parts.cells)
    for seg, free, loc in trace.differs:
        if loc in state:
            how = "a run of %s with %s otherwise leaves %s otherwise"
            how %= (_describe(trace, seg), C.location(free), C.location(loc))
            raise Refused("autonomy", how)
    for name, mine, theirs in zip(
        ("accesses", "edges"), trace.again, (trace.accesses, trace.edges)
    ):
        if np.setdiff1d(mine, theirs).size:
            how = "a run with a free location otherwise makes one of the %s no call makes"
            raise Refused(name, how % name)


# pylint: disable-next=too-many-arguments
def examine(
    state,
    pc,
    calls,
    cuts,
    *,
    lead=0,
    free=(),
    values=None,
    driven=(),
    tuples=(),
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    volatile=(),
    inputs=(),
):
    """The :class:`Found` of ``calls`` calls of ``pc`` from ``state``, all but the first
    ``lead`` cut at ``cuts`` with ``free``, ``values``, ``driven``, ``tuples`` and ``inputs``
    as :func:`cut` takes them, no segment reading an address of ``volatile`` (``(lo, hi)``
    pairs) before writing it.

    Raises:
        Refused: ``"replay"`` (a call does not return), ``"segments"`` (the calls are not cut
            alike), ``"volatile"``, ``"cycles"`` (the segments' longest runs together pass
            ``max_cycles``), ``"values"`` (a free location holds another value than given),
            ``"accesses"``, ``"edges"`` (a run made again makes one no call does) or
            ``"autonomy"`` (a state does not go on as its repeat has it, or a run made again
            leaves one otherwise).
    """
    kw = {"acc": acc, "max_cycles": max_cycles, "remap": remap}
    more = {"free": free, "values": values, "driven": driven, "tuples": tuples}
    trace = cut(state, pc, calls, cuts, lead=lead, inputs=inputs, **more, **kw)
    _replayed(trace, calls, max_cycles)
    parts = classify(trace, free, driven)
    return _examined(state, pc, trace, parts, (values or {}, volatile, (driven, tuples)), kw)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _examined(state, pc, trace, parts, given, kw):
    """The :class:`Found` of a ``trace`` that :func:`_replayed` passes and its ``parts``,
    ``given`` the ``(values, volatile)`` it is held to, and ``(driven, tuples)`` if any;
    raises :class:`Refused` as :func:`examine` does."""
    assumed = _volatile(trace, given[1])
    _loose(trace, parts, given[0], *given[2:])
    return _found(state, pc, trace, parts, assumed, kw)


def _found(state, pc, trace, parts, assumed, kw):
    """The :class:`Found` of ``trace`` and its ``parts``: where each segment's state repeats.

    Raises :class:`Refused` (``"autonomy"``) where one does not go on as its repeat has it."""
    lead, calls = trace.lead, trace.lead + trace.calls
    feed = tuple(sorted(set().union(*parts.cells)))
    rows = np.ascontiguousarray(C.trajectory(state, pc, feed, calls, **kw))
    col = {c: i for i, c in enumerate(feed)}
    sets = sorted({cells for cells in parts.cells if cells})
    later = np.ascontiguousarray(rows[lead:])
    got = periods_of(later, [[col[c] for c in cells] for cells in sets]) if sets else ()
    first = {(): ((lead, 1), None)}
    for cells, (at, conflict) in zip(sets, got):
        first[cells] = (at and (lead + at[0], at[1]), conflict)
    for seg, cells in enumerate(parts.cells):
        at, conflict = first[cells]
        if conflict is not None:
            how = "the state of %s repeats at the entries of calls %d and %d but not after call %d"
            how %= (_describe(trace, seg), at[0], sum(at), lead + conflict)
            raise Refused("autonomy", how, lead + conflict)
    cycles = tuple(first[cells][0] for cells in parts.cells)
    return Found(trace, parts, cycles, feed, rows, assumed)


def candidates(trace, state):
    """PCs to cut at, ascending: the instructions every call of ``trace`` (uncut) arrives at
    the same number of times, more than once, by a backward edge or a ``JSR``."""
    ram = np.frombuffer(bytes(C.machine(state).memory), np.uint8)
    src, dst = trace.edges >> 16, trace.edges & 0xFFFF
    entered = dst[(dst <= src) | (ram[src] == _JSR)]
    return sorted(pc for pc in set(entered.tolist()) if trace.arrivals.get(pc, 0) > 1)


def _score(found):
    """How well cuts set states apart: more distinct states first, then fewer segments; least
    for a :class:`Refused`."""
    if isinstance(found, Refused):
        return (-1, 0)
    return (len({cells for cells in found.parts.cells if cells}), -len(found.trace.starts))


def _choose(look, pcs):
    """``(cuts, found)`` of the best-scoring cuts among ``pcs``: each alone, then joined by
    each other while that scores better; ``look(cuts)`` is their :class:`Found` or the
    :class:`Refused` they met."""
    best = ((), look(()))
    for pc in pcs:
        got = look((pc,))
        if _score(got) > _score(best[1]):
            best = ((pc,), got)
    grew = bool(best[0])
    while grew:
        grew = False
        for pc in pcs:
            cuts = tuple(sorted({*best[0], pc}))
            got = look(cuts) if pc not in best[0] else best[1]
            if _score(got) > _score(best[1]):
                best, grew = (cuts, got), True
    return best


def _freed(look, cuts, calls, lead, start=(frozenset(), {})):
    """``(free, values, found)`` of ``calls`` calls cut at ``cuts`` after ``lead``: each
    segment's shared locations made free, from those of ``start`` on, unless a run made again
    then leaves state otherwise. Found is the :class:`Refused` the calls met, if any.

    ``look(cuts, calls, lead, free, values)`` gives their trace and parts, and with a trace
    and parts in place of the calls their :class:`Found`."""
    (free, values), bound = start, set()
    for _ in range(_ROUNDS):
        try:
            trace, parts = look(cuts, calls, lead, free, values)
        except Refused as e:
            return free, values, e
        state = set().union(*parts.cells)
        bound |= {(seg, cell) for seg, cell, loc in trace.differs if loc in state}
        wider = {(seg, loc) for seg, part in enumerate(parts.shared) for loc in part}
        wider = frozenset((free | wider) - bound)
        known = {loc: tuple(sorted({*values.get(loc, ()), *v})) for loc, v in trace.values.items()}
        known = {loc: known.get(loc, ()) for _, loc in wider}
        if (wider, known) == (free, values):
            try:
                return free, values, look(cuts, (trace, parts), lead, free, values)
            except Refused as e:
                return free, values, e
        free, values = wider, known
    return free, values, Refused("values", "the free locations do not settle")


def _unclosed(found, calls):
    """The :class:`Refused` of ``found``, not closed within ``calls`` calls."""
    if isinstance(found, Refused):
        return found
    seg = next(i for i, c in enumerate(found.cycles) if c is None)
    cells = " ".join(C.location(c) for c in found.parts.cells[seg][:8])
    how = "the state of %s (%s) repeats at no entry within %d calls"
    return Refused("repeat", how % (_describe(found.trace, seg), cells, calls))


# pylint: disable-next=too-many-arguments
def propose(
    state,
    pc,
    limit,
    *,
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    volatile=(),
    learn=C.CHUNK,
    afford=None,
    inputs=(),
):
    """``(cuts, free, values, found)``: cuts and free locations under which every segment's
    state repeats within ``limit`` calls of ``pc`` from ``state``, with their closed
    :class:`Found`. A heuristic: :func:`examine` alone says what holds.

    The cuts are chosen among :func:`candidates` of the later half of ``learn`` calls, which
    double to ``limit``, their first half left whole; then fewer are left whole. Given
    ``afford``, the calls cut and made again until every state repeats are held to it, as
    :class:`Spent` takes it. No feed is of the ``(lo, hi)`` ranges ``inputs``.

    Raises:
        Refused: what the cuts chosen met, where none is found, or what ``afford`` raised.
    """
    kw = {"acc": acc, "max_cycles": max_cycles, "remap": remap}
    spent = Spent(afford)

    def look(cuts, calls, lead, free, values):
        if isinstance(calls, tuple):
            return _examined(state, pc, *calls, (values, volatile), kw)
        while True:
            forks = spent.left(calls)
            trace = cut(
                state,
                pc,
                calls,
                cuts,
                lead=lead,
                free=free,
                values=values,
                forks=forks,
                inputs=inputs,
                **kw,
            )
            spent.calls += trace.forks
            if not forks or trace.forks < forks:
                break
        _replayed(trace, calls, max_cycles)
        return trace, classify(trace, free)

    def closed(found):
        return isinstance(found, Found) and found.closed

    calls, tried = min(learn, limit), {}
    spent.left(calls)
    whole = cut(state, pc, calls, (), lead=calls // 2, **kw)
    _replayed(whole, calls, max_cycles)

    def first(cuts):
        tried[cuts] = _freed(look, cuts, calls, calls // 2)
        return tried[cuts][2]

    cuts, found = _choose(first, candidates(whole, state))
    free, values = tried[cuts][:2]
    with tqdm(
        total=limit, initial=calls, desc="segments", unit="call", disable=limit <= C.CHUNK
    ) as progress:
        while isinstance(found, Found) and not found.closed and calls < limit:
            calls = min(limit, 2 * calls)
            free, values, found = _freed(look, cuts, calls, calls // 2, (free, values))
            progress.update(calls - progress.n)
    if not closed(found):
        raise _unclosed(found, calls)
    spent.afford = spent.budget = None
    for lead in (0, calls // 16, calls // 8, calls // 4):
        fewer = _freed(look, cuts, calls, lead, (free, values))
        if closed(fewer[2]):
            free, values, found = fewer
            break
    lead = found.trace.lead
    while found.calls < lead + found.trace.calls:
        fewer = _freed(look, cuts, found.calls, lead, (free, values))
        if not closed(fewer[2]):
            break
        free, values, found = fewer
    return cuts, tuple(sorted(free)), values, found


class Spent:
    """Calls run (``calls``), held to ``afford(calls)``: the calls they may run to, at least
    ``calls``, or None for any; it raises to stop them. None for ``afford`` is any calls."""

    def __init__(self, afford=None):
        self.afford, self.calls = afford, 0
        self.budget = None if afford is None else afford(0)

    def left(self, calls):
        """Counts ``calls`` more: the runs they may make again (0: any)."""
        self.calls += calls
        while self.budget is not None and self.budget <= self.calls:
            self.budget = self.afford(self.calls + 1)
        return 0 if self.budget is None else self.budget - self.calls


def _hashed(rows):
    """A uint64 per row of ``rows``, equal for equal rows."""
    out = np.full(len(rows), 0x9E3779B97F4A7C15, np.uint64)
    for column in rows.T.astype(np.uint64):
        out = (out ^ column) * np.uint64(0x100000001B3)
        out ^= out >> np.uint64(29)
    return out


def _by_cycle(found, cells):
    """``{(preperiod, period): columns}`` of ``found.rows`` for those of ``cells`` in a
    segment's state, each under the shortest cycle of a state holding it."""
    col = {c: i for i, c in enumerate(found.feed)}
    out, left = {}, set(cells)
    for mine, cycle in sorted(zip(found.parts.cells, found.cycles), key=lambda p: p[1][1]):
        took = left & set(mine)
        if took:
            out.setdefault(cycle, []).extend(sorted(col[c] for c in took))
            left -= took
    return out


def never_repeats(found, cells, limit):
    """Whether ``found`` (closed) proves no two entries of calls 0 to ``limit`` alike on ``cells``.

    Those of ``cells`` in a segment's state are, at the entry of call ``k``, as at its
    cycle's entry. Entries whose hashes of them differ are not alike; False is no finding."""
    calls = np.arange(limit + 1)
    total = np.zeros(limit + 1, np.uint64)
    for n, ((mu, lam), cols) in enumerate(_by_cycle(found, cells).items()):
        entry = np.where(calls < mu + lam, calls, mu + (calls - mu) % lam)
        total += _hashed(found.rows[: mu + lam, cols])[entry] * np.uint64(2 * n + 3)
    return len(np.unique(total)) == limit + 1
