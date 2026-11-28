"""Driven groups: state a routine's other state does not follow, and their proposal.

A driven group is free for every segment, its addresses together (``docs/coverage.md``):
:func:`propose` chooses groups, cuts and tuples under which every segment's state repeats
sooner than the whole; :func:`jennings.coverage.segments.examine` alone says what holds.
"""

from collections import namedtuple

import numpy as np
from tqdm import tqdm

from jennings.coverage import components as C
from jennings.coverage import segments as S
from jennings.devices.mpu6502 import MAX_FORKS, REG, periods_of

__all__ = ["units", "repeat", "propose"]

#: The times the calls are run again as the tuples grow.
_ROUNDS = 64
#: Calls cut as ``cut`` (``(cuts, lead)``) with the groups ``driven`` and per group ``tuples``.
Way = namedtuple("Way", "cut driven tuples")


def units(comps, exclude=(C.STACK, C.IO)):
    """The sinks of ``comps.deps`` over its persistent locations that are memory outside
    ``exclude``: sets of addresses, ascending, each depending on every other of its set, that
    no other persistent location depends on."""
    cond, _sets, _g = C.condensed(comps.deps, comps.persistent)
    bounds = C.spans(exclude)
    out = []
    for n in cond:
        cells = np.array(sorted(cond.nodes[n]["members"]), np.int64)
        if cond.out_degree(n) == 0 and (cells < REG).all() and not C.excluded(cells, bounds).any():
            out.append(tuple(cells.tolist()))
    return tuple(sorted(out))


def repeat(rows, columns):
    """The first row of ``rows`` equal on ``columns`` to an earlier one, None where none is or
    the rows do not go on alike from there."""
    if not columns:
        return 0
    at, conflict = periods_of(np.ascontiguousarray(rows), [sorted(columns)])[0]
    return None if at is None or conflict is not None else at[0] + at[1]


def _rest(rows, cells, drop):
    """The first repeat of the rows on ``cells`` outside ``drop``, after one call at least."""
    at = repeat(rows, [i for i, c in enumerate(cells) if c not in drop])
    return None if at is None else max(at, 1)


def _groups(rows, cells, sinks):
    """``(groups, calls)``: the fewest of ``sinks`` that, set apart, leave the rest of
    ``cells`` repeating where all of them do, and that repeat; None where none shortens it."""
    whole = repeat(rows, list(range(len(cells))))
    drop = set().union(*sinks) if sinks else set()
    calls = _rest(rows, cells, drop)
    if calls is None or (whole is not None and calls >= whole):
        return None
    kept = list(sinks)
    for unit in sorted(sinks, key=lambda u: (-len(u), u)):
        fewer = drop - set(unit)
        if _rest(rows, cells, fewer) == calls:
            drop, kept = fewer, [u for u in kept if u != unit]
    return (tuple(kept), calls) if kept else None


def _tuples(rows, cells, groups, calls):
    """Per group, the tuples of values its addresses hold together at the entries of the
    first ``calls + 1`` calls, ascending."""
    col = {c: i for i, c in enumerate(cells)}
    out = []
    for g in groups:
        held = np.unique(rows[: calls + 1, [col[c] for c in g]], axis=0)
        out.append(tuple(tuple(int(v) for v in t) for t in held))
    return tuple(out)


def _merged(tuples, seen):
    return tuple(tuple(sorted(set(a) | set(b))) for a, b in zip(tuples, seen))


class _Search:
    """The calls of one entry from one state, cut and run again under driven groups."""

    def __init__(self, state, pc, kw, volatile, inputs=()):
        self.state, self.pc, self.kw, self.volatile = state, pc, kw, volatile
        self.inputs = inputs

    def look(self, calls, way, grow=False, forks=0):
        """``(trace, parts)`` of ``calls`` calls the :data:`Way` ``way``, at most ``forks`` runs
        made again (0: :data:`MAX_FORKS`)."""
        (cuts, lead), driven, tuples = way
        trace = S.cut(
            self.state,
            self.pc,
            calls,
            cuts,
            lead=lead,
            driven=driven,
            tuples=tuples,
            grow=grow,
            forks=forks,
            inputs=self.inputs,
            **self.kw,
        )
        if forks and trace.forks >= forks:
            raise S.Refused("replay", "more than %d runs made again" % forks)
        S._replayed(trace, calls, self.kw["max_cycles"])
        return trace, S.classify(trace, (), driven)

    def found(self, trace, parts, driven, tuples):
        """The :class:`~jennings.coverage.segments.Found` of ``trace`` and its ``parts``."""
        given = ({}, self.volatile, (driven, tuples))
        return S._examined(self.state, self.pc, trace, parts, given, self.kw)

    def cuts(self, calls, driven):
        """The cuts :func:`~jennings.coverage.segments.propose` would choose among the
        candidates of ``calls`` calls, their later half cut, with ``driven`` and no tuples."""

        def scored(cuts):
            try:
                cut = (cuts, calls // 2)
                return self.found(*self.look(calls, Way(cut, driven, ())), driven, ())
            except S.Refused as e:
                return e

        whole = S.cut(self.state, self.pc, calls, (), lead=calls // 2, **self.kw)
        S._replayed(whole, calls, self.kw["max_cycles"])
        return S._choose(scored, S.candidates(whole, self.state))[0]

    def lead(self, calls, cuts, driven):
        """``(lead, found)``: the fewest leading calls of those tried under which ``calls``
        calls cut at ``cuts`` close with no tuples, and what was found."""
        last = None
        for lead in sorted({0, 1, calls // 16}):
            try:
                got = self.found(*self.look(calls, Way((cuts, lead), driven, ())), driven, ())
            except S.Refused as e:
                last = e
                continue
            if got.closed:
                return lead, got
            last = S.Refused("repeat", "a segment's state repeats at no entry within %d" % calls)
        raise last

    def grown(self, calls, way, forks=0):
        """``(tuples, trace, parts, bad)``: ``way``'s tuples grown by runs of ``calls`` calls taking
        each new tuple among their values (``forks`` as :meth:`look` takes it, a group's tuples
        at most ``forks`` per call), run again until a run finds none new, with that run; or as
        far as grown, where runs made again leave state otherwise (``bad``, the groups whose did).
        """
        rounds, most, tuples = _ROUNDS, forks and max(1, forks // calls), way.tuples
        with tqdm(total=rounds, desc="driven", unit="round", disable=calls <= C.CHUNK) as progress:
            for _ in range(rounds):
                if most and max(map(len, tuples)) > most:
                    raise S.Refused("replay", "a group holds more than %d tuples" % most)
                trace, parts = self.look(calls, way._replace(tuples=tuples), True, forks)
                progress.update()
                bad = _culprits(trace, parts, way.driven)
                more = _merged(tuples, trace.tuples)
                if bad or more == tuples:
                    return more, trace, parts, bad
                tuples = more
        raise S.Refused("values", "the tuples of the driven groups do not settle")

    def affordable(self, calls, way, total):
        """Whether ``calls`` calls the :data:`Way` ``way`` make runs again at a rate that keeps
        ``total`` calls below :data:`MAX_FORKS` of them."""
        budget = MAX_FORKS * calls // total
        try:
            trace, _parts = self.look(calls, way, forks=max(1, budget))
        except S.Refused as e:
            if e.failed != "replay":
                raise
            return False
        return trace.forks * total < MAX_FORKS * calls

    def settled(self, calls, way, limit):
        """``((driven, tuples, found), bad)``: ``way``'s tuples grown over ``calls`` calls,
        doubled while runs made again make an access or edge the calls do not, up to ``limit``,
        with the closed :class:`~jennings.coverage.segments.Found`; or None and the groups to
        set back."""
        return _settle(self, calls, way, limit)

    def _cheapest(self, calls, cut, ways, budget):
        """``(rate, driven, tuples)`` of the way of ``ways`` (``(driven, tuples)``) that makes
        fewest runs again over ``calls`` calls, fewer than ``budget``; None where none does, or
        where runs made again under the first leave state otherwise."""
        best = None
        for driven, start in ways:
            try:
                more, trace, _parts, culprits = self.grown(calls, Way(cut, driven, start), budget)
            except S.Refused as e:
                if e.failed not in ("replay", "values"):
                    raise
                continue
            if culprits:
                return None
            cost = trace.forks / max(1, trace.calls)
            if best is None or trace.forks < budget:
                best, budget = (cost, driven, more), trace.forks + 1
        return best

    def shaped(self, calls, way, total):
        """``(groups, tuples, rate, bad)``: each unit of ``way.driven`` as one group or one per
        address, whichever makes fewer runs again per call over ``calls`` calls, each alone;
        ``rate`` those per call of each unit, ``bad`` the units whose runs made again leave state
        otherwise or that alone make more than ``total`` calls keep below :data:`MAX_FORKS`."""
        groups, held, rate, bad = [], [], {}, set()
        budget, cut = max(1, MAX_FORKS * calls // total), way.cut
        for unit, joint in zip(way.driven, way.tuples):
            ways = [((unit,), (joint,))]
            if len(unit) > 1:
                ways.append((tuple((c,) for c in unit), _split(joint)))
            best = self._cheapest(calls, cut, ways, budget)
            if best is None:
                bad.add(unit)
                continue
            rate[unit] = best[0]
            groups.extend(best[1])
            held.extend(best[2])
        return tuple(groups), tuple(held), rate, bad


def _settle(search, calls, way, limit):
    """See :meth:`_Search.settled`."""
    cut, driven, tuples = way
    while True:
        tuples, trace, parts, bad = search.grown(calls, Way(cut, driven, tuples))
        if bad:
            return None, bad
        try:
            out = search.found(trace, parts, driven, tuples)
        except S.Refused as e:
            if e.failed not in ("accesses", "edges") or 2 * calls > limit:
                raise
            calls *= 2
            continue
        if not out.closed:
            raise S.Refused("repeat", "a segment's state does not repeat within %d calls" % calls)
        if out.calls < calls:
            try:
                again = search.look(out.calls, Way(cut, driven, tuples))
                out = search.found(*again, driven, tuples)
            except S.Refused as e:
                if e.failed not in ("accesses", "edges"):
                    raise
        return (driven, tuples, out), set()


def _split(joint):
    """Per address of a group, the values its tuples ``joint`` give it, as 1-tuples."""
    return tuple(tuple(sorted({(t[i],) for t in joint})) for i in range(len(joint[0])))


def _culprits(trace, parts, driven):
    """The groups of ``driven`` a run made again with another tuple of left a location of a
    segment's state otherwise than the call's own run."""
    state = set().union(*parts.cells)
    group = {c: g for g in driven for c in g}
    return {group[free] for _, free, loc in trace.differs if loc in state and free in group}


def propose(state, pc, limit, comps, **opts):
    """``(cuts, driven, tuples, found)``: driven groups among :func:`units` of ``comps``
    under which every segment's state repeats within ``limit`` calls, sooner than the
    persistent memory does, with the closed :class:`~jennings.coverage.segments.Found`;
    ``opts`` ``acc``, ``max_cycles``, ``remap``, ``volatile``, ``exclude``, ``learn`` and
    ``inputs``.

    Raises:
        jennings.coverage.segments.Refused: no such groups are found.
    """
    kw = {k: opts.get(k, d) for k, d in (("acc", 0), ("max_cycles", C.MAX_CYCLES), ("remap", None))}
    exclude, learn = opts.get("exclude", (C.STACK, C.IO)), opts.get("learn", C.CHUNK)
    cells = [c for c in comps.persistent if c < REG]
    cells = [
        c for c, x in zip(cells, C.excluded(np.array(cells, np.int64), C.spans(exclude))) if not x
    ]
    rows = C.trajectory(state, pc, cells, limit, **kw)
    sinks = list(units(comps, exclude))
    search = _Search(state, pc, kw, opts.get("volatile", ()), opts.get("inputs", ()))
    while True:
        got = _groups(rows, cells, sinks)
        if got is None:
            raise S.Refused("repeat", "no driven group shortens the repeat within %d calls" % limit)
        out, bad = _tried(search, (rows, cells), got, limit, learn)
        if not bad:
            return out
        sinks = [u for u in sinks if u not in bad]


def _tried(search, held, got, limit, learn):
    """``(found, bad)``: ``propose``'s result under the units and calls ``got`` of
    :func:`_groups`, ``held`` the rows of the cells they are among; or None and the units
    to set back."""
    rows, cells = held
    chosen, calls = got
    cuts = search.cuts(min(learn, calls), chosen)
    lead, first = search.lead(min(limit, calls + calls // 8 + 1), cuts, chosen)
    calls, cut = first.calls, (cuts, lead)
    span = min(calls, learn)
    joint = Way(cut, chosen, _tuples(rows, cells, chosen, calls))
    driven, tuples, rate, bad = search.shaped(span, joint, calls)
    way = Way(cut, driven, tuples)
    if not bad and not search.affordable(max(1, span // 4), way, calls):
        bad = {max(rate, key=rate.get)}
    if bad:
        return None, bad
    out, bad = search.settled(calls, way, limit)
    if bad:
        return None, {u for u in chosen if any(set(u) & set(g) for g in bad)}
    return (tuple(cuts), *out), set()
